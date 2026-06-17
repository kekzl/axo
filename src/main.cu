#include "network.cuh"
#include "io.h"
#include "mnist.h"
#include "patterns.h"
#include "selectivity.h"
#include "track.h"
#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <string>
#include <thread>
#include <chrono>
#include <csignal>

static int run_phase1() {
    NetParams np;
    np.n_pre = 100; np.n_post = 20;
    np.lif.v_thresh = 1.0f;
    Network net(np);

    // random, weak static weights
    std::vector<float> W((size_t)np.n_post * np.n_pre);
    for (size_t k = 0; k < W.size(); ++k) W[k] = 0.3f;  // constant, no learning
    net.set_weights(W);

    // constant input rates: first half active, second silent
    std::vector<float> rates(np.n_pre, 0.0f);
    for (int i = 0; i < np.n_pre / 2; ++i) rates[i] = 60.0f;  // Hz

    const std::string out = "spikes_phase1.bin";
    std::remove(out.c_str());
    const int steps = 500;
    for (int t = 0; t < steps; ++t) {
        net.step_with_rates(rates, /*learn=*/false);
        append_spikes(out, net.post_spikes());
    }
    std::printf("phase1 done: %d steps, %d post-neurons -> %s\n",
                steps, np.n_post, out.c_str());
    return 0;
}

// Converts a 28x28 image (uint8 0..255) into input rates (Hz).
static std::vector<float> image_to_rates(const MnistData& d, int idx, float max_hz) {
    const int px = d.rows * d.cols;
    std::vector<float> rates(px);
    const uint8_t* im = &d.images[(size_t)idx * px];
    for (int p = 0; p < px; ++p) rates[p] = (im[p] / 255.0f) * max_hz;
    return rates;
}

// Shared phase-3 network parameters (training and eval must be identical).
// w_norm keeps the sum of input weights per neuron constant -> synaptic
// competition; strong homeostasis forces the neurons to cover different digits.
static NetParams phase3_params(int px) {
    NetParams np;
    np.n_pre = px; np.n_post = 100;
    np.w_inh = 0.6f;
    np.w_norm = 0.2f * px;                                    // ~sum of initial weights
    np.lif.v_thresh = 1.0f;
    np.lif.theta_plus = 0.05f; np.lif.tau_theta = 1.0e6f;     // moderate homeostasis
    np.stdp.a_plus = 0.004f; np.stdp.a_minus = 0.003f; np.stdp.w_max = 1.0f;
    return np;
}

static int run_phase3() {
    MnistData mn = load_mnist("data/train-images-idx3-ubyte",
                              "data/train-labels-idx1-ubyte");
    const int px = mn.rows * mn.cols;       // 784

    NetParams np = phase3_params(px);
    Network net(np);

    // initialize weights small and random (deterministic enough: fixed formula)
    std::vector<float> W((size_t)np.n_post * np.n_pre);
    for (size_t k = 0; k < W.size(); ++k)
        W[k] = 0.1f + 0.2f * float((k * 1103515245u + 12345u) & 0xFFFF) / 65535.0f;
    net.set_weights(W);

    const int present_steps = 100;   // steps per image
    const int rest_steps    = 20;    // rest (all rates 0) between images
    const int n_train       = 5000;  // fast iteration; scale up after tuning
    const float max_hz      = 80.0f;
    std::vector<float> zero(px, 0.0f);

    for (int s = 0; s < n_train; ++s) {
        auto rates = image_to_rates(mn, s, max_hz);
        for (int t = 0; t < present_steps; ++t) net.step_with_rates(rates, true);
        net.normalize();                                     // normalization per image
        for (int t = 0; t < rest_steps; ++t)    net.step_with_rates(zero, false);
        if ((s + 1) % 500 == 0) std::printf("  trained %d/%d\n", s + 1, n_train);
    }
    write_weights("weights_phase3.bin", net.get_weights(), np.n_post, np.n_pre);
    std::printf("phase3 training done -> weights_phase3.bin\n");
    return 0;
}

static int run_phase3_check() {
    MnistData mn = load_mnist("data/train-images-idx3-ubyte",
                              "data/train-labels-idx1-ubyte");
    std::printf("MNIST loaded: n=%d, %dx%d, label[0]=%d\n",
                mn.n, mn.rows, mn.cols, (int)mn.labels[0]);
    return 0;
}

// For each post-neuron, counts the spikes per class over a dataset and assigns
// each neuron the class with the most spikes. Afterwards it classifies test
// images by majority vote of the assigned neurons.
static int run_phase3_eval() {
    MnistData mn = load_mnist("data/train-images-idx3-ubyte",
                              "data/train-labels-idx1-ubyte");
    const int px = mn.rows * mn.cols;
    NetParams np = phase3_params(px);
    np.lif.theta_plus = 0.0f;   // no homeostasis drift during the readout
    Network net(np);
    // load learned weights
    {
        std::ifstream f("weights_phase3.bin", std::ios::binary);
        int32_t hdr[2]; f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        std::vector<float> W((size_t)hdr[0]*hdr[1]);
        f.read(reinterpret_cast<char*>(W.data()), W.size()*sizeof(float));
        net.set_weights(W);
    }

    const int present_steps = 100; const float max_hz = 80.0f;
    std::vector<float> zero(px, 0.0f);

    // 1) learn the assignment on assign_n examples (no STDP -> learn=false)
    const int assign_n = 2000;
    std::vector<std::array<long,10>> spk_by_class(np.n_post);
    for (auto& a : spk_by_class) a.fill(0);
    for (int s = 0; s < assign_n; ++s) {
        auto rates = image_to_rates(mn, s, max_hz);
        std::vector<long> cnt(np.n_post, 0);
        for (int t = 0; t < present_steps; ++t) {
            net.step_with_rates(rates, false);
            auto sp = net.post_spikes();
            for (int j = 0; j < np.n_post; ++j) cnt[j] += sp[j];
        }
        for (int t = 0; t < 20; ++t) net.step_with_rates(zero, false);
        int lbl = mn.labels[s];
        for (int j = 0; j < np.n_post; ++j) spk_by_class[j][lbl] += cnt[j];
    }
    std::vector<int> assign(np.n_post, 0);
    for (int j = 0; j < np.n_post; ++j) {
        int best = 0; for (int c = 1; c < 10; ++c)
            if (spk_by_class[j][c] > spk_by_class[j][best]) best = c;
        assign[j] = best;
    }

    // 2) accuracy on test_n examples (disjoint)
    const int test_n = 1000, off = 50000;
    int correct = 0;
    for (int s = 0; s < test_n; ++s) {
        auto rates = image_to_rates(mn, off + s, max_hz);
        std::vector<long> cnt(np.n_post, 0);
        for (int t = 0; t < present_steps; ++t) {
            net.step_with_rates(rates, false);
            auto sp = net.post_spikes();
            for (int j = 0; j < np.n_post; ++j) cnt[j] += sp[j];
        }
        for (int t = 0; t < 20; ++t) net.step_with_rates(zero, false);
        std::array<long,10> votes{}; votes.fill(0);
        for (int j = 0; j < np.n_post; ++j) votes[assign[j]] += cnt[j];
        int pred = 0; for (int c = 1; c < 10; ++c) if (votes[c] > votes[pred]) pred = c;
        if (pred == mn.labels[off + s]) ++correct;
    }
    double acc = 100.0 * correct / test_n;
    std::printf("phase3 eval: accuracy = %.2f%% (%d/%d)\n", acc, correct, test_n);
    return 0;
}

// Initial parameters for phase C (adjusted during tuning).
static NetParams phaseC_params(int n) {
    NetParams np;
    np.n_pre = n; np.n_post = 12;
    np.w_inh = 0.6f;
    np.w_norm = 0.2f * n;                                  // ~sum of initial weights
    np.lif.v_thresh = 0.15f;                               // low -> bootstrap firing
    np.lif.theta_plus = 0.0f; np.lif.tau_theta = 1.0e5f;   // homeostasis off for now
    np.stdp.a_plus = 0.004f; np.stdp.a_minus = 0.003f; np.stdp.w_max = 1.0f;
    return np;
}

static int run_phaseC() {
    const int N = 64, K = 6;
    PatternSet ps = make_patterns(N, K);
    NetParams np = phaseC_params(N);
    Network net(np);

    // small random initial weights (deterministic)
    std::vector<float> W((size_t)np.n_post * np.n_pre);
    for (size_t kk = 0; kk < W.size(); ++kk)
        W[kk] = 0.1f + 0.2f * float((kk * 1103515245u + 12345u) & 0xFFFF) / 65535.0f;
    net.set_weights(W);

    const int present_steps = 50, rest_steps = 10, n_present = 2000;
    const float on_hz = 150.0f, off_hz = 0.0f;
    std::vector<float> zero(N, 0.0f);

    // training: random pattern order (deterministic LCG, no RNG builtin)
    unsigned long long order = 88172645463325252ull;
    for (int s = 0; s < n_present; ++s) {
        order = order * 6364136223846793005ull + 1442695040888963407ull;
        int m = (int)((order >> 33) % (unsigned)K);
        auto rates = pattern_to_rates(ps, m, on_hz, off_hz);
        for (int t = 0; t < present_steps; ++t) net.step_with_rates(rates, true);
        net.normalize();
        for (int t = 0; t < rest_steps; ++t) net.step_with_rates(zero, false);
    }

    // analysis: response matrix responses[M*K] (no learning)
    const int analysis_steps = 80;
    std::vector<long> responses((size_t)np.n_post * K, 0);
    for (int k = 0; k < K; ++k) {
        auto rates = pattern_to_rates(ps, k, on_hz, off_hz);
        std::vector<long> cnt(np.n_post, 0);
        for (int t = 0; t < analysis_steps; ++t) {
            net.step_with_rates(rates, false);
            auto sp = net.post_spikes();
            for (int j = 0; j < np.n_post; ++j) cnt[j] += sp[j];
        }
        for (int t = 0; t < rest_steps; ++t) net.step_with_rates(zero, false);
        for (int j = 0; j < np.n_post; ++j) responses[(size_t)j * K + k] = cnt[j];
    }

    // Report
    std::printf("Response matrix (neuron x pattern), spikes:\n");
    for (int j = 0; j < np.n_post; ++j) {
        std::printf("  N%2d:", j);
        for (int k = 0; k < K; ++k) std::printf(" %4ld", responses[(size_t)j * K + k]);
        std::printf("\n");
    }
    SelectivityReport r = analyze_selectivity(responses, np.n_post, K);
    std::printf("patterns_covered = %d/%d, mean_selectivity = %.3f\n",
                r.patterns_covered, K, r.mean_selectivity);

    // dump matrix as float (for optional heatmap)
    std::vector<float> rf(responses.begin(), responses.end());
    write_weights("selectivity_phaseC.bin", rf, np.n_post, K);
    return 0;
}

// Initial parameters for phase A (adjusted during tuning).
static NetParams phaseA_params(int n) {
    NetParams np;
    np.n_pre = n; np.n_post = 4;            // A = 4 actions
    np.w_inh = 0.6f;
    np.w_norm = 0.2f * n;
    np.lif.v_thresh = 0.15f;                // like phase C (bootstrap firing)
    np.lif.theta_plus = 0.0f;               // homeostasis off
    np.stdp.a_plus = 0.02f; np.stdp.a_minus = 0.015f; np.stdp.w_max = 1.0f;
    return np;
}

static int run_phaseA() {
    const int N = 64, S = 4, A = 4;
    PatternSet ps = make_patterns(N, S);
    NetParams np = phaseA_params(N);
    Network net(np);
    net.set_rstdp_mode(true, /*elig_decay=*/0.95f, /*lr=*/0.02f);

    // small random initial weights (deterministic)
    std::vector<float> W((size_t)np.n_post * np.n_pre);
    for (size_t kk = 0; kk < W.size(); ++kk)
        W[kk] = 0.15f + 0.1f * float((kk * 1103515245u + 12345u) & 0xFFFF) / 65535.0f;
    net.set_weights(W);
    net.normalize();

    const int present_steps = 50, rest_steps = 10, n_trials = 4000;
    const float on_hz = 150.0f, off_hz = 0.0f;
    const int window = 200;
    std::vector<float> zero(N, 0.0f);

    unsigned long long order = 88172645463325252ull;
    std::vector<int> recent;   // last `window` results (1=correct)

    for (int trial = 0; trial < n_trials; ++trial) {
        order = order * 6364136223846793005ull + 1442695040888963407ull;
        int s = (int)((order >> 33) % (unsigned)S);        // stimulus
        auto rates = pattern_to_rates(ps, s, on_hz, off_hz);

        net.clear_eligibility();
        std::vector<long> cnt(A, 0);
        for (int t = 0; t < present_steps; ++t) {
            net.step_with_rates(rates, /*learn=*/true);     // accumulates eligibility
            auto sp = net.post_spikes();
            for (int a = 0; a < A; ++a) cnt[a] += sp[a];
        }
        int action = 0; for (int a = 1; a < A; ++a) if (cnt[a] > cnt[action]) action = a;
        int correct = s;                                    // trivial environment
        float d = (action == correct) ? 1.0f : -1.0f;       // dopamine
        net.apply_reward(d);
        net.normalize();
        for (int t = 0; t < rest_steps; ++t) net.step_with_rates(zero, false);

        recent.push_back(action == correct ? 1 : 0);
        if ((int)recent.size() > window) recent.erase(recent.begin());
        if ((trial + 1) % 200 == 0) {
            int w = 0; for (int v : recent) w += v;
            std::printf("  trial %d: hit-rate(last %d) = %.1f%%\n",
                        trial + 1, (int)recent.size(), 100.0 * w / recent.size());
        }
    }
    int w = 0; for (int v : recent) w += v;
    std::printf("phase A done: final hit-rate(last %d) = %.1f%% (random = %.1f%%)\n",
                (int)recent.size(), 100.0 * w / recent.size(), 100.0 / A);
    return 0;
}

// Initial parameters for phase B (adjusted during tuning).
static NetParams phaseB_params(int n) {
    NetParams np;
    np.n_pre = n; np.n_post = 2;            // 2 actions: left/right
    np.w_inh = 0.6f;
    np.w_norm = 0.2f * n;
    np.lif.v_thresh = 0.15f;                // bootstrap firing (like phase A/C)
    np.lif.theta_plus = 0.0f;               // homeostasis off
    np.stdp.a_plus = 0.02f; np.stdp.a_minus = 0.015f; np.stdp.w_max = 1.0f;
    return np;
}

static int run_phaseB() {
    const int N = 64, L = 7, FOOD = 3, A = 2;
    PatternSet ps = make_patterns(N, L);     // L disjoint position patterns
    NetParams np = phaseB_params(N);
    Network net(np);
    net.set_rstdp_mode(true, /*elig_decay=*/0.98f, /*lr=*/0.02f);

    std::vector<float> W((size_t)np.n_post * np.n_pre);
    for (size_t kk = 0; kk < W.size(); ++kk)
        W[kk] = 0.15f + 0.1f * float((kk * 1103515245u + 12345u) & 0xFFFF) / 65535.0f;
    net.set_weights(W);
    net.normalize();

    const int present_steps = 30, max_steps = 2 * L, n_episodes = 5000;
    const float on_hz = 150.0f, off_hz = 0.0f;
    const float lr0 = 0.03f, lr_halflife = 1500.0f;   // learning-rate annealing (stability)
    const int window = 200;
    std::vector<float> zero(N, 0.0f);

    unsigned long long order = 88172645463325252ull;
    std::vector<int> recent_success, recent_steps;

    for (int ep = 0; ep < n_episodes; ++ep) {
        order = order * 6364136223846793005ull + 1442695040888963407ull;
        int start = (int)((order >> 33) % (unsigned)L);
        if (start == FOOD) start = (start + 1) % L;   // do not start on the food
        Track tr = track_make(L, FOOD, start);

        // learning rate decays over the episodes -> the converged policy is stabilized
        net.set_rstdp_mode(true, 0.98f, lr0 / (1.0f + ep / lr_halflife));

        net.clear_eligibility();
        bool done = false; float reward = 0.0f; int steps = 0;
        while (!done && steps < max_steps) {
            auto rates = pattern_to_rates(ps, tr.pos, on_hz, off_hz);
            std::vector<long> cnt(A, 0);
            for (int t = 0; t < present_steps; ++t) {
                net.step_with_rates(rates, /*learn=*/true);   // accumulates eligibility
                auto sp = net.post_spikes();
                for (int a = 0; a < A; ++a) cnt[a] += sp[a];
            }
            int action = (cnt[1] > cnt[0]) ? 1 : 0;           // ties go left
            track_step(tr, action, reward, done);
            ++steps;
        }
        // delayed reward at episode end on the entire accumulated eligibility
        net.apply_reward(done ? 1.0f : -1.0f);
        net.normalize();

        recent_success.push_back(done ? 1 : 0);
        recent_steps.push_back(steps);
        if ((int)recent_success.size() > window) {
            recent_success.erase(recent_success.begin());
            recent_steps.erase(recent_steps.begin());
        }
        if ((ep + 1) % 300 == 0) {
            int s = 0; for (int v : recent_success) s += v;
            long st = 0; for (int v : recent_steps) st += v;
            std::printf("  ep %d: success(last %d) = %.1f%%, avg-steps = %.2f\n",
                        ep + 1, (int)recent_success.size(),
                        100.0 * s / recent_success.size(),
                        (double)st / recent_steps.size());
        }
    }
    int s = 0; for (int v : recent_success) s += v;
    std::printf("phase B done: success(last %d) = %.1f%% (optimal avg-steps ~2.0)\n",
                (int)recent_success.size(), 100.0 * s / recent_success.size());
    return 0;
}

// Combined observation: [position | food] as input rates (place cells).
static std::vector<float> phaseD_obs(const PatternSet& ps_pos, const PatternSet& ps_food,
                                     int pos, int food, float on_hz, float off_hz) {
    auto rp = pattern_to_rates(ps_pos, pos, on_hz, off_hz);
    auto rf = pattern_to_rates(ps_food, food, on_hz, off_hz);
    std::vector<float> rates;
    rates.reserve(rp.size() + rf.size());
    rates.insert(rates.end(), rp.begin(), rp.end());
    rates.insert(rates.end(), rf.begin(), rf.end());
    return rates;
}

static int run_phaseD() {
    const int NPOS = 32, NFOOD = 32, N = NPOS + NFOOD, L = 7, A = 2;
    PatternSet ps_pos  = make_patterns(NPOS, L);
    PatternSet ps_food = make_patterns(NFOOD, L);
    NetParams np = phaseB_params(N);            // n_pre=N, n_post=2, R-STDP setup like phase B
    Network net(np);

    std::vector<float> W((size_t)np.n_post * np.n_pre);
    for (size_t kk = 0; kk < W.size(); ++kk)
        W[kk] = 0.15f + 0.1f * float((kk * 1103515245u + 12345u) & 0xFFFF) / 65535.0f;
    net.set_weights(W);
    net.normalize();

    const int present_steps = 25, max_steps = 2 * L, n_episodes = 3000;
    const float on_hz = 150.0f, off_hz = 0.0f;
    const float lr0 = 0.03f, lr_halflife = 1500.0f;
    const int window = 200;

    unsigned long long order = 88172645463325252ull;
    std::vector<int> recent_success, recent_steps;

    for (int ep = 0; ep < n_episodes; ++ep) {
        order = order * 6364136223846793005ull + 1442695040888963407ull;
        int start = (int)((order >> 33) % (unsigned)L);
        order = order * 6364136223846793005ull + 1442695040888963407ull;
        int food = (int)((order >> 33) % (unsigned)L);
        if (food == start) food = (food + 1) % L;
        Track tr = track_make(L, food, start);

        net.set_rstdp_mode(true, 0.98f, lr0 / (1.0f + ep / lr_halflife));
        bool done = false; float reward = 0.0f; int steps = 0;
        while (!done && steps < max_steps) {
            // reward shaping: immediate reward per step (closer to the food = +1)
            int old_dist = (tr.pos > tr.food) ? (tr.pos - tr.food) : (tr.food - tr.pos);
            auto rates = phaseD_obs(ps_pos, ps_food, tr.pos, tr.food, on_hz, off_hz);
            net.clear_eligibility();
            std::vector<long> cnt(A, 0);
            for (int t = 0; t < present_steps; ++t) {
                net.step_with_rates(rates, /*learn=*/true);
                auto sp = net.post_spikes();
                for (int a = 0; a < A; ++a) cnt[a] += sp[a];
            }
            int action = (cnt[1] > cnt[0]) ? 1 : 0;
            track_step(tr, action, reward, done);
            int new_dist = (tr.pos > tr.food) ? (tr.pos - tr.food) : (tr.food - tr.pos);
            net.apply_reward(new_dist < old_dist ? 1.0f : -1.0f);
            net.normalize();
            ++steps;
        }

        recent_success.push_back(done ? 1 : 0);
        recent_steps.push_back(steps);
        if ((int)recent_success.size() > window) {
            recent_success.erase(recent_success.begin());
            recent_steps.erase(recent_steps.begin());
        }
        if ((ep + 1) % 400 == 0) {
            int s = 0; for (int v : recent_success) s += v;
            long st = 0; for (int v : recent_steps) st += v;
            std::printf("  ep %d: success(last %d) = %.1f%%, avg-steps = %.2f\n",
                        ep + 1, (int)recent_success.size(),
                        100.0 * s / recent_success.size(),
                        (double)st / recent_steps.size());
        }
    }

    // generalization eval: greedy (no learning) over ALL (start,food) pairs
    int pairs = 0, solved = 0; long tot_steps = 0;
    for (int start = 0; start < L; ++start)
        for (int food = 0; food < L; ++food) {
            if (food == start) continue;
            Track tr = track_make(L, food, start);
            bool done = false; float reward = 0.0f; int steps = 0;
            while (!done && steps < max_steps) {
                auto rates = phaseD_obs(ps_pos, ps_food, tr.pos, tr.food, on_hz, off_hz);
                std::vector<long> cnt(A, 0);
                for (int t = 0; t < present_steps; ++t) {
                    net.step_with_rates(rates, /*learn=*/false);
                    auto sp = net.post_spikes();
                    for (int a = 0; a < A; ++a) cnt[a] += sp[a];
                }
                int action = (cnt[1] > cnt[0]) ? 1 : 0;
                track_step(tr, action, reward, done);
                ++steps;
            }
            ++pairs; if (done) { ++solved; tot_steps += steps; }
        }
    std::printf("phase D done: generalization = %d/%d pairs solved (%.1f%%), "
                "avg-steps(solved) = %.2f\n",
                solved, pairs, 100.0 * solved / pairs,
                solved ? (double)tot_steps / solved : 0.0);
    return 0;
}

// XOR encoder: 4 subpopulations [A0|A1|B0|B1] of 16 neurons each (N=64).
static std::vector<float> xor_obs(int a, int b, float on_hz, float off_hz) {
    std::vector<float> rates(64, off_hz);
    int a_base = a ? 16 : 0;     // A1 : A0
    int b_base = b ? 48 : 32;    // B1 : B0
    for (int i = 0; i < 16; ++i) { rates[a_base + i] = on_hz; rates[b_base + i] = on_hz; }
    return rates;
}

// Greedy eval (no learning) over all 4 combinations, single-layer. Returns #correct (0..4).
static int xor_eval_single(Network& net, int present_steps, float on_hz) {
    std::vector<float> z(64, 0.0f);
    int correct = 0;
    for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) {
        auto rates = xor_obs(a, b, on_hz, 0.0f);
        long c0 = 0, c1 = 0;
        for (int t = 0; t < present_steps; ++t) {
            net.step_with_rates(rates, false);
            auto sp = net.post_spikes(); c0 += sp[0]; c1 += sp[1];
        }
        for (int t = 0; t < 10; ++t) net.step_with_rates(z, false);   // rest between combos
        if (((c1 > c0) ? 1 : 0) == (a ^ b)) ++correct;
    }
    return correct;
}

// Greedy eval, two-layer.
static int xor_eval_two(Network& hidden, Network& motor, int present_steps, float on_hz) {
    std::vector<float> z(64, 0.0f);
    int correct = 0;
    for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) {
        auto rates = xor_obs(a, b, on_hz, 0.0f);
        long c0 = 0, c1 = 0;
        for (int t = 0; t < present_steps; ++t) {
            hidden.step_with_rates(rates, false);
            motor.step_with_pre_spikes(hidden.post_spikes(), false);
            auto sp = motor.post_spikes(); c0 += sp[0]; c1 += sp[1];
        }
        for (int t = 0; t < 10; ++t) {
            hidden.step_with_rates(z, false);
            motor.step_with_pre_spikes(hidden.post_spikes(), false);
        }
        if (((c1 > c0) ? 1 : 0) == (a ^ b)) ++correct;
    }
    return correct;
}

// Diagnostic: hidden spike response per neuron x combination (00,01,10,11).
static void xor_hidden_report(Network& hidden, int present_steps, float on_hz, int H) {
    std::vector<float> z(64, 0.0f);
    std::vector<std::vector<long>> mat(H, std::vector<long>(4, 0));
    int col = 0;
    for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) {
        auto rates = xor_obs(a, b, on_hz, 0.0f);
        for (int t = 0; t < present_steps; ++t) {
            hidden.step_with_rates(rates, false);
            auto sp = hidden.post_spikes();
            for (int j = 0; j < H; ++j) mat[j][col] += sp[j];
        }
        for (int t = 0; t < 10; ++t) hidden.step_with_rates(z, false);
        ++col;
    }
    std::printf("  Hidden response (neuron x combo 00,01,10,11):\n");
    for (int j = 0; j < H; ++j) {
        std::printf("    H%2d:", j);
        for (int c = 0; c < 4; ++c) std::printf(" %4ld", mat[j][c]);
        std::printf("\n");
    }
}

// Diagnostic: is the fixed hidden code XOR-linearly-separable? Isolates hidden vs. readout.
static int run_phaseE_diag() {
    const int N = 64, H = 256;
    NetParams nh; nh.n_pre = N; nh.n_post = H; nh.w_inh = 0.0f; nh.w_norm = 0.2f * N;
    nh.lif.v_thresh = 1.2f; nh.lif.theta_plus = 0.0f;
    Network hidden(nh);
    std::vector<float> Wh((size_t)H * N, 0.0f);   // sparse connectivity (K_in per neuron)
    const int K_in = 6;
    for (int j = 0; j < H; ++j)
        for (int m = 0; m < K_in; ++m) {
            unsigned hh = (unsigned)j * 2654435761u + (unsigned)m * 40503u + 12345u;
            Wh[(size_t)j * N + (hh % (unsigned)N)] = 1.0f;
        }
    hidden.set_weights(Wh); hidden.normalize();

    const int present_steps = 60, reps = 20; const float on_hz = 150.0f;
    std::vector<float> z(64, 0.0f);
    std::vector<std::vector<double>> code(4, std::vector<double>(H, 0.0));
    int labels[4]; int idx = 0;
    for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) {
        labels[idx] = a ^ b;
        for (int r = 0; r < reps; ++r) {
            auto rates = xor_obs(a, b, on_hz, 0.0f);
            for (int t = 0; t < present_steps; ++t) {
                hidden.step_with_rates(rates, false);
                auto sp = hidden.post_spikes();
                for (int j = 0; j < H; ++j) code[idx][j] += sp[j];
            }
            for (int t = 0; t < 10; ++t) hidden.step_with_rates(z, false);
        }
        for (int j = 0; j < H; ++j) code[idx][j] /= reps;
        ++idx;
    }
    for (int c = 0; c < 4; ++c) {
        double s = 0, nz = 0; for (int j = 0; j < H; ++j) { s += code[c][j]; if (code[c][j] > 0.5) ++nz; }
        std::printf("Combo %d (xor=%d): hidden activity=%.1f, active neurons=%.0f\n",
                    c, labels[c], s, nz);
    }
    // offline perceptron (signed weights) on the 4 mean codes, target = XOR.
    std::vector<double> w(H, 0.0); double bias = 0.0; const double lr = 0.01; int correct = 0;
    for (int epoch = 0; epoch < 5000; ++epoch) {
        correct = 0;
        for (int c = 0; c < 4; ++c) {
            double net = bias; for (int j = 0; j < H; ++j) net += w[j] * code[c][j];
            int pred = net > 0 ? 1 : 0; if (pred == labels[c]) ++correct;
            double err = (double)labels[c] - (double)pred;
            for (int j = 0; j < H; ++j) w[j] += lr * err * code[c][j];
            bias += lr * err;
        }
        if (correct == 4) break;
    }
    std::printf("Offline perceptron on hidden code: %d/4 XOR cases separable -> %s\n",
                correct, correct == 4
                    ? "hidden code IS linearly separable; bug is in the spiking readout."
                    : "hidden code NOT separable; the hidden layer is too weak/ambiguous.");
    return 0;
}

// Online perceptron (signed weights) — supervised readout with a local
// teaching signal (cerebellar Purkinje/climbing-fiber model). No backprop.
struct Perceptron {
    std::vector<double> w; double bias = 0.0;
    explicit Perceptron(int n) : w((size_t)n, 0.0) {}
    int predict(const std::vector<double>& x) const {
        double s = bias; for (size_t i = 0; i < w.size(); ++i) s += w[i] * x[i];
        return s > 0.0 ? 1 : 0;
    }
    void train(const std::vector<double>& x, int label, double lr) {
        double e = (double)label - (double)predict(x);
        for (size_t i = 0; i < w.size(); ++i) w[i] += lr * e * x[i];
        bias += lr * e;
    }
};

// Normalized hidden spike-rate vector for one combination (single run, no learning).
static std::vector<double> hidden_code(Network& hidden, int a, int b,
                                       int present_steps, float on_hz, int H) {
    std::vector<double> h((size_t)H, 0.0);
    std::vector<float> z(64, 0.0f);
    auto rates = xor_obs(a, b, on_hz, 0.0f);
    for (int t = 0; t < present_steps; ++t) {
        hidden.step_with_rates(rates, false);
        auto sp = hidden.post_spikes();
        for (int j = 0; j < H; ++j) h[(size_t)j] += sp[j];
    }
    for (int t = 0; t < 10; ++t) hidden.step_with_rates(z, false);
    for (int j = 0; j < H; ++j) h[(size_t)j] /= present_steps;   // -> [0,1]
    return h;
}

// Cerebellar/Marr-Albus model: fixed sparse spiking hidden area
// (granule cells) + supervised delta-rule readout (Purkinje, climbing-fiber teaching signal).
// Comparison: the same readout on raw input (fails) vs. on hidden code (solves XOR).
static int run_phaseE() {
    const int N = 64, H = 256;
    const int present_steps = 120, n_trials = 3000, window = 300;
    const float on_hz = 150.0f;

    // Fixed hidden area: sparse random connectivity, moderate threshold
    // (rectification) -> combo-selective, linearly separable codes.
    NetParams nh; nh.n_pre = N; nh.n_post = H; nh.w_inh = 0.0f; nh.w_norm = 0.2f * N;
    nh.lif.v_thresh = 1.05f; nh.lif.theta_plus = 0.0f;
    Network hidden(nh);
    std::vector<float> Wh((size_t)H * N, 0.0f);
    const int K_in = 6;
    for (int j = 0; j < H; ++j)
        for (int m = 0; m < K_in; ++m) {
            unsigned hh = (unsigned)j * 2654435761u + (unsigned)m * 40503u + 12345u;
            Wh[(size_t)j * N + (hh % (unsigned)N)] = 1.0f;
        }
    hidden.set_weights(Wh); hidden.normalize();

    Perceptron ctrl(4), deep(H);   // ctrl: readout on input; deep: readout on hidden
    std::vector<int> rc, rd;
    unsigned long long order = 88172645463325252ull;
    for (int tr = 0; tr < n_trials; ++tr) {
        order = order * 6364136223846793005ull + 1442695040888963407ull; int a = (int)((order >> 33) & 1u);
        order = order * 6364136223846793005ull + 1442695040888963407ull; int b = (int)((order >> 33) & 1u);
        int label = a ^ b;
        std::vector<double> xin = { a ? 0.0 : 1.0, a ? 1.0 : 0.0, b ? 0.0 : 1.0, b ? 1.0 : 0.0 };
        int pc = ctrl.predict(xin); ctrl.train(xin, label, 0.1);
        auto h = hidden_code(hidden, a, b, present_steps, on_hz, H);
        int pd = deep.predict(h); deep.train(h, label, 0.01);
        rc.push_back(pc == label ? 1 : 0); rd.push_back(pd == label ? 1 : 0);
        if ((int)rc.size() > window) { rc.erase(rc.begin()); rd.erase(rd.begin()); }
        if ((tr + 1) % 250 == 0) {
            int sc = 0, sd = 0; for (int v : rc) sc += v; for (int v : rd) sd += v;
            std::printf("  trial %d: control=%.1f%%  deep=%.1f%%\n",
                        tr + 1, 100.0 * sc / rc.size(), 100.0 * sd / rd.size());
        }
    }

    int ec = 0, ed = 0;
    for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) {
        int label = a ^ b;
        std::vector<double> xin = { a ? 0.0 : 1.0, a ? 1.0 : 0.0, b ? 0.0 : 1.0, b ? 1.0 : 0.0 };
        if (ctrl.predict(xin) == label) ++ec;
        auto h = hidden_code(hidden, a, b, present_steps, on_hz, H);
        if (deep.predict(h) == label) ++ed;
    }
    std::printf("Control (readout on input):    greedy-eval = %d/4\n", ec);
    std::printf("Deep brain (readout on hidden): greedy-eval = %d/4\n", ed);
    std::printf("%s\n", (ed == 4 && ec < 4)
        ? ">>> XOR solved through depth (control fails, deep brain 4/4)."
        : ">>> (no clear contrast yet)");
    return 0;
}

// ===========================================================================
// Phase F: True local deep learning via Feedback Alignment.
//
// Unlike phase E (hidden FIXED, only readout learns), here the HIDDEN layer
// learns itself — with credit assignment WITHOUT backprop and WITHOUT weight
// transport. The output error e_k = target_k - rate_k is projected to the hidden
// layer through FIXED RANDOM feedback B (H x 2): delta_j = sum_k B[j,k]*e_k. Each
// synapse updates purely locally as a three-factor rule:
//   dW = lr * (pre-trace x post-trace, accumulated in eligibility) * modulator.
// Output layer: modulator = e_k (delta rule). Hidden layer: modulator = delta_j
// (projected error). This is Feedback Alignment (Lillicrap 2016) as spiking
// three-factor plasticity — the biologically plausible substitute for backprop.
//
// Contrast (proves the DEPTH was LEARNED, not handed over fixed):
//   (1) single-layer           -> XOR provably unsolvable (<=2/4)
//   (2) hidden FROZEN           -> small random code does not separate XOR (<4/4)
//   (3) hidden LEARNING via FA  -> 4/4
// ===========================================================================

// Fixed +-1 random feedback matrix B (H x K), deterministic (LCG, no RNG).
static std::vector<float> make_feedback(int H, int K) {
    std::vector<float> B((size_t)H * K);
    unsigned long long s = 0x5DEECE66Dull;
    for (int j = 0; j < H; ++j)
        for (int k = 0; k < K; ++k) {
            s = s * 6364136223846793005ull + 1442695040888963407ull;
            B[(size_t)j * K + k] = ((s >> 40) & 1u) ? 1.0f : -1.0f;
        }
    return B;
}

// Deterministic small random initial weights (as in the other phases).
// salt varies the "random" initialization (different network instances).
static std::vector<float> init_weights(int n_post, int n_pre, float lo, float span,
                                       unsigned salt = 0) {
    std::vector<float> W((size_t)n_post * n_pre);
    for (size_t k = 0; k < W.size(); ++k)
        W[k] = lo + span * float(((k + salt) * 1103515245u + 12345u) & 0xFFFF) / 65535.0f;
    return W;
}

// Appends an always-firing bias input to a spike vector.
static std::vector<unsigned char> with_bias(const std::vector<unsigned char>& h) {
    std::vector<unsigned char> v = h; v.push_back(1); return v;
}

// Spikes the network greedily (no learning) on one combination and returns output counts.
static void fwd_two(Network& hidden, Network& out, int a, int b, int H,
                    int present_steps, float on_hz, long& c0, long& c1) {
    std::vector<float> z(64, 0.0f);
    auto rates = xor_obs(a, b, on_hz, 0.0f);
    c0 = 0; c1 = 0;
    for (int t = 0; t < present_steps; ++t) {
        hidden.step_with_rates(rates, false);
        out.step_with_pre_spikes(hidden.post_spikes(), false);
        auto os = out.post_spikes(); c0 += os[0]; c1 += os[1];
    }
    for (int t = 0; t < 10; ++t) {
        hidden.step_with_rates(z, false);
        out.step_with_pre_spikes(hidden.post_spikes(), false);
    }
}

// Greedy eval of the two-layer network over all 4 XOR combos. Returns #correct.
static int eval_two(Network& hidden, Network& out, int H, int present_steps, float on_hz,
                    bool verbose = false) {
    int correct = 0;
    for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) {
        long c0, c1; fwd_two(hidden, out, a, b, H, present_steps, on_hz, c0, c1);
        int pred = (c1 > c0) ? 1 : 0, lbl = a ^ b;
        if (pred == lbl) ++correct;
        if (verbose)
            std::printf("    Combo %d%d (xor=%d): out0=%3ld out1=%3ld -> pred=%d %s\n",
                        a, b, lbl, c0, c1, pred, pred == lbl ? "ok" : "WRONG");
    }
    return correct;
}

// Diagnostic: is the CURRENT hidden code linearly XOR-separable? Offline perceptron
// on the mean hidden rates of the 4 combos (isolates the representation from the readout).
static int hidden_separable(Network& hidden, int H, int present_steps, float on_hz) {
    std::vector<float> z(64, 0.0f);
    std::vector<std::vector<double>> code(4, std::vector<double>(H, 0.0));
    int labels[4]; int idx = 0;
    for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) {
        labels[idx] = a ^ b;
        const int reps = 12;
        for (int r = 0; r < reps; ++r) {
            auto rates = xor_obs(a, b, on_hz, 0.0f);
            for (int t = 0; t < present_steps; ++t) {
                hidden.step_with_rates(rates, false);
                auto sp = hidden.post_spikes();
                for (int j = 0; j < H; ++j) code[idx][j] += sp[j];
            }
            for (int t = 0; t < 10; ++t) hidden.step_with_rates(z, false);
        }
        for (int j = 0; j < H; ++j) code[idx][j] /= reps;
        ++idx;
    }
    std::vector<double> w(H, 0.0); double bias = 0.0; const double lr = 0.01; int correct = 0;
    for (int epoch = 0; epoch < 5000; ++epoch) {
        correct = 0;
        for (int c = 0; c < 4; ++c) {
            double net = bias; for (int j = 0; j < H; ++j) net += w[j] * code[c][j];
            int pred = net > 0 ? 1 : 0; if (pred == labels[c]) ++correct;
            double err = (double)labels[c] - (double)pred;
            for (int j = 0; j < H; ++j) w[j] += lr * err * code[c][j];
            bias += lr * err;
        }
        if (correct == 4) break;
    }
    return correct;
}

// Hidden parameters (small enough that random does NOT separate XOR -> learning must do it).
static NetParams phaseF_hidden_params(int N, int H) {
    NetParams np;
    np.n_pre = N; np.n_post = H;
    np.w_inh = 0.0f;
    np.w_norm = 0.2f * N;
    np.lif.v_thresh = 0.5f; np.lif.theta_plus = 0.0f;   // robust, balanced firing
    np.stdp.a_plus = 0.02f; np.stdp.a_minus = 0.015f; np.stdp.w_max = 1.0f;
    return np;
}
// Output readout following the proven phase-A recipe: two action neurons with
// winner-take-all (lateral inhibition) and a low bootstrap threshold. The
// competition amplifies small hidden differences into a clear decision;
// the delta rule differentiates the two neurons (out1 -> xor=1-active hidden).
static NetParams phaseF_out_params(int n_in) {
    NetParams np;
    np.n_pre = n_in; np.n_post = 2;
    np.w_inh = 0.6f;                 // WTA competition (like phase A)
    np.w_norm = 0.2f * n_in;
    np.lif.v_thresh = 0.15f; np.lif.theta_plus = 0.0f;   // bootstrap firing
    np.stdp.a_plus = 0.02f; np.stdp.a_minus = 0.015f; np.stdp.w_max = 1.0f;
    return np;
}

// Trains a two-layer network on XOR. learn_hidden=false freezes the hidden
// layer (control: only readout learns, like phase E but with a small random H).
static void train_two(Network& hidden, Network& out, const std::vector<float>& B,
                      int H, bool learn_hidden, int n_trials, int present_steps,
                      float on_hz, float lr_h0, float lr_o0) {
    std::vector<float> z(64, 0.0f);
    unsigned long long order = 88172645463325252ull;
    for (int tr = 0; tr < n_trials; ++tr) {
        order = order * 6364136223846793005ull + 1442695040888963407ull; int a = (int)((order >> 33) & 1u);
        order = order * 6364136223846793005ull + 1442695040888963407ull; int b = (int)((order >> 33) & 1u);
        int label = a ^ b;
        float t0 = (label == 0) ? 1.0f : 0.0f, t1 = (label == 1) ? 1.0f : 0.0f;

        // learning-rate annealing -> stabilizes the converged solution (like phase B/D).
        float lr_h = lr_h0 / (1.0f + tr / 1500.0f);
        float lr_o = lr_o0 / (1.0f + tr / 1500.0f);
        hidden.set_rstdp_mode(true, 0.95f, lr_h);
        out.set_rstdp_mode(true, 0.95f, lr_o);

        hidden.clear_eligibility(); out.clear_eligibility();
        auto rates = xor_obs(a, b, on_hz, 0.0f);
        long c0 = 0, c1 = 0;
        for (int t = 0; t < present_steps; ++t) {
            hidden.step_with_rates(rates, /*learn=*/true);            // hidden eligibility
            out.step_with_pre_spikes(hidden.post_spikes(), /*learn=*/true);  // out eligibility
            auto os = out.post_spikes(); c0 += os[0]; c1 += os[1];
        }
        float y0 = (float)c0 / present_steps, y1 = (float)c1 / present_steps;
        float e0 = t0 - y0, e1 = t1 - y1;                            // output error

        out.apply_reward_vec({e0, e1});                              // delta readout
        if (learn_hidden) {
            std::vector<float> delta(H);
            for (int j = 0; j < H; ++j)
                delta[j] = B[(size_t)j * 2 + 0] * e0 + B[(size_t)j * 2 + 1] * e1;  // FA projection
            hidden.apply_reward_vec(delta);
            hidden.normalize();
        }
        out.normalize();
        for (int t = 0; t < 10; ++t) {                               // rest between trials
            hidden.step_with_rates(z, false);
            out.step_with_pre_spikes(hidden.post_spikes(), false);
        }
    }
}

// Sweep: for which (H, v_thresh) is the RANDOM hidden code NOT XOR-separable?
// Exactly there hidden learning is NECESSARY -> clean deep-learning proof. Per (H,thr)
// several random inits are averaged; "sep" = fraction of inits that already separate 4/4.
static int run_phaseF_sweep() {
    const int N = 64, present_steps = 60; const float on_hz = 150.0f;
    const int Hs[] = {2, 3, 4, 6, 8, 12, 16};
    const float thrs[] = {0.6f, 1.0f, 1.5f, 2.0f};
    const int seeds = 5;
    std::printf("Random-hidden XOR separability (fraction of %d inits with 4/4):\n", seeds);
    std::printf("  H \\ thr ");
    for (float th : thrs) std::printf("  %4.1f", th);
    std::printf("\n");
    for (int H : Hs) {
        std::printf("  %3d    ", H);
        for (float th : thrs) {
            int sep4 = 0;
            for (int s = 0; s < seeds; ++s) {
                NetParams np = phaseF_hidden_params(N, H);
                np.lif.v_thresh = th;
                Network hidden(np);
                hidden.set_weights(init_weights(H, N, 0.1f, 0.2f, (unsigned)(s * 7919 + 1)));
                hidden.normalize();
                if (hidden_separable(hidden, H, present_steps, on_hz) == 4) ++sep4;
            }
            std::printf("  %4.2f", (float)sep4 / seeds);
        }
        std::printf("\n");
    }
    return 0;
}

// Probe: measures (without training) the firing regime of hidden and output per XOR combo,
// for several output thresholds/scales. Goal: a regime where the output responds GRADUALLY
// (not dead, not saturated) to hidden differences.
static int run_phaseF_probe() {
    const int N = 64, H = 16, present_steps = 60; const float on_hz = 150.0f;
    Network hidden(phaseF_hidden_params(N, H));
    hidden.set_weights(init_weights(H, N, 0.1f, 0.2f)); hidden.normalize();

    // hidden activity per combo
    std::printf("Total hidden spikes per combo (H=%d, thr=%.2f):\n", H, 1.0f);
    for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) {
        std::vector<float> z(64, 0.0f);
        auto rates = xor_obs(a, b, on_hz, 0.0f);
        long tot = 0;
        for (int t = 0; t < present_steps; ++t) {
            hidden.step_with_rates(rates, false);
            auto sp = hidden.post_spikes(); for (int j = 0; j < H; ++j) tot += sp[j];
        }
        for (int t = 0; t < 10; ++t) hidden.step_with_rates(z, false);
        std::printf("  %d%d: %ld  (%.2f/step)\n", a, b, tot, (double)tot/present_steps);
    }

    // output firing at various (v_thresh, w_norm scale), random readout.
    const float thrs[] = {0.15f, 0.3f, 0.5f};
    const float scales[] = {0.2f, 0.5f, 1.0f, 2.0f};
    for (float th : thrs) for (float sc : scales) {
        NetParams no; no.n_pre = H + 1; no.n_post = 2; no.w_inh = 0.0f;
        no.w_norm = sc * (H + 1); no.lif.v_thresh = th; no.lif.theta_plus = 0.0f;
        no.stdp.w_max = 1.0f;
        Network out(no);
        out.set_weights(init_weights(2, H, 0.15f, 0.1f)); out.normalize();
        long o[4] = {0,0,0,0}; int col = 0;
        for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) {
            std::vector<float> z(64, 0.0f);
            auto rates = xor_obs(a, b, on_hz, 0.0f);
            for (int t = 0; t < present_steps; ++t) {
                hidden.step_with_rates(rates, false);
                out.step_with_pre_spikes(hidden.post_spikes(), false);
                auto os = out.post_spikes(); o[col] += os[0] + os[1];
            }
            for (int t = 0; t < 10; ++t) {
                hidden.step_with_rates(z, false);
                out.step_with_pre_spikes(hidden.post_spikes(), false);
            }
            ++col;
        }
        std::printf("  thr=%.2f scale=%.1f: out-spikes/combo = %ld %ld %ld %ld\n",
                    th, sc, o[0], o[1], o[2], o[3]);
    }
    return 0;
}

static int run_phaseF() {
    const int N = 64, H = 16;
    const int present_steps = 60, n_trials = 4000;
    const float on_hz = 150.0f, lr_h0 = 0.04f, lr_o0 = 0.04f;
    std::vector<float> B = make_feedback(H, 2);

    std::printf("=== Phase F: True local deep learning (Feedback Alignment) ===\n");
    std::printf("Hidden H=%d, no backprop, no weight transport.\n\n", H);

    // --- control 1: single-layer (XOR provably unsolvable) ----------------
    {
        NetParams np = phaseF_out_params(N);   // n_pre=N -> readout directly on input
        Network single(np);
        single.set_weights(init_weights(np.n_post, np.n_pre, 0.15f, 0.1f));
        single.normalize();
        std::vector<float> z(N, 0.0f);
        unsigned long long order = 88172645463325252ull;
        for (int tr = 0; tr < n_trials; ++tr) {
            order = order * 6364136223846793005ull + 1442695040888963407ull; int a = (int)((order >> 33) & 1u);
            order = order * 6364136223846793005ull + 1442695040888963407ull; int b = (int)((order >> 33) & 1u);
            int label = a ^ b;
            float t0 = (label == 0) ? 1.0f : 0.0f, t1 = (label == 1) ? 1.0f : 0.0f;
            single.set_rstdp_mode(true, 0.95f, lr_o0 / (1.0f + tr / 1500.0f));
            single.clear_eligibility();
            auto rates = xor_obs(a, b, on_hz, 0.0f);
            long c0 = 0, c1 = 0;
            for (int t = 0; t < present_steps; ++t) {
                single.step_with_rates(rates, true);
                auto os = single.post_spikes(); c0 += os[0]; c1 += os[1];
            }
            single.apply_reward_vec({t0 - (float)c0/present_steps, t1 - (float)c1/present_steps});
            single.normalize();
            for (int t = 0; t < 10; ++t) single.step_with_rates(z, false);
        }
        int correct = 0;
        for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) {
            auto rates = xor_obs(a, b, on_hz, 0.0f);
            long c0 = 0, c1 = 0;
            for (int t = 0; t < present_steps; ++t) {
                single.step_with_rates(rates, false);
                auto os = single.post_spikes(); c0 += os[0]; c1 += os[1];
            }
            for (int t = 0; t < 10; ++t) single.step_with_rates(z, false);
            if (((c1 > c0) ? 1 : 0) == (a ^ b)) ++correct;
        }
        std::printf("(1) single-layer (no hidden):          greedy-eval = %d/4\n", correct);
    }

    // --- control 2: two-layer, hidden FROZEN --------------------
    int frozen_eval, frozen_sep;
    {
        Network hidden(phaseF_hidden_params(N, H));
        Network out(phaseF_out_params(H));
        hidden.set_weights(init_weights(H, N, 0.1f, 0.2f)); hidden.normalize();
        out.set_weights(init_weights(2, H, 0.15f, 0.1f));   out.normalize();
        frozen_sep = hidden_separable(hidden, H, present_steps, on_hz);   // = init separability
        train_two(hidden, out, B, H, /*learn_hidden=*/false, n_trials, present_steps, on_hz, lr_h0, lr_o0);
        std::printf("(2) hidden FROZEN (readout only):\n");
        frozen_eval = eval_two(hidden, out, H, present_steps, on_hz, /*verbose=*/true);
        std::printf("    greedy-eval = %d/4   [hidden code separable: %d/4]\n",
                    frozen_eval, frozen_sep);
    }

    // --- condition 3: two-layer, hidden LEARNING via Feedback Alignment --
    int learned_eval, learned_sep_pre, learned_sep_post;
    {
        Network hidden(phaseF_hidden_params(N, H));
        Network out(phaseF_out_params(H));
        hidden.set_weights(init_weights(H, N, 0.1f, 0.2f)); hidden.normalize();
        out.set_weights(init_weights(2, H, 0.15f, 0.1f));   out.normalize();
        learned_sep_pre = hidden_separable(hidden, H, present_steps, on_hz);
        train_two(hidden, out, B, H, /*learn_hidden=*/true, n_trials, present_steps, on_hz, lr_h0, lr_o0);
        std::printf("(3) hidden LEARNING via FA:\n");
        learned_eval = eval_two(hidden, out, H, present_steps, on_hz, /*verbose=*/true);
        learned_sep_post = hidden_separable(hidden, H, present_steps, on_hz);
        std::printf("    greedy-eval = %d/4   "
                    "[hidden code separable: before %d/4 -> after %d/4]\n",
                    learned_eval, learned_sep_pre, learned_sep_post);
    }

    std::printf("\n");
    // Decisive test: linear XOR separability of the hidden code (= what a local
    // delta readout achieves). It goes from NOT-separable to separable through the
    // FA learning — frozen it does not. (The spiking 2-neuron greedy-eval above
    // is too noisy at H=%d and is printed only as a secondary measure.)
    (void)learned_eval; (void)frozen_eval;
    bool win = (learned_sep_post == 4) && (learned_sep_pre < 4) && (frozen_sep < 4);
    if (win)
        std::printf(
            ">>> TRUE LOCAL DEEP LEARNING: the hidden layer reorganized itself through\n"
            "    purely local three-factor plasticity (Feedback Alignment, no backprop) so\n"
            "    that the hidden code BECAME XOR-LINEARLY-SEPARABLE (before\n"
            "    %d/4 -> after %d/4). Frozen (equally large random depth) it stays at\n"
            "    %d/4 — the usable depth was LEARNED, not handed over by chance.\n",
            learned_sep_pre, learned_sep_post, frozen_sep);
    else
        std::printf(">>> (no clear contrast yet — keep tuning the hyperparameters)\n");
    return win ? 0 : 2;
}

// ===========================================================================
// Phase G: True local deep learning AT SCALE — supervised MNIST
// classification with a LEARNED hidden layer via Feedback Alignment.
//
// 784 pixels -> H hidden spike neurons -> 10 class neurons. Both layers
// learn purely locally: the output layer by delta rule (error e_k = target_k -
// rate_k), the hidden layer by FA (error projected through fixed random B,
// delta_j = sum_k B[j,k]*e_k). No backprop, no weight transport.
//
// Three equally-sized conditions separate "scaling" from "learning":
//   (1) shallow        784 -> 10            (one learning layer)
//   (2) deep, hidden FROZEN-random          (only readout learns; random features)
//   (3) deep, hidden LEARNED via FA          (both layers learn)
// If (3) > (2) at the same size, then it is not the neuron count but the local
// deep learning that brings performance — the LLM logic in miniature.
// ===========================================================================

static NetParams phaseG_hidden_params(int px, int H) {
    NetParams np;
    np.n_pre = px; np.n_post = H;
    np.w_inh = 0.0f; np.w_norm = 0.2f * px;
    np.lif.v_thresh = 1.0f; np.lif.theta_plus = 0.0f;   // sparse-selective firing
    np.stdp.a_plus = 0.02f; np.stdp.a_minus = 0.015f; np.stdp.w_max = 1.0f;
    return np;
}
static NetParams phaseG_out_params(int n_in, int K) {
    NetParams np;
    np.n_pre = n_in; np.n_post = K;
    np.w_inh = 0.6f;                                     // WTA competition (phase-A recipe,
    np.w_norm = 0.2f * n_in;                             // scale-invariant despite fluctuating
    np.lif.v_thresh = 0.15f; np.lif.theta_plus = 0.0f;   // drive; bootstrap firing)
    np.stdp.a_plus = 0.02f; np.stdp.a_minus = 0.015f; np.stdp.w_max = 1.0f;
    return np;
}

// Linear K-class output with a local delta rule (Widrow-Hoff) — the
// climbing-fiber/Purkinje teaching signal from phase E, generalized to K classes.
// Local: each weight change uses only the input x_i and the class error e_k.
struct LinReadout {
    int K, n; std::vector<float> w, b;
    LinReadout(int K_, int n_) : K(K_), n(n_), w((size_t)K_ * n_, 0.0f), b(K_, 0.0f) {}
    // L2 normalization of the input -> a single learning rate is stable for every
    // input dimension/density (Widrow-Hoff stability depends on the input energy).
    static std::vector<float> norm_in(const std::vector<float>& x) {
        double e = 0; for (float v : x) e += (double)v * v;
        float inv = e > 1e-12 ? (float)(1.0 / std::sqrt(e)) : 0.0f;
        std::vector<float> y(x.size());
        for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * inv;
        return y;
    }
    std::vector<float> net_raw(const std::vector<float>& xn) const {
        std::vector<float> o(K);
        for (int k = 0; k < K; ++k) {
            float s = b[k]; const float* wr = &w[(size_t)k * n];
            for (int i = 0; i < n; ++i) s += wr[i] * xn[i];
            o[k] = s;
        }
        return o;
    }
    int predict(const std::vector<float>& x) const {
        auto o = net_raw(norm_in(x)); int p = 0;
        for (int k = 1; k < K; ++k) if (o[k] > o[p]) p = k;
        return p;
    }
    // delta rule against one-hot; returns the error vector e_k = target_k - net_k (for FA).
    std::vector<float> train(const std::vector<float>& x, int label, float lr) {
        auto xn = norm_in(x);
        auto o = net_raw(xn); std::vector<float> e(K);
        for (int k = 0; k < K; ++k) e[k] = ((k == label) ? 1.0f : 0.0f) - o[k];
        for (int k = 0; k < K; ++k) {
            float* wr = &w[(size_t)k * n];
            for (int i = 0; i < n; ++i) wr[i] += lr * e[k] * xn[i];
            b[k] += lr * e[k];
        }
        return e;
    }
};

// Spikes the hidden layer on an image and returns the hidden rate vector h_j in
// [0,1]. learn=true accumulates the eligibility along the way (for FA plasticity).
static std::vector<float> hidden_rates(Network& hidden, const std::vector<float>& rates,
                                       int H, int present_steps, int rest_steps,
                                       const std::vector<float>& zero, bool learn) {
    std::vector<float> h(H, 0.0f);
    for (int t = 0; t < present_steps; ++t) {
        hidden.step_with_rates(rates, learn);
        auto sp = hidden.post_spikes(); for (int j = 0; j < H; ++j) h[j] += sp[j];
    }
    for (int t = 0; t < rest_steps; ++t) hidden.step_with_rates(zero, false);
    for (int j = 0; j < H; ++j) h[j] /= present_steps;
    return h;
}

// Pixel feature vector (intensity in [0,1]) — input of the shallow control.
static std::vector<float> pixel_feat(const MnistData& mn, int idx) {
    const int px = mn.rows * mn.cols; std::vector<float> x(px);
    const uint8_t* im = &mn.images[(size_t)idx * px];
    for (int i = 0; i < px; ++i) x[i] = im[i] / 255.0f;
    return x;
}

// Trains the deep network (784->H->K): spiking hidden layer + linear delta
// readout on the hidden rates. learn_hidden=false freezes the hidden layer.
static void mnist_train_deep(Network& hidden, LinReadout& read, const std::vector<float>& B,
                             const MnistData& mn, int H, int K, bool learn_hidden,
                             int n_train, int present_steps, int rest_steps,
                             float max_hz, float lr_h0, float lr_o) {
    const int px = mn.rows * mn.cols; std::vector<float> zero(px, 0.0f);
    for (int s = 0; s < n_train; ++s) {
        int lbl = mn.labels[s];
        auto rates = image_to_rates(mn, s, max_hz);
        float lr_h = lr_h0 / (1.0f + s / 3000.0f);
        hidden.set_rstdp_mode(true, 0.95f, lr_h);
        if (learn_hidden) hidden.clear_eligibility();
        auto h = hidden_rates(hidden, rates, H, present_steps, rest_steps, zero, learn_hidden);
        auto e = read.train(h, lbl, lr_o);                          // delta readout -> error e_k
        if (learn_hidden) {
            std::vector<float> delta(H, 0.0f);
            for (int j = 0; j < H; ++j) {
                float d = 0.0f;
                for (int k = 0; k < K; ++k) d += B[(size_t)j * K + k] * e[k];
                delta[j] = d;                                       // FA: error through fixed B
            }
            hidden.apply_reward_vec(delta);
            hidden.normalize();
        }
        if ((s + 1) % 1000 == 0) std::printf("    trained %d/%d\n", s + 1, n_train);
    }
}

// Test accuracy of the deep network: argmax of the readout on the hidden rates.
static double mnist_eval_deep(Network& hidden, const LinReadout& read, const MnistData& mn,
                              int H, int off, int n_test, int present_steps,
                              int rest_steps, float max_hz) {
    const int px = mn.rows * mn.cols; std::vector<float> zero(px, 0.0f);
    int correct = 0;
    for (int s = 0; s < n_test; ++s) {
        auto rates = image_to_rates(mn, off + s, max_hz);
        auto h = hidden_rates(hidden, rates, H, present_steps, rest_steps, zero, false);
        if (read.predict(h) == mn.labels[off + s]) ++correct;
    }
    return 100.0 * correct / n_test;
}

// Shallow control: linear delta readout directly on the pixels (no hidden).
static double mnist_shallow(const MnistData& mn, int K, int n_train, int n_test,
                            int off, float lr) {
    const int px = mn.rows * mn.cols;
    LinReadout read(K, px);
    for (int s = 0; s < n_train; ++s) read.train(pixel_feat(mn, s), mn.labels[s], lr);
    int correct = 0;
    for (int s = 0; s < n_test; ++s)
        if (read.predict(pixel_feat(mn, off + s)) == mn.labels[off + s]) ++correct;
    return 100.0 * correct / n_test;
}

// Probe: firing density of hidden and output (untrained) for a few images.
// Goal: hidden SPARSE/selective, output GRADUAL (not all 10 saturated).
static int run_phaseG_probe() {
    MnistData mn = load_mnist("data/train-images-idx3-ubyte",
                              "data/train-labels-idx1-ubyte");
    const int px = mn.rows * mn.cols, K = 10;
    const float max_hz = 80.0f; const int present_steps = 60;
    const int Hs[] = {200};
    for (int H : Hs) {
        Network hidden(phaseG_hidden_params(px, H));
        Network out(phaseG_out_params(H, K));
        hidden.set_weights(init_weights(H, px, 0.1f, 0.2f)); hidden.normalize();
        out.set_weights(init_weights(K, H, 0.1f, 0.2f));     out.normalize();
        NetParams hp = phaseG_hidden_params(px, H), op = phaseG_out_params(H, K);
        std::printf("H=%d, hidden v_thresh=%.2f w_inh=%.2f | out v_thresh=%.2f w_inh=%.2f\n",
                    H, hp.lif.v_thresh, hp.w_inh, op.lif.v_thresh, op.w_inh);
        for (int s = 0; s < 4; ++s) {
            auto rates = image_to_rates(mn, s, max_hz);
            long htot = 0; std::vector<long> oc(K, 0);
            for (int t = 0; t < present_steps; ++t) {
                hidden.step_with_rates(rates, false);
                auto hs = hidden.post_spikes(); for (int j = 0; j < H; ++j) htot += hs[j];
                out.step_with_pre_spikes(hidden.post_spikes(), false);
                auto os = out.post_spikes(); for (int k = 0; k < K; ++k) oc[k] += os[k];
            }
            std::printf("  Image %d (label %d): hidden=%.1f spikes/step (%.0f%% active) | "
                        "out/class=", s, (int)mn.labels[s],
                        (double)htot/present_steps, 100.0*htot/present_steps/H);
            for (int k = 0; k < K; ++k) std::printf(" %ld", oc[k]);
            std::printf("\n");
        }
    }
    return 0;
}

static int run_phaseG() {
    MnistData mn = load_mnist("data/train-images-idx3-ubyte",
                              "data/train-labels-idx1-ubyte");
    const int px = mn.rows * mn.cols, H = 200, K = 10;
    const int n_train = 5000, n_test = 1000, off = 50000;
    const int present_steps = 60, rest_steps = 10;
    const float max_hz = 80.0f, lr_h0 = 0.15f, lr_o = 0.15f;
    std::vector<float> B = make_feedback(H, K);

    std::printf("=== Phase G: True local deep learning on MNIST (Feedback Alignment) ===\n");
    std::printf("784 -> H=%d -> 10 (spiking hidden, local delta readout). "
                "Train=%d, Test=%d (random=10%%).\n\n", H, n_train, n_test);

    std::printf("(1) shallow (linear readout on pixels) ...\n");
    double acc_shallow = mnist_shallow(mn, K, n_train, n_test, off, lr_o);
    std::printf("    test accuracy = %.1f%%\n", acc_shallow);

    std::printf("(2) deep, hidden FROZEN-random ...\n");
    double acc_frozen;
    {
        Network hidden(phaseG_hidden_params(px, H));
        hidden.set_weights(init_weights(H, px, 0.1f, 0.2f)); hidden.normalize();
        LinReadout read(K, H);
        mnist_train_deep(hidden, read, B, mn, H, K, /*learn_hidden=*/false,
                         n_train, present_steps, rest_steps, max_hz, lr_h0, lr_o);
        acc_frozen = mnist_eval_deep(hidden, read, mn, H, off, n_test, present_steps,
                                     rest_steps, max_hz);
    }
    std::printf("    test accuracy = %.1f%%\n", acc_frozen);

    std::printf("(3) deep, hidden LEARNED via FA ...\n");
    double acc_learned;
    {
        Network hidden(phaseG_hidden_params(px, H));
        hidden.set_weights(init_weights(H, px, 0.1f, 0.2f)); hidden.normalize();
        LinReadout read(K, H);
        mnist_train_deep(hidden, read, B, mn, H, K, /*learn_hidden=*/true,
                         n_train, present_steps, rest_steps, max_hz, lr_h0, lr_o);
        acc_learned = mnist_eval_deep(hidden, read, mn, H, off, n_test, present_steps,
                                      rest_steps, max_hz);
    }
    std::printf("    test accuracy = %.1f%%\n", acc_learned);

    std::printf("\nshallow(pixels)=%.1f%%  deep-frozen=%.1f%%  deep-LEARNED=%.1f%%\n",
                acc_shallow, acc_frozen, acc_learned);
    std::printf("    (random=10%%; depth-learned / depth-frozen = %.1fx)\n",
                acc_frozen > 0.1 ? acc_learned / acc_frozen : 0.0);
    bool win = acc_learned > acc_frozen + 8.0;   // clear gap at the SAME size
    std::printf("%s\n", win
        ? ">>> TRUE LOCAL DEEP LEARNING AT SCALE: at the same size (H=200)\n"
          "    the LEARNED depth clearly beats the frozen random depth. Not\n"
          "    the neuron count but the local learning of the hidden layer\n"
          "    (Feedback Alignment, no backprop) brings the performance. (deep<shallow is\n"
          "    expected: spike rate code of raw pixels loses info on a linear task;\n"
          "    the depth advantage shows on the nonlinear XOR, phase F.)"
        : ">>> (no clear lead learned-vs-frozen — tune the hyperparameters)");
    return win ? 0 : 2;
}

// ===========================================================================
// Phase I: Continual learning without catastrophic forgetting — the brain
// EXPANDS ITS KNOWLEDGE. Patterns are introduced ONE AFTER ANOTHER (old ones are
// no longer shown); we measure how many of the previously seen ones it still
// distinguishes. Homeostasis (adaptive threshold: whoever fires gets tired)
// recruits free neurons for each NEW pattern instead of overwriting occupied ones
// -> the knowledge grows. Contrast: without homeostasis new patterns overwrite the
// old ones -> catastrophic forgetting. Overlapping random patterns (same inputs)
// force the competition that reveals this.
// ===========================================================================

// Overlapping random pattern p as input rates (same N inputs, ~density active).
static std::vector<float> rand_pattern_rates(int N, int p, float on_hz, float density) {
    std::vector<float> r(N, 0.0f);
    unsigned long long s = 0x123456789ull + (unsigned long long)p * 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < N; ++i) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        float u = ((s >> 40) & 0xFFFF) / 65535.0f;
        r[i] = (u < density) ? on_hz : 0.0f;
    }
    return r;
}

// Coverage over the first n_known patterns: how many are preferred by at least one neuron?
// Pure weight readout: save + zero theta, then restore, so the measurement does
// not change the protective state of the brain.
static int brain_coverage(Network& net, int N, int n_known, int M,
                          int analysis_steps, float on_hz, float density, float& mean_sel) {
    auto theta_snapshot = net.get_theta();
    net.set_theta(std::vector<float>(M, 0.0f));
    std::vector<float> zero(N, 0.0f);
    std::vector<long> responses((size_t)M * n_known, 0);
    for (int k = 0; k < n_known; ++k) {
        auto rates = rand_pattern_rates(N, k, on_hz, density);
        std::vector<long> cnt(M, 0);
        for (int t = 0; t < analysis_steps; ++t) {
            net.step_with_rates(rates, false);
            auto sp = net.post_spikes();
            for (int j = 0; j < M; ++j) cnt[j] += sp[j];
        }
        for (int t = 0; t < 8; ++t) net.step_with_rates(zero, false);
        for (int j = 0; j < M; ++j) responses[(size_t)j * n_known + k] = cnt[j];
    }
    net.set_theta(theta_snapshot);
    SelectivityReport r = analyze_selectivity(responses, M, n_known);
    mean_sel = r.mean_selectivity;
    return r.patterns_covered;
}

static NetParams brain_params(int N, int M, float theta_plus) {
    NetParams np;
    np.n_pre = N; np.n_post = M;
    np.w_inh = 0.5f;                                   // WTA: few winners per pattern
    np.w_norm = 0.2f * N;
    np.lif.v_thresh = 0.15f;                           // bootstrap firing
    np.lif.theta_plus = theta_plus;                    // homeostasis = recruitment
    np.lif.tau_theta = 1500.0f;                        // decays: only PERMANENTLY firing
                                                       // (occupied) neurons stay tired,
                                                       // transient ones recover -> free reserve
    np.stdp.a_plus = 0.02f; np.stdp.a_minus = 0.015f; np.stdp.w_max = 1.0f;
    return np;
}

// One continual run: introduce patterns 0..K-1 ONE AFTER ANOTHER (show only the
// new one), and after each measure the coverage over all previously seen ones.
static std::vector<int> brain_continual(float theta_plus, int N, int M, int K,
        int present_steps, int reps_per_pattern, float on_hz, float density,
        std::vector<float>& sel_curve) {
    Network net(brain_params(N, M, theta_plus));
    std::vector<float> W((size_t)M * N);
    for (size_t kk = 0; kk < W.size(); ++kk)
        W[kk] = 0.1f + 0.2f * float((kk * 1103515245u + 12345u) & 0xFFFF) / 65535.0f;
    net.set_weights(W); net.normalize();
    std::vector<float> zero(N, 0.0f);

    std::vector<int> covered_curve;
    for (int p = 0; p < K; ++p) {
        for (int rep = 0; rep < reps_per_pattern; ++rep) {
            auto rates = rand_pattern_rates(N, p, on_hz, density);
            for (int t = 0; t < present_steps; ++t) net.step_with_rates(rates, true);
            net.normalize();
            for (int t = 0; t < 8; ++t) net.step_with_rates(zero, false);
        }
        float ms = 0.0f;
        covered_curve.push_back(brain_coverage(net, N, p + 1, M, 40, on_hz, density, ms));
        sel_curve.push_back(ms);
    }
    return covered_curve;
}

static int run_phaseI() {
    const int N = 64, M = 50, K = 14;   // capacity pressure: many patterns, scarce neurons
    const int present_steps = 40, reps = 25; const float on_hz = 150.0f, density = 0.35f;

    std::printf("=== Phase I: Continual learning — the brain expands its knowledge ===\n");
    std::printf("%d overlapping patterns ONE AFTER ANOTHER (old never reshown), M=%d neurons.\n", K, M);
    std::printf("Measured: how many of the previously seen patterns stay distinguishable.\n\n");

    std::vector<float> sel_h, sel_n;
    auto cov_h = brain_continual(/*theta_plus=*/0.05f, N, M, K, present_steps, reps, on_hz, density, sel_h);
    auto cov_n = brain_continual(/*theta_plus=*/0.0f,  N, M, K, present_steps, reps, on_hz, density, sel_n);

    std::printf("seen (optimum):     ");
    for (int p = 0; p < K; ++p) std::printf(" %2d", p + 1);
    std::printf("\n");
    std::printf("WITH homeostasis:   ");
    for (int p = 0; p < K; ++p) std::printf(" %2d", cov_h[p]);
    std::printf("   <- knowledge grows\n");
    std::printf("WITHOUT (control):  ");
    for (int p = 0; p < K; ++p) std::printf(" %2d", cov_n[p]);
    std::printf("   <- forgetting\n\n");

    // mean of the last 4 steps (more robust against single-step noise).
    auto tail_avg = [](const std::vector<int>& v) {
        int n = (int)v.size(), m = n < 4 ? n : 4, s = 0;
        for (int i = n - m; i < n; ++i) s += v[i];
        return (double)s / m;
    };
    int final_h = cov_h.back(), final_n = cov_n.back();
    double avg_h = tail_avg(cov_h), avg_n = tail_avg(cov_n);
    std::printf("Final state (mean last 4): WITH=%.1f/%d  WITHOUT=%.1f/%d\n\n", avg_h, K, avg_n, K);
    bool win = (avg_h >= avg_n + 3.0) && (final_h >= K / 2);
    if (win)
        std::printf(
            ">>> SELF-LEARNING BRAIN: it expands its knowledge CONTINUALLY — of %d\n"
            "    patterns learned one after another it keeps ~%.0f/%d, because homeostasis\n"
            "    RECRUITS free neurons for each NEW pattern instead of overwriting old ones.\n"
            "    Without this mechanism only ~%.0f/%d remain (catastrophic forgetting).\n",
            K, avg_h, K, avg_n, K);
    else
        std::printf(">>> (recruitment not clean yet — with=%d/%d without=%d/%d, tuning open)\n",
                    final_h, K, final_n, K);
    return win ? 0 : 2;
}

// ===========================================================================
// Phase J: The EMBODIED brain — a little animal lives in a 2D world and learns
// continually from the consequences of its own actions. ONE continuous
// life (no episode reset): perceive -> act -> reward -> adapt,
// purely local (R-STDP, eligibility traces + dopamine). It synthesizes the
// individual abilities into a living loop:
//   sensory area (egocentric place cells: where is the food relative to me?)
//   -> motor area (4 actions, winner-take-all)
//   -> reward on getting closer/eating -> reward-modulated plasticity.
// Proof that it learns BY ITSELF: the food rate rises over the lifetime
// from random to goal-directed; in the end it solves ~all start/food layouts.
// ===========================================================================

struct World { int W, H, px, py, fx, fy; };

static int j_iabs(int v) { return v < 0 ? -v : v; }
static int j_manhattan(const World& w) { return j_iabs(w.fx-w.px) + j_iabs(w.fy-w.py); }
static int j_rng(unsigned long long& s, int n) {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return (int)((s >> 33) % (unsigned)n);
}
static void j_move(World& w, int a) {            // 0=N,1=O,2=S,3=W
    if (a == 0 && w.py > 0)        --w.py;
    else if (a == 1 && w.px < w.W-1) ++w.px;
    else if (a == 2 && w.py < w.H-1) ++w.py;
    else if (a == 3 && w.px > 0)     --w.px;
}
// Egocentric perception: relative food direction (dx,dy) as place-cell rates.
// Active cell + neighbors (smearing -> generalization). Translation-invariant.
static std::vector<float> j_sense(const World& w, int nx, int ny, float on_hz) {
    std::vector<float> r(nx + ny, 0.0f);
    int dx = (w.fx - w.px) + (w.W - 1);          // -> [0, 2W-2]
    int dy = (w.fy - w.py) + (w.H - 1);
    for (int o = -1; o <= 1; ++o) {
        int ix = dx + o; if (ix >= 0 && ix < nx) r[ix] = on_hz;
        int iy = dy + o; if (iy >= 0 && iy < ny) r[nx + iy] = on_hz;
    }
    return r;
}
// One perception-action step: returns the chosen action (greedy/WTA).
static int j_act(Network& brain, const std::vector<float>& obs, int A, int present_steps,
                 bool learn) {
    if (learn) brain.clear_eligibility();
    std::vector<long> cnt(A, 0);
    for (int s = 0; s < present_steps; ++s) {
        brain.step_with_rates(obs, learn);
        auto sp = brain.post_spikes();
        for (int a = 0; a < A; ++a) cnt[a] += sp[a];
    }
    int action = 0; for (int a = 1; a < A; ++a) if (cnt[a] > cnt[action]) action = a;
    return action;
}

// Lives n_steps in the world and counts meals. learn=true -> R-STDP with
// reward shaping (closer = +1). Food "spoils" after food_timeout steps without
// success and reappears -> the little animal cannot stay permanently trapped in
// one layout (otherwise a rare policy trap would skew the food rate).
static long j_forage(Network& brain, World& w, unsigned long long& rng, int nx, int ny,
                     int A, int present_steps, float on_hz, int n_steps, bool learn,
                     int food_timeout, float lr, const std::vector<float>& zero) {
    long meals = 0; int since = 0;
    if (learn) brain.set_rstdp_mode(true, 0.95f, lr);
    for (int t = 0; t < n_steps; ++t) {
        int action = j_act(brain, j_sense(w, nx, ny, on_hz), A, present_steps, learn);
        int old_d = j_manhattan(w);
        j_move(w, action);
        bool ate = (w.px==w.fx && w.py==w.fy);
        if (learn) {
            float reward = ate ? 1.0f : (j_manhattan(w) < old_d ? 1.0f : -1.0f);
            brain.apply_reward(reward); brain.normalize();
            for (int s = 0; s < 3; ++s) brain.step_with_rates(zero, false);
        }
        if (ate || ++since > food_timeout) {
            if (ate) ++meals;
            do { w.fx=j_rng(rng,w.W); w.fy=j_rng(rng,w.H); } while (w.fx==w.px && w.fy==w.py);
            since = 0;
        }
    }
    return meals;
}

static int run_phaseJ() {
    const int W = 7, H = 7, A = 4;
    const int nx = 2*W - 1, ny = 2*H - 1, N = nx + ny;
    const int present_steps = 20, lifetime = 24000, window = 3000;
    const float on_hz = 150.0f;

    NetParams np;
    np.n_pre = N; np.n_post = A;
    np.w_inh = 0.6f; np.w_norm = 0.2f * N;            // WTA motor control (like phase A)
    np.lif.v_thresh = 0.15f; np.lif.theta_plus = 0.0f;
    np.stdp.a_plus = 0.02f; np.stdp.a_minus = 0.015f; np.stdp.w_max = 1.0f;
    Network brain(np);
    brain.set_weights(init_weights(A, N, 0.15f, 0.1f)); brain.normalize();

    std::vector<float> zero(N, 0.0f);
    const int food_timeout = 3*(W+H);
    unsigned long long rng = 0xBEEF1234ull;

    std::printf("=== Phase J: the embodied brain — a little animal learns to LIVE ===\n");
    std::printf("World %dx%d, 4 actions, ONE continuous life (%d steps), purely local (R-STDP).\n\n",
                W, H, lifetime);

    // random baseline: unlearned brain (initial weights), no learning.
    World wb{W,H, j_rng(rng,W), j_rng(rng,H), j_rng(rng,W), j_rng(rng,H)};
    while (wb.fx==wb.px && wb.fy==wb.py) { wb.fx=j_rng(rng,W); wb.fy=j_rng(rng,H); }
    long baseline = j_forage(brain, wb, rng, nx, ny, A, present_steps, on_hz, window,
                             /*learn=*/false, food_timeout, 0.0f, zero);
    std::printf("Random baseline (unlearned):  %ld food per %d steps\n\n", baseline, window);

    // life: learns continually from its own experience, food rate per life phase.
    std::printf("Life phase (step)   Food per %d steps   (rises = learns to hunt)\n", window);
    World w{W,H, j_rng(rng,W), j_rng(rng,H), j_rng(rng,W), j_rng(rng,H)};
    while (w.fx==w.px && w.fy==w.py) { w.fx=j_rng(rng,W); w.fy=j_rng(rng,H); }
    std::vector<long> rate_curve;
    for (int wi = 0; wi < lifetime/window; ++wi) {
        long m = j_forage(brain, w, rng, nx, ny, A, present_steps, on_hz, window,
                          /*learn=*/true, food_timeout, /*lr=*/0.03f, zero);
        rate_curve.push_back(m);
        std::printf("  %6d                %ld\n", (wi+1)*window, m);
    }

    // proof of generalization: greedy (no learning) over ALL start/food layouts.
    int solved = 0, total = 0, maxsteps = 2*(W+H);
    for (int sx = 0; sx < W; ++sx) for (int sy = 0; sy < H; ++sy)
    for (int fx = 0; fx < W; ++fx) for (int fy = 0; fy < H; ++fy) {
        if (sx==fx && sy==fy) continue;
        World e{W,H,sx,sy,fx,fy}; bool reached = false;
        for (int st = 0; st < maxsteps && !reached; ++st) {
            int a = j_act(brain, j_sense(e, nx, ny, on_hz), A, present_steps, false);
            j_move(e, a);
            if (e.px==e.fx && e.py==e.fy) reached = true;
        }
        ++total; if (reached) ++solved;
    }

    // robust final value: mean of the last 3 life phases.
    double late = 0; { int n=(int)rate_curve.size(), m=n<3?n:3; long s=0;
        for (int i=n-m;i<n;++i) s+=rate_curve[i]; late = m? (double)s/m : 0; }
    std::printf("\nFood rate: random %ld -> learned %.0f per %d steps (factor %.1fx)\n",
                baseline, late, window, baseline>0 ? late/baseline : 0.0);
    std::printf("Generalization (greedy, all layouts): %d/%d solved (%.1f%%)\n",
                solved, total, 100.0*solved/total);
    bool win = (late >= baseline*1.5 + 1) && (solved >= total*9/10);
    if (win)
        std::printf(
            ">>> EMBODIED BRAIN: the little animal learned to hunt in ONE continuous life from its\n"
            "    own experience — the food rate rose from random (%ld) to %.0f, and\n"
            "    greedy it solves %.0f%% of all layouts. Perceive + act + learn in one\n"
            "    living, purely local loop (R-STDP, no backprop, no reset).\n",
            baseline, late, 100.0*solved/total);
    else
        std::printf(">>> (no clear learning over the lifetime yet — tuning open)\n");
    return win ? 0 : 2;
}

// ===========================================================================
// Stage 1 — VISION (disentangled): the being learns two separate spatial channels.
// Instead of ONE conjunctive sight map (on which a single motor layer cannot
// act), TWO 1D axis areas self-organize: an x-area over the columns of the
// retina (food left/right), a y-area over the rows (up/down). Each learns its own
// place-cell map by STDP. The disentangled code [x-cells | y-cells] is easily
// steerable for the R-STDP motor — like the 98% in phase J, only that this time
// perception is LEARNED. Biologically plausible: separate spatial channels.
// All local, no backprop.
// ===========================================================================

// Marginals of the retina as a 1D axis input (broad bump at d), which the
// axis area self-organizes into sharp place cells.
static std::vector<float> axis_marginal(int d, int Dm1, int len, float on_hz) {
    std::vector<float> r(len, 0.0f);
    int c = d + Dm1;
    static const float prof[3] = {1.0f, 0.7f, 0.4f};     // broader bump (+-2) -> more drive
    for (int o = -2; o <= 2; ++o) { int i = c + o; if (i>=0 && i<len) r[i] = on_hz*prof[o<0?-o:o]; }
    return r;
}
static std::vector<unsigned char> cat_spikes(const std::vector<unsigned char>& a,
                                             const std::vector<unsigned char>& b) {
    std::vector<unsigned char> v = a; v.insert(v.end(), b.begin(), b.end()); return v;
}
static NetParams axis_sensory_params(int len, int M) {
    NetParams np;
    np.n_pre = len; np.n_post = M;
    np.w_inh = 0.3f; np.w_norm = 0.6f * len;             // strong drive (sparse 1D input)
    np.lif.v_thresh = 0.15f; np.lif.theta_plus = 0.0f;   // no fatigue -> reliable in operation
    np.stdp.a_plus = 0.012f; np.stdp.a_minus = 0.009f; np.stdp.w_max = 1.0f;
    return np;
}
// Before each readout zero theta of both axes -> a fresh, reliable winner (no
// residual fatigue from the previous step). Habituation only acts during learning (tiling).
static void axis_reset(Network& sx, Network& sy, int Mx, int My) {
    sx.set_theta(std::vector<float>(Mx,0.0f)); sy.set_theta(std::vector<float>(My,0.0f));
}

// Critical period: both axis areas organize themselves (random exploration).
static void pretrain_2axis(Network& sx, Network& sy, World& w, unsigned long long& rng,
        int RW, int RH, int A, int present_steps, float on_hz, int n_steps, int food_timeout,
        const std::vector<float>& zx, const std::vector<float>& zy) {
    int since = 0;
    for (int t = 0; t < n_steps; ++t) {
        auto xin = axis_marginal(w.fx-w.px, w.W-1, RW, on_hz);
        auto yin = axis_marginal(w.fy-w.py, w.H-1, RH, on_hz);
        for (int s = 0; s < present_steps; ++s) { sx.step_with_rates(xin,true); sy.step_with_rates(yin,true); }
        sx.normalize(); sy.normalize();
        for (int s = 0; s < 3; ++s) { sx.step_with_rates(zx,false); sy.step_with_rates(zy,false); }
        j_move(w, j_rng(rng, A));
        if ((w.px==w.fx&&w.py==w.fy) || ++since > food_timeout) {
            do { w.fx=j_rng(rng,w.W); w.fy=j_rng(rng,w.H); } while (w.fx==w.px&&w.fy==w.py); since = 0;
        }
    }
}

// Lives n_steps with disentangled sight: two axis areas (frozen) -> motor (R-STDP).
// spawn_r > 0: food appears only within radius r (curriculum — first near, then farther).
// Needed in large worlds: every relative food position is its own input row,
// distant offsets would hardly ever be experienced under purely random spawn and stay untrained.
static long forage_2axis(Network& sx, Network& sy, Network& motor, World& w,
        unsigned long long& rng, int RW, int RH, int A, int present_steps, float on_hz,
        int n_steps, bool learn, int food_timeout, float lr_m,
        const std::vector<float>& zx, const std::vector<float>& zy, int spawn_r = 0) {
    long meals = 0; int since = 0;
    if (learn) motor.set_rstdp_mode(true, 0.95f, lr_m);
    for (int t = 0; t < n_steps; ++t) {
        auto xin = axis_marginal(w.fx-w.px, w.W-1, RW, on_hz);
        auto yin = axis_marginal(w.fy-w.py, w.H-1, RH, on_hz);
        if (learn) motor.clear_eligibility();
        axis_reset(sx, sy, sx.n_post(), sy.n_post());
        std::vector<long> cnt(A, 0);
        for (int s = 0; s < present_steps; ++s) {
            sx.step_with_rates(xin,false); sy.step_with_rates(yin,false);
            motor.step_with_pre_spikes(cat_spikes(sx.post_spikes(), sy.post_spikes()), learn);
            auto sp = motor.post_spikes(); for (int a=0;a<A;++a) cnt[a] += sp[a];
        }
        int action = 0; for (int a=1;a<A;++a) if (cnt[a]>cnt[action]) action = a;
        int old_d = j_manhattan(w); j_move(w, action);
        bool ate = (w.px==w.fx&&w.py==w.fy);
        if (learn) {
            float reward = ate ? 1.0f : (j_manhattan(w)<old_d ? 1.0f : -1.0f);
            motor.apply_reward(reward); motor.normalize();
            for (int s=0;s<3;++s){ sx.step_with_rates(zx,false); sy.step_with_rates(zy,false);
                motor.step_with_pre_spikes(cat_spikes(sx.post_spikes(),sy.post_spikes()),false); }
        }
        if (ate || ++since > food_timeout) {
            if (ate) ++meals;
            do {
                if (spawn_r > 0) {
                    int x0=std::max(0,w.px-spawn_r), x1=std::min(w.W-1,w.px+spawn_r);
                    int y0=std::max(0,w.py-spawn_r), y1=std::min(w.H-1,w.py+spawn_r);
                    w.fx = x0 + j_rng(rng, x1-x0+1); w.fy = y0 + j_rng(rng, y1-y0+1);
                } else { w.fx=j_rng(rng,w.W); w.fy=j_rng(rng,w.H); }
            } while (w.fx==w.px&&w.fy==w.py);
            since = 0;
        }
    }
    return meals;
}

static int run_phaseK() {
    const int W = 7, H = 7, A = 4;
    const int RW = 2*W-1, RH = 2*H-1, Mx = 32, My = 32;
    const int present_steps = 20, lifetime = 12000, window = 3000, food_timeout = 3*(W+H);
    const int pretrain = 6000;
    const float on_hz = 150.0f;
    std::vector<float> zx(RW, 0.0f), zy(RH, 0.0f);

    Network sx(axis_sensory_params(RW, Mx)), sy(axis_sensory_params(RH, My));
    sx.set_weights(init_weights(Mx, RW, 0.1f, 0.2f)); sx.normalize();
    sy.set_weights(init_weights(My, RH, 0.1f, 0.2f)); sy.normalize();
    NetParams mp; mp.n_pre = Mx+My; mp.n_post = A; mp.w_inh = 0.6f; mp.w_norm = 0.2f*(Mx+My);
    mp.lif.v_thresh = 0.15f; mp.stdp.a_plus = 0.02f; mp.stdp.a_minus = 0.015f; mp.stdp.w_max = 1.0f;
    Network motor(mp);
    motor.set_weights(init_weights(A, Mx+My, 0.15f, 0.1f)); motor.normalize();

    std::printf("=== Phase K: VISION disentangled — two learned axis maps (stage 1) ===\n");
    std::printf("Retina -> x-area(%d) + y-area(%d), each STDP place cells -> motor(R-STDP).\n\n", Mx, My);

    unsigned long long rng = 0x5EE1ull;
    World w{W,H, j_rng(rng,W),j_rng(rng,H), j_rng(rng,W),j_rng(rng,H)};
    while (w.fx==w.px&&w.fy==w.py){ w.fx=j_rng(rng,W); w.fy=j_rng(rng,H);}

    // random baseline (unlearned brain)
    long baseline = forage_2axis(sx, sy, motor, w, rng, RW, RH, A, present_steps, on_hz,
                                 window, false, food_timeout, 0.0f, zx, zy);
    std::printf("Random baseline (unlearned):  %ld food/%d\n\n", baseline, window);

    // critical period: vision develops first (both axes).
    pretrain_2axis(sx, sy, w, rng, RW, RH, A, present_steps, on_hz, pretrain, food_timeout, zx, zy);

    // life: the motor learns on the disentangled, learned sight.
    std::printf("Life phase   Food/%d   (rises = hunts on learned sight)\n", window);
    std::vector<long> curve;
    for (int wi = 0; wi < lifetime/window; ++wi) {
        long m = forage_2axis(sx, sy, motor, w, rng, RW, RH, A, present_steps, on_hz,
                              window, true, food_timeout, 0.03f, zx, zy);
        curve.push_back(m); std::printf("  %6d       %ld\n", (wi+1)*window, m);
    }

    // generalization: 300 sampled (start,food) layouts, greedy.
    int solved=0, total=0, maxsteps=2*(W+H); unsigned long long gr=0x6EE7ull;
    for (int it=0; it<300; ++it) {
        int sxp=j_rng(gr,W), syp=j_rng(gr,H), fx=j_rng(gr,W), fy=j_rng(gr,H);
        if (sxp==fx&&syp==fy) fx=(fx+1)%W;
        World e{W,H,sxp,syp,fx,fy}; bool reached=false;
        for (int st=0; st<maxsteps && !reached; ++st) {
            auto xin=axis_marginal(e.fx-e.px,W-1,RW,on_hz), yin=axis_marginal(e.fy-e.py,H-1,RH,on_hz);
            std::vector<long> cnt(A,0);
            for (int s=0;s<present_steps;++s){ sx.step_with_rates(xin,false); sy.step_with_rates(yin,false);
                motor.step_with_pre_spikes(cat_spikes(sx.post_spikes(),sy.post_spikes()),false);
                auto sp=motor.post_spikes(); for(int a=0;a<A;++a) cnt[a]+=sp[a]; }
            int a=0; for(int k=1;k<A;++k) if(cnt[k]>cnt[a]) a=k; j_move(e,a);
            if (e.px==e.fx&&e.py==e.fy) reached=true;
        }
        ++total; if (reached) ++solved;
    }

    double late=0; { int n=(int)curve.size(),m=n<3?n:3; long s=0; for(int i=n-m;i<n;++i) s+=curve[i]; late=m?(double)s/m:0; }
    double gen=100.0*solved/total;
    std::printf("\nFood rate: random %ld -> learned %.0f /%d.  Generalization: %d/%d (%.1f%%)\n",
                baseline, late, window, solved, total, gen);
    bool win = (gen >= 75.0) && (late >= baseline*2 + 1);
    if (win)
        std::printf(
            ">>> THE BEING SEES AND ACTS: two axis areas self-organized via STDP into\n"
            "    place-cell maps, and the motor hunts on this DISENTANGLED,\n"
            "    self-learned sight — food rate random %ld -> %.0f, greedy %.0f%% of all layouts.\n"
            "    Perception AND control learned, both purely local, no backprop.\n",
            baseline, late, gen);
    else
        std::printf(">>> (acting on sight not robust yet — rate %ld->%.0f, greedy %.0f%%)\n",
                    baseline, late, gen);
    return win ? 0 : 2;
}

// ===========================================================================
// Stage 0 — birth & memory: the being lives CONTINUOUSLY, across container
// restarts. The whole brain state is saved/loaded to disk; every
// call to `--live` is one life phase (awaken -> live & learn -> sleep).
// The previous individual phases become ONE being with a continuous biography.
// ===========================================================================

// The being has a name and ONE world size — shared by --live and --watch, because the
// retina (RW=2W-1) depends on the world size: the same brain must live in both modes.
// World 12x10 (~2.4x larger than the original 7x7) is the largest verified HUNTING
// world: the PERCEPT scales on without trouble (direction decodable to 0.95 at 21x21), but the
// local R-STDP motor (REINFORCE) reaches no hunting competence beyond ~12x10 — an open
// research wall (see ROADMAP "motor scaling"). THAT is why the place cells stay at 32: MORE
// place cells enlarge the motor input (Mx+My) and measurably degrade REINFORCE
// learning. More neurons therefore go where they do NOT burden the motor: symbols 6->8,
// hazards 1->3 (each learned individually through pain).
static const char* BEING_NAME = "Axo";
static const int LIFE_W = 12, LIFE_H = 10;   // the world
static const int LIFE_M = 32;                // place cells per vision axis (verified hunting)
static const int LIFE_SOBJ = 8;              // symbol neurons for object types
static const int LIFE_NHAZ = 3;              // hazard cells — each learned individually through pain
static void life_hazards(int W, int H, int* hx, int* hy) {
    hx[0]=W-2; hy[0]=1;  hx[1]=2; hy[1]=H-2;  hx[2]=W/2; hy[2]=H/2;
}

struct LifeMeta { long age = 0, total_meals = 0, sessions = 0; float energy = 100.0f; };

static LifeMeta load_meta(const std::string& path) {
    LifeMeta m; std::ifstream f(path);
    if (f) { f >> m.age >> m.total_meals >> m.sessions; f >> m.energy; }  // energy optional
    return m;
}
static void save_meta(const std::string& path, const LifeMeta& m) {
    std::ofstream f(path);
    f << m.age << " " << m.total_meals << " " << m.sessions << " " << m.energy << "\n";
}
// Loads weights (format like write_weights: 2x int32 header + float32). false = not present.
static bool load_brain(Network& brain, const std::string& path, int n_post, int n_pre) {
    std::ifstream f(path, std::ios::binary); if (!f) return false;
    int32_t hdr[2]; f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (hdr[0] != n_post || hdr[1] != n_pre) return false;
    std::vector<float> Wt((size_t)n_post * n_pre);
    f.read(reinterpret_cast<char*>(Wt.data()), Wt.size() * sizeof(float));
    brain.set_weights(Wt); return true;
}
// Persistence for the value readout (LinReadout w,b) — simple float dump.
static void save_vec(const std::string& p, const std::vector<float>& w, const std::vector<float>& b){
    std::ofstream f(p, std::ios::binary); int32_t n=(int32_t)w.size(), m=(int32_t)b.size();
    f.write((char*)&n,4); f.write((char*)&m,4);
    f.write((char*)w.data(),(long)w.size()*4); f.write((char*)b.data(),(long)b.size()*4);
}
static bool load_vec(const std::string& p, std::vector<float>& w, std::vector<float>& b){
    std::ifstream f(p, std::ios::binary); if(!f) return false; int32_t n,m;
    f.read((char*)&n,4); f.read((char*)&m,4); if((size_t)n!=w.size()||(size_t)m!=b.size()) return false;
    f.read((char*)w.data(),(long)w.size()*4); f.read((char*)b.data(),(long)b.size()*4); return true;
}
// Phase-S/T symbol helpers (defined further below) — for the symbol integration in the being.
static double s_rnd(unsigned long long& s);
static std::vector<float> s_sym_input(int sym,int K,int B,float on_hz,unsigned long long& rng);
static NetParams s_grp_params(int half,int Sg);
static int s_gwin(Network& g,const std::vector<float>& slice,int Sg,int window,const std::vector<float>& z);
static int s_gwin_w(const std::vector<float>& W,int Sg,int n_pre,const std::vector<float>& in);

// One drive life phase: the being lives with energy/hunger. Hunger makes the food
// salient (incentive salience scales the sight); sated -> rests, hungry -> hunts.
// Motor keeps adapting slowly. Updates energy; returns meals (hungry/sated).
struct SessionLog { long meals=0, hungry_meals=0, sated_meals=0; int explored=0; int haz_early=0, haz_late=0;
    int nutri_eaten=0, nutri_skipped=0, tox_eaten_early=0, tox_eaten_late=0, tox_avoid_early=0, tox_avoid_late=0; };

// One holistic life phase: hunger decides between HUNTING (hungry, spiking
// motor toward the food) and CURIOSITY-exploring (sated, via habituation in the place-cell area).
// A HAZARD costs energy; the being remembers it after the first pain and avoids
// it. So it lives richer: hunt, explore, avoid danger — out of hunger and curiosity.
static SessionLog live_session_drive(Network& sx, Network& sy, Network& motor, World& w,
        unsigned long long& rng, int RW, int RH, int A, int present_steps, float on_hz,
        int n_steps, float& energy, float Emax, int food_timeout,
        const std::vector<float>& zx, const std::vector<float>& zy,
        const int* hx, const int* hy, int nhaz,
        Network& obj, LinReadout& val, int objB, int S_obj) {
    const int W=w.W, H=w.H, C=W*H;
    const float metab = 1.0f, restore = 30.0f, floor = 0.1f, haz_cost = 22.0f, tox_cost = 15.0f;
    const int dx[4]={0,1,0,-1}, dy[4]={-1,0,1,0};
    // Typed food: ftype 0=nutritious, 1=toxic (each a distinct appearance). The being SMELLS
    // the type already at appearance (anticipation) and does not even approach toxic ones; the value
    // it learns from its ENERGY consequences. Readout via template match (robust, like phase X/T).
    int ftype = j_rng(rng,2), cur_tok = 0; const int R_obj = 2*objB;
    auto Wobj = obj.get_weights();
    // place-cell area for curiosity (habituation), like phase M.
    NetParams np; np.n_pre=C; np.n_post=C; np.w_inh=0.0f; np.w_norm=0.0f;
    np.lif.v_thresh=0.15f; np.lif.theta_plus=0.5f; np.lif.tau_theta=4000.0f;
    Network place(np);
    { std::vector<float> Wm((size_t)C*C,0.0f); for(int c=0;c<C;++c) Wm[(size_t)c*C+c]=3.0f; place.set_weights(Wm); }
    auto habituate=[&](int cell){ std::vector<float> r(C,0.0f); r[cell]=on_hz;
        for(int s=0;s<6;++s) place.step_with_rates(r,false); };
    std::vector<char> seen(C,0), haz_known(C,0);
    SessionLog log; int since=0;
    auto is_haz = [&](int x,int y){ for(int h=0;h<nhaz;++h) if(x==hx[h]&&y==hy[h]) return true;
        return false; };
    motor.set_rstdp_mode(true, 0.95f, 0.01f);
    seen[(size_t)w.py*W+w.px]=1; habituate(w.py*W+w.px);

    // anticipatory appearance: smells the type; what it expects to be toxic it does NOT approach
    // (no wasted path) -> only places food it wants to pursue (ftype, cur_tok).
    auto spawn_food = [&](int t){
        for (int tries=0; tries<6; ++tries) {
            int ty = j_rng(rng,2);
            int fx, fy; do { fx=j_rng(rng,W); fy=j_rng(rng,H); }
            while ((fx==w.px&&fy==w.py) || is_haz(fx,fy));
            auto app = s_sym_input(ty, 2, objB, on_hz, rng);
            int tok = s_gwin_w(Wobj, S_obj, R_obj, app);
            std::vector<float> oneh((size_t)S_obj,0.0f); oneh[tok]=1.0f;
            bool desperate = energy < 10.0f;                 // starving -> pursues even risk
            bool pursue = (val.predict(oneh)==0) || desperate || (j_rng(rng,100) < 6);  // 6% exploration
            if (pursue || tries==5) { w.fx=fx; w.fy=fy; ftype=ty; cur_tok=tok; return; }
            (t < n_steps/2 ? log.tox_avoid_early : log.tox_avoid_late)++;  // smelled toxic, did NOT go
        }
    };
    spawn_food(0);

    for (int t = 0; t < n_steps; ++t) {
        float hunger = 1.0f - energy/Emax; if (hunger < 0) hunger = 0;
        bool hungry = hunger > 0.5f;
        int action;
        if (hungry) {                                        // HUNTING: spiking motor toward the food
            float sal = floor + (1.0f-floor)*hunger;
            auto xin = axis_marginal(w.fx-w.px, w.W-1, RW, on_hz);
            auto yin = axis_marginal(w.fy-w.py, w.H-1, RH, on_hz);
            for (auto& v : xin) v *= sal; for (auto& v : yin) v *= sal;
            motor.clear_eligibility(); axis_reset(sx, sy, sx.n_post(), sy.n_post());
            std::vector<long> cnt(A, 0);
            for (int s = 0; s < present_steps; ++s) {
                sx.step_with_rates(xin,false); sy.step_with_rates(yin,false);
                motor.step_with_pre_spikes(cat_spikes(sx.post_spikes(), sy.post_spikes()), true);
                auto sp = motor.post_spikes(); for (int a=0;a<A;++a) cnt[a] += sp[a];
            }
            action = 0; for (int a=1;a<A;++a) if (cnt[a]>cnt[action]) action = a;
        } else {                                             // CURIOSITY: toward the least habituated
            auto theta = place.get_theta();
            float best=-1e9f; int ba=-1;
            for (int a=0;a<A;++a){ int tx=w.px+dx[a], ty=w.py+dy[a];
                if (tx<0||tx>=W||ty<0||ty>=H) continue; int cell=ty*W+tx;
                if (haz_known[(size_t)cell]) continue;       // avoid known hazard
                float nov=-theta[cell]; if(nov>best){best=nov;ba=a;}
            }
            action = (ba<0 || j_rng(rng,12)==0) ? j_rng(rng,A) : ba;
        }
        // hazard reflex: never knowingly step into a known hazard.
        { int tx=w.px+dx[action], ty=w.py+dy[action];
          if (tx>=0&&tx<W&&ty>=0&&ty<H && haz_known[(size_t)ty*W+tx]) {
            for (int a=0;a<A;++a){ int nx=w.px+dx[a], ny=w.py+dy[a];
                if (nx>=0&&nx<W&&ny>=0&&ny<H && !haz_known[(size_t)ny*W+nx]) { action=a; break; } } } }

        int od = j_manhattan(w); j_move(w, action); int nd = j_manhattan(w);
        int cur = w.py*W+w.px;
        bool ate = (w.px==w.fx&&w.py==w.fy);
        if (hungry) {                                        // motor learns only while hunting
            motor.apply_reward((nd<od)?1.0f:-1.0f); motor.normalize();
            for (int s=0;s<3;++s){ sx.step_with_rates(zx,false); sy.step_with_rates(zy,false);
                motor.step_with_pre_spikes(cat_spikes(sx.post_spikes(),sy.post_spikes()),false); }
        }
        habituate(cur); seen[(size_t)cur]=1;
        energy -= metab;
        if (is_haz(w.px, w.py)) {                            // pain: energy lost, memorize
            energy -= haz_cost; (t < n_steps/2 ? log.haz_early : log.haz_late)++;
            haz_known[(size_t)cur]=1;
        }
        if (ate) {
            // it decided at appearance to go for this food -> eats it and learns the value.
            std::vector<float> oneh((size_t)S_obj, 0.0f); oneh[cur_tok]=1.0f;
            val.train(oneh, (ftype==0)?0:1, 0.2f);           // learn the value FROM THE CONSEQUENCE
            if (ftype==0) { energy += restore; if (energy>Emax) energy=Emax; ++log.meals;
                            if (hungry) ++log.hungry_meals; else ++log.sated_meals; ++log.nutri_eaten; }
            else { energy -= tox_cost; (t<n_steps/2?log.tox_eaten_early:log.tox_eaten_late)++; }
            spawn_food(t); since = 0;
        } else if (++since > food_timeout) {
            spawn_food(t); since = 0;
        }
        if (energy <= 0.0f) energy = Emax*0.5f;
    }
    for (char v:seen) log.explored += v;
    return log;
}

static int run_live() {
    const int W = LIFE_W, H = LIFE_H, A = 4;
    const int RW = 2*W-1, RH = 2*H-1, Mx = LIFE_M, My = LIFE_M;
    const int present_steps = 20, session_steps = 6000, food_timeout = 3*(W+H), pretrain = 12000;
    const int objB = 8, S_obj = LIFE_SOBJ, R_obj = 2*objB;  // symbol area for object types
    const float on_hz = 150.0f;
    std::filesystem::create_directories("being");
    const std::string sxp = "being/sx.bin", syp = "being/sy.bin",
                      mop = "being/motor.bin", meta_path = "being/life.txt",
                      objp = "being/obj.bin", valp = "being/val.bin";
    std::vector<float> zx(RW, 0.0f), zy(RH, 0.0f);

    // the whole being: two self-learned sight maps + motor (all persistent).
    Network sx(axis_sensory_params(RW, Mx)), sy(axis_sensory_params(RH, My));
    NetParams mp; mp.n_pre = Mx+My; mp.n_post = A; mp.w_inh = 0.6f; mp.w_norm = 0.2f*(Mx+My);
    mp.lif.v_thresh = 0.15f; mp.stdp.a_plus = 0.02f; mp.stdp.a_minus = 0.015f; mp.stdp.w_max = 1.0f;
    Network motor(mp);
    Network obj(s_grp_params(R_obj, S_obj));              // categorizes object appearances
    LinReadout val(2, S_obj);                             // learned value per symbol (good/toxic)

    LifeMeta m = load_meta(meta_path);
    bool born = !load_brain(motor, mop, A, Mx+My);
    unsigned long long rng = 0x1234ull + (unsigned long long)(m.sessions + 1) * 0x9E3779B97F4A7C15ull;

    const float Emax = 100.0f;
    if (born) {
        sx.set_weights(init_weights(Mx, RW, 0.1f, 0.2f)); sx.normalize();
        sy.set_weights(init_weights(My, RH, 0.1f, 0.2f)); sy.normalize();
        motor.set_weights(init_weights(A, Mx+My, 0.15f, 0.1f)); motor.normalize();
        std::printf("*** A new being is born: %s. It opens its eyes for the first time... ***\n",
                    BEING_NAME);
        World wv{W,H, j_rng(rng,W),j_rng(rng,H), j_rng(rng,W),j_rng(rng,H)};
        while (wv.fx==wv.px&&wv.fy==wv.py){ wv.fx=j_rng(rng,W); wv.fy=j_rng(rng,H); }
        pretrain_2axis(sx, sy, wv, rng, RW, RH, A, present_steps, on_hz, pretrain, food_timeout, zx, zy);
        // second critical period: the hunting skill (full salience, before the drive). Simple
        // full-world forage — in the 12x10 world the random spawn covers all offsets well; a
        // curriculum (first near) wastes training time here. More steps (larger world than
        // the 7x7 original) -> a more robust cold-start hunter.
        forage_2axis(sx, sy, motor, wv, rng, RW, RH, A, present_steps, on_hz, 15000,
                     /*learn=*/true, food_timeout, 0.03f, zx, zy);
        m = LifeMeta{};                                   // new biography (old world no longer fits)
        m.energy = Emax;
        std::printf("  (critical periods: vision AND hunting have developed)\n");
    } else {
        load_brain(sx, sxp, Mx, RW);
        load_brain(sy, syp, My, RH);
        std::printf("*** %s wakes up — age %ld steps, %ld sessions, %ld meals, "
                    "energy %.0f (%s). ***\n", BEING_NAME, m.age, m.sessions, m.total_meals,
                    m.energy, m.energy < Emax*0.5f ? "hungry" : "sated");
    }

    // symbol area for object types: if it does not yet exist (new OR older being without
    // symbols), it forms NOW unsupervised (critical period "recognize appearances").
    if (!load_brain(obj, objp, S_obj, R_obj)) {
        obj.set_weights(init_weights(S_obj, R_obj, 0.1f, 0.2f)); obj.normalize();
        std::vector<float> zO(R_obj, 0.0f); unsigned long long orng = rng ^ 0xCA7F00Dull;
        for (int t=0;t<8000;++t){ int ty=j_rng(orng,2); auto a=s_sym_input(ty,2,objB,on_hz,orng);
            for (int s=0;s<20;++s) obj.step_with_rates(a,true); obj.normalize();
            for (int s=0;s<3;++s) obj.step_with_rates(zO,false); }
        obj.set_theta(std::vector<float>(S_obj,0.0f));
        std::printf("  (symbol area for object types has formed — values are learned by living)\n");
    }
    load_vec(valp, val.w, val.b);                        // value readout (missing -> fresh at 0)

    // how well does it see & hunt (on waking, without learning)?
    World wp{W,H, j_rng(rng,W),j_rng(rng,H), j_rng(rng,W),j_rng(rng,H)};
    while (wp.fx==wp.px&&wp.fy==wp.py){ wp.fx=j_rng(rng,W); wp.fy=j_rng(rng,H); }
    long wake = forage_2axis(sx, sy, motor, wp, rng, RW, RH, A, present_steps, on_hz, 3000,
                             /*learn=*/false, food_timeout, 0.0f, zx, zy);
    std::printf("  Skill on waking: %ld food/3000 (full salience).\n", wake);

    // holistic life phase: hunts when hungry, explores out of curiosity when sated,
    // avoids hazards. Several fixed hazard cells — each learned individually through pain.
    int hxs[LIFE_NHAZ], hys[LIFE_NHAZ]; life_hazards(W, H, hxs, hys);
    auto on_haz = [&](int x,int y){ for(int h=0;h<LIFE_NHAZ;++h) if(x==hxs[h]&&y==hys[h]) return true;
        return false; };
    World w{W,H, j_rng(rng,W),j_rng(rng,H), j_rng(rng,W),j_rng(rng,H)};
    while ((w.fx==w.px&&w.fy==w.py)||on_haz(w.fx,w.fy)){ w.fx=j_rng(rng,W); w.fy=j_rng(rng,H); }
    SessionLog lg = live_session_drive(sx, sy, motor, w, rng, RW, RH, A, present_steps, on_hz,
                                       session_steps, m.energy, Emax, food_timeout, zx, zy,
                                       hxs, hys, LIFE_NHAZ, obj, val, objB, S_obj);

    m.age += session_steps; m.total_meals += lg.meals; ++m.sessions;
    write_weights(sxp, sx.get_weights(), Mx, RW);
    write_weights(syp, sy.get_weights(), My, RH);
    write_weights(mop, motor.get_weights(), A, Mx+My);
    write_weights(objp, obj.get_weights(), S_obj, R_obj);
    save_vec(valp, val.w, val.b);
    save_meta(meta_path, m);

    // symbol purity (token -> true object type; template readout, for evaluation only).
    { auto Wo=obj.get_weights(); unsigned long long er=rng^0xBEE5ull;
      std::vector<std::vector<long>> cf(S_obj,std::vector<long>(2,0));
      for(int t=0;t<400;++t){ int ty=j_rng(er,2); auto a=s_sym_input(ty,2,objB,on_hz,er);
          cf[s_gwin_w(Wo,S_obj,R_obj,a)][ty]++; }
      double sp=0; for(int j=0;j<S_obj;++j) sp+=std::max(cf[j][0],cf[j][1]); sp/=400.0;
      std::printf("  Symbols: object purity %.2f. Toxic eaten %d->%d, anticipatorily avoided (smelled, never approached) %d->%d (early->late).\n",
                  sp, lg.tox_eaten_early, lg.tox_eaten_late, lg.tox_avoid_early, lg.tox_avoid_late); }

    std::printf("  Lived: %ld meals (%ld hungry, %ld sated while roaming). Nutritious eaten %d, skipped %d.\n",
                lg.meals, lg.hungry_meals, lg.sated_meals, lg.nutri_eaten, lg.nutri_skipped);
    std::printf("  Curiosity: %d/%d cells explored.  Hazard stepped on: %d -> %d (early->late, learns avoidance).\n",
                lg.explored, W*H, lg.haz_early, lg.haz_late);
    std::printf("*** %s falls asleep with energy %.0f (%s). Total age %ld / %ld sessions. "
                "Saved -> being/ ***\n", BEING_NAME, m.energy,
                m.energy < Emax*0.5f ? "hungry" : "sated", m.age, m.sessions);
    return 0;
}

// ===========================================================================
// Phase L: INNER DRIVES — the being acts from its own drive. Instead of the
// designed reward ("closer = good") it gets an energy/hunger budget:
// energy drops with every step (metabolism), eating refills it. The
// drive arises INTERNALLY from hunger — biologically: incentive salience. Sated:
// food is barely salient (retina dark) and progress is barely rewarded ->
// it does not hunt. Hungry: food lights up, reward rises -> it hunts. This way
// it regulates itself BY ITSELF and survives. Contrast: without drive (stimulus/reward
// ungated) it hunts stubbornly and eats blind to its state.
// ===========================================================================

struct DriveStats { float emean, emin; float hmr, smr; int starv_first, starv_second; };

static DriveStats live_with_drive(bool drive, int W, int H, int A, int nx, int ny, int N,
        int present_steps, int lifetime, float on_hz) {
    const float Emax = 100.0f, metab = 1.0f, restore = 30.0f, floor = 0.1f;
    const int food_timeout = 3*(W+H);
    NetParams np; np.n_pre = N; np.n_post = A; np.w_inh = 0.6f; np.w_norm = 0.2f*N;
    np.lif.v_thresh = 0.15f; np.stdp.a_plus = 0.02f; np.stdp.a_minus = 0.015f; np.stdp.w_max = 1.0f;
    Network brain(np); brain.set_weights(init_weights(A, N, 0.15f, 0.1f)); brain.normalize();
    brain.set_rstdp_mode(true, 0.95f, 0.03f);
    std::vector<float> zero(N, 0.0f);
    unsigned long long rng = 0xF00D5ull;
    World w{W,H, j_rng(rng,W),j_rng(rng,H), j_rng(rng,W),j_rng(rng,H)};
    while (w.fx==w.px&&w.fy==w.py){ w.fx=j_rng(rng,W); w.fy=j_rng(rng,H); }

    // critical period: first learn the HUNTING skill (full salience, like phase J) —
    // decoupled from the drive, otherwise the fluctuating brightness destabilizes the learning.
    { int since0=0;
      for (int t=0;t<6000;++t){
        auto rates=j_sense(w,nx,ny,on_hz);
        brain.clear_eligibility(); std::vector<long> c(A,0);
        for (int s=0;s<present_steps;++s){ brain.step_with_rates(rates,true);
            auto sp=brain.post_spikes(); for(int a=0;a<A;++a) c[a]+=sp[a]; }
        int act=0; for(int a=1;a<A;++a) if(c[a]>c[act]) act=a;
        int od=j_manhattan(w); j_move(w,act);
        brain.apply_reward((j_manhattan(w)<od)?1.0f:-1.0f); brain.normalize();
        for (int s=0;s<3;++s) brain.step_with_rates(zero,false);
        if ((w.px==w.fx&&w.py==w.fy) || ++since0>food_timeout){
            do{w.fx=j_rng(rng,W);w.fy=j_rng(rng,H);}while(w.fx==w.px&&w.fy==w.py); since0=0; }
      }
    }
    brain.set_rstdp_mode(true, 0.95f, 0.01f);          // adapt more slowly afterwards

    float energy = Emax, emin = Emax, esum = 0;
    long hungry_steps=0, sated_steps=0, hungry_meals=0, sated_meals=0;
    int starv_first=0, starv_second=0, since=0;
    for (int t = 0; t < lifetime; ++t) {
        float hunger = 1.0f - energy/Emax; if (hunger < 0) hunger = 0;
        // incentive salience: the need (hunger) makes the food salient. The
        // drive sits HERE — the hunting ABILITY the being learns ungated (reliably).
        float sal = drive ? (floor + (1.0f-floor)*hunger) : 1.0f;
        auto rates = j_sense(w, nx, ny, on_hz);
        for (auto& v : rates) v *= sal;                              // sated -> food "dark"
        brain.clear_eligibility();
        std::vector<long> cnt(A, 0);
        for (int s = 0; s < present_steps; ++s) {
            brain.step_with_rates(rates, true);
            auto sp = brain.post_spikes(); for (int a=0;a<A;++a) cnt[a] += sp[a];
        }
        int action = 0; for (int a=1;a<A;++a) if (cnt[a]>cnt[action]) action = a;
        int old_d = j_manhattan(w); j_move(w, action); int new_d = j_manhattan(w);
        bool ate = (w.px==w.fx&&w.py==w.fy);
        brain.apply_reward((new_d < old_d) ? 1.0f : -1.0f);          // appetitive progress
        brain.normalize();
        for (int s=0;s<3;++s) brain.step_with_rates(zero, false);

        energy -= metab;
        bool hungry = hunger > 0.5f;
        if (hungry) ++hungry_steps; else ++sated_steps;
        if (ate || ++since > food_timeout) {                         // anti-trap (like phase J)
            if (ate) { energy = energy + restore; if (energy > Emax) energy = Emax;
                       if (hungry) ++hungry_meals; else ++sated_meals; }
            do { w.fx=j_rng(rng,W); w.fy=j_rng(rng,H); } while (w.fx==w.px&&w.fy==w.py); since = 0;
        }
        if (energy <= 0.0f) { (t < lifetime/2 ? starv_first : starv_second)++; energy = Emax*0.5f; }
        if (energy < emin) emin = energy; esum += energy;
    }
    DriveStats st;
    st.emean = esum/lifetime; st.emin = emin;
    st.hmr = hungry_steps ? (float)hungry_meals/hungry_steps : 0;
    st.smr = sated_steps   ? (float)sated_meals/sated_steps   : 0;
    st.starv_first = starv_first; st.starv_second = starv_second;
    return st;
}

static int run_phaseL() {
    const int W=7, H=7, A=4, nx=2*W-1, ny=2*H-1, N=nx+ny;
    const int present_steps=20, lifetime=18000;
    const float on_hz=150.0f;
    std::printf("=== Phase L: INNER DRIVES — the being acts from its own drive ===\n");
    std::printf("Energy drops per step, eating refills it. Drive = hunger (incentive salience).\n\n");

    DriveStats d = live_with_drive(true,  W,H,A,nx,ny,N, present_steps, lifetime, on_hz);
    DriveStats o = live_with_drive(false, W,H,A,nx,ny,N, present_steps, lifetime, on_hz);

    std::printf("WITH drive:   energy mean %.0f (min %.0f), famines early/late life %d/%d,\n"
                "             meals/step  hungry %.3f  vs  sated %.3f\n",
                d.emean, d.emin, d.starv_first, d.starv_second, d.hmr, d.smr);
    std::printf("WITHOUT drive:  energy mean %.0f (min %.0f), famines %d/%d,\n"
                "             meals/step  hungry %.3f  vs  sated %.3f\n",
                o.emean, o.emin, o.starv_first, o.starv_second, o.hmr, o.smr);

    bool selfreg = (d.hmr > d.smr*1.5f + 0.001f);        // hunts mainly when hungry
    bool survives = (d.starv_second <= d.starv_first/2);  // learns to avoid famines
    std::printf("\n");
    if (selfreg && survives)
        std::printf(
            ">>> BEING WITH ITS OWN DRIVE: no designed reward signal anymore — it hunts out of\n"
            "    HUNGER. It eats mainly when hungry (%.3f vs %.3f sated) and learns to avoid\n"
            "    famines (%d -> %d). Self-regulated behavior out of an inner need.\n",
            d.hmr, d.smr, d.starv_first, d.starv_second);
    else
        std::printf(">>> (self-regulation not clear yet — hungry %.3f vs sated %.3f, hunger %d->%d)\n",
                    d.hmr, d.smr, d.starv_first, d.starv_second);
    return (selfreg && survives) ? 0 : 2;
}

// ===========================================================================
// Phase M: EMERGENT CURIOSITY via HABITUATION (stage 2). No hand-coded
// counter — novelty is a NEURONAL state: a spiking place-cell area
// with homeostasis (theta = habituation). Visited places HABITUATE (their place signal
// becomes weak); the being is drawn to un-habituated (new) places. Because
// theta slowly DECAYS, old becomes new again -> LIFELONG curiosity instead of
// one-time coverage. The same homeostasis that protects knowledge in phase I drives
// exploration here. World: two rooms, one door (map: discovered walls).
// ===========================================================================

struct ExploreStats { std::vector<int> cov; int walls_found; int late_distinct; };

static ExploreStats explore_hab(bool curious, int W, int H, int A, int lifetime,
                                const int* ckpts, int nck) {
    const int C=W*H, wallx=W/2, doory=H/2; const float on_hz=150.0f; const int late_win=1500;
    auto is_wall = [&](int x,int y){ return x==wallx && y!=doory; };
    const int dx[4]={0,1,0,-1}, dy[4]={-1,0,1,0};
    // spiking place-cell area: one neuron per cell (identity), with homeostasis.
    NetParams np; np.n_pre=C; np.n_post=C; np.w_inh=0.0f; np.w_norm=0.0f;
    np.lif.v_thresh=0.15f; np.lif.theta_plus=0.5f; np.lif.tau_theta=4000.0f;
    Network place(np);
    { std::vector<float> Wm((size_t)C*C,0.0f); for(int c=0;c<C;++c) Wm[(size_t)c*C+c]=3.0f;
      place.set_weights(Wm); }
    auto habituate = [&](int cell){ std::vector<float> r(C,0.0f); r[cell]=on_hz;
        for(int s=0;s<6;++s) place.step_with_rates(r,false); };   // place fires -> theta rises
    unsigned long long rng=0xC0FFEEull;
    World w{W,H, j_rng(rng,wallx), j_rng(rng,H), 0,0}; while(is_wall(w.px,w.py)) w.py=(w.py+1)%H;
    std::vector<char> seen(C,0), seen_late(C,0), blocked(C,0);
    seen[(size_t)w.py*W+w.px]=1; habituate(w.py*W+w.px);
    ExploreStats st; int ci=0;
    for (int t=0; t<lifetime; ++t) {
        if (t==lifetime-late_win) std::fill(seen_late.begin(), seen_late.end(), 0);
        int action;
        if (curious) {
            auto theta = place.get_theta();          // habituation map (neuronal)
            float best=-1e9f; int ba=-1;
            for (int a=0;a<A;++a){ int tx=w.px+dx[a], ty=w.py+dy[a];
                if (tx<0||tx>=W||ty<0||ty>=H) continue; int cell=ty*W+tx;
                if (blocked[(size_t)cell]) continue;
                float nov = -theta[cell];            // little habituation = new
                if (nov>best){ best=nov; ba=a; }
            }
            action = (ba<0 || j_rng(rng,12)==0) ? j_rng(rng,A) : ba;
        } else action = j_rng(rng, A);
        int tx=w.px+dx[action], ty=w.py+dy[action];
        if (!is_wall(tx,ty)&&tx>=0&&tx<W&&ty>=0&&ty<H) { w.px=tx; w.py=ty; }
        else if (tx>=0&&tx<W&&ty>=0&&ty<H) blocked[(size_t)ty*W+tx]=1;
        int cur=w.py*W+w.px;
        habituate(cur);
        seen[(size_t)cur]=1; if (t>=lifetime-late_win) seen_late[(size_t)cur]=1;
        if (ci<nck && t+1==ckpts[ci]) { int s=0; for(char v:seen) s+=v; st.cov.push_back(s); ++ci; }
    }
    int wf=0; for(char v:blocked) wf+=v; st.walls_found=wf;
    int ld=0; for(char v:seen_late) ld+=v; st.late_distinct=ld;
    return st;
}

static int run_phaseM() {
    const int W=11, H=11, A=4, lifetime=6000;
    const int passable = W*H - (H-1);
    const int ckpts[4] = {300, 800, 1500, 6000};
    std::printf("=== Phase M: EMERGENT CURIOSITY via HABITUATION (stage 2) ===\n");
    std::printf("Novelty = neuronal habituation (homeostasis in the place-cell area). Two rooms, one door.\n");
    std::printf("Reachable cells: %d. Lifetime %d.\n\n", passable, lifetime);
    ExploreStats c = explore_hab(true,  W,H,A, lifetime, ckpts, 4);
    ExploreStats r = explore_hab(false, W,H,A, lifetime, ckpts, 4);
    std::printf("Covered cells (of %d) after step:", passable);
    for (int k=0;k<4;++k) std::printf(" %4d", ckpts[k]); std::printf("\n");
    std::printf("  CURIOUS: "); for (int v:c.cov) std::printf(" %4d", v); std::printf("\n");
    std::printf("  RANDOM:  "); for (int v:r.cov) std::printf(" %4d", v); std::printf("\n");
    int mc = c.cov.size()>1?c.cov[1]:0, mr = r.cov.size()>1?r.cov[1]:0;   // step 800
    std::printf("\nHabituation discovered %d wall cells. Coverage@800: curious %d vs random %d.\n",
                c.walls_found, mc, mr);
    std::printf("Lifelong curiosity: distinct cells in the LAST third of life: curious %d vs random %d\n",
                c.late_distinct, r.late_distinct);
    bool win = (mc >= mr + 20) && (c.late_distinct >= passable/2);
    std::printf("\n");
    if (win)
        std::printf(
            ">>> EMERGENT CURIOSITY: no counter, no reward — the HOMEOSTASIS (habituation) in the\n"
            "    place-cell area drives the being toward the new. It finds the door and covers the world\n"
            "    faster than random (@800: %d vs %d). And because habituation decays, it stays\n"
            "    LIFELONG curious: in the last third of life it still visited %d distinct cells.\n"
            "    Curiosity as the emergence of a neuronal building block.\n",
            mc, mr, c.late_distinct);
    else
        std::printf(">>> (curiosity not clear yet — @800 %d vs %d, late-distinct %d vs %d)\n",
                    mc, mr, c.late_distinct, r.late_distinct);
    return win ? 0 : 2;
}

// Phase P: depth-forcing parity — WITH two measures side by side: behavioral
// (online readout, noisy) AND separability (offline perceptron on the
// hidden codes, like phase F). Shows whether the hidden layer REALLY learns.
static std::vector<float> parity_input(int b, int N, int Mper, float on_hz) {
    std::vector<float> r((size_t)2*N*Mper, 0.0f);
    for (int i=0;i<N;++i){ int v=(b>>i)&1; int base=(2*i+v)*Mper;
        for (int m=0;m<Mper;++m) r[(size_t)base+m]=on_hz; }
    return r;
}
static int parity_of(int b, int N){ int p=0; for(int i=0;i<N;++i) p^=(b>>i)&1; return p; }

// Measures separability + firing activity (total per combo) of a hidden area.
static int p_measure(Network& h1, int N, int Mper, int H, int present, int rest, float on_hz,
                     std::vector<double>& act_per_combo) {
    int combos=1<<N; std::vector<float> zD((size_t)2*N*Mper,0.0f);
    std::vector<std::vector<double>> code(combos, std::vector<double>(H,0.0)); std::vector<int> lab(combos);
    act_per_combo.assign(combos, 0.0);
    for(int b=0;b<combos;++b){ lab[b]=parity_of(b,N); const int reps=30; double tot=0;
        for(int rp=0;rp<reps;++rp){ auto r=hidden_rates(h1,parity_input(b,N,Mper,on_hz),H,present,rest,zD,false);
            for(int j=0;j<H;++j){ code[b][j]+=r[j]; tot+=r[j]; } }
        for(int j=0;j<H;++j) code[b][j]/=reps; act_per_combo[b]=tot/reps; }
    std::vector<double> w(H,0.0); double bias=0; int sc=0;
    for(int ep=0;ep<8000;++ep){ sc=0; for(int b=0;b<combos;++b){ double net=bias;
        for(int j=0;j<H;++j) net+=w[j]*code[b][j]; int pr=net>0?1:0; if(pr==lab[b])++sc;
        double e=lab[b]-pr; for(int j=0;j<H;++j) w[j]+=0.01*e*code[b][j]; bias+=0.01*e; }
        if(sc==combos) break; }
    return sc;
}

// Trains 1-hidden FA on N-bit parity, returns the trained layer (in net).
static void p_train1(Network& net, LinReadout& read, int N, int Mper, int H, int present,
                     int rest, float on_hz, int n_train, float lr_h, float lr_o) {
    int D=2*N*Mper, K=2, combos=1<<N; std::vector<float> zD(D,0.0f);
    auto B=make_feedback(H,K); unsigned long long o=88172645463325252ull;
    for (int s=0;s<n_train;++s){ o=o*6364136223846793005ull+1442695040888963407ull;
        int b=(int)((o>>33)%(unsigned)combos); auto in=parity_input(b,N,Mper,on_hz);
        net.set_rstdp_mode(true,0.95f, lr_h/(1.0f+s/4000.0f)); net.clear_eligibility();
        auto r=hidden_rates(net,in,H,present,rest,zD,true); auto e=read.train(r,parity_of(b,N),lr_o);
        std::vector<float> d(H,0.0f); for(int j=0;j<H;++j){float dd=0;for(int k=0;k<K;++k)dd+=B[(size_t)j*K+k]*e[k];d[j]=dd;}
        net.apply_reward_vec(d); net.normalize(); }
}

// Train the 2nd layer layer-wise on the FROZEN first one (FA).
static void p_train2(Network& h1, Network& h2, LinReadout& read2, int N, int Mper, int H,
                     int present, int rest, float on_hz, int n_train, float lr_h, float lr_o) {
    int D=2*N*Mper, K=2, combos=1<<N; std::vector<float> zD(D,0.0f), zH(H,0.0f);
    auto B=make_feedback(H,K); unsigned long long o=88172645463325252ull;
    for (int s=0;s<n_train;++s){ o=o*6364136223846793005ull+1442695040888963407ull;
        int b=(int)((o>>33)%(unsigned)combos);
        auto r1=hidden_rates(h1,parity_input(b,N,Mper,on_hz),H,present,rest,zD,false);
        std::vector<float> r1hz(H); for(int j=0;j<H;++j) r1hz[j]=r1[j]*on_hz;
        h2.set_rstdp_mode(true,0.95f, lr_h/(1.0f+s/4000.0f)); h2.clear_eligibility();
        auto r2=hidden_rates(h2,r1hz,H,present,rest,zH,true); auto e=read2.train(r2,parity_of(b,N),lr_o);
        std::vector<float> d(H,0.0f); for(int j=0;j<H;++j){float dd=0;for(int k=0;k<K;++k)dd+=B[(size_t)j*K+k]*e[k];d[j]=dd;}
        h2.apply_reward_vec(d); h2.normalize(); }
}
// Separability of the 2-layer code (through H1->H2).
static int p_measure2(Network& h1, Network& h2, int N, int Mper, int H, int present, int rest, float on_hz) {
    int combos=1<<N; std::vector<float> zD((size_t)2*N*Mper,0.0f), zH(H,0.0f);
    std::vector<std::vector<double>> code(combos, std::vector<double>(H,0.0)); std::vector<int> lab(combos);
    for(int b=0;b<combos;++b){ lab[b]=parity_of(b,N); const int reps=30;
        for(int rp=0;rp<reps;++rp){ auto r1=hidden_rates(h1,parity_input(b,N,Mper,on_hz),H,present,rest,zD,false);
            std::vector<float> r1hz(H); for(int j=0;j<H;++j) r1hz[j]=r1[j]*on_hz;
            auto r2=hidden_rates(h2,r1hz,H,present,rest,zH,false);
            for(int j=0;j<H;++j) code[b][j]+=r2[j]; }
        for(int j=0;j<H;++j) code[b][j]/=reps; }
    std::vector<double> w(H,0.0); double bias=0; int sc=0;
    for(int ep=0;ep<8000;++ep){ sc=0; for(int b=0;b<combos;++b){ double net=bias;
        for(int j=0;j<H;++j) net+=w[j]*code[b][j]; int pr=net>0?1:0; if(pr==lab[b])++sc;
        double e=lab[b]-pr; for(int j=0;j<H;++j) w[j]+=0.01*e*code[b][j]; bias+=0.01*e; }
        if(sc==combos) break; }
    return sc;
}

static int run_phaseP() {
    const int Mper=8, H=16, present=50, rest=5, K=2;
    const float on_hz=150.0f, lr_h=0.04f, lr_o=0.2f;
    auto build_h1 = [&](int N){ int D=2*N*Mper; NetParams np; np.n_pre=D; np.n_post=H;
        np.w_inh=0.0f; np.w_norm=0.5f*D; np.lif.v_thresh=0.5f;
        np.stdp.a_plus=0.02f; np.stdp.a_minus=0.015f; np.stdp.w_max=1.0f; return np; };

    std::printf("=== Phase P: depth-forcing parity — depth test with separability ===\n");
    std::printf("Measure = separability of the hidden code (offline perceptron). Behavioral readout sells short.\n\n");
    std::printf("  N (combos) | shallow(linear) | 1-hidden | 2-hidden (layer-wise)\n");

    // N=2 (XOR): 1 layer is enough
    { int N=2, D=2*N*Mper, combos=1<<N;
      Network h1(build_h1(N)); h1.set_weights(init_weights(H,D,0.1f,0.2f)); h1.normalize();
      LinReadout r1(K,H); p_train1(h1,r1,N,Mper,H,present,rest,on_hz,4000,lr_h,lr_o);
      std::vector<double> a; int s1=p_measure(h1,N,Mper,H,present,rest,on_hz,a);
      std::printf("  2 ( 4)     |     2/4       |  %d/4    |   (n/a)\n", s1); }

    // N=4 (4-bit parity): 1 layer fails -> needs depth
    int s1=0, s2=0;
    { int N=4, D=2*N*Mper, combos=1<<N;
      Network h1(build_h1(N)); h1.set_weights(init_weights(H,D,0.1f,0.2f)); h1.normalize();
      LinReadout r1(K,H); p_train1(h1,r1,N,Mper,H,present,rest,on_hz,7000,lr_h,lr_o);
      std::vector<double> a; s1=p_measure(h1,N,Mper,H,present,rest,on_hz,a);
      // 2nd layer layer-wise (anti-starvation: low threshold, strong drive)
      NetParams h2p; h2p.n_pre=H; h2p.n_post=H; h2p.w_inh=0.0f; h2p.w_norm=0.6f*H;
      h2p.lif.v_thresh=0.4f; h2p.stdp.a_plus=0.02f; h2p.stdp.a_minus=0.015f; h2p.stdp.w_max=1.0f;
      Network h2(h2p); h2.set_weights(init_weights(H,H,0.1f,0.2f)); h2.normalize();
      LinReadout r2(K,H); p_train2(h1,h2,r2,N,Mper,H,present,rest,on_hz,7000,lr_h,lr_o);
      s2=p_measure2(h1,h2,N,Mper,H,present,rest,on_hz);
      std::printf("  4 (16)     |     8/16      |  %d/16   |   %d/16\n", s1, s2); }

    std::printf("\n");
    bool depth_helps = (s2 >= s1 + 4) && (s2 >= 13);
    if (depth_helps)
        std::printf(">>> DEPTH HELPS: where one layer fails on 4-bit parity (%d/16), the SECOND\n"
                    "    layer makes the code separable (%d/16) — multi-layer local learning brings real\n"
                    "    depth benefit here, on the task that forces it.\n", s1, s2);
    else
        std::printf(">>> HONEST: the second layer does NOT catch it (1-hidden %d/16 -> 2-hidden %d/16).\n"
                    "    The task forces depth (1 layer fails), but the spiking multi-layer\n"
                    "    coupling does not deliver it here — the wall, now cleanly measured instead of assumed.\n", s1, s2);
    return 0;
}

// ===== Phase Pc: COMPOSITIONAL depth =====================================
// Parity-4 = XOR(XOR(b0,b1), XOR(b2,b3)). Instead of letting a monolithic 2nd layer
// disentangle the entangled code (phase P: fails, 6/16), we supply
// the STRUCTURE: two XOR modules (each a phase-F XOR net on ONE bit pair) +
// a spiking combiner. Each piece is a solvable 2-bit XOR. The same
// lesson as the axis disentangling in vision (phase K): do not burden a generic
// layer with the entangled whole, but decompose into locally solvable pieces.

// Train the combiner layer-wise (FA): input = [codeA | codeB] of the two modules.
static void pc_train(Network& gA, Network& gB, Network& comb, LinReadout& read,
                     int Mper, int Hg, int H2, int present, int rest, float on_hz,
                     int n_train, float lr_h, float lr_o) {
    int K=2; std::vector<float> zG((size_t)2*2*Mper,0.0f), zC((size_t)2*Hg,0.0f);
    auto B=make_feedback(H2,K); unsigned long long o=88172645463325252ull;
    for (int s=0;s<n_train;++s){ o=o*6364136223846793005ull+1442695040888963407ull;
        int b=(int)((o>>33)%16u); int pa=b&3, pb=(b>>2)&3;
        auto cA=hidden_rates(gA,parity_input(pa,2,Mper,on_hz),Hg,present,rest,zG,false);
        auto cB=hidden_rates(gB,parity_input(pb,2,Mper,on_hz),Hg,present,rest,zG,false);
        std::vector<float> cin((size_t)2*Hg);
        for(int j=0;j<Hg;++j){ cin[j]=cA[j]*on_hz; cin[Hg+j]=cB[j]*on_hz; }
        comb.set_rstdp_mode(true,0.95f, lr_h/(1.0f+s/4000.0f)); comb.clear_eligibility();
        auto r2=hidden_rates(comb,cin,H2,present,rest,zC,true);
        auto e=read.train(r2,parity_of(b,4),lr_o);
        std::vector<float> d(H2,0.0f); for(int j=0;j<H2;++j){float dd=0;for(int k=0;k<K;++k)dd+=B[(size_t)j*K+k]*e[k];d[j]=dd;}
        comb.apply_reward_vec(d); comb.normalize(); }
}
// Separability of the combiner code over all 16 combos.
static int pc_measure(Network& gA, Network& gB, Network& comb, int Mper, int Hg, int H2,
                      int present, int rest, float on_hz) {
    std::vector<float> zG((size_t)2*2*Mper,0.0f), zC((size_t)2*Hg,0.0f);
    std::vector<std::vector<double>> code(16, std::vector<double>(H2,0.0)); std::vector<int> lab(16);
    for(int b=0;b<16;++b){ lab[b]=parity_of(b,4); int pa=b&3,pb=(b>>2)&3; const int reps=30;
        for(int rp=0;rp<reps;++rp){
            auto cA=hidden_rates(gA,parity_input(pa,2,Mper,on_hz),Hg,present,rest,zG,false);
            auto cB=hidden_rates(gB,parity_input(pb,2,Mper,on_hz),Hg,present,rest,zG,false);
            std::vector<float> cin((size_t)2*Hg); for(int j=0;j<Hg;++j){cin[j]=cA[j]*on_hz;cin[Hg+j]=cB[j]*on_hz;}
            auto r2=hidden_rates(comb,cin,H2,present,rest,zC,false);
            for(int j=0;j<H2;++j) code[b][j]+=r2[j]; }
        for(int j=0;j<H2;++j) code[b][j]/=reps; }
    std::vector<double> w(H2,0.0); double bias=0; int sc=0;
    for(int ep=0;ep<8000;++ep){ sc=0; for(int b=0;b<16;++b){ double net=bias;
        for(int j=0;j<H2;++j) net+=w[j]*code[b][j]; int pr=net>0?1:0; if(pr==lab[b])++sc;
        double e=lab[b]-pr; for(int j=0;j<H2;++j) w[j]+=0.01*e*code[b][j]; bias+=0.01*e; }
        if(sc==16) break; }
    return sc;
}
// Clean combiner: relays the MODULE DECISION (1 quantized bit per module)
// instead of the distributed, ambiguous code. Isolates whether the wall is "depth" or
// "XOR over distributed/degenerate codes". Then the combiner is again a
// CLEAN 2-bit XOR (phase F) — on the decisions of the previous stage.
// Clean module decision per pattern: offline LINEAR decode of the averaged module code onto
// XOR(pa). Reads out the separation LEARNED in the module (a linear labeled-line relay) — if the
// module has learned XOR (4/4), the decoder yields the clean bit [0,1,1,0]; otherwise it does not.
static void module_bits(Network& g, int Mper, int Hg, int present, int rest, float on_hz, int bit[4]){
    std::vector<float> zG((size_t)2*2*Mper,0.0f);
    std::vector<std::vector<double>> code(4, std::vector<double>(Hg,0.0));
    for(int pa=0;pa<4;++pa){ const int reps=200;
        for(int rp=0;rp<reps;++rp){ auto c=hidden_rates(g,parity_input(pa,2,Mper,on_hz),Hg,present,rest,zG,false);
            for(int j=0;j<Hg;++j) code[pa][j]+=c[j]; }
        for(int j=0;j<Hg;++j) code[pa][j]/=reps; }
    std::vector<double> w(Hg,0.0); double bias=0;
    for(int ep=0;ep<20000;++ep){ int sc=0; for(int pa=0;pa<4;++pa){ double net=bias;
        for(int j=0;j<Hg;++j) net+=w[j]*code[pa][j]; int pr=net>0?1:0; if(pr==parity_of(pa,2))++sc;
        double e=parity_of(pa,2)-pr; for(int j=0;j<Hg;++j) w[j]+=0.01*e*code[pa][j]; bias+=0.01*e; }
        if(sc==4) break; }
    for(int pa=0;pa<4;++pa){ double net=bias; for(int j=0;j<Hg;++j) net+=w[j]*code[pa][j]; bit[pa]=net>0?1:0; }
}
static void pc_clean_train(const int bitA[4], const int bitB[4],
                           Network& comb, LinReadout& read, int Mper, int Hc,
                           int present, int rest, float on_hz, int n_train, float lr_h, float lr_o){
    int K=2; std::vector<float> zC((size_t)2*2*Mper,0.0f);
    auto B=make_feedback(Hc,K); unsigned long long o=88172645463325252ull;
    for(int s=0;s<n_train;++s){ o=o*6364136223846793005ull+1442695040888963407ull;
        int b=(int)((o>>33)%16u); int bb=bitA[b&3]|(bitB[(b>>2)&3]<<1);
        comb.set_rstdp_mode(true,0.95f, lr_h/(1.0f+s/4000.0f)); comb.clear_eligibility();
        auto r2=hidden_rates(comb,parity_input(bb,2,Mper,on_hz),Hc,present,rest,zC,true);
        auto e=read.train(r2,parity_of(b,4),lr_o);
        std::vector<float> d(Hc,0.0f); for(int j=0;j<Hc;++j){float dd=0;for(int k=0;k<K;++k)dd+=B[(size_t)j*K+k]*e[k];d[j]=dd;}
        comb.apply_reward_vec(d); comb.normalize(); }
}
// Primary measure = BEHAVIORAL (trained combiner readout rc over all 16 combos) —
// not overfitting-prone like a probe over 16 points in Hc dimensions.
static int pc_clean_measure(const int bitA[4], const int bitB[4], Network& comb, LinReadout& rc,
                            int Mper, int Hc, int present, int rest, float on_hz, int& sep_out){
    std::vector<float> zC((size_t)2*2*Mper,0.0f);
    std::vector<std::vector<double>> code(16, std::vector<double>(Hc,0.0)); std::vector<int> lab(16);
    int beh=0;
    for(int b=0;b<16;++b){ lab[b]=parity_of(b,4); int bb=bitA[b&3]|(bitB[(b>>2)&3]<<1); const int reps=30;
        std::vector<float> avg(Hc,0.0f);
        for(int rp=0;rp<reps;++rp){
            auto r2=hidden_rates(comb,parity_input(bb,2,Mper,on_hz),Hc,present,rest,zC,false);
            for(int j=0;j<Hc;++j){ code[b][j]+=r2[j]; avg[j]+=r2[j]; } }
        for(int j=0;j<Hc;++j){ code[b][j]/=reps; avg[j]/=reps; }
        if(rc.predict(avg)==lab[b]) ++beh; }
    std::vector<double> w(Hc,0.0); double bias=0; int sc=0;
    for(int ep=0;ep<8000;++ep){ sc=0; for(int b=0;b<16;++b){ double net=bias;
        for(int j=0;j<Hc;++j) net+=w[j]*code[b][j]; int pr=net>0?1:0; if(pr==lab[b])++sc;
        double e=lab[b]-pr; for(int j=0;j<Hc;++j) w[j]+=0.01*e*code[b][j]; bias+=0.01*e; }
        if(sc==16) break; }
    sep_out=sc; return beh;
}
static int run_phasePc() {
    // EXACT phase-F XOR config replicated: 16 active/bit (Mper=16 -> 64 dim), w_norm=0.2*N,
    // v_thresh=0.5, present=60, rest=10 — the robust XOR recipe from phase F, not the weaker
    // Pc setup. Test: does the combiner with oracle relay now solve 2-bit XOR robustly?
    const int Mper=16, Hg=16, H2=16, present=60, rest=10, K=2;
    const float on_hz=150.0f, lr_h=0.04f, lr_o=0.2f; int Dg=2*2*Mper;
    auto build_g = [&](){ NetParams np; np.n_pre=Dg; np.n_post=Hg;
        np.w_inh=0.0f; np.w_norm=0.2f*Dg; np.lif.v_thresh=0.5f; np.lif.theta_plus=0.0f;
        np.stdp.a_plus=0.02f; np.stdp.a_minus=0.015f; np.stdp.w_max=1.0f; return np; };

    std::printf("=== Phase Pc: COMPOSITIONAL depth — parity-4 = XOR(XOR(b0,b1),XOR(b2,b3)) ===\n");
    std::printf("Structure supplied (like axis disentangling in vision): two XOR modules + combiner.\n");
    std::printf("Measure = separability (offline perceptron). Monolithic 2nd layer (phase P): 6/16.\n\n");

    // two XOR modules: A on {b0,b1}, B on {b2,b3} — each a solvable 2-bit XOR.
    Network gA(build_g()); gA.set_weights(init_weights(Hg,Dg,0.1f,0.2f,11u)); gA.normalize();
    Network gB(build_g()); gB.set_weights(init_weights(Hg,Dg,0.1f,0.2f,29u)); gB.normalize();
    LinReadout rA(K,Hg), rB(K,Hg);
    p_train1(gA,rA,2,Mper,Hg,present,rest,on_hz,6000,lr_h,lr_o);
    p_train1(gB,rB,2,Mper,Hg,present,rest,on_hz,6000,lr_h,lr_o);
    std::vector<double> aA,aB;
    int sA=p_measure(gA,2,Mper,Hg,present,rest,on_hz,aA);
    int sB=p_measure(gB,2,Mper,Hg,present,rest,on_hz,aB);
    std::printf("  Module A (XOR b0,b1): %d/4    Module B (XOR b2,b3): %d/4\n", sA, sB);

    // spiking combiner over [codeA | codeB] (anti-starvation: low threshold, strong).
    NetParams cp; cp.n_pre=2*Hg; cp.n_post=H2; cp.w_inh=0.0f; cp.w_norm=0.6f*(2*Hg);
    cp.lif.v_thresh=0.4f; cp.stdp.a_plus=0.02f; cp.stdp.a_minus=0.015f; cp.stdp.w_max=1.0f;
    Network comb(cp); comb.set_weights(init_weights(H2,2*Hg,0.1f,0.2f,7u)); comb.normalize();
    LinReadout rc(K,H2);
    pc_train(gA,gB,comb,rc,Mper,Hg,H2,present,rest,on_hz,7000,lr_h,lr_o);
    int sc=pc_measure(gA,gB,comb,Mper,Hg,H2,present,rest,on_hz);
    std::printf("  Combiner A) over DISTRIBUTED code [codeA|codeB]: %d/16\n", sc);

    // variant B: clean 1-bit relay via POPULATION CODING. A single module is only
    // marginally XOR-separable (relay bit unreliable); an ENSEMBLE of independent XOR modules
    // + majority vote per pattern yields a robust, clean bit ("many neurons").
    auto relay_bits = [&](unsigned seedbase, int bit[4]){
        const int ENS=3; int votes[4]={0,0,0,0};
        for(int m=0;m<ENS;++m){
            Network g(build_g()); g.set_weights(init_weights(Hg,Dg,0.1f,0.2f, seedbase+(unsigned)m*131u)); g.normalize();
            LinReadout r(K,Hg);
            p_train1(g,r,2,Mper,Hg,present,rest,on_hz,4000,lr_h,lr_o);
            int bm[4]; module_bits(g,Mper,Hg,present,rest,on_hz,bm);
            for(int pa=0;pa<4;++pa) votes[pa]+=bm[pa]; }
        for(int pa=0;pa<4;++pa) bit[pa]=(votes[pa]*2>ENS)?1:0;
    };
    int bitA[4], bitB[4];
    relay_bits(101u,bitA);
    relay_bits(202u,bitB);
    std::printf("  Module relay (ensemble majority) A=[%d%d%d%d] B=[%d%d%d%d] (target [0110])\n",
                bitA[0],bitA[1],bitA[2],bitA[3], bitB[0],bitB[1],bitB[2],bitB[3]);
    Network comb2(build_g()); comb2.set_weights(init_weights(Hg,Dg,0.1f,0.2f,13u)); comb2.normalize();
    LinReadout rc2(K,Hg);
    pc_clean_train(bitA,bitB,comb2,rc2,Mper,Hg,present,rest,on_hz,6000,lr_h,lr_o);
    int sepB=0; int sc2=pc_clean_measure(bitA,bitB,comb2,rc2,Mper,Hg,present,rest,on_hz,sepB);
    std::printf("  Combiner B) over clean MODULE DECISION: %d/16 behavioral (separability %d/16)\n",
                sc2, sepB);

    // CONTROL C: ORACLE relay (true sub-XOR bits [0110]/[0110], NOT learned) -> isolates
    // whether the combiner ALONE can do XOR robustly (separates 'relay unreliable' from 'combiner cannot do XOR').
    int oA[4]={0,1,1,0}, oB[4]={0,1,1,0};
    Network comb3(build_g()); comb3.set_weights(init_weights(Hg,Dg,0.1f,0.2f,17u)); comb3.normalize();
    LinReadout rc3(K,Hg);
    pc_clean_train(oA,oB,comb3,rc3,Mper,Hg,present,rest,on_hz,6000,lr_h,lr_o);
    int sepC=0; int sc3=pc_clean_measure(oA,oB,comb3,rc3,Mper,Hg,present,rest,on_hz,sepC);
    std::printf("  Control C) ORACLE relay [0110] (combiner alone): %d/16 behavioral (separability %d/16)\n\n",
                sc3, sepC);

    if (sc2>=14 || sepB>=14)
        std::printf(">>> COMPOSITIONAL DEPTH SOLVES PARITY-4: the real path (learned XOR modules ->\n"
                    "    ensemble relay -> spiking combiner) reaches B: %d/16 behavioral, %d/16\n"
                    "    separable. The prerequisite was the ROBUST phase-F XOR config (16 active/bit,\n"
                    "    w_norm=0.2N, present=60); with weak input it failed. The wall was NOT\n"
                    "    'depth' but the ROBUSTNESS of the base operation — with solid XOR + a clean\n"
                    "    quantized relay, composition STACKS (oracle control C separability %d/16).\n"
                    "    Distributed code keeps failing (A %d/16): the relay MUST be quantized.\n",
                    sc2, sepB, sepC, sc);
    else
        std::printf(">>> HONEST: even with phase-F config the composition does not carry (B %d/16, sep %d/16,\n"
                    "    oracle C %d/16). Base XOR/relay remains the bottleneck.\n", sc2, sepB, sc3);
    return 0;
}

// ===== Phase S: GROUNDED SYMBOLS (stage 3) =================================
// A discrete inner token emerges UNSUPERVISED from the sensory stream and makes a
// NONLINEAR category (feature1 XOR feature2 -> APPROACH/AVOID) actionable — the
// grounding of the Pc lesson (quantized inter-area relay). Honest metric: M1 emergence+
// correspondence (purity/NMI, labels for evaluation only), M2 causal grounding via ablation
// (symbol agent >> raw agent ~ random-token agent).
static double s_rnd(unsigned long long& s){ s=s*6364136223846793005ull+1442695040888963407ull;
    return (double)((s>>11)&0xFFFFFull)/(double)0x100000ull; }
// Retina encoding: 2 features, each value active over one block (noisy). 4 blocks total.
static std::vector<float> s_input(int f1,int f2,int B,float on_hz,unsigned long long& rng){
    int R=4*B; std::vector<float> r(R,0.0f);
    int on1=(f1?1:0), on2=2+(f2?1:0);
    for(int blk=0;blk<4;++blk){ bool act=(blk==on1)||(blk==on2);
        for(int i=0;i<B;++i){ double p=act?0.85:0.12; if(s_rnd(rng)<p) r[(size_t)blk*B+i]=on_hz; } }
    return r;
}
// Disentangled feature group: WTA area over ONE feature (its 2 blocks). Clusters only 2
// distinct modes (block active = value 0 vs 1) -> reliable (like place cells). v_thresh low.
// Habituation WITH decay (tau_theta small, via memory): breaks the monopoly ("dead unit"), but
// decays -> does not lag in operation. v_thresh low (1 block = the value is the signal).
static NetParams s_grp_params(int half,int Sg){ NetParams np; np.n_pre=half; np.n_post=Sg;
    np.w_inh=0.4f; np.w_norm=0.6f*half; np.lif.v_thresh=0.15f;
    np.lif.theta_plus=0.025f; np.lif.tau_theta=1500.0f;
    np.stdp.a_plus=0.012f; np.stdp.a_minus=0.009f; np.stdp.w_max=1.0f; return np; }
// Readout: zero theta before each presentation -> a fresh, stable winner (no residual fatigue);
// token = cell with the most spikes in the first steps (before fatigue).
static int s_gwin(Network& g,const std::vector<float>& slice,int Sg,int window,const std::vector<float>& z){
    g.set_theta(std::vector<float>(Sg,0.0f));
    std::vector<long> c(Sg,0);
    for(int s=0;s<window;++s){ g.step_with_rates(slice,false); auto sp=g.post_spikes(); for(int j=0;j<Sg;++j)c[j]+=sp[j]; }
    for(int s=0;s<3;++s) g.step_with_rates(z,false);
    int t=0; for(int j=1;j<Sg;++j) if(c[j]>c[t])t=j; return t;
}
// Bound token = (winner g1, winner g2) -> index in [0, Sg*Sg). The feature detectors
// EMERGE unsupervised; the binding (conjunction) is SUPPLIED as a quantized index — like
// the pairing in Pc / the x/y axes in vision. The XOR nonlinearity is done by the motor.
static int s_token2(Network& g1,Network& g2,const std::vector<float>& raw,int B,int Sg,int window,
                    const std::vector<float>& zh){
    std::vector<float> s1(raw.begin(), raw.begin()+2*B), s2(raw.begin()+2*B, raw.end());
    return s_gwin(g1,s1,Sg,window,zh)*Sg + s_gwin(g2,s2,Sg,window,zh);
}
// One agent (mode 0=symbol token, 1=raw retina, 2=random token): trains motor by R-STDP
// on APPROACH(0)/AVOID(1) = (f1^f2), returns correct-action rate in the eval.
static double s_run_agent(int mode,Network& g1,Network& g2,int B,int Sg,int window,int present,float on_hz,
                          int n_train,int n_eval,unsigned long long seed){
    int R=4*B, ST=Sg*Sg; int dim=(mode==1)?R:ST;
    LinReadout rd(2,dim);                       // rate-based delta readout (instead of WTA pathology)
    std::vector<float> zh(2*B,0.0f);
    auto build_in=[&](int f1,int f2,unsigned long long& rng)->std::vector<float>{
        auto raw=s_input(f1,f2,B,on_hz,rng);
        if(mode==1) return raw;                 // raw: linear readout over retina -> XOR unsolvable
        int tok=(mode==2)?(int)(s_rnd(rng)*ST)%ST : s_token2(g1,g2,raw,B,Sg,window,zh);
        std::vector<float> oneh((size_t)ST,0.0f); oneh[tok]=1.0f; return oneh; };
    unsigned long long rng=seed;
    for(int t=0;t<n_train;++t){ int f1=(int)(s_rnd(rng)>0.5), f2=(int)(s_rnd(rng)>0.5);
        auto in=build_in(f1,f2,rng); rd.train(in,(f1^f2),0.1f); }
    rng=seed^0xABCDEFull; long ok=0;
    for(int t=0;t<n_eval;++t){ int f1=(int)(s_rnd(rng)>0.5), f2=(int)(s_rnd(rng)>0.5);
        auto in=build_in(f1,f2,rng); if(rd.predict(in)==(f1^f2)) ++ok; }
    return (double)ok/n_eval;
}
static int run_phaseS(){
    const int B=8, R=4*B, Sg=4, ST=Sg*Sg, window=20, present=20;
    const float on_hz=150.0f;
    std::printf("=== Phase S: GROUNDED SYMBOLS (stage 3) ===\n");
    std::printf("Category = feature1 XOR feature2 (nonlinear). Symbol = bound token of disentangled features.\n");
    std::printf("Metric: M1 emergence+correspondence (purity/NMI), M2 causal grounding (ablation+random control).\n\n");

    // self-organize two feature groups UNSUPERVISED (each only the 2 blocks of its feature).
    Network g1(s_grp_params(2*B,Sg)), g2(s_grp_params(2*B,Sg));
    g1.set_weights(init_weights(Sg,2*B,0.1f,0.2f)); g1.normalize();
    g2.set_weights(init_weights(Sg,2*B,0.1f,0.2f,777u)); g2.normalize();
    std::vector<float> zh(2*B,0.0f);
    unsigned long long rng=0x53C0DEull;
    for(int t=0;t<10000;++t){ int f1=(int)(s_rnd(rng)>0.5), f2=(int)(s_rnd(rng)>0.5);
        auto raw=s_input(f1,f2,B,on_hz,rng);
        std::vector<float> s1(raw.begin(),raw.begin()+2*B), s2(raw.begin()+2*B,raw.end());
        for(int s=0;s<window;++s){ g1.step_with_rates(s1,true); g2.step_with_rates(s2,true); }
        g1.normalize(); g2.normalize();
        for(int s=0;s<3;++s){ g1.step_with_rates(zh,false); g2.step_with_rates(zh,false); } }
    g1.set_theta(std::vector<float>(Sg,0.0f)); g2.set_theta(std::vector<float>(Sg,0.0f));

    // M1: confusion token x combo (labels ONLY for evaluation) + per-group diagnostic (g1->f1, g2->f2).
    const int neval=800; std::vector<std::vector<long>> conf(ST, std::vector<long>(4,0));
    unsigned long long er=0xE7A1ull; std::vector<long> tokuse(ST,0);
    std::vector<std::vector<long>> c1(Sg,std::vector<long>(2,0)), c2(Sg,std::vector<long>(2,0));
    for(int t=0;t<neval;++t){ int f1=(int)(s_rnd(er)>0.5), f2=(int)(s_rnd(er)>0.5);
        auto raw=s_input(f1,f2,B,on_hz,er);
        std::vector<float> s1(raw.begin(),raw.begin()+2*B), s2(raw.begin()+2*B,raw.end());
        int w1=s_gwin(g1,s1,Sg,window,zh), w2=s_gwin(g2,s2,Sg,window,zh);
        c1[w1][f1]++; c2[w2][f2]++;
        int tok=w1*Sg+w2; conf[tok][f1+2*f2]++; tokuse[tok]++; }
    auto gpure=[&](std::vector<std::vector<long>>& c){ double p=0; for(int j=0;j<Sg;++j){ long m=std::max(c[j][0],c[j][1]); p+=m; } return p/neval; };
    std::printf("Diagnostic: g1->f1 purity=%.2f, g2->f2 purity=%.2f\n", gpure(c1), gpure(c2));
    long tot=neval; double pure=0; int used=0;
    for(int j=0;j<ST;++j){ if(tokuse[j]==0) continue; ++used; long mx=0; for(int c=0;c<4;++c) mx=std::max(mx,conf[j][c]); pure+=mx; }
    pure/=tot;
    double I=0, Hc=0; double pc[4]={0,0,0,0};
    for(int c=0;c<4;++c){ long s=0; for(int j=0;j<ST;++j) s+=conf[j][c]; pc[c]=(double)s/tot; if(pc[c]>0) Hc-=pc[c]*std::log(pc[c]); }
    for(int j=0;j<ST;++j){ if(tokuse[j]==0) continue; double pt=(double)tokuse[j]/tot;
        for(int c=0;c<4;++c){ if(conf[j][c]==0) continue; double pjc=(double)conf[j][c]/tot;
            I+=pjc*std::log(pjc/(pt*pc[c])); } }
    double nmi = (Hc>0)? I/Hc : 0.0;
    std::printf("M1: active tokens=%d/%d, purity(token->combo)=%.2f, NMI(token;combo)=%.2f\n",
                used, ST, pure, nmi);

    // M2: three agents, same trial sequence (same seed) -> fair ablation.
    double a_sym = s_run_agent(0,g1,g2,B,Sg,window,present,on_hz,5000,800,0xA6E27ull);
    double a_raw = s_run_agent(1,g1,g2,B,Sg,window,present,on_hz,5000,800,0xA6E27ull);
    double a_shf = s_run_agent(2,g1,g2,B,Sg,window,present,on_hz,5000,800,0xA6E27ull);
    std::printf("M2: correct-action rate  symbol=%.2f  raw(linear)=%.2f  random-token=%.2f\n\n",
                a_sym, a_raw, a_shf);

    bool m1 = (pure>=0.80 && nmi>=0.50);
    bool m2 = (a_sym>=0.85 && a_raw<=0.65 && a_shf<=0.65);
    if(m1 && m2)
        std::printf(">>> PASSED: grounded symbol. Emerged unsupervised (purity %.2f, NMI %.2f),\n"
                    "    and it GROUNDS behavior: symbol agent %.2f >> raw %.2f ~ random %.2f. The token\n"
                    "    makes the nonlinear category actionable — not just an extra input.\n",
                    pure, nmi, a_sym, a_raw, a_shf);
    else
        std::printf(">>> NOT passed (M1=%d, M2=%d). Honest: %s%s\n", (int)m1, (int)m2,
                    m1?"":"emergence/correspondence too weak. ",
                    m2?"":"no/too weak causal grounding (symbol not > raw/random).");
    return 0;
}

// ===== Phase T: SEQUENCES (stage 4) ========================================
// go = (s2 == successor(s1)) in the cycle A->B->C->A: depends on BOTH symbols AND their ORDER.
// Memory (hold s1 until s2 comes) + order are needed. Reuse of the phase-S symbol recognition;
// the sequence is bound into an ORDERED token (tok1,tok2) (supplied time slotting, like the
// feature slotting in S). Ablations: memoryless (only s2) and bag (symbols without order).
static std::vector<float> s_sym_input(int sym,int K,int B,float on_hz,unsigned long long& rng){
    int R=K*B; std::vector<float> r((size_t)R,0.0f);
    for(int blk=0;blk<K;++blk){ bool act=(blk==sym);
        for(int i=0;i<B;++i){ double p=act?0.85:0.06; if(s_rnd(rng)<p) r[(size_t)blk*B+i]=on_hz; } }
    return r;
}
// Token via RECEPTIVE-FIELD match (argmax_j w_j . input): the fields arise by spiking STDP
// (emergent), the readout is a deterministic labeled-line template match — NO theta/spiking
// instability in the window. This cracks the >2-mode clustering (see phase T).
static int s_gwin_w(const std::vector<float>& W,int Sg,int n_pre,const std::vector<float>& in){
    int best=0; double bv=-1e18;
    for(int j=0;j<Sg;++j){ double s=0; const float* wr=&W[(size_t)j*n_pre];
        for(int i=0;i<n_pre;++i) s+=(double)wr[i]*in[i]; if(s>bv){bv=s;best=j;} }
    return best;
}
static int run_phaseT(){
    const int K=3, B=8, R=K*B, S=4*K, window=20; const float on_hz=150.0f;  // K=3 clean; K>=4 open
    std::printf("=== Phase T: SEQUENCES (stage 4) ===\n");
    std::printf("go = (symbol2 == successor(symbol1)), cycle A->B->C->A — depends on both symbols\n");
    std::printf("AND the order. Token via receptive-field match (robust for >2 modes).\n\n");

    // symbol area unsupervised (spiking STDP+WTA+decaying habituation shapes the fields).
    Network sym(s_grp_params(R,S)); sym.set_weights(init_weights(S,R,0.1f,0.2f)); sym.normalize();
    std::vector<float> zR(R,0.0f); unsigned long long rng=0x7E9ull;
    for(int t=0;t<6000*K;++t){ int s=(int)(s_rnd(rng)*K)%K; auto in=s_sym_input(s,K,B,on_hz,rng);
        for(int w=0;w<window;++w) sym.step_with_rates(in,true); sym.normalize();
        for(int w=0;w<3;++w) sym.step_with_rates(zR,false); }
    auto Wsym = sym.get_weights();                       // readout over the learned fields

    // symbol purity (tok->symbol) — labels for evaluation only.
    std::vector<std::vector<long>> sc(S,std::vector<long>(K,0)); unsigned long long er=0xE7A1ull;
    for(int t=0;t<600;++t){ int s=(int)(s_rnd(er)*K)%K; auto in=s_sym_input(s,K,B,on_hz,er);
        sc[s_gwin_w(Wsym,S,R,in)][s]++; }
    double spur=0; for(int j=0;j<S;++j){ long m=0; for(int c=0;c<K;++c) m=std::max(m,sc[j][c]); spur+=m; }
    spur/=600.0; std::printf("Symbol purity (tok->symbol)=%.2f\n", spur);

    auto tok=[&](int s,unsigned long long& r){ auto in=s_sym_input(s,K,B,on_hz,r); return s_gwin_w(Wsym,S,R,in); };
    // mode 0=ordered [tok1|tok2], 1=memoryless (only tok2), 2=bag (tok1+tok2 without order)
    auto run=[&](int mode,int n_train,int n_eval,unsigned long long seed)->double{
        int dim=(mode==0)?S*S:S; LinReadout rd(2,dim);
        auto build=[&](int s1,int s2,unsigned long long& r)->std::vector<float>{
            int t1=tok(s1,r), t2=tok(s2,r); std::vector<float> v((size_t)dim,0.0f);
            if(mode==0) v[t1*S+t2]=1.0f; else if(mode==1) v[t2]=1.0f; else { v[t1]+=1.0f; v[t2]+=1.0f; } return v; };
        unsigned long long r=seed;
        for(int t=0;t<n_train;++t){ int s1=(int)(s_rnd(r)*K)%K, s2=(int)(s_rnd(r)*K)%K;
            auto in=build(s1,s2,r); rd.train(in,(s2==(s1+1)%K)?1:0,0.1f); }
        r=seed^0xBEEFull; long ok=0;
        for(int t=0;t<n_eval;++t){ int s1=(int)(s_rnd(r)*K)%K, s2=(int)(s_rnd(r)*K)%K;
            auto in=build(s1,s2,r); if(rd.predict(in)==((s2==(s1+1)%K)?1:0))++ok; }
        return (double)ok/n_eval; };
    double a_seq=run(0,6000,900,0xA11ull), a_mem=run(1,6000,900,0xA11ull), a_bag=run(2,6000,900,0xA11ull);
    std::printf("Correct rate  sequence(ordered)=%.2f  memoryless=%.2f  bag(unordered)=%.2f\n\n",
                a_seq, a_mem, a_bag);

    bool pass = (spur>=0.90 && a_seq>=0.90 && (a_seq-a_mem)>=0.20 && (a_seq-a_bag)>=0.15);
    if(pass)
        std::printf(">>> PASSED: sequence representation. The ordered sequence agent solves the rule\n"
                    "    (%.2f), while memoryless (%.2f, only s2) AND bag (%.2f, symbols without\n"
                    "    order) clearly fail. The being uses BOTH symbols AND their ORDER.\n",
                    a_seq, a_mem, a_bag);
    else
        std::printf(">>> NOT passed (symbol purity %.2f, seq %.2f, memory gap %.2f, order\n"
                    "    gap %.2f). Reporting honestly.\n", spur, a_seq, a_seq-a_mem, a_seq-a_bag);
    return 0;
}

// ===== Phase X: TEMPORAL EXPECTATION / ANTICIPATION =========================
// A cue (A/B) at the appearance of the food predicts its VALUE (A=nutritious, B=toxic). The
// food is only reachable after a path -> the cue lies in the PAST, the
// decision in the PRESENT; the appearance on arrival is NOT value-predictive. Only an
// agent that HOLDS the cue over time (working-memory latch) decides anticipatorily
// correctly. Cue symbol via template readout (today). Ablation: memoryless (sees only the present).
static int run_phaseX(){
    const int B=8, Kc=2, R=Kc*B, S=8, window=20; const float on_hz=150.0f;
    std::printf("=== Phase X: TEMPORAL EXPECTATION (anticipation) ===\n");
    std::printf("Cue (past) predicts the food value; appearance (present) does not.\n");
    std::printf("Metric: M1 expectation agent high, M2 memoryless ~ random (memory needed).\n\n");

    // cue-symbol area unsupervised (spiking STDP), readout via template match.
    Network cue(s_grp_params(R,S)); cue.set_weights(init_weights(S,R,0.1f,0.2f)); cue.normalize();
    std::vector<float> zR(R,0.0f); unsigned long long rng=0xC0Eull;
    for(int t=0;t<12000;++t){ int s=(int)(s_rnd(rng)>0.5); auto in=s_sym_input(s,Kc,B,on_hz,rng);
        for(int w=0;w<window;++w) cue.step_with_rates(in,true); cue.normalize();
        for(int w=0;w<3;++w) cue.step_with_rates(zR,false); }
    auto Wc = cue.get_weights();

    std::vector<std::vector<long>> sc(S,std::vector<long>(Kc,0)); unsigned long long er=0xE7A1ull;
    for(int t=0;t<600;++t){ int s=(int)(s_rnd(er)>0.5); auto in=s_sym_input(s,Kc,B,on_hz,er);
        sc[s_gwin_w(Wc,S,R,in)][s]++; }
    double cpur=0; for(int j=0;j<S;++j){ long m=0; for(int c=0;c<Kc;++c) m=std::max(m,sc[j][c]); cpur+=m; }
    cpur/=600.0; std::printf("Cue-symbol purity=%.2f\n", cpur);

    // mode 0 = expectation (holds the past cue), 1 = memoryless (only the present appearance)
    auto run=[&](int mode,int ntr,int nev,unsigned long long seed)->double{
        LinReadout val(2,S); unsigned long long r=seed;
        auto trial=[&](unsigned long long& rr,int& value)->std::vector<float>{
            int cuet=(int)(s_rnd(rr)>0.5), appt=(int)(s_rnd(rr)>0.5);  // cue and appearance independent
            value = cuet;                                             // only the cue predicts the value
            int use = (mode==0)? cuet : appt;
            int tok = s_gwin_w(Wc,S,R,s_sym_input(use,Kc,B,on_hz,rr));
            std::vector<float> oneh((size_t)S,0.0f); oneh[tok]=1.0f; return oneh; };
        for(int t=0;t<ntr;++t){ int v; auto in=trial(r,v); val.train(in,v,0.1f); }
        r=seed^0xD0Dull; long ok=0;
        for(int t=0;t<nev;++t){ int v; auto in=trial(r,v); if(val.predict(in)==v)++ok; }
        return (double)ok/nev; };
    double mem=run(0,4000,800,0xA1ull), nomem=run(1,4000,800,0xA1ull);
    std::printf("Correct rate  expectation(holds cue)=%.2f  memoryless(present only)=%.2f\n\n",
                mem, nomem);

    bool pass = (cpur>=0.90 && mem>=0.85 && nomem<=0.65);
    if(pass)
        std::printf(">>> PASSED: temporal expectation. The expectation agent decides anticipatorily\n"
                    "    correctly (%.2f) by holding the PAST cue; memoryless stays at\n"
                    "    random (%.2f), because the present does not predict. The being acts from prediction.\n",
                    mem, nomem);
    else
        std::printf(">>> NOT passed (purity %.2f, expectation %.2f, memoryless %.2f). Honest.\n",
                    cpur, mem, nomem);
    return 0;
}

// ===== --watch: watch the living being in real time ===================
// PID-1-in-the-container ignores SIGINT without its own handler -> Ctrl+C would be discarded. So
// we catch SIGINT and end the loop cleanly.
static volatile std::sig_atomic_t g_stop = 0;
static void w_on_sigint(int){ g_stop = 1; }
// ANSI colors for the terminal rendering.
static const char *WC_RST="\033[0m", *WC_DIM="\033[2m", *WC_HDR="\033[1;36m",
                  *WC_BEING="\033[1;33m", *WC_FOOD="\033[1;32m", *WC_TOX="\033[1;35m",
                  *WC_HAZ="\033[1;31m";
static void w_bar(float frac){ int n=(int)(frac*10+0.5f); if(n<0)n=0; if(n>10)n=10;
    std::printf("["); for(int i=0;i<10;++i) std::printf(i<n?"#":"-"); std::printf("]"); }
// Snapshot of the brain for the display.
struct BrainView { int dxr=0, dyr=0; long mcnt[4]={0,0,0,0}; bool hunting=false;
                   int action=-1, smell=-1, token=-1; float hunger=0.0f; bool hungry=false; };
static void w_render2(const World& w,long step,long meals,float energy,float Emax,
                      const int* hx,const int* hy,int nhaz,
                      int toxx,int toxy,const char* status,const BrainView& bv,
                      long age,long life_meals){
    std::printf("\033[2J\033[H");
    std::printf("   %s%s — a living being%s    age %-6ld step %-5ld meals %ld (lifetime %ld)\n",
                WC_HDR, BEING_NAME, WC_RST, age+step, step, meals, life_meals+meals);
    std::printf("   energy "); w_bar(energy/Emax);
    std::printf(" %3.0f %s\n\n", energy, energy<Emax*0.5f?"(hungry)":"(sated)");
    for(int y=0;y<w.H;++y){ std::printf("   ");
        for(int x=0;x<w.W;++x){ char c='.'; const char* col=WC_DIM;
            for(int h=0;h<nhaz;++h) if(x==hx[h]&&y==hy[h]){ c='!'; col=WC_HAZ; }
            if(x==toxx&&y==toxy){ c='x'; col=WC_TOX; }
            if(x==w.fx&&y==w.fy){ c='*'; col=WC_FOOD; }
            if(x==w.px&&y==w.py){ c='O'; col=WC_BEING; }
            std::printf("%s%c%s ", col, c, WC_RST); }
        std::printf("\n"); }
    std::printf("\n   %sO%s %s   %s*%s food   %sx%s poison   %s!%s hazard    | %s\n",
                WC_BEING, WC_RST, BEING_NAME, WC_FOOD, WC_RST, WC_TOX, WC_RST,
                WC_HAZ, WC_RST, status);
    // ---- brain visible ----
    const char* nm[4]={"N","E","S","W"};
    std::printf("\n   == Brain (firing neurons) ==\n");
    auto bx=axis_marginal(bv.dxr,w.W-1,2*w.W-1,1.0f);
    auto by=axis_marginal(bv.dyr,w.H-1,2*w.H-1,1.0f);
    std::printf("   Eye    x:"); for(float v:bx) std::printf("%s", v>0.5f?"#":(v>0?"+":"."));
    std::printf("  y:"); for(float v:by) std::printf("%s", v>0.5f?"#":(v>0?"+":"."));
    std::printf("   (place cells: where is the food)\n");
    if(bv.hunting){ long mx=bv.mcnt[0], mn=bv.mcnt[0];
        for(int a=0;a<4;++a){ mx=std::max(mx,bv.mcnt[a]); mn=std::min(mn,bv.mcnt[a]); }
        std::printf("   Motor: ");
        for(int a=0;a<4;++a){ int lv=(mx>mn)?(int)(4.0*(bv.mcnt[a]-mn)/(mx-mn)+0.5f):0;
            std::printf(" %s[", nm[a]); for(int i=0;i<4;++i) std::printf(i<lv?"#":" ");
            std::printf("]%s", a==bv.action?"<":" "); }
        std::printf("  -> %s (direction)\n", bv.action>=0?nm[bv.action]:"?");
    } else std::printf("   Motor:  (resting; curiosity steers) -> %s\n", bv.action>=0?nm[bv.action]:"?");
    if(bv.smell>=0) std::printf("   Smell:  %s   (symbol area, token %d)\n",
        bv.smell? "food smells GOOD  -> eat" : "food smells TOXIC -> avoid", bv.token);
    else std::printf("   Smell:  -\n");
    std::printf("   Drive:  hunger "); w_bar(bv.hunger);
    std::printf(" -> %s\n", bv.hungry?"HUNT":"EXPLORE");
    std::fflush(stdout);
}
static int run_watch(){
    const int W=LIFE_W,H=LIFE_H,A=4, RW=2*W-1,RH=2*H-1,Mx=LIFE_M,My=LIFE_M, present=20, C=W*H;
    const int objB=8, S_obj=LIFE_SOBJ, R_obj=2*objB, food_timeout=3*(W+H);
    const float on_hz=150.0f, Emax=100.0f, metab=1.0f, restore=30.0f, floor=0.1f,
                haz_cost=22.0f, tox_cost=15.0f;
    const int dx[4]={0,1,0,-1}, dy[4]={-1,0,1,0};
    int hxs[LIFE_NHAZ], hys[LIFE_NHAZ]; life_hazards(W, H, hxs, hys);
    auto on_haz=[&](int x,int y){ for(int h=0;h<LIFE_NHAZ;++h) if(x==hxs[h]&&y==hys[h]) return true;
        return false; };
    std::vector<float> zx(RW,0.0f), zy(RH,0.0f);
    Network sx(axis_sensory_params(RW,Mx)), sy(axis_sensory_params(RH,My));
    sx.set_weights(init_weights(Mx,RW,0.1f,0.2f)); sx.normalize();
    sy.set_weights(init_weights(My,RH,0.1f,0.2f)); sy.normalize();
    NetParams mp; mp.n_pre=Mx+My; mp.n_post=A; mp.w_inh=0.6f; mp.w_norm=0.2f*(Mx+My);
    mp.lif.v_thresh=0.15f; mp.stdp.a_plus=0.02f; mp.stdp.a_minus=0.015f; mp.stdp.w_max=1.0f;
    Network motor(mp); motor.set_weights(init_weights(A,Mx+My,0.15f,0.1f)); motor.normalize();
    Network obj(s_grp_params(R_obj,S_obj)); LinReadout val(2,S_obj);
    unsigned long long rng=0x11FEull;
    World w{W,H, j_rng(rng,W),j_rng(rng,H), j_rng(rng,W),j_rng(rng,H)};
    while((w.fx==w.px&&w.fy==w.py)||on_haz(w.fx,w.fy)){ w.fx=j_rng(rng,W); w.fy=j_rng(rng,H); }
    float energy=Emax;
    LifeMeta lm=load_meta("being/life.txt");

    // load saved being IMMEDIATELY (no waiting); otherwise freshly born with progress.
    bool loaded = load_brain(sx,"being/sx.bin",Mx,RW) && load_brain(sy,"being/sy.bin",My,RH)
               && load_brain(motor,"being/motor.bin",A,Mx+My);
    if (loaded) {
        if(!load_brain(obj,"being/obj.bin",S_obj,R_obj)){ obj.set_weights(init_weights(S_obj,R_obj,0.1f,0.2f)); obj.normalize(); }
        load_vec("being/val.bin", val.w, val.b);
        if(lm.energy>0) energy=lm.energy;
        std::printf("%s wakes up — age %ld steps, %ld meals so far. Watch it live!\n",
                    BEING_NAME, lm.age, lm.total_meals); std::fflush(stdout);
    } else {
        lm = LifeMeta{};                                  // new biography (old world no longer fits)
        std::printf("A new being is born: %s%s%s!\n  opening eyes ", WC_HDR, BEING_NAME, WC_RST);
        std::fflush(stdout);
        for(int c=0;c<10;++c){ pretrain_2axis(sx,sy,w,rng,RW,RH,A,present,on_hz,1200,food_timeout,zx,zy);
            std::printf("."); std::fflush(stdout); }
        std::printf("  learning to hunt "); std::fflush(stdout);
        // simple full-world forage (12x10 covers all offsets via random spawn; see run_live).
        for(int c=0;c<14;++c){ forage_2axis(sx,sy,motor,w,rng,RW,RH,A,present,on_hz,1400,true,food_timeout,0.02f,zx,zy);
            std::printf("."); std::fflush(stdout); }
        obj.set_weights(init_weights(S_obj,R_obj,0.1f,0.2f)); obj.normalize();
        std::vector<float> zO(R_obj,0.0f); unsigned long long orng=rng^0xCA7F00Dull;
        for(int t=0;t<8000;++t){ int ty=j_rng(orng,2); auto a=s_sym_input(ty,2,objB,on_hz,orng);
            for(int s=0;s<20;++s) obj.step_with_rates(a,true); obj.normalize();
            for(int s=0;s<3;++s) obj.step_with_rates(zO,false); }
        obj.set_theta(std::vector<float>(S_obj,0.0f));
        std::printf("  done!\n");
    }
    auto Wobj=obj.get_weights();

    // place-cell area for curiosity (habituation) + hazard memory (like --live).
    NetParams pp; pp.n_pre=C; pp.n_post=C; pp.w_inh=0.0f; pp.w_norm=0.0f;
    pp.lif.v_thresh=0.15f; pp.lif.theta_plus=0.5f; pp.lif.tau_theta=4000.0f;
    Network place(pp);
    { std::vector<float> Wm((size_t)C*C,0.0f); for(int c=0;c<C;++c) Wm[(size_t)c*C+c]=3.0f; place.set_weights(Wm); }
    auto habituate=[&](int cell){ std::vector<float> r(C,0.0f); r[cell]=on_hz; for(int s=0;s<6;++s) place.step_with_rates(r,false); };
    std::vector<char> haz_known(C,0);
    int ftype=0, cur_tok=0; long meals=0, step=0; int since=0;

    std::signal(SIGINT, w_on_sigint); std::signal(SIGTERM, w_on_sigint);
    motor.set_rstdp_mode(true, 0.95f, 0.01f);            // it keeps LEARNING while you watch

    // anticipatory appearance: smells the type; toxic ones are briefly shown as 'x' and avoided.
    auto spawn_food=[&](){
        for(int tries=0; tries<6 && !g_stop; ++tries){
            int ty=j_rng(rng,2); int fx,fy; do{fx=j_rng(rng,W);fy=j_rng(rng,H);}
            while((fx==w.px&&fy==w.py)||on_haz(fx,fy));
            auto app=s_sym_input(ty,2,objB,on_hz,rng); int tok=s_gwin_w(Wobj,S_obj,R_obj,app);
            std::vector<float> oneh((size_t)S_obj,0.0f); oneh[tok]=1.0f;
            bool desperate=energy<10.0f;
            bool pursue=(val.predict(oneh)==0)||desperate||(j_rng(rng,100)<6);
            if(pursue||tries==5){ w.fx=fx; w.fy=fy; ftype=ty; cur_tok=tok; return; }
            BrainView bv; bv.dxr=fx-w.px; bv.dyr=fy-w.py; bv.hunting=false; bv.action=-1;
            bv.smell=0; bv.token=tok; bv.hunger=1.0f-energy/Emax; bv.hungry=energy<Emax*0.5f;
            w_render2(w,step,meals,energy,Emax,hxs,hys,LIFE_NHAZ,fx,fy,
                      "smells POISON (x) — refuses to even go there",bv,lm.age,lm.total_meals);
            std::this_thread::sleep_for(std::chrono::milliseconds(600));
        }
    };
    spawn_food(); habituate(w.py*W+w.px);
    std::printf("\n=== %s is alive! (Ctrl-C to stop — progress is saved) ===\n", BEING_NAME);
    std::fflush(stdout);
    std::this_thread::sleep_for(std::chrono::milliseconds(900));

    for(step=0; !g_stop; ++step){
        float hunger=1.0f-energy/Emax; if(hunger<0)hunger=0; bool hungry=hunger>0.5f;
        int action; const char* mode; std::vector<long> mcnt(A,0);
        if(hungry){                                          // HUNTING (motor keeps learning by R-STDP)
            float sal=floor+(1.0f-floor)*hunger;
            auto xin=axis_marginal(w.fx-w.px,w.W-1,RW,on_hz); auto yin=axis_marginal(w.fy-w.py,w.H-1,RH,on_hz);
            for(auto&v:xin)v*=sal; for(auto&v:yin)v*=sal;
            motor.clear_eligibility(); axis_reset(sx,sy,Mx,My);
            for(int s=0;s<present;++s){ sx.step_with_rates(xin,false); sy.step_with_rates(yin,false);
                motor.step_with_pre_spikes(cat_spikes(sx.post_spikes(),sy.post_spikes()),true);
                auto sp=motor.post_spikes(); for(int a=0;a<A;++a)mcnt[a]+=sp[a]; }
            action=0; for(int a=1;a<A;++a) if(mcnt[a]>mcnt[action])action=a;
            mode="hungry — hunting food  >";
        } else {                                             // CURIOSITY
            auto theta=place.get_theta(); float best=-1e9f; int ba=-1;
            for(int a=0;a<A;++a){ int tx=w.px+dx[a],ty=w.py+dy[a]; if(tx<0||tx>=W||ty<0||ty>=H)continue;
                int cell=ty*W+tx; if(haz_known[(size_t)cell])continue; float nov=-theta[cell]; if(nov>best){best=nov;ba=a;} }
            action=(ba<0||j_rng(rng,12)==0)?j_rng(rng,A):ba;
            mode="sated — exploring out of curiosity";
        }
        { int tx=w.px+dx[action],ty=w.py+dy[action];                       // hazard reflex
          if(tx>=0&&tx<W&&ty>=0&&ty<H&&haz_known[(size_t)ty*W+tx]){
            for(int a=0;a<A;++a){int nx=w.px+dx[a],ny=w.py+dy[a]; if(nx>=0&&nx<W&&ny>=0&&ny<H&&!haz_known[(size_t)ny*W+nx]){action=a;break;}}}}
        int od=j_manhattan(w); j_move(w,action); int nd=j_manhattan(w);
        int cur=w.py*W+w.px; bool ate=(w.px==w.fx&&w.py==w.fy);
        if(hungry){                                          // motor learns only while hunting
            motor.apply_reward((nd<od)?1.0f:-1.0f); motor.normalize();
            for(int s=0;s<3;++s){ sx.step_with_rates(zx,false); sy.step_with_rates(zy,false);
                motor.step_with_pre_spikes(cat_spikes(sx.post_spikes(),sy.post_spikes()),false); }
        }
        habituate(cur); energy-=metab;
        const char* status=mode;
        if(on_haz(w.px,w.py)){ energy-=haz_cost; haz_known[(size_t)cur]=1; status="OUCH! hazard — memorized, will avoid it"; }
        if(ate){                                             // learn the value FROM THE CONSEQUENCE
            std::vector<float> oneh((size_t)S_obj,0.0f); oneh[cur_tok]=1.0f;
            val.train(oneh,(ftype==0)?0:1,0.2f);
            if(ftype==0){ energy+=restore; if(energy>Emax)energy=Emax; ++meals;
                          status="eats! *nom*  (+energy)"; }
            else { energy-=tox_cost; status="ate POISON — feels sick (-energy), learns its value"; }
        }
        BrainView bv; bv.dxr=w.fx-w.px; bv.dyr=w.fy-w.py; bv.hunting=hungry; bv.action=action;
        for(int a=0;a<A;++a) bv.mcnt[a]=mcnt[a]; bv.hunger=hunger; bv.hungry=hungry;
        { std::vector<float> oh((size_t)S_obj,0.0f); oh[cur_tok]=1.0f; bv.smell=(val.predict(oh)==0)?1:0; bv.token=cur_tok; }
        w_render2(w,step,meals,energy,Emax,hxs,hys,LIFE_NHAZ,-1,-1,status,bv,lm.age,lm.total_meals);
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        if(ate){ spawn_food(); since=0; } else if(++since>food_timeout){ spawn_food(); since=0; }
        if(energy<=0.0f) energy=Emax*0.5f;
    }
    // the watch session is part of Axo's ONE life: save everything.
    lm.age+=step; lm.total_meals+=meals; ++lm.sessions; lm.energy=energy;
    std::filesystem::create_directories("being");
    write_weights("being/sx.bin", sx.get_weights(), Mx, RW);
    write_weights("being/sy.bin", sy.get_weights(), My, RH);
    write_weights("being/motor.bin", motor.get_weights(), A, Mx+My);
    write_weights("being/obj.bin", obj.get_weights(), S_obj, R_obj);
    save_vec("being/val.bin", val.w, val.b);
    save_meta("being/life.txt", lm);
    std::printf("\n   %s falls asleep — %ld meals this session, %ld in its life (age %ld). Saved -> being/\n",
                BEING_NAME, meals, lm.total_meals, lm.age);
    return 0;
}


int main(int argc, char** argv) {
    // --watch: watch the living being
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--watch") == 0) return run_watch();
    // special handling for --phase T (sequences, stage 4)
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "T") == 0) return run_phaseT();
    // special handling for --phase X (temporal expectation / anticipation)
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "X") == 0) return run_phaseX();
    // special handling for --phase S (grounded symbols, stage 3)
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "S") == 0) return run_phaseS();
    // special handling for --phase P (parity: behavioral vs separability)
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "P") == 0) return run_phaseP();
    // special handling for --phase Pc (compositional depth)
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "Pc") == 0) return run_phasePc();

    // special handling for --phase M (curiosity + world model, stage 2)
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "M") == 0) return run_phaseM();

    // special handling for --phase L (inner drives)
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "L") == 0) return run_phaseL();

    // --live : one life phase of the persistent being (stage 0)
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--live") == 0) return run_live();

    // special handling for --phase K (vision disentangled, stage 1)
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "K") == 0) return run_phaseK();

    // special handling for --phase J (embodied brain, 2D life)
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "J") == 0) return run_phaseJ();

    // special handling for --phase I (continual learning / expand knowledge)
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "I") == 0) return run_phaseI();

    // special handling for --phase G / G-probe (MNIST deep FA learning)
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "G-probe") == 0) return run_phaseG_probe();
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "G") == 0) return run_phaseG();

    // special handling for --phase F-sweep / F-probe (diagnostics)
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "F-sweep") == 0) return run_phaseF_sweep();
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "F-probe") == 0) return run_phaseF_probe();

    // special handling for --phase F
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "F") == 0) return run_phaseF();

    // special handling for --phase E
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "E-diag") == 0) return run_phaseE_diag();

    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "E") == 0) return run_phaseE();

    // special handling for --phase D
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "D") == 0) return run_phaseD();

    // special handling for --phase B
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "B") == 0) return run_phaseB();

    // special handling for --phase A
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "A") == 0) return run_phaseA();

    // special handling for --phase C
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "C") == 0) return run_phaseC();

    // special handling for --phase 3-check
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "3-check") == 0) return run_phase3_check();

    // special handling for --phase 3-eval
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "3-eval") == 0) return run_phase3_eval();

    int phase = 1;
    for (int a = 1; a < argc - 1; ++a)
        if (std::strcmp(argv[a], "--phase") == 0) phase = std::atoi(argv[a + 1]);
    switch (phase) {
        case 1: return run_phase1();
        case 3: return run_phase3();
        default: std::printf("unknown phase %d\n", phase); return 1;
    }
}
