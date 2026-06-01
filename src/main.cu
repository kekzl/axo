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

static int run_phase1() {
    NetParams np;
    np.n_pre = 100; np.n_post = 20;
    np.lif.v_thresh = 1.0f;
    Network net(np);

    // zufällige, schwache statische Gewichte
    std::vector<float> W((size_t)np.n_post * np.n_pre);
    for (size_t k = 0; k < W.size(); ++k) W[k] = 0.3f;  // konstant, kein Lernen
    net.set_weights(W);

    // konstante Eingaberaten: erste Hälfte aktiv, zweite still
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

// Wandelt ein 28x28-Bild (uint8 0..255) in Eingaberaten (Hz) um.
static std::vector<float> image_to_rates(const MnistData& d, int idx, float max_hz) {
    const int px = d.rows * d.cols;
    std::vector<float> rates(px);
    const uint8_t* im = &d.images[(size_t)idx * px];
    for (int p = 0; p < px; ++p) rates[p] = (im[p] / 255.0f) * max_hz;
    return rates;
}

// Gemeinsame Phase-3-Netzparameter (Training und Eval müssen identisch sein).
// w_norm hält die Summe der Eingangsgewichte pro Neuron konstant -> synaptische
// Konkurrenz; starke Homöostase zwingt die Neuronen, verschiedene Ziffern abzudecken.
static NetParams phase3_params(int px) {
    NetParams np;
    np.n_pre = px; np.n_post = 100;
    np.w_inh = 0.6f;
    np.w_norm = 0.2f * px;                                    // ~Summe der Initialgewichte
    np.lif.v_thresh = 1.0f;
    np.lif.theta_plus = 0.05f; np.lif.tau_theta = 1.0e6f;     // moderate Homöostase
    np.stdp.a_plus = 0.004f; np.stdp.a_minus = 0.003f; np.stdp.w_max = 1.0f;
    return np;
}

static int run_phase3() {
    MnistData mn = load_mnist("data/train-images-idx3-ubyte",
                              "data/train-labels-idx1-ubyte");
    const int px = mn.rows * mn.cols;       // 784

    NetParams np = phase3_params(px);
    Network net(np);

    // Gewichte zufällig klein initialisieren (deterministisch genug: feste Formel)
    std::vector<float> W((size_t)np.n_post * np.n_pre);
    for (size_t k = 0; k < W.size(); ++k)
        W[k] = 0.1f + 0.2f * float((k * 1103515245u + 12345u) & 0xFFFF) / 65535.0f;
    net.set_weights(W);

    const int present_steps = 100;   // Schritte je Bild
    const int rest_steps    = 20;    // Ruhepause (alle Raten 0) zwischen Bildern
    const int n_train       = 5000;  // schnelle Iteration; nach Tuning hochskalieren
    const float max_hz      = 80.0f;
    std::vector<float> zero(px, 0.0f);

    for (int s = 0; s < n_train; ++s) {
        auto rates = image_to_rates(mn, s, max_hz);
        for (int t = 0; t < present_steps; ++t) net.step_with_rates(rates, true);
        net.normalize();                                     // Normalisierung pro Bild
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
    std::printf("MNIST geladen: n=%d, %dx%d, label[0]=%d\n",
                mn.n, mn.rows, mn.cols, (int)mn.labels[0]);
    return 0;
}

// Zählt für jedes post-Neuron die Spikes je Klasse über einen Datensatz und
// ordnet jedem Neuron die Klasse mit den meisten Spikes zu. Danach klassifiziert
// es Testbilder per Mehrheit der zugeordneten Neuronen.
static int run_phase3_eval() {
    MnistData mn = load_mnist("data/train-images-idx3-ubyte",
                              "data/train-labels-idx1-ubyte");
    const int px = mn.rows * mn.cols;
    NetParams np = phase3_params(px);
    np.lif.theta_plus = 0.0f;   // kein Homöostase-Drift während des Readouts
    Network net(np);
    // gelernte Gewichte laden
    {
        std::ifstream f("weights_phase3.bin", std::ios::binary);
        int32_t hdr[2]; f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        std::vector<float> W((size_t)hdr[0]*hdr[1]);
        f.read(reinterpret_cast<char*>(W.data()), W.size()*sizeof(float));
        net.set_weights(W);
    }

    const int present_steps = 100; const float max_hz = 80.0f;
    std::vector<float> zero(px, 0.0f);

    // 1) Zuordnung lernen auf assign_n Beispielen (kein STDP -> learn=false)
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

    // 2) Genauigkeit auf test_n Beispielen (disjunkt)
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

// Startparameter für Phase C (werden im Tuning justiert).
static NetParams phaseC_params(int n) {
    NetParams np;
    np.n_pre = n; np.n_post = 12;
    np.w_inh = 0.6f;
    np.w_norm = 0.2f * n;                                  // ~Summe der Initialgewichte
    np.lif.v_thresh = 0.15f;                               // niedrig -> Bootstrap des Feuerns
    np.lif.theta_plus = 0.0f; np.lif.tau_theta = 1.0e5f;   // Homöostase erstmal aus
    np.stdp.a_plus = 0.004f; np.stdp.a_minus = 0.003f; np.stdp.w_max = 1.0f;
    return np;
}

static int run_phaseC() {
    const int N = 64, K = 6;
    PatternSet ps = make_patterns(N, K);
    NetParams np = phaseC_params(N);
    Network net(np);

    // kleine zufällige Initialgewichte (deterministisch)
    std::vector<float> W((size_t)np.n_post * np.n_pre);
    for (size_t kk = 0; kk < W.size(); ++kk)
        W[kk] = 0.1f + 0.2f * float((kk * 1103515245u + 12345u) & 0xFFFF) / 65535.0f;
    net.set_weights(W);

    const int present_steps = 50, rest_steps = 10, n_present = 2000;
    const float on_hz = 150.0f, off_hz = 0.0f;
    std::vector<float> zero(N, 0.0f);

    // Training: zufällige Musterreihenfolge (deterministischer LCG, kein RNG-Builtin)
    unsigned long long order = 88172645463325252ull;
    for (int s = 0; s < n_present; ++s) {
        order = order * 6364136223846793005ull + 1442695040888963407ull;
        int m = (int)((order >> 33) % (unsigned)K);
        auto rates = pattern_to_rates(ps, m, on_hz, off_hz);
        for (int t = 0; t < present_steps; ++t) net.step_with_rates(rates, true);
        net.normalize();
        for (int t = 0; t < rest_steps; ++t) net.step_with_rates(zero, false);
    }

    // Analyse: Antwortmatrix responses[M*K] (kein Lernen)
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
    std::printf("Antwortmatrix (Neuron x Muster), Spikes:\n");
    for (int j = 0; j < np.n_post; ++j) {
        std::printf("  N%2d:", j);
        for (int k = 0; k < K; ++k) std::printf(" %4ld", responses[(size_t)j * K + k]);
        std::printf("\n");
    }
    SelectivityReport r = analyze_selectivity(responses, np.n_post, K);
    std::printf("patterns_covered = %d/%d, mean_selectivity = %.3f\n",
                r.patterns_covered, K, r.mean_selectivity);

    // Matrix als float dumpen (für optionale Heatmap)
    std::vector<float> rf(responses.begin(), responses.end());
    write_weights("selectivity_phaseC.bin", rf, np.n_post, K);
    return 0;
}

// Startparameter für Phase A (werden im Tuning justiert).
static NetParams phaseA_params(int n) {
    NetParams np;
    np.n_pre = n; np.n_post = 4;            // A = 4 Aktionen
    np.w_inh = 0.6f;
    np.w_norm = 0.2f * n;
    np.lif.v_thresh = 0.15f;                // wie Phase C (Bootstrap des Feuerns)
    np.lif.theta_plus = 0.0f;               // Homöostase aus
    np.stdp.a_plus = 0.02f; np.stdp.a_minus = 0.015f; np.stdp.w_max = 1.0f;
    return np;
}

static int run_phaseA() {
    const int N = 64, S = 4, A = 4;
    PatternSet ps = make_patterns(N, S);
    NetParams np = phaseA_params(N);
    Network net(np);
    net.set_rstdp_mode(true, /*elig_decay=*/0.95f, /*lr=*/0.02f);

    // kleine zufällige Initialgewichte (deterministisch)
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
    std::vector<int> recent;   // letzte `window` Ergebnisse (1=korrekt)

    for (int trial = 0; trial < n_trials; ++trial) {
        order = order * 6364136223846793005ull + 1442695040888963407ull;
        int s = (int)((order >> 33) % (unsigned)S);        // Reiz
        auto rates = pattern_to_rates(ps, s, on_hz, off_hz);

        net.clear_eligibility();
        std::vector<long> cnt(A, 0);
        for (int t = 0; t < present_steps; ++t) {
            net.step_with_rates(rates, /*learn=*/true);     // akkumuliert Eligibility
            auto sp = net.post_spikes();
            for (int a = 0; a < A; ++a) cnt[a] += sp[a];
        }
        int action = 0; for (int a = 1; a < A; ++a) if (cnt[a] > cnt[action]) action = a;
        int correct = s;                                    // triviale Umgebung
        float d = (action == correct) ? 1.0f : -1.0f;       // Dopamin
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
    std::printf("phase A done: final hit-rate(last %d) = %.1f%% (Zufall = %.1f%%)\n",
                (int)recent.size(), 100.0 * w / recent.size(), 100.0 / A);
    return 0;
}

// Startparameter für Phase B (werden im Tuning justiert).
static NetParams phaseB_params(int n) {
    NetParams np;
    np.n_pre = n; np.n_post = 2;            // 2 Aktionen: links/rechts
    np.w_inh = 0.6f;
    np.w_norm = 0.2f * n;
    np.lif.v_thresh = 0.15f;                // Bootstrap des Feuerns (wie Phase A/C)
    np.lif.theta_plus = 0.0f;               // Homöostase aus
    np.stdp.a_plus = 0.02f; np.stdp.a_minus = 0.015f; np.stdp.w_max = 1.0f;
    return np;
}

static int run_phaseB() {
    const int N = 64, L = 7, FOOD = 3, A = 2;
    PatternSet ps = make_patterns(N, L);     // L disjunkte Positions-Muster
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
    const float lr0 = 0.03f, lr_halflife = 1500.0f;   // Lernraten-Annealing (Stabilität)
    const int window = 200;
    std::vector<float> zero(N, 0.0f);

    unsigned long long order = 88172645463325252ull;
    std::vector<int> recent_success, recent_steps;

    for (int ep = 0; ep < n_episodes; ++ep) {
        order = order * 6364136223846793005ull + 1442695040888963407ull;
        int start = (int)((order >> 33) % (unsigned)L);
        if (start == FOOD) start = (start + 1) % L;   // nicht auf dem Futter starten
        Track tr = track_make(L, FOOD, start);

        // Lernrate sinkt über die Episoden -> konvergierte Politik wird stabilisiert
        net.set_rstdp_mode(true, 0.98f, lr0 / (1.0f + ep / lr_halflife));

        net.clear_eligibility();
        bool done = false; float reward = 0.0f; int steps = 0;
        while (!done && steps < max_steps) {
            auto rates = pattern_to_rates(ps, tr.pos, on_hz, off_hz);
            std::vector<long> cnt(A, 0);
            for (int t = 0; t < present_steps; ++t) {
                net.step_with_rates(rates, /*learn=*/true);   // Eligibility akkumuliert
                auto sp = net.post_spikes();
                for (int a = 0; a < A; ++a) cnt[a] += sp[a];
            }
            int action = (cnt[1] > cnt[0]) ? 1 : 0;           // bei Gleichstand links
            track_step(tr, action, reward, done);
            ++steps;
        }
        // Verzögerte Belohnung am Episodenende auf die gesamte akkumulierte Eligibility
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
    std::printf("phase B done: success(last %d) = %.1f%% (Optimum avg-steps ~2.0)\n",
                (int)recent_success.size(), 100.0 * s / recent_success.size());
    return 0;
}

// Kombinierte Beobachtung: [Position | Futter] als Eingaberaten (place-cells).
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
    NetParams np = phaseB_params(N);            // n_pre=N, n_post=2, R-STDP-Setup wie Phase B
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
            // Reward-Shaping: Sofort-Belohnung pro Schritt (näher zum Futter = +1)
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

    // Generalisierungs-Eval: greedy (kein Lernen) über ALLE (start,food)-Paare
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

// XOR-Encoder: 4 Subpopulationen [A0|A1|B0|B1] je 16 Neuronen (N=64).
static std::vector<float> xor_obs(int a, int b, float on_hz, float off_hz) {
    std::vector<float> rates(64, off_hz);
    int a_base = a ? 16 : 0;     // A1 : A0
    int b_base = b ? 48 : 32;    // B1 : B0
    for (int i = 0; i < 16; ++i) { rates[a_base + i] = on_hz; rates[b_base + i] = on_hz; }
    return rates;
}

// Greedy-Eval (kein Lernen) über alle 4 Kombinationen, einschichtig. Liefert #korrekt (0..4).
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
        for (int t = 0; t < 10; ++t) net.step_with_rates(z, false);   // Ruhe zwischen Kombis
        if (((c1 > c0) ? 1 : 0) == (a ^ b)) ++correct;
    }
    return correct;
}

// Greedy-Eval, zweischichtig.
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

// Diagnose: Hidden-Spike-Antwort je Neuron x Kombination (00,01,10,11).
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
    std::printf("  Hidden-Antwort (Neuron x Kombi 00,01,10,11):\n");
    for (int j = 0; j < H; ++j) {
        std::printf("    H%2d:", j);
        for (int c = 0; c < 4; ++c) std::printf(" %4ld", mat[j][c]);
        std::printf("\n");
    }
}

// Diagnose: ist der feste Hidden-Code XOR-linear-separierbar? Isoliert Hidden vs. Readout.
static int run_phaseE_diag() {
    const int N = 64, H = 256;
    NetParams nh; nh.n_pre = N; nh.n_post = H; nh.w_inh = 0.0f; nh.w_norm = 0.2f * N;
    nh.lif.v_thresh = 1.2f; nh.lif.theta_plus = 0.0f;
    Network hidden(nh);
    std::vector<float> Wh((size_t)H * N, 0.0f);   // spärliche Konnektivität (K_in pro Neuron)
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
        std::printf("Kombi %d (xor=%d): Hidden-Aktivitaet=%.1f, aktive Neuronen=%.0f\n",
                    c, labels[c], s, nz);
    }
    // Offline-Perzeptron (signierte Gewichte) auf die 4 mittleren Codes, Ziel = XOR.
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
    std::printf("Offline-Perzeptron auf Hidden-Code: %d/4 XOR-Faelle trennbar -> %s\n",
                correct, correct == 4
                    ? "Hidden-Code IST linear separierbar; Bug liegt im spikenden Readout."
                    : "Hidden-Code NICHT separierbar; das Hidden ist zu schwach/uneindeutig.");
    return 0;
}

static int run_phaseE() {
    const int N = 64, A = 2, H = 256;
    const int present_steps = 60, n_trials = 4000, window = 200;
    const float on_hz = 150.0f, off_hz = 0.0f;
    const float lr0 = 0.03f, lr_halflife = 1500.0f;

    // ---------- 1) Einschichtige Kontrolle (N -> A, R-STDP) ----------
    {
        NetParams np; np.n_pre = N; np.n_post = A; np.w_inh = 0.6f; np.w_norm = 0.2f * N;
        np.lif.v_thresh = 0.15f; np.lif.theta_plus = 0.0f;
        np.stdp.a_plus = 0.02f; np.stdp.a_minus = 0.015f; np.stdp.w_max = 1.0f;
        Network net(np);
        std::vector<float> W((size_t)A * N);
        for (size_t k = 0; k < W.size(); ++k)
            W[k] = 0.15f + 0.1f * float((k * 1103515245u + 12345u) & 0xFFFF) / 65535.0f;
        net.set_weights(W); net.normalize();

        unsigned long long order = 88172645463325252ull;
        std::vector<int> recent;
        for (int tr = 0; tr < n_trials; ++tr) {
            order = order * 6364136223846793005ull + 1442695040888963407ull; int a = (int)((order >> 33) & 1u);
            order = order * 6364136223846793005ull + 1442695040888963407ull; int b = (int)((order >> 33) & 1u);
            int label = a ^ b;
            net.set_rstdp_mode(true, 0.95f, lr0 / (1.0f + tr / lr_halflife));
            net.clear_eligibility();
            auto rates = xor_obs(a, b, on_hz, off_hz);
            long c0 = 0, c1 = 0;
            for (int t = 0; t < present_steps; ++t) {
                net.step_with_rates(rates, true);
                auto sp = net.post_spikes(); c0 += sp[0]; c1 += sp[1];
            }
            int action = (c1 > c0) ? 1 : 0;
            net.apply_reward(action == label ? 1.0f : -1.0f); net.normalize();
            recent.push_back(action == label ? 1 : 0);
            if ((int)recent.size() > window) recent.erase(recent.begin());
            if ((tr + 1) % 500 == 0) {
                int s = 0; for (int v : recent) s += v;
                std::printf("  [1-Schicht] trial %d: hit-rate = %.1f%%\n",
                            tr + 1, 100.0 * s / recent.size());
            }
        }
        std::printf("Kontrolle (1 Schicht): greedy-eval = %d/4 korrekt\n",
                    xor_eval_single(net, present_steps, on_hz));
    }

    // ---------- 2) Zweischichtiges Hirn (N -> H STDP -> A R-STDP) ----------
    {
        // Verstecktes Areal als FESTE expansive Zufalls-Projektion (kein Lernen) —
        // wie Kleinhirn/Mushroom-Body: viele Neuronen, hohe Schwelle, starkes WTA ->
        // jede Kombination aktiviert ein eigenes spärliches Muster. (Gelerntes STDP-
        // Hidden bildet nur Einzelmerkmal-Detektoren -> XOR bliebe linear unlösbar.)
        // Random rectified features: KEINE laterale Hemmung, moderate Schwelle als
        // Rektifizierung (Nichtlinearität). Viele Neuronen feuern graduiert & zuverlässig.
        NetParams nh; nh.n_pre = N; nh.n_post = H; nh.w_inh = 0.0f; nh.w_norm = 0.2f * N;
        nh.lif.v_thresh = 1.2f; nh.lif.theta_plus = 0.0f;
        Network hidden(nh);
        std::vector<float> Wh((size_t)H * N, 0.0f);   // spärliche Konnektivität (K_in pro Neuron)
        const int K_in = 6;
        for (int j = 0; j < H; ++j)
            for (int m = 0; m < K_in; ++m) {
                unsigned hh = (unsigned)j * 2654435761u + (unsigned)m * 40503u + 12345u;
                Wh[(size_t)j * N + (hh % (unsigned)N)] = 1.0f;
            }
        hidden.set_weights(Wh); hidden.normalize();

        NetParams nm; nm.n_pre = H; nm.n_post = A; nm.w_inh = 0.6f; nm.w_norm = 0.0f;        // Readout ohne Normalisierung (frei diskriminativ)
        nm.lif.v_thresh = 0.1f; nm.lif.theta_plus = 0.0f;
        nm.stdp.a_plus = 0.02f; nm.stdp.a_minus = 0.015f; nm.stdp.w_max = 1.0f;
        Network motor(nm);
        std::vector<float> Wm((size_t)A * H);
        for (size_t k = 0; k < Wm.size(); ++k)
            Wm[k] = 0.15f + 0.1f * float((k * 40503u + 7u) & 0xFFFF) / 65535.0f;
        motor.set_weights(Wm); motor.normalize();

        unsigned long long order = 88172645463325252ull;
        std::vector<int> recent;
        for (int tr = 0; tr < n_trials; ++tr) {
            order = order * 6364136223846793005ull + 1442695040888963407ull; int a = (int)((order >> 33) & 1u);
            order = order * 6364136223846793005ull + 1442695040888963407ull; int b = (int)((order >> 33) & 1u);
            int label = a ^ b;
            motor.set_rstdp_mode(true, 0.95f, lr0 / (1.0f + tr / lr_halflife));
            motor.clear_eligibility();
            auto rates = xor_obs(a, b, on_hz, off_hz);
            long c0 = 0, c1 = 0;
            for (int t = 0; t < present_steps; ++t) {
                hidden.step_with_rates(rates, false);                  // festes Hidden, kein Lernen
                motor.step_with_pre_spikes(hidden.post_spikes(), true); // nur der Readout lernt
                auto sp = motor.post_spikes(); c0 += sp[0]; c1 += sp[1];
            }
            int action = (c1 > c0) ? 1 : 0;
            motor.apply_reward(action == label ? 1.0f : -1.0f); motor.normalize();
            recent.push_back(action == label ? 1 : 0);
            if ((int)recent.size() > window) recent.erase(recent.begin());
            if ((tr + 1) % 500 == 0) {
                int s = 0; for (int v : recent) s += v;
                std::printf("  [2-Schicht] trial %d: hit-rate = %.1f%%\n",
                            tr + 1, 100.0 * s / recent.size());
            }
        }
        xor_hidden_report(hidden, present_steps, on_hz, H);
        std::printf("Tiefes Hirn (2 Schichten): greedy-eval = %d/4 korrekt\n",
                    xor_eval_two(hidden, motor, present_steps, on_hz));
    }
    return 0;
}

int main(int argc, char** argv) {
    // Sonderbehandlung für --phase E
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "E-diag") == 0) return run_phaseE_diag();

    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "E") == 0) return run_phaseE();

    // Sonderbehandlung für --phase D
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "D") == 0) return run_phaseD();

    // Sonderbehandlung für --phase B
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "B") == 0) return run_phaseB();

    // Sonderbehandlung für --phase A
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "A") == 0) return run_phaseA();

    // Sonderbehandlung für --phase C
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "C") == 0) return run_phaseC();

    // Sonderbehandlung für --phase 3-check
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "3-check") == 0) return run_phase3_check();

    // Sonderbehandlung für --phase 3-eval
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
