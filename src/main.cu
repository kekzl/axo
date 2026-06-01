#include "network.cuh"
#include "io.h"
#include "mnist.h"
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

int main(int argc, char** argv) {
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
