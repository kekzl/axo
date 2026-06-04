#pragma once
#include "config.cuh"
#include <vector>

// Besitzt alle Device-Arrays eines zweischichtigen Netzes (pre -> post)
// und treibt den Zeitschritt-Loop. Lernen (STDP) ist ab Phase 2 aktiv.
class Network {
public:
    explicit Network(NetParams params);
    ~Network();
    Network(const Network&) = delete;
    Network& operator=(const Network&) = delete;

    void set_weights(const std::vector<float>& W);     // Größe n_post*n_pre
    std::vector<float> get_weights() const;

    // Treibt einen Zeitschritt mit extern gegebenen pre-Spikes.
    void step_with_pre_spikes(const std::vector<unsigned char>& pre, bool learn);

    // Treibt einen Zeitschritt, wobei pre-Spikes intern via Poisson aus `rates_hz` erzeugt werden.
    void step_with_rates(const std::vector<float>& rates_hz, bool learn);

    std::vector<unsigned char> post_spikes() const;     // letzter Schritt

    int n_post() const { return p_.n_post; }
    int n_pre()  const { return p_.n_pre; }

    // Normalisiert die Eingangsgewichte jedes Neurons auf w_norm (synaptische
    // Konkurrenz). Aufruf z.B. einmal pro Bild statt jeden Zeitschritt.
    void normalize();

    // Homöostase-Zustand (adaptive Schwelle theta je Neuron) lesen/setzen. Für
    // kontinuierliches Lernen: theta merkt sich "belegte" Neuronen (Müdigkeit
    // schützt altes Wissen). Zum reinen Gewichts-Readout vor der Messung sichern,
    // null setzen, danach wiederherstellen.
    std::vector<float> get_theta() const;
    void set_theta(const std::vector<float>& theta);   // Größe n_post

    // R-STDP-Modus: Plastizität fließt in Eligibility-Spuren statt direkt ins Gewicht.
    void set_rstdp_mode(bool on, float elig_decay, float lr);
    void clear_eligibility();
    void apply_reward(float d);   // W += lr*d*elig (geclippt auf [0, w_max])

    // Feedback-Alignment: ein Modulator je post-Neuron (Größe n_post) statt eines
    // globalen Skalars. W[j,i] += lr*d[j]*elig[j,i]. Damit lernt eine versteckte
    // Schicht aus einem (durch feste Zufallsgewichte) projizierten Fehlersignal.
    void apply_reward_vec(const std::vector<float>& d_per_post);

private:
    void run_step(bool learn);

    NetParams p_;
    unsigned long long step_ = 0;
    unsigned long long seed_ = 0xC11Eull;

    // Device
    float* d_W_ = nullptr;
    float* d_v_ = nullptr;
    float* d_theta_ = nullptr;
    float* d_I_ = nullptr;
    float* d_pre_trace_ = nullptr;
    float* d_post_trace_ = nullptr;
    float* d_rates_ = nullptr;
    unsigned char* d_pre_ = nullptr;
    unsigned char* d_post_ = nullptr;

    bool  rstdp_mode_ = false;
    float elig_decay_ = 0.99f;
    float lr_ = 0.01f;
    float* d_elig_ = nullptr;
    float* d_mod_ = nullptr;   // Modulator-Vektor (n_post) für Feedback-Alignment
};
