#pragma once
#include "config.cuh"
#include <vector>

// Owns all device arrays of a two-layer network (pre -> post)
// and drives the time-step loop. Learning (STDP) is active from phase 2 on.
class Network {
public:
    explicit Network(NetParams params);
    ~Network();
    Network(const Network&) = delete;
    Network& operator=(const Network&) = delete;

    void set_weights(const std::vector<float>& W);     // size n_post*n_pre
    std::vector<float> get_weights() const;

    // Drives one time step with externally supplied pre-spikes.
    void step_with_pre_spikes(const std::vector<unsigned char>& pre, bool learn);

    // Drives one time step, where pre-spikes are generated internally via Poisson from `rates_hz`.
    void step_with_rates(const std::vector<float>& rates_hz, bool learn);

    std::vector<unsigned char> post_spikes() const;     // last step

    int n_post() const { return p_.n_post; }
    int n_pre()  const { return p_.n_pre; }

    // Normalizes each neuron's input weights to w_norm (synaptic
    // competition). Call e.g. once per image instead of every time step.
    void normalize();

    // Read/set the homeostasis state (adaptive threshold theta per neuron). For
    // continuous learning: theta remembers "occupied" neurons (fatigue
    // protects old knowledge). For a pure weight readout, save it before the
    // measurement, set it to zero, then restore afterwards.
    std::vector<float> get_theta() const;
    void set_theta(const std::vector<float>& theta);   // size n_post

    // R-STDP mode: plasticity flows into eligibility traces instead of directly into the weight.
    void set_rstdp_mode(bool on, float elig_decay, float lr);
    void clear_eligibility();
    void apply_reward(float d);   // W += lr*d*elig (clipped to [0, w_max])

    // Feedback alignment: one modulator per post-neuron (size n_post) instead of a
    // global scalar. W[j,i] += lr*d[j]*elig[j,i]. This lets a hidden
    // layer learn from an error signal projected (via fixed random weights).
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
    float* d_mod_ = nullptr;   // modulator vector (n_post) for feedback alignment
};
