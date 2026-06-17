#pragma once

struct LifParams {
    float v_rest    = 0.0f;
    float v_reset   = 0.0f;
    float v_thresh  = 1.0f;    // base threshold
    float tau_m     = 20.0f;   // ms, membrane time constant
    float dt        = 1.0f;    // ms, time step
    float theta_plus = 0.0f;   // homeostasis increment (phase 1: 0)
    float tau_theta = 1.0e4f;  // ms, threshold decay
};

struct StdpParams {
    float a_plus    = 0.0f;    // potentiation learning rate (phase 1: 0)
    float a_minus   = 0.0f;    // depression learning rate (phase 1: 0)
    float tau_pre   = 20.0f;   // ms
    float tau_post  = 20.0f;   // ms
    float w_max     = 1.0f;
};

struct NetParams {
    int   n_pre   = 0;
    int   n_post  = 0;
    float w_inh   = 0.0f;      // lateral inhibition (phase 1: 0)
    float w_norm  = 0.0f;      // target sum of input weights per neuron (0 = off)
    LifParams  lif{};
    StdpParams stdp{};
};

constexpr int BLOCK = 256;
inline int grid(int n) { return (n + BLOCK - 1) / BLOCK; }
