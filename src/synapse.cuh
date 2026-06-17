#pragma once
#include "config.cuh"

// I_post[j] = sum_i W[j*n_pre + i] * pre_spikes[i]
void synapse_current(const float* W, const unsigned char* pre_spikes,
                     float* I_post, int n_post, int n_pre);

// Lateral inhibition: subtracts w_inh * (number of other firing post-neurons) from I_post.
void lateral_inhibition(float* I_post, const unsigned char* post_spikes,
                        int n_post, float w_inh);

// Trace update: trace = trace*decay + spike. decay = exp(-dt/tau).
void trace_update(float* trace, const unsigned char* spikes, int n, float decay);

// STDP: dw = a_plus*pre_trace (on post-spike) - a_minus*post_trace (on pre-spike),
// W clipped to [0, w_max].
void stdp_update(float* W, const unsigned char* pre_spikes,
                 const unsigned char* post_spikes, const float* pre_trace,
                 const float* post_trace, int n_post, int n_pre, StdpParams p);

// Weight normalization: scales each post-neuron's input weights so that
// their sum = target (enforces synaptic competition). target<=0 => no-op.
void normalize_weights(float* W, int n_post, int n_pre, float target);

// R-STDP: accumulates the STDP change into an eligibility trace (NO W update).
// elig = elig*decay + (a_plus*pre_trace on post-spike) - (a_minus*post_trace on pre-spike).
void rstdp_accumulate(float* elig, const unsigned char* pre_spikes,
                      const unsigned char* post_spikes, const float* pre_trace,
                      const float* post_trace, int n_post, int n_pre,
                      StdpParams p, float elig_decay);

// Reward-gated Update: W = clip(W + lr*d*elig, 0, w_max).
void reward_update(float* W, const float* elig, int n_post, int n_pre,
                   float lr, float d, float w_max);

// Per-post-neuron modulated update: W[j,i] = clip(W[j,i] + lr*d[j]*elig[j,i]).
// Generalizes reward_update to a modulator VECTOR (one value per post-neuron)
// instead of a global scalar. This makes it possible to implement feedback alignment
// as a three-factor rule: each hidden layer gets its own (projected) error signal.
void reward_update_vec(float* W, const float* elig, const float* d_per_post,
                       int n_post, int n_pre, float lr, float w_max);
