#pragma once
#include "config.cuh"

// I_post[j] = sum_i W[j*n_pre + i] * pre_spikes[i]
void synapse_current(const float* W, const unsigned char* pre_spikes,
                     float* I_post, int n_post, int n_pre);

// Laterale Hemmung: zieht w_inh * (Anzahl anderer feuernder post-Neuronen) von I_post ab.
void lateral_inhibition(float* I_post, const unsigned char* post_spikes,
                        int n_post, float w_inh);

// Trace-Update: trace = trace*decay + spike. decay = exp(-dt/tau).
void trace_update(float* trace, const unsigned char* spikes, int n, float decay);

// STDP: dw = a_plus*pre_trace (bei post-Spike) - a_minus*post_trace (bei pre-Spike),
// W geclippt auf [0, w_max].
void stdp_update(float* W, const unsigned char* pre_spikes,
                 const unsigned char* post_spikes, const float* pre_trace,
                 const float* post_trace, int n_post, int n_pre, StdpParams p);

// Gewichts-Normalisierung: skaliert die Eingangsgewichte jedes post-Neurons so,
// dass ihre Summe = target ist (erzwingt synaptische Konkurrenz). target<=0 => no-op.
void normalize_weights(float* W, int n_post, int n_pre, float target);

// R-STDP: akkumuliert die STDP-Änderung in eine Eligibility-Spur (KEIN W-Update).
// elig = elig*decay + (a_plus*pre_trace bei post-Spike) - (a_minus*post_trace bei pre-Spike).
void rstdp_accumulate(float* elig, const unsigned char* pre_spikes,
                      const unsigned char* post_spikes, const float* pre_trace,
                      const float* post_trace, int n_post, int n_pre,
                      StdpParams p, float elig_decay);

// Reward-gated Update: W = clip(W + lr*d*elig, 0, w_max).
void reward_update(float* W, const float* elig, int n_post, int n_pre,
                   float lr, float d, float w_max);

// Pro-Post-Neuron modulierter Update: W[j,i] = clip(W[j,i] + lr*d[j]*elig[j,i]).
// Verallgemeinert reward_update auf einen Modulator-VEKTOR (ein Wert je post-Neuron)
// statt eines globalen Skalars. Damit lässt sich Feedback-Alignment als Drei-Faktor-
// Regel umsetzen: jede Hidden-Schicht bekommt ihr eigenes (projiziertes) Fehlersignal.
void reward_update_vec(float* W, const float* elig, const float* d_per_post,
                       int n_post, int n_pre, float lr, float w_max);
