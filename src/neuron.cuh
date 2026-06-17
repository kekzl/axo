#pragma once
#include "config.cuh"

// One LIF time step for n neurons. Writes spikes (0/1) to `spikes`.
void lif_update(float* v, float* theta, const float* I,
                unsigned char* spikes, int n, LifParams p);
