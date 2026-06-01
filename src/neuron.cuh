#pragma once
#include "config.cuh"

// Ein LIF-Zeitschritt für n Neuronen. Schreibt Spikes (0/1) nach `spikes`.
void lif_update(float* v, float* theta, const float* I,
                unsigned char* spikes, int n, LifParams p);
