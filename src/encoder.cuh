#pragma once

// Poisson-Rate-Encoding: erzeugt für jedes Neuron mit Wahrscheinlichkeit
// rate_hz * dt_ms / 1000 einen Spike. `seed` fix pro Lauf, `step` = Zeitschritt.
void poisson_encode(const float* rates_hz, unsigned char* spikes, int n,
                    float dt_ms, unsigned long long seed, unsigned long long step);
