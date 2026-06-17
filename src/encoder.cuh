#pragma once

// Poisson rate encoding: generates a spike for each neuron with probability
// rate_hz * dt_ms / 1000. `seed` is fixed per run, `step` = time step.
void poisson_encode(const float* rates_hz, unsigned char* spikes, int n,
                    float dt_ms, unsigned long long seed, unsigned long long step);
