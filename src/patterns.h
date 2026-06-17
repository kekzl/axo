#pragma once
#include <vector>

// K fixed binary patterns over N input neurons.
struct PatternSet {
    int n = 0;                          // input neurons
    int k = 0;                          // number of patterns
    std::vector<unsigned char> active;  // k*n: active[m*n + i] = 1 if neuron i is in pattern m
};

// K disjoint block patterns: neuron i belongs to pattern (i*k/n).
PatternSet make_patterns(int n, int k);

// Pattern m -> input rates (Hz): active neurons on_hz, inactive off_hz.
std::vector<float> pattern_to_rates(const PatternSet& ps, int m, float on_hz, float off_hz);
