#pragma once
#include <vector>

// K feste binäre Muster über N Eingabeneuronen.
struct PatternSet {
    int n = 0;                          // Eingabeneuronen
    int k = 0;                          // Anzahl Muster
    std::vector<unsigned char> active;  // k*n: active[m*n + i] = 1 wenn Neuron i in Muster m
};

// K disjunkte Blockmuster: Neuron i gehört zu Muster (i*k/n).
PatternSet make_patterns(int n, int k);

// Muster m -> Eingaberaten (Hz): aktive Neuronen on_hz, inaktive off_hz.
std::vector<float> pattern_to_rates(const PatternSet& ps, int m, float on_hz, float off_hz);
