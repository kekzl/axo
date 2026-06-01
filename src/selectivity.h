#pragma once
#include <vector>

struct SelectivityReport {
    int   patterns_covered = 0;   // Anzahl verschiedener bevorzugter Muster
    float mean_selectivity = 0.0f;// Mittel über aktive Neuronen von max/sum
};

// responses: M*K row-major, responses[m*K + k] = Spikes von Neuron m auf Muster k.
SelectivityReport analyze_selectivity(const std::vector<long>& responses, int M, int K);
