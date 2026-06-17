#pragma once
#include <vector>

struct SelectivityReport {
    int   patterns_covered = 0;   // number of distinct preferred patterns
    float mean_selectivity = 0.0f;// mean of max/sum over active neurons
};

// responses: M*K row-major, responses[m*K + k] = spikes of neuron m to pattern k.
SelectivityReport analyze_selectivity(const std::vector<long>& responses, int M, int K);
