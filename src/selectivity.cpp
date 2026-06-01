#include "selectivity.h"

SelectivityReport analyze_selectivity(const std::vector<long>& responses, int M, int K) {
    SelectivityReport r;
    std::vector<unsigned char> covered((size_t)K, 0);
    double sel_sum = 0.0; int active_neurons = 0;
    for (int m = 0; m < M; ++m) {
        long sum = 0, best = -1; int arg = 0;
        for (int k = 0; k < K; ++k) {
            long v = responses[(size_t)m * K + k];
            sum += v;
            if (v > best) { best = v; arg = k; }
        }
        if (sum > 0) {
            covered[arg] = 1;
            sel_sum += (double)best / (double)sum;
            ++active_neurons;
        }
    }
    int c = 0; for (int k = 0; k < K; ++k) c += covered[k];
    r.patterns_covered = c;
    r.mean_selectivity = active_neurons ? (float)(sel_sum / active_neurons) : 0.0f;
    return r;
}
