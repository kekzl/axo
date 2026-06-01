#include "check.h"
#include "selectivity.h"
#include <vector>

int main() {
    // perfekte Diagonale M=K=4
    {
        int M = 4, K = 4; std::vector<long> r((size_t)M * K, 0);
        for (int m = 0; m < M; ++m) r[(size_t)m * K + m] = 10;
        auto s = analyze_selectivity(r, M, K);
        CHECK(s.patterns_covered == 4);
        CHECK_NEAR(s.mean_selectivity, 1.0, 1e-6);
    }
    // alle gleich -> jedes Neuron argmax=0 -> covered=1, selectivity=1/K
    {
        int M = 4, K = 4; std::vector<long> r((size_t)M * K, 5);
        auto s = analyze_selectivity(r, M, K);
        CHECK(s.patterns_covered == 1);
        CHECK_NEAR(s.mean_selectivity, 0.25, 1e-6);
    }
    // stummes Neuron (sum=0) wird ignoriert
    {
        int M = 2, K = 2; std::vector<long> r = {10, 0,   0, 0};
        auto s = analyze_selectivity(r, M, K);
        CHECK(s.patterns_covered == 1);
        CHECK_NEAR(s.mean_selectivity, 1.0, 1e-6);
    }
    REPORT();
}
