#include "patterns.h"

PatternSet make_patterns(int n, int k) {
    PatternSet ps; ps.n = n; ps.k = k;
    ps.active.assign((size_t)k * n, 0);
    for (int i = 0; i < n; ++i) {
        int m = (int)((long)i * k / n);   // block assignment 0..k-1
        ps.active[(size_t)m * n + i] = 1;
    }
    return ps;
}

std::vector<float> pattern_to_rates(const PatternSet& ps, int m, float on_hz, float off_hz) {
    std::vector<float> rates(ps.n);
    const unsigned char* row = &ps.active[(size_t)m * ps.n];
    for (int i = 0; i < ps.n; ++i) rates[i] = row[i] ? on_hz : off_hz;
    return rates;
}
