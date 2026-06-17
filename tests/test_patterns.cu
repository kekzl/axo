#include "check.h"
#include "patterns.h"

int main() {
    PatternSet ps = make_patterns(64, 6);
    CHECK(ps.n == 64);
    CHECK(ps.k == 6);
    // each neuron belongs to exactly one pattern
    for (int i = 0; i < 64; ++i) {
        int cnt = 0;
        for (int m = 0; m < 6; ++m) cnt += ps.active[(size_t)m * 64 + i];
        CHECK(cnt == 1);
    }
    // each pattern has >=1 active neuron; sum of all active == n
    long total = 0;
    for (int m = 0; m < 6; ++m) {
        int a = 0;
        for (int i = 0; i < 64; ++i) a += ps.active[(size_t)m * 64 + i];
        CHECK(a >= 1);
        total += a;
    }
    CHECK(total == 64);
    // pattern_to_rates: active -> on_hz, otherwise off_hz
    auto r = pattern_to_rates(ps, 0, 60.0f, 0.0f);
    CHECK((int)r.size() == 64);
    for (int i = 0; i < 64; ++i) {
        if (ps.active[i]) CHECK_NEAR(r[i], 60.0, 1e-6);
        else              CHECK_NEAR(r[i], 0.0, 1e-6);
    }
    REPORT();
}
