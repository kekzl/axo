#pragma once
#include <cstdio>
#include <cmath>

static int g_failures = 0;

#define CHECK(cond)                                                       \
    do { if (!(cond)) { std::printf("FAIL %s:%d: %s\n", __FILE__,         \
        __LINE__, #cond); ++g_failures; } } while (0)

#define CHECK_NEAR(a, b, eps)                                             \
    do { double da__=(a), db__=(b), de__=(eps);                           \
        if (std::fabs(da__-db__) > de__) { std::printf(                   \
        "FAIL %s:%d: |%g - %g| > %g\n", __FILE__, __LINE__, da__, db__,   \
        de__); ++g_failures; } } while (0)

#define REPORT()                                                          \
    do { if (g_failures) { std::printf("%d failure(s)\n", g_failures);    \
        return 1; } std::printf("OK\n"); return 0; } while (0)
