# Self-organization (Phase C) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Prove that the SNN forms neuron selectivity on its own from a stream of K fixed synthetic patterns, measured objectively via a response matrix (target: patterns_covered = 6/6, mean_selectivity > 0.5).

**Architecture:** Reuse of the unchanged SNN core. New: a pattern generator/encoder (host), a pure selectivity analyzer (host, testable), an experiment driver `--phase C` (training on randomly chosen patterns → analysis → report). Small (N=64→M=12), runs in seconds.

**Tech Stack:** C++23/CUDA (existing), CMake/CTest, Docker `build`/`viz` services. Tests via `tests/check.h`.

**Conventions (existing):** Time ms, rates Hz. `W` row-major `[n_post][n_pre]`. Response matrix `responses` row-major `[M][K]`, index `m*K + k`. Kernel block 256.

---

## File structure (new/changed)

```
src/patterns.h / patterns.cpp        # K fixed patterns + pattern->rates (host)
src/selectivity.h / selectivity.cpp  # response matrix -> metrics (host, pure)
src/main.cu                          # + run_phaseC(), CLI --phase C
tests/test_patterns.cu               # pattern properties
tests/test_selectivity.cu            # metric logic
viz/plot_selectivity.py              # optional heatmap
CMakeLists.txt                       # patterns.cpp/selectivity.cpp + 2 tests
```

---

### Task C.1: Pattern module

**Files:**
- Create: `src/patterns.h`, `src/patterns.cpp`, `tests/test_patterns.cu`
- Modify: `CMakeLists.txt`

- [ ] **Step 1: Extend CMakeLists.txt (patterns only)**

In `target_sources(cllm_core PRIVATE ...)`, add the line `src/patterns.cpp`. In the test `foreach(... )`, extend the list to `test_neuron test_encoder test_synapse test_network test_patterns`. (Do NOT enter selectivity.cpp/test_selectivity here — otherwise CMake aborts at configure time because the file does not exist yet; C.2 does that.)

- [ ] **Step 2: Write a failing test**

`tests/test_patterns.cu`:

```cpp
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
```

- [ ] **Step 3: Test fails (no patterns.h)**

Run: `docker compose run --rm build bash -c "cmake -S . -B build -G Ninja && cmake --build build --target test_patterns"`
Expected: compile error.

- [ ] **Step 4: Write patterns.h + patterns.cpp**

`src/patterns.h`:

```cpp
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
```

`src/patterns.cpp`:

```cpp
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
```

- [ ] **Step 5: Test green**

Run: `docker compose run --rm build bash -c "cmake -S . -B build -G Ninja && cmake --build build --target test_patterns && ./build/test_patterns"`
Expected: `OK`

- [ ] **Step 6: Commit**

```bash
git add src/patterns.h src/patterns.cpp tests/test_patterns.cu CMakeLists.txt
git commit -m "feat: synthetic pattern set + encoder (phase C)"
```

---

### Task C.2: Selectivity analyzer

**Files:**
- Create: `src/selectivity.h`, `src/selectivity.cpp`, `tests/test_selectivity.cu`

- [ ] **Step 0: Extend CMakeLists.txt (selectivity)**

In `target_sources(cllm_core PRIVATE ...)`, add the line `src/selectivity.cpp`. In the test `foreach(... )`, append `test_selectivity` to the list.

- [ ] **Step 1: Write a failing test**

`tests/test_selectivity.cu`:

```cpp
#include "check.h"
#include "selectivity.h"
#include <vector>

int main() {
    // perfect diagonal M=K=4
    {
        int M = 4, K = 4; std::vector<long> r((size_t)M * K, 0);
        for (int m = 0; m < M; ++m) r[(size_t)m * K + m] = 10;
        auto s = analyze_selectivity(r, M, K);
        CHECK(s.patterns_covered == 4);
        CHECK_NEAR(s.mean_selectivity, 1.0, 1e-6);
    }
    // all equal -> each neuron argmax=0 -> covered=1, selectivity=1/K
    {
        int M = 4, K = 4; std::vector<long> r((size_t)M * K, 5);
        auto s = analyze_selectivity(r, M, K);
        CHECK(s.patterns_covered == 1);
        CHECK_NEAR(s.mean_selectivity, 0.25, 1e-6);
    }
    // silent neuron (sum=0) is ignored
    {
        int M = 2, K = 2; std::vector<long> r = {10, 0,   0, 0};
        auto s = analyze_selectivity(r, M, K);
        CHECK(s.patterns_covered == 1);
        CHECK_NEAR(s.mean_selectivity, 1.0, 1e-6);
    }
    REPORT();
}
```

- [ ] **Step 2: Test fails**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_selectivity"`
Expected: compile error (no selectivity.h).

- [ ] **Step 3: Write selectivity.h + selectivity.cpp**

`src/selectivity.h`:

```cpp
#pragma once
#include <vector>

struct SelectivityReport {
    int   patterns_covered = 0;   // number of distinct preferred patterns
    float mean_selectivity = 0.0f;// mean over active neurons of max/sum
};

// responses: M*K row-major, responses[m*K + k] = spikes of neuron m to pattern k.
SelectivityReport analyze_selectivity(const std::vector<long>& responses, int M, int K);
```

`src/selectivity.cpp`:

```cpp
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
```

- [ ] **Step 4: Both new tests green**

Run: `docker compose run --rm build bash -c "cmake -S . -B build -G Ninja && cmake --build build -j && ctest --test-dir build --output-on-failure"`
Expected: all 6 tests `Passed` (incl. `test_patterns`, `test_selectivity`).

- [ ] **Step 5: Commit**

```bash
git add src/selectivity.h src/selectivity.cpp tests/test_selectivity.cu
git commit -m "feat: selectivity analyzer (response matrix metrics)"
```

---

### Task C.3: Phase C driver + execution

**Files:**
- Modify: `src/main.cu`
- Create: `viz/plot_selectivity.py`

- [ ] **Step 1: main.cu — includes + Phase C parameters + driver**

At the top of `src/main.cu`, add: `#include "patterns.h"` and `#include "selectivity.h"`.

Insert before `int main(...)`:

```cpp
// Start parameters for Phase C (adjusted during tuning).
static NetParams phaseC_params(int n) {
    NetParams np;
    np.n_pre = n; np.n_post = 12;
    np.w_inh = 0.6f;
    np.w_norm = 0.2f * n;                                  // ~sum of the initial weights
    np.lif.v_thresh = 1.0f;
    np.lif.theta_plus = 0.05f; np.lif.tau_theta = 1.0e5f;  // moderate homeostasis
    np.stdp.a_plus = 0.004f; np.stdp.a_minus = 0.003f; np.stdp.w_max = 1.0f;
    return np;
}

static int run_phaseC() {
    const int N = 64, K = 6;
    PatternSet ps = make_patterns(N, K);
    NetParams np = phaseC_params(N);
    Network net(np);

    // small random initial weights (deterministic)
    std::vector<float> W((size_t)np.n_post * np.n_pre);
    for (size_t kk = 0; kk < W.size(); ++kk)
        W[kk] = 0.1f + 0.2f * float((kk * 1103515245u + 12345u) & 0xFFFF) / 65535.0f;
    net.set_weights(W);

    const int present_steps = 50, rest_steps = 10, n_present = 2000;
    const float on_hz = 60.0f, off_hz = 0.0f;
    std::vector<float> zero(N, 0.0f);

    // training: random pattern order (deterministic LCG, no RNG builtin)
    unsigned long long order = 88172645463325252ull;
    for (int s = 0; s < n_present; ++s) {
        order = order * 6364136223846793005ull + 1442695040888963407ull;
        int m = (int)((order >> 33) % (unsigned)K);
        auto rates = pattern_to_rates(ps, m, on_hz, off_hz);
        for (int t = 0; t < present_steps; ++t) net.step_with_rates(rates, true);
        net.normalize();
        for (int t = 0; t < rest_steps; ++t) net.step_with_rates(zero, false);
    }

    // analysis: response matrix responses[M*K] (no learning)
    const int analysis_steps = 80;
    std::vector<long> responses((size_t)np.n_post * K, 0);
    for (int k = 0; k < K; ++k) {
        auto rates = pattern_to_rates(ps, k, on_hz, off_hz);
        std::vector<long> cnt(np.n_post, 0);
        for (int t = 0; t < analysis_steps; ++t) {
            net.step_with_rates(rates, false);
            auto sp = net.post_spikes();
            for (int j = 0; j < np.n_post; ++j) cnt[j] += sp[j];
        }
        for (int t = 0; t < rest_steps; ++t) net.step_with_rates(zero, false);
        for (int j = 0; j < np.n_post; ++j) responses[(size_t)j * K + k] = cnt[j];
    }

    // report
    std::printf("Response matrix (neuron x pattern), spikes:\n");
    for (int j = 0; j < np.n_post; ++j) {
        std::printf("  N%2d:", j);
        for (int k = 0; k < K; ++k) std::printf(" %4ld", responses[(size_t)j * K + k]);
        std::printf("\n");
    }
    SelectivityReport r = analyze_selectivity(responses, np.n_post, K);
    std::printf("patterns_covered = %d/%d, mean_selectivity = %.3f\n",
                r.patterns_covered, K, r.mean_selectivity);

    // dump the matrix as float (for the optional heatmap)
    std::vector<float> rf(responses.begin(), responses.end());
    write_weights("selectivity_phaseC.bin", rf, np.n_post, K);
    return 0;
}
```

- [ ] **Step 2: CLI — `--phase C` special branch**

In `main(...)`, before the numeric `switch`, analogous to `3-check`:

```cpp
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "C") == 0) return run_phaseC();
```

- [ ] **Step 3: Write viz/plot_selectivity.py**

```python
import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv) > 1 else "selectivity_phaseC.bin"
out = sys.argv[2] if len(sys.argv) > 2 else "viz/out/selectivity.png"

with open(path, "rb") as f:
    M, K = np.fromfile(f, dtype=np.int32, count=2)
    R = np.fromfile(f, dtype=np.float32, count=M * K).reshape(M, K)

os.makedirs(os.path.dirname(out), exist_ok=True)
plt.figure(figsize=(K, M * 0.5 + 1))
plt.imshow(R, cmap="hot", aspect="auto")
plt.colorbar(label="Spikes")
plt.xlabel("pattern"); plt.ylabel("neuron")
plt.title("Response matrix (Phase C)")
plt.tight_layout(); plt.savefig(out, dpi=120)
print(f"wrote {out}")
```

- [ ] **Step 4: Build & run (the result is data, not a gate)**

Run: `docker compose run --rm build bash -c "cmake --build build -j && ./build/cllm --phase C"`
Expected: runs in seconds, prints the response matrix + `patterns_covered = ?/6, mean_selectivity = ?`. Report the actual value. (Tuning follows in C.4 — this step only requires that it runs and outputs a metric.)

- [ ] **Step 5: Tests still green**

Run: `docker compose run --rm build bash -c "ctest --test-dir build --output-on-failure"`
Expected: 6/6 Passed.

- [ ] **Step 6: Commit**

```bash
git add src/main.cu viz/plot_selectivity.py
git commit -m "feat: phase C driver (self-organization on synthetic patterns) + selectivity heatmap"
```

---

### Task C.4: Tune the learning dynamics until self-organization (controller-driven)

**Goal:** `patterns_covered = 6/6` and `mean_selectivity > 0.5`. Fast iteration (seconds/run) on known ground truth.

- [ ] **Step 1: Measure the baseline** — note the output from C.3 as the starting point.
- [ ] **Step 2: Adjust deliberately, one quantity at a time, with justification.** Heuristic order:
  1. **Lateral inhibition `w_inh`** ↑, if too many neurons respond to every pattern (no competition) → values e.g. 0.6 → 1.5 → 3.0.
  2. **Homeostasis `theta_plus`** ↑ (e.g. 0.05 → 0.1 → 0.3), if a few neurons dominate all patterns (forces coverage); `tau_theta` controls persistence.
  3. **STDP ratio** `a_plus`/`a_minus` and magnitude, if weights learn too slowly/too unstably.
  4. **`present_steps` / `on_hz`**, if neurons fire too little/too much per presentation.
  5. **`n_present`** ↑, if the fields have not converged yet.
- [ ] **Step 3: After each change, rebuild + `--phase C`, check the metric, look at the heatmap as needed.** Briefly document each change and its effect.
- [ ] **Step 4: Once 6/6 & >0.5 is reached:** lock in the final values in `phaseC_params()`.
- [ ] **Step 5: Commit the final parameters**

```bash
git add src/main.cu
git commit -m "tune: phase C reaches patterns_covered=6/6, selectivity>0.5"
```

> Note: If disjoint patterns are too easy/too hard, that is a legitimate finding — document it. No silent capping: report the values reached honestly.

---

### Task C.5: README + stability note

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Extend the README with the Phase C workflow**

```markdown
## Phase C: self-organization (synthetic patterns)
No external dataset needed.
1. Run:       docker compose run --rm build ./build/cllm --phase C
2. Heatmap:   docker compose run --rm viz bash -c "pip install -q -r viz/requirements.txt && python viz/plot_selectivity.py selectivity_phaseC.bin viz/out/selectivity.png"

Success: patterns_covered = 6/6 and mean_selectivity > 0.5 — each pattern is
represented by its own neurons. These stabilized learning parameters carry over into Phase A.
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: phase C self-organization workflow"
```

---

## Self-Review (plan author)

- **Spec coverage:** patterns (§4 patterns) → C.1; analyzer (§4 selectivity) → C.2; driver `--phase C` + report + heatmap (§4 main/viz) → C.3; objective success metric (§3, §5) → C.2 logic + C.4 tuning; stability/success → C.4. SNN core unchanged (only new host modules + main).
- **Placeholders:** No TODO/TBD in code steps. C.4 is deliberately an experimental tuning loop with an objective stopping criterion (6/6 & >0.5), not an open placeholder.
- **Type consistency:** `PatternSet`/`make_patterns`/`pattern_to_rates` are identical across header, impl, test, and main. `SelectivityReport`/`analyze_selectivity` with `responses[m*K+k]` throughout. `phaseC_params` the single parameter source for training and (later) eval. `viz/requirements.txt` already exists from Phase 1.
- **Dependency/CMake:** each module wires only its own source (C.1 → patterns, C.2 Step 0 → selectivity), so CMake never hits a missing file at configure time. The first full build/ctest with all 6 tests is in C.2 Step 4.
