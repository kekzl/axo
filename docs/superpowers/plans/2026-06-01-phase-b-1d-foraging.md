# Phase B — 1D foraging (delayed reward) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`) syntax.

**Goal:** An agent learns via R-STDP to move over multiple steps to the food (the fixed center of a 1D track), with reward only at the goal — the success rate rises above chance, and the mean steps approach the optimum (≈2.0).

**Architecture:** The existing two-area brain (place-cell input N=64 → 2 motor neurons, WTA) in R-STDP mode. Eligibility is accumulated per episode and applied reward-gated at the end of the episode. New is only a small 1D environment module.

**Tech Stack:** C++23/CUDA (existing), CMake/CTest, Docker. Tests via `tests/check.h`.

**Conventions (existing):** `make_patterns(N,L)` yields L disjoint position patterns; `pattern_to_rates(ps,pos,on,off)` encodes the position. Actions: 0=left, 1=right.

---

### Task B.1: 1D environment module `track`

**Files:**
- Create: `src/track.h`, `src/track.cpp`, `tests/test_track.cu`
- Modify: `CMakeLists.txt`

- [ ] **Step 1: Extend CMakeLists.txt**

In `target_sources(cllm_core PRIVATE ...)`, add the line `src/track.cpp`. In the test `foreach(...)`, append `test_track`.

- [ ] **Step 2: Write a failing test**

`tests/test_track.cu`:

```cpp
#include "check.h"
#include "track.h"

int main() {
    // from 0 moving right reaches the food at 3 in 3 steps
    {
        Track t = track_make(7, 3, 0);
        float r = 0; bool d = false; int p = 0;
        for (int s = 0; s < 3; ++s) p = track_step(t, 1, r, d);
        CHECK(p == 3); CHECK(d); CHECK_NEAR(r, 1.0, 1e-6);
    }
    // from 6 moving left reaches the food at 3
    {
        Track t = track_make(7, 3, 6);
        float r = 0; bool d = false; int p = 6;
        for (int s = 0; s < 3; ++s) p = track_step(t, 0, r, d);
        CHECK(p == 3); CHECK(d);
    }
    // edge clamp: at 0 moving left stays at 0, no reward
    {
        Track t = track_make(7, 3, 0);
        float r = 0; bool d = false;
        int p = track_step(t, 0, r, d);
        CHECK(p == 0); CHECK(!d); CHECK_NEAR(r, 0.0, 1e-6);
    }
    // one step right from 2 -> food at 3
    {
        Track t = track_make(7, 3, 2);
        float r = 0; bool d = false;
        int p = track_step(t, 1, r, d);
        CHECK(p == 3); CHECK(d); CHECK_NEAR(r, 1.0, 1e-6);
    }
    REPORT();
}
```

- [ ] **Step 3: Test fails (no track.h)**

Run: `docker compose run --rm build bash -c "cmake -S . -B build -G Ninja && cmake --build build --target test_track"`
Expected: compile error.

- [ ] **Step 4: Write track.h + track.cpp**

`src/track.h`:

```cpp
#pragma once

// 1D track with food at a fixed cell. Action 0=left, 1=right.
struct Track {
    int length;   // L cells (0..length-1)
    int food;     // food cell
    int pos;      // current agent position
};

Track track_make(int length, int food_cell, int start);

// Performs an action (0=left, 1=right), clamps at the edges.
// Sets reward = 1.0 if the new position == food (then done=true), otherwise 0.0/false.
// Returns the new position.
int track_step(Track& t, int action, float& reward, bool& done);
```

`src/track.cpp`:

```cpp
#include "track.h"

Track track_make(int length, int food_cell, int start) {
    Track t; t.length = length; t.food = food_cell; t.pos = start;
    return t;
}

int track_step(Track& t, int action, float& reward, bool& done) {
    int delta = (action == 1) ? 1 : -1;
    int np = t.pos + delta;
    if (np < 0) np = 0;
    if (np > t.length - 1) np = t.length - 1;
    t.pos = np;
    if (t.pos == t.food) { reward = 1.0f; done = true; }
    else                 { reward = 0.0f; done = false; }
    return t.pos;
}
```

- [ ] **Step 5: Full suite green**

Run: `docker compose run --rm build bash -c "cmake -S . -B build -G Ninja && cmake --build build -j && ctest --test-dir build --output-on-failure"`
Expected: all 8 tests Passed (incl. `test_track`).

- [ ] **Step 6: Commit**

```bash
git add src/track.h src/track.cpp tests/test_track.cu CMakeLists.txt
git commit -m "feat: 1D track environment (phase B)"
```

---

### Task B.2: Agent driver `--phase B`

**Files:**
- Modify: `src/main.cu`

- [ ] **Step 1: main.cu — include + Phase B parameters + driver**

Add at the top: `#include "track.h"`.

Insert before `int main(...)`:

```cpp
// Start parameters for Phase B (adjusted during tuning).
static NetParams phaseB_params(int n) {
    NetParams np;
    np.n_pre = n; np.n_post = 2;            // 2 actions: left/right
    np.w_inh = 0.6f;
    np.w_norm = 0.2f * n;
    np.lif.v_thresh = 0.15f;                // bootstrap firing (like Phase A/C)
    np.lif.theta_plus = 0.0f;               // homeostasis off
    np.stdp.a_plus = 0.02f; np.stdp.a_minus = 0.015f; np.stdp.w_max = 1.0f;
    return np;
}

static int run_phaseB() {
    const int N = 64, L = 7, FOOD = 3, A = 2;
    PatternSet ps = make_patterns(N, L);     // L disjoint position patterns
    NetParams np = phaseB_params(N);
    Network net(np);
    net.set_rstdp_mode(true, /*elig_decay=*/0.98f, /*lr=*/0.02f);

    std::vector<float> W((size_t)np.n_post * np.n_pre);
    for (size_t kk = 0; kk < W.size(); ++kk)
        W[kk] = 0.15f + 0.1f * float((kk * 1103515245u + 12345u) & 0xFFFF) / 65535.0f;
    net.set_weights(W);
    net.normalize();

    const int present_steps = 40, max_steps = 2 * L, n_episodes = 6000;
    const float on_hz = 150.0f, off_hz = 0.0f;
    const int window = 200;
    std::vector<float> zero(N, 0.0f);

    unsigned long long order = 88172645463325252ull;
    std::vector<int> recent_success, recent_steps;

    for (int ep = 0; ep < n_episodes; ++ep) {
        order = order * 6364136223846793005ull + 1442695040888963407ull;
        int start = (int)((order >> 33) % (unsigned)L);
        if (start == FOOD) start = (start + 1) % L;   // do not start on the food
        Track tr = track_make(L, FOOD, start);

        net.clear_eligibility();
        bool done = false; float reward = 0.0f; int steps = 0;
        while (!done && steps < max_steps) {
            auto rates = pattern_to_rates(ps, tr.pos, on_hz, off_hz);
            std::vector<long> cnt(A, 0);
            for (int t = 0; t < present_steps; ++t) {
                net.step_with_rates(rates, /*learn=*/true);   // eligibility accumulates
                auto sp = net.post_spikes();
                for (int a = 0; a < A; ++a) cnt[a] += sp[a];
            }
            int action = (cnt[1] > cnt[0]) ? 1 : 0;           // on a tie, left
            track_step(tr, action, reward, done);
            ++steps;
        }
        // delayed reward at the end of the episode on the entire accumulated eligibility
        net.apply_reward(done ? 1.0f : -1.0f);
        net.normalize();

        recent_success.push_back(done ? 1 : 0);
        recent_steps.push_back(steps);
        if ((int)recent_success.size() > window) {
            recent_success.erase(recent_success.begin());
            recent_steps.erase(recent_steps.begin());
        }
        if ((ep + 1) % 300 == 0) {
            int s = 0; for (int v : recent_success) s += v;
            long st = 0; for (int v : recent_steps) st += v;
            std::printf("  ep %d: success(last %d) = %.1f%%, avg-steps = %.2f\n",
                        ep + 1, (int)recent_success.size(),
                        100.0 * s / recent_success.size(),
                        (double)st / recent_steps.size());
        }
    }
    int s = 0; for (int v : recent_success) s += v;
    std::printf("phase B done: success(last %d) = %.1f%% (optimum avg-steps ~2.0)\n",
                (int)recent_success.size(), 100.0 * s / recent_success.size());
    return 0;
}
```

- [ ] **Step 2: CLI — `--phase B`**

In `main(...)`, before the numeric `switch`, analogous to `--phase A`:

```cpp
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "B") == 0) return run_phaseB();
```

- [ ] **Step 3: Build & run (the result is data, not a gate)**

Run: `docker compose run --rm build bash -c "cmake --build build -j && ./build/cllm --phase B"`
Expected: runs in seconds, prints `ep N: success(...) = X%, avg-steps = Y` and a final line. **Report the trajectory + final values verbatim.** (Tuning is B.3 — here only: it runs and outputs the success rate + steps.)

- [ ] **Step 4: Tests still green**

Run: `docker compose run --rm build bash -c "ctest --test-dir build --output-on-failure"`
Expected: 8/8 Passed.

- [ ] **Step 5: Regression**

Run: `docker compose run --rm build ./build/cllm --phase A` → final value still ~99%. `--phase C` → 6/6.

- [ ] **Step 6: Commit**

```bash
git add src/main.cu
git commit -m "feat: phase B agent driver (1D foraging, delayed reward)"
```

---

### Task B.3: Tune the learning dynamics (controller-driven)

**Goal:** success rate clearly above chance toward ~100%, mean steps → ~2.0.

- [ ] **Step 1: Note the baseline from B.2** (estimate the chance success rate first: a random policy often reaches the food within 2L steps, but with a high mean step count — the meaningful indicator is **avg-steps toward ~2.0**, not just success%).
- [ ] **Step 2: Adjust deliberately, one quantity at a time, with justification:**
  1. **`elig_decay`** (set_rstdp_mode): adapt it to the episode length — across `present_steps`·(steps to food), early activity must still receive credit. Range 0.95–0.995.
  2. **Learning rate `lr`**: 0.02 → 0.05 → 0.1 (too large = unstable).
  3. **Reward scheme:** timeout penalty (−1) vs. 0; possibly a small step penalty to encourage shorter paths.
  4. **`present_steps` / WTA** (`v_thresh`, `w_inh`): clean, clearly distinct action choice per step.
  5. **`n_episodes`** ↑, if still rising.
- [ ] **Step 3: After each change, rebuild + `--phase B`, check the trajectory.** Briefly document the change + its effect.
- [ ] **Step 4: Once avg-steps ≈ 2.0 at a high success rate:** lock in the final values.
- [ ] **Step 5: Commit**

```bash
git add src/main.cu
git commit -m "tune: phase B reaches near-optimal foraging"
```

> No silent capping: report the values reached honestly. If delayed reward with pure R-STDP hits limits here, record that as a finding (it motivates a later value function/TD).

---

### Task B.4: README

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Add the Phase B section** (after the Phase A section)

```markdown
## Phase B: 1D foraging with delayed reward (R-STDP)
    docker compose run --rm build ./build/cllm --phase B

The agent senses its position on a track (food in the center), moves
left/right, and receives the reward only at the food. Via eligibility traces, R-STDP
distributes the delayed reward back onto the steps that led there. The success rate
rises above chance, and the mean steps approach the optimum (~2.0). First step
with temporal credit assignment; next stage: variable food position / 2D.
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: phase B 1D foraging workflow"
```

---

## Self-Review (plan author)

- **Spec coverage:** environment (Spec §4 track) → B.1 + test_track; episode loop with delayed reward & position-dependent policy (§2) → B.2 (clear_eligibility at start, apply_reward at the end); place-cell encoding via make_patterns (§2/§3) → B.2; metric success% + avg-steps (§5) → B.2 + B.3. SNN core + R-STDP reused unchanged.
- **Placeholders:** No TODO/TBD in code steps. B.3 is experimental tuning with an objective goal (avg-steps ≈ 2.0).
- **Type consistency:** `Track`/`track_make`/`track_step` are identical across track.h, track.cpp, test_track, main.cu. Action coding 0=left/1=right throughout. `set_rstdp_mode`/`clear_eligibility`/`apply_reward` as in Phase A. `make_patterns(N,L)`/`pattern_to_rates` reused.
- **Delayed reward:** eligibility is cleared ONLY at the start of the episode and rewarded at the end of the episode — accumulated across all steps (that is the mechanism that bridges the delay).
