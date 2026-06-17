# Phase D — 1D foraging with variable food position — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`) syntax.

**Goal:** An agent learns a relational policy (move to the food, no matter where it lies) by perceiving its own position AND the food position — generalization across all (position × food) combinations, measured via greedy eval.

**Architecture:** The unchanged two-area brain in R-STDP mode with lr annealing (from Phase B). Input N=64 split into two place-cell populations (position | food). Reuse of `track` (supports an arbitrary food cell), `make_patterns`/`pattern_to_rates`, R-STDP. Only a new driver.

**Tech Stack:** C++23/CUDA (existing), CMake/CTest, Docker.

**Conventions:** Action 0=left, 1=right. Input layout: neurons 0..31 = position, 32..63 = food.

---

### Task D.1: Driver `--phase D` (variable food position)

**Files:**
- Modify: `src/main.cu`

- [ ] **Step 1: main.cu — combined encoder + driver**

Insert before `int main(...)` (after `run_phaseB`). Uses the existing `phaseB_params(int)` and `track`:

```cpp
// Combined observation: [position | food] as input rates (place cells).
static std::vector<float> phaseD_obs(const PatternSet& ps_pos, const PatternSet& ps_food,
                                     int pos, int food, float on_hz, float off_hz) {
    auto rp = pattern_to_rates(ps_pos, pos, on_hz, off_hz);
    auto rf = pattern_to_rates(ps_food, food, on_hz, off_hz);
    std::vector<float> rates;
    rates.reserve(rp.size() + rf.size());
    rates.insert(rates.end(), rp.begin(), rp.end());
    rates.insert(rates.end(), rf.begin(), rf.end());
    return rates;
}

static int run_phaseD() {
    const int NPOS = 32, NFOOD = 32, N = NPOS + NFOOD, L = 7, A = 2;
    PatternSet ps_pos  = make_patterns(NPOS, L);
    PatternSet ps_food = make_patterns(NFOOD, L);
    NetParams np = phaseB_params(N);            // n_pre=N, n_post=2, R-STDP setup like Phase B
    Network net(np);

    std::vector<float> W((size_t)np.n_post * np.n_pre);
    for (size_t kk = 0; kk < W.size(); ++kk)
        W[kk] = 0.15f + 0.1f * float((kk * 1103515245u + 12345u) & 0xFFFF) / 65535.0f;
    net.set_weights(W);
    net.normalize();

    const int present_steps = 30, max_steps = 2 * L, n_episodes = 8000;
    const float on_hz = 150.0f, off_hz = 0.0f;
    const float lr0 = 0.03f, lr_halflife = 2500.0f;
    const int window = 200;

    unsigned long long order = 88172645463325252ull;
    std::vector<int> recent_success, recent_steps;

    for (int ep = 0; ep < n_episodes; ++ep) {
        order = order * 6364136223846793005ull + 1442695040888963407ull;
        int start = (int)((order >> 33) % (unsigned)L);
        order = order * 6364136223846793005ull + 1442695040888963407ull;
        int food = (int)((order >> 33) % (unsigned)L);
        if (food == start) food = (food + 1) % L;
        Track tr = track_make(L, food, start);

        net.set_rstdp_mode(true, 0.98f, lr0 / (1.0f + ep / lr_halflife));
        net.clear_eligibility();
        bool done = false; float reward = 0.0f; int steps = 0;
        while (!done && steps < max_steps) {
            auto rates = phaseD_obs(ps_pos, ps_food, tr.pos, tr.food, on_hz, off_hz);
            std::vector<long> cnt(A, 0);
            for (int t = 0; t < present_steps; ++t) {
                net.step_with_rates(rates, /*learn=*/true);
                auto sp = net.post_spikes();
                for (int a = 0; a < A; ++a) cnt[a] += sp[a];
            }
            int action = (cnt[1] > cnt[0]) ? 1 : 0;
            track_step(tr, action, reward, done);
            ++steps;
        }
        net.apply_reward(done ? 1.0f : -1.0f);
        net.normalize();

        recent_success.push_back(done ? 1 : 0);
        recent_steps.push_back(steps);
        if ((int)recent_success.size() > window) {
            recent_success.erase(recent_success.begin());
            recent_steps.erase(recent_steps.begin());
        }
        if ((ep + 1) % 400 == 0) {
            int s = 0; for (int v : recent_success) s += v;
            long st = 0; for (int v : recent_steps) st += v;
            std::printf("  ep %d: success(last %d) = %.1f%%, avg-steps = %.2f\n",
                        ep + 1, (int)recent_success.size(),
                        100.0 * s / recent_success.size(),
                        (double)st / recent_steps.size());
        }
    }

    // generalization eval: greedy (no learning) over ALL (start,food) pairs
    int pairs = 0, solved = 0; long tot_steps = 0;
    for (int start = 0; start < L; ++start)
        for (int food = 0; food < L; ++food) {
            if (food == start) continue;
            Track tr = track_make(L, food, start);
            bool done = false; float reward = 0.0f; int steps = 0;
            while (!done && steps < max_steps) {
                auto rates = phaseD_obs(ps_pos, ps_food, tr.pos, tr.food, on_hz, off_hz);
                std::vector<long> cnt(A, 0);
                for (int t = 0; t < present_steps; ++t) {
                    net.step_with_rates(rates, /*learn=*/false);
                    auto sp = net.post_spikes();
                    for (int a = 0; a < A; ++a) cnt[a] += sp[a];
                }
                int action = (cnt[1] > cnt[0]) ? 1 : 0;
                track_step(tr, action, reward, done);
                ++steps;
            }
            ++pairs; if (done) { ++solved; tot_steps += steps; }
        }
    std::printf("phase D done: generalization = %d/%d pairs solved (%.1f%%), "
                "avg-steps(solved) = %.2f\n",
                solved, pairs, 100.0 * solved / pairs,
                solved ? (double)tot_steps / solved : 0.0);
    return 0;
}
```

- [ ] **Step 2: CLI — `--phase D`**

In `main(...)`, before the numeric `switch`, analogous to `--phase B`:

```cpp
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "D") == 0) return run_phaseD();
```

- [ ] **Step 3: Build & run (the result is data, not a gate)**

Run: `docker compose run --rm build bash -c "cmake --build build -j && ./build/cllm --phase D"`
Expected: runs in seconds, prints the `ep N: ...` trajectory and a `phase D done: generalization = X/42 ...` line. **Report the trajectory + generalization line verbatim.**

- [ ] **Step 4: Tests + regression**

Run: `docker compose run --rm build bash -c "ctest --test-dir build --output-on-failure"` → 8/8.
Run: `docker compose run --rm build ./build/cllm --phase B` → still ~99%.

- [ ] **Step 5: Commit**

```bash
git add src/main.cu
git commit -m "feat: phase D agent driver (1D foraging, variable food, generalization eval)"
```

---

### Task D.2: Tuning (controller-driven)

**Goal:** sliding success rate stably high AND generalization eval over all 42 pairs high (ideally ~100%), avg-steps near ~2.67.

- [ ] **Step 1: Note the baseline from D.1** (especially the generalization line — it is the honest indicator).
- [ ] **Step 2: Adjust deliberately, with justification:**
  1. **`n_episodes`** ↑, if generalization is still incomplete (more (pos,food) coverage).
  2. **`lr_halflife` / `lr0`**: faster/slower annealing; in case of instability like Phase B, a shorter half-life.
  3. **`present_steps` / WTA** (`v_thresh`, `w_inh`): clean action choice if drive is too weak (two active populations → possibly raise `v_thresh` slightly against continuous firing).
  4. **`elig_decay`**: adapt it to the (now possibly longer) episodes.
  5. If a single layer simply will not generalize stably: record it as a finding (it motivates a hidden third area) — do NOT build it within the scope of this plan.
- [ ] **Step 3: After each change, rebuild + `--phase D`, check the generalization eval.** Briefly document the change + its effect.
- [ ] **Step 4: Once generalization is high & stable:** lock in the final values.
- [ ] **Step 5: Commit**

```bash
git add src/main.cu
git commit -m "tune: phase D reaches high generalization across all (pos,food) pairs"
```

> No silent capping: report the generalization rate reached honestly, even if <100%.

---

### Task D.3: README

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Add the Phase D section** (after the Phase B section)

```markdown
## Phase D: 1D foraging with variable food position (R-STDP) — generalization
    docker compose run --rm build ./build/cllm --phase D

The food changes every episode. The agent perceives its position AND the food position
via two place-cell populations and learns the relational policy "move
to the food". A final greedy eval measures the generalization over all
(position × food) pairs. Shows: the brain learns a rule, not just a mapping.
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: phase D variable-food generalization workflow"
```

---

## Self-Review (plan author)

- **Spec coverage:** combined perception (Spec §3) → `phaseD_obs` (two place-cell populations); variable food position + episodes (§2) → run_phaseD (random food≠start); generalization eval over all pairs (§6) → final eval loop; metric → success%/avg-steps + generalization line. Brain/R-STDP/track reused unchanged.
- **Placeholders:** none. D.2 is tuning with an objective goal (generalization high/stable).
- **Type consistency:** `phaseB_params`, `make_patterns`/`pattern_to_rates`, `track_make`/`track_step`, `set_rstdp_mode`/`clear_eligibility`/`apply_reward` as in Phase A/B. Input layout 0..31 position / 32..63 food consistent between training and eval (both use `phaseD_obs`). N=NPOS+NFOOD=64 matches phaseB_params(N).
- **Eval is learning-free:** the generalization loop calls `step_with_rates(..., false)` → no plasticity, pure greedy readout of the learned policy.
