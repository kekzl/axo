# Phase E — Third area (hidden area, XOR) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Prove that a two-layer brain (hidden area + motor area) solves XOR while a single layer provably fails — through composition of two `Network` instances (STDP hidden + R-STDP readout), without a core change.

**Architecture:** Input (N=64, 4 subpopulations) → net1 (N→H=16, STDP, unsupervised) → hidden spikes → net2 (H→A=2, R-STDP, rewarded) → action. Chaining via the existing `step_with_pre_spikes`. Warm-up: hidden first, then jointly. The contrast against a single-layer R-STDP control is the proof.

**Tech Stack:** C++23/CUDA (existing), Docker. No new modules/kernels/tests — a pure driver extension in `main.cu`.

**Conventions:** Input layout `[A0:0..15 | A1:16..31 | B0:32..47 | B1:48..63]`. Action 0/1. Label = a XOR b.

---

### Task E.1: Driver `--phase E` (XOR, control vs. two-layer)

**Files:**
- Modify: `src/main.cu`

- [ ] **Step 1: main.cu — XOR encoder + eval helpers + driver**

Insert before `int main(...)`:

```cpp
// XOR encoder: 4 subpopulations [A0|A1|B0|B1] of 16 neurons each (N=64).
static std::vector<float> xor_obs(int a, int b, float on_hz, float off_hz) {
    std::vector<float> rates(64, off_hz);
    int a_base = a ? 16 : 0;     // A1 : A0
    int b_base = b ? 48 : 32;    // B1 : B0
    for (int i = 0; i < 16; ++i) { rates[a_base + i] = on_hz; rates[b_base + i] = on_hz; }
    return rates;
}

// Greedy eval (no learning) over all 4 combinations, single-layer. Returns #correct (0..4).
static int xor_eval_single(Network& net, int present_steps, float on_hz) {
    std::vector<float> z(64, 0.0f);
    int correct = 0;
    for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) {
        auto rates = xor_obs(a, b, on_hz, 0.0f);
        long c0 = 0, c1 = 0;
        for (int t = 0; t < present_steps; ++t) {
            net.step_with_rates(rates, false);
            auto sp = net.post_spikes(); c0 += sp[0]; c1 += sp[1];
        }
        for (int t = 0; t < 10; ++t) net.step_with_rates(z, false);   // rest between combos
        if (((c1 > c0) ? 1 : 0) == (a ^ b)) ++correct;
    }
    return correct;
}

// Greedy eval, two-layer.
static int xor_eval_two(Network& hidden, Network& motor, int present_steps, float on_hz) {
    std::vector<float> z(64, 0.0f);
    int correct = 0;
    for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) {
        auto rates = xor_obs(a, b, on_hz, 0.0f);
        long c0 = 0, c1 = 0;
        for (int t = 0; t < present_steps; ++t) {
            hidden.step_with_rates(rates, false);
            motor.step_with_pre_spikes(hidden.post_spikes(), false);
            auto sp = motor.post_spikes(); c0 += sp[0]; c1 += sp[1];
        }
        for (int t = 0; t < 10; ++t) {
            hidden.step_with_rates(z, false);
            motor.step_with_pre_spikes(hidden.post_spikes(), false);
        }
        if (((c1 > c0) ? 1 : 0) == (a ^ b)) ++correct;
    }
    return correct;
}

static int run_phaseE() {
    const int N = 64, A = 2, H = 16;
    const int present_steps = 25, n_trials = 4000, warmup = 1000, window = 200;
    const float on_hz = 150.0f, off_hz = 0.0f;
    const float lr0 = 0.03f, lr_halflife = 1500.0f;

    // ---------- 1) Single-layer control (N -> A, R-STDP) ----------
    {
        NetParams np; np.n_pre = N; np.n_post = A; np.w_inh = 0.6f; np.w_norm = 0.2f * N;
        np.lif.v_thresh = 0.15f; np.lif.theta_plus = 0.0f;
        np.stdp.a_plus = 0.02f; np.stdp.a_minus = 0.015f; np.stdp.w_max = 1.0f;
        Network net(np);
        std::vector<float> W((size_t)A * N);
        for (size_t k = 0; k < W.size(); ++k)
            W[k] = 0.15f + 0.1f * float((k * 1103515245u + 12345u) & 0xFFFF) / 65535.0f;
        net.set_weights(W); net.normalize();

        unsigned long long order = 88172645463325252ull;
        std::vector<int> recent;
        for (int tr = 0; tr < n_trials; ++tr) {
            order = order * 6364136223846793005ull + 1442695040888963407ull; int a = (int)((order >> 33) & 1u);
            order = order * 6364136223846793005ull + 1442695040888963407ull; int b = (int)((order >> 33) & 1u);
            int label = a ^ b;
            net.set_rstdp_mode(true, 0.95f, lr0 / (1.0f + tr / lr_halflife));
            net.clear_eligibility();
            auto rates = xor_obs(a, b, on_hz, off_hz);
            long c0 = 0, c1 = 0;
            for (int t = 0; t < present_steps; ++t) {
                net.step_with_rates(rates, true);
                auto sp = net.post_spikes(); c0 += sp[0]; c1 += sp[1];
            }
            int action = (c1 > c0) ? 1 : 0;
            net.apply_reward(action == label ? 1.0f : -1.0f); net.normalize();
            recent.push_back(action == label ? 1 : 0);
            if ((int)recent.size() > window) recent.erase(recent.begin());
            if ((tr + 1) % 500 == 0) {
                int s = 0; for (int v : recent) s += v;
                std::printf("  [1-layer] trial %d: hit-rate = %.1f%%\n",
                            tr + 1, 100.0 * s / recent.size());
            }
        }
        std::printf("Control (1 layer): greedy-eval = %d/4 correct\n",
                    xor_eval_single(net, present_steps, on_hz));
    }

    // ---------- 2) Two-layer brain (N -> H STDP -> A R-STDP) ----------
    {
        NetParams nh; nh.n_pre = N; nh.n_post = H; nh.w_inh = 1.0f; nh.w_norm = 0.2f * N;
        nh.lif.v_thresh = 0.3f; nh.lif.theta_plus = 0.0f;
        nh.stdp.a_plus = 0.01f; nh.stdp.a_minus = 0.008f; nh.stdp.w_max = 1.0f;
        Network hidden(nh);
        std::vector<float> Wh((size_t)H * N);
        for (size_t k = 0; k < Wh.size(); ++k)
            Wh[k] = 0.1f + 0.2f * float((k * 2654435761u + 12345u) & 0xFFFF) / 65535.0f;
        hidden.set_weights(Wh); hidden.normalize();

        NetParams nm; nm.n_pre = H; nm.n_post = A; nm.w_inh = 0.6f; nm.w_norm = 0.2f * H;
        nm.lif.v_thresh = 0.15f; nm.lif.theta_plus = 0.0f;
        nm.stdp.a_plus = 0.02f; nm.stdp.a_minus = 0.015f; nm.stdp.w_max = 1.0f;
        Network motor(nm);
        std::vector<float> Wm((size_t)A * H);
        for (size_t k = 0; k < Wm.size(); ++k)
            Wm[k] = 0.15f + 0.1f * float((k * 40503u + 7u) & 0xFFFF) / 65535.0f;
        motor.set_weights(Wm); motor.normalize();

        unsigned long long order = 88172645463325252ull;
        std::vector<int> recent;
        for (int tr = 0; tr < n_trials; ++tr) {
            order = order * 6364136223846793005ull + 1442695040888963407ull; int a = (int)((order >> 33) & 1u);
            order = order * 6364136223846793005ull + 1442695040888963407ull; int b = (int)((order >> 33) & 1u);
            int label = a ^ b;
            bool act = tr >= warmup;                       // hidden warm-up first
            int et = tr - warmup; if (et < 0) et = 0;
            motor.set_rstdp_mode(true, 0.95f, lr0 / (1.0f + et / lr_halflife));
            if (act) motor.clear_eligibility();
            auto rates = xor_obs(a, b, on_hz, off_hz);
            long c0 = 0, c1 = 0;
            for (int t = 0; t < present_steps; ++t) {
                hidden.step_with_rates(rates, true);                       // hidden: STDP always
                motor.step_with_pre_spikes(hidden.post_spikes(), act);     // motor: R-STDP after warm-up
                auto sp = motor.post_spikes(); c0 += sp[0]; c1 += sp[1];
            }
            hidden.normalize();
            int action = (c1 > c0) ? 1 : 0;
            if (act) { motor.apply_reward(action == label ? 1.0f : -1.0f); motor.normalize(); }
            recent.push_back(action == label ? 1 : 0);
            if ((int)recent.size() > window) recent.erase(recent.begin());
            if ((tr + 1) % 500 == 0) {
                int s = 0; for (int v : recent) s += v;
                std::printf("  [2-layer] trial %d: hit-rate = %.1f%%%s\n",
                            tr + 1, 100.0 * s / recent.size(), act ? "" : " (warm-up)");
            }
        }
        std::printf("Deep brain (2 layers): greedy-eval = %d/4 correct\n",
                    xor_eval_two(hidden, motor, present_steps, on_hz));
    }
    return 0;
}
```

- [ ] **Step 2: CLI — `--phase E`**

In `main(...)`, before the numeric `switch`, analogous to `--phase D`:

```cpp
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "E") == 0) return run_phaseE();
```

- [ ] **Step 3: Build & run (the result is data, not a gate)**

Run: `docker compose run --rm build bash -c "cmake --build build -j && ./build/cllm --phase E"`
Expected: runs in seconds; prints two hit-rate trajectories and two lines `... greedy-eval = X/4 correct`. **Report both trajectories + both eval lines verbatim.** (Tuning is E.2.)

- [ ] **Step 4: Tests + regression**

Run: `docker compose run --rm build bash -c "ctest --test-dir build --output-on-failure"` → 8/8.
Run: `docker compose run --rm build ./build/cllm --phase A` → still ~99%.

- [ ] **Step 5: Commit**

```bash
git add src/main.cu
git commit -m "feat: phase E hidden-layer brain vs single-layer control on XOR"
```

---

### Task E.2: Tuning (controller-driven)

**Goal:** Clear contrast — the single-layer control stays ~50% (≤ ~75%, fails), the two-layer brain reaches >90% or **4/4** in the greedy eval.

- [ ] **Step 1: Note the baseline from E.1** (both greedy-eval lines are the indicator).
- [ ] **Step 2: If the control accidentally "wins"** (>75%): check whether the encoding is truly overlapping (not 4 disjoint one-hot patterns) — otherwise XOR would be wrongly linearly solvable. The 4 subpopulations MUST share across the combinations (A0 in (0,0) and (0,1)).
- [ ] **Step 3: If the two-layer brain does not reach ≥90%/4-4, adjust deliberately (one quantity at a time):**
  1. **Hidden `v_thresh` / `w_inh`**: for clean conjunctive WTA (the matching hidden neuron should win clearly on a full match, not on a half match). The most important lever.
  2. **`H`** (hidden size): more hidden neurons → more capacity to represent the 4 combinations (16 → 24/32).
  3. **`warmup`** ↑: let the hidden layer self-organize longer before the readout learns.
  4. **Hidden STDP rates / normalization**: for a stable hidden representation.
  5. **Motor `lr` / `n_trials`**: readout convergence.
- [ ] **Step 4: After each change, rebuild + `--phase E`, check both eval lines.** Briefly document the change + its effect.
- [ ] **Step 5: Once the contrast holds:** lock in the final values.
- [ ] **Step 6: Commit**

```bash
git add src/main.cu
git commit -m "tune: phase E two-layer solves XOR (4/4), single-layer fails"
```

> No silent capping: report both values reached honestly. If the control unexpectedly solves XOR, the encoding is not truly non-linear — record it as a finding and correct the encoding.

---

### Task E.3: README

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Add the Phase E section** (after Phase D)

```markdown
## Phase E: third area — XOR needs depth (R-STDP + STDP) — validated
    docker compose run --rm build ./build/cllm --phase E

XOR is provably unsolvable with a single layer. The run compares: a single-layer
R-STDP control (stays ~chance) against a two-layer brain — hidden area
(STDP, unsupervised, untangles the overlapping inputs) → motor area (R-STDP). The
deep brain solves XOR (4/4), the control does not. Proves: the third area gives the brain
the depth for non-linearly separable tasks — without backpropagation, through
composition of self-organization (Phase C) and reward learning (Phase A).
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: phase E hidden-layer XOR workflow"
```

---

## Self-Review (plan author)

- **Spec coverage:** XOR encoding with overlapping subpopulations (Spec §2) → `xor_obs`; two-layer architecture via stacking (§3) → run_phaseE (hidden+motor, `step_with_pre_spikes`), warm-up; control-vs-depth proof (§4) → both blocks + `xor_eval_single`/`xor_eval_two`; success criterion (§6) → greedy eval 4/4 vs ~50%. No core change, no new tests (tested components reused).
- **Placeholders:** none. E.2 is tuning with an objective goal (contrast: 4/4 vs ~50%).
- **Type consistency:** `xor_obs`/`xor_eval_single`/`xor_eval_two` consistent; `Network`, `set_rstdp_mode`/`clear_eligibility`/`apply_reward`/`step_with_pre_spikes`/`step_with_rates`/`post_spikes`/`normalize` as in A/B/C/D. Hidden `n_post=H` = motor `n_pre=H` (16) — the chaining dimensions match.
- **Chaining:** `motor.step_with_pre_spikes(hidden.post_spikes(), ...)` — `hidden.post_spikes()` has length H = `motor`'s n_pre. Eval is learning-free (both `learn=false`).
- **Honest control:** the control uses the same overlapping encoding — crucial so that XOR is truly non-linear (otherwise no valid proof).
