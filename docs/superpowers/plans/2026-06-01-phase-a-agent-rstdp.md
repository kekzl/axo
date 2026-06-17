# Phase A — Agent with R-STDP (associative choice) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`) syntax.

**Goal:** An agent that sees one of 4 stimuli, chooses one of 4 actions, and learns via reward-modulated STDP (R-STDP) to make the correct association — the sliding hit rate rises from ~25% to >90%.

**Architecture:** A two-area mini-brain on the existing SNN core: sensory input layer (N=64) → motor area (A=4 neurons, WTA) via R-STDP-plastic synapses, plus a global dopamine signal d(t). Plasticity flows into eligibility traces during the presentation; at the end of the trial it is written into the weight reward-gated.

**Tech Stack:** C++23/CUDA (existing), CMake/CTest, Docker. Tests via `tests/check.h`.

**Conventions (existing):** `W` & `elig` row-major `[n_post][n_pre]`, index `j*n_pre+i`. Time ms, rates Hz. Block 256.

---

### Task A.1: R-STDP kernel (eligibility + reward)

**Files:**
- Modify: `src/synapse.cuh`, `src/synapse.cu`, `CMakeLists.txt`
- Create: `tests/test_rstdp.cu`

- [ ] **Step 1: CMakeLists.txt — register test_rstdp**

In the test `foreach(...)`, append `test_rstdp` to the list (`... test_patterns test_selectivity test_rstdp`).

- [ ] **Step 2: synapse.cuh — add the declarations**

Insert at the end of `src/synapse.cuh`:

```cpp
// R-STDP: accumulates the STDP change into an eligibility trace (NO W update).
// elig = elig*decay + (a_plus*pre_trace on post-spike) - (a_minus*post_trace on pre-spike).
void rstdp_accumulate(float* elig, const unsigned char* pre_spikes,
                      const unsigned char* post_spikes, const float* pre_trace,
                      const float* post_trace, int n_post, int n_pre,
                      StdpParams p, float elig_decay);

// Reward-gated update: W = clip(W + lr*d*elig, 0, w_max).
void reward_update(float* W, const float* elig, int n_post, int n_pre,
                   float lr, float d, float w_max);
```

- [ ] **Step 3: Write a failing test**

`tests/test_rstdp.cu`:

```cpp
#include "check.h"
#include "synapse.cuh"
#include "config.cuh"
#include "cuda_check.cuh"
#include <vector>

int main() {
    // reward_update: W = clip(W + lr*d*elig)
    {
        float W = 0.5f, E = 0.05f;
        float *dW, *dE;
        CUDA_CHECK(cudaMalloc(&dW, 4)); CUDA_CHECK(cudaMalloc(&dE, 4));
        CUDA_CHECK(cudaMemcpy(dW, &W, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dE, &E, 4, cudaMemcpyHostToDevice));
        reward_update(dW, dE, 1, 1, /*lr=*/1.0f, /*d=*/1.0f, /*w_max=*/1.0f);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&W, dW, 4, cudaMemcpyDeviceToHost));
        CHECK_NEAR(W, 0.55, 1e-6);
        CUDA_CHECK(cudaMemcpy(dW, &W, 4, cudaMemcpyHostToDevice));
        reward_update(dW, dE, 1, 1, 1.0f, -1.0f, 1.0f);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&W, dW, 4, cudaMemcpyDeviceToHost));
        CHECK_NEAR(W, 0.50, 1e-6);   // 0.55 - 0.05
    }
    // rstdp_accumulate: elig = elig*decay + dw, no W involved
    {
        StdpParams p; p.a_plus = 0.1f; p.a_minus = 0.2f;
        float elig = 0.0f, pre_tr = 0.8f, post_tr = 0.3f;
        unsigned char pre = 0, post = 1;
        float *de, *dpt, *dqt; unsigned char *dpre, *dpost;
        CUDA_CHECK(cudaMalloc(&de, 4)); CUDA_CHECK(cudaMalloc(&dpt, 4));
        CUDA_CHECK(cudaMalloc(&dqt, 4)); CUDA_CHECK(cudaMalloc(&dpre, 1));
        CUDA_CHECK(cudaMalloc(&dpost, 1));
        CUDA_CHECK(cudaMemcpy(de, &elig, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dpt, &pre_tr, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dqt, &post_tr, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dpre, &pre, 1, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dpost, &post, 1, cudaMemcpyHostToDevice));
        // post fires -> dw = a_plus*pre_tr = 0.08; elig = 0*0.9 + 0.08
        rstdp_accumulate(de, dpre, dpost, dpt, dqt, 1, 1, p, /*decay=*/0.9f);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&elig, de, 4, cudaMemcpyDeviceToHost));
        CHECK_NEAR(elig, 0.08, 1e-6);
        // only pre fires -> dw = -a_minus*post_tr = -0.06; elig = 0.08*0.9 - 0.06
        pre = 1; post = 0;
        CUDA_CHECK(cudaMemcpy(dpre, &pre, 1, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dpost, &post, 1, cudaMemcpyHostToDevice));
        rstdp_accumulate(de, dpre, dpost, dpt, dqt, 1, 1, p, 0.9f);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&elig, de, 4, cudaMemcpyDeviceToHost));
        CHECK_NEAR(elig, 0.08 * 0.9 - 0.06, 1e-6);   // 0.012
    }
    REPORT();
}
```

- [ ] **Step 4: Test fails (functions missing)**

Run: `docker compose run --rm build bash -c "cmake -S . -B build -G Ninja && cmake --build build --target test_rstdp"`
Expected: linker/compile error.

- [ ] **Step 5: synapse.cu — implement the kernels**

Insert at the end of `src/synapse.cu`:

```cpp
__global__ void rstdp_accum_kernel(float* elig, const unsigned char* pre,
                                   const unsigned char* post, const float* pre_tr,
                                   const float* post_tr, int n_post, int n_pre,
                                   StdpParams p, float decay) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_post * n_pre) return;
    int j = idx / n_pre;   // post
    int i = idx % n_pre;   // pre
    float dw = 0.0f;
    if (post[j]) dw += p.a_plus  * pre_tr[i];
    if (pre[i])  dw -= p.a_minus * post_tr[j];
    elig[idx] = elig[idx] * decay + dw;
}

void rstdp_accumulate(float* elig, const unsigned char* pre_spikes,
                      const unsigned char* post_spikes, const float* pre_trace,
                      const float* post_trace, int n_post, int n_pre,
                      StdpParams p, float elig_decay) {
    int total = n_post * n_pre;
    rstdp_accum_kernel<<<grid(total), BLOCK>>>(elig, pre_spikes, post_spikes,
                                               pre_trace, post_trace, n_post, n_pre,
                                               p, elig_decay);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void reward_kernel(float* W, const float* elig, int n_post, int n_pre,
                              float lr, float d, float w_max) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_post * n_pre) return;
    float w = W[idx] + lr * d * elig[idx];
    W[idx] = fminf(fmaxf(w, 0.0f), w_max);
}

void reward_update(float* W, const float* elig, int n_post, int n_pre,
                   float lr, float d, float w_max) {
    int total = n_post * n_pre;
    reward_kernel<<<grid(total), BLOCK>>>(W, elig, n_post, n_pre, lr, d, w_max);
    CUDA_CHECK(cudaGetLastError());
}
```

- [ ] **Step 6: Test green**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_rstdp && ./build/test_rstdp"`
Expected: `OK`

- [ ] **Step 7: Commit**

```bash
git add src/synapse.cuh src/synapse.cu tests/test_rstdp.cu CMakeLists.txt
git commit -m "feat: R-STDP kernels (eligibility trace + reward-gated update)"
```

---

### Task A.2: Network — R-STDP mode, reward, eligibility

**Files:**
- Modify: `src/network.cuh`, `src/network.cu`, `tests/test_network.cu`

- [ ] **Step 1: network.cuh — add API + members**

In the `public:` section, insert after `void normalize();`:

```cpp
    // R-STDP mode: plasticity flows into eligibility traces instead of directly into the weight.
    void set_rstdp_mode(bool on, float elig_decay, float lr);
    void clear_eligibility();
    void apply_reward(float d);   // W += lr*d*elig (clipped to [0, w_max])
```

In the `private:` section, add alongside the other members:

```cpp
    bool  rstdp_mode_ = false;
    float elig_decay_ = 0.99f;
    float lr_ = 0.01f;
    float* d_elig_ = nullptr;
```

- [ ] **Step 2: network.cu — allocation, deallocation, routing, methods**

In `Network::Network(...)`, add after the `d_W_` allocation:

```cpp
    CUDA_CHECK(cudaMalloc(&d_elig_, (size_t)npost * npre * sizeof(float)));
```
and at the `cudaMemset` lines:
```cpp
    CUDA_CHECK(cudaMemset(d_elig_, 0, (size_t)npost * npre * sizeof(float)));
```

In `Network::~Network()`, add `cudaFree(d_elig_);` to the `cudaFree` list.

In the `run_step` learning branch, replace with:

```cpp
    // 5) plasticity: R-STDP (eligibility) or direct STDP
    if (learn) {
        if (rstdp_mode_)
            rstdp_accumulate(d_elig_, d_pre_, d_post_, d_pre_trace_, d_post_trace_,
                             p_.n_post, p_.n_pre, p_.stdp, elig_decay_);
        else
            stdp_update(d_W_, d_pre_, d_post_, d_pre_trace_, d_post_trace_,
                        p_.n_post, p_.n_pre, p_.stdp);
    }
```

New methods (e.g. after `Network::normalize()`):

```cpp
void Network::set_rstdp_mode(bool on, float elig_decay, float lr) {
    rstdp_mode_ = on; elig_decay_ = elig_decay; lr_ = lr;
}

void Network::clear_eligibility() {
    CUDA_CHECK(cudaMemset(d_elig_, 0, (size_t)p_.n_post * p_.n_pre * sizeof(float)));
}

void Network::apply_reward(float d) {
    reward_update(d_W_, d_elig_, p_.n_post, p_.n_pre, lr_, d, p_.stdp.w_max);
    CUDA_CHECK(cudaDeviceSynchronize());
}
```

- [ ] **Step 3: Write a failing test (in test_network.cu before REPORT();)**

```cpp
    {
        // R-STDP mode: a learning step does NOT change W directly; apply_reward does,
        // and only at active (eligible) synapses.
        NetParams np; np.n_pre = 4; np.n_post = 1; np.lif.v_thresh = 0.05f;
        np.stdp.a_plus = 0.02f; np.stdp.a_minus = 0.0f; np.stdp.w_max = 1.0f;
        Network net(np);
        std::vector<float> W0 = {0.3f, 0.3f, 0.3f, 0.3f};
        net.set_weights(W0);
        net.set_rstdp_mode(true, /*elig_decay=*/0.99f, /*lr=*/0.5f);
        net.clear_eligibility();
        std::vector<unsigned char> pre = {1, 1, 0, 0};
        for (int t = 0; t < 50; ++t) net.step_with_pre_spikes(pre, /*learn=*/true);
        auto W1 = net.get_weights();
        CHECK_NEAR(W1[0], 0.3, 1e-6);   // in R-STDP mode, no direct W update
        CHECK_NEAR(W1[1], 0.3, 1e-6);
        net.apply_reward(+1.0f);
        auto W2 = net.get_weights();
        CHECK(W2[0] > 0.3);             // active synapses strengthened
        CHECK(W2[1] > 0.3);
        CHECK_NEAR(W2[2], 0.3, 1e-6);   // never active -> no eligibility -> unchanged
        CHECK_NEAR(W2[3], 0.3, 1e-6);
    }
```

- [ ] **Step 4: Test fails, then green after Steps 1-2**

Run: `docker compose run --rm build bash -c "cmake -S . -B build -G Ninja && cmake --build build --target test_network && ./build/test_network"`
Expected: initially an error (missing API), `OK` after implementation.

- [ ] **Step 5: Full suite green**

Run: `docker compose run --rm build bash -c "cmake --build build -j && ctest --test-dir build --output-on-failure"`
Expected: all 7 tests Passed (test_neuron/encoder/synapse/network/patterns/selectivity/rstdp).

- [ ] **Step 6: Commit**

```bash
git add src/network.cuh src/network.cu tests/test_network.cu
git commit -m "feat: network R-STDP mode (eligibility buffer, apply_reward, clear)"
```

---

### Task A.3: Agent driver `--phase A`

**Files:**
- Modify: `src/main.cu`

- [ ] **Step 1: main.cu — Phase A parameters + driver**

Insert before `int main(...)`:

```cpp
// Start parameters for Phase A (adjusted during tuning).
static NetParams phaseA_params(int n) {
    NetParams np;
    np.n_pre = n; np.n_post = 4;            // A = 4 actions
    np.w_inh = 0.6f;
    np.w_norm = 0.2f * n;
    np.lif.v_thresh = 0.15f;                // like Phase C (bootstrap firing)
    np.lif.theta_plus = 0.0f;               // homeostasis off
    np.stdp.a_plus = 0.02f; np.stdp.a_minus = 0.015f; np.stdp.w_max = 1.0f;
    return np;
}

static int run_phaseA() {
    const int N = 64, S = 4, A = 4;
    PatternSet ps = make_patterns(N, S);
    NetParams np = phaseA_params(N);
    Network net(np);
    net.set_rstdp_mode(true, /*elig_decay=*/0.95f, /*lr=*/0.02f);

    // small random initial weights (deterministic)
    std::vector<float> W((size_t)np.n_post * np.n_pre);
    for (size_t kk = 0; kk < W.size(); ++kk)
        W[kk] = 0.15f + 0.1f * float((kk * 1103515245u + 12345u) & 0xFFFF) / 65535.0f;
    net.set_weights(W);
    net.normalize();

    const int present_steps = 50, rest_steps = 10, n_trials = 4000;
    const float on_hz = 150.0f, off_hz = 0.0f;
    const int window = 200;
    std::vector<float> zero(N, 0.0f);

    unsigned long long order = 88172645463325252ull;
    std::vector<int> recent;   // last `window` results (1=correct)

    for (int trial = 0; trial < n_trials; ++trial) {
        order = order * 6364136223846793005ull + 1442695040888963407ull;
        int s = (int)((order >> 33) % (unsigned)S);        // stimulus
        auto rates = pattern_to_rates(ps, s, on_hz, off_hz);

        net.clear_eligibility();
        std::vector<long> cnt(A, 0);
        for (int t = 0; t < present_steps; ++t) {
            net.step_with_rates(rates, /*learn=*/true);     // accumulates eligibility
            auto sp = net.post_spikes();
            for (int a = 0; a < A; ++a) cnt[a] += sp[a];
        }
        int action = 0; for (int a = 1; a < A; ++a) if (cnt[a] > cnt[action]) action = a;
        int correct = s;                                    // trivial environment
        float d = (action == correct) ? 1.0f : -1.0f;       // dopamine
        net.apply_reward(d);
        net.normalize();
        for (int t = 0; t < rest_steps; ++t) net.step_with_rates(zero, false);

        recent.push_back(action == correct ? 1 : 0);
        if ((int)recent.size() > window) recent.erase(recent.begin());
        if ((trial + 1) % 200 == 0) {
            int w = 0; for (int v : recent) w += v;
            std::printf("  trial %d: hit-rate(last %d) = %.1f%%\n",
                        trial + 1, (int)recent.size(), 100.0 * w / recent.size());
        }
    }
    int w = 0; for (int v : recent) w += v;
    std::printf("phase A done: final hit-rate(last %d) = %.1f%% (chance = %.1f%%)\n",
                (int)recent.size(), 100.0 * w / recent.size(), 100.0 / A);
    return 0;
}
```

- [ ] **Step 2: CLI — `--phase A`**

In `main(...)`, before the numeric `switch`, analogous to `--phase C`:

```cpp
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "A") == 0) return run_phaseA();
```

- [ ] **Step 3: Build & run (the result is data, not a gate)**

Run: `docker compose run --rm build bash -c "cmake --build build -j && ./build/cllm --phase A"`
Expected: runs in seconds, prints rising `hit-rate` lines and a final line. **Report the trajectory + final value verbatim.** (Tuning follows in A.4 — here only: it runs and outputs the hit rate.)

- [ ] **Step 4: Tests still green**

Run: `docker compose run --rm build bash -c "ctest --test-dir build --output-on-failure"`
Expected: 7/7 Passed.

- [ ] **Step 5: Commit**

```bash
git add src/main.cu
git commit -m "feat: phase A agent driver (associative choice via R-STDP)"
```

---

### Task A.4: Tune R-STDP until hit rate > 90% (controller-driven)

**Goal:** the sliding hit rate rises clearly from ~25% to **> 90%**. Fast iteration.

- [ ] **Step 1: Note the baseline from A.3.**
- [ ] **Step 2: Adjust deliberately, one quantity at a time, with justification:**
  1. **Learning rate `lr`** (set_rstdp_mode argument): too small → does not learn / too slow; too large → unstable/oscillates. Range e.g. 0.02 → 0.05 → 0.1.
  2. **Eligibility decay `elig_decay`**: too small → early activity in the trial does not count; too close to 1 → unspecific. Range 0.9–0.99.
  3. **Firing/WTA:** `v_thresh`, `w_inh` such that few but clearly distinct action neurons fire per trial (clean action choice).
  4. **Reward scheme:** if learning runs away one-sidedly, penalizing a wrong choice with `d=-1` (instead of 0) is already set; adjust the magnitude if needed.
  5. **`present_steps` / `n_trials`**: more trials if still rising.
- [ ] **Step 3: After each change, rebuild + `--phase A`, check the trajectory.** Briefly document each change + its effect.
- [ ] **Step 4: Once the final value > 90%:** lock in the final values in `phaseA_params()` + `set_rstdp_mode(...)`.
- [ ] **Step 5: Commit**

```bash
git add src/main.cu
git commit -m "tune: phase A reaches >90% hit-rate"
```

> No silent capping: report the final value reached honestly, even if <90%; then name the open points.

---

### Task A.5: README

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Add the Phase A section**

```markdown
## Phase A: Agent learns from reward (R-STDP) — validated
Associative choice: 4 stimuli, 4 actions, immediate reward.
    docker compose run --rm build ./build/cllm --phase A

Result: the sliding hit rate rises from ~25% (chance) to >90% — the agent learns
via reward-modulated plasticity (eligibility traces + dopamine signal) to choose the
correct action per stimulus. Two-area mini-brain: sensory input → motor
area (WTA), learning via a global reward signal.
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: phase A agent workflow"
```

---

## Self-Review (plan author)

- **Spec coverage:** R-STDP mechanics (Spec §4) → A.1 (kernel) + A.2 (network integration); two-area architecture + WTA action choice (§3) → A.3 (n_post=A, argmax action); trivial environment + immediate reward (§2) → A.3 inline; hit-rate metric + success criterion (§6) → A.3 + A.4. SNN core reused unchanged.
- **Placeholders:** No TODO/TBD in code steps. A.4 is an experimental tuning loop with an objective stopping criterion (>90%).
- **Type consistency:** the `rstdp_accumulate`/`reward_update` signatures are identical across synapse.cuh, synapse.cu, test_rstdp, and the network.cu calls. `set_rstdp_mode`/`apply_reward`/`clear_eligibility` are consistent across network.cuh, network.cu, test_network, main.cu. `elig` row-major `[n_post][n_pre]` like `W`. `make_patterns`/`pattern_to_rates` reused from Phase C.
- **R-STDP mode exclusive:** in R-STDP mode, `run_step` does NOT change the weights directly (only eligibility) — secured by the test_network case; W changes only via `apply_reward`.
