# Phase A — Agent mit R-STDP (assoziative Wahl) — Implementierungsplan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Ein Agent, der einen von 4 Reizen sieht, eine von 4 Aktionen wählt und über reward-modulierte STDP (R-STDP) lernt, die richtige Zuordnung zu treffen — gleitende Trefferquote steigt von ~25% auf >90%.

**Architecture:** Zwei-Areal-Mini-Gehirn auf dem bestehenden SNN-Kern: sensorische Eingabeschicht (N=64) → motorisches Areal (A=4 Neuronen, WTA) über R-STDP-plastische Synapsen, plus globales Dopamin-Signal d(t). Plastizität fließt während der Präsentation in Eligibility-Spuren; am Trial-Ende wird sie reward-gated ins Gewicht geschrieben.

**Tech Stack:** C++23/CUDA (bestehend), CMake/CTest, Docker. Tests via `tests/check.h`.

**Konventionen (bestehend):** `W` & `elig` row-major `[n_post][n_pre]`, Index `j*n_pre+i`. Zeit ms, Raten Hz. Block 256.

---

### Task A.1: R-STDP-Kernel (Eligibility + Reward)

**Files:**
- Modify: `src/synapse.cuh`, `src/synapse.cu`, `CMakeLists.txt`
- Create: `tests/test_rstdp.cu`

- [ ] **Step 1: CMakeLists.txt — test_rstdp registrieren**

Im Test-`foreach(...)` `test_rstdp` an die Liste anhängen (`... test_patterns test_selectivity test_rstdp`).

- [ ] **Step 2: synapse.cuh — Deklarationen ergänzen**

Am Ende von `src/synapse.cuh` einfügen:

```cpp
// R-STDP: akkumuliert die STDP-Änderung in eine Eligibility-Spur (KEIN W-Update).
// elig = elig*decay + (a_plus*pre_trace bei post-Spike) - (a_minus*post_trace bei pre-Spike).
void rstdp_accumulate(float* elig, const unsigned char* pre_spikes,
                      const unsigned char* post_spikes, const float* pre_trace,
                      const float* post_trace, int n_post, int n_pre,
                      StdpParams p, float elig_decay);

// Reward-gated Update: W = clip(W + lr*d*elig, 0, w_max).
void reward_update(float* W, const float* elig, int n_post, int n_pre,
                   float lr, float d, float w_max);
```

- [ ] **Step 3: Failing test schreiben**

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
    // rstdp_accumulate: elig = elig*decay + dw, kein W beteiligt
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
        // post feuert -> dw = a_plus*pre_tr = 0.08; elig = 0*0.9 + 0.08
        rstdp_accumulate(de, dpre, dpost, dpt, dqt, 1, 1, p, /*decay=*/0.9f);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&elig, de, 4, cudaMemcpyDeviceToHost));
        CHECK_NEAR(elig, 0.08, 1e-6);
        // nur pre feuert -> dw = -a_minus*post_tr = -0.06; elig = 0.08*0.9 - 0.06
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

- [ ] **Step 4: Test schlägt fehl (Funktionen fehlen)**

Run: `docker compose run --rm build bash -c "cmake -S . -B build -G Ninja && cmake --build build --target test_rstdp"`
Expected: Linker-/Compile-Fehler.

- [ ] **Step 5: synapse.cu — Kernel implementieren**

Am Ende von `src/synapse.cu` einfügen:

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

- [ ] **Step 6: Test grün**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_rstdp && ./build/test_rstdp"`
Expected: `OK`

- [ ] **Step 7: Commit**

```bash
git add src/synapse.cuh src/synapse.cu tests/test_rstdp.cu CMakeLists.txt
git commit -m "feat: R-STDP kernels (eligibility trace + reward-gated update)"
```

---

### Task A.2: Network — R-STDP-Modus, Reward, Eligibility

**Files:**
- Modify: `src/network.cuh`, `src/network.cu`, `tests/test_network.cu`

- [ ] **Step 1: network.cuh — API + Member ergänzen**

In der `public:`-Sektion nach `void normalize();` einfügen:

```cpp
    // R-STDP-Modus: Plastizität fließt in Eligibility-Spuren statt direkt ins Gewicht.
    void set_rstdp_mode(bool on, float elig_decay, float lr);
    void clear_eligibility();
    void apply_reward(float d);   // W += lr*d*elig (geclippt auf [0, w_max])
```

In der `private:`-Sektion bei den anderen Membern ergänzen:

```cpp
    bool  rstdp_mode_ = false;
    float elig_decay_ = 0.99f;
    float lr_ = 0.01f;
    float* d_elig_ = nullptr;
```

- [ ] **Step 2: network.cu — Allokation, Freigabe, Routing, Methoden**

In `Network::Network(...)` nach der `d_W_`-Allokation ergänzen:

```cpp
    CUDA_CHECK(cudaMalloc(&d_elig_, (size_t)npost * npre * sizeof(float)));
```
und bei den `cudaMemset`-Zeilen:
```cpp
    CUDA_CHECK(cudaMemset(d_elig_, 0, (size_t)npost * npre * sizeof(float)));
```

In `Network::~Network()` die `cudaFree`-Liste um `cudaFree(d_elig_);` ergänzen.

Im `run_step`-Lernzweig ersetzen:

```cpp
    // 5) Plastizität: R-STDP (Eligibility) oder direktes STDP
    if (learn) {
        if (rstdp_mode_)
            rstdp_accumulate(d_elig_, d_pre_, d_post_, d_pre_trace_, d_post_trace_,
                             p_.n_post, p_.n_pre, p_.stdp, elig_decay_);
        else
            stdp_update(d_W_, d_pre_, d_post_, d_pre_trace_, d_post_trace_,
                        p_.n_post, p_.n_pre, p_.stdp);
    }
```

Neue Methoden (z.B. nach `Network::normalize()`):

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

- [ ] **Step 3: Failing test schreiben (in test_network.cu vor REPORT();)**

```cpp
    {
        // R-STDP-Modus: Lernschritt ändert W NICHT direkt; apply_reward schon,
        // und nur an aktiven (eligible) Synapsen.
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
        CHECK_NEAR(W1[0], 0.3, 1e-6);   // im R-STDP-Modus kein direktes W-Update
        CHECK_NEAR(W1[1], 0.3, 1e-6);
        net.apply_reward(+1.0f);
        auto W2 = net.get_weights();
        CHECK(W2[0] > 0.3);             // aktive Synapsen verstärkt
        CHECK(W2[1] > 0.3);
        CHECK_NEAR(W2[2], 0.3, 1e-6);   // nie aktiv -> keine Eligibility -> unverändert
        CHECK_NEAR(W2[3], 0.3, 1e-6);
    }
```

- [ ] **Step 4: Test schlägt fehl, dann nach Step 1-2 grün**

Run: `docker compose run --rm build bash -c "cmake -S . -B build -G Ninja && cmake --build build --target test_network && ./build/test_network"`
Expected: zunächst Fehler (fehlende API), nach Implementierung `OK`.

- [ ] **Step 5: Volle Suite grün**

Run: `docker compose run --rm build bash -c "cmake --build build -j && ctest --test-dir build --output-on-failure"`
Expected: alle 7 Tests Passed (test_neuron/encoder/synapse/network/patterns/selectivity/rstdp).

- [ ] **Step 6: Commit**

```bash
git add src/network.cuh src/network.cu tests/test_network.cu
git commit -m "feat: network R-STDP mode (eligibility buffer, apply_reward, clear)"
```

---

### Task A.3: Agent-Treiber `--phase A`

**Files:**
- Modify: `src/main.cu`

- [ ] **Step 1: main.cu — Phase-A-Parameter + Treiber**

Vor `int main(...)` einfügen:

```cpp
// Startparameter für Phase A (werden im Tuning justiert).
static NetParams phaseA_params(int n) {
    NetParams np;
    np.n_pre = n; np.n_post = 4;            // A = 4 Aktionen
    np.w_inh = 0.6f;
    np.w_norm = 0.2f * n;
    np.lif.v_thresh = 0.15f;                // wie Phase C (Bootstrap des Feuerns)
    np.lif.theta_plus = 0.0f;               // Homöostase aus
    np.stdp.a_plus = 0.02f; np.stdp.a_minus = 0.015f; np.stdp.w_max = 1.0f;
    return np;
}

static int run_phaseA() {
    const int N = 64, S = 4, A = 4;
    PatternSet ps = make_patterns(N, S);
    NetParams np = phaseA_params(N);
    Network net(np);
    net.set_rstdp_mode(true, /*elig_decay=*/0.95f, /*lr=*/0.02f);

    // kleine zufällige Initialgewichte (deterministisch)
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
    std::vector<int> recent;   // letzte `window` Ergebnisse (1=korrekt)

    for (int trial = 0; trial < n_trials; ++trial) {
        order = order * 6364136223846793005ull + 1442695040888963407ull;
        int s = (int)((order >> 33) % (unsigned)S);        // Reiz
        auto rates = pattern_to_rates(ps, s, on_hz, off_hz);

        net.clear_eligibility();
        std::vector<long> cnt(A, 0);
        for (int t = 0; t < present_steps; ++t) {
            net.step_with_rates(rates, /*learn=*/true);     // akkumuliert Eligibility
            auto sp = net.post_spikes();
            for (int a = 0; a < A; ++a) cnt[a] += sp[a];
        }
        int action = 0; for (int a = 1; a < A; ++a) if (cnt[a] > cnt[action]) action = a;
        int correct = s;                                    // triviale Umgebung
        float d = (action == correct) ? 1.0f : -1.0f;       // Dopamin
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
    std::printf("phase A done: final hit-rate(last %d) = %.1f%% (Zufall = %.1f%%)\n",
                (int)recent.size(), 100.0 * w / recent.size(), 100.0 / A);
    return 0;
}
```

- [ ] **Step 2: CLI — `--phase A`**

In `main(...)` vor dem numerischen `switch`, analog zu `--phase C`:

```cpp
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "A") == 0) return run_phaseA();
```

- [ ] **Step 3: Bauen & ausführen (Ergebnis ist Daten, kein Gate)**

Run: `docker compose run --rm build bash -c "cmake --build build -j && ./build/cllm --phase A"`
Expected: läuft in Sekunden, druckt steigende `hit-rate`-Zeilen und eine Endzeile. **Den Verlauf + Endwert verbatim berichten.** (Tuning folgt in A.4 — hier nur: läuft und gibt Trefferquote aus.)

- [ ] **Step 4: Tests weiterhin grün**

Run: `docker compose run --rm build bash -c "ctest --test-dir build --output-on-failure"`
Expected: 7/7 Passed.

- [ ] **Step 5: Commit**

```bash
git add src/main.cu
git commit -m "feat: phase A agent driver (associative choice via R-STDP)"
```

---

### Task A.4: R-STDP tunen bis Trefferquote > 90% (Controller-getrieben)

**Ziel:** gleitende Trefferquote steigt klar von ~25% auf **> 90%**. Schnelle Iteration.

- [ ] **Step 1: Baseline aus A.3 notieren.**
- [ ] **Step 2: Gezielt justieren, eine Größe nach der anderen, mit Begründung:**
  1. **Lernrate `lr`** (set_rstdp_mode-Argument): zu klein → lernt nicht/zu langsam; zu groß → instabil/oszilliert. Bereich z.B. 0.02 → 0.05 → 0.1.
  2. **Eligibility-Abkling `elig_decay`**: zu klein → frühe Aktivität im Trial zählt nicht; zu nah an 1 → unspezifisch. Bereich 0.9–0.99.
  3. **Feuern/WTA:** `v_thresh`, `w_inh` so, dass pro Trial wenige, aber klar verschiedene Aktionsneuronen feuern (saubere Aktionswahl).
  4. **Reward-Schema:** falls Lernen einseitig wegläuft, falsche Wahl mit `d=-1` (statt 0) bestrafen ist bereits gesetzt; ggf. Betrag justieren.
  5. **`present_steps` / `n_trials`**: mehr Trials, falls noch im Anstieg.
- [ ] **Step 3: Nach jeder Änderung neu bauen + `--phase A`, Verlauf prüfen.** Jede Änderung + Effekt knapp dokumentieren.
- [ ] **Step 4: Sobald Endwert > 90%:** finale Werte in `phaseA_params()` + `set_rstdp_mode(...)` festschreiben.
- [ ] **Step 5: Commit**

```bash
git add src/main.cu
git commit -m "tune: phase A reaches >90% hit-rate"
```

> Kein Silent-Capping: erreichten Endwert ehrlich berichten, auch wenn <90%; dann offene Punkte benennen.

---

### Task A.5: README

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Phase-A-Abschnitt ergänzen**

```markdown
## Phase A: Agent lernt aus Belohnung (R-STDP) — validiert
Assoziative Wahl: 4 Reize, 4 Aktionen, sofortige Belohnung.
    docker compose run --rm build ./build/cllm --phase A

Ergebnis: gleitende Trefferquote steigt von ~25% (Zufall) auf >90% — der Agent lernt
per reward-modulierter Plastizität (Eligibility-Traces + Dopamin-Signal), die richtige
Aktion je Reiz zu wählen. Zwei-Areal-Mini-Gehirn: sensorische Eingabe → motorisches
Areal (WTA), Lernen über globales Belohnungssignal.
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: phase A agent workflow"
```

---

## Self-Review (Plan-Autor)

- **Spec-Abdeckung:** R-STDP-Mechanik (Spec §4) → A.1 (Kernel) + A.2 (Netz-Integration); Zwei-Areal-Architektur + WTA-Aktionswahl (§3) → A.3 (n_post=A, argmax-Aktion); triviale Umgebung + sofortige Belohnung (§2) → A.3 inline; Trefferquoten-Metrik + Erfolgskriterium (§6) → A.3 + A.4. SNN-Kern unverändert wiederverwendet.
- **Platzhalter:** Keine TODO/TBD in Code-Schritten. A.4 ist ein experimenteller Tuning-Loop mit objektivem Abbruchkriterium (>90%).
- **Typ-Konsistenz:** `rstdp_accumulate`/`reward_update`-Signaturen identisch zwischen synapse.cuh, synapse.cu, test_rstdp und network.cu-Aufrufen. `set_rstdp_mode`/`apply_reward`/`clear_eligibility` zwischen network.cuh, network.cu, test_network, main.cu konsistent. `elig` row-major `[n_post][n_pre]` wie `W`. `make_patterns`/`pattern_to_rates` aus Phase C wiederverwendet.
- **R-STDP-Modus exklusiv:** im R-STDP-Modus ändert `run_step` die Gewichte NICHT direkt (nur Eligibility) — durch test_network-Fall abgesichert; W ändert sich ausschließlich über `apply_reward`.
