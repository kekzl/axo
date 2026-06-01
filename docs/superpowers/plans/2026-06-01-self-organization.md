# Selbstorganisation (Phase C) — Implementierungsplan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Beweisen, dass das SNN aus einem Strom von K festen synthetischen Mustern von selbst Neuronen-Selektivität bildet, gemessen objektiv über eine Antwortmatrix (Ziel: patterns_covered = 6/6, mean_selectivity > 0.5).

**Architecture:** Wiederverwendung des unveränderten SNN-Kerns. Neu: ein Muster-Generator/Encoder (host), ein reiner Selektivitäts-Analyzer (host, testbar), ein Experiment-Treiber `--phase C` (Training auf zufällig gewählten Mustern → Analyse → Report). Klein (N=64→M=12), Läufe in Sekunden.

**Tech Stack:** C++23/CUDA (bestehend), CMake/CTest, Docker `build`/`viz` Services. Tests via `tests/check.h`.

**Konventionen (bestehend):** Zeit ms, Raten Hz. `W` row-major `[n_post][n_pre]`. Antwortmatrix `responses` row-major `[M][K]`, Index `m*K + k`. Kernel-Block 256.

---

## Dateistruktur (neu/geändert)

```
src/patterns.h / patterns.cpp        # K feste Muster + Muster->Raten (host)
src/selectivity.h / selectivity.cpp  # Antwortmatrix -> Kennzahlen (host, rein)
src/main.cu                          # + run_phaseC(), CLI --phase C
tests/test_patterns.cu               # Muster-Eigenschaften
tests/test_selectivity.cu            # Kennzahl-Logik
viz/plot_selectivity.py              # optionale Heatmap
CMakeLists.txt                       # patterns.cpp/selectivity.cpp + 2 Tests
```

---

### Task C.1: Muster-Modul

**Files:**
- Create: `src/patterns.h`, `src/patterns.cpp`, `tests/test_patterns.cu`
- Modify: `CMakeLists.txt`

- [ ] **Step 1: CMakeLists.txt erweitern (nur patterns)**

In `target_sources(cllm_core PRIVATE ...)` die Zeile `src/patterns.cpp` ergänzen. Im Test-`foreach(... )` die Liste auf `test_neuron test_encoder test_synapse test_network test_patterns` erweitern. (selectivity.cpp/test_selectivity NICHT hier eintragen — sonst bricht CMake beim Configure ab, weil die Datei noch nicht existiert; das macht C.2.)

- [ ] **Step 2: Failing test schreiben**

`tests/test_patterns.cu`:

```cpp
#include "check.h"
#include "patterns.h"

int main() {
    PatternSet ps = make_patterns(64, 6);
    CHECK(ps.n == 64);
    CHECK(ps.k == 6);
    // jedes Neuron gehört zu genau einem Muster
    for (int i = 0; i < 64; ++i) {
        int cnt = 0;
        for (int m = 0; m < 6; ++m) cnt += ps.active[(size_t)m * 64 + i];
        CHECK(cnt == 1);
    }
    // jedes Muster hat >=1 aktives Neuron; Summe aller aktiven == n
    long total = 0;
    for (int m = 0; m < 6; ++m) {
        int a = 0;
        for (int i = 0; i < 64; ++i) a += ps.active[(size_t)m * 64 + i];
        CHECK(a >= 1);
        total += a;
    }
    CHECK(total == 64);
    // pattern_to_rates: aktiv -> on_hz, sonst off_hz
    auto r = pattern_to_rates(ps, 0, 60.0f, 0.0f);
    CHECK((int)r.size() == 64);
    for (int i = 0; i < 64; ++i) {
        if (ps.active[i]) CHECK_NEAR(r[i], 60.0, 1e-6);
        else              CHECK_NEAR(r[i], 0.0, 1e-6);
    }
    REPORT();
}
```

- [ ] **Step 3: Test schlägt fehl (kein patterns.h)**

Run: `docker compose run --rm build bash -c "cmake -S . -B build -G Ninja && cmake --build build --target test_patterns"`
Expected: Compile-Fehler.

- [ ] **Step 4: patterns.h + patterns.cpp schreiben**

`src/patterns.h`:

```cpp
#pragma once
#include <vector>

// K feste binäre Muster über N Eingabeneuronen.
struct PatternSet {
    int n = 0;                          // Eingabeneuronen
    int k = 0;                          // Anzahl Muster
    std::vector<unsigned char> active;  // k*n: active[m*n + i] = 1 wenn Neuron i in Muster m
};

// K disjunkte Blockmuster: Neuron i gehört zu Muster (i*k/n).
PatternSet make_patterns(int n, int k);

// Muster m -> Eingaberaten (Hz): aktive Neuronen on_hz, inaktive off_hz.
std::vector<float> pattern_to_rates(const PatternSet& ps, int m, float on_hz, float off_hz);
```

`src/patterns.cpp`:

```cpp
#include "patterns.h"

PatternSet make_patterns(int n, int k) {
    PatternSet ps; ps.n = n; ps.k = k;
    ps.active.assign((size_t)k * n, 0);
    for (int i = 0; i < n; ++i) {
        int m = (int)((long)i * k / n);   // Blockzuordnung 0..k-1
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

- [ ] **Step 5: Test grün**

Run: `docker compose run --rm build bash -c "cmake -S . -B build -G Ninja && cmake --build build --target test_patterns && ./build/test_patterns"`
Expected: `OK`

- [ ] **Step 6: Commit**

```bash
git add src/patterns.h src/patterns.cpp tests/test_patterns.cu CMakeLists.txt
git commit -m "feat: synthetic pattern set + encoder (phase C)"
```

---

### Task C.2: Selektivitäts-Analyzer

**Files:**
- Create: `src/selectivity.h`, `src/selectivity.cpp`, `tests/test_selectivity.cu`

- [ ] **Step 0: CMakeLists.txt erweitern (selectivity)**

In `target_sources(cllm_core PRIVATE ...)` die Zeile `src/selectivity.cpp` ergänzen. Im Test-`foreach(... )` `test_selectivity` an die Liste anhängen.

- [ ] **Step 1: Failing test schreiben**

`tests/test_selectivity.cu`:

```cpp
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
```

- [ ] **Step 2: Test schlägt fehl**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_selectivity"`
Expected: Compile-Fehler (kein selectivity.h).

- [ ] **Step 3: selectivity.h + selectivity.cpp schreiben**

`src/selectivity.h`:

```cpp
#pragma once
#include <vector>

struct SelectivityReport {
    int   patterns_covered = 0;   // Anzahl verschiedener bevorzugter Muster
    float mean_selectivity = 0.0f;// Mittel über aktive Neuronen von max/sum
};

// responses: M*K row-major, responses[m*K + k] = Spikes von Neuron m auf Muster k.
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

- [ ] **Step 4: Beide neuen Tests grün**

Run: `docker compose run --rm build bash -c "cmake -S . -B build -G Ninja && cmake --build build -j && ctest --test-dir build --output-on-failure"`
Expected: alle 6 Tests `Passed` (inkl. `test_patterns`, `test_selectivity`).

- [ ] **Step 5: Commit**

```bash
git add src/selectivity.h src/selectivity.cpp tests/test_selectivity.cu
git commit -m "feat: selectivity analyzer (response matrix metrics)"
```

---

### Task C.3: Phase-C-Treiber + Ausführung

**Files:**
- Modify: `src/main.cu`
- Create: `viz/plot_selectivity.py`

- [ ] **Step 1: main.cu — Includes + Phase-C-Parameter + Treiber**

Oben in `src/main.cu` ergänzen: `#include "patterns.h"` und `#include "selectivity.h"`.

Vor `int main(...)` einfügen:

```cpp
// Startparameter für Phase C (werden im Tuning justiert).
static NetParams phaseC_params(int n) {
    NetParams np;
    np.n_pre = n; np.n_post = 12;
    np.w_inh = 0.6f;
    np.w_norm = 0.2f * n;                                  // ~Summe der Initialgewichte
    np.lif.v_thresh = 1.0f;
    np.lif.theta_plus = 0.05f; np.lif.tau_theta = 1.0e5f;  // moderate Homöostase
    np.stdp.a_plus = 0.004f; np.stdp.a_minus = 0.003f; np.stdp.w_max = 1.0f;
    return np;
}

static int run_phaseC() {
    const int N = 64, K = 6;
    PatternSet ps = make_patterns(N, K);
    NetParams np = phaseC_params(N);
    Network net(np);

    // kleine zufällige Initialgewichte (deterministisch)
    std::vector<float> W((size_t)np.n_post * np.n_pre);
    for (size_t kk = 0; kk < W.size(); ++kk)
        W[kk] = 0.1f + 0.2f * float((kk * 1103515245u + 12345u) & 0xFFFF) / 65535.0f;
    net.set_weights(W);

    const int present_steps = 50, rest_steps = 10, n_present = 2000;
    const float on_hz = 60.0f, off_hz = 0.0f;
    std::vector<float> zero(N, 0.0f);

    // Training: zufällige Musterreihenfolge (deterministischer LCG, kein RNG-Builtin)
    unsigned long long order = 88172645463325252ull;
    for (int s = 0; s < n_present; ++s) {
        order = order * 6364136223846793005ull + 1442695040888963407ull;
        int m = (int)((order >> 33) % (unsigned)K);
        auto rates = pattern_to_rates(ps, m, on_hz, off_hz);
        for (int t = 0; t < present_steps; ++t) net.step_with_rates(rates, true);
        net.normalize();
        for (int t = 0; t < rest_steps; ++t) net.step_with_rates(zero, false);
    }

    // Analyse: Antwortmatrix responses[M*K] (kein Lernen)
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

    // Report
    std::printf("Antwortmatrix (Neuron x Muster), Spikes:\n");
    for (int j = 0; j < np.n_post; ++j) {
        std::printf("  N%2d:", j);
        for (int k = 0; k < K; ++k) std::printf(" %4ld", responses[(size_t)j * K + k]);
        std::printf("\n");
    }
    SelectivityReport r = analyze_selectivity(responses, np.n_post, K);
    std::printf("patterns_covered = %d/%d, mean_selectivity = %.3f\n",
                r.patterns_covered, K, r.mean_selectivity);

    // Matrix als float dumpen (für optionale Heatmap)
    std::vector<float> rf(responses.begin(), responses.end());
    write_weights("selectivity_phaseC.bin", rf, np.n_post, K);
    return 0;
}
```

- [ ] **Step 2: CLI — `--phase C` Sonderzweig**

In `main(...)` vor dem numerischen `switch`, analog zu `3-check`:

```cpp
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "C") == 0) return run_phaseC();
```

- [ ] **Step 3: viz/plot_selectivity.py schreiben**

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
plt.xlabel("Muster"); plt.ylabel("Neuron")
plt.title("Antwortmatrix (Phase C)")
plt.tight_layout(); plt.savefig(out, dpi=120)
print(f"wrote {out}")
```

- [ ] **Step 4: Bauen & ausführen (Ergebnis ist Daten, kein Gate)**

Run: `docker compose run --rm build bash -c "cmake --build build -j && ./build/cllm --phase C"`
Expected: läuft in Sekunden, druckt Antwortmatrix + `patterns_covered = ?/6, mean_selectivity = ?`. Den tatsächlichen Wert berichten. (Tuning folgt in C.4 — dieser Schritt verlangt nur, dass es läuft und eine Kennzahl ausgibt.)

- [ ] **Step 5: Tests weiterhin grün**

Run: `docker compose run --rm build bash -c "ctest --test-dir build --output-on-failure"`
Expected: 6/6 Passed.

- [ ] **Step 6: Commit**

```bash
git add src/main.cu viz/plot_selectivity.py
git commit -m "feat: phase C driver (self-organization on synthetic patterns) + selectivity heatmap"
```

---

### Task C.4: Lerndynamik tunen bis Selbstorganisation (Controller-getrieben)

**Ziel:** `patterns_covered = 6/6` und `mean_selectivity > 0.5`. Schnelle Iteration (Sekunden/Lauf) auf bekannter Grundwahrheit.

- [ ] **Step 1: Baseline messen** — Ausgabe aus C.3 als Startpunkt notieren.
- [ ] **Step 2: Gezielt justieren, eine Größe nach der anderen, mit Begründung.** Heuristik-Reihenfolge:
  1. **Laterale Hemmung `w_inh`** ↑, falls zu viele Neuronen auf jedes Muster antworten (keine Konkurrenz) → Werte z.B. 0.6 → 1.5 → 3.0.
  2. **Homöostase `theta_plus`** ↑ (z.B. 0.05 → 0.1 → 0.3), falls wenige Neuronen alle Muster dominieren (erzwingt Abdeckung); `tau_theta` steuert Persistenz.
  3. **STDP-Verhältnis** `a_plus`/`a_minus` und Betrag, falls Gewichte zu langsam/zu instabil lernen.
  4. **`present_steps` / `on_hz`**, falls Neuronen pro Präsentation kaum/zu viel feuern.
  5. **`n_present`** ↑, falls Felder noch nicht konvergiert sind.
- [ ] **Step 3: Nach jeder Änderung neu bauen + `--phase C`, Kennzahl prüfen, Heatmap bei Bedarf ansehen.** Dokumentiere jede Änderung und ihren Effekt knapp.
- [ ] **Step 4: Sobald 6/6 & >0.5 erreicht:** die finalen Werte in `phaseC_params()` festschreiben.
- [ ] **Step 5: Commit der finalen Parameter**

```bash
git add src/main.cu
git commit -m "tune: phase C reaches patterns_covered=6/6, selectivity>0.5"
```

> Hinweis: Falls disjunkte Muster zu leicht/zu schwer sind, ist das ein legitimer Befund — dokumentieren. Kein Silent-Capping: berichte die erreichten Werte ehrlich.

---

### Task C.5: README + Stabilitäts-Notiz

**Files:**
- Modify: `README.md`

- [ ] **Step 1: README um Phase-C-Workflow ergänzen**

```markdown
## Phase C: Selbstorganisation (synthetische Muster)
Kein externer Datensatz nötig.
1. Lauf:      docker compose run --rm build ./build/cllm --phase C
2. Heatmap:   docker compose run --rm viz bash -c "pip install -q -r viz/requirements.txt && python viz/plot_selectivity.py selectivity_phaseC.bin viz/out/selectivity.png"

Erfolg: patterns_covered = 6/6 und mean_selectivity > 0.5 — jedes Muster wird von
eigenen Neuronen repräsentiert. Diese stabilisierten Lernparameter gehen in Phase A.
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: phase C self-organization workflow"
```

---

## Self-Review (Plan-Autor)

- **Spec-Abdeckung:** Muster (§4 patterns) → C.1; Analyzer (§4 selectivity) → C.2; Treiber `--phase C` + Report + Heatmap (§4 main/viz) → C.3; objektive Erfolgskennzahl (§3, §5) → C.2-Logik + C.4-Tuning; Stabilität/Erfolg → C.4. SNN-Kern unverändert (nur neue host-Module + main).
- **Platzhalter:** Keine TODO/TBD in Code-Schritten. C.4 ist bewusst ein experimenteller Tuning-Loop mit objektivem Abbruchkriterium (6/6 & >0.5), kein offener Platzhalter.
- **Typ-Konsistenz:** `PatternSet`/`make_patterns`/`pattern_to_rates` zwischen Header, Impl, Test und main identisch. `SelectivityReport`/`analyze_selectivity` mit `responses[m*K+k]` durchgängig. `phaseC_params` einzige Parameterquelle für Training und (späteres) Eval. `viz/requirements.txt` existiert bereits aus Phase 1.
- **Abhängigkeit/CMake:** Jedes Modul verdrahtet nur seine eigene Quelle (C.1 → patterns, C.2 Step 0 → selectivity), damit CMake beim Configure nie auf eine fehlende Datei trifft. Erster Full-Build/ctest mit allen 6 Tests steht in C.2 Step 4.
