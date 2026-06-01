# Phase B — 1D-Futtersuche (verzögerte Belohnung) — Implementierungsplan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Ein Agent lernt per R-STDP, sich über mehrere Schritte zum Futter (feste Mitte einer 1D-Strecke) zu bewegen, mit Belohnung erst am Ziel — Erfolgsquote steigt über Zufall, mittlere Schritte nähern sich dem Optimum (≈2.0).

**Architecture:** Bestehendes Zwei-Areal-Hirn (place-cell-Eingabe N=64 → 2 Motor-Neuronen, WTA) im R-STDP-Modus. Eligibility wird pro Episode akkumuliert und am Episodenende reward-gated angewandt. Neu nur ein kleines 1D-Umgebungsmodul.

**Tech Stack:** C++23/CUDA (bestehend), CMake/CTest, Docker. Tests via `tests/check.h`.

**Konventionen (bestehend):** `make_patterns(N,L)` liefert L disjunkte Positions-Muster; `pattern_to_rates(ps,pos,on,off)` encodiert die Position. Aktionen: 0=links, 1=rechts.

---

### Task B.1: 1D-Umgebungsmodul `track`

**Files:**
- Create: `src/track.h`, `src/track.cpp`, `tests/test_track.cu`
- Modify: `CMakeLists.txt`

- [ ] **Step 1: CMakeLists.txt erweitern**

In `target_sources(cllm_core PRIVATE ...)` die Zeile `src/track.cpp` ergänzen. Im Test-`foreach(...)` `test_track` anhängen.

- [ ] **Step 2: Failing test schreiben**

`tests/test_track.cu`:

```cpp
#include "check.h"
#include "track.h"

int main() {
    // von 0 nach rechts erreicht Futter bei 3 in 3 Schritten
    {
        Track t = track_make(7, 3, 0);
        float r = 0; bool d = false; int p = 0;
        for (int s = 0; s < 3; ++s) p = track_step(t, 1, r, d);
        CHECK(p == 3); CHECK(d); CHECK_NEAR(r, 1.0, 1e-6);
    }
    // von 6 nach links erreicht Futter bei 3
    {
        Track t = track_make(7, 3, 6);
        float r = 0; bool d = false; int p = 6;
        for (int s = 0; s < 3; ++s) p = track_step(t, 0, r, d);
        CHECK(p == 3); CHECK(d);
    }
    // Rand-Clamp: an 0 nach links bleibt 0, keine Belohnung
    {
        Track t = track_make(7, 3, 0);
        float r = 0; bool d = false;
        int p = track_step(t, 0, r, d);
        CHECK(p == 0); CHECK(!d); CHECK_NEAR(r, 0.0, 1e-6);
    }
    // ein Schritt rechts von 2 -> Futter bei 3
    {
        Track t = track_make(7, 3, 2);
        float r = 0; bool d = false;
        int p = track_step(t, 1, r, d);
        CHECK(p == 3); CHECK(d); CHECK_NEAR(r, 1.0, 1e-6);
    }
    REPORT();
}
```

- [ ] **Step 3: Test schlägt fehl (kein track.h)**

Run: `docker compose run --rm build bash -c "cmake -S . -B build -G Ninja && cmake --build build --target test_track"`
Expected: Compile-Fehler.

- [ ] **Step 4: track.h + track.cpp schreiben**

`src/track.h`:

```cpp
#pragma once

// 1D-Strecke mit Futter an fester Zelle. Aktion 0=links, 1=rechts.
struct Track {
    int length;   // L Zellen (0..length-1)
    int food;     // Futter-Zelle
    int pos;      // aktuelle Agentenposition
};

Track track_make(int length, int food_cell, int start);

// Führt eine Aktion aus (0=links, 1=rechts), clampt an den Rändern.
// Setzt reward = 1.0 wenn die neue Position == food (dann done=true), sonst 0.0/false.
// Gibt die neue Position zurück.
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

- [ ] **Step 5: Volle Suite grün**

Run: `docker compose run --rm build bash -c "cmake -S . -B build -G Ninja && cmake --build build -j && ctest --test-dir build --output-on-failure"`
Expected: alle 8 Tests Passed (inkl. `test_track`).

- [ ] **Step 6: Commit**

```bash
git add src/track.h src/track.cpp tests/test_track.cu CMakeLists.txt
git commit -m "feat: 1D track environment (phase B)"
```

---

### Task B.2: Agent-Treiber `--phase B`

**Files:**
- Modify: `src/main.cu`

- [ ] **Step 1: main.cu — Include + Phase-B-Parameter + Treiber**

Oben ergänzen: `#include "track.h"`.

Vor `int main(...)` einfügen:

```cpp
// Startparameter für Phase B (werden im Tuning justiert).
static NetParams phaseB_params(int n) {
    NetParams np;
    np.n_pre = n; np.n_post = 2;            // 2 Aktionen: links/rechts
    np.w_inh = 0.6f;
    np.w_norm = 0.2f * n;
    np.lif.v_thresh = 0.15f;                // Bootstrap des Feuerns (wie Phase A/C)
    np.lif.theta_plus = 0.0f;               // Homöostase aus
    np.stdp.a_plus = 0.02f; np.stdp.a_minus = 0.015f; np.stdp.w_max = 1.0f;
    return np;
}

static int run_phaseB() {
    const int N = 64, L = 7, FOOD = 3, A = 2;
    PatternSet ps = make_patterns(N, L);     // L disjunkte Positions-Muster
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
        if (start == FOOD) start = (start + 1) % L;   // nicht auf dem Futter starten
        Track tr = track_make(L, FOOD, start);

        net.clear_eligibility();
        bool done = false; float reward = 0.0f; int steps = 0;
        while (!done && steps < max_steps) {
            auto rates = pattern_to_rates(ps, tr.pos, on_hz, off_hz);
            std::vector<long> cnt(A, 0);
            for (int t = 0; t < present_steps; ++t) {
                net.step_with_rates(rates, /*learn=*/true);   // Eligibility akkumuliert
                auto sp = net.post_spikes();
                for (int a = 0; a < A; ++a) cnt[a] += sp[a];
            }
            int action = (cnt[1] > cnt[0]) ? 1 : 0;           // bei Gleichstand links
            track_step(tr, action, reward, done);
            ++steps;
        }
        // Verzögerte Belohnung am Episodenende auf die gesamte akkumulierte Eligibility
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
    std::printf("phase B done: success(last %d) = %.1f%% (Optimum avg-steps ~2.0)\n",
                (int)recent_success.size(), 100.0 * s / recent_success.size());
    return 0;
}
```

- [ ] **Step 2: CLI — `--phase B`**

In `main(...)` vor dem numerischen `switch`, analog zu `--phase A`:

```cpp
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "B") == 0) return run_phaseB();
```

- [ ] **Step 3: Bauen & ausführen (Ergebnis ist Daten, kein Gate)**

Run: `docker compose run --rm build bash -c "cmake --build build -j && ./build/cllm --phase B"`
Expected: läuft in Sekunden, druckt `ep N: success(...) = X%, avg-steps = Y` und eine Endzeile. **Verlauf + Endwerte verbatim berichten.** (Tuning ist B.3 — hier nur: läuft und gibt Erfolgsquote + Schritte aus.)

- [ ] **Step 4: Tests weiterhin grün**

Run: `docker compose run --rm build bash -c "ctest --test-dir build --output-on-failure"`
Expected: 8/8 Passed.

- [ ] **Step 5: Regression**

Run: `docker compose run --rm build ./build/cllm --phase A` → Endwert weiterhin ~99%. `--phase C` → 6/6.

- [ ] **Step 6: Commit**

```bash
git add src/main.cu
git commit -m "feat: phase B agent driver (1D foraging, delayed reward)"
```

---

### Task B.3: Lerndynamik tunen (Controller-getrieben)

**Ziel:** Erfolgsquote klar über Zufall Richtung ~100%, mittlere Schritte → ~2.0.

- [ ] **Step 1: Baseline aus B.2 notieren** (Zufalls-Erfolgsquote zuerst abschätzen: zufällige Politik erreicht das Futter innerhalb 2L Schritten oft, aber mit hoher mittlerer Schrittzahl — der aussagekräftige Indikator ist **avg-steps gegen ~2.0**, nicht nur success%).
- [ ] **Step 2: Gezielt justieren, eine Größe nach der anderen, mit Begründung:**
  1. **`elig_decay`** (set_rstdp_mode): an die Episodenlänge anpassen — über `present_steps`·(Schritte bis Futter) hinweg muss frühe Aktivität noch Kredit bekommen. Bereich 0.95–0.995.
  2. **Lernrate `lr`**: 0.02 → 0.05 → 0.1 (zu groß = instabil).
  3. **Reward-Schema:** Timeout-Malus (−1) vs. 0; ggf. kleiner Schritt-Malus, um kürzere Wege zu fördern.
  4. **`present_steps` / WTA** (`v_thresh`, `w_inh`): saubere, klar verschiedene Aktionswahl pro Schritt.
  5. **`n_episodes`** ↑, falls noch im Anstieg.
- [ ] **Step 3: Nach jeder Änderung neu bauen + `--phase B`, Verlauf prüfen.** Änderung + Effekt knapp dokumentieren.
- [ ] **Step 4: Sobald avg-steps ≈ 2.0 bei hoher Erfolgsquote:** finale Werte festschreiben.
- [ ] **Step 5: Commit**

```bash
git add src/main.cu
git commit -m "tune: phase B reaches near-optimal foraging"
```

> Kein Silent-Capping: erreichte Werte ehrlich berichten. Falls verzögerte Belohnung mit reinem R-STDP hier an Grenzen stößt, das als Befund festhalten (motiviert spätere Wertfunktion/TD).

---

### Task B.4: README

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Phase-B-Abschnitt ergänzen** (nach dem Phase-A-Abschnitt)

```markdown
## Phase B: 1D-Futtersuche mit verzögerter Belohnung (R-STDP)
    docker compose run --rm build ./build/cllm --phase B

Der Agent spürt seine Position auf einer Strecke (Futter in der Mitte), bewegt sich
links/rechts und bekommt die Belohnung erst am Futter. Über Eligibility-Traces verteilt
R-STDP die verzögerte Belohnung zurück auf die Schritte, die hinführten. Erfolgsquote
steigt über Zufall, mittlere Schritte nähern sich dem Optimum (~2.0). Erster Schritt
mit temporalem Credit-Assignment; nächste Stufe: variable Futterposition / 2D.
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: phase B 1D foraging workflow"
```

---

## Self-Review (Plan-Autor)

- **Spec-Abdeckung:** Umgebung (Spec §4 track) → B.1 + test_track; Episoden-Schleife mit verzögerter Belohnung & positionsabhängiger Politik (§2) → B.2 (clear_eligibility am Start, apply_reward am Ende); place-cell-Encoding via make_patterns (§2/§3) → B.2; Metrik success% + avg-steps (§5) → B.2 + B.3. SNN-Kern + R-STDP unverändert wiederverwendet.
- **Platzhalter:** Keine TODO/TBD in Code-Schritten. B.3 ist experimentelles Tuning mit objektivem Ziel (avg-steps ≈ 2.0).
- **Typ-Konsistenz:** `Track`/`track_make`/`track_step` zwischen track.h, track.cpp, test_track, main.cu identisch. Aktionscodierung 0=links/1=rechts durchgängig. `set_rstdp_mode`/`clear_eligibility`/`apply_reward` wie in Phase A. `make_patterns(N,L)`/`pattern_to_rates` wiederverwendet.
- **Verzögerte Belohnung:** Eligibility wird NUR am Episodenstart geleert und am Episodenende belohnt — über alle Schritte akkumuliert (das ist der Mechanismus, der die Verzögerung überbrückt).
