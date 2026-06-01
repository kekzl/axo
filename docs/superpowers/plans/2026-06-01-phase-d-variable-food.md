# Phase D — 1D-Futtersuche mit variabler Futterposition — Implementierungsplan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Ein Agent lernt eine relationale Politik (zum Futter bewegen, egal wo es liegt), indem er eigene Position UND Futterposition wahrnimmt — Generalisierung über alle (Position × Futter)-Kombinationen, gemessen per greedy Eval.

**Architecture:** Unverändertes Zwei-Areal-Hirn im R-STDP-Modus mit lr-Annealing (aus Phase B). Eingabe N=64 in zwei place-cell-Populationen geteilt (Position | Futter). Reuse von `track` (unterstützt beliebige Futterzelle), `make_patterns`/`pattern_to_rates`, R-STDP. Nur ein neuer Treiber.

**Tech Stack:** C++23/CUDA (bestehend), CMake/CTest, Docker.

**Konventionen:** Aktion 0=links, 1=rechts. Eingabe-Layout: Neuronen 0..31 = Position, 32..63 = Futter.

---

### Task D.1: Treiber `--phase D` (variable Futterposition)

**Files:**
- Modify: `src/main.cu`

- [ ] **Step 1: main.cu — kombinierter Encoder + Treiber**

Vor `int main(...)` einfügen (nach `run_phaseB`). Nutzt das bestehende `phaseB_params(int)` und `track`:

```cpp
// Kombinierte Beobachtung: [Position | Futter] als Eingaberaten (place-cells).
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
    NetParams np = phaseB_params(N);            // n_pre=N, n_post=2, R-STDP-Setup wie Phase B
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

    // Generalisierungs-Eval: greedy (kein Lernen) über ALLE (start,food)-Paare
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

In `main(...)` vor dem numerischen `switch`, analog zu `--phase B`:

```cpp
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "D") == 0) return run_phaseD();
```

- [ ] **Step 3: Bauen & ausführen (Ergebnis ist Daten, kein Gate)**

Run: `docker compose run --rm build bash -c "cmake --build build -j && ./build/cllm --phase D"`
Expected: läuft in Sekunden, druckt `ep N: ...`-Verlauf und eine `phase D done: generalization = X/42 ...`-Zeile. **Verlauf + Generalisierungs-Zeile verbatim berichten.**

- [ ] **Step 4: Tests + Regression**

Run: `docker compose run --rm build bash -c "ctest --test-dir build --output-on-failure"` → 8/8.
Run: `docker compose run --rm build ./build/cllm --phase B` → weiterhin ~99%.

- [ ] **Step 5: Commit**

```bash
git add src/main.cu
git commit -m "feat: phase D agent driver (1D foraging, variable food, generalization eval)"
```

---

### Task D.2: Tuning (Controller-getrieben)

**Ziel:** gleitende Erfolgsquote stabil hoch UND Generalisierungs-Eval über alle 42 Paare hoch (idealerweise ~100%), avg-steps nahe ~2.67.

- [ ] **Step 1: Baseline aus D.1 notieren** (besonders die Generalisierungs-Zeile — sie ist der ehrliche Indikator).
- [ ] **Step 2: Gezielt justieren, mit Begründung:**
  1. **`n_episodes`** ↑, falls Generalisierung noch unvollständig (mehr (pos,food)-Abdeckung).
  2. **`lr_halflife` / `lr0`**: schnelleres/langsameres Annealing; bei Instabilität wie Phase B kürzere Halbwertszeit.
  3. **`present_steps` / WTA** (`v_thresh`, `w_inh`): saubere Aktionswahl, falls Drive zu schwach (zwei aktive Populationen → ggf. `v_thresh` leicht anheben gegen Dauerfeuern).
  4. **`elig_decay`**: an die (jetzt evtl. längeren) Episoden anpassen.
  5. Falls eine einzelne Schicht es partout nicht stabil generalisiert: als Befund festhalten (motiviert ein verstecktes drittes Areal) — NICHT im Rahmen dieses Plans einbauen.
- [ ] **Step 3: Nach jeder Änderung neu bauen + `--phase D`, Generalisierungs-Eval prüfen.** Änderung + Effekt knapp dokumentieren.
- [ ] **Step 4: Sobald Generalisierung hoch & stabil:** finale Werte festschreiben.
- [ ] **Step 5: Commit**

```bash
git add src/main.cu
git commit -m "tune: phase D reaches high generalization across all (pos,food) pairs"
```

> Kein Silent-Capping: erreichte Generalisierungs-Quote ehrlich berichten, auch wenn <100%.

---

### Task D.3: README

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Phase-D-Abschnitt ergänzen** (nach dem Phase-B-Abschnitt)

```markdown
## Phase D: 1D-Futtersuche mit variabler Futterposition (R-STDP) — Generalisierung
    docker compose run --rm build ./build/cllm --phase D

Das Futter wechselt jede Episode. Der Agent nimmt seine Position UND die Futterposition
über zwei place-cell-Populationen wahr und lernt die relationale Politik „bewege dich
zum Futter". Ein abschließender greedy Eval misst die Generalisierung über alle
(Position × Futter)-Paare. Zeigt: das Hirn lernt eine Regel, nicht nur eine Abbildung.
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: phase D variable-food generalization workflow"
```

---

## Self-Review (Plan-Autor)

- **Spec-Abdeckung:** kombinierte Wahrnehmung (Spec §3) → `phaseD_obs` (zwei place-cell-Populationen); variable Futterposition + Episoden (§2) → run_phaseD (zufälliges food≠start); Generalisierungs-Eval über alle Paare (§6) → finaler Eval-Loop; Metrik → success%/avg-steps + Generalisierungszeile. Hirn/R-STDP/track unverändert wiederverwendet.
- **Platzhalter:** keine. D.2 ist Tuning mit objektivem Ziel (Generalisierung hoch/stabil).
- **Typ-Konsistenz:** `phaseB_params`, `make_patterns`/`pattern_to_rates`, `track_make`/`track_step`, `set_rstdp_mode`/`clear_eligibility`/`apply_reward` wie in Phase A/B. Eingabe-Layout 0..31 Position / 32..63 Futter konsistent zwischen Training und Eval (beide nutzen `phaseD_obs`). N=NPOS+NFOOD=64 passt zu phaseB_params(N).
- **Eval ist lernfrei:** der Generalisierungs-Loop ruft `step_with_rates(..., false)` → keine Plastizität, reiner greedy Readout der gelernten Politik.
