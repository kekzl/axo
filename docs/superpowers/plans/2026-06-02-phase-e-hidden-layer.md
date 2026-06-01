# Phase E — Drittes Areal (verstecktes Areal, XOR) — Implementierungsplan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Beweisen, dass ein zweischichtiges Hirn (verstecktes Areal + Motor-Areal) XOR löst, während eine einzelne Schicht beweisbar scheitert — durch Komposition zweier `Network`-Instanzen (STDP-Hidden + R-STDP-Readout), ohne Core-Änderung.

**Architecture:** Eingabe (N=64, 4 Subpopulationen) → net1 (N→H=16, STDP, unüberwacht) → Hidden-Spikes → net2 (H→A=2, R-STDP, belohnt) → Aktion. Verkettung über die bestehende `step_with_pre_spikes`. Warm-up: Hidden zuerst, dann gemeinsam. Kontrast gegen eine einschichtige R-STDP-Kontrolle ist der Beweis.

**Tech Stack:** C++23/CUDA (bestehend), Docker. Keine neuen Module/Kernel/Tests — reine Treiber-Erweiterung in `main.cu`.

**Konventionen:** Eingabe-Layout `[A0:0..15 | A1:16..31 | B0:32..47 | B1:48..63]`. Aktion 0/1. Label = a XOR b.

---

### Task E.1: Treiber `--phase E` (XOR, Kontrolle vs. zweischichtig)

**Files:**
- Modify: `src/main.cu`

- [ ] **Step 1: main.cu — XOR-Encoder + Eval-Helfer + Treiber**

Vor `int main(...)` einfügen:

```cpp
// XOR-Encoder: 4 Subpopulationen [A0|A1|B0|B1] je 16 Neuronen (N=64).
static std::vector<float> xor_obs(int a, int b, float on_hz, float off_hz) {
    std::vector<float> rates(64, off_hz);
    int a_base = a ? 16 : 0;     // A1 : A0
    int b_base = b ? 48 : 32;    // B1 : B0
    for (int i = 0; i < 16; ++i) { rates[a_base + i] = on_hz; rates[b_base + i] = on_hz; }
    return rates;
}

// Greedy-Eval (kein Lernen) über alle 4 Kombinationen, einschichtig. Liefert #korrekt (0..4).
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
        for (int t = 0; t < 10; ++t) net.step_with_rates(z, false);   // Ruhe zwischen Kombis
        if (((c1 > c0) ? 1 : 0) == (a ^ b)) ++correct;
    }
    return correct;
}

// Greedy-Eval, zweischichtig.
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

    // ---------- 1) Einschichtige Kontrolle (N -> A, R-STDP) ----------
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
                std::printf("  [1-Schicht] trial %d: hit-rate = %.1f%%\n",
                            tr + 1, 100.0 * s / recent.size());
            }
        }
        std::printf("Kontrolle (1 Schicht): greedy-eval = %d/4 korrekt\n",
                    xor_eval_single(net, present_steps, on_hz));
    }

    // ---------- 2) Zweischichtiges Hirn (N -> H STDP -> A R-STDP) ----------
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
            bool act = tr >= warmup;                       // erst Hidden-Warm-up
            int et = tr - warmup; if (et < 0) et = 0;
            motor.set_rstdp_mode(true, 0.95f, lr0 / (1.0f + et / lr_halflife));
            if (act) motor.clear_eligibility();
            auto rates = xor_obs(a, b, on_hz, off_hz);
            long c0 = 0, c1 = 0;
            for (int t = 0; t < present_steps; ++t) {
                hidden.step_with_rates(rates, true);                       // Hidden: STDP immer
                motor.step_with_pre_spikes(hidden.post_spikes(), act);     // Motor: R-STDP nach Warm-up
                auto sp = motor.post_spikes(); c0 += sp[0]; c1 += sp[1];
            }
            hidden.normalize();
            int action = (c1 > c0) ? 1 : 0;
            if (act) { motor.apply_reward(action == label ? 1.0f : -1.0f); motor.normalize(); }
            recent.push_back(action == label ? 1 : 0);
            if ((int)recent.size() > window) recent.erase(recent.begin());
            if ((tr + 1) % 500 == 0) {
                int s = 0; for (int v : recent) s += v;
                std::printf("  [2-Schicht] trial %d: hit-rate = %.1f%%%s\n",
                            tr + 1, 100.0 * s / recent.size(), act ? "" : " (warm-up)");
            }
        }
        std::printf("Tiefes Hirn (2 Schichten): greedy-eval = %d/4 korrekt\n",
                    xor_eval_two(hidden, motor, present_steps, on_hz));
    }
    return 0;
}
```

- [ ] **Step 2: CLI — `--phase E`**

In `main(...)` vor dem numerischen `switch`, analog zu `--phase D`:

```cpp
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "E") == 0) return run_phaseE();
```

- [ ] **Step 3: Bauen & ausführen (Ergebnis ist Daten, kein Gate)**

Run: `docker compose run --rm build bash -c "cmake --build build -j && ./build/cllm --phase E"`
Expected: läuft in Sekunden; druckt zwei Trefferquoten-Verläufe und zwei Zeilen `... greedy-eval = X/4 korrekt`. **Beide Verläufe + beide Eval-Zeilen verbatim berichten.** (Tuning ist E.2.)

- [ ] **Step 4: Tests + Regression**

Run: `docker compose run --rm build bash -c "ctest --test-dir build --output-on-failure"` → 8/8.
Run: `docker compose run --rm build ./build/cllm --phase A` → weiterhin ~99%.

- [ ] **Step 5: Commit**

```bash
git add src/main.cu
git commit -m "feat: phase E hidden-layer brain vs single-layer control on XOR"
```

---

### Task E.2: Tuning (Controller-getrieben)

**Ziel:** Klarer Kontrast — einschichtige Kontrolle bleibt ~50% (≤ ~75%, scheitert), zweischichtiges Hirn erreicht >90% bzw. **4/4** im Greedy-Eval.

- [ ] **Step 1: Baseline aus E.1 notieren** (beide Greedy-Eval-Zeilen sind der Indikator).
- [ ] **Step 2: Falls die Kontrolle versehentlich „gewinnt"** (>75%): prüfen, ob die Kodierung wirklich überlappend ist (nicht 4 disjunkte one-hot-Muster) — sonst wäre XOR fälschlich linear lösbar. Die 4 Subpopulationen MÜSSEN sich über die Kombinationen teilen (A0 in (0,0) und (0,1)).
- [ ] **Step 3: Falls das zweischichtige Hirn nicht ≥90%/4-4 erreicht, gezielt justieren (eine Größe nach der anderen):**
  1. **Hidden-`v_thresh` / `w_inh`**: für saubere konjunktive WTA (das passende Hidden-Neuron soll bei voller Übereinstimmung klar gewinnen, bei halber nicht). Wichtigster Hebel.
  2. **`H`** (Hidden-Größe): mehr Hidden-Neuronen → mehr Kapazität, die 4 Kombis zu repräsentieren (16 → 24/32).
  3. **`warmup`** ↑: Hidden länger selbstorganisieren lassen, bevor der Readout lernt.
  4. **Hidden-STDP-Raten / Normalisierung**: für stabile Hidden-Repräsentation.
  5. **Motor-`lr` / `n_trials`**: Readout-Konvergenz.
- [ ] **Step 4: Nach jeder Änderung neu bauen + `--phase E`, beide Eval-Zeilen prüfen.** Änderung + Effekt knapp dokumentieren.
- [ ] **Step 5: Sobald der Kontrast steht:** finale Werte festschreiben.
- [ ] **Step 6: Commit**

```bash
git add src/main.cu
git commit -m "tune: phase E two-layer solves XOR (4/4), single-layer fails"
```

> Kein Silent-Capping: beide erreichten Werte ehrlich berichten. Falls die Kontrolle wider Erwarten XOR löst, ist die Kodierung nicht wirklich nicht-linear — als Befund festhalten und Kodierung korrigieren.

---

### Task E.3: README

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Phase-E-Abschnitt ergänzen** (nach Phase D)

```markdown
## Phase E: drittes Areal — XOR braucht Tiefe (R-STDP + STDP) — validiert
    docker compose run --rm build ./build/cllm --phase E

XOR ist mit einer Schicht beweisbar unlösbar. Der Lauf vergleicht: eine einschichtige
R-STDP-Kontrolle (bleibt ~Zufall) gegen ein zweischichtiges Hirn — verstecktes Areal
(STDP, unüberwacht, entwirrt die überlappenden Eingaben) → Motor-Areal (R-STDP). Das
tiefe Hirn löst XOR (4/4), die Kontrolle nicht. Beweist: das dritte Areal gibt dem Hirn
die Tiefe für nicht-linear separierbare Aufgaben — ohne Backpropagation, durch
Komposition von Selbstorganisation (Phase C) und Belohnungslernen (Phase A).
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: phase E hidden-layer XOR workflow"
```

---

## Self-Review (Plan-Autor)

- **Spec-Abdeckung:** XOR-Kodierung mit überlappenden Subpopulationen (Spec §2) → `xor_obs`; zweischichtige Architektur via Stapeln (§3) → run_phaseE (hidden+motor, `step_with_pre_spikes`), Warm-up; Kontrolle-vs-Tiefe-Beweis (§4) → beide Blöcke + `xor_eval_single`/`xor_eval_two`; Erfolgskriterium (§6) → Greedy-Eval 4/4 vs ~50%. Keine Core-Änderung, keine neuen Tests (getestete Komponenten wiederverwendet).
- **Platzhalter:** keine. E.2 ist Tuning mit objektivem Ziel (Kontrast: 4/4 vs ~50%).
- **Typ-Konsistenz:** `xor_obs`/`xor_eval_single`/`xor_eval_two` konsistent; `Network`, `set_rstdp_mode`/`clear_eligibility`/`apply_reward`/`step_with_pre_spikes`/`step_with_rates`/`post_spikes`/`normalize` wie in A/B/C/D. Hidden `n_post=H` = Motor `n_pre=H` (16) — die Verkettungs-Dimensionen passen.
- **Verkettung:** `motor.step_with_pre_spikes(hidden.post_spikes(), ...)` — `hidden.post_spikes()` hat Länge H = `motor`'s n_pre. Eval ist lernfrei (beide `learn=false`).
- **Honest control:** die Kontrolle nutzt dieselbe überlappende Kodierung — entscheidend, damit XOR wirklich nicht-linear ist (sonst kein gültiger Beweis).
