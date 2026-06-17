# Design: Third area / hidden area — XOR (Phase E)

**Date:** 2026-06-02
**Status:** Approved (design), ready for plan
**Predecessor:** Phases A/B/C/D on `main`. Phase E gives the brain **depth** — a hidden area — and proves its value on a demonstrably non-linearly-separable task.

## 1. Goal

Show that a **two-layer brain** (hidden area + motor area) solves a task that a **single layer provably cannot** solve. This gives the brain the ability to learn non-linearly-separable functions and intermediate representations — without backpropagation, through composition of the two already-proven mechanisms (STDP self-organization + R-STDP readout).

## 2. Task: XOR (forces depth)

- Two features A, B, each with two values. Input N=64 = four subpopulations `[A0 | A1 | B0 | B1]` (16 neurons each).
- Combination (a,b) ∈ {0,1}² activates `A_a` + `B_b` (always 2 subpopulations active, no null case).
- **Correct action = a XOR b** (action 1 if exactly one is "1").
- Reward immediate per trial: +1 if action == XOR, otherwise −1 (as in Phase A).

**Why this forces depth:** A linear readout sees `w[A_a] + w[B_b]`. For XOR, the two "unequal" cases would have to lie above both "equal" cases — but `(w[A0]+w[B1]) + (w[A1]+w[B0]) = (w[A0]+w[B0]) + (w[A1]+w[B1])` is always an identity. A single layer **cannot** separate XOR in this encoding.

## 3. Architecture — third area by stacking (no core rebuild)

Two existing `Network` instances via the existing `step_with_pre_spikes` interface:

```
Input → [net1: N=64 → H=16, STDP]  → hidden spikes → [net2: H=16 → A=2, R-STDP] → action
          hidden area,                                 motor area,
          unsupervised (Phase-C mechanism)             rewarded (Phase-A mechanism)
```

- **net1 (hidden area):** STDP + lateral inhibition (WTA) + normalization. Learns unsupervised to split the 4 (overlapping) input combinations onto distinct hidden neurons. Via WTA, the best-matching hidden neuron wins per input (full vs. half match) → disentangled, quasi-orthogonal hidden representation in which XOR becomes linearly readable.
- **net2 (motor area):** R-STDP + immediate reward on the hidden representation (as in Phase A, now linearly solvable).
- Per time step: input → net1 → `hidden = net1.post_spikes()` → `net2.step_with_pre_spikes(hidden)` → motor.
- **Warm-up:** first only the hidden area learns (self-organization), then both together — "first perceive, then act" (C-then-A philosophy), which stabilizes the learning.

## 4. The proof: control vs. depth

`run_phaseE` trains and compares two models on the same XOR task:
1. **Single-layer control** (N→A directly, R-STDP) → expectation **~50% (chance)**.
2. **Two-layer brain** (hidden area + motor) → expectation **>90%**.

The contrast is the result. Additionally, a deterministic **greedy eval over all 4 combinations** (without learning) for both.

## 5. Components

| Module | Responsibility | New/reused |
|---|---|---|
| SNN core, STDP, R-STDP, normalization, `step_with_pre_spikes` | everything | ✅ reused, **no core change** |
| `main.cu` | `xor_obs(a,b)` encoder (4 subpopulations, inline), `run_phaseE()` (control + two-layer + evals); CLI `--phase E` | extended |

## 6. Success criteria

- Code: compiles, `--phase E` runs in seconds, prints both hit-rate curves + both greedy evals (4/4); existing 8 tests green.
- Scientific (after tuning): **single-layer stays ~50% (≤ ~75%, clearly fails), two-layer reaches >90% or 4/4** in the greedy eval. The contrast is the proof of the value of the third area.

## 7. Deliberately out of scope (YAGNI)

- No backpropagation, no error feedback through the hidden area (credit assignment runs via unsupervised self-organization + local reward readout).
- No deeper stacks (>1 hidden area), no 2D/sequence tasks.

## 8. Risks

- **Conjunctive disentanglement:** net1 must separate the overlapping combinations. Should work via WTA (full vs. half match); threshold/inhibition/H are the tuning focus. If H is too small → combinations collide; H=16 for 4 combinations is generous.
- **Simultaneous learning:** readout on a still-changing hidden = moving target. Mitigation: warm-up (hidden first), then together.
- If the two-layer variant, despite tuning, does not clearly beat the control: honestly record it as a finding (motivates more supervised hidden learning).
