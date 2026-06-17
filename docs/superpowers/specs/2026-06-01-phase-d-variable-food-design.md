# Design: 1D foraging with variable food position (Phase D)

**Date:** 2026-06-01
**Status:** Approved (design), ready for plan
**Predecessor:** Phase B (1D foraging, fixed food) validated (~99%, stable via lr-annealing). Phase D demands **generalization**: the food changes every episode.

## 1. Goal

The agent learns a **relational policy** instead of a fixed mapping: it perceives its own position *and* the food position and moves to the food — wherever it lies. Proves generalization over all (position × food) combinations.

## 2. Task

- Track L=7, **food random per episode** (cell ≠ start), agent starts randomly.
- 2 actions (0=left, 1=right), edges clamped.
- Reward +1 at the food (episode ends), timeout malus −1 after `2L` steps.
- Correct policy: sign of (food − position) → right if food is to the right, otherwise left.

## 3. The core: combined perception

The input (N=64) is split into **two place-cell populations**:

```
Input = [ neurons 0..31:  own position  | neurons 32..63:  food position ]
          make_patterns(32, L)            make_patterns(32, L)
```

Observation rates = `pattern_to_rates(ps_pos, pos)` ++ `pattern_to_rates(ps_food, food)`.

The motor area (2 neurons, WTA) learns the direction from these two fields. **Feasibility:** The rule is linearly separable in this one-hot-like representation (`w_food[f] ≈ f`, `w_pos[p] ≈ −p` → sum ∝ f − p); a single plastic layer can represent it; R-STDP + annealing should find it.

## 4. Architecture — unchanged brain

place-cell input (N=64, split) → 2 motor neurons (WTA) → movement. R-STDP + dopamine + lr-annealing as in Phase B. No new kernels/modules.

## 5. Components

| Module | Responsibility | New/reused |
|---|---|---|
| SNN core, R-STDP, `track`, `make_patterns`/`pattern_to_rates` | everything | ✅ reused (track already supports an arbitrary food cell) |
| `main.cu` | `run_phaseD()`: assemble two place-cell populations, random food, episode loop, metric + **generalization eval over all (pos,food) pairs**; CLI `--phase D` | extended |

## 6. Success criteria

- Code: compiles, `--phase D` runs in seconds, prints sliding success rate + avg-steps; existing tests green.
- Scientific (after tuning): sliding success rate stably high; **generalization eval** (greedy, without learning, over *all* `L·(L−1)` start/food pairs) shows a high success rate; mean steps approach the optimum (~2.67 = expected distance for random start/food on L=7).

## 7. Deliberately out of scope (YAGNI)

- No 2D, no long action chains, no value function/TD.
- No obstacles, no moving food.

## 8. Risks

- **Relational representation:** If a single layer does not learn it stably, a hidden layer (third area) would be the next step — record as a finding, do not build it in immediately.
- **Stability:** as in Phase B via lr-annealing; with more combinations, more episodes may be needed.
