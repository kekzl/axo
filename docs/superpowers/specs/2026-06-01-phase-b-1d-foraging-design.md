# Design: 1D foraging with delayed reward (Phase B)

**Date:** 2026-06-01
**Status:** Approved (design), ready for plan
**Predecessor:** Phase A (associative choice, R-STDP) validated (~99%). Phase B introduces **delayed reward** — the temporal credit-assignment problem in a small dose.

## 1. Goal

The agent learns to move toward a goal over several steps, where the **reward comes only at the goal**. Proves that R-STDP with eligibility traces can distribute a reward over a short action chain back onto the correct decisions. First position-dependent policy.

## 2. Task: 1D foraging

- **Track** of L=7 cells (0…6), **food fixed in the middle** (cell 3).
- Agent **starts randomly** on a cell ≠ 3 and **senses its position** (place-cell encoding: position p → active block p of the N input neurons; reuses `make_patterns(N, L)`).
- **2 actions:** 0 = left, 1 = right (2 motor neurons, WTA). Edges are clamped.
- Per step: perceive position (presentation window) → choose action → move.
- **Reward +1 only on reaching the food** (episode ends, new random start). **Timeout** after `2L` steps → reward −1.

**Delay:** The eligibility trace is reset at the **episode start** and accumulates over **all steps of the episode**; at the episode end `apply_reward(d)` writes it reward-gated into the weights. This way the reward is distributed over the chain. The correct policy is position-dependent: left of the middle → right, right of the middle → left.

## 3. Architecture — the same two-area brain

place-cell input (N=64) → motor area (A=2, WTA) → movement. R-STDP + global dopamine as in Phase A (`set_rstdp_mode`/`apply_reward`/`clear_eligibility`). Only the environment is new.

## 4. Components

| Module | Responsibility | New/reused |
|---|---|---|
| SNN core, R-STDP, `make_patterns`/`pattern_to_rates` | brain, learning, position encoder | ✅ reused |
| `track` (`track.h/.cpp`) | 1D environment: state + `track_step(action) → (pos, reward, done)`, edge clamp, food check | new (host, testable) |
| `main.cu` | `run_phaseB()`: episode loop + metric; CLI `--phase B` | extended |

## 5. Success criteria

- Code: compiles, `--phase B` runs in seconds, prints sliding **success rate** + **mean steps/episode**; `track` unit test green.
- Scientific (after tuning): success rate rises clearly above chance toward ~100%, **mean steps approach the optimum ≈ 2.0** (mean distance to the middle for a random start).

## 6. Deliberately out of scope (YAGNI)

- No 2D, no variable/random food position (fixed middle first).
- No value function/TD-learning (longer horizons = later uncharted territory).
- No step penalty other than the timeout malus.

## 7. Risks

- **Delayed reward is the crux:** `elig_decay` must match the episode length (too fast → early steps get no credit; too slow → unspecific). Balance learning rate/reward sign. Mitigation: very short horizons (max. distance 3), objective metric, fast iteration. For sluggish learning, a "reward on all episode eligibility" scheme (instead of only the last step) is already chosen — document it if that is not enough.
