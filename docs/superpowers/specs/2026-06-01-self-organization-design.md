# Design: Self-organization on a synthetic spike stream (Phase C)

**Date:** 2026-06-01
**Status:** Approved (design), ready for plan
**Predecessor:** Phases 0–3 (SNN core) completed and verified. Phase C is the intermediate step before Phase A (agentic, R-STDP).

## 1. Goal & rationale

Prove that the spiking brain **forms structure on its own from a controlled stream** — neurons specialize on recurring input patterns — and remains **stable** in doing so (no mean collapse, no noise). No classification framing, no image benchmark, no acting.

The actual purpose is methodological: with MNIST it was not the task that was the problem, but the **learning dynamics** (all neurons collapsed to the mean, or to noise). Phase C is a **controlled test bed with known ground truth** (exactly K fixed patterns) and **iteration in seconds**, on which STDP rates, lateral inhibition, homeostasis, and weight normalization can be tuned cleanly. The parameters thus stabilized are carried over into Phase A.

## 2. Approach

- **Patterns (ground truth):** K fixed binary patterns over N input neurons. Specification: N=64, K=6. Each pattern activates a disjoint group of ~N/K neurons (clearly separable — if the brain does not separate this, the mechanism is broken; overlap is a later tightening).
- **Stream:** Repeatedly, one of the K patterns is chosen (deterministically pseudo-random) and presented Poisson-encoded (active neurons `on_hz`, inactive `off_hz`), followed by a short rest pause.
- **Network:** N=64 → M=12 output neurons. Reuse of the **unchanged** SNN core (LIF, STDP, lateral inhibition, homeostasis, normalization). Small enough for runs in seconds.
- **Learning:** STDP as in Phase 2/3, normalization per presentation.

## 3. What is measured (objective, not by eye)

After training, each of the K patterns is presented without learning and the spikes per output neuron are counted → **response matrix** `responses[M][K]`.

- **patterns_covered:** For each neuron, its "preferred pattern" is the argmax of its responses. `patterns_covered` = number of *distinct* patterns preferred by ≥1 neuron. **Goal: K/K (= 6/6).**
- **mean_selectivity:** Mean over neurons of `max(responses) / sum(responses)` (how sharply peaked the response is). **Goal: > 0.5** (clearly above the unselective value 1/K ≈ 0.17).
- **Stability:** firing rates in a band (homeostasis acts), weights converge.

These metrics are the success criterion and the tuning compass.

## 4. Components

| Module | Responsibility | New/reused |
|---|---|---|
| `patterns` (`patterns.h/.cpp`) | generate K fixed patterns, pattern→input rates | new (host) |
| `selectivity` (`selectivity.h/.cpp`) | response matrix → `patterns_covered` + `mean_selectivity` (pure, testable function) | new (host) |
| `main.cu` | `run_phaseC()`: training + analysis + report; CLI `--phase C` | extended |
| SNN core (`neuron/encoder/synapse/network`) | unchanged | reused |
| `viz/plot_selectivity.py` (optional) | heatmap of the response matrix | new |

## 5. Success criteria

- Code: compiles, `--phase C` runs in **seconds**, outputs response matrix + `patterns_covered`/`mean_selectivity`; unit tests green.
- Scientific (after tuning): **patterns_covered = 6/6** and **mean_selectivity > 0.5** on the disjoint pattern set. Firing rates stable.

## 6. Deliberately out of scope (YAGNI)

- No acting, no reward, no R-STDP (that is Phase A).
- No MNIST, no image processing.
- No overlapping/noisy patterns in the first step (later tightening).

## 7. Risks

- **Learning-dynamics tuning:** Selectivity arises only with the right balance of inhibition, homeostasis, normalization, and STDP rates. Mitigation: that is exactly what Phase C is for — fast iteration with an objective metric on known ground truth.
