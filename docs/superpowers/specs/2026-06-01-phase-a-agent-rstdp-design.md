# Design: Agent with reward-modulated plasticity (Phase A)

**Date:** 2026-06-01
**Status:** Approved (design), ready for plan
**Predecessor:** Phase C (self-organization) validated. The SNN core + the stabilized learning dynamics are reused.

## 1. Goal

Turn the perceiving brain into an **agent** that **acts and learns from reward what to do** — via reward-modulated STDP (R-STDP). First, controlled task with **immediate reward**: associative choice. Success objectively measurable (hit rate rises from chance to >90%).

This is the first agentic step and at the same time the transition to a **multi-area mini-brain** (sensory + motor + neuromodulation).

## 2. Task: Associative choice (immediate reward)

- **S=4 stimuli** (disjoint patterns as in Phase C, `make_patterns(N=64, 4)`).
- **A=4 actions** (4 motor neurons).
- Fixed correct mapping: stimulus i → correct action i.
- Per trial: present stimulus → agent chooses action (the most strongly firing motor neuron, winner-take-all) → **reward d = +1 if correct, −1 if wrong**.
- **Success:** sliding hit rate rises from ~25% (chance with 4 actions) to **>90%**.

## 3. Architecture — two areas + neuromodulation

```
  Stimulus → [Sensory area]  --R-STDP-->  [Motor area]  → Action
             (N=64 input spikes)          (A=4 action neurons, WTA)
                          ▲
                    Dopamine d(t)  ← reward from the environment
                  (global neuromodulator, gates the learning)
```

- **Sensory area:** input layer (Poisson-encoded stimulus) — reused.
- **Motor area:** A=4 LIF neurons with lateral inhibition (WTA → chosen action). This is the existing `Network` structure with `n_post = A`.
- **Dopamine d(t):** scalar global reward signal that gates the weight change.

## 4. The core: R-STDP with eligibility traces

Per plastic synapse (sensory→motor) a decaying **eligibility trace** `e`:

1. During presentation, STDP computes as before (`dw = a_plus·pre_trace − a_minus·post_trace`), but does **not write it into the weight**; instead it accumulates it into the trace: `e ← e·decay + dw`.
2. At trial end: read off action → determine reward `d`.
3. **Reward-gated update:** `w ← clip(w + lr·d·e, 0, w_max)`. On reward, the participating synapses are strengthened; on penalty, weakened.
4. Reset eligibility before each trial (immediate reward → fresh trace per trial). Normalize weights per trial (bounded).

**Exploration** arises from the Poisson noise + random initial weights.

## 5. Components

| Module | Responsibility | New/reused |
|---|---|---|
| SNN core, encoder, patterns | LIF/inhibition/normalization, stimulus→spikes | ✅ reused |
| `synapse` | + `rstdp_accumulate` (eligibility) + `reward_update` (reward-gated W-update) | extended |
| `network` | + eligibility buffer, `set_rstdp_mode`, `apply_reward`, `clear_eligibility`; `run_step` routes plasticity in R-STDP mode into the trace instead of the weight | extended |
| `main.cu` | `run_phaseA()`: trial loop + trivial environment (correct action = stimulus index) + hit-rate metric; CLI `--phase A` | extended |

The environment is trivial (stimulus index = correct action) and is kept inline in the driver (YAGNI: no separate module).

## 6. Success criteria

- Code: compiles, `--phase A` runs in seconds, prints the sliding hit rate over the trials; unit tests green (R-STDP kernel + network behavior).
- Scientific (after tuning): **sliding hit rate > 90%** over the last trials, clearly rising from ~25%.

## 7. Deliberately out of scope (YAGNI)

- No movement/delayed reward (that is the next stage: 1D foraging).
- No learned sensory pre-area (raw stimulus → motor first; later extension).
- No 2D grid, no value function/TD-learning (distal-reward problem — later uncharted territory).

## 8. Risks

- **R-STDP tuning:** learning rate `lr`, eligibility decay `decay`, threshold, inhibition, and reward sign must be balanced, otherwise the agent does not learn or runs away. Mitigation: controlled 4×4 task with immediate reward and objective hit rate, fast iteration — the same approach as Phase C.
- **Exploration:** If one motor neuron dominates everything early, too little is explored. Mitigation: normalization + Poisson noise; possibly a reward baseline.
