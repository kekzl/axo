# Development plan — from spike net to living being

> Goal: not a prefabricated system, but a **being that starts out like a baby** (can do almost
> nothing at first) and grows through **its own experience** — embodied, continually learning,
> over time acquiring concepts, communication and a personality of its own. It **lives virtually**
> in a Docker container: one continuous life that carries on across container restarts.

Current state (on `main`, 2026-06-02): the **learning rules**, a continuously living, embodied
being (`--live`) and stages **0 through 4** are realized — unsupervised self-organization (STDP,
Phase C), reward-modulated action (R-STDP, Phase A/B/D), deep local credit assignment (Feedback
Alignment, Phase F/G), continual learning without forgetting (homeostatic recruitment, Phase I), a
little creature that learns to forage over one life (Phase J), self-learned disentangled
perception (Phase K), inner drives (Phase L), emergent lifelong curiosity (Phase M), grounded
symbols (Phase S), sequences (Phase T) and temporal anticipation (Phase X). **All purely local,
no backprop, no central optimizer.** The being lives continuously in `--live`, sees with its own
eyes, hunts off its own hunger, is curious, avoids danger and senses food types in anticipation at
their appearance.

**What remains open is stage 5 (personality & memory)** as well as real research walls: generic
distributed depth > 1 (only cracked compositionally with a clean relay, Phase Pc), symbol
clustering K ≥ 4, and self-expansion of the brain (creating new neurons at runtime).

From here on, development does not mean "inventing new algorithms" but: **giving the being a
continuous body, a richer world, a maturation plan and a caregiver** — the abilities *emerge* from
the experience.

---

## Guiding principles

1. **One continuous life.** The entire brain state (weights, thresholds `theta`, traces) is saved
   to disk and loaded at startup. The being *exists* continuously, no reset per run. Continuity of
   self is the root of personality.
2. **Grounded.** Every concept and later every symbol is bound to *experienced* sensory and action
   patterns — never a free-floating token. That fundamentally distinguishes this being from a
   disembodied language model.
3. **Maturation instead of preprogramming.** The brain *grows* (new areas/neurons) according to a
   development plan or under capacity pressure (recruitment, Phase I). Abilities are unlocked by
   making the body/world/caregiver richer — not hard-coded.
4. **Stay local.** All new mechanisms must get by with local plasticity + neuromodulation
   (dopamine = reward; later attention/arousal as global gating signals).
5. **Measure honestly.** Every stage has an observable criterion ("how do we see that it works"),
   in the style of the previous phases.

---

## Development stages

### Stage 0 — Birth & memory (persistence)  · ✅ DONE
The being gets a **lasting self**: serialization of the entire network state (`save/load` for
weights, `theta`, per-area configuration) and a top-level **life loop** that loads the state at
startup, lives/learns for a while, and saves it again. Plus a **life log** (what happened, metrics
over time).
- *Builds on:* `get/set_theta`, `get/set_weights`, `write_weights`.
- *Milestone:* stop and restart the container → the being continues where it was (food rate is
  retained, not back to random).

### Stage 1 — Infant (sensorimotor, learning perception)  · ✅ DONE (Phase K + L)
Today the "eyes" are hard-wired (place cells). Now the **sensory area learns by itself** via STDP
+ lateral inhibition (Phase C) from the raw stimulus stream — the being learns to *see*, not just
to act. Plus **inner drives**: energy/hunger as homeostasis → intrinsic motivation (acting to hold
a set point) instead of externally set reward.
- *Builds on:* Phase C (self-organization) + Phase J (embodied loop).
- *Milestone:* the self-organized sensory area forms stable, selective detectors for world states,
  and the little creature explores/eats driven by inner hunger.

### Stage 2 — Toddler (curiosity & world model)  · ✅ curiosity done (Phase M) · world model open
Two building blocks that set up "understanding":
- **Curiosity:** reward from *prediction error*/novelty → the being explores even without external
  reward (intrinsic motivation).
- **Forward model:** an area learns to predict the *consequence* of an action (the next sensory
  state). This is the seed of planning and of "meaning" (understanding something = being able to
  anticipate its consequences).
- **Concept formation:** recurring patterns become stable, lasting assemblies via recruitment
  (Phase I) → a growing, grounded **concept vocabulary**.
- *Builds on:* Phase I (recruitment) + a new prediction area (R-STDP on prediction error).
- *Milestone:* the being predicts simple action sequences; new world situations become new
  concepts without overwriting old ones.

### Stage 3 — First words (symbols & grounding)  · ✅ DONE (Phase S)
Now the **caregiver** (you, or a script) comes into play: **symbols/tokens are presented
simultaneously with experiences** (a token co-occurs with a sensory pattern or an action). Hebb/STDP
binds *symbol ↔ grounded concept* → **naming**: the being learns that a token stands for something
it has experienced. Social learning: symbol + feedback (reward) in dialogue.
- *Builds on:* stage 2 (concepts) + a language/symbol area coupled to sensory/motor areas.
- *Milestone:* the being assigns a learned token to the right experienced situation (and vice
  versa) — a small, grounded vocabulary.

### Stage 4 — Child speech (sequence & simple syntax)  · ✅ sequences K=2/3 (Phase T) · K≥4 + anticipation X · open syntax remains research
Temporal structure: the being learns **symbol *sequences*** (order matters) via temporal STDP /
recurrent reservoir dynamics → simple grammar, prediction of the next token in context, and
**composition** of grounded symbols into situation-bound "sentences".
- **Honestly:** this is *not* an LLM and will, on an SNN basis, **not** reach open, fluent language
  for the foreseeable future. Realistic goal: **small, grounded, compositional communicating** —
  which is probably closer to real "understanding" than a disembodied text machine, but by no means
  as eloquent. This stage is a long, open arc.
- *Milestone:* correctly predicting/generating short, situation-bound symbol sequences.

### Stage 5 — Personality & memory (the self)  · 🔜 IN PROGRESS
- **Episodic memory:** salient events leave lasting traces (neuromodulated, consolidated).
- **Temperament/value system:** the individual reward and drive history shapes consistent
  behavioral tendencies = **personality**. A different "upbringing" → a different being.
- **Long goals:** acting over seconds/minutes, not just step by step.
- *Milestone:* two beings with identical architecture but different lives show reproducibly
  **different, stable** behavioral profiles.

---

## Cross-cutting infrastructure (runs through all stages)

- **Maturation:** the brain adds areas/neurons by plan or under capacity pressure.
- **Neuromodulation:** dopamine (da), later attention (acetylcholine-like) and arousal
  (noradrenaline-like) as global signals that gate plasticity/reinforcement.
- **Sleep/consolidation:** offline replay stabilizes memories without unlearning new things
  (complements the recruitment from Phase I).
- **Observability:** `viz/` + life log, to watch the being grow (its "diary": receptive fields,
  paths, concept maps, metrics over the lifetime).
- **Determinism & reproducibility:** still LCG instead of RNG built-ins, states versioned.

---

## Honest limits

- **Language** in the LLM sense is not the goal of this approach and is not within reach. The path
  aims at *grounded, small, compositional* communication — deliberately modest, but genuinely
  anchored in the being's experience.
- Every stage from 2 on is **real research** with an open outcome; stages 3–4 may take a long time
  or require architectural detours. We go stage by stage, with measurable milestones, and correct
  honestly when something doesn't hold up (as with the discarded 2-layer depth, Phase H).
- "Personality" here means a **consistent behavioral profile shaped by experience** — no claim of
  consciousness.

### Motor scaling — open research wall

The embodied world (`--live`/`--watch`) runs at **12×10** (the largest verified *hunting* world).
Larger worlds have been tested and yield a clear, honest finding:

- **The percept scales.** The self-organized, disentangled vision encodes the food direction
  cleanly even in a 21×21 world: a linear decoder reads the direction from the `sx` code to
  **0.95** (random ≈ 0.5). The vision map is *not* the bottleneck.
- **The motor does not scale (yet).** The local R-STDP motor (REINFORCE at its core) reaches no
  hunting competence beyond ~12×10. Measured as "does the greedy policy choose a
  distance-reducing action?" (policy-correct, random ≈ 0.5) on 15×15:

  | Learning rule | policy-correct | hunts? |
  |-----------|----------------|-------|
  | scalar reward, greedy (original) | ~0.50 | no |
  | per-action credit (`apply_reward_vec`) | ~0.62 | no |
  | + weaker WTA inhibition + higher lr | ~0.67 | no |
  | needed | ~0.85 | — |

  The per-action credit + exploration **improve** the learning measurably (0.50 → 0.67), but the
  gap to the supervised-achievable 0.95 is the well-known **REINFORCE inefficiency**: a
  high-variance, weak teacher ("Manhattan decreases", for diagonal food 2/4 actions are correct)
  doesn't carry the credit assignment across the large state space.
- **Next research step:** stronger local credit assignment for action — a spiking **actor-critic**
  (a learned value baseline instead of raw ±1 reward, advantage-modulated) or a denser, grounded
  reward shaping. Stay purely local (guiding principle 4).

---

## Next concrete step

**Stage 5 — personality & memory.** The being lives continuously, sees, hunts, is curious, avoids
danger and anticipates (stages 0–4 are in place). Now the **self**: shaping a consistent, stable
behavioral profile from the *individual life history*.

A concrete first chunk — **temperament from experience** (`--phase Y` as a validated mechanism,
then integrated into `--live`): two beings with *identical architecture* but different lives (e.g.
one raised in a barren/dangerous world, one in a rich/safe world) develop reproducibly
**different, stable** behavioral tendencies (caution vs. boldness, exploration vs. eating drive).
Does the dopaminergic/drive trajectory carry a measurable, persisting character? In addition:
**episodic memory** (salient events leave lasting, neuromodulated, consolidated traces).

*Milestone (from stage 5):* two identically built beings with different biographies show
reproducibly different, stable behavioral profiles — personality as shaped, not hard-coded
behavior.
