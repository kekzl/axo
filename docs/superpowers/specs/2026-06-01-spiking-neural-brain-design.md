# Design: Neuromorphic, continually learning brain (SNN in C++/CUDA)

**Date:** 2026-06-01
**Status:** Approved (design), ready for implementation plan
**Project directory:** `/home/kekz/cllm`

## 1. Vision & framing

We are building a **neuromorphic simulator from scratch in C++/CUDA**: a spiking
neural network (SNN) with local synaptic plasticity (STDP) that learns from a
continuous input stream — **online, unsupervised, without backpropagation,
without labels, and without a separation of training and operation**. The network runs and learns
at the same time, analogous to how a cortex works.

This approach is a deliberate departure from the LLM / autoregressive paradigm. Learning
here happens *physically locally*: a synapse changes only depending on the
relative firing time of the two neurons it connects — no global loss,
no gradient over the whole network.

### Honest assessment of the end goal

The distant goal ("agentic / universally learning brain") is open research — there
is no proven map for getting there. This document does not promise that. It specifies
a **solid, proven foundation** that demonstrably learns on its own, and a
roadmap that pushes the boundary from there step by step toward acting and generality.
The near part (up to Phase 3) is reproducible and buildable on the available
hardware; the distant part (Phase 5+) is explicitly marked as research.

## 2. Architecture of the core

| Component | Decision | Rationale |
|---|---|---|
| Neuron model | Leaky Integrate-and-Fire (LIF) | Simple, GPU-friendly, biologically sufficient. Izhikevich optional later. |
| Topology | input layer (Poisson spike trains) → excitatory layer with plastic synapses + lateral inhibition (winner-take-all) | Proven Diehl & Cook (2015) architecture; lateral inhibition enforces specialization of the neurons. |
| Learning rule | trace-based STDP | Each neuron maintains a decaying trace of its spikes; synapse update only from pre/post traces → no storage of spike histories, ideal for GPU. Fully local & online. |
| Homeostasis | adaptive firing thresholds per neuron | Prevents neurons from going silent or dominating; without this the network does not learn stably. |
| Simulation type | clock-driven (fixed time step `dt`) | Considerably easier to implement correctly. Event-driven optimization only later. |

### Data flow (one time step)

1. **Input encoding:** sensory stimuli (e.g. pixel intensities) → Poisson spike trains.
2. **Current accumulation:** spikes of the previous layer × synapse weights → input current per neuron (matrix-vector kernel).
3. **Neuron update:** integrate membrane potential, let it decay, on threshold generate spike & reset.
4. **Lateral inhibition:** firing neurons suppress neighbors (WTA).
5. **Trace update:** pre/post traces decay, increase on spike.
6. **STDP update:** adjust synapse weights based on the traces (local).
7. **Homeostasis:** slowly readjust thresholds.

## 3. Tech stack & execution

- **Language:** C++23 core + CUDA kernels (`nvcc --std=c++23`, officially supported from CUDA 13.3 for host and device code). Neuron state, synapse matrix, STDP kernel, and inhibition fully implemented from scratch.
- **Build:** CMake + `nvcc`, fully inside a **Docker container**. Since NVIDIA has not yet released a finished `nvidia/cuda:13.3` image, the **13.3 toolkit is installed via apt into the `13.2.1-devel` image** (`cuda-nvcc-13-3`, `cuda-cudart-dev-13-3`, `libcurand-dev-13-3`). As **host compiler, g++-14 is required** — the Ubuntu 24.04 default gcc-13 does not carry C++23, otherwise nvcc silently falls back to C++17. No CUDA/compiler on the host (clean-host philosophy). **Verified in Phase 0:** `__cplusplus=202302` + kernel runnable on the RTX 5090.
- **GPU:** RTX 5090 (32 GB, `sm_120`) passed through into the container via the NVIDIA Container Toolkit.
- **Data output:** The C++ core writes spike and weight data as simple binary files.
- **Visualization:** A separate, small **Python container script** (matplotlib) produces spike rasters and receptive-field images. Strictly separated from the core.

### Module boundaries

- `neuron` — LIF state and update. Knows nothing about synapses.
- `synapse` — weight matrix + STDP update. Knows nothing about input semantics.
- `network` — wires up layers, drives the time-step loop.
- `encoder` — converts raw data into spike trains. Swappable (different "senses").
- `io` — dump of spikes/weights into binary files.
- `viz/` (Python) — reads dumps, produces images. No dependency on the core.

Each module is testable in isolation and connected via a narrow interface.

## 4. Phase roadmap

| Phase | Content | Result |
|---|---|---|
| **0 — Scaffold** | Docker + CUDA build, GPU sanity check, trivial kernel runs on the 5090. | Reproducible build/run environment. |
| **1 — Simulator core** | LIF neurons + static synapses in CUDA, Poisson input, spike raster. *No learning yet.* | Correct, visible network dynamics. |
| **2 — Plasticity** | trace-based STDP kernel + lateral inhibition + homeostasis. | Synapses change in a rule-based way. |
| **3 — First learning milestone** | Unsupervised learning of simple synthetic patterns → then MNIST. | Receptive fields visibly organize themselves. **Proof: the brain learns on its own.** |
| **4 — Continual test** | Feed classes one after another into the stream, measure retention. | Evidence: no catastrophic forgetting. |
| **5+ — Toward agentic (open research)** | Reward-modulated plasticity (R-STDP) + tiny environment in which the brain acts and learns from reward. Then scale up (multiple areas, neuromodulation, richer senses). | Bridge to the agentic vision. |

**Scope of this spec:** what is concretely specified out and built is **up to and including
Phase 3**. That is a self-contained, presentable result. Phases 4 and 5+
are sketched as a direction and get their own spec/plan cycles as needed.

## 5. Success criteria

- **Phase 1:** Spike raster shows plausible, stable firing dynamics under Poisson input (no dead silence, no saturation).
- **Phase 2:** Synapse weights change comprehensibly according to the STDP sign rule (causal pairs strengthened, anticausal weakened); firing rates stay in a target band thanks to homeostasis.
- **Phase 3:** Receptive-field images show learned patterns; the classification accuracy achievable via neuron-class assignment on MNIST is clearly above chance (target mark is fixed in the implementation plan, order of magnitude Diehl & Cook ~80–90% depending on network size).
- **Phase 4 (later cycle):** Retention measure shows that early-learned classes are preserved after learning new classes.

## 6. Deliberately excluded (YAGNI, for now)

- Backpropagation / surrogate-gradient training.
- Event-driven simulation (only after a correct clock-driven core).
- Multi-GPU / distributed training.
- Richer neuron models (Izhikevich, multi-compartment) before a working LIF.
- Agentic environment & R-STDP (Phase 5+, own cycle).

## 7. Risks & open points

- **Stability of the learning dynamics:** SNN+STDP is sensitive to hyperparameters (learning rates, decay constants, thresholds). Mitigation: stabilize on simple synthetic patterns first, before MNIST.
- **Blackwell toolchain:** `sm_120` + C++23 need CUDA 13.3 + g++-14 in the container. **Already empirically verified** (nvcc 13.3 via apt, `-ccbin g++-14 --std=c++23 -arch=sm_120` → `__cplusplus=202302`, kernel ran on the 5090). As soon as NVIDIA releases an official `nvidia/cuda:13.3` image, the Dockerfile can be simplified to build on it.
- **Correctness without a reference:** Hard to see whether the dynamics are "right". Mitigation: small unit tests per module + visualization from the start.
