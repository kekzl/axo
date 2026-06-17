# Neuromorphic Continually Learning Brain — Implementation Plan (Phase 0–3)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A spiking neural network (SNN) from scratch in C++23/CUDA, running on an RTX 5090 and learning MNIST digits unsupervised via local STDP — until receptive fields visibly self-organize.

**Architecture:** Clock-driven simulator. Per time step: Poisson encoding of the input → synaptic current (dense matvec over binary spikes) → lateral inhibition → LIF neuron update with adaptive threshold (homeostasis) → trace update → STDP weight update. Everything on the GPU; only spike/weight dumps go to a Python visualizer as binary files.

**Tech Stack:** C++23, CUDA 13.3 (`nvcc --std=c++23`, `sm_120`), cuRAND, CMake + CTest, Docker (`nvidia/cuda:13.3.*-devel`) via Compose with GPU passthrough, Python+matplotlib (separate container) for visualization. Tests: dependency-free header macros (`tests/check.h`), registered via CTest.

**Conventions:** Units — time in ms, rates in Hz. Membrane potential dimensionless (`v_rest=0`). The weight matrix `W` is row-major `[n_post][n_pre]`, index `j*n_pre + i`. Spikes are `unsigned char` (0/1). All kernel launches use `blockDim=256`.

---

## File structure

```
cllm/
├── docker/Dockerfile                # CUDA 13.3 devel + cmake + python-viz tools
├── docker-compose.yml               # services: build (GPU), viz
├── CMakeLists.txt                   # top-level, C++23/CUDA, CTest
├── src/
│   ├── config.cuh                   # LifParams, StdpParams, NetParams, constants
│   ├── cuda_check.cuh               # CUDA_CHECK error macro
│   ├── neuron.cuh / neuron.cu       # LIF update kernel
│   ├── encoder.cuh / encoder.cu     # Poisson rate encoding (cuRAND)
│   ├── synapse.cuh / synapse.cu     # current matvec, trace update, STDP, inhibition
│   ├── network.cuh / network.cu     # device arrays, one time step, wiring
│   ├── mnist.h / mnist.cpp          # MNIST IDX loader (host)
│   ├── io.h / io.cpp                # binary dump of spikes/weights
│   └── main.cu                      # experiment driver (CLI: phase selectable)
├── tests/
│   ├── check.h                      # CHECK/CHECK_NEAR/REPORT macros
│   ├── test_neuron.cu
│   ├── test_encoder.cu
│   ├── test_synapse.cu
│   └── test_network.cu
├── viz/
│   ├── requirements.txt
│   ├── plot_raster.py
│   └── plot_receptive_fields.py
└── data/                            # MNIST .idx files (gitignored)
```

---

# PHASE 0 — Scaffold

### Task 0.1: Repo base scaffold & .gitignore

**Files:**
- Create: `.gitignore`
- Create: `README.md`

- [ ] **Step 1: Write .gitignore**

```gitignore
/build/
/data/
*.bin
__pycache__/
.venv/
viz/out/
```

- [ ] **Step 2: Write README.md**

```markdown
# cllm — Neuromorphic Continually Learning Brain

SNN in C++23/CUDA, learns unsupervised via STDP. Runs on RTX 5090 (sm_120, CUDA 13.3).

## Build & Test (in the container)
    docker compose run --rm build bash -c "cmake -S . -B build && cmake --build build -j && ctest --test-dir build --output-on-failure"

## Run the experiment
    docker compose run --rm build ./build/cllm --phase 1

## Visualize
    docker compose run --rm viz python viz/plot_raster.py
```

- [ ] **Step 3: Commit**

```bash
git add .gitignore README.md
git commit -m "chore: repo scaffold"
```

---

### Task 0.2: Docker environment

**Files:**
- Create: `docker/Dockerfile`
- Create: `docker-compose.yml`

- [ ] **Step 1: Write the Dockerfile**

```dockerfile
# As of Phase 0, NVIDIA has no ready-made 13.3 image; therefore use 13.2.1-devel as
# the base (it brings the CUDA apt repo with it) and install the 13.3 toolkit via apt.
# g++-14 is mandatory: the Ubuntu 24.04 default gcc-13 does not support C++23, and
# nvcc otherwise silently falls back to C++17. This recipe is verified on the RTX 5090
# (__cplusplus=202302, kernel ran).
FROM nvidia/cuda:13.2.1-devel-ubuntu24.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    cuda-nvcc-13-3 cuda-cudart-dev-13-3 libcurand-dev-13-3 \
    g++-14 cmake ninja-build ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Verified toolchain as default — CMake reads CUDACXX/CUDAHOSTCXX/CXX/CC automatically.
# g++-14 also for pure .cpp files, so that the host and device-host compilers are identical.
ENV PATH=/usr/local/cuda-13.3/bin:${PATH}
ENV CUDACXX=/usr/local/cuda-13.3/bin/nvcc
ENV CUDAHOSTCXX=g++-14
ENV CXX=g++-14
ENV CC=gcc-14

WORKDIR /workspace
```

- [ ] **Step 2: Write docker-compose.yml**

```yaml
services:
  build:
    build:
      context: .
      dockerfile: docker/Dockerfile
    volumes:
      - .:/workspace
    working_dir: /workspace
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]

  viz:
    image: python:3.12-slim
    volumes:
      - .:/workspace
    working_dir: /workspace
    command: bash -c "pip install -q -r viz/requirements.txt && bash"
```

- [ ] **Step 3: Test the image build**

Run: `docker compose build build`
Expected: image builds through without errors.

- [ ] **Step 4: Is the GPU visible in the container?**

Run: `docker compose run --rm build nvidia-smi`
Expected: the RTX 5090 is listed. (If not: check the NVIDIA Container Toolkit on the host — that is a host prerequisite, not a code problem.)

- [ ] **Step 5: Commit**

```bash
git add docker/Dockerfile docker-compose.yml
git commit -m "chore: docker cuda 13.3 build + viz services"
```

---

### Task 0.3: CMake + C++23/CUDA toolchain smoke test

**Files:**
- Create: `CMakeLists.txt`
- Create: `src/cuda_check.cuh`
- Create: `src/main.cu` (preliminary smoke test)

- [ ] **Step 1: Write cuda_check.cuh**

```cpp
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess) {                                           \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,\
                         cudaGetErrorString(err__));                          \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)
```

- [ ] **Step 2: Write the preliminary main.cu (trivial kernel)**

```cpp
#include <cstdio>
#include "cuda_check.cuh"

__global__ void hello_kernel(int* out) { out[threadIdx.x] = threadIdx.x * threadIdx.x; }

int main() {
    constexpr int N = 8;
    int* d_out;
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(int)));
    hello_kernel<<<1, N>>>(d_out);
    CUDA_CHECK(cudaDeviceSynchronize());
    int h_out[N];
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_out));
    std::printf("kernel ok: %d %d %d ... %d\n", h_out[0], h_out[1], h_out[2], h_out[7]);
    return 0;
}
```

- [ ] **Step 3: Write CMakeLists.txt**

```cmake
cmake_minimum_required(VERSION 3.28)
project(cllm LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 23)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 120)   # Blackwell sm_120 (RTX 5090)

enable_testing()

# Core library (populated starting in Phase 1)
add_library(cllm_core)
target_sources(cllm_core PRIVATE src/main_stub.cu)   # replaced in Phase 1
target_include_directories(cllm_core PUBLIC src)

add_executable(cllm src/main.cu)
target_link_libraries(cllm PRIVATE cllm_core)
find_library(CURAND_LIB curand HINTS ${CUDAToolkit_LIBRARY_DIR})
```

> Note: In Phase 0, `cllm_core` still exists without real sources. Create an empty `src/main_stub.cu` with just `// placeholder` so the library builds; it is replaced by real sources in Task 1.1.

- [ ] **Step 4: Create an empty main_stub.cu**

```cpp
// placeholder, replaced in Phase 1
```

- [ ] **Step 5: Build & smoke test**

Run: `docker compose run --rm build bash -c "cmake -S . -B build -G Ninja && cmake --build build -j && ./build/cllm"`
Expected: output `kernel ok: 0 1 4 ... 49`

- [ ] **Step 6: Commit**

```bash
git add CMakeLists.txt src/cuda_check.cuh src/main.cu src/main_stub.cu
git commit -m "build: cmake c++23/cuda toolchain + kernel smoke test"
```

---

# PHASE 1 — Simulator core (LIF + static synapses, no learning)

### Task 1.1: Config types & test harness

**Files:**
- Create: `src/config.cuh`
- Create: `tests/check.h`
- Modify: `CMakeLists.txt`

- [ ] **Step 1: Write config.cuh**

```cpp
#pragma once

struct LifParams {
    float v_rest    = 0.0f;
    float v_reset   = 0.0f;
    float v_thresh  = 1.0f;    // base threshold
    float tau_m     = 20.0f;   // ms, membrane time constant
    float dt        = 1.0f;    // ms, time step
    float theta_plus = 0.0f;   // homeostasis increment (Phase 1: 0)
    float tau_theta = 1.0e4f;  // ms, threshold decay
};

struct StdpParams {
    float a_plus    = 0.0f;    // potentiation learning rate (Phase 1: 0)
    float a_minus   = 0.0f;    // depression learning rate (Phase 1: 0)
    float tau_pre   = 20.0f;   // ms
    float tau_post  = 20.0f;   // ms
    float w_max     = 1.0f;
};

struct NetParams {
    int   n_pre   = 0;
    int   n_post  = 0;
    float w_inh   = 0.0f;      // lateral inhibition (Phase 1: 0)
    LifParams  lif{};
    StdpParams stdp{};
};

constexpr int BLOCK = 256;
inline int grid(int n) { return (n + BLOCK - 1) / BLOCK; }
```

- [ ] **Step 2: Write tests/check.h**

```cpp
#pragma once
#include <cstdio>
#include <cmath>

static int g_failures = 0;

#define CHECK(cond)                                                       \
    do { if (!(cond)) { std::printf("FAIL %s:%d: %s\n", __FILE__,         \
        __LINE__, #cond); ++g_failures; } } while (0)

#define CHECK_NEAR(a, b, eps)                                             \
    do { double da__=(a), db__=(b), de__=(eps);                           \
        if (std::fabs(da__-db__) > de__) { std::printf(                   \
        "FAIL %s:%d: |%g - %g| > %g\n", __FILE__, __LINE__, da__, db__,   \
        de__); ++g_failures; } } while (0)

#define REPORT()                                                          \
    do { if (g_failures) { std::printf("%d failure(s)\n", g_failures);    \
        return 1; } std::printf("OK\n"); return 0; } while (0)
```

- [ ] **Step 3: Extend CMakeLists.txt with the test helpers**

Replace the block starting at `add_library(cllm_core)` with:

```cmake
add_library(cllm_core)
target_sources(cllm_core PRIVATE
    src/neuron.cu
    src/encoder.cu
    src/synapse.cu
    src/network.cu
    src/io.cpp
    src/mnist.cpp
)
target_include_directories(cllm_core PUBLIC src)
target_link_libraries(cllm_core PUBLIC ${CURAND_LIB})
find_library(CURAND_LIB curand HINTS ${CUDAToolkit_LIBRARY_DIR})

add_executable(cllm src/main.cu)
target_link_libraries(cllm PRIVATE cllm_core)

# Tests
foreach(t test_neuron test_encoder test_synapse test_network)
    add_executable(${t} tests/${t}.cu)
    target_link_libraries(${t} PRIVATE cllm_core)
    target_include_directories(${t} PRIVATE tests src)
    add_test(NAME ${t} COMMAND ${t})
endforeach()
```

> `find_library(CURAND_LIB ...)` must come BEFORE `target_link_libraries(cllm_core ... ${CURAND_LIB})` — move the `find_library` line up accordingly. Delete the old `src/main_stub.cu` line and the file.

- [ ] **Step 4: Delete main_stub.cu**

```bash
git rm src/main_stub.cu
```

- [ ] **Step 5: Commit** (does not build yet — sources follow in the next tasks)

```bash
git add src/config.cuh tests/check.h CMakeLists.txt
git commit -m "feat: config types + test harness + cmake test wiring"
```

---

### Task 1.2: LIF neuron — leaky integration

**Files:**
- Create: `src/neuron.cuh`, `src/neuron.cu`
- Test: `tests/test_neuron.cu`

- [ ] **Step 1: Write a failing test (integration without a spike)**

`tests/test_neuron.cu`:

```cpp
#include "check.h"
#include "neuron.cuh"
#include "config.cuh"
#include "cuda_check.cuh"
#include <vector>

int main() {
    LifParams p;            // v_rest=0, v_thresh=1, tau_m=20, dt=1
    const int n = 1;
    float h_v = 0.0f, h_theta = 0.0f, h_I = 0.5f;
    unsigned char h_s = 0;

    float *d_v, *d_theta, *d_I; unsigned char *d_s;
    CUDA_CHECK(cudaMalloc(&d_v, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_theta, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_I, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_s, sizeof(unsigned char)));
    CUDA_CHECK(cudaMemcpy(d_v, &h_v, sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_theta, &h_theta, sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_I, &h_I, sizeof(float), cudaMemcpyHostToDevice));

    lif_update(d_v, d_theta, d_I, d_s, n, p);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(&h_v, d_v, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_s, d_s, sizeof(unsigned char), cudaMemcpyDeviceToHost));

    // v += (dt/tau_m)*(-(v - v_rest) + I) = 0 + (1/20)*(-0 + 0.5) = 0.025
    CHECK_NEAR(h_v, 0.025, 1e-5);
    CHECK(h_s == 0);
    REPORT();
}
```

- [ ] **Step 2: Test builds/runs → fails (no neuron.cuh)**

Run: `docker compose run --rm build bash -c "cmake -S . -B build -G Ninja && cmake --build build --target test_neuron"`
Expected: compile error (`neuron.cuh` missing).

- [ ] **Step 3: Write neuron.cuh + neuron.cu**

`src/neuron.cuh`:

```cpp
#pragma once
#include "config.cuh"

// One LIF time step for n neurons. Writes spikes (0/1) to `spikes`.
void lif_update(float* v, float* theta, const float* I,
                unsigned char* spikes, int n, LifParams p);
```

`src/neuron.cu`:

```cpp
#include "neuron.cuh"
#include "cuda_check.cuh"
#include <cmath>

__global__ void lif_kernel(float* v, float* theta, const float* I,
                           unsigned char* spikes, int n, LifParams p) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    v[i] += (p.dt / p.tau_m) * (-(v[i] - p.v_rest) + I[i]);

    unsigned char s = 0;
    if (v[i] >= p.v_thresh + theta[i]) {
        s = 1;
        v[i] = p.v_reset;
        theta[i] += p.theta_plus;
    }
    theta[i] *= expf(-p.dt / p.tau_theta);
    spikes[i] = s;
}

void lif_update(float* v, float* theta, const float* I,
                unsigned char* spikes, int n, LifParams p) {
    lif_kernel<<<grid(n), BLOCK>>>(v, theta, I, spikes, n, p);
    CUDA_CHECK(cudaGetLastError());
}
```

- [ ] **Step 4: Test green**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_neuron && ./build/test_neuron"`
Expected: `OK`

- [ ] **Step 5: Commit**

```bash
git add src/neuron.cuh src/neuron.cu tests/test_neuron.cu
git commit -m "feat: LIF neuron leaky integration kernel"
```

---

### Task 1.3: LIF neuron — threshold, spike & reset

**Files:**
- Modify: `tests/test_neuron.cu`

- [ ] **Step 1: Add a second test case (spike & reset)**

Insert into `tests/test_neuron.cu` BEFORE `REPORT();`:

```cpp
    // Spike case: v just below threshold, large current -> fires, reset to v_reset
    {
        float v2 = 0.99f, th2 = 0.0f, I2 = 1.0f; unsigned char s2 = 0;
        float *dv, *dth, *dI; unsigned char *ds;
        CUDA_CHECK(cudaMalloc(&dv, 4)); CUDA_CHECK(cudaMalloc(&dth, 4));
        CUDA_CHECK(cudaMalloc(&dI, 4)); CUDA_CHECK(cudaMalloc(&ds, 1));
        CUDA_CHECK(cudaMemcpy(dv, &v2, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dth, &th2, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dI, &I2, 4, cudaMemcpyHostToDevice));
        LifParams p2;
        lif_update(dv, dth, dI, ds, 1, p2);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&v2, dv, 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&s2, ds, 1, cudaMemcpyDeviceToHost));
        // v = 0.99 + (1/20)*(-0.99 + 1.0) = 0.99 + 0.0005 = 0.9905 < 1.0 -> no spike
        CHECK(s2 == 0);
        // now force it with v just above the threshold
        v2 = 1.5f; CUDA_CHECK(cudaMemcpy(dv, &v2, 4, cudaMemcpyHostToDevice));
        lif_update(dv, dth, dI, ds, 1, p2);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&v2, dv, 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&s2, ds, 1, cudaMemcpyDeviceToHost));
        CHECK(s2 == 1);
        CHECK_NEAR(v2, p2.v_reset, 1e-6);  // reset
    }
```

- [ ] **Step 2: Run the test (should be green right away — the kernel already handles this)**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_neuron && ./build/test_neuron"`
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add tests/test_neuron.cu
git commit -m "test: LIF threshold spike + reset behaviour"
```

---

### Task 1.4: Poisson encoder

**Files:**
- Create: `src/encoder.cuh`, `src/encoder.cu`
- Test: `tests/test_encoder.cu`

- [ ] **Step 1: Write a failing test (statistical rate)**

`tests/test_encoder.cu`:

```cpp
#include "check.h"
#include "encoder.cuh"
#include "config.cuh"
#include "cuda_check.cuh"
#include <vector>

int main() {
    const int n = 1000;
    const float dt = 1.0f;          // ms
    const float rate_hz = 100.0f;   // expected p = 100*1/1000 = 0.1 per step
    std::vector<float> rates(n, rate_hz);

    float* d_rates; unsigned char* d_spk;
    CUDA_CHECK(cudaMalloc(&d_rates, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_spk, n));
    CUDA_CHECK(cudaMemcpy(d_rates, rates.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    long total = 0;
    const int steps = 200;
    std::vector<unsigned char> h_spk(n);
    for (int t = 0; t < steps; ++t) {
        poisson_encode(d_rates, d_spk, n, dt, /*seed=*/1234ULL, /*step=*/t);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_spk.data(), d_spk, n, cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; ++i) total += h_spk[i];
    }
    double observed_p = double(total) / (double(n) * steps);
    // expectation 0.1; generous tolerance
    CHECK_NEAR(observed_p, 0.1, 0.02);
    REPORT();
}
```

- [ ] **Step 2: Test fails (no encoder.cuh)**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_encoder"`
Expected: compile error.

- [ ] **Step 3: Write encoder.cuh + encoder.cu**

`src/encoder.cuh`:

```cpp
#pragma once

// Poisson rate encoding: for each neuron, emits a spike with probability
// rate_hz * dt_ms / 1000. `seed` fixed per run, `step` = time step.
void poisson_encode(const float* rates_hz, unsigned char* spikes, int n,
                    float dt_ms, unsigned long long seed, unsigned long long step);
```

`src/encoder.cu`:

```cpp
#include "encoder.cuh"
#include "config.cuh"
#include "cuda_check.cuh"
#include <curand_kernel.h>

__global__ void poisson_kernel(const float* rates, unsigned char* spikes, int n,
                               float dt, unsigned long long seed,
                               unsigned long long step) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    curandStatePhilox4_32_10_t st;
    curand_init(seed, i, step, &st);
    float u = curand_uniform(&st);          // (0,1]
    float p = rates[i] * dt * 1.0e-3f;       // Hz * ms / 1000
    spikes[i] = (u < p) ? 1 : 0;
}

void poisson_encode(const float* rates_hz, unsigned char* spikes, int n,
                    float dt_ms, unsigned long long seed, unsigned long long step) {
    poisson_kernel<<<grid(n), BLOCK>>>(rates_hz, spikes, n, dt_ms, seed, step);
    CUDA_CHECK(cudaGetLastError());
}
```

- [ ] **Step 4: Test green**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_encoder && ./build/test_encoder"`
Expected: `OK`

- [ ] **Step 5: Commit**

```bash
git add src/encoder.cuh src/encoder.cu tests/test_encoder.cu
git commit -m "feat: poisson rate encoder (curand)"
```

---

### Task 1.5: Synaptic current (dense matvec over binary spikes)

**Files:**
- Create: `src/synapse.cuh`, `src/synapse.cu`
- Test: `tests/test_synapse.cu`

- [ ] **Step 1: Write a failing test**

`tests/test_synapse.cu`:

```cpp
#include "check.h"
#include "synapse.cuh"
#include "config.cuh"
#include "cuda_check.cuh"
#include <vector>

int main() {
    // 2 post, 3 pre. W row-major [post][pre].
    const int n_post = 2, n_pre = 3;
    std::vector<float> W = { 0.5f, 1.0f, 0.0f,    // post0
                             0.0f, 0.0f, 2.0f };  // post1
    std::vector<unsigned char> pre = {1, 0, 1};   // pre0, pre2 fire
    std::vector<float> I(n_post, -1.0f);

    float *dW, *dI; unsigned char *dpre;
    CUDA_CHECK(cudaMalloc(&dW, W.size()*4));
    CUDA_CHECK(cudaMalloc(&dpre, n_pre));
    CUDA_CHECK(cudaMalloc(&dI, n_post*4));
    CUDA_CHECK(cudaMemcpy(dW, W.data(), W.size()*4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dpre, pre.data(), n_pre, cudaMemcpyHostToDevice));

    synapse_current(dW, dpre, dI, n_post, n_pre);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(I.data(), dI, n_post*4, cudaMemcpyDeviceToHost));

    CHECK_NEAR(I[0], 0.5, 1e-6);  // 0.5*1 + 1.0*0 + 0.0*1
    CHECK_NEAR(I[1], 2.0, 1e-6);  // 0 + 0 + 2.0*1
    REPORT();
}
```

- [ ] **Step 2: Test fails**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_synapse"`
Expected: compile error (`synapse.cuh` missing).

- [ ] **Step 3: Write synapse.cuh + synapse.cu (for now only the current kernel)**

`src/synapse.cuh`:

```cpp
#pragma once
#include "config.cuh"

// I_post[j] = sum_i W[j*n_pre + i] * pre_spikes[i]
void synapse_current(const float* W, const unsigned char* pre_spikes,
                     float* I_post, int n_post, int n_pre);

// Lateral inhibition: subtracts w_inh * (number of other firing post-neurons) from I_post.
void lateral_inhibition(float* I_post, const unsigned char* post_spikes,
                        int n_post, float w_inh);

// Trace update: trace = trace*decay + spike. decay = exp(-dt/tau).
void trace_update(float* trace, const unsigned char* spikes, int n, float decay);

// STDP: dw = a_plus*pre_trace (on post-spike) - a_minus*post_trace (on pre-spike),
// W clipped to [0, w_max].
void stdp_update(float* W, const unsigned char* pre_spikes,
                 const unsigned char* post_spikes, const float* pre_trace,
                 const float* post_trace, int n_post, int n_pre, StdpParams p);
```

`src/synapse.cu` (initially only `synapse_current`; the rest follows in Phase 2 — enter stubs here so the library links):

```cpp
#include "synapse.cuh"
#include "cuda_check.cuh"
#include <cmath>

__global__ void current_kernel(const float* W, const unsigned char* pre,
                               float* I_post, int n_post, int n_pre) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_post) return;
    float acc = 0.0f;
    const float* row = W + (size_t)j * n_pre;
    for (int i = 0; i < n_pre; ++i) acc += row[i] * pre[i];
    I_post[j] = acc;
}

void synapse_current(const float* W, const unsigned char* pre_spikes,
                     float* I_post, int n_post, int n_pre) {
    current_kernel<<<grid(n_post), BLOCK>>>(W, pre_spikes, I_post, n_post, n_pre);
    CUDA_CHECK(cudaGetLastError());
}

// --- Phase 2 stubs (real implementation in Task 2.x) ---
void lateral_inhibition(float*, const unsigned char*, int, float) {}
void trace_update(float*, const unsigned char*, int, float) {}
void stdp_update(float*, const unsigned char*, const unsigned char*,
                 const float*, const float*, int, int, StdpParams) {}
```

- [ ] **Step 4: Test green**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_synapse && ./build/test_synapse"`
Expected: `OK`

- [ ] **Step 5: Commit**

```bash
git add src/synapse.cuh src/synapse.cu tests/test_synapse.cu
git commit -m "feat: synaptic current matvec (+ phase-2 stubs)"
```

---

### Task 1.6: IO — binary dump

**Files:**
- Create: `src/io.h`, `src/io.cpp`

- [ ] **Step 1: Write io.h**

```cpp
#pragma once
#include <string>
#include <vector>
#include <cstdint>

// Appends a spike frame (n unsigned char) to a file.
void append_spikes(const std::string& path, const std::vector<unsigned char>& spikes);

// Writes a weight matrix as float32 [n_post*n_pre] + 2 int32 header values (n_post,n_pre).
void write_weights(const std::string& path, const std::vector<float>& W,
                   int n_post, int n_pre);
```

- [ ] **Step 2: Write io.cpp**

```cpp
#include "io.h"
#include <fstream>

void append_spikes(const std::string& path, const std::vector<unsigned char>& spikes) {
    std::ofstream f(path, std::ios::binary | std::ios::app);
    f.write(reinterpret_cast<const char*>(spikes.data()), spikes.size());
}

void write_weights(const std::string& path, const std::vector<float>& W,
                   int n_post, int n_pre) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    int32_t hdr[2] = { n_post, n_pre };
    f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    f.write(reinterpret_cast<const char*>(W.data()), W.size() * sizeof(float));
}
```

- [ ] **Step 3: Check the build (library)**

Run: `docker compose run --rm build bash -c "cmake --build build --target cllm_core"`
Expected: builds without errors.

- [ ] **Step 4: Commit**

```bash
git add src/io.h src/io.cpp
git commit -m "feat: binary spike/weight dump io"
```

---

### Task 1.7: Network — device arrays & one time step

**Files:**
- Create: `src/network.cuh`, `src/network.cu`
- Test: `tests/test_network.cu`

- [ ] **Step 1: Write a failing test (spike propagates pre→post)**

`tests/test_network.cu`:

```cpp
#include "check.h"
#include "network.cuh"
#include "config.cuh"
#include <vector>

int main() {
    // 2 pre, 1 post. Strong weight -> a single pre-spike drives post over threshold.
    NetParams np; np.n_pre = 2; np.n_post = 1;
    np.lif.v_thresh = 0.05f;   // low threshold so that one step suffices
    Network net(np);
    std::vector<float> W = { 2.0f, 2.0f };
    net.set_weights(W);

    std::vector<unsigned char> pre = {1, 0};
    net.step_with_pre_spikes(pre, /*learn=*/false);

    auto post = net.post_spikes();
    // I_post = 2.0; v += (1/20)*(-0+2.0)=0.1 >= 0.05 -> spike
    CHECK(post.size() == 1);
    CHECK(post[0] == 1);
    REPORT();
}
```

- [ ] **Step 2: Test fails (no network.cuh)**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_network"`
Expected: compile error.

- [ ] **Step 3: Write network.cuh**

```cpp
#pragma once
#include "config.cuh"
#include <vector>

// Owns all device arrays of a two-layer network (pre -> post)
// and drives the time-step loop. Learning (STDP) is active starting in Phase 2.
class Network {
public:
    explicit Network(NetParams params);
    ~Network();
    Network(const Network&) = delete;
    Network& operator=(const Network&) = delete;

    void set_weights(const std::vector<float>& W);     // size n_post*n_pre
    std::vector<float> get_weights() const;

    // Drives one time step with externally given pre-spikes.
    void step_with_pre_spikes(const std::vector<unsigned char>& pre, bool learn);

    // Drives one time step, with pre-spikes generated internally via Poisson from `rates_hz`.
    void step_with_rates(const std::vector<float>& rates_hz, bool learn);

    std::vector<unsigned char> post_spikes() const;     // last step

private:
    void run_step(bool learn);

    NetParams p_;
    unsigned long long step_ = 0;
    unsigned long long seed_ = 0xC11Eull;

    // Device
    float* d_W_ = nullptr;
    float* d_v_ = nullptr;
    float* d_theta_ = nullptr;
    float* d_I_ = nullptr;
    float* d_pre_trace_ = nullptr;
    float* d_post_trace_ = nullptr;
    float* d_rates_ = nullptr;
    unsigned char* d_pre_ = nullptr;
    unsigned char* d_post_ = nullptr;
};
```

- [ ] **Step 4: Write network.cu**

```cpp
#include "network.cuh"
#include "neuron.cuh"
#include "encoder.cuh"
#include "synapse.cuh"
#include "cuda_check.cuh"
#include <cmath>

Network::Network(NetParams params) : p_(params) {
    const int npre = p_.n_pre, npost = p_.n_post;
    CUDA_CHECK(cudaMalloc(&d_W_, (size_t)npost * npre * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v_, npost * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_theta_, npost * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_I_, npost * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_post_trace_, npost * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pre_trace_, npre * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rates_, npre * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pre_, npre));
    CUDA_CHECK(cudaMalloc(&d_post_, npost));
    CUDA_CHECK(cudaMemset(d_v_, 0, npost * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_theta_, 0, npost * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_post_trace_, 0, npost * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_pre_trace_, 0, npre * sizeof(float)));
}

Network::~Network() {
    cudaFree(d_W_); cudaFree(d_v_); cudaFree(d_theta_); cudaFree(d_I_);
    cudaFree(d_post_trace_); cudaFree(d_pre_trace_); cudaFree(d_rates_);
    cudaFree(d_pre_); cudaFree(d_post_);
}

void Network::set_weights(const std::vector<float>& W) {
    CUDA_CHECK(cudaMemcpy(d_W_, W.data(), W.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
}

std::vector<float> Network::get_weights() const {
    std::vector<float> W((size_t)p_.n_post * p_.n_pre);
    CUDA_CHECK(cudaMemcpy(W.data(), d_W_, W.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    return W;
}

std::vector<unsigned char> Network::post_spikes() const {
    std::vector<unsigned char> s(p_.n_post);
    CUDA_CHECK(cudaMemcpy(s.data(), d_post_, p_.n_post, cudaMemcpyDeviceToHost));
    return s;
}

void Network::run_step(bool learn) {
    // 1) current from pre-spikes
    synapse_current(d_W_, d_pre_, d_I_, p_.n_post, p_.n_pre);
    // 2) lateral inhibition based on previous post-spikes (active in Phase 2 via w_inh)
    lateral_inhibition(d_I_, d_post_, p_.n_post, p_.w_inh);
    // 3) neuron update -> new post-spikes
    lif_update(d_v_, d_theta_, d_I_, d_post_, p_.n_post, p_.lif);
    // 4) update traces
    trace_update(d_pre_trace_, d_pre_, p_.n_pre, expf(-p_.lif.dt / p_.stdp.tau_pre));
    trace_update(d_post_trace_, d_post_, p_.n_post, expf(-p_.lif.dt / p_.stdp.tau_post));
    // 5) STDP (only if learn)
    if (learn) {
        stdp_update(d_W_, d_pre_, d_post_, d_pre_trace_, d_post_trace_,
                    p_.n_post, p_.n_pre, p_.stdp);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    ++step_;
}

void Network::step_with_pre_spikes(const std::vector<unsigned char>& pre, bool learn) {
    CUDA_CHECK(cudaMemcpy(d_pre_, pre.data(), p_.n_pre, cudaMemcpyHostToDevice));
    run_step(learn);
}

void Network::step_with_rates(const std::vector<float>& rates_hz, bool learn) {
    CUDA_CHECK(cudaMemcpy(d_rates_, rates_hz.data(), p_.n_pre * sizeof(float),
                          cudaMemcpyHostToDevice));
    poisson_encode(d_rates_, d_pre_, p_.n_pre, p_.lif.dt, seed_, step_);
    run_step(learn);
}
```

- [ ] **Step 5: Test green**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_network && ./build/test_network"`
Expected: `OK`

- [ ] **Step 6: Commit**

```bash
git add src/network.cuh src/network.cu tests/test_network.cu
git commit -m "feat: network device-state + single timestep loop"
```

---

### Task 1.8: Phase 1 experiment in the driver + spike raster

**Files:**
- Modify: `src/main.cu`
- Create: `src/mnist.h`, `src/mnist.cpp` (stub, real implementation in Phase 3)
- Create: `viz/requirements.txt`, `viz/plot_raster.py`

- [ ] **Step 1: Create mnist.h/.cpp as a stub (so the library links)**

`src/mnist.h`:

```cpp
#pragma once
#include <string>
#include <vector>
#include <cstdint>

struct MnistData {
    int n = 0, rows = 0, cols = 0;
    std::vector<uint8_t> images;  // n*rows*cols
    std::vector<uint8_t> labels;  // n
};

MnistData load_mnist(const std::string& image_path, const std::string& label_path);
```

`src/mnist.cpp`:

```cpp
#include "mnist.h"
// Real implementation in Task 3.1.
MnistData load_mnist(const std::string&, const std::string&) { return {}; }
```

- [ ] **Step 2: main.cu — write the Phase 1 experiment**

```cpp
#include "network.cuh"
#include "io.h"
#include <cstdio>
#include <cstring>
#include <vector>

static int run_phase1() {
    NetParams np;
    np.n_pre = 100; np.n_post = 20;
    np.lif.v_thresh = 1.0f;
    Network net(np);

    // random, weak static weights
    std::vector<float> W((size_t)np.n_post * np.n_pre);
    for (size_t k = 0; k < W.size(); ++k) W[k] = 0.3f;  // constant, no learning
    net.set_weights(W);

    // constant input rates: first half active, second half silent
    std::vector<float> rates(np.n_pre, 0.0f);
    for (int i = 0; i < np.n_pre / 2; ++i) rates[i] = 60.0f;  // Hz

    const std::string out = "spikes_phase1.bin";
    std::remove(out.c_str());
    const int steps = 500;
    for (int t = 0; t < steps; ++t) {
        net.step_with_rates(rates, /*learn=*/false);
        append_spikes(out, net.post_spikes());
    }
    std::printf("phase1 done: %d steps, %d post-neurons -> %s\n",
                steps, np.n_post, out.c_str());
    return 0;
}

int main(int argc, char** argv) {
    int phase = 1;
    for (int a = 1; a < argc - 1; ++a)
        if (std::strcmp(argv[a], "--phase") == 0) phase = std::atoi(argv[a + 1]);
    switch (phase) {
        case 1: return run_phase1();
        default: std::printf("unknown phase %d\n", phase); return 1;
    }
}
```

- [ ] **Step 3: Write viz/requirements.txt + plot_raster.py**

`viz/requirements.txt`:

```
matplotlib==3.9.2
numpy==2.1.3
```

`viz/plot_raster.py`:

```python
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Args: <spikes.bin> <n_post> [out.png]
path = sys.argv[1] if len(sys.argv) > 1 else "spikes_phase1.bin"
n_post = int(sys.argv[2]) if len(sys.argv) > 2 else 20
out = sys.argv[3] if len(sys.argv) > 3 else "viz/out/raster.png"

raw = np.fromfile(path, dtype=np.uint8)
steps = raw.size // n_post
frames = raw[: steps * n_post].reshape(steps, n_post)

ts, ns = np.nonzero(frames)
import os
os.makedirs(os.path.dirname(out), exist_ok=True)
plt.figure(figsize=(10, 4))
plt.scatter(ts, ns, s=4, marker="|")
plt.xlabel("time step"); plt.ylabel("post-neuron")
plt.title(f"Spike raster ({steps} steps, {n_post} neurons)")
plt.tight_layout(); plt.savefig(out, dpi=120)
print(f"wrote {out} ({ts.size} spikes)")
```

- [ ] **Step 4: Build & run Phase 1**

Run:
```bash
docker compose run --rm build bash -c "cmake --build build -j && ./build/cllm --phase 1"
```
Expected: `phase1 done: 500 steps, 20 post-neurons -> spikes_phase1.bin`

- [ ] **Step 5: Visualize & inspect the raster**

Run:
```bash
docker compose run --rm viz python viz/plot_raster.py spikes_phase1.bin 20 viz/out/raster.png
```
Expected: `viz/out/raster.png` is produced and shows spikes (not empty, not fully saturated). **Inspect manually** — this is the Phase 1 success criterion.

- [ ] **Step 6: Commit**

```bash
git add src/main.cu src/mnist.h src/mnist.cpp viz/requirements.txt viz/plot_raster.py
git commit -m "feat: phase 1 experiment driver + spike raster viz"
```

---

# PHASE 2 — Plasticity (STDP + lateral inhibition + homeostasis)

### Task 2.1: Implement the trace update

**Files:**
- Modify: `src/synapse.cu`
- Modify: `tests/test_synapse.cu`

- [ ] **Step 1: Add a failing test**

Insert into `tests/test_synapse.cu` BEFORE `REPORT();`:

```cpp
    {
        // trace = trace*decay + spike. Start 0, spike, then two steps without a spike.
        const int n = 1; const float decay = 0.5f;
        float tr = 0.0f; unsigned char s = 1;
        float* dtr; unsigned char* ds;
        CUDA_CHECK(cudaMalloc(&dtr, 4)); CUDA_CHECK(cudaMalloc(&ds, 1));
        CUDA_CHECK(cudaMemcpy(dtr, &tr, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ds, &s, 1, cudaMemcpyHostToDevice));
        trace_update(dtr, ds, n, decay); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&tr, dtr, 4, cudaMemcpyDeviceToHost));
        CHECK_NEAR(tr, 1.0, 1e-6);             // 0*0.5 + 1
        s = 0; CUDA_CHECK(cudaMemcpy(ds, &s, 1, cudaMemcpyHostToDevice));
        trace_update(dtr, ds, n, decay); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&tr, dtr, 4, cudaMemcpyDeviceToHost));
        CHECK_NEAR(tr, 0.5, 1e-6);             // 1*0.5 + 0
    }
```

- [ ] **Step 2: Test fails (stub returns 0)**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_synapse && ./build/test_synapse"`
Expected: FAIL at `CHECK_NEAR(tr, 1.0 ...)`.

- [ ] **Step 3: Replace the trace_update stub with the real implementation**

In `src/synapse.cu`, replace the stub `void trace_update(...) {}` with:

```cpp
__global__ void trace_kernel(float* trace, const unsigned char* spikes,
                             int n, float decay) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    trace[i] = trace[i] * decay + (spikes[i] ? 1.0f : 0.0f);
}

void trace_update(float* trace, const unsigned char* spikes, int n, float decay) {
    trace_kernel<<<grid(n), BLOCK>>>(trace, spikes, n, decay);
    CUDA_CHECK(cudaGetLastError());
}
```

- [ ] **Step 4: Test green**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_synapse && ./build/test_synapse"`
Expected: `OK`

- [ ] **Step 5: Commit**

```bash
git add src/synapse.cu tests/test_synapse.cu
git commit -m "feat: synaptic trace update kernel"
```

---

### Task 2.2: Implement the STDP weight update

**Files:**
- Modify: `src/synapse.cu`
- Modify: `tests/test_synapse.cu`

- [ ] **Step 1: Add a failing test (potentiation & depression + clipping)**

Insert into `tests/test_synapse.cu` BEFORE `REPORT();`:

```cpp
    {
        // 1 post, 1 pre. a_plus=0.1, a_minus=0.2, w_max=1.
        StdpParams sp; sp.a_plus = 0.1f; sp.a_minus = 0.2f; sp.w_max = 1.0f;
        float W = 0.5f, pre_tr = 0.8f, post_tr = 0.3f;
        unsigned char pre = 0, post = 1;   // only post fires -> potentiation
        float *dW,*dpt,*dqt; unsigned char *dpre,*dpost;
        CUDA_CHECK(cudaMalloc(&dW,4)); CUDA_CHECK(cudaMalloc(&dpt,4));
        CUDA_CHECK(cudaMalloc(&dqt,4)); CUDA_CHECK(cudaMalloc(&dpre,1));
        CUDA_CHECK(cudaMalloc(&dpost,1));
        CUDA_CHECK(cudaMemcpy(dW,&W,4,cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dpt,&pre_tr,4,cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dqt,&post_tr,4,cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dpre,&pre,1,cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dpost,&post,1,cudaMemcpyHostToDevice));
        stdp_update(dW,dpre,dpost,dpt,dqt,1,1,sp);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&W,dW,4,cudaMemcpyDeviceToHost));
        // dw = a_plus*pre_trace = 0.1*0.8 = 0.08 -> 0.58
        CHECK_NEAR(W, 0.58, 1e-5);

        // now only pre fires -> depression
        pre = 1; post = 0; W = 0.58f;
        CUDA_CHECK(cudaMemcpy(dpre,&pre,1,cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dpost,&post,1,cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dW,&W,4,cudaMemcpyHostToDevice));
        stdp_update(dW,dpre,dpost,dpt,dqt,1,1,sp);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&W,dW,4,cudaMemcpyDeviceToHost));
        // dw = -a_minus*post_trace = -0.2*0.3 = -0.06 -> 0.52
        CHECK_NEAR(W, 0.52, 1e-5);
    }
```

- [ ] **Step 2: Test fails (stub no-op)**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_synapse && ./build/test_synapse"`
Expected: FAIL at `CHECK_NEAR(W, 0.58 ...)`.

- [ ] **Step 3: Replace the stdp_update stub**

In `src/synapse.cu`, replace the stub `void stdp_update(...) {}` with:

```cpp
__global__ void stdp_kernel(float* W, const unsigned char* pre,
                            const unsigned char* post, const float* pre_tr,
                            const float* post_tr, int n_post, int n_pre,
                            StdpParams p) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_post * n_pre) return;
    int j = idx / n_pre;   // post
    int i = idx % n_pre;   // pre
    float dw = 0.0f;
    if (post[j]) dw += p.a_plus  * pre_tr[i];   // potentiation
    if (pre[i])  dw -= p.a_minus * post_tr[j];  // depression
    float w = W[idx] + dw;
    w = fminf(fmaxf(w, 0.0f), p.w_max);
    W[idx] = w;
}

void stdp_update(float* W, const unsigned char* pre_spikes,
                 const unsigned char* post_spikes, const float* pre_trace,
                 const float* post_trace, int n_post, int n_pre, StdpParams p) {
    int total = n_post * n_pre;
    stdp_kernel<<<grid(total), BLOCK>>>(W, pre_spikes, post_spikes, pre_trace,
                                        post_trace, n_post, n_pre, p);
    CUDA_CHECK(cudaGetLastError());
}
```

- [ ] **Step 4: Test green**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_synapse && ./build/test_synapse"`
Expected: `OK`

- [ ] **Step 5: Commit**

```bash
git add src/synapse.cu tests/test_synapse.cu
git commit -m "feat: trace-based STDP weight update kernel"
```

---

### Task 2.3: Implement lateral inhibition

**Files:**
- Modify: `src/synapse.cu`
- Modify: `tests/test_synapse.cu`

- [ ] **Step 1: Add a failing test**

Insert into `tests/test_synapse.cu` BEFORE `REPORT();`:

```cpp
    {
        // 3 post-neurons, post0 & post2 have fired. w_inh=0.5.
        const int n = 3;
        std::vector<float> I = {1.0f, 1.0f, 1.0f};
        std::vector<unsigned char> sp = {1, 0, 1};
        float* dI; unsigned char* dsp;
        CUDA_CHECK(cudaMalloc(&dI, n*4)); CUDA_CHECK(cudaMalloc(&dsp, n));
        CUDA_CHECK(cudaMemcpy(dI, I.data(), n*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dsp, sp.data(), n, cudaMemcpyHostToDevice));
        lateral_inhibition(dI, dsp, n, 0.5f);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(I.data(), dI, n*4, cudaMemcpyDeviceToHost));
        // total=2. others(j) = total - sp[j].
        CHECK_NEAR(I[0], 1.0 - 0.5*(2-1), 1e-6);  // 0.5
        CHECK_NEAR(I[1], 1.0 - 0.5*(2-0), 1e-6);  // 0.0
        CHECK_NEAR(I[2], 1.0 - 0.5*(2-1), 1e-6);  // 0.5
    }
```

- [ ] **Step 2: Test fails (stub no-op)**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_synapse && ./build/test_synapse"`
Expected: FAIL.

- [ ] **Step 3: Replace the lateral_inhibition stub**

In `src/synapse.cu`, replace the stub with:

```cpp
__global__ void inhibition_kernel(float* I_post, const unsigned char* post,
                                  int n_post, float w_inh) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_post) return;
    int total = 0;
    for (int k = 0; k < n_post; ++k) total += post[k];
    int others = total - post[j];
    I_post[j] -= w_inh * others;
}

void lateral_inhibition(float* I_post, const unsigned char* post_spikes,
                        int n_post, float w_inh) {
    if (w_inh == 0.0f) return;
    inhibition_kernel<<<grid(n_post), BLOCK>>>(I_post, post_spikes, n_post, w_inh);
    CUDA_CHECK(cudaGetLastError());
}
```

> Note: O(n_post²) per neuron is uncritical at the Phase 3 network size (~100 post). Optimization (a prior reduction) for larger networks.

- [ ] **Step 4: Test green**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_synapse && ./build/test_synapse"`
Expected: `OK`

- [ ] **Step 5: Commit**

```bash
git add src/synapse.cu tests/test_synapse.cu
git commit -m "feat: lateral inhibition (winner-take-all) kernel"
```

---

### Task 2.4: Test homeostasis behavior

**Files:**
- Modify: `tests/test_neuron.cu`

- [ ] **Step 1: Add a failing test (theta grows on a spike, raises the threshold)**

Insert into `tests/test_neuron.cu` BEFORE `REPORT();`:

```cpp
    {
        // theta_plus>0: after a spike, theta rises, threshold effectively higher.
        LifParams p3; p3.theta_plus = 0.1f; p3.tau_theta = 1e9f; // virtually no decay
        float v = 2.0f, th = 0.0f, I = 0.0f; unsigned char s = 0;
        float *dv,*dth,*dI; unsigned char *ds;
        CUDA_CHECK(cudaMalloc(&dv,4)); CUDA_CHECK(cudaMalloc(&dth,4));
        CUDA_CHECK(cudaMalloc(&dI,4)); CUDA_CHECK(cudaMalloc(&ds,1));
        CUDA_CHECK(cudaMemcpy(dv,&v,4,cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dth,&th,4,cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dI,&I,4,cudaMemcpyHostToDevice));
        lif_update(dv,dth,dI,ds,1,p3); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&s,ds,1,cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&th,dth,4,cudaMemcpyDeviceToHost));
        CHECK(s == 1);             // v=2 > thresh -> spike
        CHECK(th > 0.099f);        // theta increased by ~theta_plus
    }
```

- [ ] **Step 2: Run the test (the kernel already handles this)**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_neuron && ./build/test_neuron"`
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add tests/test_neuron.cu
git commit -m "test: homeostatic threshold adaptation"
```

---

### Task 2.5: STDP integration test at the network level

**Files:**
- Modify: `tests/test_network.cu`

- [ ] **Step 1: Add a failing/integration test (correlated input strengthens weights)**

Insert into `tests/test_network.cu` BEFORE `REPORT();`:

```cpp
    {
        // 4 pre, 1 post, learning on. pre0..1 always fire correlated with post,
        // pre2..3 never. Expectation: W[0],W[1] grow, W[2],W[3] do not.
        NetParams np; np.n_pre = 4; np.n_post = 1;
        np.lif.v_thresh = 0.05f;            // fires easily
        np.stdp.a_plus = 0.02f; np.stdp.a_minus = 0.01f; np.stdp.w_max = 1.0f;
        np.stdp.tau_pre = 20.0f; np.stdp.tau_post = 20.0f;
        Network net2(np);
        std::vector<float> W0 = {0.3f, 0.3f, 0.3f, 0.3f};
        net2.set_weights(W0);
        std::vector<unsigned char> pre = {1, 1, 0, 0};
        for (int t = 0; t < 200; ++t) net2.step_with_pre_spikes(pre, /*learn=*/true);
        auto W = net2.get_weights();
        CHECK(W[0] > W0[0]);    // strengthened (causally correlated)
        CHECK(W[1] > W0[1]);
        CHECK_NEAR(W[2], 0.3, 1e-6);   // never active -> unchanged
        CHECK_NEAR(W[3], 0.3, 1e-6);
    }
```

- [ ] **Step 2: Run the test**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_network && ./build/test_network"`
Expected: `OK`. If `W[0]/W[1]` do not grow: check that post actually fires (lower `v_thresh` if needed) — that is expected hyperparameter tuning, not a logic error.

- [ ] **Step 3: Commit**

```bash
git add tests/test_network.cu
git commit -m "test: network-level STDP potentiation of correlated inputs"
```

---

# PHASE 3 — Unsupervised MNIST learning

### Task 3.1: MNIST loader (IDX format)

**Files:**
- Modify: `src/mnist.cpp`
- Test: `tests/test_network.cu` (small loader smoke test only, if data is present) — **or** a separate manual check

> MNIST files (`train-images-idx3-ubyte`, `train-labels-idx1-ubyte`) must be downloaded to `data/` beforehand (e.g. from `https://ossci-datasets.s3.amazonaws.com/mnist/`). That is a data setup step, not code.

- [ ] **Step 1: Write the real IDX loader in src/mnist.cpp**

```cpp
#include "mnist.h"
#include <fstream>
#include <stdexcept>

static uint32_t read_be_u32(std::ifstream& f) {
    unsigned char b[4];
    f.read(reinterpret_cast<char*>(b), 4);
    return (uint32_t(b[0]) << 24) | (uint32_t(b[1]) << 16) |
           (uint32_t(b[2]) << 8)  |  uint32_t(b[3]);
}

MnistData load_mnist(const std::string& image_path, const std::string& label_path) {
    MnistData d;
    std::ifstream img(image_path, std::ios::binary);
    std::ifstream lbl(label_path, std::ios::binary);
    if (!img || !lbl) throw std::runtime_error("MNIST files not found: " + image_path);

    if (read_be_u32(img) != 2051u) throw std::runtime_error("wrong image magic");
    d.n    = (int)read_be_u32(img);
    d.rows = (int)read_be_u32(img);
    d.cols = (int)read_be_u32(img);

    if (read_be_u32(lbl) != 2049u) throw std::runtime_error("wrong label magic");
    int nl = (int)read_be_u32(lbl);
    if (nl != d.n) throw std::runtime_error("image/label count mismatch");

    d.images.resize((size_t)d.n * d.rows * d.cols);
    img.read(reinterpret_cast<char*>(d.images.data()), d.images.size());
    d.labels.resize(d.n);
    lbl.read(reinterpret_cast<char*>(d.labels.data()), d.labels.size());
    return d;
}
```

- [ ] **Step 2: Loader smoke test (manual, since it depends on data)**

Run:
```bash
docker compose run --rm build bash -c "cmake --build build -j && ./build/cllm --phase 3-check"
```
(The `3-check` branch is added by Task 3.2; until then skip it or run it only after 3.2.)

- [ ] **Step 3: Commit**

```bash
git add src/mnist.cpp
git commit -m "feat: MNIST IDX loader"
```

---

### Task 3.2: MNIST→rate encoding & training loop in the driver

**Files:**
- Modify: `src/main.cu`

- [ ] **Step 1: Write the Phase 3 training loop**

Add to `src/main.cu` (new function + `switch` branches):

```cpp
#include "mnist.h"
#include <algorithm>

// Converts a 28x28 image (uint8 0..255) into input rates (Hz).
static std::vector<float> image_to_rates(const MnistData& d, int idx, float max_hz) {
    const int px = d.rows * d.cols;
    std::vector<float> rates(px);
    const uint8_t* im = &d.images[(size_t)idx * px];
    for (int p = 0; p < px; ++p) rates[p] = (im[p] / 255.0f) * max_hz;
    return rates;
}

static int run_phase3() {
    MnistData mn = load_mnist("data/train-images-idx3-ubyte",
                              "data/train-labels-idx1-ubyte");
    const int px = mn.rows * mn.cols;       // 784

    NetParams np;
    np.n_pre = px; np.n_post = 100;
    np.w_inh = 0.6f;
    np.lif.v_thresh = 1.0f;
    np.lif.theta_plus = 0.05f;  np.lif.tau_theta = 1.0e6f;   // homeostasis
    np.stdp.a_plus = 0.004f; np.stdp.a_minus = 0.003f; np.stdp.w_max = 1.0f;
    Network net(np);

    // initialize weights small and random (deterministic enough: fixed formula)
    std::vector<float> W((size_t)np.n_post * np.n_pre);
    for (size_t k = 0; k < W.size(); ++k)
        W[k] = 0.1f + 0.2f * float((k * 1103515245u + 12345u) & 0xFFFF) / 65535.0f;
    net.set_weights(W);

    const int present_steps = 100;   // steps per image
    const int rest_steps    = 20;    // rest pause (all rates 0) between images
    const int n_train       = 5000;  // subset; scale up as needed
    const float max_hz      = 80.0f;
    std::vector<float> zero(px, 0.0f);

    for (int s = 0; s < n_train; ++s) {
        auto rates = image_to_rates(mn, s, max_hz);
        for (int t = 0; t < present_steps; ++t) net.step_with_rates(rates, true);
        for (int t = 0; t < rest_steps; ++t)    net.step_with_rates(zero, false);
        if ((s + 1) % 500 == 0) std::printf("  trained %d/%d\n", s + 1, n_train);
    }
    write_weights("weights_phase3.bin", net.get_weights(), np.n_post, np.n_pre);
    std::printf("phase3 training done -> weights_phase3.bin\n");
    return 0;
}

static int run_phase3_check() {
    MnistData mn = load_mnist("data/train-images-idx3-ubyte",
                              "data/train-labels-idx1-ubyte");
    std::printf("MNIST loaded: n=%d, %dx%d, label[0]=%d\n",
                mn.n, mn.rows, mn.cols, (int)mn.labels[0]);
    return 0;
}
```

Add to `switch(phase)`:

```cpp
        case 3: return run_phase3();
```

And in the CLI parsing, a string branch for `3-check` (or use `--check`): add special handling before the `switch`:

```cpp
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "3-check") == 0) return run_phase3_check();
```

- [ ] **Step 2: Run the loader check**

Run:
```bash
docker compose run --rm build bash -c "cmake --build build -j && ./build/cllm --phase 3-check"
```
Expected: `MNIST loaded: n=60000, 28x28, label[0]=5`

- [ ] **Step 3: Short training run (sanity, small n_train)**

Temporarily set `n_train = 200`, build, and run:
```bash
docker compose run --rm build bash -c "cmake --build build -j && ./build/cllm --phase 3"
```
Expected: `phase3 training done -> weights_phase3.bin` (file exists, size = 8 + 100*784*4 bytes). Afterwards set `n_train` back to 5000.

- [ ] **Step 4: Commit**

```bash
git add src/main.cu
git commit -m "feat: phase 3 MNIST rate-encoding + unsupervised training loop"
```

---

### Task 3.3: Visualize receptive fields

**Files:**
- Create: `viz/plot_receptive_fields.py`

- [ ] **Step 1: Write plot_receptive_fields.py**

```python
import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Args: <weights.bin> [out.png]
path = sys.argv[1] if len(sys.argv) > 1 else "weights_phase3.bin"
out = sys.argv[2] if len(sys.argv) > 2 else "viz/out/receptive_fields.png"

with open(path, "rb") as f:
    n_post, n_pre = np.fromfile(f, dtype=np.int32, count=2)
    W = np.fromfile(f, dtype=np.float32, count=n_post * n_pre).reshape(n_post, n_pre)

side = int(round(n_pre ** 0.5))          # 784 -> 28
cols = int(np.ceil(n_post ** 0.5))
rows = int(np.ceil(n_post / cols))
os.makedirs(os.path.dirname(out), exist_ok=True)
fig, axes = plt.subplots(rows, cols, figsize=(cols, rows))
for k, ax in enumerate(np.array(axes).ravel()):
    ax.axis("off")
    if k < n_post:
        ax.imshow(W[k].reshape(side, side), cmap="hot")
fig.suptitle(f"Receptive fields ({n_post} neurons)")
plt.tight_layout(); plt.savefig(out, dpi=150)
print(f"wrote {out}")
```

- [ ] **Step 2: Visualize (after real training with n_train≈5000+)**

Run:
```bash
docker compose run --rm build bash -c "./build/cllm --phase 3"
docker compose run --rm viz python viz/plot_receptive_fields.py weights_phase3.bin viz/out/receptive_fields.png
```
Expected: `viz/out/receptive_fields.png` — **inspect manually**: at least some of the neurons should show digit-like/stroke-like patterns (not pure noise, not all identical). This is the core success criterion of Phase 3.

> If only noise: adjust hyperparameters (order: `a_plus/a_minus` ratio, `v_thresh`, `theta_plus`, `present_steps`, `w_inh`). That is expected experimental work, not a defect.

- [ ] **Step 3: Commit**

```bash
git add viz/plot_receptive_fields.py
git commit -m "feat: receptive field visualization"
```

---

### Task 3.4: Classification evaluation (neuron→class assignment)

**Files:**
- Modify: `src/main.cu`

- [ ] **Step 1: Write the eval routine (Diehl&Cook assignment)**

Add to `src/main.cu`:

```cpp
// For each post-neuron, counts the spikes per class over a dataset and
// assigns each neuron the class with the most spikes. It then classifies
// test images by majority of the assigned neurons.
static int run_phase3_eval() {
    MnistData mn = load_mnist("data/train-images-idx3-ubyte",
                              "data/train-labels-idx1-ubyte");
    const int px = mn.rows * mn.cols;
    NetParams np; np.n_pre = px; np.n_post = 100; np.w_inh = 0.6f;
    np.lif.v_thresh = 1.0f; np.lif.theta_plus = 0.05f; np.lif.tau_theta = 1.0e6f;
    Network net(np);
    // load the learned weights
    {
        std::ifstream f("weights_phase3.bin", std::ios::binary);
        int32_t hdr[2]; f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        std::vector<float> W((size_t)hdr[0]*hdr[1]);
        f.read(reinterpret_cast<char*>(W.data()), W.size()*sizeof(float));
        net.set_weights(W);
    }

    const int present_steps = 100; const float max_hz = 80.0f;
    std::vector<float> zero(px, 0.0f);

    // 1) learn the assignment on assign_n examples (no STDP -> learn=false)
    const int assign_n = 2000;
    std::vector<std::array<long,10>> spk_by_class(np.n_post);
    for (auto& a : spk_by_class) a.fill(0);
    for (int s = 0; s < assign_n; ++s) {
        auto rates = image_to_rates(mn, s, max_hz);
        std::vector<long> cnt(np.n_post, 0);
        for (int t = 0; t < present_steps; ++t) {
            net.step_with_rates(rates, false);
            auto sp = net.post_spikes();
            for (int j = 0; j < np.n_post; ++j) cnt[j] += sp[j];
        }
        for (int t = 0; t < 20; ++t) net.step_with_rates(zero, false);
        int lbl = mn.labels[s];
        for (int j = 0; j < np.n_post; ++j) spk_by_class[j][lbl] += cnt[j];
    }
    std::vector<int> assign(np.n_post, 0);
    for (int j = 0; j < np.n_post; ++j) {
        int best = 0; for (int c = 1; c < 10; ++c)
            if (spk_by_class[j][c] > spk_by_class[j][best]) best = c;
        assign[j] = best;
    }

    // 2) accuracy on test_n examples (disjoint)
    const int test_n = 1000, off = 50000;
    int correct = 0;
    for (int s = 0; s < test_n; ++s) {
        auto rates = image_to_rates(mn, off + s, max_hz);
        std::vector<long> cnt(np.n_post, 0);
        for (int t = 0; t < present_steps; ++t) {
            net.step_with_rates(rates, false);
            auto sp = net.post_spikes();
            for (int j = 0; j < np.n_post; ++j) cnt[j] += sp[j];
        }
        for (int t = 0; t < 20; ++t) net.step_with_rates(zero, false);
        std::array<long,10> votes{}; votes.fill(0);
        for (int j = 0; j < np.n_post; ++j) votes[assign[j]] += cnt[j];
        int pred = 0; for (int c = 1; c < 10; ++c) if (votes[c] > votes[pred]) pred = c;
        if (pred == mn.labels[off + s]) ++correct;
    }
    double acc = 100.0 * correct / test_n;
    std::printf("phase3 eval: accuracy = %.2f%% (%d/%d)\n", acc, correct, test_n);
    return 0;
}
```

Add the required includes at the top of `main.cu`: `#include <array>`, `#include <fstream>`. And in the CLI parsing, add a `3-eval` branch analogous to `3-check`:

```cpp
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "3-eval") == 0) return run_phase3_eval();
```

- [ ] **Step 2: Run the evaluation (after real training)**

Run:
```bash
docker compose run --rm build bash -c "cmake --build build -j && ./build/cllm --phase 3-eval"
```
Expected: `phase3 eval: accuracy = XX.XX% (.../1000)` — **clearly above 10% (chance)**. Realistic target with 100 neurons and sufficient training: roughly 70–85%. For lower values, first increase `n_train`, then tune hyperparameters.

- [ ] **Step 3: Commit**

```bash
git add src/main.cu
git commit -m "feat: phase 3 classification eval (neuron-to-class assignment)"
```

---

### Task 3.5: Update README with results & reproduction steps

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Extend the README with the complete Phase 3 workflow**

Add under "Run the experiment":

```markdown
## Phase 3: unsupervised MNIST learning
1. Place MNIST in `data/` (train-images-idx3-ubyte, train-labels-idx1-ubyte).
2. Training:    docker compose run --rm build ./build/cllm --phase 3
3. Fields:      docker compose run --rm viz python viz/plot_receptive_fields.py weights_phase3.bin viz/out/receptive_fields.png
4. Accuracy:    docker compose run --rm build ./build/cllm --phase 3-eval

Expectation: recognizable digit-like receptive fields + classification accuracy clearly above chance.
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: phase 3 reproduction workflow"
```

---

## Self-Review result (by the plan author)

- **Spec coverage:** Phase 0 (Docker/CUDA build, GPU check) → Task 0.1–0.3. Phase 1 (LIF, Poisson, current, raster) → Task 1.1–1.8. Phase 2 (STDP, lateral inhibition, homeostasis) → Task 2.1–2.5. Phase 3 (MNIST unsupervised, receptive fields, eval) → Task 3.1–3.5. Module boundaries from Spec §3 respected (neuron/encoder/synapse/network/io/mnist + viz separate). Phase 4/5 deliberately out of scope.
- **Placeholder scan:** No TODO/TBD in implementation steps. Phase 2 functions exist from Task 1.5 as clearly marked, compilable stubs and are replaced test-driven in 2.1–2.3 — a deliberate ordering, not an open placeholder.
- **Type consistency:** the signatures `lif_update`, `poisson_encode`, `synapse_current`, `trace_update`, `stdp_update`, `lateral_inhibition` are identical across `*.cuh`, stubs, final implementation, and tests. The `Network` API (`set_weights`/`get_weights`/`step_with_pre_spikes`/`step_with_rates`/`post_spikes`) is consistent across Tasks 1.7, 2.5, 3.2, 3.4. `W` is row-major `[post][pre]` throughout, index `j*n_pre+i`.
- **Known experimental points:** learning success in Phase 3 depends on hyperparameters; the plan marks the tuning order explicitly and defines measurable success criteria (fields visible, accuracy ≫ 10%).
```
