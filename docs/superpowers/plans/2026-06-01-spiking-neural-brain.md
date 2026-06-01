# Neuromorphes kontinuierlich lernendes Hirn — Implementierungsplan (Phase 0–3)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ein spikendes neuronales Netz (SNN) from scratch in C++23/CUDA, das auf einer RTX 5090 läuft und über lokales STDP unüberwacht MNIST-Ziffern lernt — bis sich Rezeptive Felder sichtbar selbst organisieren.

**Architecture:** Taktgetriebener Simulator. Pro Zeitschritt: Poisson-Encoding der Eingabe → synaptischer Strom (dense matvec über binäre Spikes) → laterale Hemmung → LIF-Neuronen-Update mit adaptiver Schwelle (Homöostase) → Trace-Update → STDP-Gewichtsupdate. Alles auf der GPU; nur Spike-/Gewichts-Dumps gehen als Binärdateien an einen Python-Visualisierer.

**Tech Stack:** C++23, CUDA 13.3 (`nvcc --std=c++23`, `sm_120`), cuRAND, CMake + CTest, Docker (`nvidia/cuda:13.3.*-devel`) via Compose mit GPU-Passthrough, Python+matplotlib (separater Container) für Visualisierung. Tests: dependency-freie Header-Macros (`tests/check.h`), registriert über CTest.

**Konventionen:** Einheiten — Zeit in ms, Raten in Hz. Membranpotenzial dimensionslos (`v_rest=0`). Gewichtsmatrix `W` ist row-major `[n_post][n_pre]`, Index `j*n_pre + i`. Spikes sind `unsigned char` (0/1). Alle Kernel-Launches mit `blockDim=256`.

---

## Dateistruktur

```
cllm/
├── docker/Dockerfile                # CUDA 13.3 devel + cmake + python-viz tools
├── docker-compose.yml               # services: build (GPU), viz
├── CMakeLists.txt                   # Top-Level, C++23/CUDA, CTest
├── src/
│   ├── config.cuh                   # LifParams, StdpParams, NetParams, Konstanten
│   ├── cuda_check.cuh               # CUDA_CHECK Fehler-Makro
│   ├── neuron.cuh / neuron.cu       # LIF-Update-Kernel
│   ├── encoder.cuh / encoder.cu     # Poisson-Rate-Encoding (cuRAND)
│   ├── synapse.cuh / synapse.cu     # Strom-matvec, Trace-Update, STDP, Inhibition
│   ├── network.cuh / network.cu     # Device-Arrays, ein Zeitschritt, Verdrahtung
│   ├── mnist.h / mnist.cpp          # MNIST-IDX-Loader (host)
│   ├── io.h / io.cpp                # Binär-Dump von Spikes/Gewichten
│   └── main.cu                      # Experiment-Treiber (CLI: phase wählbar)
├── tests/
│   ├── check.h                      # CHECK/CHECK_NEAR/REPORT Makros
│   ├── test_neuron.cu
│   ├── test_encoder.cu
│   ├── test_synapse.cu
│   └── test_network.cu
├── viz/
│   ├── requirements.txt
│   ├── plot_raster.py
│   └── plot_receptive_fields.py
└── data/                            # MNIST .idx Dateien (gitignored)
```

---

# PHASE 0 — Gerüst

### Task 0.1: Repo-Grundgerüst & .gitignore

**Files:**
- Create: `.gitignore`
- Create: `README.md`

- [ ] **Step 1: .gitignore schreiben**

```gitignore
/build/
/data/
*.bin
__pycache__/
.venv/
viz/out/
```

- [ ] **Step 2: README.md schreiben**

```markdown
# cllm — Neuromorphes kontinuierlich lernendes Hirn

SNN in C++23/CUDA, lernt unüberwacht via STDP. Läuft auf RTX 5090 (sm_120, CUDA 13.3).

## Build & Test (im Container)
    docker compose run --rm build bash -c "cmake -S . -B build && cmake --build build -j && ctest --test-dir build --output-on-failure"

## Experiment laufen lassen
    docker compose run --rm build ./build/cllm --phase 1

## Visualisieren
    docker compose run --rm viz python viz/plot_raster.py
```

- [ ] **Step 3: Commit**

```bash
git add .gitignore README.md
git commit -m "chore: repo scaffold"
```

---

### Task 0.2: Docker-Umgebung

**Files:**
- Create: `docker/Dockerfile`
- Create: `docker-compose.yml`

- [ ] **Step 1: Dockerfile schreiben**

```dockerfile
# NVIDIA hat (Stand Phase 0) kein fertiges 13.3-Image; daher 13.2.1-devel als
# Basis (bringt das CUDA-apt-Repo mit) und das 13.3-Toolkit per apt nachinstallieren.
# g++-14 ist zwingend: Ubuntu-24.04-Standard gcc-13 trägt C++23 nicht, nvcc fällt
# sonst still auf C++17 zurück. Dieses Rezept ist auf der RTX 5090 verifiziert
# (__cplusplus=202302, Kernel lief).
FROM nvidia/cuda:13.2.1-devel-ubuntu24.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    cuda-nvcc-13-3 cuda-cudart-dev-13-3 libcurand-dev-13-3 \
    g++-14 cmake ninja-build ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Verifizierte Toolchain als Default — CMake liest CUDACXX/CUDAHOSTCXX/CXX/CC automatisch.
# g++-14 auch für reine .cpp-Dateien, damit Host- und Device-Host-Compiler identisch sind.
ENV PATH=/usr/local/cuda-13.3/bin:${PATH}
ENV CUDACXX=/usr/local/cuda-13.3/bin/nvcc
ENV CUDAHOSTCXX=g++-14
ENV CXX=g++-14
ENV CC=gcc-14

WORKDIR /workspace
```

- [ ] **Step 2: docker-compose.yml schreiben**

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

- [ ] **Step 3: Build des Images testen**

Run: `docker compose build build`
Expected: Image baut fehlerfrei durch.

- [ ] **Step 4: GPU im Container sichtbar?**

Run: `docker compose run --rm build nvidia-smi`
Expected: RTX 5090 wird gelistet. (Falls nicht: NVIDIA Container Toolkit auf dem Host prüfen — das ist eine Host-Voraussetzung, kein Code-Problem.)

- [ ] **Step 5: Commit**

```bash
git add docker/Dockerfile docker-compose.yml
git commit -m "chore: docker cuda 13.3 build + viz services"
```

---

### Task 0.3: CMake + C++23/CUDA-Toolchain-Smoke-Test

**Files:**
- Create: `CMakeLists.txt`
- Create: `src/cuda_check.cuh`
- Create: `src/main.cu` (vorläufiger Smoke-Test)

- [ ] **Step 1: cuda_check.cuh schreiben**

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

- [ ] **Step 2: Vorläufige main.cu schreiben (trivialer Kernel)**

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

- [ ] **Step 3: CMakeLists.txt schreiben**

```cmake
cmake_minimum_required(VERSION 3.28)
project(cllm LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 23)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 120)   # Blackwell sm_120 (RTX 5090)

enable_testing()

# Kern-Bibliothek (wird ab Phase 1 gefüllt)
add_library(cllm_core)
target_sources(cllm_core PRIVATE src/main_stub.cu)   # ersetzt in Phase 1
target_include_directories(cllm_core PUBLIC src)

add_executable(cllm src/main.cu)
target_link_libraries(cllm PRIVATE cllm_core)
find_library(CURAND_LIB curand HINTS ${CUDAToolkit_LIBRARY_DIR})
```

> Hinweis: In Phase 0 existiert `cllm_core` noch ohne echte Quellen. Lege eine leere `src/main_stub.cu` mit nur `// placeholder` an, damit die Library baut; sie wird in Task 1.1 durch echte Quellen ersetzt.

- [ ] **Step 4: Leere main_stub.cu anlegen**

```cpp
// placeholder, wird in Phase 1 ersetzt
```

- [ ] **Step 5: Build & Smoke-Test**

Run: `docker compose run --rm build bash -c "cmake -S . -B build -G Ninja && cmake --build build -j && ./build/cllm"`
Expected: Ausgabe `kernel ok: 0 1 4 ... 49`

- [ ] **Step 6: Commit**

```bash
git add CMakeLists.txt src/cuda_check.cuh src/main.cu src/main_stub.cu
git commit -m "build: cmake c++23/cuda toolchain + kernel smoke test"
```

---

# PHASE 1 — Simulator-Kern (LIF + statische Synapsen, kein Lernen)

### Task 1.1: Konfig-Typen & Test-Harness

**Files:**
- Create: `src/config.cuh`
- Create: `tests/check.h`
- Modify: `CMakeLists.txt`

- [ ] **Step 1: config.cuh schreiben**

```cpp
#pragma once

struct LifParams {
    float v_rest    = 0.0f;
    float v_reset   = 0.0f;
    float v_thresh  = 1.0f;    // Basis-Schwelle
    float tau_m     = 20.0f;   // ms, Membran-Zeitkonstante
    float dt        = 1.0f;    // ms, Zeitschritt
    float theta_plus = 0.0f;   // Homöostase-Inkrement (Phase 1: 0)
    float tau_theta = 1.0e4f;  // ms, Schwellen-Abklingen
};

struct StdpParams {
    float a_plus    = 0.0f;    // Potenzierungs-Lernrate (Phase 1: 0)
    float a_minus   = 0.0f;    // Depressions-Lernrate (Phase 1: 0)
    float tau_pre   = 20.0f;   // ms
    float tau_post  = 20.0f;   // ms
    float w_max     = 1.0f;
};

struct NetParams {
    int   n_pre   = 0;
    int   n_post  = 0;
    float w_inh   = 0.0f;      // laterale Hemmung (Phase 1: 0)
    LifParams  lif{};
    StdpParams stdp{};
};

constexpr int BLOCK = 256;
inline int grid(int n) { return (n + BLOCK - 1) / BLOCK; }
```

- [ ] **Step 2: tests/check.h schreiben**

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

- [ ] **Step 3: CMakeLists.txt um Test-Helfer ergänzen**

Ersetze den Block ab `add_library(cllm_core)` durch:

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

> `find_library(CURAND_LIB ...)` muss VOR `target_link_libraries(cllm_core ... ${CURAND_LIB})` stehen — verschiebe die `find_library`-Zeile entsprechend nach oben. Lösche die alte `src/main_stub.cu`-Zeile und die Datei.

- [ ] **Step 4: main_stub.cu löschen**

```bash
git rm src/main_stub.cu
```

- [ ] **Step 5: Commit** (baut noch nicht — Quellen folgen in den nächsten Tasks)

```bash
git add src/config.cuh tests/check.h CMakeLists.txt
git commit -m "feat: config types + test harness + cmake test wiring"
```

---

### Task 1.2: LIF-Neuron — Leaky Integration

**Files:**
- Create: `src/neuron.cuh`, `src/neuron.cu`
- Test: `tests/test_neuron.cu`

- [ ] **Step 1: Failing test schreiben (Integration ohne Spike)**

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

- [ ] **Step 2: Test baut/läuft → fehlschlägt (kein neuron.cuh)**

Run: `docker compose run --rm build bash -c "cmake -S . -B build -G Ninja && cmake --build build --target test_neuron"`
Expected: Compile-Fehler (`neuron.cuh` fehlt).

- [ ] **Step 3: neuron.cuh + neuron.cu schreiben**

`src/neuron.cuh`:

```cpp
#pragma once
#include "config.cuh"

// Ein LIF-Zeitschritt für n Neuronen. Schreibt Spikes (0/1) nach `spikes`.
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

- [ ] **Step 4: Test grün**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_neuron && ./build/test_neuron"`
Expected: `OK`

- [ ] **Step 5: Commit**

```bash
git add src/neuron.cuh src/neuron.cu tests/test_neuron.cu
git commit -m "feat: LIF neuron leaky integration kernel"
```

---

### Task 1.3: LIF-Neuron — Schwelle, Spike & Reset

**Files:**
- Modify: `tests/test_neuron.cu`

- [ ] **Step 1: Zweiten Testfall ergänzen (Spike & Reset)**

Füge in `tests/test_neuron.cu` VOR `REPORT();` ein:

```cpp
    // Spike-Fall: v knapp unter Schwelle, großer Strom -> feuert, reset auf v_reset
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
        // v = 0.99 + (1/20)*(-0.99 + 1.0) = 0.99 + 0.0005 = 0.9905 < 1.0 -> kein Spike
        CHECK(s2 == 0);
        // jetzt mit v knapp über Schwelle erzwingen
        v2 = 1.5f; CUDA_CHECK(cudaMemcpy(dv, &v2, 4, cudaMemcpyHostToDevice));
        lif_update(dv, dth, dI, ds, 1, p2);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&v2, dv, 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&s2, ds, 1, cudaMemcpyDeviceToHost));
        CHECK(s2 == 1);
        CHECK_NEAR(v2, p2.v_reset, 1e-6);  // reset
    }
```

- [ ] **Step 2: Test laufen lassen (sollte direkt grün sein — Kernel kann das schon)**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_neuron && ./build/test_neuron"`
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add tests/test_neuron.cu
git commit -m "test: LIF threshold spike + reset behaviour"
```

---

### Task 1.4: Poisson-Encoder

**Files:**
- Create: `src/encoder.cuh`, `src/encoder.cu`
- Test: `tests/test_encoder.cu`

- [ ] **Step 1: Failing test schreiben (statistische Rate)**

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
    const float rate_hz = 100.0f;   // erwartete p = 100*1/1000 = 0.1 pro Schritt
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
    // Erwartung 0.1; großzügige Toleranz
    CHECK_NEAR(observed_p, 0.1, 0.02);
    REPORT();
}
```

- [ ] **Step 2: Test schlägt fehl (kein encoder.cuh)**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_encoder"`
Expected: Compile-Fehler.

- [ ] **Step 3: encoder.cuh + encoder.cu schreiben**

`src/encoder.cuh`:

```cpp
#pragma once

// Poisson-Rate-Encoding: erzeugt für jedes Neuron mit Wahrscheinlichkeit
// rate_hz * dt_ms / 1000 einen Spike. `seed` fix pro Lauf, `step` = Zeitschritt.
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

- [ ] **Step 4: Test grün**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_encoder && ./build/test_encoder"`
Expected: `OK`

- [ ] **Step 5: Commit**

```bash
git add src/encoder.cuh src/encoder.cu tests/test_encoder.cu
git commit -m "feat: poisson rate encoder (curand)"
```

---

### Task 1.5: Synaptischer Strom (dense matvec über binäre Spikes)

**Files:**
- Create: `src/synapse.cuh`, `src/synapse.cu`
- Test: `tests/test_synapse.cu`

- [ ] **Step 1: Failing test schreiben**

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
    std::vector<unsigned char> pre = {1, 0, 1};   // pre0, pre2 feuern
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

- [ ] **Step 2: Test schlägt fehl**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_synapse"`
Expected: Compile-Fehler (`synapse.cuh` fehlt).

- [ ] **Step 3: synapse.cuh + synapse.cu (vorerst nur Strom-Kernel) schreiben**

`src/synapse.cuh`:

```cpp
#pragma once
#include "config.cuh"

// I_post[j] = sum_i W[j*n_pre + i] * pre_spikes[i]
void synapse_current(const float* W, const unsigned char* pre_spikes,
                     float* I_post, int n_post, int n_pre);

// Laterale Hemmung: zieht w_inh * (Anzahl anderer feuernder post-Neuronen) von I_post ab.
void lateral_inhibition(float* I_post, const unsigned char* post_spikes,
                        int n_post, float w_inh);

// Trace-Update: trace = trace*decay + spike. decay = exp(-dt/tau).
void trace_update(float* trace, const unsigned char* spikes, int n, float decay);

// STDP: dw = a_plus*pre_trace (bei post-Spike) - a_minus*post_trace (bei pre-Spike),
// W geclippt auf [0, w_max].
void stdp_update(float* W, const unsigned char* pre_spikes,
                 const unsigned char* post_spikes, const float* pre_trace,
                 const float* post_trace, int n_post, int n_pre, StdpParams p);
```

`src/synapse.cu` (zunächst nur `synapse_current`, Rest folgt in Phase 2 — Stubs hier eintragen, damit Library linkt):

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

// --- Phase-2-Stubs (echte Implementierung in Task 2.x) ---
void lateral_inhibition(float*, const unsigned char*, int, float) {}
void trace_update(float*, const unsigned char*, int, float) {}
void stdp_update(float*, const unsigned char*, const unsigned char*,
                 const float*, const float*, int, int, StdpParams) {}
```

- [ ] **Step 4: Test grün**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_synapse && ./build/test_synapse"`
Expected: `OK`

- [ ] **Step 5: Commit**

```bash
git add src/synapse.cuh src/synapse.cu tests/test_synapse.cu
git commit -m "feat: synaptic current matvec (+ phase-2 stubs)"
```

---

### Task 1.6: IO — Binär-Dump

**Files:**
- Create: `src/io.h`, `src/io.cpp`

- [ ] **Step 1: io.h schreiben**

```cpp
#pragma once
#include <string>
#include <vector>
#include <cstdint>

// Hängt einen Spike-Frame (n unsigned char) an eine Datei an.
void append_spikes(const std::string& path, const std::vector<unsigned char>& spikes);

// Schreibt eine Gewichtsmatrix als float32 [n_post*n_pre] + 2 int32-Header (n_post,n_pre).
void write_weights(const std::string& path, const std::vector<float>& W,
                   int n_post, int n_pre);
```

- [ ] **Step 2: io.cpp schreiben**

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

- [ ] **Step 3: Build prüfen (Library)**

Run: `docker compose run --rm build bash -c "cmake --build build --target cllm_core"`
Expected: Baut fehlerfrei.

- [ ] **Step 4: Commit**

```bash
git add src/io.h src/io.cpp
git commit -m "feat: binary spike/weight dump io"
```

---

### Task 1.7: Network — Device-Arrays & ein Zeitschritt

**Files:**
- Create: `src/network.cuh`, `src/network.cu`
- Test: `tests/test_network.cu`

- [ ] **Step 1: Failing test schreiben (Spike propagiert pre→post)**

`tests/test_network.cu`:

```cpp
#include "check.h"
#include "network.cuh"
#include "config.cuh"
#include <vector>

int main() {
    // 2 pre, 1 post. Starkes Gewicht -> ein pre-Spike treibt post über Schwelle.
    NetParams np; np.n_pre = 2; np.n_post = 1;
    np.lif.v_thresh = 0.05f;   // niedrige Schwelle, damit ein Schritt reicht
    Network net(np);
    std::vector<float> W = { 2.0f, 2.0f };
    net.set_weights(W);

    std::vector<unsigned char> pre = {1, 0};
    net.step_with_pre_spikes(pre, /*learn=*/false);

    auto post = net.post_spikes();
    // I_post = 2.0; v += (1/20)*(-0+2.0)=0.1 >= 0.05 -> Spike
    CHECK(post.size() == 1);
    CHECK(post[0] == 1);
    REPORT();
}
```

- [ ] **Step 2: Test schlägt fehl (kein network.cuh)**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_network"`
Expected: Compile-Fehler.

- [ ] **Step 3: network.cuh schreiben**

```cpp
#pragma once
#include "config.cuh"
#include <vector>

// Besitzt alle Device-Arrays eines zweischichtigen Netzes (pre -> post)
// und treibt den Zeitschritt-Loop. Lernen (STDP) ist ab Phase 2 aktiv.
class Network {
public:
    explicit Network(NetParams params);
    ~Network();
    Network(const Network&) = delete;
    Network& operator=(const Network&) = delete;

    void set_weights(const std::vector<float>& W);     // Größe n_post*n_pre
    std::vector<float> get_weights() const;

    // Treibt einen Zeitschritt mit extern gegebenen pre-Spikes.
    void step_with_pre_spikes(const std::vector<unsigned char>& pre, bool learn);

    // Treibt einen Zeitschritt, wobei pre-Spikes intern via Poisson aus `rates_hz` erzeugt werden.
    void step_with_rates(const std::vector<float>& rates_hz, bool learn);

    std::vector<unsigned char> post_spikes() const;     // letzter Schritt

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

- [ ] **Step 4: network.cu schreiben**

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
    // 1) Strom aus pre-Spikes
    synapse_current(d_W_, d_pre_, d_I_, p_.n_post, p_.n_pre);
    // 2) laterale Hemmung anhand vorheriger post-Spikes (Phase 2 aktiv via w_inh)
    lateral_inhibition(d_I_, d_post_, p_.n_post, p_.w_inh);
    // 3) Neuronen-Update -> neue post-Spikes
    lif_update(d_v_, d_theta_, d_I_, d_post_, p_.n_post, p_.lif);
    // 4) Traces aktualisieren
    trace_update(d_pre_trace_, d_pre_, p_.n_pre, expf(-p_.lif.dt / p_.stdp.tau_pre));
    trace_update(d_post_trace_, d_post_, p_.n_post, expf(-p_.lif.dt / p_.stdp.tau_post));
    // 5) STDP (nur wenn learn)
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

- [ ] **Step 5: Test grün**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_network && ./build/test_network"`
Expected: `OK`

- [ ] **Step 6: Commit**

```bash
git add src/network.cuh src/network.cu tests/test_network.cu
git commit -m "feat: network device-state + single timestep loop"
```

---

### Task 1.8: Phase-1-Experiment im Treiber + Spike-Raster

**Files:**
- Modify: `src/main.cu`
- Create: `src/mnist.h`, `src/mnist.cpp` (Stub, echte Implementierung in Phase 3)
- Create: `viz/requirements.txt`, `viz/plot_raster.py`

- [ ] **Step 1: mnist.h/.cpp als Stub anlegen (damit Library linkt)**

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
// Echte Implementierung in Task 3.1.
MnistData load_mnist(const std::string&, const std::string&) { return {}; }
```

- [ ] **Step 2: main.cu — Phase-1-Experiment schreiben**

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

    // zufällige, schwache statische Gewichte
    std::vector<float> W((size_t)np.n_post * np.n_pre);
    for (size_t k = 0; k < W.size(); ++k) W[k] = 0.3f;  // konstant, kein Lernen
    net.set_weights(W);

    // konstante Eingaberaten: erste Hälfte aktiv, zweite still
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

- [ ] **Step 3: viz/requirements.txt + plot_raster.py schreiben**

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
plt.xlabel("Zeitschritt"); plt.ylabel("post-Neuron")
plt.title(f"Spike-Raster ({steps} Schritte, {n_post} Neuronen)")
plt.tight_layout(); plt.savefig(out, dpi=120)
print(f"wrote {out} ({ts.size} spikes)")
```

- [ ] **Step 4: Phase 1 bauen & laufen lassen**

Run:
```bash
docker compose run --rm build bash -c "cmake --build build -j && ./build/cllm --phase 1"
```
Expected: `phase1 done: 500 steps, 20 post-neurons -> spikes_phase1.bin`

- [ ] **Step 5: Raster visualisieren & prüfen**

Run:
```bash
docker compose run --rm viz python viz/plot_raster.py spikes_phase1.bin 20 viz/out/raster.png
```
Expected: `viz/out/raster.png` entsteht und zeigt Spikes (nicht leer, nicht komplett gesättigt). **Manuell ansehen** — das ist das Phase-1-Erfolgskriterium.

- [ ] **Step 6: Commit**

```bash
git add src/main.cu src/mnist.h src/mnist.cpp viz/requirements.txt viz/plot_raster.py
git commit -m "feat: phase 1 experiment driver + spike raster viz"
```

---

# PHASE 2 — Plastizität (STDP + laterale Hemmung + Homöostase)

### Task 2.1: Trace-Update implementieren

**Files:**
- Modify: `src/synapse.cu`
- Modify: `tests/test_synapse.cu`

- [ ] **Step 1: Failing test ergänzen**

Füge in `tests/test_synapse.cu` VOR `REPORT();` ein:

```cpp
    {
        // trace = trace*decay + spike. Start 0, Spike, dann zwei Schritte ohne Spike.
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

- [ ] **Step 2: Test schlägt fehl (Stub gibt 0 zurück)**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_synapse && ./build/test_synapse"`
Expected: FAIL bei `CHECK_NEAR(tr, 1.0 ...)`.

- [ ] **Step 3: trace_update-Stub durch echte Implementierung ersetzen**

In `src/synapse.cu` den Stub `void trace_update(...) {}` ersetzen durch:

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

- [ ] **Step 4: Test grün**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_synapse && ./build/test_synapse"`
Expected: `OK`

- [ ] **Step 5: Commit**

```bash
git add src/synapse.cu tests/test_synapse.cu
git commit -m "feat: synaptic trace update kernel"
```

---

### Task 2.2: STDP-Gewichtsupdate implementieren

**Files:**
- Modify: `src/synapse.cu`
- Modify: `tests/test_synapse.cu`

- [ ] **Step 1: Failing test ergänzen (Potenzierung & Depression + Clipping)**

Füge in `tests/test_synapse.cu` VOR `REPORT();` ein:

```cpp
    {
        // 1 post, 1 pre. a_plus=0.1, a_minus=0.2, w_max=1.
        StdpParams sp; sp.a_plus = 0.1f; sp.a_minus = 0.2f; sp.w_max = 1.0f;
        float W = 0.5f, pre_tr = 0.8f, post_tr = 0.3f;
        unsigned char pre = 0, post = 1;   // nur post feuert -> Potenzierung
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

        // jetzt nur pre feuert -> Depression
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

- [ ] **Step 2: Test schlägt fehl (Stub no-op)**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_synapse && ./build/test_synapse"`
Expected: FAIL bei `CHECK_NEAR(W, 0.58 ...)`.

- [ ] **Step 3: stdp_update-Stub ersetzen**

In `src/synapse.cu` den Stub `void stdp_update(...) {}` ersetzen durch:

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
    if (post[j]) dw += p.a_plus  * pre_tr[i];   // Potenzierung
    if (pre[i])  dw -= p.a_minus * post_tr[j];  // Depression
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

- [ ] **Step 4: Test grün**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_synapse && ./build/test_synapse"`
Expected: `OK`

- [ ] **Step 5: Commit**

```bash
git add src/synapse.cu tests/test_synapse.cu
git commit -m "feat: trace-based STDP weight update kernel"
```

---

### Task 2.3: Laterale Hemmung implementieren

**Files:**
- Modify: `src/synapse.cu`
- Modify: `tests/test_synapse.cu`

- [ ] **Step 1: Failing test ergänzen**

Füge in `tests/test_synapse.cu` VOR `REPORT();` ein:

```cpp
    {
        // 3 post-Neuronen, post0 & post2 haben gefeuert. w_inh=0.5.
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

- [ ] **Step 2: Test schlägt fehl (Stub no-op)**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_synapse && ./build/test_synapse"`
Expected: FAIL.

- [ ] **Step 3: lateral_inhibition-Stub ersetzen**

In `src/synapse.cu` den Stub ersetzen durch:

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

> Hinweis: O(n_post²) pro Neuron ist für die Phase-3-Netzgröße (~100 post) unkritisch. Optimierung (eine Reduktion vorab) bei größeren Netzen.

- [ ] **Step 4: Test grün**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_synapse && ./build/test_synapse"`
Expected: `OK`

- [ ] **Step 5: Commit**

```bash
git add src/synapse.cu tests/test_synapse.cu
git commit -m "feat: lateral inhibition (winner-take-all) kernel"
```

---

### Task 2.4: Homöostase-Verhalten testen

**Files:**
- Modify: `tests/test_neuron.cu`

- [ ] **Step 1: Failing test ergänzen (theta wächst bei Spike, hebt Schwelle)**

Füge in `tests/test_neuron.cu` VOR `REPORT();` ein:

```cpp
    {
        // theta_plus>0: nach einem Spike steigt theta, Schwelle effektiv höher.
        LifParams p3; p3.theta_plus = 0.1f; p3.tau_theta = 1e9f; // quasi kein Abkling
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
        CHECK(s == 1);             // v=2 > thresh -> Spike
        CHECK(th > 0.099f);        // theta um ~theta_plus gestiegen
    }
```

- [ ] **Step 2: Test laufen lassen (Kernel kann das bereits)**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_neuron && ./build/test_neuron"`
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add tests/test_neuron.cu
git commit -m "test: homeostatic threshold adaptation"
```

---

### Task 2.5: STDP-Integrationstest auf Netzebene

**Files:**
- Modify: `tests/test_network.cu`

- [ ] **Step 1: Failing/Integrationstest ergänzen (korrelierte Eingabe verstärkt Gewichte)**

Füge in `tests/test_network.cu` VOR `REPORT();` ein:

```cpp
    {
        // 4 pre, 1 post, Lernen an. pre0..1 feuern immer mit post korreliert,
        // pre2..3 nie. Erwartung: W[0],W[1] wachsen, W[2],W[3] nicht.
        NetParams np; np.n_pre = 4; np.n_post = 1;
        np.lif.v_thresh = 0.05f;            // feuert leicht
        np.stdp.a_plus = 0.02f; np.stdp.a_minus = 0.01f; np.stdp.w_max = 1.0f;
        np.stdp.tau_pre = 20.0f; np.stdp.tau_post = 20.0f;
        Network net2(np);
        std::vector<float> W0 = {0.3f, 0.3f, 0.3f, 0.3f};
        net2.set_weights(W0);
        std::vector<unsigned char> pre = {1, 1, 0, 0};
        for (int t = 0; t < 200; ++t) net2.step_with_pre_spikes(pre, /*learn=*/true);
        auto W = net2.get_weights();
        CHECK(W[0] > W0[0]);    // verstärkt (kausal korreliert)
        CHECK(W[1] > W0[1]);
        CHECK_NEAR(W[2], 0.3, 1e-6);   // nie aktiv -> unverändert
        CHECK_NEAR(W[3], 0.3, 1e-6);
    }
```

- [ ] **Step 2: Test laufen lassen**

Run: `docker compose run --rm build bash -c "cmake --build build --target test_network && ./build/test_network"`
Expected: `OK`. Falls `W[0]/W[1]` nicht wachsen: prüfe, dass post tatsächlich feuert (ggf. `v_thresh` senken) — das ist erwartetes Hyperparameter-Tuning, kein Logikfehler.

- [ ] **Step 3: Commit**

```bash
git add tests/test_network.cu
git commit -m "test: network-level STDP potentiation of correlated inputs"
```

---

# PHASE 3 — Unüberwachtes MNIST-Lernen

### Task 3.1: MNIST-Loader (IDX-Format)

**Files:**
- Modify: `src/mnist.cpp`
- Test: `tests/test_network.cu` (kleiner Loader-Smoke nur, falls Daten da) — **oder** separater manueller Check

> MNIST-Dateien (`train-images-idx3-ubyte`, `train-labels-idx1-ubyte`) müssen vorab nach `data/` geladen werden (z.B. von `https://ossci-datasets.s3.amazonaws.com/mnist/`). Das ist ein Daten-Setup-Schritt, kein Code.

- [ ] **Step 1: Echten IDX-Loader in src/mnist.cpp schreiben**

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
    if (!img || !lbl) throw std::runtime_error("MNIST-Dateien nicht gefunden: " + image_path);

    if (read_be_u32(img) != 2051u) throw std::runtime_error("falscher Image-Magic");
    d.n    = (int)read_be_u32(img);
    d.rows = (int)read_be_u32(img);
    d.cols = (int)read_be_u32(img);

    if (read_be_u32(lbl) != 2049u) throw std::runtime_error("falscher Label-Magic");
    int nl = (int)read_be_u32(lbl);
    if (nl != d.n) throw std::runtime_error("Bild/Label-Anzahl ungleich");

    d.images.resize((size_t)d.n * d.rows * d.cols);
    img.read(reinterpret_cast<char*>(d.images.data()), d.images.size());
    d.labels.resize(d.n);
    lbl.read(reinterpret_cast<char*>(d.labels.data()), d.labels.size());
    return d;
}
```

- [ ] **Step 2: Loader-Smoke-Test (manuell, da datenabhängig)**

Run:
```bash
docker compose run --rm build bash -c "cmake --build build -j && ./build/cllm --phase 3-check"
```
(Den `3-check`-Zweig fügt Task 3.2 hinzu; bis dahin überspringen oder erst nach 3.2 ausführen.)

- [ ] **Step 3: Commit**

```bash
git add src/mnist.cpp
git commit -m "feat: MNIST IDX loader"
```

---

### Task 3.2: MNIST→Raten-Encoding & Trainingsschleife im Treiber

**Files:**
- Modify: `src/main.cu`

- [ ] **Step 1: Phase-3-Trainingsschleife schreiben**

Ergänze in `src/main.cu` (neue Funktion + `switch`-Zweige):

```cpp
#include "mnist.h"
#include <algorithm>

// Wandelt ein 28x28-Bild (uint8 0..255) in Eingaberaten (Hz) um.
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
    np.lif.theta_plus = 0.05f;  np.lif.tau_theta = 1.0e6f;   // Homöostase
    np.stdp.a_plus = 0.004f; np.stdp.a_minus = 0.003f; np.stdp.w_max = 1.0f;
    Network net(np);

    // Gewichte zufällig klein initialisieren (deterministisch genug: feste Formel)
    std::vector<float> W((size_t)np.n_post * np.n_pre);
    for (size_t k = 0; k < W.size(); ++k)
        W[k] = 0.1f + 0.2f * float((k * 1103515245u + 12345u) & 0xFFFF) / 65535.0f;
    net.set_weights(W);

    const int present_steps = 100;   // Schritte je Bild
    const int rest_steps    = 20;    // Ruhepause (alle Raten 0) zwischen Bildern
    const int n_train       = 5000;  // Teilmenge; hochskalieren nach Bedarf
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
    std::printf("MNIST geladen: n=%d, %dx%d, label[0]=%d\n",
                mn.n, mn.rows, mn.cols, (int)mn.labels[0]);
    return 0;
}
```

Ergänze im `switch(phase)`:

```cpp
        case 3: return run_phase3();
```

Und im CLI-Parsing einen String-Zweig für `3-check` (oder nutze `--check`): ergänze vor dem `switch` eine Sonderbehandlung:

```cpp
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "3-check") == 0) return run_phase3_check();
```

- [ ] **Step 2: Loader-Check ausführen**

Run:
```bash
docker compose run --rm build bash -c "cmake --build build -j && ./build/cllm --phase 3-check"
```
Expected: `MNIST geladen: n=60000, 28x28, label[0]=5`

- [ ] **Step 3: Kurzes Training (Sanity, kleine n_train)**

Vorübergehend `n_train = 200` setzen, bauen, laufen lassen:
```bash
docker compose run --rm build bash -c "cmake --build build -j && ./build/cllm --phase 3"
```
Expected: `phase3 training done -> weights_phase3.bin` (Datei existiert, Größe = 8 + 100*784*4 Bytes). Danach `n_train` wieder auf 5000 setzen.

- [ ] **Step 4: Commit**

```bash
git add src/main.cu
git commit -m "feat: phase 3 MNIST rate-encoding + unsupervised training loop"
```

---

### Task 3.3: Rezeptive Felder visualisieren

**Files:**
- Create: `viz/plot_receptive_fields.py`

- [ ] **Step 1: plot_receptive_fields.py schreiben**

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
fig.suptitle(f"Rezeptive Felder ({n_post} Neuronen)")
plt.tight_layout(); plt.savefig(out, dpi=150)
print(f"wrote {out}")
```

- [ ] **Step 2: Visualisieren (nach echtem Training mit n_train≈5000+)**

Run:
```bash
docker compose run --rm build bash -c "./build/cllm --phase 3"
docker compose run --rm viz python viz/plot_receptive_fields.py weights_phase3.bin viz/out/receptive_fields.png
```
Expected: `viz/out/receptive_fields.png` — **manuell ansehen**: Mindestens ein Teil der Neuronen sollte ziffernartige/strichartige Muster zeigen (nicht reines Rauschen, nicht alle gleich). Das ist das Kern-Erfolgskriterium von Phase 3.

> Falls nur Rauschen: Hyperparameter justieren (Reihenfolge: `a_plus/a_minus`-Verhältnis, `v_thresh`, `theta_plus`, `present_steps`, `w_inh`). Das ist erwartete experimentelle Arbeit, kein Defekt.

- [ ] **Step 3: Commit**

```bash
git add viz/plot_receptive_fields.py
git commit -m "feat: receptive field visualization"
```

---

### Task 3.4: Klassifikations-Evaluierung (Neuron→Klasse-Zuordnung)

**Files:**
- Modify: `src/main.cu`

- [ ] **Step 1: Eval-Routine schreiben (Diehl&Cook-Zuordnung)**

Ergänze in `src/main.cu`:

```cpp
// Zählt für jedes post-Neuron die Spikes je Klasse über einen Datensatz und
// ordnet jedem Neuron die Klasse mit den meisten Spikes zu. Danach klassifiziert
// es Testbilder per Mehrheit der zugeordneten Neuronen.
static int run_phase3_eval() {
    MnistData mn = load_mnist("data/train-images-idx3-ubyte",
                              "data/train-labels-idx1-ubyte");
    const int px = mn.rows * mn.cols;
    NetParams np; np.n_pre = px; np.n_post = 100; np.w_inh = 0.6f;
    np.lif.v_thresh = 1.0f; np.lif.theta_plus = 0.05f; np.lif.tau_theta = 1.0e6f;
    Network net(np);
    // gelernte Gewichte laden
    {
        std::ifstream f("weights_phase3.bin", std::ios::binary);
        int32_t hdr[2]; f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        std::vector<float> W((size_t)hdr[0]*hdr[1]);
        f.read(reinterpret_cast<char*>(W.data()), W.size()*sizeof(float));
        net.set_weights(W);
    }

    const int present_steps = 100; const float max_hz = 80.0f;
    std::vector<float> zero(px, 0.0f);

    // 1) Zuordnung lernen auf assign_n Beispielen (kein STDP -> learn=false)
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

    // 2) Genauigkeit auf test_n Beispielen (disjunkt)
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

Benötigte Includes oben in `main.cu` ergänzen: `#include <array>`, `#include <fstream>`. Und im CLI-Parsing analog zu `3-check` einen `3-eval`-Zweig hinzufügen:

```cpp
    for (int a = 1; a < argc; ++a)
        if (std::strcmp(argv[a], "--phase") == 0 && a + 1 < argc &&
            std::strcmp(argv[a + 1], "3-eval") == 0) return run_phase3_eval();
```

- [ ] **Step 2: Evaluierung ausführen (nach echtem Training)**

Run:
```bash
docker compose run --rm build bash -c "cmake --build build -j && ./build/cllm --phase 3-eval"
```
Expected: `phase3 eval: accuracy = XX.XX% (.../1000)` — **deutlich über 10 % (Zufall)**. Realistische Zielmarke bei 100 Neuronen und ausreichend Training: grob 70–85 %. Bei niedrigeren Werten zuerst `n_train` erhöhen, dann Hyperparameter tunen.

- [ ] **Step 3: Commit**

```bash
git add src/main.cu
git commit -m "feat: phase 3 classification eval (neuron-to-class assignment)"
```

---

### Task 3.5: README mit Ergebnissen & Reproduktionsschritten aktualisieren

**Files:**
- Modify: `README.md`

- [ ] **Step 1: README um vollständigen Phase-3-Workflow ergänzen**

Ergänze unter "Experiment laufen lassen":

```markdown
## Phase 3: unüberwachtes MNIST-Lernen
1. MNIST nach `data/` legen (train-images-idx3-ubyte, train-labels-idx1-ubyte).
2. Training:    docker compose run --rm build ./build/cllm --phase 3
3. Felder:      docker compose run --rm viz python viz/plot_receptive_fields.py weights_phase3.bin viz/out/receptive_fields.png
4. Genauigkeit: docker compose run --rm build ./build/cllm --phase 3-eval

Erwartung: erkennbare ziffernartige Rezeptive Felder + Klassifikationsgenauigkeit deutlich über Zufall.
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: phase 3 reproduction workflow"
```

---

## Self-Review-Ergebnis (vom Plan-Autor)

- **Spec-Abdeckung:** Phase 0 (Docker/CUDA-Build, GPU-Check) → Task 0.1–0.3. Phase 1 (LIF, Poisson, Strom, Raster) → Task 1.1–1.8. Phase 2 (STDP, laterale Hemmung, Homöostase) → Task 2.1–2.5. Phase 3 (MNIST unüberwacht, Rezeptive Felder, Eval) → Task 3.1–3.5. Modulgrenzen aus Spec §3 eingehalten (neuron/encoder/synapse/network/io/mnist + viz getrennt). Phase 4/5 bewusst außerhalb des Scopes.
- **Platzhalter-Scan:** Keine TODO/TBD in Implementierungsschritten. Phase-2-Funktionen existieren ab Task 1.5 als klar markierte, kompilierbare Stubs und werden in 2.1–2.3 testgetrieben ersetzt — bewusste Reihenfolge, kein offener Platzhalter.
- **Typ-Konsistenz:** Signaturen `lif_update`, `poisson_encode`, `synapse_current`, `trace_update`, `stdp_update`, `lateral_inhibition` identisch zwischen `*.cuh`, Stubs, finaler Implementierung und Tests. `Network`-API (`set_weights`/`get_weights`/`step_with_pre_spikes`/`step_with_rates`/`post_spikes`) über Tasks 1.7, 2.5, 3.2, 3.4 konsistent. `W` durchgehend row-major `[post][pre]`, Index `j*n_pre+i`.
- **Bekannte experimentelle Punkte:** Lernerfolg in Phase 3 hängt an Hyperparametern; Plan markiert die Tuning-Reihenfolge explizit und definiert messbare Erfolgskriterien (Felder sichtbar, Accuracy ≫ 10 %).
```
