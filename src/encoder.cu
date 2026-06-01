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
