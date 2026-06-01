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
