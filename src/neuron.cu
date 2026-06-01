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
