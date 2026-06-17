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

__global__ void normalize_kernel(float* W, int n_post, int n_pre, float target) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_post) return;
    float* row = W + (size_t)j * n_pre;
    float s = 0.0f;
    for (int i = 0; i < n_pre; ++i) s += row[i];
    if (s <= 1e-12f) return;
    float scale = target / s;
    for (int i = 0; i < n_pre; ++i) row[i] *= scale;
}

void normalize_weights(float* W, int n_post, int n_pre, float target) {
    if (target <= 0.0f) return;
    normalize_kernel<<<grid(n_post), BLOCK>>>(W, n_post, n_pre, target);
    CUDA_CHECK(cudaGetLastError());
}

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

__global__ void rstdp_accum_kernel(float* elig, const unsigned char* pre,
                                   const unsigned char* post, const float* pre_tr,
                                   const float* post_tr, int n_post, int n_pre,
                                   StdpParams p, float decay) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_post * n_pre) return;
    int j = idx / n_pre;   // post
    int i = idx % n_pre;   // pre
    float dw = 0.0f;
    if (post[j]) dw += p.a_plus  * pre_tr[i];
    if (pre[i])  dw -= p.a_minus * post_tr[j];
    elig[idx] = elig[idx] * decay + dw;
}

void rstdp_accumulate(float* elig, const unsigned char* pre_spikes,
                      const unsigned char* post_spikes, const float* pre_trace,
                      const float* post_trace, int n_post, int n_pre,
                      StdpParams p, float elig_decay) {
    int total = n_post * n_pre;
    rstdp_accum_kernel<<<grid(total), BLOCK>>>(elig, pre_spikes, post_spikes,
                                               pre_trace, post_trace, n_post, n_pre,
                                               p, elig_decay);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void reward_kernel(float* W, const float* elig, int n_post, int n_pre,
                              float lr, float d, float w_max) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_post * n_pre) return;
    float w = W[idx] + lr * d * elig[idx];
    W[idx] = fminf(fmaxf(w, 0.0f), w_max);
}

void reward_update(float* W, const float* elig, int n_post, int n_pre,
                   float lr, float d, float w_max) {
    int total = n_post * n_pre;
    reward_kernel<<<grid(total), BLOCK>>>(W, elig, n_post, n_pre, lr, d, w_max);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void reward_vec_kernel(float* W, const float* elig, const float* d,
                                  int n_post, int n_pre, float lr, float w_max) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_post * n_pre) return;
    int j = idx / n_pre;   // post -> selects the modulator d[j]
    float w = W[idx] + lr * d[j] * elig[idx];
    W[idx] = fminf(fmaxf(w, 0.0f), w_max);
}

void reward_update_vec(float* W, const float* elig, const float* d_per_post,
                       int n_post, int n_pre, float lr, float w_max) {
    int total = n_post * n_pre;
    reward_vec_kernel<<<grid(total), BLOCK>>>(W, elig, d_per_post, n_post, n_pre,
                                              lr, w_max);
    CUDA_CHECK(cudaGetLastError());
}
