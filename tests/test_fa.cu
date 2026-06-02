#include "check.h"
#include "synapse.cuh"
#include "config.cuh"
#include "cuda_check.cuh"
#include <vector>

// Feedback-Alignment-Primitive: pro-Post-Neuron modulierter Update.
// W[j,i] = clip(W[j,i] + lr*d[j]*elig[j,i]). Jede Zeile (post-Neuron j) bekommt
// ihren eigenen Modulator d[j] — anders als reward_update (globaler Skalar).
int main() {
    const int n_post = 2, n_pre = 3, total = n_post * n_pre;
    // W = 0.5 ueberall; elig zeilenweise unterschiedlich.
    std::vector<float> W(total, 0.5f);
    std::vector<float> E = { 0.1f, 0.2f, 0.3f,    // post 0
                             0.4f, 0.5f, 0.6f };  // post 1
    std::vector<float> d = { 1.0f, -1.0f };       // post0: +, post1: -

    float *dW, *dE, *dD;
    CUDA_CHECK(cudaMalloc(&dW, total * 4));
    CUDA_CHECK(cudaMalloc(&dE, total * 4));
    CUDA_CHECK(cudaMalloc(&dD, n_post * 4));
    CUDA_CHECK(cudaMemcpy(dW, W.data(), total * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dE, E.data(), total * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dD, d.data(), n_post * 4, cudaMemcpyHostToDevice));

    reward_update_vec(dW, dE, dD, n_post, n_pre, /*lr=*/0.5f, /*w_max=*/1.0f);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(W.data(), dW, total * 4, cudaMemcpyDeviceToHost));

    // post 0 (d=+1): W += 0.5*1*elig
    CHECK_NEAR(W[0], 0.5 + 0.5 * 0.1, 1e-6);
    CHECK_NEAR(W[1], 0.5 + 0.5 * 0.2, 1e-6);
    CHECK_NEAR(W[2], 0.5 + 0.5 * 0.3, 1e-6);
    // post 1 (d=-1): W -= 0.5*elig
    CHECK_NEAR(W[3], 0.5 - 0.5 * 0.4, 1e-6);
    CHECK_NEAR(W[4], 0.5 - 0.5 * 0.5, 1e-6);
    CHECK_NEAR(W[5], 0.5 - 0.5 * 0.6, 1e-6);   // 0.5-0.3 = 0.2

    // Clipping: grosser positiver Schub -> auf w_max=1.0 begrenzt.
    std::vector<float> W2 = { 0.9f };
    std::vector<float> E2 = { 1.0f };
    std::vector<float> d2 = { 1.0f };
    float *dW2, *dE2, *dD2;
    CUDA_CHECK(cudaMalloc(&dW2, 4)); CUDA_CHECK(cudaMalloc(&dE2, 4));
    CUDA_CHECK(cudaMalloc(&dD2, 4));
    CUDA_CHECK(cudaMemcpy(dW2, W2.data(), 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dE2, E2.data(), 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dD2, d2.data(), 4, cudaMemcpyHostToDevice));
    reward_update_vec(dW2, dE2, dD2, 1, 1, /*lr=*/1.0f, /*w_max=*/1.0f);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(W2.data(), dW2, 4, cudaMemcpyDeviceToHost));
    CHECK_NEAR(W2[0], 1.0, 1e-6);   // 0.9+1.0 -> geclippt auf 1.0

    REPORT();
}
