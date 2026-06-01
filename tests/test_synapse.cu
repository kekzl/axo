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
