#include "check.h"
#include "synapse.cuh"
#include "config.cuh"
#include "cuda_check.cuh"
#include <vector>

int main() {
    // reward_update: W = clip(W + lr*d*elig)
    {
        float W = 0.5f, E = 0.05f;
        float *dW, *dE;
        CUDA_CHECK(cudaMalloc(&dW, 4)); CUDA_CHECK(cudaMalloc(&dE, 4));
        CUDA_CHECK(cudaMemcpy(dW, &W, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dE, &E, 4, cudaMemcpyHostToDevice));
        reward_update(dW, dE, 1, 1, /*lr=*/1.0f, /*d=*/1.0f, /*w_max=*/1.0f);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&W, dW, 4, cudaMemcpyDeviceToHost));
        CHECK_NEAR(W, 0.55, 1e-6);
        CUDA_CHECK(cudaMemcpy(dW, &W, 4, cudaMemcpyHostToDevice));
        reward_update(dW, dE, 1, 1, 1.0f, -1.0f, 1.0f);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&W, dW, 4, cudaMemcpyDeviceToHost));
        CHECK_NEAR(W, 0.50, 1e-6);   // 0.55 - 0.05
    }
    // rstdp_accumulate: elig = elig*decay + dw, kein W beteiligt
    {
        StdpParams p; p.a_plus = 0.1f; p.a_minus = 0.2f;
        float elig = 0.0f, pre_tr = 0.8f, post_tr = 0.3f;
        unsigned char pre = 0, post = 1;
        float *de, *dpt, *dqt; unsigned char *dpre, *dpost;
        CUDA_CHECK(cudaMalloc(&de, 4)); CUDA_CHECK(cudaMalloc(&dpt, 4));
        CUDA_CHECK(cudaMalloc(&dqt, 4)); CUDA_CHECK(cudaMalloc(&dpre, 1));
        CUDA_CHECK(cudaMalloc(&dpost, 1));
        CUDA_CHECK(cudaMemcpy(de, &elig, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dpt, &pre_tr, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dqt, &post_tr, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dpre, &pre, 1, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dpost, &post, 1, cudaMemcpyHostToDevice));
        // post feuert -> dw = a_plus*pre_tr = 0.08; elig = 0*0.9 + 0.08
        rstdp_accumulate(de, dpre, dpost, dpt, dqt, 1, 1, p, /*decay=*/0.9f);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&elig, de, 4, cudaMemcpyDeviceToHost));
        CHECK_NEAR(elig, 0.08, 1e-6);
        // nur pre feuert -> dw = -a_minus*post_tr = -0.06; elig = 0.08*0.9 - 0.06
        pre = 1; post = 0;
        CUDA_CHECK(cudaMemcpy(dpre, &pre, 1, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dpost, &post, 1, cudaMemcpyHostToDevice));
        rstdp_accumulate(de, dpre, dpost, dpt, dqt, 1, 1, p, 0.9f);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&elig, de, 4, cudaMemcpyDeviceToHost));
        CHECK_NEAR(elig, 0.08 * 0.9 - 0.06, 1e-6);   // 0.012
    }
    REPORT();
}
