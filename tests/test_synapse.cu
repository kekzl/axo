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

    REPORT();
}
