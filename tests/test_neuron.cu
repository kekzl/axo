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

    REPORT();
}
