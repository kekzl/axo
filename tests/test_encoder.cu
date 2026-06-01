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
