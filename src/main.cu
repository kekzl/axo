#include <cstdio>
#include "cuda_check.cuh"

__global__ void hello_kernel(int* out) { out[threadIdx.x] = threadIdx.x * threadIdx.x; }

int main() {
    constexpr int N = 8;
    int* d_out;
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(int)));
    hello_kernel<<<1, N>>>(d_out);
    CUDA_CHECK(cudaDeviceSynchronize());
    int h_out[N];
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_out));
    std::printf("kernel ok: %d %d %d ... %d\n", h_out[0], h_out[1], h_out[2], h_out[7]);
    return 0;
}
