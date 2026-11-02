#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <math.h>

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 256   // CC 1.1 safe
#endif

// Generate & sum Leibniz terms for k in [0, M): t_k = (-1)^k / (2k+1)
// Grid-stride loop → per-thread partial; then block reduce → out[blockIdx.x]
__global__ void leibniz_block_sum(float* out, int M) {
    __shared__ float s[BLOCK_SIZE];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    int stride = blockDim.x * gridDim.x;

    float local = 0.0f;
    for (int k = gid; k < M; k += stride) {
        float sign = (k & 1) ? -1.0f : 1.0f;
        local += sign / (2.0f * k + 1.0f);
    }

    s[tid] = local;
    __syncthreads();

    // In-block reduction
    for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
        if (tid < offset) s[tid] += s[tid + offset];
        __syncthreads();
    }

    if (tid == 0) out[blockIdx.x] = s[0];
}

// Generic reduction: sum an array of length N -> writes block partials to out.
// Call repeatedly until count == 1.
__global__ void reduce_sum(const float* __restrict__ in, float* out, int N) {
    __shared__ float s[BLOCK_SIZE];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    int stride = blockDim.x * gridDim.x;

    float local = 0.0f;
    for (int i = gid; i < N; i += stride) local += in[i];

    s[tid] = local;
    __syncthreads();

    for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
        if (tid < offset) s[tid] += s[tid + offset];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = s[0];
}

static inline int launch_blocks(int n) {
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (blocks > 256) blocks = 256; // keep it sane on CC1.1
    if (blocks < 1) blocks = 1;
    return blocks;
}

int main(int argc, char* argv[]) {
    int N = 100000; // default terms for f(N)
    if (argc == 2) {
        N = atoi(argv[1]);
        if (N < 1) { printf("N must be >= 1\n"); return 1; }
    }

    // Timing
    cudaEvent_t start, stop; cudaEventCreate(&start); cudaEventCreate(&stop);
    cudaEventRecord(start, 0);

    // First pass: compute block partials of S_N directly (no temp term array)
    int blocks = launch_blocks(N);
    float *d_partA, *d_partB;
    cudaMalloc((void**)&d_partA, blocks * sizeof(float));
    cudaMalloc((void**)&d_partB, blocks * sizeof(float));

    leibniz_block_sum<<<blocks, BLOCK_SIZE>>>(d_partA, N);
    cudaDeviceSynchronize();

    // Reduce partials entirely on GPU until one value remains
    int curCount = blocks;
    float *in = d_partA, *out = d_partB;
    while (curCount > 1) {
        int rBlocks = launch_blocks(curCount);
        reduce_sum<<<rBlocks, BLOCK_SIZE>>>(in, out, curCount);
        cudaDeviceSynchronize();
        curCount = rBlocks;
        // swap buffers
        float* tmp = in; in = out; out = tmp;
    }

    // Copy the single partial (S_N) back
    float S_N = 0.0f;
    cudaMemcpy(&S_N, in, sizeof(float), cudaMemcpyDeviceToHost);

    float pi_est = 4.0f * S_N;

    cudaEventRecord(stop, 0); cudaEventSynchronize(stop);
    float ms = 0.0f; cudaEventElapsedTime(&ms, start, stop);

    printf("f(N)  with N=%d  → pi ≈ %.10f\n", N, pi_est);
    printf("abs error: %.10f\n", fabsf(pi_est - 3.141592653589));
    printf("GPU time (ms): %.4f\n", ms);

    cudaFree(d_partA); cudaFree(d_partB);
    return 0;
}
