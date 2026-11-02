#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <math.h>

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 256
#endif

// One pass → produce two block partial sums:
// S_N   = sum_{k=0..N}   t_k
// S_N1  = sum_{k=0..N+1} t_k
// We accumulate both simultaneously to avoid extra global passes.
__global__ void leibniz_block_sum_dual(float* outN, float* outN1, int N) {
    __shared__ float sN[BLOCK_SIZE];
    __shared__ float sN1[BLOCK_SIZE];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    int stride = blockDim.x * gridDim.x;

    float localN  = 0.0f;
    float localN1 = 0.0f;

    int limit = N + 1; // we need up to N+1 for S_{N+1}
    for (int k = gid; k <= limit; k += stride) {
        float sign = (k & 1) ? -1.0f : 1.0f;
        float term = sign / (2.0f * k + 1.0f);
        if (k <= N) {
            localN  += term;
            localN1 += term;
        } else { // k == N+1
            localN1 += term;
        }
    }

    sN[tid]  = localN;
    sN1[tid] = localN1;
    __syncthreads();

    for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
        if (tid < offset) {
            sN[tid]  += sN[tid + offset];
            sN1[tid] += sN1[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        outN[blockIdx.x]  = sN[0];
        outN1[blockIdx.x] = sN1[0];
    }
}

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
    if (blocks > 256) blocks = 256;
    if (blocks < 1) blocks = 1;
    return blocks;
}

static float full_reduce(float* d_in, float* d_tmp, int count) {
    int cur = count;
    float *in = d_in, *out = d_tmp;
    while (cur > 1) {
        int rBlocks = (cur + BLOCK_SIZE - 1) / BLOCK_SIZE;
        if (rBlocks > 256) rBlocks = 256;
        reduce_sum<<<rBlocks, BLOCK_SIZE>>>(in, out, cur);
        cudaDeviceSynchronize();
        cur = rBlocks;
        float* t = in; in = out; out = t;
    }
    float h = 0.0f;
    cudaMemcpy(&h, in, sizeof(float), cudaMemcpyDeviceToHost);
    return h;
}

int main(int argc, char* argv[]) {
    int N = 1715; // default
    if (argc == 2) {
        N = atoi(argv[1]);
        if (N < 1) { printf("N must be >= 1\n"); return 1; }
    }

    cudaEvent_t start, stop; cudaEventCreate(&start); cudaEventCreate(&stop);
    cudaEventRecord(start, 0);

    int blocks = launch_blocks(N + 2);
    float *d_partN, *d_partN1, *d_tmp;
    cudaMalloc((void**)&d_partN,  blocks * sizeof(float));
    cudaMalloc((void**)&d_partN1, blocks * sizeof(float));
    cudaMalloc((void**)&d_tmp,    blocks * sizeof(float)); // scratch for reductions

    leibniz_block_sum_dual<<<blocks, BLOCK_SIZE>>>(d_partN, d_partN1, N);
    cudaDeviceSynchronize();

    float S_N  = full_reduce(d_partN,  d_tmp, blocks);
    float S_N1 = full_reduce(d_partN1, d_tmp, blocks);

    float gN = 0.5f * (S_N + S_N1);
    float pi_est = 4.0f * gN;

    cudaEventRecord(stop, 0); cudaEventSynchronize(stop);
    float ms = 0.0f; cudaEventElapsedTime(&ms, start, stop);

    printf("g(N)  with N=%d  → pi ≈ %.10f\n", N, pi_est);
    printf("abs error: %.10f\n", fabsf(pi_est - 3.141592653589));
    printf("GPU time (ms): %.4f\n", ms);

    cudaFree(d_partN); cudaFree(d_partN1); cudaFree(d_tmp);
    return 0;
}
