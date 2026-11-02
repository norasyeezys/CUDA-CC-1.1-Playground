#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <math.h>

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 256   // CC 1.1 safe
#endif

// Block kernel: accumulate three partial sums in one pass:
// S_N   = sum_{k=0..N}   (-1)^k / (2k+1)
// S_N1  = sum_{k=0..N+1} (-1)^k / (2k+1)
// S_N2  = sum_{k=0..N+2} (-1)^k / (2k+1)
__global__ void leibniz_block_sum_triple(float* outN, float* outN1, float* outN2, int N) {
    __shared__ float sN[BLOCK_SIZE];
    __shared__ float sN1[BLOCK_SIZE];
    __shared__ float sN2[BLOCK_SIZE];

    int tid    = threadIdx.x;
    int gid    = blockIdx.x * blockDim.x + tid;
    int stride = blockDim.x * gridDim.x;

    float localN  = 0.0f;
    float localN1 = 0.0f;
    float localN2 = 0.0f;

    int limit = N + 2;
    for (int k = gid; k <= limit; k += stride) {
        float sign = (k & 1) ? -1.0f : 1.0f;
        float term = sign / (2.0f * k + 1.0f);

        if (k <= N) {
            localN  += term;
            localN1 += term;
            localN2 += term;
        } else if (k == N + 1) {
            localN1 += term;
            localN2 += term;
        } else { // k == N+2
            localN2 += term;
        }
    }

    sN[tid]  = localN;
    sN1[tid] = localN1;
    sN2[tid] = localN2;
    __syncthreads();

    // in-block reduction for all three
    for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
        if (tid < offset) {
            sN[tid]  += sN[tid + offset];
            sN1[tid] += sN1[tid + offset];
            sN2[tid] += sN2[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        outN[blockIdx.x]  = sN[0];
        outN1[blockIdx.x] = sN1[0];
        outN2[blockIdx.x] = sN2[0];
    }
}

// Generic reduction: sum an array of length N → write block partials to out.
// Call repeatedly until count == 1. (CC 1.1 friendly)
__global__ void reduce_sum(const float* __restrict__ in, float* out, int N) {
    __shared__ float s[BLOCK_SIZE];
    int tid    = threadIdx.x;
    int gid    = blockIdx.x * blockDim.x + tid;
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

// Combine kernel: h(N) = (S_N + 2*S_{N+1} + S_{N+2})/4;  π = 4*h(N)
__global__ void combine_h_kernel(const float* d_SN, const float* d_SN1, const float* d_SN2, float* d_pi) {
    if (threadIdx.x == 0) {
        float hN = 0.25f * (d_SN[0] + 2.0f * d_SN1[0] + d_SN2[0]);
        d_pi[0] = 4.0f * hN;
    }
}

static inline int launch_blocks(int n) {
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (blocks > 256) blocks = 256; // keep sane on CC 1.1
    if (blocks < 1) blocks = 1;
    return blocks;
}

// In-place device reduction: after return, *pin points to a device array of size 1 with the sum.
static void device_reduce_inplace(float** pin, float** pscratch, int count) {
    int cur = count;
    float* in  = *pin;
    float* out = *pscratch;
    while (cur > 1) {
        int rBlocks = (cur + BLOCK_SIZE - 1) / BLOCK_SIZE;
        if (rBlocks > 256) rBlocks = 256;
        reduce_sum<<<rBlocks, BLOCK_SIZE>>>(in, out, cur);
        cudaDeviceSynchronize();
        cur = rBlocks;
        float* t = in; in = out; out = t;
    }
    *pin = in;       // now 'in' points to a single-float device array
    *pscratch = out; // scratch preserved for reuse
}

int main(int argc, char* argv[]) {
    int N = 105; // default
    if (argc == 2) {
        N = atoi(argv[1]);
        if (N < 1) { printf("N must be >= 1\n"); return 1; }
    }

    cudaEvent_t start, stop; cudaEventCreate(&start); cudaEventCreate(&stop);
    cudaEventRecord(start, 0);

    // Pass 1: block partials for S_N, S_{N+1}, S_{N+2}
    int blocks = launch_blocks(N + 3);
    float *d_partN, *d_partN1, *d_partN2, *d_tmp;
    cudaMalloc((void**)&d_partN,  blocks * sizeof(float));
    cudaMalloc((void**)&d_partN1, blocks * sizeof(float));
    cudaMalloc((void**)&d_partN2, blocks * sizeof(float));
    cudaMalloc((void**)&d_tmp,    blocks * sizeof(float)); // scratch

    leibniz_block_sum_triple<<<blocks, BLOCK_SIZE>>>(d_partN, d_partN1, d_partN2, N);
    cudaDeviceSynchronize();

    // Reduce each partial array to a single device scalar (no host summing)
    float *d_SN  = d_partN,  *scratch1 = d_tmp;
    float *d_SN1 = d_partN1, *scratch2 = d_tmp;
    float *d_SN2 = d_partN2, *scratch3 = d_tmp;

    device_reduce_inplace(&d_SN,  &scratch1, blocks);
    device_reduce_inplace(&d_SN1, &scratch2, blocks);
    device_reduce_inplace(&d_SN2, &scratch3, blocks);

    // Combine on GPU: compute π_h into a device scalar
    float* d_pi; cudaMalloc((void**)&d_pi, sizeof(float));
    combine_h_kernel<<<1,1>>>(d_SN, d_SN1, d_SN2, d_pi);
    cudaDeviceSynchronize();

    // Copy final π estimate back
    float pi_est = 0.0f;
    cudaMemcpy(&pi_est, d_pi, sizeof(float), cudaMemcpyDeviceToHost);

    cudaEventRecord(stop, 0); cudaEventSynchronize(stop);
    float ms = 0.0f; cudaEventElapsedTime(&ms, start, stop);

    printf("h(N)  with N=%d  → pi ≈ %.10f\n", N, pi_est);
    printf("abs error: %.10f\n", fabsf(pi_est - 3.141592653589));
    printf("GPU time (ms): %.4f\n", ms);

    cudaFree(d_partN); cudaFree(d_partN1); cudaFree(d_partN2);
    cudaFree(d_tmp); cudaFree(d_pi);
    return 0;
}
