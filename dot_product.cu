#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda.h>

#ifndef TPB
#define TPB 256   // threads per block (safe on sm_11)
#endif

__global__ void dot_kernel(const float *a, const float *b, float *blockSums, int N) {
    __shared__ float cache[TPB];
    int gid  = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x;

    float acc = 0.0f;
    // grid-stride loop
    while (gid < N) {
        acc += a[gid] * b[gid];
        gid += blockDim.x * gridDim.x;    }
    cache[lane] = acc;
    __syncthreads();

    // shared-memory reduction
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (lane < s) cache[lane] += cache[lane + s];
        __syncthreads();
    }
    if (lane == 0) blockSums[blockIdx.x] = cache[0];
}

int main(int argc, char **argv) {
    if (argc < 4) {
        printf("Usage: %s <a0> <a1> ... . <b0> <b1> ...\n", argv[0]);
        return 1;
    }

    // find '.' separator
    int sep = -1;
    for (int i = 1; i < argc; ++i) { if (strcmp(argv[i], ".") == 0) { sep = i; break; } }
    if (sep == -1) { printf("Missing '.' separator\n"); return 1; }

    int Na = sep - 1;
    int Nb = argc - sep - 1;
    if (Na <= 0 || Nb <= 0 || Na != Nb) {
        printf("Vector lengths must match. Got %d and %d.\n", Na, Nb);
        return 1;
    }
    int N = Na;

    // host input
    float *h_a = (float*)malloc(N * sizeof(float));
    float *h_b = (float*)malloc(N * sizeof(float));
    for (int i = 0; i < N; ++i) h_a[i] = (float)atof(argv[1 + i]);
    for (int i = 0; i < N; ++i) h_b[i] = (float)atof(argv[sep + 1 + i]);

    // device buffers
    float *d_a, *d_b, *d_blockSums;
    int blocks = (N + TPB - 1) / TPB;
    if (blocks < 1) blocks = 1;

    cudaMalloc((void**)&d_a, N * sizeof(float));
    cudaMalloc((void**)&d_b, N * sizeof(float));
    cudaMalloc((void**)&d_blockSums, blocks * sizeof(float));
    cudaMemcpy(d_a, h_a, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, N * sizeof(float), cudaMemcpyHostToDevice);

    // benchmark kernel time with CUDA events
    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);
    cudaEventRecord(start, 0);
    dot_kernel<<<blocks, TPB>>>(d_a, d_b, d_blockSums, N);
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    float ms = 0.0f; cudaEventElapsedTime(&ms, start, stop);

    // bring back partials and finalize on host
    float *h_blockSums = (float*)malloc(blocks * sizeof(float));
    cudaMemcpy(h_blockSums, d_blockSums, blocks * sizeof(float), cudaMemcpyDeviceToHost);
    float dot = 0.0f; for (int i = 0; i < blocks; ++i) dot += h_blockSums[i];

    printf("dot = %.10g\n", dot);
    printf("N = %d\nblocks = %d\nTPB = %d\nkernel = %.3f ms\n", N, blocks, TPB, ms);

    // cleanup
    free(h_a); free(h_b); free(h_blockSums);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_blockSums);
    return 0;
}
