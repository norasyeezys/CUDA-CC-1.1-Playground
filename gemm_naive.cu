#include <stdio.h>
#include <stdlib.h>
#include <cuda.h>

#ifndef BX
#define BX 16   // blockDim.x
#endif
#ifndef BY
#define BY 16   // blockDim.y
#endif

__global__ void gemm_naive(const float* __restrict__ A,
                           const float* __restrict__ B,
                           float* __restrict__ C,
                           int M, int K, int N) {
    int col = blockIdx.x * blockDim.x + threadIdx.x; // 0..N-1
    int row = blockIdx.y * blockDim.y + threadIdx.y; // 0..M-1
    if (row >= M || col >= N) return;

    float acc = 0.0f;
    int aBase = row * K;
    for (int k = 0; k < K; ++k) {
        acc += A[aBase + k] * B[k * N + col];
    }
    C[row * N + col] = acc;
}

static void usage(const char* p) {
    printf("Usage:\n  %s M K N  <M*K A(row-major)>  <K*N B(row-major)>\n", p);
    printf("Example:\n  %s 2 3 2   1 2 3  4 5 6    7 8  9 10  11 12\n", p);
    printf("  # A=[ [1 2 3],[4 5 6] ], B=[ [7 8],[9 10],[11 12] ] -> C=[ [58 64],[139 154] ]\n");
}

int main(int argc, char** argv) {
    if (argc < 4) { usage(argv[0]); return 1; }
    const int M = atoi(argv[1]);
    const int K = atoi(argv[2]);
    const int N = atoi(argv[3]);
    if (M<=0 || K<=0 || N<=0) { fprintf(stderr,"Dims must be positive\n"); return 1; }

    const int need = 1 + 3 + M*K + K*N;
    if (argc != need) {
        fprintf(stderr, "Expected %d numeric args after dims, got %d\n", M*K + K*N, argc - 4);
        usage(argv[0]);
        return 1;
    }

    // host alloc
    float *hA = (float*)malloc(M*K*sizeof(float));
    float *hB = (float*)malloc(K*N*sizeof(float));
    float *hC = (float*)malloc(M*N*sizeof(float));
    if (!hA || !hB || !hC) { fprintf(stderr,"host alloc failed\n"); return 1; }

    // parse
    int idx = 4;
    for (int i=0;i<M*K;++i) hA[i] = (float)atof(argv[idx++]);
    for (int i=0;i<K*N;++i) hB[i] = (float)atof(argv[idx++]);

    // device alloc
    float *dA=0, *dB=0, *dC=0;
    cudaMalloc((void**)&dA, M*K*sizeof(float));
    cudaMalloc((void**)&dB, K*N*sizeof(float));
    cudaMalloc((void**)&dC, M*N*sizeof(float));
    cudaMemcpy(dA, hA, M*K*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB, K*N*sizeof(float), cudaMemcpyHostToDevice);

    dim3 block(BX, BY, 1);
    dim3 grid( (N + BX - 1)/BX, (M + BY - 1)/BY, 1 );

    // time kernel
    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);
    cudaEventRecord(start, 0);
    gemm_naive<<<grid, block>>>(dA, dB, dC, M, K, N);
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr,"Kernel error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    cudaMemcpy(hC, dC, M*N*sizeof(float), cudaMemcpyDeviceToHost);

    // output (small matrices full; large -> preview + checksum)
    if (M*N <= 64) {
        printf("C =\n");
        for (int i=0;i<M;++i) {
            for (int j=0;j<N;++j) printf("%g ", hC[i*N + j]);
            printf("\n");
        }
    } else {
        printf("C[0:4,0:4] preview:\n");
        int pm = (M<4?M:4), pn = (N<4?N:4);
        for (int i=0;i<pm;++i) {
            for (int j=0;j<pn;++j) printf("%g ", hC[i*N + j]);
            printf("\n");
        }
        double sum=0.0; for (int i=0;i<M*N;++i) sum += hC[i];
        printf("checksum sum(C) = %.10f\n", sum);
    }
    printf("kernel time = %.6f ms  (M=%d, K=%d, N=%d, BX=%d, BY=%d)\n", ms, M, K, N, BX, BY);

    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    free(hA); free(hB); free(hC);
    return 0;
}
