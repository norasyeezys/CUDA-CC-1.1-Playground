#include <stdio.h>
#include <stdlib.h>
#include <cuda.h>

__global__ void taylor_e_kernel(float* terms, int N) {
    int i = threadIdx.x;
    if (i >= N) return;

    float term = 1.0f;
    for (int j = 1; j <= i; ++j) {
        term /= j;
    }

    terms[i] = term;
}

int main(int argc, char* argv[]) {
    if (argc != 2) {
        printf("Usage %s <number of events>\n", argv[0]);
        return 1;
    }

    int N = atoi(argv[1]);
    if (N <= 0 || N > 512) {
        printf("Please enter a positive integer <= 512\n");
        return 1;
    }

    float* h_terms = (float*)malloc(N * sizeof(float));
    float* d_terms;
    cudaMalloc((void**)&d_terms, N * sizeof(float));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, 0);

    taylor_e_kernel<<<1, N>>>(d_terms, N);

    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);

    float elapsed_ms = 0.0f;
    cudaEventElapsedTime(&elapsed_ms, start, stop);

    cudaMemcpy(h_terms, d_terms, N * sizeof(float), cudaMemcpyDeviceToHost);

    float e_estimate = 0.0f;
    for (int i = 0; i < N; ++i) {
        e_estimate += h_terms[i];
    }

    printf("Computed e with %d terms (float32): %.10f\n", N, e_estimate);
    printf("Actual e (reference): 2.7182818284\n");
    printf("Relative Error: %.10f\n", fabsf(e_estimate - 2.7182818284));
    printf("Kernel Execution Time: %.4f ms\n", elapsed_ms);

    cudaFree(d_terms);
    free(h_terms);
    return 0;

}
