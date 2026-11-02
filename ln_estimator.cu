#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

__device__ float ln_approx(float x, int terms) {
    float result = 0.0f;
    float numer = x;
    float denom = 1.0f;
    int sign = 1;

    for (int i = 1, n = 1; i <= terms; ++i, n += 1) {
        result += sign * numer / denom;
        numer *= x;
        denom += 1;
        sign *= -1;
    }
    return result;
}

__global__ void ln_kernel(float *out, float x, int terms) {
    int tid = threadIdx.x;
    if (tid == 0) {
        out[0] = ln_approx(x, terms);
    }
}

int main(int argc, char* argv[]) {
    float x = 0.5f;
    int terms = 30;

    if (argc == 2) {
        terms = atoi(argv[1]);
    } else if (argc == 3) {
        x = atof(argv[1]);
        terms = atoi(argv[2]);
    } else {
        printf("Usage: %s [<x>] <terms>\n", argv[0]);
        printf("If <x> not provided, defaults to 0.5\n");
    }

    if (terms < 1 || terms > 500) {
        printf("Please enter a number of terms between 1 and 500\n");
        return 1;
    }

    if (atof(argv[1]) > 1) {
        printf("Please enter a number <= 1.\n");
    }

    float* h_result = (float*)malloc(sizeof(float));
    float* d_result;
    cudaMalloc((void**)&d_result, sizeof(float));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, 0);

    ln_kernel<<<1, 1>>>(d_result, x, terms);

    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);

    float elapsed_ms = 0.0f;
    cudaEventElapsedTime(&elapsed_ms, start, stop);

    cudaMemcpy(h_result, d_result, sizeof(float), cudaMemcpyDeviceToHost);

    printf("ln_approx(1 + %.4f) with %d terms (float32): %.10f\n", x, terms, h_result[0]);
    printf("Actual ln(1 + %.4f): %.10f\n", x, logf(x + 1));
    printf("Relative Error: %.10f\n", fabsf(h_result[0] - logf(x + 1)));
    printf("Kernel Execution Time: %.4f ms\n", elapsed_ms);

    cudaFree(d_result);
    free(h_result);
    return 0;
}
