#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

// Compute exp(x) using Taylor series
__device__ float exp_approx(float x, int terms) {
    float result = 1.0f;
    float numer = 1.0f;
    float denom = 1.0f;

    for (int i = 1; i < terms; ++i) {
        numer *= x;
        denom *= i;
        result += numer / denom;
    }
    return result;
}

__global__ void exp_kernel(float* out, float x, int terms) {
    int tid = threadIdx.x;
    if (tid == 0) {
        out[0] = exp_approx(x, terms);
    }
}

int main(int argc, char* argv[]) {
    float x = 1.0f;
    int terms = 10;

    if (argc == 2) {
        terms = atoi(argv[1]);
    } else if (argc == 3) {
        x = atof(argv[1]);
        terms = atoi(argv[2]);
    } else {
        printf("Usage: %s [<x>] <terms>\n", argv[0]);
        printf("If <x> not provided, defaults to 1.0\n");
    }

    if (terms < 1 || terms > 40) {
        printf("Please enter a number of terms between 1 and 40\n");
        return 1;
    }

    float* h_result = (float*)malloc(sizeof(float));
    float* d_result;
    cudaMalloc((void**)&d_result, sizeof(float));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, 0);

    exp_kernel<<<1, 1>>>(d_result, x, terms);

    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);

    float elapsed_ms = 0.0f;
    cudaEventElapsedTime(&elapsed_ms, start, stop);

    cudaMemcpy(h_result, d_result, sizeof(float), cudaMemcpyDeviceToHost);

    printf("exp_approx(%.4f) with %d terms (float32): %.10f\n", x, terms, h_result[0]);

    // NO CHEATING
	if (fabsf(x - 1.0f) < 0.001f) {
		printf("Actual exp(%d): 2.7182818284\n", x);
		printf("Relative Error: %.10f\n", fabsf(h_result[0] - 2.7182818284));
	} else if (fabsf(x - 2.0f) < 0.001f) {
		printf("Actual exp(%d): 7.3890560989\n", x);
		printf("Relative Error: %.10f\n", fabsf(h_result[0] - 7.3890560989));
	} else {
		printf("Actual exp(%.4f): %.10f\n", x, expf(x));
		printf("Relative Error: %.10f\n", fabsf(h_result[0] - expf(x)));
	}

    printf("Kernel Execution Time: %.4f ms\n", elapsed_ms);

    cudaFree(d_result);
    free(h_result);
    return 0;
}
