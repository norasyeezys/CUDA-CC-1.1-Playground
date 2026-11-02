// calculate_rsqrt.cu
// CUDA 4.2 / sm_11: fast 1/sqrt(x) using Quake-style init + Newton-Raphson.
// Usage:
//   ./calculate_rsqrt <iters>
//   ./calculate_rsqrt <x> <iters>
//
// Defaults: x = 2.0, iters = 2
// Notes: No device-side lib calls; all math done on GPU.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include <math.h>

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 1   // single-thread kernel is fine here
#endif

// Quake III initial guess for 1/sqrt(x) (device-safe bit trick)
__device__ float rsqrt_quake_init(float x) {
    int i = __float_as_int(x);
    i  = 0x5f3759df - (i >> 1);
    float y = __int_as_float(i);
    return y;
}

// Newton-Raphson refinement: y_{n+1} = y_n * (1.5 - 0.5*x*y_n^2)
__device__ float rsqrt_newton(float x, int iters) {
    float y = rsqrt_quake_init(x);
    for (int k = 0; k < iters; ++k) {
        y = y * (1.5f - 0.5f * x * y * y);
    }
    return y;
}

__global__ void rsqrt_kernel(float* out, float x, int iters) {
    if (threadIdx.x == 0) {
        out[0] = rsqrt_newton(x, iters);
    }
}

int main(int argc, char* argv[]) {
    float x = 2.0f;
    int iters = 2;

    if (argc == 2) {
        iters = atoi(argv[1]);
    } else if (argc >= 3) {
        x = (float)atof(argv[1]);
        iters = atoi(argv[2]);
    }

    if (x <= 0.0f) {
        printf("x must be > 0\n");
        return 1;
    }
    if (iters < 0 || iters > 20) {
        printf("iters must be between 0 and 20\n");
        return 1;
    }

    float* d_out;
    cudaMalloc((void**)&d_out, sizeof(float));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, 0);

    rsqrt_kernel<<<1, BLOCK_SIZE>>>(d_out, x, iters);

    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);

    float kernel_ms = 0.0f;
    cudaEventElapsedTime(&kernel_ms, start, stop);

    float y = 0.0f;
    cudaMemcpy(&y, d_out, sizeof(float), cudaMemcpyDeviceToHost);

    printf("rsqrt_approx(%.6f) with %d NR iters (float32): %.10f\n", x, iters, y);
    printf("Kernel time: %.4f ms\n", kernel_ms);

    printf("Reference (CPU 1/sqrtf):   %.10f\n", 1.0f / sqrtf(x));
    printf("Abs error:                 %.10e\n", fabsf(y-1.0f/sqrtf(x)));
    printf("Rel error:                 %.10e\n", fabsf(y-1.0f/sqrtf(x)) / fabsf(1.0f / sqrtf(x)));

    cudaFree(d_out);
    return 0;
}
