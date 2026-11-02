#include <stdio.h>
#include <stdlib.h>
#include <cuda.h>

#ifndef TPB
#define TPB 256  // threads per block (safe on sm_11)
#endif

__global__ void matvec_kernel(const float* __restrict__ A,
                              const float* __restrict__ x,
                              float* __restrict__ y,
                              int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    while (row < rows) {
        float acc = 0.0f;
        int base = row * cols;
        for (int j = 0; j < cols; ++j) {
            acc += A[base + j] * x[j];
        }
        y[row] = acc;
        row += stride;
    }
}

static void usage(const char* prog) {
    printf("Usage:\n  %s <rows> <cols>  <rows*cols matrix elements row-major>  <cols vector elements>\n", prog);
    printf("Example:\n  %s 3 2  1 2  3 4  5 6   7 8    # A=[ [1 2],[3 4],[5 6] ], x=[7,8]^T\n", prog);
}

int main(int argc, char** argv) {
    if (argc < 3) { usage(argv[0]); return 1; }

    const int rows = atoi(argv[1]);
    const int cols = atoi(argv[2]);
    if (rows <= 0 || cols <= 0) { fprintf(stderr, "rows/cols must be positive\n"); return 1; }

    const int need = 1 /*prog*/ + 2 /*dims*/ + rows*cols /*A*/ + cols /*x*/;
    if (argc != need) {
        fprintf(stderr, "Expected %d numbers after dims, got %d\n", rows*cols + cols, argc - 3);
        usage(argv[0]);
        return 1;
    }

    // Host buffers
    float* hA = (float*)malloc(rows * cols * sizeof(float));
    float* hx = (float*)malloc(cols * sizeof(float));
    float* hy = (float*)malloc(rows * sizeof(float));
    if (!hA || !hx || !hy) { fprintf(stderr, "host alloc failed\n"); return 1; }

    // Parse inputs (row-major A)
    int k = 3;
    for (int i = 0; i < rows*cols; ++i) hA[i] = (float)atof(argv[k++]);
    for (int j = 0; j < cols;      ++j) hx[j] = (float)atof(argv[k++]);

    // Device buffers
    float *dA = 0, *dx = 0, *dy = 0;
    cudaMalloc((void**)&dA, rows * cols * sizeof(float));
    cudaMalloc((void**)&dx, cols * sizeof(float));
    cudaMalloc((void**)&dy, rows * sizeof(float));

    cudaMemcpy(dA, hA, rows * cols * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, hx, cols * sizeof(float), cudaMemcpyHostToDevice);

    // Launch config
    int blocks = (rows + TPB - 1) / TPB;
    if (blocks < 1) blocks = 1;
    if (blocks > 65535) blocks = 65535; // cc1.x max gridDim.x

    // Time the kernel with CUDA events (actual GPU time)
    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);
    cudaEventRecord(start, 0);

    matvec_kernel<<<blocks, TPB>>>(dA, dx, dy, rows, cols);

    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);

    // Check for kernel errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "Kernel launch error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    cudaMemcpy(hy, dy, rows * sizeof(float), cudaMemcpyDeviceToHost);

    // Output result vector
    printf("y =");
    for (int i = 0; i < rows; ++i) printf(" %.6g", hy[i]);
    printf("\nkernel time = %.6f ms  (rows=%d, cols=%d, blocks=%d, TPB=%d)\n",
           ms, rows, cols, blocks, TPB);

    cudaFree(dA); cudaFree(dx); cudaFree(dy);
    free(hA); free(hx); free(hy);
    return 0;
}
