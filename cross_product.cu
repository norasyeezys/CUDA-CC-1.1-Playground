#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda.h>

#ifndef TPB
#define TPB 3   // three threads: one per output component
#endif

__global__ void cross3_kernel(const float *a, const float *b, float *c) {
    int i = threadIdx.x; // 0,1,2
    if (i == 0) c[0] = a[1]*b[2] - a[2]*b[1];
    if (i == 1) c[1] = a[2]*b[0] - a[0]*b[2];
    if (i == 2) c[2] = a[0]*b[1] - a[1]*b[0];
}

static int find_sep(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) if (strcmp(argv[i], ".") == 0) return i;
    return -1;
}

int main(int argc, char** argv) {
    if (argc < 8) {
        printf("Usage:\n  %s ax ay az . bx by bz\n", argv[0]);
        printf("Example:\n  %s 1 0 0 . 0 1 0   (expect 0 0 1)\n", argv[0]);
        return 1;
    }

    int sep = find_sep(argc, argv);
    if (sep == -1 || sep != 4 || argc != 8) {
        printf("Error: expected exactly 3 numbers, a dot '.', then 3 numbers.\n");
        return 1;
    }

    float h_a[3], h_b[3], h_c[3];
    for (int i = 0; i < 3; ++i) h_a[i] = (float)atof(argv[1 + i]);
    for (int i = 0; i < 3; ++i) h_b[i] = (float)atof(argv[sep + 1 + i]);

    float *d_a = 0, *d_b = 0, *d_c = 0;
    cudaMalloc((void**)&d_a, 3 * sizeof(float));
    cudaMalloc((void**)&d_b, 3 * sizeof(float));
    cudaMalloc((void**)&d_c, 3 * sizeof(float));
    cudaMemcpy(d_a, h_a, 3 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, 3 * sizeof(float), cudaMemcpyHostToDevice);

    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);
    cudaEventRecord(start, 0);

    cross3_kernel<<<1, TPB>>>(d_a, d_b, d_c);

    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);

    cudaMemcpy(h_c, d_c, 3 * sizeof(float), cudaMemcpyDeviceToHost);

    // Print result (clean up -0.0)
    for (int i = 0; i < 3; ++i) if (h_c[i] == -0.0f) h_c[i] = 0.0f;
    printf("cross = %.6g %.6g %.6g\n", h_c[0], h_c[1], h_c[2]);
    printf("kernel time = %.6f ms\n", ms);

    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    return 0;
}
