#include <stdio.h>
#include <cuda.h>

__global__ void hello_kernel(int *out) {
    int i = threadIdx.x;
    out[i] = i * 10;
}

int main() {
    const int N = 4;
    int h_out[N];
    int *d_out;

    cudaMalloc((void**)&d_out, N * sizeof(int));
    hello_kernel<<<1, N>>>(d_out);
    cudaMemcpy(h_out, d_out, N * sizeof(int), cudaMemcpyDeviceToHost);

    for (int i = 0; i < N; ++i) {
        printf("h_out[%d] = %d\n", i, h_out[i]);
    }

    cudaFree(d_out);
    return 0;
}
