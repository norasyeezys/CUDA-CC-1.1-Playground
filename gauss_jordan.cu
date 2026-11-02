#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda.h>

#define MAXN 32
#define EPS 1e-8f

// Inverse: out = A^{-1}
// All math on device; host only prints/results.
__global__ void gj_inverse_kernel(const float* A, float* out, int N, int* singular) {
    __shared__ float M[MAXN][2*MAXN]; // [N x (2N)] augmented [A | I]
    int tid = threadIdx.x;
    const int width = 2 * N;

    // load [A | I] into shared
    if (tid == 0) {
        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < N; ++c) M[r][c] = A[r * N + c];
            for (int c = 0; c < N; ++c) M[r][N + c] = (r == c) ? 1.0f : 0.0f;
        }
        *singular = 0;
    }
    __syncthreads();

    for (int k = 0; k < N; ++k) {
        // pivot search (thread 0)
        int piv = k;
        if (tid == 0) {
            float best = fabsf(M[k][k]);
            for (int r = k + 1; r < N; ++r) {
                float v = fabsf(M[r][k]);
                if (v > best) { best = v; piv = r; }
            }
            if (best < EPS) { *singular = 1; }
        }
        __syncthreads();
        if (*singular) return;

        // swap rows k <-> piv
        if (tid == 0 && piv != k) {
            for (int c = 0; c < width; ++c) {
                float tmp = M[k][c];
                M[k][c] = M[piv][c];
                M[piv][c] = tmp;
            }
        }
        __syncthreads();

        // normalize pivot row (parallel over columns)
        float pv = M[k][k];
        for (int c = tid; c < width; c += blockDim.x) {
            M[k][c] = M[k][c] / pv;
        }
        __syncthreads();

        // eliminate all other rows (each thread handles a row stride)
        for (int r = tid; r < N; r += blockDim.x) {
            if (r == k) continue;
            float f = M[r][k];
            if (f != 0.0f) {
                // start at k to keep fills tight
                for (int c = k; c < width; ++c) {
                    M[r][c] -= f * M[k][c];
                }
                M[r][k] = 0.0f;
            }
        }
        __syncthreads();
    }

    // write inverse (right half) to global
    for (int r = tid; r < N; r += blockDim.x) {
        for (int c = 0; c < N; ++c) {
            out[r * N + c] = M[r][N + c];
        }
    }
}

// Solve: out = x where Ax = b (augmented [A | b])
__global__ void gj_solve_kernel(const float* A, const float* b, float* out, int N, int* singular) {
    __shared__ float M[MAXN][MAXN + 1]; // [N x (N+1)] augmented [A | b]
    int tid = threadIdx.x;
    const int width = N + 1;

    if (tid == 0) {
        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < N; ++c) M[r][c] = A[r * N + c];
            M[r][N] = b[r];
        }
        *singular = 0;
    }
    __syncthreads();

    for (int k = 0; k < N; ++k) {
        int piv = k;
        if (tid == 0) {
            float best = fabsf(M[k][k]);
            for (int r = k + 1; r < N; ++r) {
                float v = fabsf(M[r][k]);
                if (v > best) { best = v; piv = r; }
            }
            if (best < EPS) { *singular = 1; }
        }
        __syncthreads();
        if (*singular) return;

        if (tid == 0 && piv != k) {
            for (int c = 0; c < width; ++c) {
                float tmp = M[k][c];
                M[k][c] = M[piv][c];
                M[piv][c] = tmp;
            }
        }
        __syncthreads();

        float pv = M[k][k];
        for (int c = tid; c < width; c += blockDim.x) {
            M[k][c] = M[k][c] / pv;
        }
        __syncthreads();

        for (int r = tid; r < N; r += blockDim.x) {
            if (r == k) continue;
            float f = M[r][k];
            if (f != 0.0f) {
                for (int c = k; c < width; ++c) {
                    M[r][c] -= f * M[k][c];
                }
                M[r][k] = 0.0f;
            }
        }
        __syncthreads();
    }

    // solution vector is last column
    for (int r = tid; r < N; r += blockDim.x) {
        out[r] = M[r][N];
    }
}

static void usage(const char* p) {
    printf("Usage:\n");
    printf("  %s inv   N   <N*N A row-major>\n", p);
    printf("  %s solve N   <N*N A row-major>   <N b>\n", p);
    printf("\nExample (inverse 2x2):\n");
    printf("  %s inv 2  1 2  3 4\n", p);
    printf("Example (solve 2x2):\n");
    printf("  %s solve 2  1 2  3 4   5 6\n", p);
}

int main(int argc, char** argv) {
    if (argc < 3) { usage(argv[0]); return 1; }

    int mode_inv = 0, mode_solve = 0;
    if      (!strcmp(argv[1], "inv"))   mode_inv = 1;
    else if (!strcmp(argv[1], "solve")) mode_solve = 1;
    else { usage(argv[0]); return 1; }

    const int N = atoi(argv[2]);
    if (N <= 0 || N > MAXN) { fprintf(stderr, "N must be 1..%d\n", MAXN); return 1; }

    int need = 0;
    if (mode_inv)   need = 1 + 1 + 1 + (N*N);             // prog + mode + N + A
    if (mode_solve) need = 1 + 1 + 1 + (N*N) + N;         // + b

    if (argc != need) {
        fprintf(stderr, "Expected %d numbers after mode/N, got %d\n", need - 3, argc - 3);
        usage(argv[0]);
        return 1;
    }

    // host buffers
    float *hA = (float*)malloc(N*N*sizeof(float));
    float *hb = 0;
    float *hout = 0;
    if (!hA) { fprintf(stderr, "host alloc failed\n"); return 1; }
    if (mode_solve) { hb = (float*)malloc(N*sizeof(float)); if (!hb) { fprintf(stderr,"host alloc failed\n"); return 1; } }
    if (mode_inv)   { hout = (float*)malloc(N*N*sizeof(float)); }
    else            { hout = (float*)malloc(N*sizeof(float)); }
    if (!hout) { fprintf(stderr,"host alloc failed\n"); return 1; }

    // parse inputs
    int k = 3;
    for (int i = 0; i < N*N; ++i) hA[i] = (float)atof(argv[k++]);
    if (mode_solve) for (int i = 0; i < N; ++i) hb[i] = (float)atof(argv[k++]);

    // device buffers
    float *dA=0, *db=0, *dout=0;
    int *dSing=0; int hSing=0;
    cudaMalloc((void**)&dA, N*N*sizeof(float));
    if (mode_solve) cudaMalloc((void**)&db, N*sizeof(float));
    cudaMalloc((void**)&dout, mode_inv ? (N*N*sizeof(float)) : (N*sizeof(float)));
    cudaMalloc((void**)&dSing, sizeof(int));

    cudaMemcpy(dA, hA, N*N*sizeof(float), cudaMemcpyHostToDevice);
    if (mode_solve) cudaMemcpy(db, hb, N*sizeof(float), cudaMemcpyHostToDevice);

    // kernel launch: one block, up to 32 threads
    int tpb = (N < 32) ? N : 32;

    cudaEvent_t start, stop; cudaEventCreate(&start); cudaEventCreate(&stop);
    cudaEventRecord(start, 0);

    if (mode_inv)
        gj_inverse_kernel<<<1, tpb>>>(dA, dout, N, dSing);
    else
        gj_solve_kernel<<<1, tpb>>>(dA, db, dout, N, dSing);

    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    float ms = 0.0f; cudaEventElapsedTime(&ms, start, stop);

    cudaMemcpy(&hSing, dSing, sizeof(int), cudaMemcpyDeviceToHost);
    if (hSing) {
        printf("The determinant is zero!\n");
        // cleanup
        cudaFree(dA); if (db) cudaFree(db); cudaFree(dout); cudaFree(dSing);
        free(hA); if (hb) free(hb); free(hout);
        return 0;
    }

    // fetch results
    if (mode_inv) {
        cudaMemcpy(hout, dout, N*N*sizeof(float), cudaMemcpyDeviceToHost);
        // print inverse
        printf("A^{-1} =\n");
        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < N; ++c) printf("%.6g ", hout[r*N + c]);
            printf("\n");
        }
    } else {
        cudaMemcpy(hout, dout, N*sizeof(float), cudaMemcpyDeviceToHost);
        printf("x =");
        for (int i = 0; i < N; ++i) printf(" %.6g", hout[i]);
        printf("\n");
    }
    printf("kernel time = %.6f ms (N=%d)\n", ms, N);

    // cleanup
    cudaFree(dA); if (db) cudaFree(db); cudaFree(dout); cudaFree(dSing);
    free(hA); if (hb) free(hb); free(hout);
    return 0;
}
