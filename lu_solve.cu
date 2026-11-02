#include <stdio.h>
#include <stdlib.h>
#include <cuda.h>
#include <math.h>

#define MAXN 32
#define EPS 1e-8f

// One-block kernel: LU with partial pivoting + solve
__global__ void lu_solve_kernel(const float* A_in, const float* b_in,
                                float* x_out, int N, int* singular_flag) {
    __shared__ float A[MAXN][MAXN];  // LU: U in upper, L in strict lower, diag(L)=1
    __shared__ float b[MAXN];        // RHS (after row swaps)
    __shared__ float y[MAXN];        // Ly = b
    __shared__ int piv_row;          // shared pivot index

    int tid = threadIdx.x;

    // init singular flag
    if (tid == 0) *singular_flag = 0;
    __syncthreads();

    // load A and b into shared
    for (int r = tid; r < N; r += blockDim.x) {
        b[r] = b_in[r];
        for (int c = 0; c < N; ++c) {
            A[r][c] = A_in[r * N + c];
        }
    }
    __syncthreads();

    // LU with partial pivoting
    for (int k = 0; k < N; ++k) {
        // pivot search by thread 0, write result into shared piv_row
        if (tid == 0) {
            piv_row = k;
            float best = fabsf(A[k][k]);
            for (int r = k + 1; r < N; ++r) {
                float v = fabsf(A[r][k]);
                if (v > best) {
                    best = v;
                    piv_row = r;
                }
            }
            if (best < EPS) *singular_flag = 1;
        }
        __syncthreads();

        if (*singular_flag) return;

        int piv = piv_row;  // all threads see the same pivot index

        // swap rows k <-> piv in A and b (parallel over columns)
        if (piv != k) {
            for (int c = tid; c < N; c += blockDim.x) {
                float tmp = A[k][c];
                A[k][c]   = A[piv][c];
                A[piv][c] = tmp;
            }
            if (tid == 0) {
                float tb = b[k];
                b[k] = b[piv];
                b[piv] = tb;
            }
        }
        __syncthreads();

        // elimination below pivot
        float Akk = A[k][k];
        for (int i = k + 1; i < N; ++i) {
            // compute L(i,k)
            if (tid == 0) {
                A[i][k] = A[i][k] / Akk;
            }
            __syncthreads();

            float Lik = A[i][k];
            // update rest of row i in parallel
            for (int j = k + 1 + tid; j < N; j += blockDim.x) {
                A[i][j] -= Lik * A[k][j];
            }
            __syncthreads();
        }
    }

    // Forward substitution: Ly = b
    if (tid == 0) {
        for (int i = 0; i < N; ++i) {
            float s = b[i];
            for (int j = 0; j < i; ++j) s -= A[i][j] * y[j];
            y[i] = s;  // diag(L)=1
        }
    }
    __syncthreads();

    // Back substitution: Ux = y
    if (tid == 0) {
        for (int i = N - 1; i >= 0; --i) {
            float s = y[i];
            for (int j = i + 1; j < N; ++j) s -= A[i][j] * x_out[j];
            x_out[i] = s / A[i][i];
        }
    }
}

// Helper: usage
static void usage(const char* p) {
    printf("Usage:\n  %s N  <N*N A row-major>  <N b>\n", p);
    printf("Example (solve A x = b):\n  %s 3  2 1 1  4 -6 0  -2 7 2   5 -2 9\n", p);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        usage(argv[0]);
        return 1;
    }
    const int N = atoi(argv[1]);
    if (N <= 0 || N > MAXN) {
        fprintf(stderr, "N must be 1..%d\n", MAXN);
        return 1;
    }

    const int need = 1 + 1 + N*N + N; // prog + N + A + b
    if (argc != need) {
        fprintf(stderr, "Expected %d numeric args after N, got %d\n",
                N*N + N, argc - 2);
        usage(argv[0]);
        return 1;
    }

    // host buffers
    float *hA = (float*)malloc(N*N*sizeof(float));
    float *hb = (float*)malloc(N*sizeof(float));
    float *hx = (float*)malloc(N*sizeof(float));
    if (!hA || !hb || !hx) {
        fprintf(stderr, "host alloc failed\n");
        return 1;
    }

    // parse inputs
    int k = 2;
    for (int i = 0; i < N*N; ++i) hA[i] = (float)atof(argv[k++]);
    for (int i = 0; i < N;   ++i) hb[i] = (float)atof(argv[k++]);

    // DEBUG: show what we’re actually solving
    printf("DEBUG N = %d\n", N);
    printf("DEBUG A (row-major):\n");
    for (int r = 0; r < N; ++r) {
        for (int c = 0; c < N; ++c) {
            printf(" %8.4f", hA[r*N + c]);
        }
        printf("\n");
    }
    printf("DEBUG b:\n");
    for (int i = 0; i < N; ++i) {
        printf(" %8.4f", hb[i]);
    }
    printf("\n");

    // device buffers
    float *dA = 0, *db = 0, *dx = 0;
    int *dSing = 0, hSing = 0;

    cudaMalloc((void**)&dA,   N*N*sizeof(float));
    cudaMalloc((void**)&db,   N*sizeof(float));
    cudaMalloc((void**)&dx,   N*sizeof(float));
    cudaMalloc((void**)&dSing,sizeof(int));

    cudaMemcpy(dA, hA, N*N*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(db, hb, N*sizeof(float),   cudaMemcpyHostToDevice);

    int tpb = (N < 32) ? N : 32;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, 0);

    lu_solve_kernel<<<1, tpb>>>(dA, db, dx, N, dSing);

    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);

    cudaMemcpy(&hSing, dSing, sizeof(int), cudaMemcpyDeviceToHost);
    if (hSing) {
        printf("The determinant is zero!\n");
        cudaFree(dA); cudaFree(db); cudaFree(dx); cudaFree(dSing);
        free(hA); free(hb); free(hx);
        return 0;
    }

    cudaMemcpy(hx, dx, N*sizeof(float), cudaMemcpyDeviceToHost);

    printf("x =");
    for (int i = 0; i < N; ++i) printf(" %.6g", hx[i]);
    printf("\nkernel time = %.6f ms (N=%d)\n", ms, N);

    cudaFree(dA); cudaFree(db); cudaFree(dx); cudaFree(dSing);
    free(hA); free(hb); free(hx);
    return 0;
}
