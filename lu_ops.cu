#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda.h>

#define MAXN 32
#define EPS 1e-8f

// ---------- LU-based INVERSE: A^{-1} ----------
__global__ void lu_inverse_kernel(const float* A_in, float* inv_out, int N, int* singular_flag) {
    __shared__ float A[MAXN][MAXN]; // LU in-place: U on/above diag, L in strict lower (diag(L)=1)
    __shared__ int   P[MAXN];       // pivot permutation vector (rows)
    __shared__ float y[MAXN];       // forward-sub temp
    __shared__ float xcol[MAXN];    // one column of inverse
    __shared__ int   piv_row;       // shared pivot index

    int tid = threadIdx.x;

    if (tid == 0) *singular_flag = 0;
    __syncthreads();

    // Load A, init permutation P
    for (int r = tid; r < N; r += blockDim.x) {
        P[r] = r;
        for (int c = 0; c < N; ++c) {
            A[r][c] = A_in[r * N + c];
        }
    }
    __syncthreads();

    // LU with partial pivoting: P*A = L*U
    for (int k = 0; k < N; ++k) {
        // pivot search (thread 0 decides, writes to shared piv_row)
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

        int piv = piv_row;

        // swap rows k <-> piv in A and P
        if (piv != k) {
            for (int c = tid; c < N; c += blockDim.x) {
                float tmp = A[k][c];
                A[k][c]   = A[piv][c];
                A[piv][c] = tmp;
            }
            if (tid == 0) {
                int tP = P[k];
                P[k]    = P[piv];
                P[piv]  = tP;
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

            // update row i, cols k+1..N-1
            for (int j = k + 1 + tid; j < N; j += blockDim.x) {
                A[i][j] -= Lik * A[k][j];
            }
            __syncthreads();
        }
    }

    // Now A holds LU, P encodes row permutations such that P*A_orig = L*U.

    // Compute inverse column-by-column: A^{-1}[:,col]
    if (tid == 0) {
        for (int col = 0; col < N; ++col) {

            // Forward substitution: L y = P * e_col
            // P*e_col is b' with b'[i] = 1 if P[i] == col else 0
            for (int i = 0; i < N; ++i) {
                // RHS after permutation
                float bi = (P[i] == col ? 1.0f : 0.0f);
                float s = bi;
                for (int j = 0; j < i; ++j) {
                    s -= A[i][j] * y[j]; // L(i,j)
                }
                y[i] = s; // diag(L)=1
            }

            // Back substitution: U xcol = y
            for (int i = N - 1; i >= 0; --i) {
                float s = y[i];
                for (int j = i + 1; j < N; ++j) {
                    s -= A[i][j] * xcol[j]; // U(i,j)
                }
                xcol[i] = s / A[i][i];
            }

            // Write this column into inv_out
            for (int r = 0; r < N; ++r) {
                inv_out[r * N + col] = xcol[r];
            }
        }
    }
}

// ---------- LU-based SOLVE: A x = b ----------
__global__ void lu_solve_kernel(const float* A_in, const float* b_in,
                                float* x_out, int N, int* singular_flag) {
    __shared__ float A[MAXN][MAXN]; // LU
    __shared__ float b[MAXN];       // RHS after row swaps
    __shared__ float y[MAXN];       // Ly = b
    __shared__ int   piv_row;       // shared pivot index

    int tid = threadIdx.x;

    if (tid == 0) *singular_flag = 0;
    __syncthreads();

    // load A, b into shared
    for (int r = tid; r < N; r += blockDim.x) {
        b[r] = b_in[r];
        for (int c = 0; c < N; ++c) {
            A[r][c] = A_in[r * N + c];
        }
    }
    __syncthreads();

    // LU with partial pivoting
    for (int k = 0; k < N; ++k) {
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

        int piv = piv_row;

        // swap rows in A and b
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

        // elimination
        float Akk = A[k][k];
        for (int i = k + 1; i < N; ++i) {
            if (tid == 0) {
                A[i][k] = A[i][k] / Akk;
            }
            __syncthreads();

            float Lik = A[i][k];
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
            for (int j = 0; j < i; ++j) {
                s -= A[i][j] * y[j];
            }
            y[i] = s;
        }
    }
    __syncthreads();

    // Back substitution: U x = y
    if (tid == 0) {
        for (int i = N - 1; i >= 0; --i) {
            float s = y[i];
            for (int j = i + 1; j < N; ++j) {
                s -= A[i][j] * x_out[j];
            }
            x_out[i] = s / A[i][i];
        }
    }
}

// ---------- Host side ----------

static void usage(const char* prog) {
    printf("Usage:\n");
    printf("  %s inv   N  <N*N A row-major>\n", prog);
    printf("  %s solve N  <N*N A row-major>  <N b>\n", prog);
    printf("Example (solve A x = b):\n");
    printf("  %s solve 3  2 1 1  4 -6 0  -2 7 2   5 -2 9\n", prog);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        usage(argv[0]);
        return 1;
    }

    int mode_inv = 0;
    if (strcmp(argv[1], "inv") == 0) {
        mode_inv = 1;
    } else if (strcmp(argv[1], "solve") == 0) {
        mode_inv = 0;
    } else {
        usage(argv[0]);
        return 1;
    }

    const int N = atoi(argv[2]);
    if (N <= 0 || N > MAXN) {
        fprintf(stderr, "N must be in 1..%d\n", MAXN);
        return 1;
    }

    int expected = 0;
    if (mode_inv) {
        expected = 3 + N * N;           // prog, mode, N, A
    } else {
        expected = 3 + N * N + N;       // prog, mode, N, A, b
    }

    if (argc != expected) {
        fprintf(stderr, "Argument count mismatch. Expected %d, got %d\n",
                expected, argc);
        usage(argv[0]);
        return 1;
    }

    // Host buffers
    float* hA   = (float*)malloc(N * N * sizeof(float));
    float* hb   = mode_inv ? NULL : (float*)malloc(N * sizeof(float));
    float* hout = (float*)malloc((mode_inv ? N * N : N) * sizeof(float));
    if (!hA || (!mode_inv && !hb) || !hout) {
        fprintf(stderr, "Host allocation failed\n");
        return 1;
    }

    int idx = 3;
    for (int i = 0; i < N * N; ++i) {
        hA[i] = (float)atof(argv[idx++]);
    }
    if (!mode_inv) {
        for (int i = 0; i < N; ++i) {
            hb[i] = (float)atof(argv[idx++]);
        }
    }

    // Device buffers
    float* dA   = NULL;
    float* db   = NULL;
    float* dout = NULL;
    int*   dSing = NULL;
    int    hSing = 0;

    cudaMalloc((void**)&dA,   N * N * sizeof(float));
    if (!mode_inv) cudaMalloc((void**)&db,   N * sizeof(float));
    cudaMalloc((void**)&dout, (mode_inv ? N * N : N) * sizeof(float));
    cudaMalloc((void**)&dSing, sizeof(int));

    cudaMemcpy(dA, hA, N * N * sizeof(float), cudaMemcpyHostToDevice);
    if (!mode_inv) cudaMemcpy(db, hb, N * sizeof(float), cudaMemcpyHostToDevice);

    int tpb = (N < 32) ? N : 32;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, 0);

    if (mode_inv) {
        lu_inverse_kernel<<<1, tpb>>>(dA, dout, N, dSing);
    } else {
        lu_solve_kernel<<<1, tpb>>>(dA, db, dout, N, dSing);
    }

    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);

    cudaMemcpy(&hSing, dSing, sizeof(int), cudaMemcpyDeviceToHost);
    if (hSing) {
        printf("The determinant is zero!\n");
        cudaFree(dA); if (db) cudaFree(db); cudaFree(dout); cudaFree(dSing);
        free(hA); if (hb) free(hb); free(hout);
        return 0;
    }

    if (mode_inv) {
        cudaMemcpy(hout, dout, N * N * sizeof(float), cudaMemcpyDeviceToHost);
        printf("A^{-1} =\n");
        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < N; ++c) {
                printf("%.6g ", hout[r * N + c]);
            }
            printf("\n");
        }
    } else {
        cudaMemcpy(hout, dout, N * sizeof(float), cudaMemcpyDeviceToHost);
        printf("x =");
        for (int i = 0; i < N; ++i) {
            printf(" %.6g", hout[i]);
        }
        printf("\n");
    }

    printf("kernel time = %.6f ms (N=%d)\n", ms, N);

    cudaFree(dA); if (db) cudaFree(db); cudaFree(dout); cudaFree(dSing);
    free(hA); if (hb) free(hb); free(hout);
    return 0;
}
