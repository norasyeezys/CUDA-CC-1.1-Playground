
/*
  esn_cuda_cc11.cu  — Echo State Network (Reservoir Computing) on CUDA (CC1.1-safe)

  What it does:
    - Builds a sparse fixed-degree reservoir W (ELLPACK), scales to target spectral radius via CPU power iteration.
    - Runs reservoir state updates on GPU (one thread per neuron).
    - Trains a linear readout Wout on CPU with ridge regression for 1-step-ahead prediction of a time series.
    - Benchmarks GPU steps/sec and prints prediction MSE.

  Compile (requires old toolkit for SM1.1):
    nvcc -O3 -arch=sm_11 -lineinfo esn_cuda_cc11.cu -o esn_cuda -lm

  Run:
    ./esn_cuda
    ./esn_cuda -N 2048 -deg 8 -train 8000 -test 2000 -wash 500 -rho 0.95 -leak 0.2

  Notes:
    - CC1.1 has no float atomics; we avoid them entirely (one thread computes one neuron).
    - Output dimension is 1 (scalar time-series) so ridge training stays memory-light on older machines.
*/

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ------------------------------- utilities ----------------------------------

static void die(const char* msg) {
  fprintf(stderr, "FATAL: %s\n", msg);
  exit(1);
}

static void cuda_check(cudaError_t e, const char* where) {
  if (e != cudaSuccess) {
    fprintf(stderr, "CUDA ERROR at %s: %s\n", where, cudaGetErrorString(e));
    exit(1);
  }
}

static float frand_uniform(unsigned int* s) {
  // xorshift32
  unsigned int x = *s;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  *s = x;
  // [0,1)
  return (x & 0x00FFFFFFu) / 16777216.0f;
}

static float frand_signed(unsigned int* s) {
  return 2.0f * frand_uniform(s) - 1.0f;
}

// --------------------------- time series source ----------------------------

// Mackey-Glass continuous-time system discretized by Euler.
// Common ESN benchmark. Generates a "chaotic-ish" scalar series.
static void gen_mackey_glass(float* x, int T, int tau, float beta, float gamma, float n, float dt) {
  if (T <= tau + 2) die("T too small for tau");
  // init history
  for (int t = 0; t <= tau; ++t) x[t] = 1.2f + 0.2f * sinf(0.01f * (float)t);
  for (int t = tau; t < T - 1; ++t) {
    float xt = x[t];
    float x_tau = x[t - tau];
    float denom = 1.0f + powf(x_tau, n);
    float dx = (beta * x_tau / denom) - (gamma * xt);
    float xnext = xt + dt * dx;
    x[t + 1] = xnext;
  }
  // normalize roughly to [-1,1]
  float mean = 0.0f;
  for (int t = 0; t < T; ++t) mean += x[t];
  mean /= (float)T;
  float var = 0.0f;
  for (int t = 0; t < T; ++t) {
    float d = x[t] - mean;
    var += d * d;
  }
  var = sqrtf(var / (float)T) + 1e-6f;
  for (int t = 0; t < T; ++t) x[t] = (x[t] - mean) / (3.0f * var); // ~[-1,1] most of time
}

// --------------------------- reservoir weights ------------------------------

// Fixed-degree ELLPACK: for each row i, we store deg (col_idx, value).
typedef struct {
  int N;
  int deg;
  int* idx;    // [N*deg] int
  float* val;  // [N*deg] float
} EllW;

static void ell_alloc(EllW* W, int N, int deg) {
  W->N = N;
  W->deg = deg;
  W->idx = (int*)malloc(sizeof(int) * (size_t)N * (size_t)deg);
  W->val = (float*)malloc(sizeof(float) * (size_t)N * (size_t)deg);
  if (!W->idx || !W->val) die("malloc failed for W");
}

static void ell_free(EllW* W) {
  if (W->idx) free(W->idx);
  if (W->val) free(W->val);
  W->idx = NULL;
  W->val = NULL;
}

static void build_reservoir(EllW* W, unsigned int seed, float weight_scale) {
  // Random fixed-degree connectivity; values uniform in [-weight_scale, weight_scale].
  unsigned int s = seed ? seed : 123456789u;
  int N = W->N;
  int deg = W->deg;
  for (int i = 0; i < N; ++i) {
    for (int k = 0; k < deg; ++k) {
      int j = (int)(frand_uniform(&s) * (float)N);
      if (j < 0) j = 0;
      if (j >= N) j = N - 1;
      W->idx[i * deg + k] = j;
      W->val[i * deg + k] = frand_signed(&s) * weight_scale;
    }
  }
}

static void ell_matvec_cpu(const EllW* W, const float* x, float* y) {
  int N = W->N;
  int deg = W->deg;
  for (int i = 0; i < N; ++i) {
    float acc = 0.0f;
    const int base = i * deg;
    for (int k = 0; k < deg; ++k) {
      int j = W->idx[base + k];
      acc += W->val[base + k] * x[j];
    }
    y[i] = acc;
  }
}

static float vec_norm2(const float* x, int n) {
  double acc = 0.0;
  for (int i = 0; i < n; ++i) acc += (double)x[i] * (double)x[i];
  return (float)sqrt(acc + 1e-30);
}

static float power_iter_spectral_radius(const EllW* W, int iters) {
  // Approx dominant eigenvalue magnitude via power iteration.
  int N = W->N;
  float* v = (float*)malloc(sizeof(float) * (size_t)N);
  float* y = (float*)malloc(sizeof(float) * (size_t)N);
  if (!v || !y) die("malloc failed in power_iter");
  unsigned int s = 42424242u;
  for (int i = 0; i < N; ++i) v[i] = frand_signed(&s);

  float lambda = 1.0f;
  for (int it = 0; it < iters; ++it) {
    ell_matvec_cpu(W, v, y);
    float nrm = vec_norm2(y, N);
    if (nrm < 1e-12f) nrm = 1e-12f;
    for (int i = 0; i < N; ++i) v[i] = y[i] / nrm;
    // Rayleigh quotient estimate
    ell_matvec_cpu(W, v, y);
    double num = 0.0, den = 0.0;
    for (int i = 0; i < N; ++i) { num += (double)v[i] * (double)y[i]; den += (double)v[i] * (double)v[i]; }
    lambda = (float)(num / (den + 1e-30));
  }
  free(v);
  free(y);
  return fabsf(lambda);
}

static void scale_reservoir(EllW* W, float target_rho) {
  float est = power_iter_spectral_radius(W, 30);
  if (est < 1e-6f) est = 1e-6f;
  float s = target_rho / est;
  int N = W->N, deg = W->deg;
  for (int i = 0; i < N * deg; ++i) W->val[i] *= s;
}

// ----------------------------- CUDA kernels --------------------------------

__device__ __forceinline__ float fast_tanh(float x) {
  // Rational approximation: x*(27 + x^2) / (27 + 9x^2), with clamp.
  float x2 = x * x;
  float num = x * (27.0f + x2);
  float den = 27.0f + 9.0f * x2;
  float y = num / den;
  if (y > 1.0f) y = 1.0f;
  if (y < -1.0f) y = -1.0f;
  return y;
}

__global__ void esn_step_kernel(
    const int* __restrict__ Widx,
    const float* __restrict__ Wval,
    const float* __restrict__ Win,   // [N] input weights for scalar u
    const float* __restrict__ Bias,  // [N] bias
    const float* __restrict__ x_prev,
    float* __restrict__ x_next,
    int N, int deg,
    float u, float leak)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  float acc = 0.0f;
  int base = i * deg;
  for (int k = 0; k < deg; ++k) {
    int j = Widx[base + k];
    acc += Wval[base + k] * x_prev[j];
  }
  acc += Win[i] * u + Bias[i];
  float r = fast_tanh(acc);
  float xp = x_prev[i];
  x_next[i] = (1.0f - leak) * xp + leak * r;
}

// ----------------------------- ridge training -------------------------------

static void cholesky_decomp(double* A, int n) {
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) {
      double sum = A[i*n + j];
      for (int k = 0; k < j; ++k) sum -= A[i*n + k] * A[j*n + k];
      if (i == j) {
        if (sum <= 1e-18) sum = 1e-18;
        A[i*n + j] = sqrt(sum);
      } else {
        A[i*n + j] = sum / A[j*n + j];
      }
    }
    for (int j = i + 1; j < n; ++j) A[i*n + j] = 0.0;
  }
}

static void cholesky_solve(const double* L, const double* b, double* x, int n) {
  double* y = (double*)malloc(sizeof(double) * (size_t)n);
  if (!y) die("malloc failed in cholesky_solve");
  for (int i = 0; i < n; ++i) {
    double sum = b[i];
    for (int k = 0; k < i; ++k) sum -= L[i*n + k] * y[k];
    y[i] = sum / L[i*n + i];
  }
  for (int i = n - 1; i >= 0; --i) {
    double sum = y[i];
    for (int k = i + 1; k < n; ++k) sum -= L[k*n + i] * x[k];
    x[i] = sum / L[i*n + i];
  }
  free(y);
}

// ----------------------------- CLI parsing ----------------------------------

static int arg_int(int argc, char** argv, const char* key, int defv) {
  for (int i = 1; i + 1 < argc; ++i) if (!strcmp(argv[i], key)) return atoi(argv[i+1]);
  return defv;
}
static float arg_float(int argc, char** argv, const char* key, float defv) {
  for (int i = 1; i + 1 < argc; ++i) if (!strcmp(argv[i], key)) return (float)atof(argv[i+1]);
  return defv;
}
static unsigned int arg_uint(int argc, char** argv, const char* key, unsigned int defv) {
  for (int i = 1; i + 1 < argc; ++i) if (!strcmp(argv[i], key)) return (unsigned int)strtoul(argv[i+1], NULL, 10);
  return defv;
}

// ---------------------------------- main -----------------------------------

int main(int argc, char** argv) {
  const int   N      = arg_int(argc, argv, "-N", 1024);
  const int   deg    = arg_int(argc, argv, "-deg", 8);
  const int   wash   = arg_int(argc, argv, "-wash", 500);
  const int   train  = arg_int(argc, argv, "-train", 8000);
  const int   test   = arg_int(argc, argv, "-test", 2000);
  const int   tau    = arg_int(argc, argv, "-tau", 17);
  const float rho    = arg_float(argc, argv, "-rho", 0.95f);
  const float leak   = arg_float(argc, argv, "-leak", 0.2f);
  const float in_sc  = arg_float(argc, argv, "-in", 0.5f);
  const float b_sc   = arg_float(argc, argv, "-bias", 0.2f);
  const float lam    = arg_float(argc, argv, "-lambda", 1e-3f);
  const unsigned int seed = arg_uint(argc, argv, "-seed", 1u);
  const int   bench_steps = arg_int(argc, argv, "-bench", 20000);

  if (N <= 0 || deg <= 0) die("bad N/deg");
  if (train <= wash + 10) die("train must be > wash + 10");
  if (test <= 10) die("test too small");

  printf("ESN CUDA CC1.1\n");
  printf("  N=%d deg=%d rho=%.3f leak=%.3f in=%.3f bias=%.3f lambda=%.1e\n",
         N, deg, rho, leak, in_sc, b_sc, lam);
  printf("  wash=%d train=%d test=%d tau=%d\n", wash, train, test, tau);

  int devCount = 0;
  cuda_check(cudaGetDeviceCount(&devCount), "cudaGetDeviceCount");
  if (devCount <= 0) die("no CUDA devices found");
  cuda_check(cudaSetDevice(0), "cudaSetDevice(0)");
  cudaDeviceProp prop;
  cuda_check(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
  printf("  GPU: %s  CC %d.%d  globalMem=%.1f MB\n",
         prop.name, prop.major, prop.minor, (double)prop.totalGlobalMem / (1024.0*1024.0));

  const int T = wash + train + test + 2;
  float* series = (float*)malloc(sizeof(float) * (size_t)T);
  if (!series) die("malloc failed for series");
  gen_mackey_glass(series, T, tau, 0.2f, 0.1f, 10.0f, 1.0f);

  EllW W;
  ell_alloc(&W, N, deg);
  build_reservoir(&W, seed, 1.0f);
  scale_reservoir(&W, rho);

  float* Win_h = (float*)malloc(sizeof(float) * (size_t)N);
  float* Bias_h = (float*)malloc(sizeof(float) * (size_t)N);
  if (!Win_h || !Bias_h) die("malloc failed for Win/Bias");
  unsigned int s = seed ? seed : 1u;
  for (int i = 0; i < N; ++i) {
    Win_h[i]  = frand_signed(&s) * in_sc;
    Bias_h[i] = frand_signed(&s) * b_sc;
  }

  int*   Widx_d = NULL;
  float* Wval_d = NULL;
  float* Win_d = NULL;
  float* Bias_d = NULL;
  float* x0_d = NULL;
  float* x1_d = NULL;

  const size_t Wn = (size_t)N * (size_t)deg;
  cuda_check(cudaMalloc((void**)&Widx_d, sizeof(int) * Wn), "cudaMalloc Widx");
  cuda_check(cudaMalloc((void**)&Wval_d, sizeof(float) * Wn), "cudaMalloc Wval");
  cuda_check(cudaMalloc((void**)&Win_d, sizeof(float) * (size_t)N), "cudaMalloc Win");
  cuda_check(cudaMalloc((void**)&Bias_d, sizeof(float) * (size_t)N), "cudaMalloc Bias");
  cuda_check(cudaMalloc((void**)&x0_d, sizeof(float) * (size_t)N), "cudaMalloc x0");
  cuda_check(cudaMalloc((void**)&x1_d, sizeof(float) * (size_t)N), "cudaMalloc x1");

  cuda_check(cudaMemcpy(Widx_d, W.idx, sizeof(int) * Wn, cudaMemcpyHostToDevice), "Memcpy Widx");
  cuda_check(cudaMemcpy(Wval_d, W.val, sizeof(float) * Wn, cudaMemcpyHostToDevice), "Memcpy Wval");
  cuda_check(cudaMemcpy(Win_d,  Win_h, sizeof(float) * (size_t)N, cudaMemcpyHostToDevice), "Memcpy Win");
  cuda_check(cudaMemcpy(Bias_d, Bias_h, sizeof(float) * (size_t)N, cudaMemcpyHostToDevice), "Memcpy Bias");
  cuda_check(cudaMemset(x0_d, 0, sizeof(float) * (size_t)N), "Memset x0");
  cuda_check(cudaMemset(x1_d, 0, sizeof(float) * (size_t)N), "Memset x1");

  float* x_h = (float*)malloc(sizeof(float) * (size_t)N);
  if (!x_h) die("malloc failed for x_h");

  const int D = N + 2;
  double* A = (double*)malloc(sizeof(double) * (size_t)D * (size_t)D);
  double* b = (double*)malloc(sizeof(double) * (size_t)D);
  double* wout = (double*)malloc(sizeof(double) * (size_t)D);
  if (!A || !b || !wout) die("malloc failed for ridge matrices");
  memset(A, 0, sizeof(double) * (size_t)D * (size_t)D);
  memset(b, 0, sizeof(double) * (size_t)D);

  const int threads = 256;
  const int blocks = (N + threads - 1) / threads;

  cuda_check(cudaDeviceSynchronize(), "sync");

  float* x_prev = x0_d;
  float* x_next = x1_d;

  for (int t = 0; t < wash + train; ++t) {
    float u = series[t];
    esn_step_kernel<<<blocks, threads>>>(Widx_d, Wval_d, Win_d, Bias_d, x_prev, x_next, N, deg, u, leak);
    cuda_check(cudaGetLastError(), "kernel launch (train)");
    cuda_check(cudaDeviceSynchronize(), "sync (train step)");
    float* tmp = x_prev; x_prev = x_next; x_next = tmp;

    if (t >= wash) {
      cuda_check(cudaMemcpy(x_h, x_prev, sizeof(float) * (size_t)N, cudaMemcpyDeviceToHost), "Memcpy x (train)");
      const double y = (double)series[t + 1];

      // bias/input self terms
      A[0*D + 0] += 1.0;
      A[0*D + 1] += (double)u;
      A[1*D + 0] += (double)u;
      A[1*D + 1] += (double)u * (double)u;

      b[0] += y;
      b[1] += (double)u * y;

      // cross terms with x
      for (int i = 0; i < N; ++i) {
        double xi = (double)x_h[i];
        int ii = 2 + i;
        b[ii] += xi * y;

        A[0*D + ii] += xi;
        A[ii*D + 0] += xi;

        A[1*D + ii] += (double)u * xi;
        A[ii*D + 1] += (double)u * xi;

        A[ii*D + ii] += xi * xi;
      }

      // x-x outer products (dominant cost)
      for (int i = 0; i < N; ++i) {
        double xi = (double)x_h[i];
        int ii = 2 + i;
        for (int j = i + 1; j < N; ++j) {
          double xj = (double)x_h[j];
          int jj = 2 + j;
          double v = xi * xj;
          A[ii*D + jj] += v;
          A[jj*D + ii] += v;
        }
      }
    }
  }

  for (int i = 0; i < D; ++i) A[i*D + i] += (double)lam;

  cholesky_decomp(A, D);
  memset(wout, 0, sizeof(double) * (size_t)D);
  cholesky_solve(A, b, wout, D);

  double mse = 0.0;
  for (int t = 0; t < test; ++t) {
    float u = series[wash + train + t];
    esn_step_kernel<<<blocks, threads>>>(Widx_d, Wval_d, Win_d, Bias_d, x_prev, x_next, N, deg, u, leak);
    cuda_check(cudaGetLastError(), "kernel launch (test)");
    cuda_check(cudaDeviceSynchronize(), "sync (test step)");
    float* tmp = x_prev; x_prev = x_next; x_next = tmp;

    cuda_check(cudaMemcpy(x_h, x_prev, sizeof(float) * (size_t)N, cudaMemcpyDeviceToHost), "Memcpy x (test)");

    double yhat = wout[0] + wout[1] * (double)u;
    for (int i = 0; i < N; ++i) yhat += wout[2 + i] * (double)x_h[i];

    double ytrue = (double)series[wash + train + t + 1];
    double err = yhat - ytrue;
    mse += err * err;
  }
  mse /= (double)test;

  printf("Test MSE (one-step): %.6e\n", mse);

  // Benchmark: no memcpy, measure kernel throughput
  float* ubench = (float*)malloc(sizeof(float) * (size_t)bench_steps);
  if (!ubench) die("malloc failed for ubench");
  for (int i = 0; i < bench_steps; ++i) ubench[i] = 0.7f * sinf(0.01f * (float)i) + 0.3f * cosf(0.013f * (float)i);

  cudaEvent_t ev0, ev1;
  cuda_check(cudaEventCreate(&ev0), "event create 0");
  cuda_check(cudaEventCreate(&ev1), "event create 1");
  cuda_check(cudaEventRecord(ev0, 0), "event record 0");

  for (int i = 0; i < bench_steps; ++i) {
    float uu = ubench[i];
    esn_step_kernel<<<blocks, threads>>>(Widx_d, Wval_d, Win_d, Bias_d, x_prev, x_next, N, deg, uu, leak);
    float* tmp = x_prev; x_prev = x_next; x_next = tmp;
  }

  cuda_check(cudaEventRecord(ev1, 0), "event record 1");
  cuda_check(cudaEventSynchronize(ev1), "event sync 1");
  float ms = 0.0f;
  cuda_check(cudaEventElapsedTime(&ms, ev0, ev1), "event elapsed");
  double steps_per_sec = (bench_steps / (ms / 1000.0));
  printf("GPU reservoir steps/sec (no memcpy): %.1f steps/s\n", steps_per_sec);

  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);

  cudaFree(Widx_d);
  cudaFree(Wval_d);
  cudaFree(Win_d);
  cudaFree(Bias_d);
  cudaFree(x0_d);
  cudaFree(x1_d);

  ell_free(&W);
  free(Win_h);
  free(Bias_h);
  free(x_h);
  free(series);
  free(A);
  free(b);
  free(wout);
  free(ubench);

  cuda_check(cudaDeviceReset(), "device reset");
  return 0;
}
