// siegfried_core_cuda_gl_cc11.cu
//
// "Siegfried Core" v0: Echo State Network (reservoir) + direction-dependent PD joint,
// CUDA CC1.1 compatible + immediate-mode OpenGL.
//
// Idea:
//   - PD handles tracking a target angle.
//   - ESN learns a feedforward term for gravity compensation:
//       ESN tries to predict sin(theta) from a nonlinear reservoir state.
//       Additional torque term: tau_esn = -gravity_scale * esn_ff_gain * y_hat
//     so when y_hat ≈ sin(theta), tau_esn cancels tau_g.
//
// Controls:
//   - Left mouse drag: set target angle (~±60°)
//   - R: reset (joint + ESN readout + reservoir state)
//   - E: toggle ESN feedforward torque
//   - L: toggle ESN learning (SGD on readout)
//   - [ / ]: decrease / increase learning rate (x0.5 / x2)
//   - - / =: decrease / increase ESN feedforward gain
//   - Q / ESC: quit
//
// Build (single step via nvcc):
//   nvcc -O3 -arch=sm_11 -lineinfo siegfried_core_cuda_gl_cc11.cu -o siegfried_core \
//        -lGL -lGLU -lglut -lm
//
// Build (two-step, sometimes easier on older distros):
//   nvcc -O3 -arch=sm_11 -c siegfried_core_cuda_gl_cc11.cu -o siegfried_core.o
//   g++ siegfried_core.o -o siegfried_core -L/usr/local/cuda/lib64 -lcudart -lGL -lGLU -lglut -lm
//
// Notes:
//   - CC1.1: no float atomics, no shuffles. Reduction is block-shared + small second stage.
//   - ESN dimensions are modest by default (N=1024, deg=8) to stay fast on G84-class GPUs.

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>

#include <GL/gl.h>
#include <GL/glu.h>
#include <GL/glut.h>

#include <cuda_runtime.h>

// ---------------- Simulation parameters ----------------

// Inertia (normalized)
static float g_I = 1.0f;

// Gravity torque scale
static float g_gravity = 5.0f;

// PD gains (directional)
static float g_Kp_forward = 30.0f;  // moving toward target
static float g_Kd_forward =  2.0f;

static float g_Kp_reverse = 60.0f;  // moving away / rebounding
static float g_Kd_reverse = 10.0f;

// Target angle (radians)
static float g_theta_target = 0.0f;

// Window
static int g_win_w = 800;
static int g_win_h = 600;

// Host copies
static float g_theta_host = 0.0f;
static float g_esn_y_host = 0.0f;

// Mouse state
static bool g_mouse_down = false;

// Time step and integration steps per frame
static const float g_dt          = 0.001f;
static const int   g_steps_frame = 8;

// ---------------- CUDA helpers ----------------

#define CUDA_SAFE_CALL(call)                                             \
    do {                                                                 \
        cudaError_t err = call;                                          \
        if (err != cudaSuccess) {                                        \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n",             \
                    (int)err, cudaGetErrorString(err), __FILE__, __LINE__); \
            std::exit(EXIT_FAILURE);                                     \
        }                                                                \
    } while (0)

// ---------------- CUDA device globals for joint state ----------------

__device__ float d_theta = 0.0f;
__device__ float d_omega = 0.0f;

// ---------------- ESN (Echo State Network) globals ----------------

static int   g_esn_N       = 1024;
static int   g_esn_deg     = 8;
static float g_esn_rho     = 0.95f;
static float g_esn_leak    = 0.20f;
static float g_esn_lr      = 1.0e-4f;   // SGD step for readout
static float g_esn_ff_gain = 1.00f;     // feedforward gain multiplier
static int   g_esn_stride  = 2;         // run ESN every N PD substeps
static float g_esn_theta_scale = 1.2f;  // normalize theta -> u (roughly [-1,1])

static bool  g_esn_enabled  = true;
static bool  g_esn_learning = true;

// Device scalars
__device__ float d_esn_u    = 0.0f;
__device__ float d_esn_y    = 0.0f;
__device__ float d_esn_err  = 0.0f;
__device__ float d_esn_w0   = 0.0f;
__device__ float d_esn_w1   = 0.0f;

// Device pointers (allocated via cudaMalloc)
static int*   d_Widx   = NULL;   // [N*deg]
static float* d_Wval   = NULL;   // [N*deg]
static float* d_Win    = NULL;   // [N]
static float* d_Bias   = NULL;   // [N]
static float* d_x0     = NULL;   // [N]
static float* d_x1     = NULL;   // [N]
static float* d_woutx  = NULL;   // [N] readout weights for x
static float* d_part   = NULL;   // [numBlocks] partial sums for dot(woutx, x)

// Host-side ESN state pointers (swapped)
static float* g_x_prev = NULL;
static float* g_x_next = NULL;

// ---------------- RNG (xorshift32) ----------------

static float frand_uniform(unsigned int* s) {
  unsigned int x = *s;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  *s = x;
  return (x & 0x00FFFFFFu) / 16777216.0f; // [0,1)
}
static float frand_signed(unsigned int* s) {
  return 2.0f * frand_uniform(s) - 1.0f;
}

// ---------------- Reservoir build (ELLPACK) ----------------

typedef struct {
  int N;
  int deg;
  int* idx;    // [N*deg]
  float* val;  // [N*deg]
} EllW;

static void ell_alloc(EllW* W, int N, int deg) {
  W->N = N; W->deg = deg;
  W->idx = (int*)malloc(sizeof(int) * (size_t)N * (size_t)deg);
  W->val = (float*)malloc(sizeof(float) * (size_t)N * (size_t)deg);
  if (!W->idx || !W->val) {
    fprintf(stderr, "FATAL: malloc failed for reservoir\n");
    std::exit(EXIT_FAILURE);
  }
}
static void ell_free(EllW* W) {
  if (W->idx) free(W->idx);
  if (W->val) free(W->val);
  W->idx = NULL; W->val = NULL;
}

static void build_reservoir(EllW* W, unsigned int seed, float weight_scale) {
  unsigned int s = seed ? seed : 123456789u;
  int N = W->N, deg = W->deg;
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
  int N = W->N, deg = W->deg;
  for (int i = 0; i < N; ++i) {
    float acc = 0.0f;
    int base = i * deg;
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
  return (float)std::sqrt(acc + 1e-30);
}

static float power_iter_spectral_radius(const EllW* W, int iters) {
  int N = W->N;
  float* v = (float*)malloc(sizeof(float) * (size_t)N);
  float* y = (float*)malloc(sizeof(float) * (size_t)N);
  if (!v || !y) {
    fprintf(stderr, "FATAL: malloc failed in power_iter\n");
    std::exit(EXIT_FAILURE);
  }
  unsigned int s = 42424242u;
  for (int i = 0; i < N; ++i) v[i] = frand_signed(&s);

  float lambda = 1.0f;
  for (int it = 0; it < iters; ++it) {
    ell_matvec_cpu(W, v, y);
    float nrm = vec_norm2(y, N);
    if (nrm < 1e-12f) nrm = 1e-12f;
    for (int i = 0; i < N; ++i) v[i] = y[i] / nrm;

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

// ---------------- CUDA kernels ----------------

__device__ __forceinline__ float fast_tanh(float x) {
  // CC1.1-friendly rational approximation
  float x2 = x * x;
  float num = x * (27.0f + x2);
  float den = 27.0f + 9.0f * x2;
  float y = num / den;
  if (y >  1.0f) y =  1.0f;
  if (y < -1.0f) y = -1.0f;
  return y;
}

// ESN step: x <- (1-leak)*x + leak*tanh(Wx + Win*u + b)
// Input u derived from current d_theta, normalized by theta_scale.
__global__ void esn_step_kernel(const int* __restrict__ Widx,
                                const float* __restrict__ Wval,
                                const float* __restrict__ Win,
                                const float* __restrict__ Bias,
                                const float* __restrict__ x_prev,
                                float* __restrict__ x_next,
                                int N, int deg,
                                float leak,
                                float theta_scale_inv)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;

  float th = d_theta; // device scalar
  float u = th * theta_scale_inv;
  // clamp to keep reservoir stable
  if (u >  1.0f) u =  1.0f;
  if (u < -1.0f) u = -1.0f;

  if (i == 0) d_esn_u = u;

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

// Partial dot product: partial[block] = sum(woutx[i] * x[i]) over block's chunk.
// blockDim should be power-of-two for reduction.
__global__ void dot_partial_kernel(const float* __restrict__ woutx,
                                  const float* __restrict__ x,
                                  float* __restrict__ partial,
                                  int N)
{
  __shared__ float ssum[256];
  int tid = threadIdx.x;
  int blockStart = blockIdx.x * blockDim.x * 4;
  int idx = blockStart + tid;

  float acc = 0.0f;
  // unroll by 4 for a little throughput; safe for CC1.1
  if (idx < N) acc += woutx[idx] * x[idx];
  idx += blockDim.x;
  if (idx < N) acc += woutx[idx] * x[idx];
  idx += blockDim.x;
  if (idx < N) acc += woutx[idx] * x[idx];
  idx += blockDim.x;
  if (idx < N) acc += woutx[idx] * x[idx];

  ssum[tid] = acc;
  __syncthreads();

  // reduction in shared
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) ssum[tid] += ssum[tid + s];
    __syncthreads();
  }

  if (tid == 0) partial[blockIdx.x] = ssum[0];
}

// Finalize y, compute err vs target, store device scalars.
// Expects partial[] length = nPart, typically small.
__global__ void esn_finalize_kernel(const float* __restrict__ partial,
                                   int nPart,
                                   float w0, float w1)
{
  __shared__ float ssum[256];
  int tid = threadIdx.x;

  float acc = 0.0f;
  // each thread sums several partial entries
  for (int i = tid; i < nPart; i += blockDim.x) {
    acc += partial[i];
  }
  ssum[tid] = acc;
  __syncthreads();

  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) ssum[tid] += ssum[tid + s];
    __syncthreads();
  }

  if (tid == 0) {
    float u = d_esn_u;
    float dot = ssum[0];
    float y = w0 + w1 * u + dot;

    // Mild clamp
    if (y >  1.5f) y =  1.5f;
    if (y < -1.5f) y = -1.5f;

    // target is sin(theta) (learn gravity shape)
    float th = d_theta;
    float y_t = sinf(th);
    float err = y - y_t;

    d_esn_y   = y;
    d_esn_err = err;
  }
}

// SGD update for readout weights woutx based on current reservoir state.
// woutx[i] <- woutx[i] - lr * err * x[i]
__global__ void esn_sgd_update_w_kernel(float* __restrict__ woutx,
                                       const float* __restrict__ x,
                                       int N,
                                       float lr)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  float err = d_esn_err;
  float wi = woutx[i];
  wi -= lr * err * x[i];
  woutx[i] = wi;
}

// SGD update for scalar w0, w1.
__global__ void esn_sgd_update_scalar_kernel(float lr)
{
  if (blockIdx.x || threadIdx.x) return;
  float err = d_esn_err;
  float u   = d_esn_u;
  d_esn_w0 -= lr * err;
  d_esn_w1 -= lr * err * u;
}

// One PD step with direction-dependent Kp and Kd, plus optional ESN feedforward.
__global__ void pd_dir_step_kernel(float I,
                                   float gravity_scale,
                                   float Kp_forward,
                                   float Kd_forward,
                                   float Kp_reverse,
                                   float Kd_reverse,
                                   float theta_target,
                                   float esn_ff_gain,
                                   int   esn_enabled,
                                   float dt)
{
  if (blockIdx.x || threadIdx.x) return;

  float th = d_theta;
  float om = d_omega;

  float err = theta_target - th;
  float vel = om;

  float ev = err * vel;

  float Kp = (ev > 0.0f) ? Kp_forward : Kp_reverse;
  float Kd = (ev > 0.0f) ? Kd_forward : Kd_reverse;

  float tau_pd = Kp * err - Kd * vel;

  float tau_g  = -gravity_scale * sinf(th);

  float tau_esn = 0.0f;
  if (esn_enabled) {
    // if ESN learns y ~= sin(theta), this cancels tau_g
    float y = d_esn_y;
    tau_esn = -gravity_scale * esn_ff_gain * y;
  }

  float tau   = tau_pd + tau_g + tau_esn;
  float alpha = tau / I;

  // Semi-implicit Euler
  om += alpha * dt;
  th += om * dt;

  d_theta = th;
  d_omega = om;
}

// ---------------- ESN init/reset/cleanup ----------------

static void esn_allocate_and_init()
{
  // Device selection already done in init_cuda_state()
  const int N = g_esn_N;
  const int deg = g_esn_deg;

  // Host reservoir
  EllW W;
  ell_alloc(&W, N, deg);
  build_reservoir(&W, 1u, 1.0f);
  scale_reservoir(&W, g_esn_rho);

  // Host Win/Bias
  float* Win_h  = (float*)malloc(sizeof(float) * (size_t)N);
  float* Bias_h = (float*)malloc(sizeof(float) * (size_t)N);
  if (!Win_h || !Bias_h) {
    fprintf(stderr, "FATAL: malloc failed for Win/Bias\n");
    std::exit(EXIT_FAILURE);
  }
  unsigned int s = 12345u;
  for (int i = 0; i < N; ++i) {
    Win_h[i]  = frand_signed(&s) * 0.50f;
    Bias_h[i] = frand_signed(&s) * 0.20f;
  }

  // Allocate device buffers
  size_t Wn = (size_t)N * (size_t)deg;
  CUDA_SAFE_CALL(cudaMalloc((void**)&d_Widx,  sizeof(int)   * Wn));
  CUDA_SAFE_CALL(cudaMalloc((void**)&d_Wval,  sizeof(float) * Wn));
  CUDA_SAFE_CALL(cudaMalloc((void**)&d_Win,   sizeof(float) * (size_t)N));
  CUDA_SAFE_CALL(cudaMalloc((void**)&d_Bias,  sizeof(float) * (size_t)N));
  CUDA_SAFE_CALL(cudaMalloc((void**)&d_x0,    sizeof(float) * (size_t)N));
  CUDA_SAFE_CALL(cudaMalloc((void**)&d_x1,    sizeof(float) * (size_t)N));
  CUDA_SAFE_CALL(cudaMalloc((void**)&d_woutx, sizeof(float) * (size_t)N));

  // Partial sums: each block handles 4*blockDim elements
  const int threads = 256;
  int blocks = (N + threads * 4 - 1) / (threads * 4);
  if (blocks < 1) blocks = 1;
  CUDA_SAFE_CALL(cudaMalloc((void**)&d_part, sizeof(float) * (size_t)blocks));

  // Copy weights
  CUDA_SAFE_CALL(cudaMemcpy(d_Widx, W.idx,  sizeof(int)   * Wn, cudaMemcpyHostToDevice));
  CUDA_SAFE_CALL(cudaMemcpy(d_Wval, W.val,  sizeof(float) * Wn, cudaMemcpyHostToDevice));
  CUDA_SAFE_CALL(cudaMemcpy(d_Win,  Win_h,  sizeof(float) * (size_t)N, cudaMemcpyHostToDevice));
  CUDA_SAFE_CALL(cudaMemcpy(d_Bias, Bias_h, sizeof(float) * (size_t)N, cudaMemcpyHostToDevice));

  // Clear states and readout
  CUDA_SAFE_CALL(cudaMemset(d_x0,    0, sizeof(float) * (size_t)N));
  CUDA_SAFE_CALL(cudaMemset(d_x1,    0, sizeof(float) * (size_t)N));
  CUDA_SAFE_CALL(cudaMemset(d_woutx, 0, sizeof(float) * (size_t)N));
  CUDA_SAFE_CALL(cudaMemset(d_part,  0, sizeof(float) * (size_t)blocks));

  float z = 0.0f;
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn_u,  &z, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn_y,  &z, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn_err,&z, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn_w0, &z, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn_w1, &z, sizeof(float)));

  // Host-side swap pointers
  g_x_prev = d_x0;
  g_x_next = d_x1;

  // Cleanup host
  ell_free(&W);
  free(Win_h);
  free(Bias_h);
}

static void esn_reset_state_only()
{
  if (!d_x0) return;
  const int N = g_esn_N;

  // Reset reservoir state + readout (keep reservoir weights fixed)
  CUDA_SAFE_CALL(cudaMemset(d_x0,    0, sizeof(float) * (size_t)N));
  CUDA_SAFE_CALL(cudaMemset(d_x1,    0, sizeof(float) * (size_t)N));
  CUDA_SAFE_CALL(cudaMemset(d_woutx, 0, sizeof(float) * (size_t)N));

  float z = 0.0f;
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn_u,  &z, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn_y,  &z, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn_err,&z, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn_w0, &z, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn_w1, &z, sizeof(float)));

  g_x_prev = d_x0;
  g_x_next = d_x1;
}

static void esn_cleanup()
{
  if (d_Widx)  cudaFree(d_Widx);
  if (d_Wval)  cudaFree(d_Wval);
  if (d_Win)   cudaFree(d_Win);
  if (d_Bias)  cudaFree(d_Bias);
  if (d_x0)    cudaFree(d_x0);
  if (d_x1)    cudaFree(d_x1);
  if (d_woutx) cudaFree(d_woutx);
  if (d_part)  cudaFree(d_part);

  d_Widx = NULL; d_Wval = NULL; d_Win = NULL; d_Bias = NULL;
  d_x0 = NULL; d_x1 = NULL; d_woutx = NULL; d_part = NULL;
  g_x_prev = NULL; g_x_next = NULL;
}

// Run ESN once (update reservoir + compute y + optional SGD)
// Assumes default stream sequencing; no extra sync needed.
static void esn_tick()
{
  const int N = g_esn_N;
  const int deg = g_esn_deg;
  const int threads = 256;
  const int blocks_state = (N + threads - 1) / threads;

  // Step reservoir
  float theta_scale_inv = 1.0f / g_esn_theta_scale;
  esn_step_kernel<<<blocks_state, threads>>>(d_Widx, d_Wval, d_Win, d_Bias,
                                             g_x_prev, g_x_next,
                                             N, deg, g_esn_leak, theta_scale_inv);
  CUDA_SAFE_CALL(cudaGetLastError());

  // swap state pointers
  float* tmp = g_x_prev; g_x_prev = g_x_next; g_x_next = tmp;

  // Dot partial
  int blocks_dot = (N + threads * 4 - 1) / (threads * 4);
  if (blocks_dot < 1) blocks_dot = 1;
  dot_partial_kernel<<<blocks_dot, threads>>>(d_woutx, g_x_prev, d_part, N);
  CUDA_SAFE_CALL(cudaGetLastError());

  // Finalize (pull w0/w1 from device to avoid race? we read device symbols via memcpyFromSymbol is slow.
  // Instead: we pass host copies of w0/w1 by copying once per frame? Here we keep them on device and read via small memcpy each tick.
  float w0, w1;
  CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&w0, d_esn_w0, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&w1, d_esn_w1, sizeof(float)));

  esn_finalize_kernel<<<1, threads>>>(d_part, blocks_dot, w0, w1);
  CUDA_SAFE_CALL(cudaGetLastError());

  // Learning
  if (g_esn_learning) {
    esn_sgd_update_w_kernel<<<blocks_state, threads>>>(d_woutx, g_x_prev, N, g_esn_lr);
    CUDA_SAFE_CALL(cudaGetLastError());
    esn_sgd_update_scalar_kernel<<<1, 1>>>(g_esn_lr);
    CUDA_SAFE_CALL(cudaGetLastError());
  }
}

// ---------------- Simulation step ----------------

static void init_cuda_state()
{
  CUDA_SAFE_CALL(cudaSetDevice(0));

  // Start with arm raised ~40 degrees
  float th0 = 40.0f * 3.14159265f / 180.0f;
  float om0 = 0.0f;

  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_theta, &th0, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_omega, &om0, sizeof(float)));

  g_theta_host = th0;

  // ESN init: allocate once, reset on subsequent calls
  static bool esn_inited = false;
  if (!esn_inited) {
    esn_allocate_and_init();
    esn_inited = true;
  } else {
    esn_reset_state_only();
  }
}

static void step_simulation()
{
  for (int i = 0; i < g_steps_frame; ++i) {

    if (g_esn_enabled && (g_esn_stride <= 1 || (i % g_esn_stride) == 0)) {
      esn_tick();
    }

    pd_dir_step_kernel<<<1, 1>>>(g_I,
                                 g_gravity,
                                 g_Kp_forward,
                                 g_Kd_forward,
                                 g_Kp_reverse,
                                 g_Kd_reverse,
                                 g_theta_target,
                                 g_esn_ff_gain,
                                 g_esn_enabled ? 1 : 0,
                                 g_dt);
    CUDA_SAFE_CALL(cudaGetLastError());
  }

  CUDA_SAFE_CALL(cudaDeviceSynchronize());
  CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_theta_host, d_theta, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_esn_y_host, d_esn_y, sizeof(float)));
}

// ---------------- OpenGL drawing ----------------

static void draw_axes()
{
  glLineWidth(1.0f);
  glColor3f(0.3f, 0.3f, 0.3f);
  glBegin(GL_LINES);
  glVertex2f(-1.2f, 0.0f);
  glVertex2f( 1.2f, 0.0f);
  glVertex2f(0.0f, -1.2f);
  glVertex2f(0.0f,  1.2f);
  glEnd();
}

static void draw_joint(float theta, float theta_target)
{
  float L      = 0.9f;
  float half_w = 0.06f;

  glPushMatrix();

  // target direction: thin cyan line
  glPushMatrix();
  glRotatef(theta_target * 180.0f / 3.14159265f, 0.0f, 0.0f, 1.0f);
  glColor3f(0.2f, 0.8f, 1.0f);
  glLineWidth(2.0f);
  glBegin(GL_LINES);
  glVertex2f(0.0f, 0.0f);
  glVertex2f(0.0f, -L);
  glEnd();
  glPopMatrix();

  // actual arm: thicker yellow bar
  glRotatef(theta * 180.0f / 3.14159265f, 0.0f, 0.0f, 1.0f);
  glColor3f(0.9f, 0.7f, 0.2f);
  glBegin(GL_QUADS);
  glVertex2f(-half_w, 0.0f);
  glVertex2f( half_w, 0.0f);
  glVertex2f( half_w,-L);
  glVertex2f(-half_w,-L);
  glEnd();

  // pivot disk
  glPointSize(8.0f);
  glColor3f(0.95f, 0.95f, 0.95f);
  glBegin(GL_POINTS);
  glVertex2f(0.0f, 0.0f);
  glEnd();

  glPopMatrix();

  // ESN y indicator bar (bottom-left)
  float y = g_esn_y_host;
  float x0 = -1.15f, y0 = -1.12f;
  float w  = 0.6f,  h  = 0.06f;
  float t  = (y + 1.0f) * 0.5f; // map [-1,1] -> [0,1]
  if (t < 0.0f) t = 0.0f;
  if (t > 1.0f) t = 1.0f;

  // frame
  glColor3f(0.35f, 0.35f, 0.35f);
  glLineWidth(1.0f);
  glBegin(GL_LINE_LOOP);
  glVertex2f(x0,     y0);
  glVertex2f(x0 + w, y0);
  glVertex2f(x0 + w, y0 + h);
  glVertex2f(x0,     y0 + h);
  glEnd();

  // fill
  glColor3f(g_esn_enabled ? 0.85f : 0.25f, 0.35f, 0.85f);
  glBegin(GL_QUADS);
  glVertex2f(x0,         y0);
  glVertex2f(x0 + w*t,   y0);
  glVertex2f(x0 + w*t,   y0 + h);
  glVertex2f(x0,         y0 + h);
  glEnd();
}

// ---------------- GLUT callbacks ----------------

static void display_func()
{
  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

  glMatrixMode(GL_MODELVIEW);
  glLoadIdentity();

  draw_axes();
  draw_joint(g_theta_host, g_theta_target);

  glutSwapBuffers();
}

static void reshape_func(int w, int h)
{
  g_win_w = w;
  g_win_h = h;

  glViewport(0, 0, w, h);

  glMatrixMode(GL_PROJECTION);
  glLoadIdentity();
  gluOrtho2D(-1.3f, 1.3f, -1.3f, 1.3f);

  glMatrixMode(GL_MODELVIEW);
  glLoadIdentity();
}

// Map mouse x to target angle (about ±60 degrees)
static void update_mouse_target(int mx)
{
  float ndc_x = 2.0f * (float)mx / (float)g_win_w - 1.0f;
  float max_deg = 60.0f;
  g_theta_target = ndc_x * max_deg * 3.14159265f / 180.0f;
}

static void mouse_func(int button, int state, int x, int y)
{
  (void)y;
  if (button == GLUT_LEFT_BUTTON) {
    if (state == GLUT_DOWN) {
      g_mouse_down = true;
      update_mouse_target(x);
    } else {
      g_mouse_down = false;
    }
  }
}

static void motion_func(int x, int y)
{
  (void)y;
  if (!g_mouse_down) return;
  update_mouse_target(x);
}

static void cleanup_and_exit()
{
  esn_cleanup();
  cudaDeviceReset();
  std::exit(0);
}

static void keyboard_func(unsigned char key, int x, int y)
{
  (void)x; (void)y;

  if (key == 27 || key == 'q' || key == 'Q') {
    cleanup_and_exit();
  }

  if (key == 'r' || key == 'R') {
    init_cuda_state();
  }

  if (key == 'e' || key == 'E') {
    g_esn_enabled = !g_esn_enabled;
    printf("ESN feedforward: %s\n", g_esn_enabled ? "ON" : "OFF");
  }

  if (key == 'l' || key == 'L') {
    g_esn_learning = !g_esn_learning;
    printf("ESN learning: %s\n", g_esn_learning ? "ON" : "OFF");
  }

  if (key == '[') {
    g_esn_lr *= 0.5f;
    if (g_esn_lr < 1e-8f) g_esn_lr = 1e-8f;
    printf("ESN lr = %.2e\n", g_esn_lr);
  }
  if (key == ']') {
    g_esn_lr *= 2.0f;
    if (g_esn_lr > 1e-1f) g_esn_lr = 1e-1f;
    printf("ESN lr = %.2e\n", g_esn_lr);
  }

  if (key == '-') {
    g_esn_ff_gain *= 0.8f;
    if (g_esn_ff_gain < 0.0f) g_esn_ff_gain = 0.0f;
    printf("ESN ff_gain = %.3f\n", g_esn_ff_gain);
  }
  if (key == '=') {
    g_esn_ff_gain *= 1.25f;
    if (g_esn_ff_gain > 4.0f) g_esn_ff_gain = 4.0f;
    printf("ESN ff_gain = %.3f\n", g_esn_ff_gain);
  }
}

static void idle_func()
{
  step_simulation();
  glutPostRedisplay();
}

// ---------------- main ----------------

int main(int argc, char **argv)
{
  // Optional CLI overrides:
  //   ./siegfried_core Kp_f Kd_f Kp_r Kd_r
  if (argc >= 2) g_Kp_forward = (float)std::atof(argv[1]);
  if (argc >= 3) g_Kd_forward = (float)std::atof(argv[2]);
  if (argc >= 4) g_Kp_reverse = (float)std::atof(argv[3]);
  if (argc >= 5) g_Kd_reverse = (float)std::atof(argv[4]);

  printf("Siegfried Core (ESN + Dir-PD) — CUDA CC1.1 + Immediate GL\n");
  printf("  PD Forward: Kp = %f, Kd = %f\n", g_Kp_forward, g_Kd_forward);
  printf("  PD Reverse: Kp = %f, Kd = %f\n", g_Kp_reverse, g_Kd_reverse);
  printf("  ESN: N=%d deg=%d rho=%.3f leak=%.3f stride=%d lr=%.2e ff_gain=%.3f\n",
         g_esn_N, g_esn_deg, g_esn_rho, g_esn_leak, g_esn_stride, g_esn_lr, g_esn_ff_gain);
  printf("Controls:\n");
  printf("  Left mouse drag: set target angle (~±60 deg)\n");
  printf("  R: reset\n");
  printf("  E: toggle ESN feedforward\n");
  printf("  L: toggle ESN learning\n");
  printf("  [ / ]: lr x0.5 / x2\n");
  printf("  - / =: ff_gain x0.8 / x1.25\n");
  printf("  Q / ESC: quit\n");

  glutInit(&argc, argv);
  glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH);
  glutInitWindowSize(g_win_w, g_win_h);
  glutCreateWindow("Siegfried Core (ESN + Dir-PD) — CUDA CC1.1");

  glClearColor(0.05f, 0.05f, 0.08f, 1.0f);

  init_cuda_state();

  glutDisplayFunc(display_func);
  glutReshapeFunc(reshape_func);
  glutKeyboardFunc(keyboard_func);
  glutMouseFunc(mouse_func);
  glutMotionFunc(motion_func);
  glutIdleFunc(idle_func);

  glutMainLoop();
  return 0;
}
