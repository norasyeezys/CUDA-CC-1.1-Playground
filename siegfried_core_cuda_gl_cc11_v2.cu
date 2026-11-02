// siegfried_core_cuda_gl_cc11_v2.cu
//
// "Siegfried Core" v2: Echo State Network (reservoir) + direction-dependent PD joint,
// plus Motor Babble Autotrain + Readout Save/Load persistence.
// CUDA CC1.1 compatible + immediate-mode OpenGL.
//
// Concept:
//   - PD provides reflex control (tracking theta_target).
//   - ESN learns a feedforward gravity-cancel term by predicting sin(theta).
//     It injects tau_esn = -gravity * ff_gain * y_hat, reducing PD effort.
//   - Motor Babble auto-drives theta_target through bounded random targets so the ESN trains itself.
//   - Persistence: save/load readout weights (w0,w1,woutx[]) so the Core "remembers".
//
// Controls:
//   - Left mouse drag: set target angle (~±60°) (works any time)
//   - B: toggle Motor Babble (auto target driving)
//   - E: toggle ESN feedforward torque
//   - L: toggle ESN learning (SGD on readout)
//   - [ / ]: decrease / increase learning rate (x0.5 / x2)
//   - - / =: decrease / increase ESN feedforward gain
//   - S: save readout weights to disk
//   - O: load readout weights from disk
//   - R: reset joint + reservoir state (keep readout weights)
//   - X: wipe readout weights + reset state (forget)
//   - Q / ESC: quit
//
// Build:
//   nvcc -O3 -arch=sm_11 -lineinfo siegfried_core_cuda_gl_cc11_v2.cu -o siegfried_core \
//        -lGL -lGLU -lglut -lm

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>

#include <sys/stat.h>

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
static float g_Kp_forward = 30.0f;
static float g_Kd_forward =  2.0f;

static float g_Kp_reverse = 60.0f;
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

// ---------------- Motor Babble ----------------

static bool  g_babble_enabled = false;
static float g_babble_max_deg = 55.0f;     // bounds
static float g_babble_interval = 0.35f;    // seconds per new target
static float g_babble_smooth = 0.12f;      // per-frame smoothing toward babble target
static float g_babble_timer = 0.0f;
static float g_babble_target = 0.0f;
static unsigned int g_babble_rng = 0xC0DEF00Du;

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

// ---------------- ESN globals ----------------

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

// Persistence file path
static const char* g_wout_path = "siegfried_core_wout.bin";

// Device scalars / readout scalars
__device__ float d_esn_u    = 0.0f;
__device__ float d_esn_y    = 0.0f;
__device__ float d_esn_err  = 0.0f;

__device__ float d_esn_w0   = 0.0f;
__device__ float d_esn_w1   = 0.0f;

// Device pointers
static int*   d_Widx   = NULL;   // [N*deg]
static float* d_Wval   = NULL;   // [N*deg]
static float* d_Win    = NULL;   // [N]
static float* d_Bias   = NULL;   // [N]
static float* d_x0     = NULL;   // [N]
static float* d_x1     = NULL;   // [N]
static float* d_woutx  = NULL;   // [N]
static float* d_part   = NULL;   // [nPart]

// Host-side ESN state pointers
static float* g_x_prev = NULL;
static float* g_x_next = NULL;

// ---------------- RNG (xorshift32) ----------------

static float frand_uniform(unsigned int* s) {
  unsigned int x = *s;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  *s = x;
  return (x & 0x00FFFFFFu) / 16777216.0f;
}
static float frand_signed(unsigned int* s) { return 2.0f * frand_uniform(s) - 1.0f; }

// ---------------- Reservoir build (ELLPACK) ----------------

typedef struct {
  int N;
  int deg;
  int* idx;
  float* val;
} EllW;

static void ell_alloc(EllW* W, int N, int deg) {
  W->N = N; W->deg = deg;
  W->idx = (int*)malloc(sizeof(int) * (size_t)N * (size_t)deg);
  W->val = (float*)malloc(sizeof(float) * (size_t)N * (size_t)deg);
  if (!W->idx || !W->val) { fprintf(stderr, "FATAL: malloc failed for reservoir\n"); std::exit(EXIT_FAILURE); }
}
static void ell_free(EllW* W) { if (W->idx) free(W->idx); if (W->val) free(W->val); W->idx=NULL; W->val=NULL; }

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
    for (int k = 0; k < deg; ++k) { int j = W->idx[base + k]; acc += W->val[base + k] * x[j]; }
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
  if (!v || !y) { fprintf(stderr, "FATAL: malloc failed in power_iter\n"); std::exit(EXIT_FAILURE); }
  unsigned int s = 42424242u;
  for (int i = 0; i < N; ++i) v[i] = frand_signed(&s);

  float lambda = 1.0f;
  for (int it = 0; it < iters; ++it) {
    ell_matvec_cpu(W, v, y);
    float nrm = vec_norm2(y, N); if (nrm < 1e-12f) nrm = 1e-12f;
    for (int i = 0; i < N; ++i) v[i] = y[i] / nrm;

    ell_matvec_cpu(W, v, y);
    double num = 0.0, den = 0.0;
    for (int i = 0; i < N; ++i) { num += (double)v[i] * (double)y[i]; den += (double)v[i] * (double)v[i]; }
    lambda = (float)(num / (den + 1e-30));
  }
  free(v); free(y);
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
  float x2 = x * x;
  float num = x * (27.0f + x2);
  float den = 27.0f + 9.0f * x2;
  float y = num / den;
  if (y >  1.0f) y =  1.0f;
  if (y < -1.0f) y = -1.0f;
  return y;
}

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

  float th = d_theta;
  float u = th * theta_scale_inv;
  if (u >  1.0f) u =  1.0f;
  if (u < -1.0f) u = -1.0f;

  if (i == 0) d_esn_u = u;

  float acc = 0.0f;
  int base = i * deg;
  for (int k = 0; k < deg; ++k) { int j = Widx[base + k]; acc += Wval[base + k] * x_prev[j]; }
  acc += Win[i] * u + Bias[i];

  float r = fast_tanh(acc);
  float xp = x_prev[i];
  x_next[i] = (1.0f - leak) * xp + leak * r;
}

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
  if (idx < N) acc += woutx[idx] * x[idx];
  idx += blockDim.x;
  if (idx < N) acc += woutx[idx] * x[idx];
  idx += blockDim.x;
  if (idx < N) acc += woutx[idx] * x[idx];
  idx += blockDim.x;
  if (idx < N) acc += woutx[idx] * x[idx];

  ssum[tid] = acc;
  __syncthreads();

  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) ssum[tid] += ssum[tid + s];
    __syncthreads();
  }
  if (tid == 0) partial[blockIdx.x] = ssum[0];
}

__global__ void esn_finalize_kernel(const float* __restrict__ partial, int nPart)
{
  __shared__ float ssum[256];
  int tid = threadIdx.x;

  float acc = 0.0f;
  for (int i = tid; i < nPart; i += blockDim.x) acc += partial[i];
  ssum[tid] = acc;
  __syncthreads();

  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) ssum[tid] += ssum[tid + s];
    __syncthreads();
  }

  if (tid == 0) {
    float u = d_esn_u;
    float dot = ssum[0];
    float y = d_esn_w0 + d_esn_w1 * u + dot;

    if (y >  1.5f) y =  1.5f;
    if (y < -1.5f) y = -1.5f;

    float th = d_theta;
    float y_t = sinf(th);
    float err = y - y_t;

    d_esn_y   = y;
    d_esn_err = err;
  }
}

__global__ void esn_sgd_update_w_kernel(float* __restrict__ woutx,
                                       const float* __restrict__ x,
                                       int N, float lr)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  float err = d_esn_err;
  woutx[i] -= lr * err * x[i];
}

__global__ void esn_sgd_update_scalar_kernel(float lr)
{
  if (blockIdx.x || threadIdx.x) return;
  float err = d_esn_err;
  float u   = d_esn_u;
  d_esn_w0 -= lr * err;
  d_esn_w1 -= lr * err * u;
}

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
    float y = d_esn_y;
    tau_esn = -gravity_scale * esn_ff_gain * y;
  }

  float tau   = tau_pd + tau_g + tau_esn;
  float alpha = tau / I;

  om += alpha * dt;
  th += om * dt;

  d_theta = th;
  d_omega = om;
}

// ---------------- Persistence ----------------

static bool file_exists(const char* path) { struct stat st; return (stat(path, &st) == 0); }

static bool save_readout(const char* path) {
  const int N = g_esn_N;

  float w0 = 0.0f, w1 = 0.0f;
  CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&w0, d_esn_w0, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&w1, d_esn_w1, sizeof(float)));

  float* woutx_h = (float*)malloc(sizeof(float) * (size_t)N);
  if (!woutx_h) return false;
  CUDA_SAFE_CALL(cudaMemcpy(woutx_h, d_woutx, sizeof(float) * (size_t)N, cudaMemcpyDeviceToHost));

  FILE* f = std::fopen(path, "wb");
  if (!f) { free(woutx_h); return false; }

  const unsigned int magic = 0x53434F52u; // 'SCOR'
  const unsigned int ver   = 1u;
  std::fwrite(&magic, sizeof(magic), 1, f);
  std::fwrite(&ver,   sizeof(ver),   1, f);
  std::fwrite(&N,     sizeof(N),     1, f);
  std::fwrite(&w0, sizeof(float), 1, f);
  std::fwrite(&w1, sizeof(float), 1, f);
  std::fwrite(woutx_h, sizeof(float), (size_t)N, f);

  std::fclose(f);
  free(woutx_h);
  return true;
}

static bool load_readout(const char* path) {
  const int N = g_esn_N;
  FILE* f = std::fopen(path, "rb");
  if (!f) return false;

  unsigned int magic = 0, ver = 0;
  int Nfile = 0;
  if (std::fread(&magic, sizeof(magic), 1, f) != 1) { std::fclose(f); return false; }
  if (std::fread(&ver,   sizeof(ver),   1, f) != 1) { std::fclose(f); return false; }
  if (std::fread(&Nfile, sizeof(Nfile), 1, f) != 1) { std::fclose(f); return false; }

  if (magic != 0x53434F52u || ver != 1u || Nfile != N) { std::fclose(f); return false; }

  float w0 = 0.0f, w1 = 0.0f;
  if (std::fread(&w0, sizeof(float), 1, f) != 1) { std::fclose(f); return false; }
  if (std::fread(&w1, sizeof(float), 1, f) != 1) { std::fclose(f); return false; }

  float* woutx_h = (float*)malloc(sizeof(float) * (size_t)N);
  if (!woutx_h) { std::fclose(f); return false; }
  if (std::fread(woutx_h, sizeof(float), (size_t)N, f) != (size_t)N) {
    free(woutx_h); std::fclose(f); return false;
  }
  std::fclose(f);

  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn_w0, &w0, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn_w1, &w1, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpy(d_woutx, woutx_h, sizeof(float) * (size_t)N, cudaMemcpyHostToDevice));

  free(woutx_h);
  return true;
}

// ---------------- ESN init/reset/cleanup ----------------

static void esn_allocate_and_init()
{
  const int N = g_esn_N;
  const int deg = g_esn_deg;

  EllW W;
  ell_alloc(&W, N, deg);
  build_reservoir(&W, 1u, 1.0f);
  scale_reservoir(&W, g_esn_rho);

  float* Win_h  = (float*)malloc(sizeof(float) * (size_t)N);
  float* Bias_h = (float*)malloc(sizeof(float) * (size_t)N);
  if (!Win_h || !Bias_h) { fprintf(stderr, "FATAL: malloc failed for Win/Bias\n"); std::exit(EXIT_FAILURE); }
  unsigned int s = 12345u;
  for (int i = 0; i < N; ++i) { Win_h[i] = frand_signed(&s) * 0.50f; Bias_h[i] = frand_signed(&s) * 0.20f; }

  size_t Wn = (size_t)N * (size_t)deg;
  CUDA_SAFE_CALL(cudaMalloc((void**)&d_Widx,  sizeof(int)   * Wn));
  CUDA_SAFE_CALL(cudaMalloc((void**)&d_Wval,  sizeof(float) * Wn));
  CUDA_SAFE_CALL(cudaMalloc((void**)&d_Win,   sizeof(float) * (size_t)N));
  CUDA_SAFE_CALL(cudaMalloc((void**)&d_Bias,  sizeof(float) * (size_t)N));
  CUDA_SAFE_CALL(cudaMalloc((void**)&d_x0,    sizeof(float) * (size_t)N));
  CUDA_SAFE_CALL(cudaMalloc((void**)&d_x1,    sizeof(float) * (size_t)N));
  CUDA_SAFE_CALL(cudaMalloc((void**)&d_woutx, sizeof(float) * (size_t)N));

  const int threads = 256;
  int blocks = (N + threads * 4 - 1) / (threads * 4);
  if (blocks < 1) blocks = 1;
  CUDA_SAFE_CALL(cudaMalloc((void**)&d_part, sizeof(float) * (size_t)blocks));

  CUDA_SAFE_CALL(cudaMemcpy(d_Widx, W.idx,  sizeof(int)   * Wn, cudaMemcpyHostToDevice));
  CUDA_SAFE_CALL(cudaMemcpy(d_Wval, W.val,  sizeof(float) * Wn, cudaMemcpyHostToDevice));
  CUDA_SAFE_CALL(cudaMemcpy(d_Win,  Win_h,  sizeof(float) * (size_t)N, cudaMemcpyHostToDevice));
  CUDA_SAFE_CALL(cudaMemcpy(d_Bias, Bias_h, sizeof(float) * (size_t)N, cudaMemcpyHostToDevice));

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

  g_x_prev = d_x0;
  g_x_next = d_x1;

  ell_free(&W);
  free(Win_h);
  free(Bias_h);
}

static void esn_reset_state_keep_readout()
{
  if (!d_x0) return;
  const int N = g_esn_N;

  CUDA_SAFE_CALL(cudaMemset(d_x0, 0, sizeof(float) * (size_t)N));
  CUDA_SAFE_CALL(cudaMemset(d_x1, 0, sizeof(float) * (size_t)N));

  float z = 0.0f;
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn_u,  &z, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn_y,  &z, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn_err,&z, sizeof(float)));

  g_x_prev = d_x0;
  g_x_next = d_x1;
}

static void esn_wipe_readout_and_reset()
{
  if (!d_x0) return;
  const int N = g_esn_N;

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

static void esn_tick()
{
  const int N = g_esn_N;
  const int deg = g_esn_deg;
  const int threads = 256;
  const int blocks_state = (N + threads - 1) / threads;

  float theta_scale_inv = 1.0f / g_esn_theta_scale;
  esn_step_kernel<<<blocks_state, threads>>>(d_Widx, d_Wval, d_Win, d_Bias,
                                             g_x_prev, g_x_next,
                                             N, deg, g_esn_leak, theta_scale_inv);
  CUDA_SAFE_CALL(cudaGetLastError());

  float* tmp = g_x_prev; g_x_prev = g_x_next; g_x_next = tmp;

  int blocks_dot = (N + threads * 4 - 1) / (threads * 4);
  if (blocks_dot < 1) blocks_dot = 1;
  dot_partial_kernel<<<blocks_dot, threads>>>(d_woutx, g_x_prev, d_part, N);
  CUDA_SAFE_CALL(cudaGetLastError());

  esn_finalize_kernel<<<1, threads>>>(d_part, blocks_dot);
  CUDA_SAFE_CALL(cudaGetLastError());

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

  float th0 = 40.0f * 3.14159265f / 180.0f;
  float om0 = 0.0f;

  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_theta, &th0, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_omega, &om0, sizeof(float)));

  g_theta_host = th0;

  static bool esn_inited = false;
  if (!esn_inited) {
    esn_allocate_and_init();
    esn_inited = true;

    if (file_exists(g_wout_path)) {
      if (load_readout(g_wout_path)) printf("Loaded readout: %s\n", g_wout_path);
      else printf("Readout exists but failed to load: %s\n", g_wout_path);
    }
  } else {
    esn_reset_state_keep_readout();
  }
}

static void update_motor_babble(float frame_dt)
{
  if (!g_babble_enabled) return;

  g_babble_timer += frame_dt;
  if (g_babble_timer >= g_babble_interval) {
    g_babble_timer -= g_babble_interval;
    float r = frand_signed(&g_babble_rng);
    float deg = r * g_babble_max_deg;
    g_babble_target = deg * 3.14159265f / 180.0f;
  }
  g_theta_target = (1.0f - g_babble_smooth) * g_theta_target + g_babble_smooth * g_babble_target;
}

static void step_simulation()
{
  for (int i = 0; i < g_steps_frame; ++i) {
    if (g_esn_enabled && (g_esn_stride <= 1 || (i % g_esn_stride) == 0)) esn_tick();

    pd_dir_step_kernel<<<1, 1>>>(g_I,
                                 g_gravity,
                                 g_Kp_forward, g_Kd_forward,
                                 g_Kp_reverse, g_Kd_reverse,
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

static void draw_text(float x, float y, const char* s)
{
  glRasterPos2f(x, y);
  for (const char* p = s; *p; ++p) glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *p);
}

static void draw_joint(float theta, float theta_target)
{
  float L      = 0.9f;
  float half_w = 0.06f;

  glPushMatrix();

  glPushMatrix();
  glRotatef(theta_target * 180.0f / 3.14159265f, 0.0f, 0.0f, 1.0f);
  glColor3f(0.2f, 0.8f, 1.0f);
  glLineWidth(2.0f);
  glBegin(GL_LINES);
  glVertex2f(0.0f, 0.0f);
  glVertex2f(0.0f, -L);
  glEnd();
  glPopMatrix();

  glRotatef(theta * 180.0f / 3.14159265f, 0.0f, 0.0f, 1.0f);
  glColor3f(0.9f, 0.7f, 0.2f);
  glBegin(GL_QUADS);
  glVertex2f(-half_w, 0.0f);
  glVertex2f( half_w, 0.0f);
  glVertex2f( half_w,-L);
  glVertex2f(-half_w,-L);
  glEnd();

  glPointSize(8.0f);
  glColor3f(0.95f, 0.95f, 0.95f);
  glBegin(GL_POINTS);
  glVertex2f(0.0f, 0.0f);
  glEnd();

  glPopMatrix();

  float yv = g_esn_y_host;
  float x0 = -1.15f, y0 = -1.12f;
  float w  = 0.62f,  h  = 0.06f;
  float t  = (yv + 1.0f) * 0.5f;
  if (t < 0.0f) t = 0.0f;
  if (t > 1.0f) t = 1.0f;

  glColor3f(0.35f, 0.35f, 0.35f);
  glLineWidth(1.0f);
  glBegin(GL_LINE_LOOP);
  glVertex2f(x0,     y0);
  glVertex2f(x0 + w, y0);
  glVertex2f(x0 + w, y0 + h);
  glVertex2f(x0,     y0 + h);
  glEnd();

  glColor3f(g_esn_enabled ? 0.85f : 0.25f, 0.35f, 0.85f);
  glBegin(GL_QUADS);
  glVertex2f(x0,       y0);
  glVertex2f(x0 + w*t, y0);
  glVertex2f(x0 + w*t, y0 + h);
  glVertex2f(x0,       y0 + h);
  glEnd();

  char buf[256];
  glColor3f(0.85f, 0.85f, 0.85f);
  std::snprintf(buf, sizeof(buf),
                "ESN:%s Learn:%s Babble:%s lr=%.1e ff=%.2f  (S/O save/load, R reset, X wipe)",
                g_esn_enabled ? "ON" : "OFF",
                g_esn_learning ? "ON" : "OFF",
                g_babble_enabled ? "ON" : "OFF",
                g_esn_lr, g_esn_ff_gain);
  draw_text(-1.15f, -1.22f, buf);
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
  g_win_w = w; g_win_h = h;
  glViewport(0, 0, w, h);
  glMatrixMode(GL_PROJECTION);
  glLoadIdentity();
  gluOrtho2D(-1.3f, 1.3f, -1.3f, 1.3f);
  glMatrixMode(GL_MODELVIEW);
  glLoadIdentity();
}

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
    if (state == GLUT_DOWN) { g_mouse_down = true; update_mouse_target(x); }
    else { g_mouse_down = false; }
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

  if (key == 27 || key == 'q' || key == 'Q') cleanup_and_exit();

  if (key == 'r' || key == 'R') init_cuda_state();

  if (key == 'x' || key == 'X') { esn_wipe_readout_and_reset(); printf("ESN readout wiped (forget)\n"); }

  if (key == 'e' || key == 'E') { g_esn_enabled = !g_esn_enabled; printf("ESN feedforward: %s\n", g_esn_enabled ? "ON" : "OFF"); }

  if (key == 'l' || key == 'L') { g_esn_learning = !g_esn_learning; printf("ESN learning: %s\n", g_esn_learning ? "ON" : "OFF"); }

  if (key == 'b' || key == 'B') { g_babble_enabled = !g_babble_enabled; g_babble_timer = 0.0f; printf("Motor Babble: %s\n", g_babble_enabled ? "ON" : "OFF"); }

  if (key == '[') { g_esn_lr *= 0.5f; if (g_esn_lr < 1e-8f) g_esn_lr = 1e-8f; printf("ESN lr = %.2e\n", g_esn_lr); }
  if (key == ']') { g_esn_lr *= 2.0f; if (g_esn_lr > 1e-1f) g_esn_lr = 1e-1f; printf("ESN lr = %.2e\n", g_esn_lr); }

  if (key == '-') { g_esn_ff_gain *= 0.8f; if (g_esn_ff_gain < 0.0f) g_esn_ff_gain = 0.0f; printf("ESN ff_gain = %.3f\n", g_esn_ff_gain); }
  if (key == '=') { g_esn_ff_gain *= 1.25f; if (g_esn_ff_gain > 4.0f) g_esn_ff_gain = 4.0f; printf("ESN ff_gain = %.3f\n", g_esn_ff_gain); }

  if (key == 's' || key == 'S') { bool ok = save_readout(g_wout_path); printf("%s save: %s\n", ok ? "OK" : "FAIL", g_wout_path); }

  if (key == 'o' || key == 'O') { bool ok = load_readout(g_wout_path); printf("%s load: %s\n", ok ? "OK" : "FAIL", g_wout_path); }
}

static void idle_func()
{
  const float frame_dt = g_dt * (float)g_steps_frame;
  update_motor_babble(frame_dt);
  step_simulation();
  glutPostRedisplay();
}

// ---------------- main ----------------

int main(int argc, char **argv)
{
  if (argc >= 2) g_Kp_forward = (float)std::atof(argv[1]);
  if (argc >= 3) g_Kd_forward = (float)std::atof(argv[2]);
  if (argc >= 4) g_Kp_reverse = (float)std::atof(argv[3]);
  if (argc >= 5) g_Kd_reverse = (float)std::atof(argv[4]);

  printf("Siegfried Core v2 (ESN + Dir-PD + Babble + Memory) — CUDA CC1.1 + Immediate GL\n");
  printf("  PD Forward: Kp = %f, Kd = %f\n", g_Kp_forward, g_Kd_forward);
  printf("  PD Reverse: Kp = %f, Kd = %f\n", g_Kp_reverse, g_Kd_reverse);
  printf("  ESN: N=%d deg=%d rho=%.3f leak=%.3f stride=%d lr=%.2e ff_gain=%.3f\n",
         g_esn_N, g_esn_deg, g_esn_rho, g_esn_leak, g_esn_stride, g_esn_lr, g_esn_ff_gain);
  printf("  Readout file: %s\n", g_wout_path);
  printf("Controls: mouse=target  B=babble  E=ff  L=learn  [ ]=lr  -/=ff  S/O=save/load  R=reset  X=wipe  Q=quit\n");

  glutInit(&argc, argv);
  glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH);
  glutInitWindowSize(g_win_w, g_win_h);
  glutCreateWindow("Siegfried Core v2 — ESN + PD + Babble + Memory (CC1.1)");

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
