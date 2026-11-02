// siegfried_core_cuda_gl_cc11_v3.cu
//
// "Siegfried Core" v3: ESN reservoir + direction-dependent PD joint,
// + Motor Babble + Memory persistence
// + DREAM/REPLAY mode (noise-injected imagination drives target)
// + Second readout head (learned dynamics): predicts scaled omega from (theta, tau) history.
//
// CUDA CC1.1 compatible + immediate-mode OpenGL.
//
// What’s new vs v2:
//   1) Two-input reservoir: u0 = theta scaled, u1 = last applied torque scaled.
//   2) Two readout heads:
//        - Head1 learns sin(theta) for gravity feedforward (tau_esn).
//        - Head2 learns omega (scaled) as a simple "dynamics sense" head.
//   3) Dream mode:
//        - Injects deterministic noise into reservoir update.
//        - Drives theta_target from Head1 output (imagination steering).
//   4) Persistence upgraded (ver=2). Still loads old ver=1 files.
//
// Controls:
//   - Left mouse drag: set target angle (~±60°)
//   - B: toggle Motor Babble (auto target exploration)
//   - D: toggle Dream mode (noise + target-from-ESN)
//   - E: toggle ESN feedforward torque (gravity cancel)
//   - L: toggle ESN learning (SGD readout)
//   - [ / ]: learning rate ×0.5 / ×2
//   - - / =: feedforward gain ×0.8 / ×1.25
//   - J / K: dream target gain ↓ / ↑
//   - N / M: dream noise amp ↓ / ↑
//   - S: save readout weights to disk (both heads)
//   - O: load readout weights from disk
//   - R: reset joint + reservoir state (keep memory)
//   - X: wipe memory + reset (forget)
//   - Q / ESC: quit
//
// Build:
//   nvcc -O3 -arch=sm_11 -lineinfo siegfried_core_cuda_gl_cc11_v3.cu -o siegfried_core \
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

static float g_I = 1.0f;
static float g_gravity = 5.0f;

// Directional PD gains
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
static float g_theta_host  = 0.0f;
static float g_esn1_y_host = 0.0f; // sin(theta) predictor
static float g_esn2_y_host = 0.0f; // omega predictor (scaled)

// Mouse state
static bool g_mouse_down = false;

// Time step and integration steps per frame
static const float g_dt          = 0.001f;
static const int   g_steps_frame = 8;

// ---------------- Motor Babble ----------------

static bool  g_babble_enabled = false;
static float g_babble_max_deg = 55.0f;
static float g_babble_interval = 0.35f;
static float g_babble_smooth = 0.12f;
static float g_babble_timer = 0.0f;
static float g_babble_target = 0.0f;
static unsigned int g_babble_rng = 0xC0DEF00Du;

// ---------------- Dream / Replay ----------------

static bool  g_dream_enabled = false;
static float g_dream_gain_deg = 40.0f;   // y1 [-1,1] -> target ±gain
static float g_dream_smooth   = 0.08f;   // smoothing into target
static float g_dream_noise    = 0.08f;   // reservoir noise amplitude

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

// ---------------- CUDA device globals ----------------

__device__ float d_theta = 0.0f;
__device__ float d_omega = 0.0f;
__device__ float d_tau_last = 0.0f;

// Dream controls on device
__device__ int   d_dream = 0;
__device__ float d_noise_amp = 0.0f;
__device__ unsigned int d_tick = 0;

// ---------------- ESN globals ----------------

static int   g_esn_N       = 1024;
static int   g_esn_deg     = 8;
static float g_esn_rho     = 0.95f;
static float g_esn_leak    = 0.20f;
static float g_esn_lr      = 1.0e-4f;
static float g_esn_ff_gain = 1.00f;
static int   g_esn_stride  = 2;

// Input scaling
static float g_esn_theta_scale = 1.2f;   // theta -> u0
static float g_esn_tau_scale   = 12.0f;  // tau -> u1

// Output2 label scaling (omega)
static float g_esn_omega_scale = 8.0f;   // omega -> label2 (scaled)

static bool  g_esn_enabled  = true;
static bool  g_esn_learning = true;

// Persistence file
static const char* g_wout_path = "siegfried_core_wout.bin";

// Device readout state
__device__ float d_esn_u0 = 0.0f;
__device__ float d_esn_u1 = 0.0f;

__device__ float d_esn1_y   = 0.0f;
__device__ float d_esn1_err = 0.0f;
__device__ float d_esn1_w0  = 0.0f;
__device__ float d_esn1_wt  = 0.0f;   // theta scalar weight
__device__ float d_esn1_wq  = 0.0f;   // tau scalar weight

__device__ float d_esn2_y   = 0.0f;
__device__ float d_esn2_err = 0.0f;
__device__ float d_esn2_w0  = 0.0f;
__device__ float d_esn2_wt  = 0.0f;
__device__ float d_esn2_wq  = 0.0f;

// Device pointers
static int*   d_Widx   = NULL;  // [N*deg]
static float* d_Wval   = NULL;  // [N*deg]
static float* d_Win0   = NULL;  // [N] theta input
static float* d_Win1   = NULL;  // [N] tau input
static float* d_Bias   = NULL;  // [N]
static float* d_x0     = NULL;  // [N]
static float* d_x1     = NULL;  // [N]

// Readout weights (two heads)
static float* d_woutx1 = NULL;  // [N]
static float* d_woutx2 = NULL;  // [N]

// Partial sums
static float* d_part1  = NULL;  // [nPart]
static float* d_part2  = NULL;  // [nPart]

// Host-side ESN state pointers
static float* g_x_prev = NULL;
static float* g_x_next = NULL;

// ---------------- RNG (xorshift32) ----------------

static float frand_uniform(unsigned int* s) {
  unsigned int x = *s;
  x ^= x << 13; x ^= x >> 17; x ^= x << 5;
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

__device__ __forceinline__ float hash_noise(int i, unsigned int tick) {
  unsigned int x = (unsigned int)(i) * 9781u ^ tick * 6271u ^ 0x9E3779B9u;
  x ^= x << 13; x ^= x >> 17; x ^= x << 5;
  float u = (x & 0x00FFFFFFu) / 16777216.0f; // [0,1)
  return 2.0f * u - 1.0f;
}

// ESN step: x <- (1-leak)*x + leak*tanh(Wx + Win0*u0 + Win1*u1 + b + dream_noise)
__global__ void esn_step_kernel(const int* __restrict__ Widx,
                                const float* __restrict__ Wval,
                                const float* __restrict__ Win0,
                                const float* __restrict__ Win1,
                                const float* __restrict__ Bias,
                                const float* __restrict__ x_prev,
                                float* __restrict__ x_next,
                                int N, int deg,
                                float leak,
                                float theta_scale_inv,
                                float tau_scale_inv)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;

  float th  = d_theta;
  float tau = d_tau_last;

  float u0 = th  * theta_scale_inv;
  float u1 = tau * tau_scale_inv;

  if (u0 >  1.0f) u0 =  1.0f;
  if (u0 < -1.0f) u0 = -1.0f;
  if (u1 >  1.0f) u1 =  1.0f;
  if (u1 < -1.0f) u1 = -1.0f;

  if (i == 0) { d_esn_u0 = u0; d_esn_u1 = u1; }

  float acc = 0.0f;
  int base = i * deg;
  for (int k = 0; k < deg; ++k) {
    int j = Widx[base + k];
    acc += Wval[base + k] * x_prev[j];
  }
  acc += Win0[i] * u0 + Win1[i] * u1 + Bias[i];

  // Dream: deterministic noise injection
  if (d_dream) {
    float n = hash_noise(i, d_tick);
    acc += d_noise_amp * n;
  }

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

// Finalize both heads and compute errors:
//   head1 label = sin(theta)
//   head2 label = clamp(omega / omega_scale, [-1,1])
__global__ void esn_finalize_kernel(const float* __restrict__ part1,
                                   const float* __restrict__ part2,
                                   int nPart,
                                   float omega_scale_inv)
{
  __shared__ float s1[256];
  __shared__ float s2[256];
  int tid = threadIdx.x;

  float a1 = 0.0f;
  float a2 = 0.0f;
  for (int i = tid; i < nPart; i += blockDim.x) {
    a1 += part1[i];
    a2 += part2[i];
  }
  s1[tid] = a1;
  s2[tid] = a2;
  __syncthreads();

  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) { s1[tid] += s1[tid + s]; s2[tid] += s2[tid + s]; }
    __syncthreads();
  }

  if (tid == 0) {
    float u0 = d_esn_u0;
    float u1 = d_esn_u1;

    float dot1 = s1[0];
    float dot2 = s2[0];

    float y1 = d_esn1_w0 + d_esn1_wt * u0 + d_esn1_wq * u1 + dot1;
    float y2 = d_esn2_w0 + d_esn2_wt * u0 + d_esn2_wq * u1 + dot2;

    if (y1 >  1.5f) y1 =  1.5f;
    if (y1 < -1.5f) y1 = -1.5f;
    if (y2 >  1.5f) y2 =  1.5f;
    if (y2 < -1.5f) y2 = -1.5f;

    float th = d_theta;
    float y1_t = sinf(th);

    float om = d_omega;
    float y2_t = om * omega_scale_inv;
    if (y2_t >  1.0f) y2_t =  1.0f;
    if (y2_t < -1.0f) y2_t = -1.0f;

    d_esn1_y   = y1;
    d_esn1_err = y1 - y1_t;

    d_esn2_y   = y2;
    d_esn2_err = y2 - y2_t;
  }
}

// Update both readout vectors in one pass.
__global__ void esn_sgd_update_w_kernel(float* __restrict__ wout1,
                                       float* __restrict__ wout2,
                                       const float* __restrict__ x,
                                       int N, float lr)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  float e1 = d_esn1_err;
  float e2 = d_esn2_err;
  float xi = x[i];
  wout1[i] -= lr * e1 * xi;
  wout2[i] -= lr * e2 * xi;
}

// Update scalar weights for both heads.
__global__ void esn_sgd_update_scalar_kernel(float lr)
{
  if (blockIdx.x || threadIdx.x) return;
  float u0 = d_esn_u0;
  float u1 = d_esn_u1;

  float e1 = d_esn1_err;
  d_esn1_w0 -= lr * e1;
  d_esn1_wt -= lr * e1 * u0;
  d_esn1_wq -= lr * e1 * u1;

  float e2 = d_esn2_err;
  d_esn2_w0 -= lr * e2;
  d_esn2_wt -= lr * e2 * u0;
  d_esn2_wq -= lr * e2 * u1;
}

__global__ void tick_inc_kernel()
{
  if (blockIdx.x || threadIdx.x) return;
  d_tick += 1u;
}

// PD step + optional ESN feedforward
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
    // head1 learns y ~= sin(theta)
    float y = d_esn1_y;
    tau_esn = -gravity_scale * esn_ff_gain * y;
  }

  float tau   = tau_pd + tau_g + tau_esn;
  float alpha = tau / I;

  om += alpha * dt;
  th += om * dt;

  d_theta = th;
  d_omega = om;
  d_tau_last = tau;
}

// ---------------- Persistence ----------------

static bool file_exists(const char* path) { struct stat st; return (stat(path, &st) == 0); }

// File format:
//   magic 'SCOR' (0x53434F52), ver (1 or 2), N
// ver=1:
//   w0, w1   (maps to w0, wt; wq=0)
//   woutx1[N]
// ver=2:
//   w0_1, wt_1, wq_1, w0_2, wt_2, wq_2
//   woutx1[N], woutx2[N]
static bool save_readout(const char* path)
{
  const int N = g_esn_N;

  float w0_1=0, wt_1=0, wq_1=0, w0_2=0, wt_2=0, wq_2=0;
  CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&w0_1, d_esn1_w0, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&wt_1, d_esn1_wt, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&wq_1, d_esn1_wq, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&w0_2, d_esn2_w0, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&wt_2, d_esn2_wt, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&wq_2, d_esn2_wq, sizeof(float)));

  float* w1 = (float*)malloc(sizeof(float) * (size_t)N);
  float* w2 = (float*)malloc(sizeof(float) * (size_t)N);
  if (!w1 || !w2) { if (w1) free(w1); if (w2) free(w2); return false; }

  CUDA_SAFE_CALL(cudaMemcpy(w1, d_woutx1, sizeof(float) * (size_t)N, cudaMemcpyDeviceToHost));
  CUDA_SAFE_CALL(cudaMemcpy(w2, d_woutx2, sizeof(float) * (size_t)N, cudaMemcpyDeviceToHost));

  FILE* f = std::fopen(path, "wb");
  if (!f) { free(w1); free(w2); return false; }

  const unsigned int magic = 0x53434F52u;
  const unsigned int ver   = 2u;

  std::fwrite(&magic, sizeof(magic), 1, f);
  std::fwrite(&ver,   sizeof(ver),   1, f);
  std::fwrite(&N,     sizeof(N),     1, f);

  std::fwrite(&w0_1, sizeof(float), 1, f);
  std::fwrite(&wt_1, sizeof(float), 1, f);
  std::fwrite(&wq_1, sizeof(float), 1, f);
  std::fwrite(&w0_2, sizeof(float), 1, f);
  std::fwrite(&wt_2, sizeof(float), 1, f);
  std::fwrite(&wq_2, sizeof(float), 1, f);

  std::fwrite(w1, sizeof(float), (size_t)N, f);
  std::fwrite(w2, sizeof(float), (size_t)N, f);

  std::fclose(f);
  free(w1); free(w2);
  return true;
}

static bool load_readout(const char* path)
{
  const int N = g_esn_N;
  FILE* f = std::fopen(path, "rb");
  if (!f) return false;

  unsigned int magic=0, ver=0;
  int Nfile=0;

  if (std::fread(&magic, sizeof(magic), 1, f) != 1) { std::fclose(f); return false; }
  if (std::fread(&ver,   sizeof(ver),   1, f) != 1) { std::fclose(f); return false; }
  if (std::fread(&Nfile, sizeof(Nfile), 1, f) != 1) { std::fclose(f); return false; }

  if (magic != 0x53434F52u || Nfile != N) { std::fclose(f); return false; }

  if (ver == 1u) {
    float w0=0, w1=0;
    if (std::fread(&w0, sizeof(float), 1, f) != 1) { std::fclose(f); return false; }
    if (std::fread(&w1, sizeof(float), 1, f) != 1) { std::fclose(f); return false; }

    float* wout = (float*)malloc(sizeof(float) * (size_t)N);
    if (!wout) { std::fclose(f); return false; }
    if (std::fread(wout, sizeof(float), (size_t)N, f) != (size_t)N) { free(wout); std::fclose(f); return false; }
    std::fclose(f);

    // Map old -> head1, wipe head2
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn1_w0, &w0, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn1_wt, &w1, sizeof(float)));
    float z = 0.0f;
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn1_wq, &z, sizeof(float)));

    CUDA_SAFE_CALL(cudaMemcpy(d_woutx1, wout, sizeof(float) * (size_t)N, cudaMemcpyHostToDevice));

    // wipe head2
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn2_w0, &z, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn2_wt, &z, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn2_wq, &z, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemset(d_woutx2, 0, sizeof(float) * (size_t)N));

    free(wout);
    return true;
  }

  if (ver == 2u) {
    float w0_1=0, wt_1=0, wq_1=0, w0_2=0, wt_2=0, wq_2=0;
    if (std::fread(&w0_1, sizeof(float), 1, f) != 1) { std::fclose(f); return false; }
    if (std::fread(&wt_1, sizeof(float), 1, f) != 1) { std::fclose(f); return false; }
    if (std::fread(&wq_1, sizeof(float), 1, f) != 1) { std::fclose(f); return false; }
    if (std::fread(&w0_2, sizeof(float), 1, f) != 1) { std::fclose(f); return false; }
    if (std::fread(&wt_2, sizeof(float), 1, f) != 1) { std::fclose(f); return false; }
    if (std::fread(&wq_2, sizeof(float), 1, f) != 1) { std::fclose(f); return false; }

    float* a = (float*)malloc(sizeof(float) * (size_t)N);
    float* b = (float*)malloc(sizeof(float) * (size_t)N);
    if (!a || !b) { if (a) free(a); if (b) free(b); std::fclose(f); return false; }

    if (std::fread(a, sizeof(float), (size_t)N, f) != (size_t)N) { free(a); free(b); std::fclose(f); return false; }
    if (std::fread(b, sizeof(float), (size_t)N, f) != (size_t)N) { free(a); free(b); std::fclose(f); return false; }
    std::fclose(f);

    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn1_w0, &w0_1, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn1_wt, &wt_1, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn1_wq, &wq_1, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn2_w0, &w0_2, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn2_wt, &wt_2, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn2_wq, &wq_2, sizeof(float)));

    CUDA_SAFE_CALL(cudaMemcpy(d_woutx1, a, sizeof(float) * (size_t)N, cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(d_woutx2, b, sizeof(float) * (size_t)N, cudaMemcpyHostToDevice));

    free(a); free(b);
    return true;
  }

  std::fclose(f);
  return false;
}

// ---------------- ESN init/reset/cleanup ----------------

static void set_dream_device_state()
{
  int d = g_dream_enabled ? 1 : 0;
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_dream, &d, sizeof(int)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_noise_amp, &g_dream_noise, sizeof(float)));
}

static void esn_zero_readouts()
{
  const int N = g_esn_N;
  CUDA_SAFE_CALL(cudaMemset(d_woutx1, 0, sizeof(float) * (size_t)N));
  CUDA_SAFE_CALL(cudaMemset(d_woutx2, 0, sizeof(float) * (size_t)N));

  float z = 0.0f;
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn1_w0, &z, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn1_wt, &z, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn1_wq, &z, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn2_w0, &z, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn2_wt, &z, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn2_wq, &z, sizeof(float)));
}

static void esn_allocate_and_init()
{
  const int N = g_esn_N;
  const int deg = g_esn_deg;

  EllW W;
  ell_alloc(&W, N, deg);
  build_reservoir(&W, 1u, 1.0f);
  scale_reservoir(&W, g_esn_rho);

  float* Win0_h  = (float*)malloc(sizeof(float) * (size_t)N);
  float* Win1_h  = (float*)malloc(sizeof(float) * (size_t)N);
  float* Bias_h  = (float*)malloc(sizeof(float) * (size_t)N);
  if (!Win0_h || !Win1_h || !Bias_h) { fprintf(stderr, "FATAL: malloc failed for Win/Bias\n"); std::exit(EXIT_FAILURE); }

  unsigned int s = 12345u;
  for (int i = 0; i < N; ++i) {
    Win0_h[i] = frand_signed(&s) * 0.50f;  // theta input
    Win1_h[i] = frand_signed(&s) * 0.25f;  // torque input
    Bias_h[i] = frand_signed(&s) * 0.20f;
  }

  size_t Wn = (size_t)N * (size_t)deg;
  CUDA_SAFE_CALL(cudaMalloc((void**)&d_Widx,  sizeof(int)   * Wn));
  CUDA_SAFE_CALL(cudaMalloc((void**)&d_Wval,  sizeof(float) * Wn));
  CUDA_SAFE_CALL(cudaMalloc((void**)&d_Win0,  sizeof(float) * (size_t)N));
  CUDA_SAFE_CALL(cudaMalloc((void**)&d_Win1,  sizeof(float) * (size_t)N));
  CUDA_SAFE_CALL(cudaMalloc((void**)&d_Bias,  sizeof(float) * (size_t)N));

  CUDA_SAFE_CALL(cudaMalloc((void**)&d_x0,    sizeof(float) * (size_t)N));
  CUDA_SAFE_CALL(cudaMalloc((void**)&d_x1,    sizeof(float) * (size_t)N));

  CUDA_SAFE_CALL(cudaMalloc((void**)&d_woutx1, sizeof(float) * (size_t)N));
  CUDA_SAFE_CALL(cudaMalloc((void**)&d_woutx2, sizeof(float) * (size_t)N));

  const int threads = 256;
  int nPart = (N + threads * 4 - 1) / (threads * 4);
  if (nPart < 1) nPart = 1;
  CUDA_SAFE_CALL(cudaMalloc((void**)&d_part1, sizeof(float) * (size_t)nPart));
  CUDA_SAFE_CALL(cudaMalloc((void**)&d_part2, sizeof(float) * (size_t)nPart));

  CUDA_SAFE_CALL(cudaMemcpy(d_Widx, W.idx,  sizeof(int)   * Wn, cudaMemcpyHostToDevice));
  CUDA_SAFE_CALL(cudaMemcpy(d_Wval, W.val,  sizeof(float) * Wn, cudaMemcpyHostToDevice));
  CUDA_SAFE_CALL(cudaMemcpy(d_Win0, Win0_h, sizeof(float) * (size_t)N, cudaMemcpyHostToDevice));
  CUDA_SAFE_CALL(cudaMemcpy(d_Win1, Win1_h, sizeof(float) * (size_t)N, cudaMemcpyHostToDevice));
  CUDA_SAFE_CALL(cudaMemcpy(d_Bias, Bias_h, sizeof(float) * (size_t)N, cudaMemcpyHostToDevice));

  CUDA_SAFE_CALL(cudaMemset(d_x0,   0, sizeof(float) * (size_t)N));
  CUDA_SAFE_CALL(cudaMemset(d_x1,   0, sizeof(float) * (size_t)N));
  CUDA_SAFE_CALL(cudaMemset(d_part1,0, sizeof(float) * (size_t)nPart));
  CUDA_SAFE_CALL(cudaMemset(d_part2,0, sizeof(float) * (size_t)nPart));

  esn_zero_readouts();

  float z = 0.0f;
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn_u0, &z, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn_u1, &z, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn1_y, &z, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn2_y, &z, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn1_err, &z, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn2_err, &z, sizeof(float)));

  unsigned int t0 = 0u;
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_tick, &t0, sizeof(unsigned int)));

  g_x_prev = d_x0;
  g_x_next = d_x1;

  set_dream_device_state();

  ell_free(&W);
  free(Win0_h); free(Win1_h); free(Bias_h);
}

static void esn_reset_state_keep_readout()
{
  const int N = g_esn_N;
  CUDA_SAFE_CALL(cudaMemset(d_x0, 0, sizeof(float) * (size_t)N));
  CUDA_SAFE_CALL(cudaMemset(d_x1, 0, sizeof(float) * (size_t)N));

  float z = 0.0f;
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn_u0, &z, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn_u1, &z, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn1_y, &z, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn2_y, &z, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn1_err, &z, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_esn2_err, &z, sizeof(float)));

  g_x_prev = d_x0;
  g_x_next = d_x1;
}

static void esn_wipe_readout_and_reset()
{
  esn_zero_readouts();
  esn_reset_state_keep_readout();
}

static void esn_cleanup()
{
  if (d_Widx)  cudaFree(d_Widx);
  if (d_Wval)  cudaFree(d_Wval);
  if (d_Win0)  cudaFree(d_Win0);
  if (d_Win1)  cudaFree(d_Win1);
  if (d_Bias)  cudaFree(d_Bias);
  if (d_x0)    cudaFree(d_x0);
  if (d_x1)    cudaFree(d_x1);
  if (d_woutx1) cudaFree(d_woutx1);
  if (d_woutx2) cudaFree(d_woutx2);
  if (d_part1) cudaFree(d_part1);
  if (d_part2) cudaFree(d_part2);

  d_Widx=NULL; d_Wval=NULL; d_Win0=NULL; d_Win1=NULL; d_Bias=NULL;
  d_x0=NULL; d_x1=NULL; d_woutx1=NULL; d_woutx2=NULL; d_part1=NULL; d_part2=NULL;
  g_x_prev=NULL; g_x_next=NULL;
}

static void esn_tick()
{
  const int N = g_esn_N;
  const int deg = g_esn_deg;
  const int threads = 256;
  const int blocks_state = (N + threads - 1) / threads;

  float theta_inv = 1.0f / g_esn_theta_scale;
  float tau_inv   = 1.0f / g_esn_tau_scale;

  esn_step_kernel<<<blocks_state, threads>>>(d_Widx, d_Wval, d_Win0, d_Win1, d_Bias,
                                             g_x_prev, g_x_next,
                                             N, deg, g_esn_leak, theta_inv, tau_inv);
  CUDA_SAFE_CALL(cudaGetLastError());

  float* tmp = g_x_prev; g_x_prev = g_x_next; g_x_next = tmp;

  int nPart = (N + threads * 4 - 1) / (threads * 4);
  if (nPart < 1) nPart = 1;

  dot_partial_kernel<<<nPart, threads>>>(d_woutx1, g_x_prev, d_part1, N);
  CUDA_SAFE_CALL(cudaGetLastError());
  dot_partial_kernel<<<nPart, threads>>>(d_woutx2, g_x_prev, d_part2, N);
  CUDA_SAFE_CALL(cudaGetLastError());

  float omega_inv = 1.0f / g_esn_omega_scale;
  esn_finalize_kernel<<<1, threads>>>(d_part1, d_part2, nPart, omega_inv);
  CUDA_SAFE_CALL(cudaGetLastError());

  if (g_esn_learning) {
    esn_sgd_update_w_kernel<<<blocks_state, threads>>>(d_woutx1, d_woutx2, g_x_prev, N, g_esn_lr);
    CUDA_SAFE_CALL(cudaGetLastError());
    esn_sgd_update_scalar_kernel<<<1, 1>>>(g_esn_lr);
    CUDA_SAFE_CALL(cudaGetLastError());
  }

  tick_inc_kernel<<<1,1>>>();
  CUDA_SAFE_CALL(cudaGetLastError());
}

// ---------------- Simulation loop ----------------

static void init_cuda_state()
{
  CUDA_SAFE_CALL(cudaSetDevice(0));

  float th0 = 40.0f * 3.14159265f / 180.0f;
  float om0 = 0.0f;
  float tau0 = 0.0f;

  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_theta, &th0, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_omega, &om0, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_tau_last, &tau0, sizeof(float)));

  g_theta_host = th0;

  static bool inited = false;
  if (!inited) {
    esn_allocate_and_init();
    inited = true;

    // auto-load if present
    if (file_exists(g_wout_path)) {
      if (load_readout(g_wout_path)) printf("Loaded readout: %s\n", g_wout_path);
      else printf("Readout exists but failed to load: %s\n", g_wout_path);
    }
  } else {
    esn_reset_state_keep_readout();
  }

  set_dream_device_state();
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

static float clampf(float x, float a, float b) { return (x < a) ? a : (x > b) ? b : x; }

static void update_dream_target()
{
  if (!g_dream_enabled) return;
  if (g_mouse_down) return; // mouse has priority while dragging

  float gain = g_dream_gain_deg * 3.14159265f / 180.0f;
  float tgt = clampf(g_esn1_y_host, -1.0f, 1.0f) * gain;

  g_theta_target = (1.0f - g_dream_smooth) * g_theta_target + g_dream_smooth * tgt;
}

static void step_simulation()
{
  for (int i = 0; i < g_steps_frame; ++i) {
    if (g_esn_enabled && (g_esn_stride <= 1 || (i % g_esn_stride) == 0)) esn_tick();

    pd_dir_step_kernel<<<1,1>>>(g_I, g_gravity,
                                g_Kp_forward, g_Kd_forward,
                                g_Kp_reverse, g_Kd_reverse,
                                g_theta_target,
                                g_esn_ff_gain,
                                g_esn_enabled ? 1 : 0,
                                g_dt);
    CUDA_SAFE_CALL(cudaGetLastError());
  }

  CUDA_SAFE_CALL(cudaDeviceSynchronize());
  CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_theta_host,  d_theta,  sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_esn1_y_host, d_esn1_y, sizeof(float)));
  CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_esn2_y_host, d_esn2_y, sizeof(float)));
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

static void draw_bar(float x0, float y0, float w, float h, float v, float r, float g, float b)
{
  float t = (v + 1.0f) * 0.5f;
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

  glColor3f(r, g, b);
  glBegin(GL_QUADS);
  glVertex2f(x0,       y0);
  glVertex2f(x0 + w*t, y0);
  glVertex2f(x0 + w*t, y0 + h);
  glVertex2f(x0,       y0 + h);
  glEnd();
}

static void draw_joint(float theta, float theta_target)
{
  float L      = 0.9f;
  float half_w = 0.06f;

  glPushMatrix();

  // target line
  glPushMatrix();
  glRotatef(theta_target * 180.0f / 3.14159265f, 0.0f, 0.0f, 1.0f);
  glColor3f(0.2f, 0.8f, 1.0f);
  glLineWidth(2.0f);
  glBegin(GL_LINES);
  glVertex2f(0.0f, 0.0f);
  glVertex2f(0.0f, -L);
  glEnd();
  glPopMatrix();

  // arm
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

  // Bars: head1 (magenta), head2 (green)
  draw_bar(-1.15f, -1.12f, 0.62f, 0.06f, (float)clampf(g_esn1_y_host, -1.0f, 1.0f),
           g_esn_enabled ? 0.85f : 0.25f, 0.35f, 0.85f);
  draw_bar(-1.15f, -1.04f, 0.62f, 0.06f, (float)clampf(g_esn2_y_host, -1.0f, 1.0f),
           0.30f, g_esn_enabled ? 0.85f : 0.25f, 0.35f);

  // Status
  char buf[320];
  std::snprintf(buf, sizeof(buf),
    "ESN:%s Learn:%s Babble:%s Dream:%s  lr=%.1e ff=%.2f  dreamGain=%.0fdeg noise=%.2f",
    g_esn_enabled ? "ON" : "OFF",
    g_esn_learning ? "ON" : "OFF",
    g_babble_enabled ? "ON" : "OFF",
    g_dream_enabled ? "ON" : "OFF",
    g_esn_lr, g_esn_ff_gain, g_dream_gain_deg, g_dream_noise);
  glColor3f(0.85f, 0.85f, 0.85f);
  draw_text(-1.15f, -1.22f, buf);

  draw_text(-1.15f, -1.28f, "B=babble D=dream E=ff L=learn [ ]=lr -/=ff J/K=gain N/M=noise S/O=save/load R=reset X=wipe");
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

  if (key == 'x' || key == 'X') { esn_wipe_readout_and_reset(); printf("ESN memory wiped (forget)\n"); }

  if (key == 'e' || key == 'E') { g_esn_enabled = !g_esn_enabled; printf("ESN feedforward: %s\n", g_esn_enabled ? "ON" : "OFF"); }

  if (key == 'l' || key == 'L') { g_esn_learning = !g_esn_learning; printf("ESN learning: %s\n", g_esn_learning ? "ON" : "OFF"); }

  if (key == 'b' || key == 'B') { g_babble_enabled = !g_babble_enabled; g_babble_timer = 0.0f; printf("Motor Babble: %s\n", g_babble_enabled ? "ON" : "OFF"); }

  if (key == 'd' || key == 'D') {
    g_dream_enabled = !g_dream_enabled;
    set_dream_device_state();
    printf("Dream mode: %s\n", g_dream_enabled ? "ON" : "OFF");
  }

  if (key == '[') { g_esn_lr *= 0.5f; if (g_esn_lr < 1e-8f) g_esn_lr = 1e-8f; printf("ESN lr = %.2e\n", g_esn_lr); }
  if (key == ']') { g_esn_lr *= 2.0f; if (g_esn_lr > 1e-1f) g_esn_lr = 1e-1f; printf("ESN lr = %.2e\n", g_esn_lr); }

  if (key == '-') { g_esn_ff_gain *= 0.8f; if (g_esn_ff_gain < 0.0f) g_esn_ff_gain = 0.0f; printf("ESN ff_gain = %.3f\n", g_esn_ff_gain); }
  if (key == '=') { g_esn_ff_gain *= 1.25f; if (g_esn_ff_gain > 4.0f) g_esn_ff_gain = 4.0f; printf("ESN ff_gain = %.3f\n", g_esn_ff_gain); }

  if (key == 'j' || key == 'J') { g_dream_gain_deg *= 0.85f; if (g_dream_gain_deg < 5.0f) g_dream_gain_deg = 5.0f; printf("Dream gain = %.1f deg\n", g_dream_gain_deg); }
  if (key == 'k' || key == 'K') { g_dream_gain_deg *= 1.18f; if (g_dream_gain_deg > 85.0f) g_dream_gain_deg = 85.0f; printf("Dream gain = %.1f deg\n", g_dream_gain_deg); }

  if (key == 'n' || key == 'N') { g_dream_noise *= 0.80f; if (g_dream_noise < 0.0f) g_dream_noise = 0.0f; set_dream_device_state(); printf("Dream noise = %.3f\n", g_dream_noise); }
  if (key == 'm' || key == 'M') { g_dream_noise *= 1.25f; if (g_dream_noise > 0.60f) g_dream_noise = 0.60f; set_dream_device_state(); printf("Dream noise = %.3f\n", g_dream_noise); }

  if (key == 's' || key == 'S') { bool ok = save_readout(g_wout_path); printf("%s save: %s\n", ok ? "OK" : "FAIL", g_wout_path); }
  if (key == 'o' || key == 'O') { bool ok = load_readout(g_wout_path); printf("%s load: %s\n", ok ? "OK" : "FAIL", g_wout_path); }
}

static void idle_func()
{
  const float frame_dt = g_dt * (float)g_steps_frame;

  update_motor_babble(frame_dt);
  update_dream_target();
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

  printf("Siegfried Core v3 — ESN(2-head) + Dir-PD + Babble + Dream + Memory — CUDA CC1.1 + GL\n");
  printf("  PD Forward: Kp=%f Kd=%f | Reverse: Kp=%f Kd=%f\n", g_Kp_forward, g_Kd_forward, g_Kp_reverse, g_Kd_reverse);
  printf("  ESN: N=%d deg=%d rho=%.3f leak=%.3f stride=%d lr=%.2e ff=%.3f\n", g_esn_N, g_esn_deg, g_esn_rho, g_esn_leak, g_esn_stride, g_esn_lr, g_esn_ff_gain);
  printf("  Input scales: theta=%.2f tau=%.2f | omega label scale=%.2f\n", g_esn_theta_scale, g_esn_tau_scale, g_esn_omega_scale);
  printf("  Readout file: %s\n", g_wout_path);
  printf("Controls: mouse=target B=babble D=dream E=ff L=learn [ ]=lr -/=ff J/K=gain N/M=noise S/O=save/load R=reset X=wipe Q=quit\n");

  glutInit(&argc, argv);
  glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH);
  glutInitWindowSize(g_win_w, g_win_h);
  glutCreateWindow("Siegfried Core v3 — 2-head ESN + PD + Dream (CC1.1)");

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
