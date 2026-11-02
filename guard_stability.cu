// guard_stability.cu
// CUDA Guard Pose Stability Scanner (planar 2-link arm, with gravity)
// Target: older GPUs (e.g. Quadro FX 770M, compute capability 1.1)

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>

#include <cuda_runtime.h>

#define DEG2RAD 0.017453292519943295769f

// --- Geometric + torque capacity parameters ---
// Edit these for Siegfried's arm:
static const float L1       = 0.32f;   // upper arm length (m)
static const float L2       = 0.35f;   // forearm+hand length (m)
static const float L1C      = 0.16f;   // COM of upper arm from shoulder (m)
static const float L2C      = 0.18f;   // COM of forearm+hand from elbow (m)

static const float M1       = 4.0f;    // mass of upper arm (kg)
static const float M2       = 3.0f;    // mass of forearm+hand (kg)
static const float MS       = 7.0f;    // effective sword mass at the tip (kg)

static const float G        = 9.81f;   // gravitational acceleration (m/s^2)

static const float TAU1_MAX = 1200.0f; // shoulder torque limit (Nm)
static const float TAU2_MAX = 800.0f;  // elbow torque limit (Nm)

#define CUDA_CHECK(err)                                                    \
    do {                                                                   \
        cudaError_t e = (err);                                             \
        if (e != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error %s:%d: %s\n",                      \
                    __FILE__, __LINE__, cudaGetErrorString(e));           \
            exit(1);                                                       \
        }                                                                  \
    } while (0)

// Kernel: one thread per pose
__global__ void guard_stability_kernel(
    const float* __restrict__ theta1,
    const float* __restrict__ theta2,
    const float* __restrict__ fx,
    const float* __restrict__ fy,
    float* __restrict__ tau1_out,
    float* __restrict__ tau2_out,
    float* __restrict__ margin_out,
    int n,
    float L1, float L2,
    float L1C, float L2C,
    float m1, float m2, float ms,
    float g,
    float tau1_max, float tau2_max)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float t1 = theta1[i];
    float t2 = theta2[i];
    float Fx = fx[i];
    float Fy = fy[i];

    float t12 = t1 + t2;
    float s1  = sinf(t1);
    float c1  = cosf(t1);
    float s12 = sinf(t12);
    float c12 = cosf(t12);

    // --- External load contribution (end-effector Fx, Fy) ---
    //
    // x = L1 cos(t1) + L2 cos(t1 + t2)
    // y = L1 sin(t1) + L2 sin(t1 + t2)
    //
    // ∂x/∂t1 = -L1 sin(t1) - L2 sin(t1 + t2)
    // ∂x/∂t2 = -L2 sin(t1 + t2)
    // ∂y/∂t1 =  L1 cos(t1) + L2 cos(t1 + t2)
    // ∂y/∂t2 =  L2 cos(t1 + t2)
    float dx_dt1 = -L1 * s1  - L2 * s12;
    float dx_dt2 = -L2 * s12;
    float dy_dt1 =  L1 * c1  + L2 * c12;
    float dy_dt2 =  L2 * c12;

    float tau1_ext = dx_dt1 * Fx + dy_dt1 * Fy;
    float tau2_ext = dx_dt2 * Fx + dy_dt2 * Fy;

    // --- Gravity contribution from link masses + sword ---
    //
    // Gravity acts as F = (0, -m g). Torque about a joint is τ = r × F = x*Fy - y*Fx.
    // Since Fx = 0, Fy = -m g => τ = -m g * x.
    //
    // Shoulder joint at origin:
    //   COM1: x1 = L1C cos(t1)
    //   Elbow: xE = L1 cos(t1)
    //   COM2: x2 = xE + L2C cos(t1 + t2)
    //   Sword tip: xe = xE + L2 cos(t1 + t2)
    //
    // Elbow joint at (L1 cos t1, L1 sin t1):
    //   relative COM2 x' = L2C cos(t1 + t2)
    //   relative tip  x' = L2 cos(t1 + t2)

    float x1   = L1C * c1;
    float xE   = L1   * c1;
    float x2   = xE   + L2C * c12;
    float xe   = xE   + L2   * c12;
    float x2_e = L2C * c12; // relative to elbow
    float xe_e = L2   * c12; // relative to elbow

    float tau1_grav = -g * (m1 * x1 + m2 * x2 + ms * xe);
    float tau2_grav = -g * (m2 * x2_e + ms * xe_e);

    float tau1 = tau1_ext + tau1_grav;
    float tau2 = tau2_ext + tau2_grav;

    float u1 = fabsf(tau1) / tau1_max;
    float u2 = fabsf(tau2) / tau2_max;
    float util = fmaxf(u1, u2);
    float margin = 1.0f - util;

    tau1_out[i]   = tau1;
    tau2_out[i]   = tau2;
    margin_out[i] = margin;
}

// Load poses from a text file:
// Each line: theta1_deg theta2_deg Fx Fy
// Angles in degrees, force in Newtons.
bool load_poses_from_file(const char* filename,
                          std::vector<float>& theta1,
                          std::vector<float>& theta2,
                          std::vector<float>& fx,
                          std::vector<float>& fy)
{
    FILE* f = std::fopen(filename, "r");
    if (!f) {
        std::fprintf(stderr, "Could not open file '%s'\n", filename);
        return false;
    }

    float t1_deg, t2_deg, Fx, Fy;
    int count = 0;
    while (std::fscanf(f, "%f %f %f %f", &t1_deg, &t2_deg, &Fx, &Fy) == 4) {
        theta1.push_back(t1_deg * DEG2RAD);
        theta2.push_back(t2_deg * DEG2RAD);
        fx.push_back(Fx);
        fy.push_back(Fy);
        ++count;
    }

    std::fclose(f);

    if (count == 0) {
        std::fprintf(stderr, "No valid pose lines found in '%s'\n", filename);
        return false;
    }

    std::fprintf(stderr, "Loaded %d poses from '%s'\n", count, filename);
    return true;
}

// Fallback: small synthetic set of guards
void build_synthetic_poses(std::vector<float>& theta1,
                           std::vector<float>& theta2,
                           std::vector<float>& fx,
                           std::vector<float>& fy)
{
    struct PoseDef {
        float t1_deg, t2_deg;
        float Fx, Fy;
    };

    PoseDef poses[] = {
        {  30.0f,   60.0f,   0.0f,  -150.0f },
        {  10.0f,   90.0f,  40.0f,  -150.0f },
        {  45.0f,   45.0f,   0.0f,  -200.0f },
        { -10.0f,  120.0f, -30.0f,  -120.0f },
        {  60.0f,   20.0f,   0.0f,  -180.0f },
        {  15.0f,  130.0f,  60.0f,  -140.0f },
        { -20.0f,   80.0f, -50.0f,  -160.0f },
        {  75.0f,  -20.0f,   0.0f,  -220.0f }
    };

    int n = sizeof(poses) / sizeof(poses[0]);
    theta1.reserve(n);
    theta2.reserve(n);
    fx.reserve(n);
    fy.reserve(n);

    for (int i = 0; i < n; ++i) {
        theta1.push_back(poses[i].t1_deg * DEG2RAD);
        theta2.push_back(poses[i].t2_deg * DEG2RAD);
        fx.push_back(poses[i].Fx);
        fy.push_back(poses[i].Fy);
    }

    std::fprintf(stderr, "Built %d synthetic poses.\n", n);
}

int main(int argc, char** argv)
{
    std::vector<float> h_theta1;
    std::vector<float> h_theta2;
    std::vector<float> h_fx;
    std::vector<float> h_fy;

    if (argc >= 2) {
        if (!load_poses_from_file(argv[1], h_theta1, h_theta2, h_fx, h_fy)) {
            std::fprintf(stderr, "Falling back to synthetic test poses.\n");
            h_theta1.clear();
            h_theta2.clear();
            h_fx.clear();
            h_fy.clear();
            build_synthetic_poses(h_theta1, h_theta2, h_fx, h_fy);
        }
    } else {
        build_synthetic_poses(h_theta1, h_theta2, h_fx, h_fy);
    }

    int n = (int)h_theta1.size();
    if (n == 0) {
        std::fprintf(stderr, "No poses to process.\n");
        return 1;
    }

    float *d_theta1 = 0, *d_theta2 = 0, *d_fx = 0, *d_fy = 0;
    float *d_tau1 = 0, *d_tau2 = 0, *d_margin = 0;

    size_t bytes = n * sizeof(float);

    CUDA_CHECK(cudaMalloc((void**)&d_theta1, bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_theta2, bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_fx,     bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_fy,     bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_tau1,   bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_tau2,   bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_margin, bytes));

    CUDA_CHECK(cudaMemcpy(d_theta1, &h_theta1[0], bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_theta2, &h_theta2[0], bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fx,     &h_fx[0],     bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fy,     &h_fy[0],     bytes, cudaMemcpyHostToDevice));

    int blockSize = 128;
    int gridSize  = (n + blockSize - 1) / blockSize;

    guard_stability_kernel<<<gridSize, blockSize>>>(
        d_theta1, d_theta2, d_fx, d_fy,
        d_tau1, d_tau2, d_margin,
        n,
        L1, L2,
        L1C, L2C,
        M1, M2, MS,
        G,
        TAU1_MAX, TAU2_MAX);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_tau1(n), h_tau2(n), h_margin(n);
    CUDA_CHECK(cudaMemcpy(&h_tau1[0],   d_tau1,   bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_tau2[0],   d_tau2,   bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_margin[0], d_margin, bytes, cudaMemcpyDeviceToHost));

    std::printf("# Guard Pose Stability Scan (with gravity)\n");
    std::printf("# L1 = %.3f m, L2 = %.3f m, L1C = %.3f m, L2C = %.3f m\n",
                L1, L2, L1C, L2C);
    std::printf("# M1 = %.2f kg, M2 = %.2f kg, MS = %.2f kg, g = %.2f m/s^2\n",
                M1, M2, MS, G);
    std::printf("# tau1_max = %.1f Nm, tau2_max = %.1f Nm\n",
                TAU1_MAX, TAU2_MAX);
    std::printf("# idx  t1_deg  t2_deg   Fx     Fy    tau1     tau2   util(%%)   margin\n");

    for (int i = 0; i < n; ++i) {
        float t1_deg = h_theta1[i] / DEG2RAD;
        float t2_deg = h_theta2[i] / DEG2RAD;

        float u1 = std::fabs(h_tau1[i]) / TAU1_MAX;
        float u2 = std::fabs(h_tau2[i]) / TAU2_MAX;
        float util = (u1 > u2) ? u1 : u2;

        std::printf("%4d %7.2f %7.2f %6.1f %6.1f %8.2f %8.2f %8.1f %8.3f\n",
                    i,
                    t1_deg, t2_deg,
                    h_fx[i], h_fy[i],
                    h_tau1[i], h_tau2[i],
                    util * 100.0f,
                    h_margin[i]);
    }

    cudaFree(d_theta1);
    cudaFree(d_theta2);
    cudaFree(d_fx);
    cudaFree(d_fy);
    cudaFree(d_tau1);
    cudaFree(d_tau2);
    cudaFree(d_margin);

    return 0;
}
