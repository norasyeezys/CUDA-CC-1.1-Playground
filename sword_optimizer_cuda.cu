// sword_optimizer_cuda.cu
//
// Sword optimizer using CUDA for parallel parameter sweep with MASS PENALTY,
// material choice (steel vs titanium), and a configurable thickness/tip_radius ratio.
//
// Goal:
//   For a sword of length L thrusting into a BONE wall of thickness 0.05 m,
//   sweep sword thickness t over a range, for BOTH steel and titanium blades,
//   with tip radius defined by:
//
//       tip_radius = t / ratio
//
//   where 'ratio' = thickness / tip_radius is a CLI argument, clamped to [2, 10].
//
//   For each design, compute:
//       - Euler buckling load P_cr
//       - Axial yield & ultimate loads
//       - Limiting load F_limit = min(P_cr, F_yield, F_ult)
//       - Contact stress on bone at F_limit
//       - bone_ratio = sigma_contact / sigma_y_bone
//       - mass = density * (L * width * thickness)
//       - score = (bone_ratio) / mass     (damage per kg)
//
//   Then pick the designs that maximize 'score'.
//
// Usage:
//   ./sword_optimizer_cuda [sword_length_m] [num_thickness_samples] [thickness_tip_ratio]
//
//   sword_length_m        : e.g. 1.2
//   num_thickness_samples : number of thickness points per material (default 64)
//   thickness_tip_ratio   : thickness / tip_radius (default 2, clamped to [2, 10])
//
// Compile:
//   nvcc -arch=sm_11 sword_optimizer_cuda.cu -o sword_optimizer_cuda
//

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ---------------- Material properties ----------------

struct MatProps {
    float E;        // Young's modulus [Pa]
    float sigma_y;  // Yield strength [Pa]
    float sigma_u;  // Ultimate strength [Pa]
    float density;  // Density [kg/m^3]
};

// Sword materials (rough values)
static const MatProps SWORD_STEEL = {
    210.0e9f,   // E
    900.0e6f,   // sigma_y
    1200.0e6f,  // sigma_u
    7800.0f     // density
};

static const MatProps SWORD_TITANIUM = {
    110.0e9f,   // E
    800.0e6f,   // sigma_y
    1000.0e6f,  // sigma_u
    4500.0f     // density
};

// Bone target (rough values)
static const MatProps TARGET_BONE = {
    15.0e9f,    // E
    80.0e6f,    // sigma_y
    150.0e6f,   // sigma_u
    1900.0f     // density
};

static const float BONE_THICKNESS = 0.05f; // [m], fixed in this optimizer

// ---------------- Result struct ----------------

struct SwordResult {
    float thickness;       // sword thickness [m]
    float tip_radius;      // tip radius [m] = thickness / ratio
    float F_limit;         // limiting load at sword failure [N]
    float P_cr;            // Euler buckling load [N]
    float F_yield;         // axial yield load [N]
    float F_ult;           // ultimate load [N]
    float sigma_contact;   // contact stress on bone at F_limit [Pa]
    float bone_ratio;      // sigma_contact / sigma_y_bone
    float mass;            // sword mass [kg]
    float score;           // objective = bone_ratio / mass
    int   material_id;     // 0 = steel, 1 = titanium
};

// ---------------- CUDA error helper ----------------

static void check_cuda(cudaError_t err, const char* where)
{
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", where, cudaGetErrorString(err));
        std::exit(1);
    }
}

// ---------------- Kernel ----------------

__global__ void sweep_swords_kernel(
    int    N_thick,        // thickness samples per material
    int    N_mat,          // number of sword materials (2)
    float  L_sword,
    float  width_sword,
    MatProps sword0,
    MatProps sword1,
    MatProps bone,
    float  bone_thickness,
    float  t_min,
    float  t_max,
    float  ratio_thickness_tip, // thickness / tip_radius
    SwordResult* results)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N_total = N_thick * N_mat;
    if (idx >= N_total) return;

    int mat_idx    = idx / N_thick;   // 0..N_mat-1
    int thick_idx  = idx % N_thick;   // 0..N_thick-1

    MatProps sword = (mat_idx == 0) ? sword0 : sword1;

    float u = (N_thick > 1) ? (float)thick_idx / (float)(N_thick - 1) : 0.0f;
    float t = t_min + u * (t_max - t_min);  // sword thickness [m]
    if (t < 1.0e-4f) t = 1.0e-4f;

    // Thickness / tip_radius = ratio_thickness_tip  =>  tip_radius = t / ratio
    float r_tip = t / ratio_thickness_tip;
    if (r_tip < 1.0e-4f) r_tip = 1.0e-4f;

    // Cross-section area and second moment of area for weak-axis buckling.
    float A_sword = width_sword * t;       // [m^2]
    if (A_sword <= 0.0f) A_sword = 1.0e-6f;

    float I = width_sword * t * t * t / 12.0f; // [m^4]
    if (I <= 0.0f) I = 1.0e-12f;

    // Euler buckling load, pinned-pinned: K = 1.0
    float K     = 1.0f;
    float L_eff = K * L_sword;
    float P_cr  = 0.0f;
    if (L_eff > 0.0f) {
        P_cr = (float)(M_PI * M_PI) * sword.E * I / (L_eff * L_eff);
    }

    // Axial yield and ultimate loads
    float F_yield = sword.sigma_y * A_sword;
    float F_ult   = sword.sigma_u * A_sword;

    // Limiting load: sword fails at min(P_cr, F_yield, F_ult)
    float F_limit = P_cr;
    if (F_yield < F_limit) F_limit = F_yield;
    if (F_ult   < F_limit) F_limit = F_ult;
    if (F_limit < 0.0f)    F_limit = 0.0f;

    // Contact stress on bone at F_limit
    float A_tip = (float)M_PI * r_tip * r_tip;
    if (A_tip <= 0.0f) A_tip = 1.0e-6f;

    float sigma_contact = (F_limit > 0.0f) ? (F_limit / A_tip) : 0.0f;

    // Bone yield reference
    float sigma_y_bone = (bone.sigma_y > 0.0f) ? bone.sigma_y : 1.0f;
    float bone_ratio   = sigma_contact / sigma_y_bone;

    // Mass penalty: sword mass = density * volume
    float volume = L_sword * width_sword * t; // [m^3]
    float mass   = sword.density * volume;    // [kg]
    if (mass < 1.0e-4f) mass = 1.0e-4f;

    float score = bone_ratio / mass;         // damage-per-mass

    // Store result
    SwordResult r;
    r.thickness     = t;
    r.tip_radius    = r_tip;
    r.F_limit       = F_limit;
    r.P_cr          = P_cr;
    r.F_yield       = F_yield;
    r.F_ult         = F_ult;
    r.sigma_contact = sigma_contact;
    r.bone_ratio    = bone_ratio;
    r.mass          = mass;
    r.score         = score;
    r.material_id   = mat_idx;

    results[idx] = r;
}

// ---------------- main ----------------

int main(int argc, char** argv)
{
    float L_sword = 1.2f;   // default [m]
    int   N_thick = 64;     // default number of thickness samples per material
    float ratio_thickness_tip = 2.0f; // default thickness / tip_radius

    if (argc >= 2) {
        float L = std::atof(argv[1]);
        if (L > 0.1f && L < 3.0f) {
            L_sword = L;
        }
    }
    if (argc >= 3) {
        int n = std::atoi(argv[2]);
        if (n > 1 && n <= 4096) {
            N_thick = n;
        }
    }
    if (argc >= 4) {
        float r = std::atof(argv[3]);
        if (r < 2.0f)  r = 2.0f;
        if (r > 10.0f) r = 10.0f;
        ratio_thickness_tip = r;
    }

    // Sword width: keep consistent with your GL sim (0.04 m).
    float width_sword = 0.04f; // [m]

    // Thickness sweep range [m]
    float t_min = 0.002f;  //  2 mm
    float t_max = 0.020f;  // 20 mm

    const int N_mat   = 2; // steel, titanium
    int       N_total = N_thick * N_mat;

    const char* mat_names[N_mat] = {
        "Steel",
        "Titanium"
    };

    std::printf("Sword Optimizer (CUDA sweep with mass penalty + ratio)\n");
    std::printf("  Materials: Steel and Titanium\n");
    std::printf("  Target: Bone wall\n");
    std::printf("  Sword length            L   = %.3f m\n", L_sword);
    std::printf("  Sword width                 = %.3f m\n", width_sword);
    std::printf("  Bone thickness              = %.3f m\n", BONE_THICKNESS);
    std::printf("  Thickness sweep             = [%.3f mm .. %.3f mm]\n",
                t_min * 1000.0f, t_max * 1000.0f);
    std::printf("  Samples per material        = %d (total designs = %d)\n",
                N_thick, N_total);
    std::printf("  thickness / tip_radius      = %.3f (clamped to [2, 10])\n",
                ratio_thickness_tip);
    std::printf("\n");

    // Allocate device + host buffers
    SwordResult* d_results = 0;
    SwordResult* h_results = (SwordResult*)std::malloc(N_total * sizeof(SwordResult));
    if (!h_results) {
        std::fprintf(stderr, "Host malloc failed\n");
        return 1;
    }

    check_cuda(cudaMalloc((void**)&d_results, N_total * sizeof(SwordResult)),
               "cudaMalloc(d_results)");

    // Launch kernel
    int threads = 128;
    int blocks  = (N_total + threads - 1) / threads;

    sweep_swords_kernel<<<blocks, threads>>>(
        N_thick,
        N_mat,
        L_sword,
        width_sword,
        SWORD_STEEL,
        SWORD_TITANIUM,
        TARGET_BONE,
        BONE_THICKNESS,
        t_min,
        t_max,
        ratio_thickness_tip,
        d_results);

    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize()");

    check_cuda(cudaMemcpy(h_results, d_results,
                          N_total * sizeof(SwordResult),
                          cudaMemcpyDeviceToHost),
               "cudaMemcpy(h_results)");

    cudaFree(d_results);

    // Find best overall and per-material
    int   best_global_idx   = 0;
    float best_global_score = h_results[0].score;

    const int N_mat_loc = 2;
    float best_score_mat[N_mat_loc];
    int   best_idx_mat[N_mat_loc];

    for (int m = 0; m < N_mat_loc; ++m) {
        best_score_mat[m] = -1.0e30f;
        best_idx_mat[m]   = -1;
    }

    for (int i = 0; i < N_total; ++i) {
        const SwordResult& r = h_results[i];
        if (r.score > best_global_score) {
            best_global_score = r.score;
            best_global_idx   = i;
        }
        int m = r.material_id;
        if (m >= 0 && m < N_mat_loc) {
            if (r.score > best_score_mat[m]) {
                best_score_mat[m] = r.score;
                best_idx_mat[m]   = i;
            }
        }
    }

    std::printf("Idx  Mat        t(mm)  tip_r(mm)  mass(kg)   F_limit(N)  P_cr(N)   "
                "F_yield(N)  F_ult(N)   sigma_contact(MPa)  bone_ratio  score(1/kg)\n");
    std::printf("---- ---------- ------ ---------- --------- ---------- ---------- "
                "---------- ---------- -------------------- ---------- ----------\n");

    for (int i = 0; i < N_total; ++i) {
        const SwordResult& r = h_results[i];
        const char* mat_name = mat_names[r.material_id];

        std::printf("%3d  %-8s  %6.3f  %10.3f  %9.3f  %10.1f  %10.1f  %10.1f  %10.1f  %20.3f  %10.3f  %10.6g\n",
                    i,
                    mat_name,
                    r.thickness * 1000.0f,
                    r.tip_radius * 1000.0f,
                    r.mass,
                    r.F_limit,
                    r.P_cr,
                    r.F_yield,
                    r.F_ult,
                    r.sigma_contact * 1.0e-6f, // MPa
                    r.bone_ratio,
                    r.score);
    }

    std::printf("\nBEST DESIGNS (max damage-per-mass score):\n");

    // Per-material best
    for (int m = 0; m < N_mat_loc; ++m) {
        if (best_idx_mat[m] < 0) continue;
        const SwordResult& r = h_results[best_idx_mat[m]];
        const char* mat_name = mat_names[m];

        std::printf("  Material: %s\n", mat_name);
        std::printf("    index           = %d\n", best_idx_mat[m]);
        std::printf("    thickness       = %.3f mm\n", r.thickness * 1000.0f);
        std::printf("    tip_radius      = %.3f mm\n", r.tip_radius * 1000.0f);
        std::printf("    mass            = %.3f kg\n", r.mass);
        std::printf("    F_limit         = %.1f N\n",  r.F_limit);
        std::printf("    P_cr            = %.1f N\n",  r.P_cr);
        std::printf("    F_yield         = %.1f N\n",  r.F_yield);
        std::printf("    F_ult           = %.1f N\n",  r.F_ult);
        std::printf("    sigma_contact   = %.3f MPa\n", r.sigma_contact * 1.0e-6f);
        std::printf("    bone ratio      = %.3f (sigma_contact / sigma_y_bone)\n",
                    r.bone_ratio);
        std::printf("    score           = %.6g (bone_ratio / mass)\n\n",
                    r.score);
    }

    // Global best
    {
        const SwordResult& r = h_results[best_global_idx];
        const char* mat_name = mat_names[r.material_id];

        std::printf("GLOBAL BEST DESIGN:\n");
        std::printf("  material        = %s\n", mat_name);
        std::printf("  index           = %d\n", best_global_idx);
        std::printf("  thickness       = %.3f mm\n", r.thickness * 1000.0f);
        std::printf("  tip_radius      = %.3f mm\n", r.tip_radius * 1000.0f);
        std::printf("  mass            = %.3f kg\n", r.mass);
        std::printf("  F_limit         = %.1f N\n",  r.F_limit);
        std::printf("  P_cr            = %.1f N\n",  r.P_cr);
        std::printf("  F_yield         = %.1f N\n",  r.F_yield);
        std::printf("  F_ult           = %.1f N\n",  r.F_ult);
        std::printf("  sigma_contact   = %.3f MPa\n", r.sigma_contact * 1.0e-6f);
        std::printf("  bone ratio      = %.3f (sigma_contact / sigma_y_bone)\n",
                    r.bone_ratio);
        std::printf("  score           = %.6g (bone_ratio / mass)\n",
                    r.score);
    }

    std::free(h_results);

    check_cuda(cudaDeviceReset(), "cudaDeviceReset()");
    return 0;
}

