// beam_plasticity_cuda_gl.cu
//
// Cantilever beam with elastic-plastic behavior (bilinear hardening).
// CUDA CC 1.1 backend + immediate-mode OpenGL frontend.
//
// Physics:
//   Elastic region (|sigma| < sigma_y):
//     sigma = E * epsilon
//
//   Plastic region (|sigma| >= sigma_y):
//     sigma = sigma_y + E_t * (epsilon - epsilon_y)
//     where E_t = tangent modulus (hardening slope)
//
//   Unloading always follows elastic slope from current state.
//   Plastic strain epsilon_p accumulates and never decreases.
//
//   Effective stress: sigma = E * (epsilon - epsilon_p)
//   Yield check: if |sigma| > sigma_y + H * |epsilon_p|
//     where H = hardening modulus
//
// Key insight:
//   Load past yield, release, beam doesn't return to zero.
//   Permanent plastic deformation remains.
//   This is what happens when Siegfried takes a hit beyond design limits.
//
// Controls:
//   Left drag vertical: transverse load (bending)
//   Left drag horizontal: axial load (tension/compression)
//   1 / 2 / 3: select material
//   Up / Down arrows: change beam height
//   R: reset (clears plastic strain!)
//   Q / ESC: quit
//
// Build:
//   nvcc -arch=sm_11 -c beam_plasticity_cuda_gl.cu -o beam_plasticity_cuda_gl.o
//   g++ beam_plasticity_cuda_gl.o -o beam_plasticity \
//       -L/usr/local/cuda/lib64 -lcudart -lGL -lGLU -lglut
//
// Dae / 2025

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <GL/gl.h>
#include <GL/glu.h>
#include <GL/glut.h>
#include <cuda_runtime.h>

// ---------------- Material properties ----------------

// Steel - ductile, hardens
static const float E_steel       = 200.0e9f;
static const float yield_steel   = 250.0e6f;
static const float Et_steel      = 2.0e9f;      // E/100, typical hardening
static const float nu_steel      = 0.30f;

// Aluminum 6061-T6 - less hardening
static const float E_aluminum    = 69.0e9f;
static const float yield_aluminum = 276.0e6f;
static const float Et_aluminum   = 0.69e9f;     // E/100
static const float nu_aluminum   = 0.33f;

// Cortical bone - minimal hardening, quasi-brittle
// "Plastic" region is really microcrack accumulation
static const float E_bone        = 17.0e9f;
static const float yield_bone    = 130.0e6f;    // tension yield (lower)
static const float Et_bone       = 0.5e9f;      // very low - microdamage
static const float nu_bone       = 0.30f;

static const char* mat_names[3] = { "Steel", "Aluminum 6061", "Cortical Bone" };

// ---------------- Beam geometry ----------------

static const float g_beam_length = 0.3f;
static const float g_beam_width  = 0.01f;
static float g_beam_height = 0.012f;            // thinner to yield easier

static const float g_height_min  = 0.006f;
static const float g_height_max  = 0.025f;
static const float g_height_step = 0.001f;

static const float g_kappa = 5.0f / 6.0f;

// ---------------- Discretization ----------------

static const int N_NODES = 64;
static const int N_FIBERS = 2;  // top and bottom fiber tracking

// ---------------- Device state ----------------

__device__ float d_P;               // transverse load
__device__ float d_N;               // axial load
__device__ float d_E;
__device__ float d_Et;              // tangent modulus (hardening)
__device__ float d_G;
__device__ float d_yield;
__device__ float d_length;
__device__ float d_I;
__device__ float d_A;
__device__ float d_c;
__device__ float d_kappa;

// Per-node state - elastic
__device__ float d_w[N_NODES];
__device__ float d_u[N_NODES];
__device__ float d_M[N_NODES];

// Per-node plasticity state (top and bottom fibers)
__device__ float d_eps_total_top[N_NODES];      // total strain
__device__ float d_eps_total_bot[N_NODES];
__device__ float d_eps_plastic_top[N_NODES];    // accumulated plastic strain
__device__ float d_eps_plastic_bot[N_NODES];
__device__ float d_sigma_top[N_NODES];          // current stress
__device__ float d_sigma_bot[N_NODES];
__device__ int   d_yielding_top[N_NODES];       // currently yielding?
__device__ int   d_yielding_bot[N_NODES];

// Scalars
__device__ float d_w_tip;
__device__ float d_w_permanent;         // permanent deflection at tip
__device__ float d_max_plastic_strain;  // max |eps_p| anywhere
__device__ int   d_any_yielding;        // any fiber currently yielding?
__device__ int   d_any_plasticity;      // any accumulated plastic strain?

// Host copies
static int   g_material = 0;
static float g_P = 0.0f;
static float g_N = 0.0f;
static float g_w_tip = 0.0f;
static float g_w_permanent = 0.0f;
static float g_max_plastic_strain = 0.0f;
static int   g_any_yielding = 0;
static int   g_any_plasticity = 0;
static float g_I = 0.0f;
static float g_A = 0.0f;

static float g_w_host[N_NODES];
static float g_sigma_top_host[N_NODES];
static float g_sigma_bot_host[N_NODES];
static float g_eps_plastic_top_host[N_NODES];
static float g_eps_plastic_bot_host[N_NODES];
static int   g_yielding_top_host[N_NODES];
static int   g_yielding_bot_host[N_NODES];

static const float g_P_max = 300.0f;    // lower max to make yielding easier to reach
static const float g_N_max = 15000.0f;

// Window
static int g_win_w = 1200;
static int g_win_h = 750;

// Mouse
static bool g_left_down = false;
static int  g_mouse_x = 0;
static int  g_mouse_y = 0;

// Previous load state (for detecting unloading)
static float g_P_prev = 0.0f;
static float g_N_prev = 0.0f;

// ---------------- CUDA kernels ----------------

__global__ void compute_elastic_response(int n_nodes)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_nodes) return;
    
    float P = d_P;
    float N = d_N;
    float L = d_length;
    float E = d_E;
    float G = d_G;
    float I = d_I;
    float A = d_A;
    float c = d_c;
    float kappa = d_kappa;
    
    float x = (float)idx / (float)(n_nodes - 1) * L;
    
    // Timoshenko deflection
    float EI = E * I;
    float kGA = kappa * G * A;
    float w_bend = (P * x * x / (6.0f * EI)) * (3.0f * L - x);
    float w_shear = (P * x) / kGA;
    float w = w_bend + w_shear;
    
    // Axial displacement
    float EA = E * A;
    float u = N * x / EA;
    
    // Bending moment
    float M = P * (L - x);
    
    d_w[idx] = w;
    d_u[idx] = u;
    d_M[idx] = M;
    
    // Compute elastic strain at top and bottom fibers
    // epsilon = N/(EA) + M*y/EI = N/(EA) +/- M*c/(EI)
    float eps_axial = N / (E * A);
    float eps_bend = M * c / (E * I);
    
    d_eps_total_top[idx] = eps_axial + eps_bend;   // y = +c
    d_eps_total_bot[idx] = eps_axial - eps_bend;   // y = -c
}

__global__ void update_plasticity(int n_nodes)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_nodes) return;
    
    float E = d_E;
    float Et = d_Et;
    float Y = d_yield;
    
    // Hardening modulus (for isotropic hardening)
    // H = E * Et / (E - Et)
    float H = E * Et / (E - Et);
    
    // Process top fiber
    {
        float eps_total = d_eps_total_top[idx];
        float eps_p = d_eps_plastic_top[idx];
        
        // Trial stress (elastic predictor)
        float sigma_trial = E * (eps_total - eps_p);
        
        // Current yield stress (with hardening)
        float sigma_y_current = Y + H * fabsf(eps_p);
        
        // Check yield
        if (fabsf(sigma_trial) > sigma_y_current) {
            // Yielding - plastic corrector
            float sign_sigma = (sigma_trial >= 0.0f) ? 1.0f : -1.0f;
            
            // Plastic strain increment
            float delta_eps_p = (fabsf(sigma_trial) - sigma_y_current) / (E + H);
            eps_p += sign_sigma * delta_eps_p;
            
            // Update stress to be on yield surface
            float sigma = sign_sigma * (Y + H * fabsf(eps_p));
            
            d_eps_plastic_top[idx] = eps_p;
            d_sigma_top[idx] = sigma;
            d_yielding_top[idx] = 1;
        } else {
            // Elastic
            d_sigma_top[idx] = sigma_trial;
            d_yielding_top[idx] = 0;
        }
    }
    
    // Process bottom fiber
    {
        float eps_total = d_eps_total_bot[idx];
        float eps_p = d_eps_plastic_bot[idx];
        
        float sigma_trial = E * (eps_total - eps_p);
        float sigma_y_current = Y + H * fabsf(eps_p);
        
        if (fabsf(sigma_trial) > sigma_y_current) {
            float sign_sigma = (sigma_trial >= 0.0f) ? 1.0f : -1.0f;
            float delta_eps_p = (fabsf(sigma_trial) - sigma_y_current) / (E + H);
            eps_p += sign_sigma * delta_eps_p;
            float sigma = sign_sigma * (Y + H * fabsf(eps_p));
            
            d_eps_plastic_bot[idx] = eps_p;
            d_sigma_bot[idx] = sigma;
            d_yielding_bot[idx] = 1;
        } else {
            d_sigma_bot[idx] = sigma_trial;
            d_yielding_bot[idx] = 0;
        }
    }
}

__global__ void compute_permanent_deflection(int n_nodes)
{
    // Single thread computes scalars
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    
    float E = d_E;
    float I = d_I;
    float L = d_length;
    float c = d_c;
    
    // Estimate permanent deflection from plastic strain distribution
    // This is approximate - full solution needs integration
    // Use curvature from plastic strain: kappa_p = (eps_p_bot - eps_p_top) / h
    // Deflection from curvature: w'' = -kappa
    
    float w_perm = 0.0f;
    float max_eps_p = 0.0f;
    int any_yielding = 0;
    int any_plastic = 0;
    
    for (int i = 0; i < n_nodes; i++) {
        float eps_p_top = d_eps_plastic_top[i];
        float eps_p_bot = d_eps_plastic_bot[i];
        
        // Track max plastic strain
        if (fabsf(eps_p_top) > max_eps_p) max_eps_p = fabsf(eps_p_top);
        if (fabsf(eps_p_bot) > max_eps_p) max_eps_p = fabsf(eps_p_bot);
        
        if (fabsf(eps_p_top) > 1.0e-10f || fabsf(eps_p_bot) > 1.0e-10f) {
            any_plastic = 1;
        }
        
        if (d_yielding_top[i] || d_yielding_bot[i]) {
            any_yielding = 1;
        }
        
        // Plastic curvature contribution
        float kappa_p = (eps_p_bot - eps_p_top) / (2.0f * c);
        float x = (float)i / (float)(n_nodes - 1) * L;
        
        // Approximate integration for tip deflection
        // w_tip += kappa_p * x * dx (double integration approximation)
        float dx = L / (float)(n_nodes - 1);
        w_perm += kappa_p * (L - x) * x * dx / L;
    }
    
    d_w_tip = d_w[n_nodes - 1] + w_perm;
    d_w_permanent = w_perm;
    d_max_plastic_strain = max_eps_p;
    d_any_yielding = any_yielding;
    d_any_plasticity = any_plastic;
}

__global__ void reset_plasticity(int n_nodes)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_nodes) return;
    
    d_eps_plastic_top[idx] = 0.0f;
    d_eps_plastic_bot[idx] = 0.0f;
    d_sigma_top[idx] = 0.0f;
    d_sigma_bot[idx] = 0.0f;
    d_yielding_top[idx] = 0;
    d_yielding_bot[idx] = 0;
}

// ---------------- CUDA state management ----------------

static void compute_section_properties()
{
    float b = g_beam_width;
    float h = g_beam_height;
    
    g_I = (b * h * h * h) / 12.0f;
    g_A = b * h;
    float c = h / 2.0f;
    
    cudaMemcpyToSymbol(d_I, &g_I, sizeof(float));
    cudaMemcpyToSymbol(d_A, &g_A, sizeof(float));
    cudaMemcpyToSymbol(d_c, &c, sizeof(float));
    
    float kappa = g_kappa;
    cudaMemcpyToSymbol(d_kappa, &kappa, sizeof(float));
}

static void update_material_properties()
{
    float E, Et, nu, Y;
    
    switch (g_material) {
        case 0: E = E_steel; Et = Et_steel; nu = nu_steel; Y = yield_steel; break;
        case 1: E = E_aluminum; Et = Et_aluminum; nu = nu_aluminum; Y = yield_aluminum; break;
        case 2: E = E_bone; Et = Et_bone; nu = nu_bone; Y = yield_bone; break;
        default: E = E_steel; Et = Et_steel; nu = nu_steel; Y = yield_steel;
    }
    
    float G = E / (2.0f * (1.0f + nu));
    
    cudaMemcpyToSymbol(d_E, &E, sizeof(float));
    cudaMemcpyToSymbol(d_Et, &Et, sizeof(float));
    cudaMemcpyToSymbol(d_G, &G, sizeof(float));
    cudaMemcpyToSymbol(d_yield, &Y, sizeof(float));
}

static void init_cuda_state()
{
    g_P = 0.0f;
    g_N = 0.0f;
    g_P_prev = 0.0f;
    g_N_prev = 0.0f;
    g_w_tip = 0.0f;
    g_w_permanent = 0.0f;
    g_max_plastic_strain = 0.0f;
    g_any_yielding = 0;
    g_any_plasticity = 0;
    
    float L = g_beam_length;
    cudaMemcpyToSymbol(d_length, &L, sizeof(float));
    
    float zero = 0.0f;
    cudaMemcpyToSymbol(d_P, &zero, sizeof(float));
    cudaMemcpyToSymbol(d_N, &zero, sizeof(float));
    
    compute_section_properties();
    update_material_properties();
    
    // Reset plastic strains
    int threads = 64;
    int blocks = (N_NODES + threads - 1) / threads;
    reset_plasticity<<<blocks, threads>>>(N_NODES);
    cudaDeviceSynchronize();
}

static void clear_plasticity_only()
{
    // Reset plastic strains without changing loads
    int threads = 64;
    int blocks = (N_NODES + threads - 1) / threads;
    reset_plasticity<<<blocks, threads>>>(N_NODES);
    cudaDeviceSynchronize();
    
    g_w_permanent = 0.0f;
    g_max_plastic_strain = 0.0f;
    g_any_plasticity = 0;
}

static void step_simulation()
{
    cudaMemcpyToSymbol(d_P, &g_P, sizeof(float));
    cudaMemcpyToSymbol(d_N, &g_N, sizeof(float));
    
    int threads = 64;
    int blocks = (N_NODES + threads - 1) / threads;
    
    // Step 1: Compute elastic response
    compute_elastic_response<<<blocks, threads>>>(N_NODES);
    cudaDeviceSynchronize();
    
    // Step 2: Update plasticity at each fiber
    update_plasticity<<<blocks, threads>>>(N_NODES);
    cudaDeviceSynchronize();
    
    // Step 3: Compute permanent deflection and scalars
    compute_permanent_deflection<<<1, 1>>>(N_NODES);
    cudaDeviceSynchronize();
    
    // Read back
    cudaMemcpyFromSymbol(g_w_host, d_w, N_NODES * sizeof(float));
    cudaMemcpyFromSymbol(g_sigma_top_host, d_sigma_top, N_NODES * sizeof(float));
    cudaMemcpyFromSymbol(g_sigma_bot_host, d_sigma_bot, N_NODES * sizeof(float));
    cudaMemcpyFromSymbol(g_eps_plastic_top_host, d_eps_plastic_top, N_NODES * sizeof(float));
    cudaMemcpyFromSymbol(g_eps_plastic_bot_host, d_eps_plastic_bot, N_NODES * sizeof(float));
    cudaMemcpyFromSymbol(g_yielding_top_host, d_yielding_top, N_NODES * sizeof(int));
    cudaMemcpyFromSymbol(g_yielding_bot_host, d_yielding_bot, N_NODES * sizeof(int));
    
    cudaMemcpyFromSymbol(&g_w_tip, d_w_tip, sizeof(float));
    cudaMemcpyFromSymbol(&g_w_permanent, d_w_permanent, sizeof(float));
    cudaMemcpyFromSymbol(&g_max_plastic_strain, d_max_plastic_strain, sizeof(float));
    cudaMemcpyFromSymbol(&g_any_yielding, d_any_yielding, sizeof(int));
    cudaMemcpyFromSymbol(&g_any_plasticity, d_any_plasticity, sizeof(int));
    
    g_P_prev = g_P;
    g_N_prev = g_N;
}

// ---------------- OpenGL rendering ----------------

static void get_stress_color(float sigma, float yield, int yielding, float col[3])
{
    float ratio = fabsf(sigma) / yield;
    
    if (yielding) {
        // Currently yielding - bright magenta/white flash
        col[0] = 1.0f;
        col[1] = 0.3f + 0.7f * sinf((float)glutGet(GLUT_ELAPSED_TIME) * 0.01f) * 0.5f + 0.5f;
        col[2] = 0.8f;
    } else if (sigma >= 0) {
        // Tension - blue tones
        if (ratio < 0.7f) {
            col[0] = 0.2f;
            col[1] = 0.3f + 0.5f * ratio;
            col[2] = 0.5f + 0.5f * ratio;
        } else {
            col[0] = 0.2f + 0.6f * (ratio - 0.7f) / 0.3f;
            col[1] = 0.65f;
            col[2] = 1.0f;
        }
    } else {
        // Compression - orange/red tones
        if (ratio < 0.7f) {
            col[0] = 0.5f + 0.5f * ratio;
            col[1] = 0.3f + 0.3f * ratio;
            col[2] = 0.2f;
        } else {
            col[0] = 1.0f;
            col[1] = 0.6f - 0.4f * (ratio - 0.7f) / 0.3f;
            col[2] = 0.2f;
        }
    }
}

static void draw_beam()
{
    float x_fixed = -0.55f;
    float beam_screen_len = 1.0f;
    float beam_screen_height = 0.05f * (g_beam_height / 0.012f);
    if (beam_screen_height > 0.15f) beam_screen_height = 0.15f;
    if (beam_screen_height < 0.025f) beam_screen_height = 0.025f;
    
    float deform_scale = 40.0f;
    
    float yield;
    switch (g_material) {
        case 0: yield = yield_steel; break;
        case 1: yield = yield_aluminum; break;
        case 2: yield = yield_bone; break;
        default: yield = yield_steel;
    }
    
    // Wall
    glColor3f(0.4f, 0.4f, 0.4f);
    glBegin(GL_QUADS);
        glVertex2f(x_fixed - 0.05f, -0.3f);
        glVertex2f(x_fixed, -0.3f);
        glVertex2f(x_fixed, 0.3f);
        glVertex2f(x_fixed - 0.05f, 0.3f);
    glEnd();
    
    glColor3f(0.3f, 0.3f, 0.3f);
    glBegin(GL_LINES);
    for (float yy = -0.27f; yy < 0.27f; yy += 0.04f) {
        glVertex2f(x_fixed - 0.05f, yy);
        glVertex2f(x_fixed, yy + 0.04f);
    }
    glEnd();
    
    // Undeformed position (dashed)
    glColor3f(0.3f, 0.3f, 0.35f);
    glEnable(GL_LINE_STIPPLE);
    glLineStipple(2, 0x00FF);
    glBegin(GL_LINES);
        glVertex2f(x_fixed, 0.0f);
        glVertex2f(x_fixed + beam_screen_len, 0.0f);
    glEnd();
    glDisable(GL_LINE_STIPPLE);
    
    // Permanent deformation indicator (if any)
    if (g_any_plasticity && fabsf(g_P) < 1.0f && fabsf(g_N) < 10.0f) {
        // Show permanent set when unloaded
        glColor3f(0.6f, 0.3f, 0.3f);
        glLineWidth(2.0f);
        glBegin(GL_LINE_STRIP);
        for (int i = 0; i < N_NODES; i++) {
            float dx = beam_screen_len / (float)(N_NODES - 1);
            float x = x_fixed + i * dx;
            // Approximate permanent deflection from plastic strain
            float eps_p_top = g_eps_plastic_top_host[i];
            float eps_p_bot = g_eps_plastic_bot_host[i];
            float kappa_p = (eps_p_bot - eps_p_top) / g_beam_height;
            float w_p = kappa_p * g_beam_length * 0.3f;  // approximate
            w_p *= deform_scale * 2.0f;
            if (w_p > 0.25f) w_p = 0.25f;
            if (w_p < -0.25f) w_p = -0.25f;
            glVertex2f(x, w_p);
        }
        glEnd();
    }
    
    float dx = beam_screen_len / (float)(N_NODES - 1);
    
    // Draw beam with stress gradient
    for (int i = 0; i < N_NODES - 1; i++) {
        float x0 = x_fixed + i * dx;
        float x1 = x_fixed + (i + 1) * dx;
        
        float w0 = g_w_host[i] * deform_scale;
        float w1 = g_w_host[i + 1] * deform_scale;
        
        // Add permanent deformation
        float eps_p_top_0 = g_eps_plastic_top_host[i];
        float eps_p_bot_0 = g_eps_plastic_bot_host[i];
        float eps_p_top_1 = g_eps_plastic_top_host[i + 1];
        float eps_p_bot_1 = g_eps_plastic_bot_host[i + 1];
        
        float kappa_p_0 = (eps_p_bot_0 - eps_p_top_0) / g_beam_height;
        float kappa_p_1 = (eps_p_bot_1 - eps_p_top_1) / g_beam_height;
        
        w0 += kappa_p_0 * g_beam_length * deform_scale * 0.5f;
        w1 += kappa_p_1 * g_beam_length * deform_scale * 0.5f;
        
        if (w0 > 0.3f) w0 = 0.3f;
        if (w0 < -0.3f) w0 = -0.3f;
        if (w1 > 0.3f) w1 = 0.3f;
        if (w1 < -0.3f) w1 = -0.3f;
        
        float col_top[3], col_bot[3];
        get_stress_color(g_sigma_top_host[i], yield, g_yielding_top_host[i], col_top);
        get_stress_color(g_sigma_bot_host[i], yield, g_yielding_bot_host[i], col_bot);
        
        glBegin(GL_QUADS);
            glColor3f(col_bot[0], col_bot[1], col_bot[2]);
            glVertex2f(x0, -beam_screen_height + w0);
            glVertex2f(x1, -beam_screen_height + w1);
            glColor3f(col_top[0], col_top[1], col_top[2]);
            glVertex2f(x1, beam_screen_height + w1);
            glVertex2f(x0, beam_screen_height + w0);
        glEnd();
    }
    
    // Outline
    glColor3f(0.15f, 0.15f, 0.15f);
    glLineWidth(2.0f);
    glBegin(GL_LINE_STRIP);
    for (int i = 0; i < N_NODES; i++) {
        float x = x_fixed + i * dx;
        float w = g_w_host[i] * deform_scale;
        float eps_p_top = g_eps_plastic_top_host[i];
        float eps_p_bot = g_eps_plastic_bot_host[i];
        float kappa_p = (eps_p_bot - eps_p_top) / g_beam_height;
        w += kappa_p * g_beam_length * deform_scale * 0.5f;
        if (w > 0.3f) w = 0.3f;
        if (w < -0.3f) w = -0.3f;
        glVertex2f(x, beam_screen_height + w);
    }
    glEnd();
    glBegin(GL_LINE_STRIP);
    for (int i = 0; i < N_NODES; i++) {
        float x = x_fixed + i * dx;
        float w = g_w_host[i] * deform_scale;
        float eps_p_top = g_eps_plastic_top_host[i];
        float eps_p_bot = g_eps_plastic_bot_host[i];
        float kappa_p = (eps_p_bot - eps_p_top) / g_beam_height;
        w += kappa_p * g_beam_length * deform_scale * 0.5f;
        if (w > 0.3f) w = 0.3f;
        if (w < -0.3f) w = -0.3f;
        glVertex2f(x, -beam_screen_height + w);
    }
    glEnd();
    
    // Force arrows
    float tip_x = x_fixed + beam_screen_len;
    float tip_w = g_w_host[N_NODES - 1] * deform_scale;
    {
        float eps_p_top = g_eps_plastic_top_host[N_NODES - 1];
        float eps_p_bot = g_eps_plastic_bot_host[N_NODES - 1];
        float kappa_p = (eps_p_bot - eps_p_top) / g_beam_height;
        tip_w += kappa_p * g_beam_length * deform_scale * 0.5f;
    }
    if (tip_w > 0.3f) tip_w = 0.3f;
    if (tip_w < -0.3f) tip_w = -0.3f;
    
    // Transverse
    if (fabsf(g_P) > 1.0f) {
        float arrow_len = 0.1f * (g_P / g_P_max);
        if (g_P > 0) glColor3f(1.0f, 0.4f, 0.2f);
        else glColor3f(0.2f, 0.6f, 1.0f);
        
        glLineWidth(3.0f);
        glBegin(GL_LINES);
            glVertex2f(tip_x, tip_w + (g_P > 0 ? 0.18f : -0.18f));
            glVertex2f(tip_x, tip_w + (g_P > 0 ? 0.18f - arrow_len : -0.18f - arrow_len));
        glEnd();
    }
    
    // Axial
    if (fabsf(g_N) > 10.0f) {
        float arrow_len = 0.08f * (g_N / g_N_max);
        if (g_N > 0) glColor3f(0.3f, 0.7f, 1.0f);
        else glColor3f(1.0f, 0.5f, 0.2f);
        
        glLineWidth(3.0f);
        if (g_N > 0) {
            glBegin(GL_LINES);
                glVertex2f(tip_x + 0.02f, tip_w);
                glVertex2f(tip_x + 0.02f + arrow_len, tip_w);
            glEnd();
        } else {
            glBegin(GL_LINES);
                glVertex2f(tip_x + 0.1f + arrow_len, tip_w);
                glVertex2f(tip_x + 0.1f, tip_w);
            glEnd();
        }
    }
}

static void draw_plastic_strain_bar()
{
    // Show accumulated plastic strain
    float bar_x = -0.55f;
    float bar_y = -0.55f;
    float bar_w = 0.9f;
    float bar_h = 0.025f;
    
    // Background
    glColor3f(0.12f, 0.12f, 0.15f);
    glBegin(GL_QUADS);
        glVertex2f(bar_x, bar_y - bar_h);
        glVertex2f(bar_x + bar_w, bar_y - bar_h);
        glVertex2f(bar_x + bar_w, bar_y + bar_h);
        glVertex2f(bar_x, bar_y + bar_h);
    glEnd();
    
    // Plastic strain distribution along beam
    float dx = bar_w / (float)(N_NODES - 1);
    float eps_scale = bar_h * 0.8f / 0.01f;  // 1% strain = full bar
    
    // Top fiber plastic strain (above center)
    glColor3f(0.8f, 0.4f, 0.8f);
    glBegin(GL_LINE_STRIP);
    for (int i = 0; i < N_NODES; i++) {
        float x = bar_x + i * dx;
        float eps_p = fabsf(g_eps_plastic_top_host[i]) * eps_scale;
        if (eps_p > bar_h * 0.9f) eps_p = bar_h * 0.9f;
        glVertex2f(x, bar_y + eps_p);
    }
    glEnd();
    
    // Bottom fiber plastic strain (below center)
    glColor3f(0.8f, 0.6f, 0.3f);
    glBegin(GL_LINE_STRIP);
    for (int i = 0; i < N_NODES; i++) {
        float x = bar_x + i * dx;
        float eps_p = fabsf(g_eps_plastic_bot_host[i]) * eps_scale;
        if (eps_p > bar_h * 0.9f) eps_p = bar_h * 0.9f;
        glVertex2f(x, bar_y - eps_p);
    }
    glEnd();
    
    // Center line
    glColor3f(0.4f, 0.4f, 0.4f);
    glBegin(GL_LINES);
        glVertex2f(bar_x, bar_y);
        glVertex2f(bar_x + bar_w, bar_y);
    glEnd();
    
    // Labels
    glColor3f(0.6f, 0.6f, 0.6f);
    glRasterPos2f(bar_x + bar_w + 0.02f, bar_y + bar_h * 0.5f);
    const char* tl = "eps_p top";
    for (const char* c = tl; *c; ++c)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
    
    glRasterPos2f(bar_x + bar_w + 0.02f, bar_y - bar_h * 0.5f);
    const char* bl = "eps_p bot";
    for (const char* c = bl; *c; ++c)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
    
    glRasterPos2f(bar_x, bar_y + bar_h + 0.02f);
    const char* title = "Plastic strain distribution";
    for (const char* c = title; *c; ++c)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
}

static void draw_stress_strain_curve()
{
    // Small stress-strain diagram showing current state
    float cx = 0.72f;
    float cy = 0.0f;
    float w = 0.18f;
    float h = 0.25f;
    
    float E, Et, Y;
    switch (g_material) {
        case 0: E = E_steel; Et = Et_steel; Y = yield_steel; break;
        case 1: E = E_aluminum; Et = Et_aluminum; Y = yield_aluminum; break;
        case 2: E = E_bone; Et = Et_bone; Y = yield_bone; break;
        default: E = E_steel; Et = Et_steel; Y = yield_steel;
    }
    
    // Background
    glColor3f(0.1f, 0.1f, 0.12f);
    glBegin(GL_QUADS);
        glVertex2f(cx - w, cy - h);
        glVertex2f(cx + w, cy - h);
        glVertex2f(cx + w, cy + h);
        glVertex2f(cx - w, cy + h);
    glEnd();
    
    // Axes
    glColor3f(0.5f, 0.5f, 0.5f);
    glBegin(GL_LINES);
        glVertex2f(cx - w + 0.02f, cy);
        glVertex2f(cx + w - 0.02f, cy);
        glVertex2f(cx, cy - h + 0.02f);
        glVertex2f(cx, cy + h - 0.02f);
    glEnd();
    
    // Bilinear curve
    float eps_y = Y / E;
    float eps_scale = w * 0.8f / (eps_y * 3.0f);
    float sig_scale = h * 0.8f / (Y * 1.5f);
    
    glColor3f(0.4f, 0.7f, 0.4f);
    glLineWidth(2.0f);
    glBegin(GL_LINE_STRIP);
        // Compression side
        float eps_max = eps_y * 2.5f;
        glVertex2f(cx - eps_max * eps_scale, cy - (Y + Et * (eps_max - eps_y)) * sig_scale);
        glVertex2f(cx - eps_y * eps_scale, cy - Y * sig_scale);
        // Elastic region
        glVertex2f(cx, cy);
        // Tension side
        glVertex2f(cx + eps_y * eps_scale, cy + Y * sig_scale);
        glVertex2f(cx + eps_max * eps_scale, cy + (Y + Et * (eps_max - eps_y)) * sig_scale);
    glEnd();
    
    // Current state - root fiber with max stress
    float max_sigma = 0.0f;
    float max_eps = 0.0f;
    float max_eps_p = 0.0f;
    for (int i = 0; i < 5; i++) {  // check near root
        if (fabsf(g_sigma_top_host[i]) > fabsf(max_sigma)) {
            max_sigma = g_sigma_top_host[i];
            max_eps_p = g_eps_plastic_top_host[i];
            max_eps = max_sigma / E + max_eps_p;
        }
        if (fabsf(g_sigma_bot_host[i]) > fabsf(max_sigma)) {
            max_sigma = g_sigma_bot_host[i];
            max_eps_p = g_eps_plastic_bot_host[i];
            max_eps = max_sigma / E + max_eps_p;
        }
    }
    
    float px = cx + max_eps * eps_scale;
    float py = cy + max_sigma * sig_scale;
    
    // Clamp
    if (px > cx + w - 0.03f) px = cx + w - 0.03f;
    if (px < cx - w + 0.03f) px = cx - w + 0.03f;
    if (py > cy + h - 0.03f) py = cy + h - 0.03f;
    if (py < cy - h + 0.03f) py = cy - h + 0.03f;
    
    // Current point
    if (g_any_yielding) {
        glColor3f(1.0f, 0.3f, 0.5f);
    } else {
        glColor3f(1.0f, 1.0f, 0.3f);
    }
    glPointSize(8.0f);
    glBegin(GL_POINTS);
        glVertex2f(px, py);
    glEnd();
    
    // Unloading path if plastic strain exists
    if (fabsf(max_eps_p) > 1.0e-9f) {
        glColor3f(0.5f, 0.5f, 0.8f);
        glEnable(GL_LINE_STIPPLE);
        glLineStipple(1, 0x00FF);
        glBegin(GL_LINES);
            glVertex2f(px, py);
            glVertex2f(cx + max_eps_p * eps_scale, cy);  // unload to plastic strain
        glEnd();
        glDisable(GL_LINE_STIPPLE);
    }
    
    // Labels
    glColor3f(0.6f, 0.6f, 0.6f);
    glRasterPos2f(cx + w - 0.03f, cy + 0.02f);
    glutBitmapCharacter(GLUT_BITMAP_8_BY_13, 'e');
    glRasterPos2f(cx + 0.02f, cy + h - 0.03f);
    glutBitmapCharacter(GLUT_BITMAP_8_BY_13, 's');
    
    glRasterPos2f(cx - w + 0.01f, cy + h + 0.02f);
    const char* title = "sigma-epsilon";
    for (const char* c = title; *c; ++c)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
}

static void draw_info()
{
    char buf[128];
    float x = -0.98f;
    float y = 0.92f;
    float dy = -0.045f;
    
    // Title
    glColor3f(0.9f, 0.4f, 0.6f);
    glRasterPos2f(x, y); y += dy;
    const char* title = "PLASTICITY";
    for (const char* c = title; *c; ++c)
        glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    // Material
    glColor3f(0.8f, 0.8f, 0.5f);
    sprintf(buf, "%s", mat_names[g_material]);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    float E, Et, Y;
    switch (g_material) {
        case 0: E = E_steel; Et = Et_steel; Y = yield_steel; break;
        case 1: E = E_aluminum; Et = Et_aluminum; Y = yield_aluminum; break;
        case 2: E = E_bone; Et = Et_bone; Y = yield_bone; break;
        default: E = E_steel; Et = Et_steel; Y = yield_steel;
    }
    
    glColor3f(0.5f, 0.5f, 0.5f);
    sprintf(buf, "E=%.0f GPa, Et=%.1f GPa", E/1.0e9f, Et/1.0e9f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    sprintf(buf, "Yield: %.0f MPa", Y/1.0e6f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    y += dy * 0.3f;
    
    // Section
    glColor3f(0.6f, 0.6f, 0.6f);
    sprintf(buf, "Section: %.0f x %.0f mm", 
            g_beam_width * 1000.0f, g_beam_height * 1000.0f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    y += dy * 0.3f;
    
    // Loads
    glColor3f(0.7f, 0.7f, 0.7f);
    sprintf(buf, "P = %.0f N, N = %.0f N", g_P, g_N);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    y += dy * 0.3f;
    
    // Deflection
    sprintf(buf, "Tip deflection: %.2f mm", g_w_tip * 1000.0f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    if (g_any_plasticity) {
        glColor3f(0.9f, 0.5f, 0.5f);
        sprintf(buf, "Permanent set: %.3f mm", g_w_permanent * 1000.0f);
        glRasterPos2f(x, y); y += dy;
        for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    }
    
    y += dy * 0.3f;
    
    // Plastic strain
    glColor3f(0.7f, 0.7f, 0.7f);
    sprintf(buf, "Max plastic strain: %.3f %%", g_max_plastic_strain * 100.0f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    // Status
    if (g_any_yielding) {
        glColor3f(1.0f, 0.3f, 0.5f);
        glRasterPos2f(x, y); y += dy;
        const char* ys = "*** YIELDING ***";
        for (const char* c = ys; *c; ++c)
            glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    } else if (g_any_plasticity) {
        glColor3f(0.9f, 0.7f, 0.4f);
        glRasterPos2f(x, y); y += dy;
        const char* ps = "Plastic damage accumulated";
        for (const char* c = ps; *c; ++c)
            glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    }
    
    // Controls
    glColor3f(0.5f, 0.5f, 0.5f);
    glRasterPos2f(-0.98f, -0.88f);
    const char* h1 = "Drag: up/down=bending, left/right=axial";
    for (const char* c = h1; *c; ++c)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
    
    glRasterPos2f(-0.98f, -0.93f);
    const char* h2 = "1/2/3: material | Up/Down: height | R: RESET (clears plastic strain!)";
    for (const char* c = h2; *c; ++c)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
}

static void display_func()
{
    glClear(GL_COLOR_BUFFER_BIT);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    
    draw_beam();
    draw_plastic_strain_bar();
    draw_stress_strain_curve();
    draw_info();
    
    glutSwapBuffers();
}

// ---------------- GLUT callbacks ----------------

static void reshape_func(int w, int h)
{
    g_win_w = w;
    g_win_h = h;
    glViewport(0, 0, w, h);
    
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    float aspect = (float)w / (float)h;
    if (aspect > 1.0f) {
        gluOrtho2D(-1.0f * aspect, 1.0f * aspect, -1.0f, 1.0f);
    } else {
        gluOrtho2D(-1.0f, 1.0f, -1.0f / aspect, 1.0f / aspect);
    }
    glMatrixMode(GL_MODELVIEW);
}

static void mouse_func(int button, int state, int x, int y)
{
    g_mouse_x = x;
    g_mouse_y = y;
    
    if (button == GLUT_LEFT_BUTTON) {
        g_left_down = (state == GLUT_DOWN);
        if (!g_left_down) {
            g_P = 0.0f;
            g_N = 0.0f;
        }
    }
}

static void motion_func(int x, int y)
{
    if (g_left_down) {
        float ndc_y = 1.0f - 2.0f * (float)y / (float)g_win_h;
        g_P = -ndc_y * g_P_max;
        
        float ndc_x = 2.0f * (float)x / (float)g_win_w - 1.0f;
        g_N = ndc_x * g_N_max;
    }
    
    g_mouse_x = x;
    g_mouse_y = y;
}

static void keyboard_func(unsigned char key, int x, int y)
{
    (void)x; (void)y;
    
    if (key == 27 || key == 'q' || key == 'Q') {
        cudaDeviceReset();
        std::exit(0);
    }
    
    if (key == 'r' || key == 'R') {
        // Full reset - clears plastic strain
        g_P = 0.0f;
        g_N = 0.0f;
        g_beam_height = 0.012f;
        init_cuda_state();
        printf("RESET: Plastic strain cleared.\n");
    }
    
    if (key == '1') { g_material = 0; update_material_properties(); clear_plasticity_only(); }
    if (key == '2') { g_material = 1; update_material_properties(); clear_plasticity_only(); }
    if (key == '3') { g_material = 2; update_material_properties(); clear_plasticity_only(); }
}

static void special_func(int key, int x, int y)
{
    (void)x; (void)y;
    
    if (key == GLUT_KEY_UP) {
        g_beam_height += g_height_step;
        if (g_beam_height > g_height_max) g_beam_height = g_height_max;
        compute_section_properties();
        clear_plasticity_only();  // geometry change invalidates plastic state
    }
    if (key == GLUT_KEY_DOWN) {
        g_beam_height -= g_height_step;
        if (g_beam_height < g_height_min) g_beam_height = g_height_min;
        compute_section_properties();
        clear_plasticity_only();
    }
}

static void idle_func()
{
    step_simulation();
    glutPostRedisplay();
}

// ---------------- main ----------------

int main(int argc, char** argv)
{
    printf("Beam Plasticity Simulator\n");
    printf("  CUDA CC 1.1 backend + OpenGL frontend\n");
    printf("  Bilinear hardening model\n");
    printf("\n");
    printf("Key insight:\n");
    printf("  Load past yield -> permanent plastic deformation\n");
    printf("  Release load -> beam doesn't return to zero\n");
    printf("  Plastic strain accumulates, never decreases\n");
    printf("\n");
    printf("Materials:\n");
    printf("  1: Steel     (Et = E/100, ductile hardening)\n");
    printf("  2: Aluminum  (Et = E/100)\n");
    printf("  3: Bone      (Et very low - microcrack damage)\n");
    printf("\n");
    printf("Controls:\n");
    printf("  Left drag vertical: bending load\n");
    printf("  Left drag horizontal: axial load\n");
    printf("  1/2/3: material (clears plastic strain)\n");
    printf("  Up/Down: beam height (clears plastic strain)\n");
    printf("  R: RESET - clears all plastic strain!\n");
    printf("  Q/ESC: quit\n");
    printf("\n");
    printf("Try: Load past yield, release, observe permanent set.\n");
    printf("     Then reload - elastic until new yield point.\n");
    
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("Beam Plasticity - Bilinear Hardening");
    
    glClearColor(0.05f, 0.05f, 0.07f, 1.0f);
    
    init_cuda_state();
    
    glutDisplayFunc(display_func);
    glutReshapeFunc(reshape_func);
    glutKeyboardFunc(keyboard_func);
    glutSpecialFunc(special_func);
    glutMouseFunc(mouse_func);
    glutMotionFunc(motion_func);
    glutIdleFunc(idle_func);
    
    glutMainLoop();
    return 0;
}
