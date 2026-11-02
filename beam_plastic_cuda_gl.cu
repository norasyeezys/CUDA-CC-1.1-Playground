// beam_plastic_cuda_gl.cu
//
// Beam with elastoplastic material behavior - bilinear hardening.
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
//   On unloading: follows elastic slope from plastic state
//   Permanent deformation remains when load is removed
//
// Material models:
//   Steel:    E_t = E/100 (significant hardening)
//   Aluminum: E_t = E/50  (moderate hardening)
//   Bone:     E_t = E/500 (minimal hardening before fracture)
//
// Key insight:
//   Load past yield -> release -> beam stays bent
//   This is permanent plastic deformation
//
// Controls:
//   Left drag: up/down = bending, left/right = axial
//   1 / 2 / 3: select material
//   Up / Down arrows: change beam height
//   R: RESET plastic state (beam springs back to zero)
//   Q / ESC: quit
//
// Build:
//   nvcc -arch=sm_11 -c beam_plastic_cuda_gl.cu -o beam_plastic_cuda_gl.o
//   g++ beam_plastic_cuda_gl.o -o beam_plastic \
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

// Steel - good hardening
static const float E_steel       = 200.0e9f;
static const float Et_steel      = 2.0e9f;      // E/100
static const float yield_steel_t = 250.0e6f;
static const float yield_steel_c = 250.0e6f;

// Aluminum - moderate hardening
static const float E_aluminum       = 69.0e9f;
static const float Et_aluminum      = 1.38e9f;   // E/50
static const float yield_aluminum_t = 276.0e6f;
static const float yield_aluminum_c = 276.0e6f;

// Bone - minimal hardening (microdamage accumulation)
static const float E_bone       = 17.0e9f;
static const float Et_bone      = 34.0e6f;      // E/500 - almost perfectly plastic
static const float yield_bone_t = 130.0e6f;
static const float yield_bone_c = 190.0e6f;

static const char* mat_names[3] = { "Steel", "Aluminum 6061", "Cortical Bone" };

// ---------------- Beam geometry ----------------

static const float g_beam_length = 0.3f;
static const float g_beam_width  = 0.01f;
static float g_beam_height = 0.012f;            // thinner to yield easier

static const float g_height_min  = 0.006f;
static const float g_height_max  = 0.025f;
static const float g_height_step = 0.001f;

// ---------------- Discretization ----------------

static const int N_NODES = 64;

// ---------------- Device constants ----------------

__device__ float d_P;
__device__ float d_N;
__device__ float d_E;
__device__ float d_Et;              // tangent modulus
__device__ float d_yield_t;
__device__ float d_yield_c;
__device__ float d_length;
__device__ float d_I;
__device__ float d_A;
__device__ float d_c;

// ---------------- Plastic state (persistent across frames) ----------------

// Plastic strain at top and bottom fibers for each node
__device__ float d_eps_p_top[N_NODES];
__device__ float d_eps_p_bot[N_NODES];

// Accumulated equivalent plastic strain (for hardening)
__device__ float d_eps_p_eq_top[N_NODES];
__device__ float d_eps_p_eq_bot[N_NODES];

// ---------------- Output arrays ----------------

__device__ float d_w[N_NODES];
__device__ float d_u[N_NODES];              // axial displacement
__device__ float d_w_plastic[N_NODES];      // plastic bending component
__device__ float d_u_plastic[N_NODES];      // plastic axial component
__device__ float d_sigma_top[N_NODES];
__device__ float d_sigma_bot[N_NODES];
__device__ int   d_yielded_top[N_NODES];    // 1 if currently yielding
__device__ int   d_yielded_bot[N_NODES];

// Scalars
__device__ float d_w_tip;
__device__ float d_u_tip;
__device__ float d_w_plastic_tip;           // permanent bending deflection
__device__ float d_u_plastic_tip;           // permanent axial elongation
__device__ float d_max_plastic_strain;

// ---------------- Host state ----------------

static int   g_material = 0;
static float g_P = 0.0f;
static float g_N = 0.0f;
static float g_w_tip = 0.0f;
static float g_u_tip = 0.0f;
static float g_w_plastic_tip = 0.0f;        // permanent bending
static float g_u_plastic_tip = 0.0f;        // permanent axial
static float g_max_plastic_strain = 0.0f;
static float g_I = 0.0f;
static float g_A = 0.0f;

static float g_w_host[N_NODES];
static float g_u_host[N_NODES];
static float g_w_plastic_host[N_NODES];
static float g_u_plastic_host[N_NODES];
static float g_sigma_top_host[N_NODES];
static float g_sigma_bot_host[N_NODES];
static int   g_yielded_top_host[N_NODES];
static int   g_yielded_bot_host[N_NODES];
static float g_eps_p_top_host[N_NODES];
static float g_eps_p_bot_host[N_NODES];

static const float g_P_max = 800.0f;     // higher to reach yield
static const float g_N_max = 30000.0f;

// Window
static int g_win_w = 1200;
static int g_win_h = 750;

// Mouse
static bool g_left_down = false;
static int  g_mouse_x = 0;
static int  g_mouse_y = 0;

// ---------------- CUDA kernel ----------------

__global__ void compute_plastic(int n_nodes)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_nodes) return;
    
    float P = d_P;
    float N = d_N;
    float L = d_length;
    float E = d_E;
    float Et = d_Et;
    float I = d_I;
    float A = d_A;
    float c = d_c;
    float Y_t = d_yield_t;
    float Y_c = d_yield_c;
    
    // Position
    float x = (float)idx / (float)(n_nodes - 1) * L;
    
    // === Elastic trial stresses ===
    float M = P * (L - x);
    float sigma_axial = N / A;
    float sigma_bend_top = M * c / I;
    float sigma_bend_bot = -M * c / I;
    
    // Total elastic strain at fibers
    float eps_elastic_top = (sigma_axial + sigma_bend_top) / E;
    float eps_elastic_bot = (sigma_axial + sigma_bend_bot) / E;
    
    // Load previous plastic state
    float eps_p_top = d_eps_p_top[idx];
    float eps_p_bot = d_eps_p_bot[idx];
    float eps_p_eq_top = d_eps_p_eq_top[idx];
    float eps_p_eq_bot = d_eps_p_eq_bot[idx];
    
    // === Return mapping algorithm for each fiber ===
    
    // Top fiber
    float sigma_trial_top = E * (eps_elastic_top - eps_p_top);
    float Y_current_top = (sigma_trial_top >= 0) ? Y_t : Y_c;
    // Isotropic hardening: yield surface expands with accumulated plastic strain
    float Y_hardened_top = Y_current_top + Et * eps_p_eq_top;
    
    int yielding_top = 0;
    float sigma_top, d_eps_p_top_new = 0.0f;
    
    if (fabsf(sigma_trial_top) > Y_hardened_top) {
        // Yielding - plastic correction
        yielding_top = 1;
        float sign_top = (sigma_trial_top >= 0) ? 1.0f : -1.0f;
        
        // Plastic strain increment (radial return)
        float excess = fabsf(sigma_trial_top) - Y_hardened_top;
        d_eps_p_top_new = excess / (E + Et);
        
        // Update plastic strain
        eps_p_top += sign_top * d_eps_p_top_new;
        eps_p_eq_top += d_eps_p_top_new;
        
        // Corrected stress
        sigma_top = sign_top * (Y_hardened_top + Et * d_eps_p_top_new);
    } else {
        // Elastic
        sigma_top = sigma_trial_top;
    }
    
    // Bottom fiber (same logic)
    float sigma_trial_bot = E * (eps_elastic_bot - eps_p_bot);
    float Y_current_bot = (sigma_trial_bot >= 0) ? Y_t : Y_c;
    float Y_hardened_bot = Y_current_bot + Et * eps_p_eq_bot;
    
    int yielding_bot = 0;
    float sigma_bot, d_eps_p_bot_new = 0.0f;
    
    if (fabsf(sigma_trial_bot) > Y_hardened_bot) {
        yielding_bot = 1;
        float sign_bot = (sigma_trial_bot >= 0) ? 1.0f : -1.0f;
        
        float excess = fabsf(sigma_trial_bot) - Y_hardened_bot;
        d_eps_p_bot_new = excess / (E + Et);
        
        eps_p_bot += sign_bot * d_eps_p_bot_new;
        eps_p_eq_bot += d_eps_p_bot_new;
        
        sigma_bot = sign_bot * (Y_hardened_bot + Et * d_eps_p_bot_new);
    } else {
        sigma_bot = sigma_trial_bot;
    }
    
    // Store updated plastic state
    d_eps_p_top[idx] = eps_p_top;
    d_eps_p_bot[idx] = eps_p_bot;
    d_eps_p_eq_top[idx] = eps_p_eq_top;
    d_eps_p_eq_bot[idx] = eps_p_eq_bot;
    
    // Sync all threads before integration
    // NOTE: Requires single block launch (N_NODES <= blockDim.x)
    __syncthreads();
    
    // === Compute deflection and displacement ===
    
    // Elastic bending deflection (Euler-Bernoulli)
    float EI = E * I;
    float EA = E * A;
    float w_elastic = (P * x * x / (6.0f * EI)) * (3.0f * L - x);
    
    // Elastic axial displacement
    float u_elastic = N * x / EA;
    
    // === Plastic axial displacement ===
    // Integrate axial plastic strain along beam
    // eps_p_axial(s) = (eps_p_top(s) + eps_p_bot(s)) / 2
    // u_plastic(x) = integral_0^x eps_p_axial(s) ds
    
    float u_plastic = 0.0f;
    float dx_int = L / (float)(n_nodes - 1);
    
    if (idx > 0) {
        float eps_ax_prev = (d_eps_p_top[0] + d_eps_p_bot[0]) * 0.5f;
        
        for (int j = 1; j <= idx; j++) {
            float eps_ax_curr = (d_eps_p_top[j] + d_eps_p_bot[j]) * 0.5f;
            // Trapezoidal integration
            u_plastic += (eps_ax_prev + eps_ax_curr) * 0.5f * dx_int;
            eps_ax_prev = eps_ax_curr;
        }
    }
    
    // === Plastic bending deflection ===
    // Integrate plastic curvature twice to get deflection
    // Boundary conditions: w(0) = 0, theta(0) = 0 (cantilever)
    //
    // theta(x) = integral_0^x kappa(s) ds
    // w(x) = integral_0^x theta(t) dt
    
    float w_plastic = 0.0f;
    
    if (idx > 0) {
        float theta_prev = 0.0f;  // theta at x=0 is 0
        float theta_curr = 0.0f;
        float w_prev = 0.0f;      // w at x=0 is 0
        
        float kappa_prev = (d_eps_p_top[0] - d_eps_p_bot[0]) / (2.0f * c);
        
        for (int j = 1; j <= idx; j++) {
            float kappa_curr = (d_eps_p_top[j] - d_eps_p_bot[j]) / (2.0f * c);
            
            // Slope at node j (trapezoidal integration of curvature)
            theta_curr = theta_prev + (kappa_prev + kappa_curr) * 0.5f * dx_int;
            
            // Deflection at node j (trapezoidal integration of slope)
            w_plastic = w_prev + (theta_prev + theta_curr) * 0.5f * dx_int;
            
            // Advance
            theta_prev = theta_curr;
            w_prev = w_plastic;
            kappa_prev = kappa_curr;
        }
    }
    
    float w_total = w_elastic + w_plastic;
    float u_total = u_elastic + u_plastic;
    
    // Store outputs
    d_w[idx] = w_total;
    d_u[idx] = u_total;
    d_w_plastic[idx] = w_plastic;
    d_u_plastic[idx] = u_plastic;
    d_sigma_top[idx] = sigma_top;
    d_sigma_bot[idx] = sigma_bot;
    d_yielded_top[idx] = yielding_top;
    d_yielded_bot[idx] = yielding_bot;
    
    // First node computes scalars
    if (idx == 0) {
        // Find max plastic strain across all nodes
        float max_eps_p = 0.0f;
        for (int i = 0; i < n_nodes; i++) {
            float ep_t = fabsf(d_eps_p_top[i]);
            float ep_b = fabsf(d_eps_p_bot[i]);
            if (ep_t > max_eps_p) max_eps_p = ep_t;
            if (ep_b > max_eps_p) max_eps_p = ep_b;
        }
        d_max_plastic_strain = max_eps_p;
    }
    
    // Last node stores tip values
    if (idx == n_nodes - 1) {
        d_w_tip = w_total;
        d_u_tip = u_total;
        d_w_plastic_tip = w_plastic;
        d_u_plastic_tip = u_plastic;
    }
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
}

static void update_material_properties()
{
    float E, Et, Y_t, Y_c;
    
    switch (g_material) {
        case 0:
            E = E_steel; Et = Et_steel;
            Y_t = yield_steel_t; Y_c = yield_steel_c;
            break;
        case 1:
            E = E_aluminum; Et = Et_aluminum;
            Y_t = yield_aluminum_t; Y_c = yield_aluminum_c;
            break;
        case 2:
            E = E_bone; Et = Et_bone;
            Y_t = yield_bone_t; Y_c = yield_bone_c;
            break;
        default:
            E = E_steel; Et = Et_steel;
            Y_t = yield_steel_t; Y_c = yield_steel_c;
    }
    
    cudaMemcpyToSymbol(d_E, &E, sizeof(float));
    cudaMemcpyToSymbol(d_Et, &Et, sizeof(float));
    cudaMemcpyToSymbol(d_yield_t, &Y_t, sizeof(float));
    cudaMemcpyToSymbol(d_yield_c, &Y_c, sizeof(float));
}

static void reset_plastic_state()
{
    // Zero out all plastic strain arrays
    float zeros[N_NODES];
    for (int i = 0; i < N_NODES; i++) zeros[i] = 0.0f;
    
    cudaMemcpyToSymbol(d_eps_p_top, zeros, N_NODES * sizeof(float));
    cudaMemcpyToSymbol(d_eps_p_bot, zeros, N_NODES * sizeof(float));
    cudaMemcpyToSymbol(d_eps_p_eq_top, zeros, N_NODES * sizeof(float));
    cudaMemcpyToSymbol(d_eps_p_eq_bot, zeros, N_NODES * sizeof(float));
    
    g_max_plastic_strain = 0.0f;
}

static void init_cuda_state()
{
    g_P = 0.0f;
    g_N = 0.0f;
    g_w_tip = 0.0f;
    g_u_tip = 0.0f;
    g_w_plastic_tip = 0.0f;
    g_u_plastic_tip = 0.0f;
    g_max_plastic_strain = 0.0f;
    
    for (int i = 0; i < N_NODES; i++) {
        g_w_host[i] = 0.0f;
        g_u_host[i] = 0.0f;
        g_w_plastic_host[i] = 0.0f;
        g_u_plastic_host[i] = 0.0f;
        g_sigma_top_host[i] = 0.0f;
        g_sigma_bot_host[i] = 0.0f;
        g_yielded_top_host[i] = 0;
        g_yielded_bot_host[i] = 0;
        g_eps_p_top_host[i] = 0.0f;
        g_eps_p_bot_host[i] = 0.0f;
    }
    
    float L = g_beam_length;
    cudaMemcpyToSymbol(d_length, &L, sizeof(float));
    
    float zero = 0.0f;
    cudaMemcpyToSymbol(d_P, &zero, sizeof(float));
    cudaMemcpyToSymbol(d_N, &zero, sizeof(float));
    
    compute_section_properties();
    update_material_properties();
    reset_plastic_state();
}

static void step_simulation()
{
    cudaMemcpyToSymbol(d_P, &g_P, sizeof(float));
    cudaMemcpyToSymbol(d_N, &g_N, sizeof(float));
    
    int threads = 64;
    int blocks = (N_NODES + threads - 1) / threads;
    compute_plastic<<<blocks, threads>>>(N_NODES);
    cudaDeviceSynchronize();
    
    cudaMemcpyFromSymbol(g_w_host, d_w, N_NODES * sizeof(float));
    cudaMemcpyFromSymbol(g_u_host, d_u, N_NODES * sizeof(float));
    cudaMemcpyFromSymbol(g_w_plastic_host, d_w_plastic, N_NODES * sizeof(float));
    cudaMemcpyFromSymbol(g_u_plastic_host, d_u_plastic, N_NODES * sizeof(float));
    cudaMemcpyFromSymbol(g_sigma_top_host, d_sigma_top, N_NODES * sizeof(float));
    cudaMemcpyFromSymbol(g_sigma_bot_host, d_sigma_bot, N_NODES * sizeof(float));
    cudaMemcpyFromSymbol(g_yielded_top_host, d_yielded_top, N_NODES * sizeof(int));
    cudaMemcpyFromSymbol(g_yielded_bot_host, d_yielded_bot, N_NODES * sizeof(int));
    cudaMemcpyFromSymbol(g_eps_p_top_host, d_eps_p_top, N_NODES * sizeof(float));
    cudaMemcpyFromSymbol(g_eps_p_bot_host, d_eps_p_bot, N_NODES * sizeof(float));
    
    cudaMemcpyFromSymbol(&g_w_tip, d_w_tip, sizeof(float));
    cudaMemcpyFromSymbol(&g_u_tip, d_u_tip, sizeof(float));
    cudaMemcpyFromSymbol(&g_w_plastic_tip, d_w_plastic_tip, sizeof(float));
    cudaMemcpyFromSymbol(&g_u_plastic_tip, d_u_plastic_tip, sizeof(float));
    cudaMemcpyFromSymbol(&g_max_plastic_strain, d_max_plastic_strain, sizeof(float));
}

// ---------------- OpenGL rendering ----------------

static void get_stress_color(float sigma, float Y_t, float Y_c, int yielding, float col[3])
{
    if (yielding) {
        // Bright magenta/yellow pulsing for active yielding
        col[0] = 1.0f;
        col[1] = 0.8f;
        col[2] = 0.2f;
        return;
    }
    
    float ratio;
    if (sigma >= 0.0f) {
        ratio = sigma / Y_t;
        // Blue tones for tension
        if (ratio < 0.7f) {
            col[0] = 0.2f + 0.2f * ratio;
            col[1] = 0.4f + 0.3f * ratio;
            col[2] = 0.7f + 0.3f * ratio;
        } else {
            col[0] = 0.4f + 0.4f * (ratio - 0.7f) / 0.3f;
            col[1] = 0.7f;
            col[2] = 1.0f;
        }
    } else {
        ratio = -sigma / Y_c;
        // Orange/red for compression
        if (ratio < 0.7f) {
            col[0] = 0.7f + 0.3f * ratio;
            col[1] = 0.4f + 0.2f * ratio;
            col[2] = 0.2f;
        } else {
            col[0] = 1.0f;
            col[1] = 0.6f - 0.4f * (ratio - 0.7f) / 0.3f;
            col[2] = 0.2f - 0.1f * (ratio - 0.7f) / 0.3f;
        }
    }
}

static void draw_beam()
{
    float x_fixed = -0.55f;
    float beam_screen_len = 1.0f;
    float beam_screen_height = 0.07f * (g_beam_height / 0.012f);
    if (beam_screen_height > 0.18f) beam_screen_height = 0.18f;
    if (beam_screen_height < 0.04f) beam_screen_height = 0.04f;
    
    float deform_scale = 40.0f;
    float axial_scale = 500.0f;
    
    float Y_t, Y_c;
    switch (g_material) {
        case 0: Y_t = yield_steel_t; Y_c = yield_steel_c; break;
        case 1: Y_t = yield_aluminum_t; Y_c = yield_aluminum_c; break;
        case 2: Y_t = yield_bone_t; Y_c = yield_bone_c; break;
        default: Y_t = yield_steel_t; Y_c = yield_steel_c;
    }
    
    // Wall
    glColor3f(0.4f, 0.4f, 0.4f);
    glBegin(GL_QUADS);
        glVertex2f(x_fixed - 0.05f, -0.35f);
        glVertex2f(x_fixed, -0.35f);
        glVertex2f(x_fixed, 0.35f);
        glVertex2f(x_fixed - 0.05f, 0.35f);
    glEnd();
    
    glColor3f(0.3f, 0.3f, 0.3f);
    glBegin(GL_LINES);
    for (float y = -0.32f; y < 0.32f; y += 0.04f) {
        glVertex2f(x_fixed - 0.05f, y);
        glVertex2f(x_fixed, y + 0.04f);
    }
    glEnd();
    
    // Undeformed position (dashed)
    glColor3f(0.3f, 0.3f, 0.35f);
    glEnable(GL_LINE_STIPPLE);
    glLineStipple(2, 0x00FF);
    glBegin(GL_LINE_LOOP);
        glVertex2f(x_fixed, -beam_screen_height);
        glVertex2f(x_fixed + beam_screen_len, -beam_screen_height);
        glVertex2f(x_fixed + beam_screen_len, beam_screen_height);
        glVertex2f(x_fixed, beam_screen_height);
    glEnd();
    glDisable(GL_LINE_STIPPLE);
    
    float dx = beam_screen_len / (float)(N_NODES - 1);
    
    // Draw beam segments
    for (int i = 0; i < N_NODES - 1; i++) {
        float x0_base = x_fixed + i * dx;
        float x1_base = x_fixed + (i + 1) * dx;
        
        // Add axial displacement
        float u0 = g_u_host[i] * axial_scale;
        float u1 = g_u_host[i + 1] * axial_scale;
        if (u0 > 0.15f) u0 = 0.15f;
        if (u0 < -0.15f) u0 = -0.15f;
        if (u1 > 0.15f) u1 = 0.15f;
        if (u1 < -0.15f) u1 = -0.15f;
        
        float x0 = x0_base + u0;
        float x1 = x1_base + u1;
        
        float w0 = g_w_host[i] * deform_scale;
        float w1 = g_w_host[i + 1] * deform_scale;
        
        if (w0 > 0.35f) w0 = 0.35f;
        if (w0 < -0.35f) w0 = -0.35f;
        if (w1 > 0.35f) w1 = 0.35f;
        if (w1 < -0.35f) w1 = -0.35f;
        
        float col_top[3], col_bot[3];
        get_stress_color(g_sigma_top_host[i], Y_t, Y_c, g_yielded_top_host[i], col_top);
        get_stress_color(g_sigma_bot_host[i], Y_t, Y_c, g_yielded_bot_host[i], col_bot);
        
        glBegin(GL_QUADS);
            glColor3f(col_bot[0], col_bot[1], col_bot[2]);
            glVertex2f(x0, -beam_screen_height + w0);
            glVertex2f(x1, -beam_screen_height + w1);
            glColor3f(col_top[0], col_top[1], col_top[2]);
            glVertex2f(x1, beam_screen_height + w1);
            glVertex2f(x0, beam_screen_height + w0);
        glEnd();
        
        // Yield indicators - bright dots where yielding
        if (g_yielded_top_host[i]) {
            glColor3f(1.0f, 1.0f, 0.3f);
            glPointSize(5.0f);
            glBegin(GL_POINTS);
                glVertex2f((x0 + x1) * 0.5f, beam_screen_height + (w0 + w1) * 0.5f);
            glEnd();
        }
        if (g_yielded_bot_host[i]) {
            glColor3f(1.0f, 1.0f, 0.3f);
            glPointSize(5.0f);
            glBegin(GL_POINTS);
                glVertex2f((x0 + x1) * 0.5f, -beam_screen_height + (w0 + w1) * 0.5f);
            glEnd();
        }
    }
    
    // Outline
    glColor3f(0.15f, 0.15f, 0.15f);
    glLineWidth(2.0f);
    glBegin(GL_LINE_STRIP);
    for (int i = 0; i < N_NODES; i++) {
        float u = g_u_host[i] * axial_scale;
        if (u > 0.15f) u = 0.15f;
        if (u < -0.15f) u = -0.15f;
        float x = x_fixed + i * dx + u;
        float w = g_w_host[i] * deform_scale;
        if (w > 0.35f) w = 0.35f;
        if (w < -0.35f) w = -0.35f;
        glVertex2f(x, beam_screen_height + w);
    }
    glEnd();
    glBegin(GL_LINE_STRIP);
    for (int i = 0; i < N_NODES; i++) {
        float u = g_u_host[i] * axial_scale;
        if (u > 0.15f) u = 0.15f;
        if (u < -0.15f) u = -0.15f;
        float x = x_fixed + i * dx + u;
        float w = g_w_host[i] * deform_scale;
        if (w > 0.35f) w = 0.35f;
        if (w < -0.35f) w = -0.35f;
        glVertex2f(x, -beam_screen_height + w);
    }
    glEnd();
    
    // Force arrows
    float u_tip = g_u_host[N_NODES - 1] * axial_scale;
    if (u_tip > 0.15f) u_tip = 0.15f;
    if (u_tip < -0.15f) u_tip = -0.15f;
    float tip_x = x_fixed + beam_screen_len + u_tip;
    float tip_w = g_w_host[N_NODES - 1] * deform_scale;
    if (tip_w > 0.35f) tip_w = 0.35f;
    if (tip_w < -0.35f) tip_w = -0.35f;
    
    // Transverse
    if (fabsf(g_P) > 1.0f) {
        float arrow_len = 0.1f * (g_P / g_P_max);
        glColor3f(g_P > 0 ? 1.0f : 0.3f, g_P > 0 ? 0.4f : 0.6f, g_P > 0 ? 0.2f : 1.0f);
        glLineWidth(3.0f);
        glBegin(GL_LINES);
            glVertex2f(tip_x, tip_w + (g_P > 0 ? 0.2f : -0.2f));
            glVertex2f(tip_x, tip_w + (g_P > 0 ? 0.2f - arrow_len : -0.2f - arrow_len));
        glEnd();
        glBegin(GL_TRIANGLES);
            float ay = tip_w + (g_P > 0 ? beam_screen_height + 0.02f : -beam_screen_height - 0.02f);
            float dir = (g_P > 0) ? 1.0f : -1.0f;
            glVertex2f(tip_x, ay);
            glVertex2f(tip_x - 0.015f, ay + dir * 0.04f);
            glVertex2f(tip_x + 0.015f, ay + dir * 0.04f);
        glEnd();
    }
    
    // Axial
    if (fabsf(g_N) > 10.0f) {
        float arrow_len = 0.08f * (g_N / g_N_max);
        glColor3f(g_N > 0 ? 0.3f : 1.0f, g_N > 0 ? 0.7f : 0.5f, g_N > 0 ? 1.0f : 0.2f);
        glLineWidth(3.0f);
        
        if (g_N > 0) {
            glBegin(GL_LINES);
                glVertex2f(tip_x + 0.03f, tip_w);
                glVertex2f(tip_x + 0.03f + arrow_len, tip_w);
            glEnd();
            glBegin(GL_TRIANGLES);
                glVertex2f(tip_x + 0.03f + arrow_len + 0.025f, tip_w);
                glVertex2f(tip_x + 0.03f + arrow_len, tip_w + 0.015f);
                glVertex2f(tip_x + 0.03f + arrow_len, tip_w - 0.015f);
            glEnd();
        } else {
            glBegin(GL_LINES);
                glVertex2f(tip_x + 0.03f - arrow_len, tip_w);
                glVertex2f(tip_x + 0.1f, tip_w);
            glEnd();
            glBegin(GL_TRIANGLES);
                glVertex2f(tip_x + 0.01f, tip_w);
                glVertex2f(tip_x + 0.035f, tip_w + 0.015f);
                glVertex2f(tip_x + 0.035f, tip_w - 0.015f);
            glEnd();
        }
    }
}

static void draw_plastic_strain_bar()
{
    // Horizontal bar showing plastic strain accumulation
    float bar_x = -0.55f;
    float bar_y = -0.60f;
    float bar_w = 1.0f;
    float bar_h = 0.025f;
    
    // Background
    glColor3f(0.12f, 0.12f, 0.15f);
    glBegin(GL_QUADS);
        glVertex2f(bar_x, bar_y - bar_h);
        glVertex2f(bar_x + bar_w, bar_y - bar_h);
        glVertex2f(bar_x + bar_w, bar_y + bar_h);
        glVertex2f(bar_x, bar_y + bar_h);
    glEnd();
    
    // Show plastic strain distribution along beam
    float dx = bar_w / (float)(N_NODES - 1);
    float max_disp = 0.01f;  // 1% strain = full bar
    
    for (int i = 0; i < N_NODES - 1; i++) {
        float x0 = bar_x + i * dx;
        float x1 = bar_x + (i + 1) * dx;
        
        float ep_top = fabsf(g_eps_p_top_host[i]);
        float ep_bot = fabsf(g_eps_p_bot_host[i]);
        float ep_max = (ep_top > ep_bot) ? ep_top : ep_bot;
        
        float fill = ep_max / max_disp;
        if (fill > 1.0f) fill = 1.0f;
        
        // Color: green -> yellow -> red with plastic strain
        float r = (fill < 0.5f) ? fill * 2.0f : 1.0f;
        float g = (fill < 0.5f) ? 0.8f : 0.8f - (fill - 0.5f) * 1.6f;
        float b = 0.2f * (1.0f - fill);
        
        glColor3f(r, g, b);
        glBegin(GL_QUADS);
            glVertex2f(x0, bar_y - bar_h + 0.002f);
            glVertex2f(x1, bar_y - bar_h + 0.002f);
            glVertex2f(x1, bar_y - bar_h + 0.002f + fill * (bar_h * 2.0f - 0.004f));
            glVertex2f(x0, bar_y - bar_h + 0.002f + fill * (bar_h * 2.0f - 0.004f));
        glEnd();
    }
    
    // Outline
    glColor3f(0.5f, 0.5f, 0.5f);
    glLineWidth(1.0f);
    glBegin(GL_LINE_LOOP);
        glVertex2f(bar_x, bar_y - bar_h);
        glVertex2f(bar_x + bar_w, bar_y - bar_h);
        glVertex2f(bar_x + bar_w, bar_y + bar_h);
        glVertex2f(bar_x, bar_y + bar_h);
    glEnd();
    
    // Label
    glColor3f(0.7f, 0.7f, 0.7f);
    glRasterPos2f(bar_x, bar_y + bar_h + 0.025f);
    const char* label = "Plastic strain along beam";
    for (const char* c = label; *c; ++c)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
}

static void draw_stress_strain_curve()
{
    // Show idealized stress-strain curve with current state
    float box_x = 0.58f;
    float box_y = -0.15f;
    float box_w = 0.35f;
    float box_h = 0.35f;
    
    // Background
    glColor3f(0.10f, 0.10f, 0.12f);
    glBegin(GL_QUADS);
        glVertex2f(box_x, box_y - box_h);
        glVertex2f(box_x + box_w, box_y - box_h);
        glVertex2f(box_x + box_w, box_y + box_h);
        glVertex2f(box_x, box_y + box_h);
    glEnd();
    
    // Axes
    glColor3f(0.5f, 0.5f, 0.5f);
    glLineWidth(1.0f);
    glBegin(GL_LINES);
        // Horizontal (strain)
        glVertex2f(box_x + 0.02f, box_y);
        glVertex2f(box_x + box_w - 0.02f, box_y);
        // Vertical (stress)
        glVertex2f(box_x + box_w * 0.3f, box_y - box_h + 0.02f);
        glVertex2f(box_x + box_w * 0.3f, box_y + box_h - 0.02f);
    glEnd();
    
    // Get material properties for curve
    float E, Et, Y;
    switch (g_material) {
        case 0: E = E_steel; Et = Et_steel; Y = yield_steel_t; break;
        case 1: E = E_aluminum; Et = Et_aluminum; Y = yield_aluminum_t; break;
        case 2: E = E_bone; Et = Et_bone; Y = yield_bone_t; break;
        default: E = E_steel; Et = Et_steel; Y = yield_steel_t;
    }
    
    float eps_y = Y / E;  // yield strain
    float eps_scale = box_w * 0.6f / (eps_y * 5.0f);  // 5x yield strain = full width
    float sig_scale = box_h * 0.8f / (Y * 1.5f);      // 1.5x yield = full height
    
    float origin_x = box_x + box_w * 0.3f;
    float origin_y = box_y;
    
    // Draw bilinear curve
    glColor3f(0.4f, 0.7f, 0.9f);
    glLineWidth(2.0f);
    glBegin(GL_LINE_STRIP);
    
    // Elastic region
    int n_pts = 20;
    for (int i = 0; i <= n_pts; i++) {
        float eps = eps_y * (float)i / (float)n_pts;
        float sig = E * eps;
        glVertex2f(origin_x + eps * eps_scale, origin_y + sig * sig_scale);
    }
    
    // Plastic region (hardening)
    for (int i = 1; i <= n_pts; i++) {
        float eps = eps_y + eps_y * 3.0f * (float)i / (float)n_pts;
        float sig = Y + Et * (eps - eps_y);
        if (sig > Y * 1.4f) sig = Y * 1.4f;  // cap for display
        glVertex2f(origin_x + eps * eps_scale, origin_y + sig * sig_scale);
    }
    glEnd();
    
    // Yield point marker
    glColor3f(1.0f, 0.8f, 0.2f);
    glPointSize(6.0f);
    glBegin(GL_POINTS);
        glVertex2f(origin_x + eps_y * eps_scale, origin_y + Y * sig_scale);
    glEnd();
    
    // Current state marker (root, top fiber)
    float sig_current = g_sigma_top_host[0];
    float eps_p_current = g_eps_p_top_host[0];
    float eps_total = sig_current / E + eps_p_current;
    
    if (fabsf(eps_total) > 1.0e-10f) {
        glColor3f(1.0f, 0.3f, 0.3f);
        glPointSize(8.0f);
        glBegin(GL_POINTS);
            float px = origin_x + eps_total * eps_scale;
            float py = origin_y + sig_current * sig_scale;
            if (px > box_x + box_w - 0.03f) px = box_x + box_w - 0.03f;
            if (px < box_x + 0.03f) px = box_x + 0.03f;
            if (py > box_y + box_h - 0.03f) py = box_y + box_h - 0.03f;
            if (py < box_y - box_h + 0.03f) py = box_y - box_h + 0.03f;
            glVertex2f(px, py);
        glEnd();
    }
    
    // Labels
    glColor3f(0.6f, 0.6f, 0.6f);
    glRasterPos2f(box_x + box_w - 0.03f, box_y - 0.02f);
    glutBitmapCharacter(GLUT_BITMAP_8_BY_13, 'e');
    
    glRasterPos2f(origin_x + 0.01f, box_y + box_h - 0.04f);
    glutBitmapCharacter(GLUT_BITMAP_8_BY_13, 's');
    
    glColor3f(1.0f, 0.8f, 0.2f);
    glRasterPos2f(origin_x + eps_y * eps_scale + 0.01f, origin_y + Y * sig_scale);
    const char* yl = "yield";
    for (const char* c = yl; *c; ++c)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
}

static void draw_info()
{
    char buf[128];
    float x = -0.98f;
    float y = 0.92f;
    float dy = -0.048f;
    
    // Title
    glColor3f(1.0f, 0.6f, 0.2f);
    glRasterPos2f(x, y); y += dy;
    const char* title = "ELASTOPLASTIC BEAM";
    for (const char* c = title; *c; ++c)
        glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    // Material
    glColor3f(0.8f, 0.8f, 0.5f);
    sprintf(buf, "%s", mat_names[g_material]);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    // Hardening ratio
    float E, Et;
    switch (g_material) {
        case 0: E = E_steel; Et = Et_steel; break;
        case 1: E = E_aluminum; Et = Et_aluminum; break;
        case 2: E = E_bone; Et = Et_bone; break;
        default: E = E_steel; Et = Et_steel;
    }
    
    glColor3f(0.6f, 0.6f, 0.6f);
    sprintf(buf, "E_t/E = 1/%.0f", E / Et);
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
    
    sprintf(buf, "Tip axial: %.3f mm", g_u_tip * 1000.0f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    y += dy * 0.3f;
    
    // Permanent deformation - THE KEY OUTPUTS
    glColor3f(0.9f, 0.9f, 0.4f);
    glRasterPos2f(x, y); y += dy;
    const char* pd = "PERMANENT SET:";
    for (const char* c = pd; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    // Bending permanent deformation
    if (fabsf(g_w_plastic_tip) > 1.0e-7f) {
        glColor3f(1.0f, 0.6f, 0.3f);
        sprintf(buf, "  Bending: %.3f mm", g_w_plastic_tip * 1000.0f);
    } else {
        glColor3f(0.5f, 0.5f, 0.5f);
        sprintf(buf, "  Bending: 0.000 mm");
    }
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    // Axial permanent deformation
    if (fabsf(g_u_plastic_tip) > 1.0e-7f) {
        glColor3f(0.3f, 0.7f, 1.0f);
        if (g_u_plastic_tip > 0) {
            sprintf(buf, "  Axial: +%.4f mm (elongation)", g_u_plastic_tip * 1000.0f);
        } else {
            sprintf(buf, "  Axial: %.4f mm (shortening)", g_u_plastic_tip * 1000.0f);
        }
    } else {
        glColor3f(0.5f, 0.5f, 0.5f);
        sprintf(buf, "  Axial: 0.0000 mm");
    }
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    y += dy * 0.3f;
    
    // Max plastic strain
    if (g_max_plastic_strain > 1.0e-6f) {
        glColor3f(1.0f, 0.5f, 0.2f);
        sprintf(buf, "Max plastic strain: %.3f%%", g_max_plastic_strain * 100.0f);
        glRasterPos2f(x, y); y += dy;
        for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    }
    
    // Yielding indicator
    int any_yielding = 0;
    for (int i = 0; i < N_NODES; i++) {
        if (g_yielded_top_host[i] || g_yielded_bot_host[i]) {
            any_yielding = 1;
            break;
        }
    }
    
    if (any_yielding) {
        glColor3f(1.0f, 1.0f, 0.3f);
        glRasterPos2f(x, y);
        const char* yw = "*** YIELDING ***";
        for (const char* c = yw; *c; ++c)
            glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    }
    
    // Controls
    glColor3f(0.5f, 0.5f, 0.5f);
    glRasterPos2f(-0.98f, -0.85f);
    const char* h1 = "Drag: up/down=bend, left/right=axial";
    for (const char* c = h1; *c; ++c)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
    
    glRasterPos2f(-0.98f, -0.90f);
    const char* h2 = "1/2/3: material | Up/Down: height";
    for (const char* c = h2; *c; ++c)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
    
    glColor3f(0.9f, 0.7f, 0.3f);
    glRasterPos2f(-0.98f, -0.95f);
    const char* h3 = "R: RESET plastic state";
    for (const char* c = h3; *c; ++c)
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
        // Reset plastic state but keep loads
        reset_plastic_state();
        printf("Plastic state reset - beam restored to virgin condition\n");
    }
    
    if (key == '1') { g_material = 0; update_material_properties(); reset_plastic_state(); }
    if (key == '2') { g_material = 1; update_material_properties(); reset_plastic_state(); }
    if (key == '3') { g_material = 2; update_material_properties(); reset_plastic_state(); }
}

static void special_func(int key, int x, int y)
{
    (void)x; (void)y;
    
    if (key == GLUT_KEY_UP) {
        g_beam_height += g_height_step;
        if (g_beam_height > g_height_max) g_beam_height = g_height_max;
        compute_section_properties();
        reset_plastic_state();  // geometry change invalidates plastic state
    }
    if (key == GLUT_KEY_DOWN) {
        g_beam_height -= g_height_step;
        if (g_beam_height < g_height_min) g_beam_height = g_height_min;
        compute_section_properties();
        reset_plastic_state();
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
    printf("Elastoplastic Beam Simulator\n");
    printf("  CUDA CC 1.1 backend + OpenGL frontend\n");
    printf("  Bilinear hardening plasticity\n");
    printf("\n");
    printf("Key concept:\n");
    printf("  Load past yield -> release -> PERMANENT DEFORMATION\n");
    printf("  The beam doesn't spring back to zero!\n");
    printf("\n");
    printf("Materials:\n");
    printf("  1: Steel     (E_t/E = 1/100, good hardening)\n");
    printf("  2: Aluminum  (E_t/E = 1/50, moderate hardening)\n");
    printf("  3: Bone      (E_t/E = 1/500, near-perfect plasticity)\n");
    printf("\n");
    printf("Controls:\n");
    printf("  Left drag vertical: bending load\n");
    printf("  Left drag horizontal: axial load\n");
    printf("  1/2/3: material\n");
    printf("  Up/Down: beam height\n");
    printf("  R: RESET plastic state (virgin beam)\n");
    printf("  Q/ESC: quit\n");
    printf("\n");
    printf("Try: Load to yellow (yielding), release, observe permanent set.\n");
    printf("     Then press R to reset and try again.\n");
    
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("Elastoplastic Beam - Permanent Deformation");
    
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
