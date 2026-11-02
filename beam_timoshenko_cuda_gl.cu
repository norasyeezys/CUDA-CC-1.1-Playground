// beam_timoshenko_cuda_gl.cu
//
// Timoshenko beam theory - includes shear deformation.
// CUDA CC 1.1 backend + immediate-mode OpenGL frontend.
//
// Physics:
//   Total deflection = bending deflection + shear deflection
//
//   Bending: w_b = PL^3 / 3EI  (same as Euler-Bernoulli)
//   Shear:   w_s = PL / (kappa * G * A)
//
//   Where:
//     G = E / 2(1 + nu)           shear modulus
//     kappa = 5/6                  shear correction (rectangular)
//     nu = Poisson's ratio
//
//   Total slope: theta = theta_bending + gamma_shear
//
// Why this matters:
//   For slender beams (L/h > 20): shear is negligible
//   For stubby beams (L/h < 10): shear can be 10-20% of deflection
//   For very short beams (L/h < 5): shear dominates
//
// Controls:
//   1 / 2 / 3: select material
//   Left mouse drag: apply transverse force at tip
//   Up / Down arrows: change beam height (watch shear contribution grow!)
//   R: reset
//   Q / ESC: quit
//
// Build:
//   nvcc -arch=sm_11 -c beam_timoshenko_cuda_gl.cu -o beam_timoshenko_cuda_gl.o
//   g++ beam_timoshenko_cuda_gl.o -o beam_timoshenko \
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

// Steel
static const float E_steel     = 200.0e9f;   // Pa
static const float nu_steel    = 0.30f;      // Poisson's ratio
static const float yield_steel = 250.0e6f;   // Pa

// Aluminum 6061-T6
static const float E_aluminum     = 69.0e9f;
static const float nu_aluminum    = 0.33f;
static const float yield_aluminum = 276.0e6f;

// Cortical bone
static const float E_bone     = 17.0e9f;
static const float nu_bone    = 0.30f;       // bone is roughly 0.3
static const float yield_bone = 130.0e6f;

static const char* mat_names[3] = { "Steel", "Aluminum 6061", "Cortical Bone" };

// ---------------- Beam geometry ----------------

static const float g_beam_length = 0.3f;        // m (300mm)
static const float g_beam_width  = 0.01f;       // m (10mm) - fixed
static float g_beam_height = 0.01f;             // m (10mm) - variable

static const float g_height_min  = 0.005f;      // 5mm   (L/h = 60, very slender)
static const float g_height_max  = 0.06f;       // 60mm  (L/h = 5, stubby)
static const float g_height_step = 0.002f;      // 2mm per key press

// Shear correction factor for rectangular section
static const float g_kappa = 5.0f / 6.0f;

// ---------------- Discretization ----------------

static const int N_NODES = 64;

// ---------------- Device state ----------------

__device__ float d_force;
__device__ float d_E;
__device__ float d_G;               // shear modulus
__device__ float d_yield;
__device__ float d_length;
__device__ float d_I;
__device__ float d_A;               // cross-section area (for shear)
__device__ float d_c;
__device__ float d_kappa;

// Per-node outputs
__device__ float d_w[N_NODES];          // total deflection
__device__ float d_w_bend[N_NODES];     // bending component
__device__ float d_w_shear[N_NODES];    // shear component
__device__ float d_sigma[N_NODES];      // bending stress

// Scalar outputs
__device__ float d_w_tip;
__device__ float d_w_tip_bend;
__device__ float d_w_tip_shear;
__device__ float d_sigma_max;
__device__ float d_stress_ratio;
__device__ float d_shear_fraction;      // w_shear / w_total at tip

// Host copies
static int   g_material = 0;
static float g_force = 0.0f;
static float g_w_tip = 0.0f;
static float g_w_tip_bend = 0.0f;
static float g_w_tip_shear = 0.0f;
static float g_sigma_max = 0.0f;
static float g_stress_ratio = 0.0f;
static float g_shear_fraction = 0.0f;
static float g_I = 0.0f;
static float g_G = 0.0f;
static float g_slenderness = 0.0f;      // L/h ratio

static float g_w_host[N_NODES];
static float g_w_bend_host[N_NODES];
static float g_w_shear_host[N_NODES];
static float g_sigma_host[N_NODES];

static const float g_force_max = 1000.0f;  // +/- 1000 N (more force to show shear effect)

// Window
static int g_win_w = 1100;
static int g_win_h = 700;

// Mouse
static bool g_left_down = false;
static int  g_mouse_y = 0;

// ---------------- CUDA kernel ----------------

__global__ void compute_timoshenko(int n_nodes)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_nodes) return;
    
    float P = d_force;
    float L = d_length;
    float E = d_E;
    float G = d_G;
    float I = d_I;
    float A = d_A;
    float c = d_c;
    float Y = d_yield;
    float kappa = d_kappa;
    
    // Position along beam
    float x = (float)idx / (float)(n_nodes - 1) * L;
    
    // Euler-Bernoulli bending deflection
    // w_b(x) = Px^2 / (6EI) * (3L - x)
    float EI = E * I;
    float w_b = (P * x * x / (6.0f * EI)) * (3.0f * L - x);
    
    // Timoshenko shear deflection
    // w_s(x) = Px / (kappa * G * A)
    // (linear, because shear force V = P is constant for tip-loaded cantilever)
    float kGA = kappa * G * A;
    float w_s = (P * x) / kGA;
    
    // Total deflection
    float w = w_b + w_s;
    
    // Bending moment and stress (same as Euler-Bernoulli)
    float M = P * (L - x);
    float sigma = M * c / I;
    
    d_w[idx] = w;
    d_w_bend[idx] = w_b;
    d_w_shear[idx] = w_s;
    d_sigma[idx] = sigma;
    
    // Root node computes scalars
    if (idx == 0) {
        // Tip deflections
        float w_tip_b = (P * L * L * L) / (3.0f * EI);
        float w_tip_s = (P * L) / kGA;
        float w_tip = w_tip_b + w_tip_s;
        
        d_w_tip = w_tip;
        d_w_tip_bend = w_tip_b;
        d_w_tip_shear = w_tip_s;
        
        // Shear fraction
        if (fabsf(w_tip) > 1.0e-12f) {
            d_shear_fraction = fabsf(w_tip_s) / fabsf(w_tip);
        } else {
            d_shear_fraction = 0.0f;
        }
        
        // Max stress at root
        float M_max = P * L;
        d_sigma_max = M_max * c / I;
        d_stress_ratio = fabsf(d_sigma_max) / Y;
    }
}

// ---------------- CUDA state management ----------------

static void compute_section_properties()
{
    float b = g_beam_width;
    float h = g_beam_height;
    
    // Second moment of area
    g_I = (b * h * h * h) / 12.0f;
    float c = h / 2.0f;
    
    // Cross-section area (for shear)
    float A = b * h;
    
    // Slenderness ratio
    g_slenderness = g_beam_length / h;
    
    cudaMemcpyToSymbol(d_I, &g_I, sizeof(float));
    cudaMemcpyToSymbol(d_c, &c, sizeof(float));
    cudaMemcpyToSymbol(d_A, &A, sizeof(float));
    
    float kappa = g_kappa;
    cudaMemcpyToSymbol(d_kappa, &kappa, sizeof(float));
}

static void update_material_properties()
{
    float E, nu, Y;
    
    switch (g_material) {
        case 0: E = E_steel; nu = nu_steel; Y = yield_steel; break;
        case 1: E = E_aluminum; nu = nu_aluminum; Y = yield_aluminum; break;
        case 2: E = E_bone; nu = nu_bone; Y = yield_bone; break;
        default: E = E_steel; nu = nu_steel; Y = yield_steel; break;
    }
    
    // Shear modulus: G = E / 2(1 + nu)
    g_G = E / (2.0f * (1.0f + nu));
    
    cudaMemcpyToSymbol(d_E, &E, sizeof(float));
    cudaMemcpyToSymbol(d_G, &g_G, sizeof(float));
    cudaMemcpyToSymbol(d_yield, &Y, sizeof(float));
}

static void init_cuda_state()
{
    g_force = 0.0f;
    g_w_tip = 0.0f;
    g_w_tip_bend = 0.0f;
    g_w_tip_shear = 0.0f;
    g_sigma_max = 0.0f;
    g_stress_ratio = 0.0f;
    g_shear_fraction = 0.0f;
    
    for (int i = 0; i < N_NODES; i++) {
        g_w_host[i] = 0.0f;
        g_w_bend_host[i] = 0.0f;
        g_w_shear_host[i] = 0.0f;
        g_sigma_host[i] = 0.0f;
    }
    
    float L = g_beam_length;
    float F = 0.0f;
    
    cudaMemcpyToSymbol(d_length, &L, sizeof(float));
    cudaMemcpyToSymbol(d_force, &F, sizeof(float));
    
    compute_section_properties();
    update_material_properties();
}

static void step_simulation()
{
    cudaMemcpyToSymbol(d_force, &g_force, sizeof(float));
    
    int threads = 64;
    int blocks = (N_NODES + threads - 1) / threads;
    compute_timoshenko<<<blocks, threads>>>(N_NODES);
    cudaDeviceSynchronize();
    
    cudaMemcpyFromSymbol(g_w_host, d_w, N_NODES * sizeof(float));
    cudaMemcpyFromSymbol(g_w_bend_host, d_w_bend, N_NODES * sizeof(float));
    cudaMemcpyFromSymbol(g_w_shear_host, d_w_shear, N_NODES * sizeof(float));
    cudaMemcpyFromSymbol(g_sigma_host, d_sigma, N_NODES * sizeof(float));
    cudaMemcpyFromSymbol(&g_w_tip, d_w_tip, sizeof(float));
    cudaMemcpyFromSymbol(&g_w_tip_bend, d_w_tip_bend, sizeof(float));
    cudaMemcpyFromSymbol(&g_w_tip_shear, d_w_tip_shear, sizeof(float));
    cudaMemcpyFromSymbol(&g_sigma_max, d_sigma_max, sizeof(float));
    cudaMemcpyFromSymbol(&g_stress_ratio, d_stress_ratio, sizeof(float));
    cudaMemcpyFromSymbol(&g_shear_fraction, d_shear_fraction, sizeof(float));
}

// ---------------- OpenGL rendering ----------------

static void get_stress_color(float ratio, float col[3])
{
    ratio = fabsf(ratio);
    
    if (ratio < 0.5f) {
        float t = ratio * 2.0f;
        col[0] = t;
        col[1] = 0.8f;
        col[2] = 0.2f * (1.0f - t);
    } else if (ratio < 1.0f) {
        float t = (ratio - 0.5f) * 2.0f;
        col[0] = 1.0f;
        col[1] = 0.8f * (1.0f - t);
        col[2] = 0.0f;
    } else {
        col[0] = 1.0f;
        col[1] = 0.0f;
        col[2] = 0.5f;
    }
}

static void draw_beam()
{
    float x_fixed = -0.70f;
    float beam_screen_len = 1.2f;
    float beam_screen_height = 0.04f * (g_beam_height / 0.01f);
    
    // Clamp visual height
    if (beam_screen_height > 0.25f) beam_screen_height = 0.25f;
    
    float deform_scale = 30.0f;
    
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
    
    // Neutral axis (undeformed)
    glColor3f(0.4f, 0.4f, 0.5f);
    glEnable(GL_LINE_STIPPLE);
    glLineStipple(2, 0x00FF);
    glBegin(GL_LINES);
        glVertex2f(x_fixed, 0.0f);
        glVertex2f(x_fixed + beam_screen_len, 0.0f);
    glEnd();
    glDisable(GL_LINE_STIPPLE);
    
    float dx = beam_screen_len / (float)(N_NODES - 1);
    
    float yield_stress;
    switch (g_material) {
        case 0: yield_stress = yield_steel; break;
        case 1: yield_stress = yield_aluminum; break;
        case 2: yield_stress = yield_bone; break;
        default: yield_stress = yield_steel;
    }
    
    // Draw beam with stress coloring
    for (int i = 0; i < N_NODES - 1; i++) {
        float x0 = x_fixed + i * dx;
        float x1 = x_fixed + (i + 1) * dx;
        float w0 = g_w_host[i] * deform_scale;
        float w1 = g_w_host[i + 1] * deform_scale;
        
        // Clamp
        if (w0 > 0.4f) w0 = 0.4f;
        if (w0 < -0.4f) w0 = -0.4f;
        if (w1 > 0.4f) w1 = 0.4f;
        if (w1 < -0.4f) w1 = -0.4f;
        
        float stress_ratio = fabsf(g_sigma_host[i]) / yield_stress;
        float col[3];
        get_stress_color(stress_ratio, col);
        
        glColor3f(col[0], col[1], col[2]);
        glBegin(GL_QUADS);
            glVertex2f(x0, -beam_screen_height + w0);
            glVertex2f(x1, -beam_screen_height + w1);
            glVertex2f(x1, beam_screen_height + w1);
            glVertex2f(x0, beam_screen_height + w0);
        glEnd();
    }
    
    // Outline
    glColor3f(0.2f, 0.2f, 0.2f);
    glLineWidth(2.0f);
    glBegin(GL_LINE_STRIP);
    for (int i = 0; i < N_NODES; i++) {
        float x = x_fixed + i * dx;
        float w = g_w_host[i] * deform_scale;
        if (w > 0.4f) w = 0.4f;
        if (w < -0.4f) w = -0.4f;
        glVertex2f(x, beam_screen_height + w);
    }
    glEnd();
    glBegin(GL_LINE_STRIP);
    for (int i = 0; i < N_NODES; i++) {
        float x = x_fixed + i * dx;
        float w = g_w_host[i] * deform_scale;
        if (w > 0.4f) w = 0.4f;
        if (w < -0.4f) w = -0.4f;
        glVertex2f(x, -beam_screen_height + w);
    }
    glEnd();
    
    // Force arrow
    if (fabsf(g_force) > 1.0f) {
        float tip_x = x_fixed + beam_screen_len;
        float tip_w = g_w_host[N_NODES - 1] * deform_scale;
        if (tip_w > 0.4f) tip_w = 0.4f;
        if (tip_w < -0.4f) tip_w = -0.4f;
        
        float arrow_len = 0.1f * (g_force / g_force_max);
        
        if (g_force > 0) {
            glColor3f(1.0f, 0.4f, 0.2f);
            glLineWidth(3.0f);
            glBegin(GL_LINES);
                glVertex2f(tip_x, tip_w + 0.18f);
                glVertex2f(tip_x, tip_w + 0.18f - arrow_len);
            glEnd();
            glBegin(GL_TRIANGLES);
                glVertex2f(tip_x, tip_w + beam_screen_height + 0.02f);
                glVertex2f(tip_x - 0.02f, tip_w + beam_screen_height + 0.06f);
                glVertex2f(tip_x + 0.02f, tip_w + beam_screen_height + 0.06f);
            glEnd();
        } else {
            glColor3f(0.2f, 0.6f, 1.0f);
            glLineWidth(3.0f);
            glBegin(GL_LINES);
                glVertex2f(tip_x, tip_w - 0.18f);
                glVertex2f(tip_x, tip_w - 0.18f - arrow_len);
            glEnd();
            glBegin(GL_TRIANGLES);
                glVertex2f(tip_x, tip_w - beam_screen_height - 0.02f);
                glVertex2f(tip_x - 0.02f, tip_w - beam_screen_height - 0.06f);
                glVertex2f(tip_x + 0.02f, tip_w - beam_screen_height - 0.06f);
            glEnd();
        }
    }
    
    // Draw deflection decomposition below beam
    float decomp_y = -0.55f;
    float decomp_scale = 15.0f;
    
    // Bending component (blue)
    glColor3f(0.3f, 0.5f, 0.9f);
    glLineWidth(2.0f);
    glBegin(GL_LINE_STRIP);
    for (int i = 0; i < N_NODES; i++) {
        float x = x_fixed + i * dx;
        float wb = g_w_bend_host[i] * decomp_scale;
        if (wb > 0.15f) wb = 0.15f;
        if (wb < -0.15f) wb = -0.15f;
        glVertex2f(x, decomp_y + wb);
    }
    glEnd();
    
    // Shear component (orange)
    glColor3f(1.0f, 0.6f, 0.2f);
    glBegin(GL_LINE_STRIP);
    for (int i = 0; i < N_NODES; i++) {
        float x = x_fixed + i * dx;
        float ws = g_w_shear_host[i] * decomp_scale;
        if (ws > 0.15f) ws = 0.15f;
        if (ws < -0.15f) ws = -0.15f;
        glVertex2f(x, decomp_y + ws);
    }
    glEnd();
    
    // Baseline
    glColor3f(0.3f, 0.3f, 0.3f);
    glLineWidth(1.0f);
    glBegin(GL_LINES);
        glVertex2f(x_fixed, decomp_y);
        glVertex2f(x_fixed + beam_screen_len, decomp_y);
    glEnd();
    
    // Labels
    glColor3f(0.3f, 0.5f, 0.9f);
    glRasterPos2f(x_fixed + beam_screen_len + 0.02f, decomp_y + 0.06f);
    const char* bl = "bend";
    for (const char* c = bl; *c; ++c)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
    
    glColor3f(1.0f, 0.6f, 0.2f);
    glRasterPos2f(x_fixed + beam_screen_len + 0.02f, decomp_y - 0.02f);
    const char* sl = "shear";
    for (const char* c = sl; *c; ++c)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
}

static void draw_shear_bar()
{
    // Horizontal bar showing shear fraction
    float bar_x = -0.70f;
    float bar_y = -0.78f;
    float bar_w = 0.8f;
    float bar_h = 0.03f;
    
    // Background
    glColor3f(0.15f, 0.15f, 0.15f);
    glBegin(GL_QUADS);
        glVertex2f(bar_x, bar_y - bar_h);
        glVertex2f(bar_x + bar_w, bar_y - bar_h);
        glVertex2f(bar_x + bar_w, bar_y + bar_h);
        glVertex2f(bar_x, bar_y + bar_h);
    glEnd();
    
    // Bending portion (blue)
    float bend_frac = 1.0f - g_shear_fraction;
    glColor3f(0.3f, 0.5f, 0.9f);
    glBegin(GL_QUADS);
        glVertex2f(bar_x + 0.002f, bar_y - bar_h + 0.002f);
        glVertex2f(bar_x + bar_w * bend_frac, bar_y - bar_h + 0.002f);
        glVertex2f(bar_x + bar_w * bend_frac, bar_y + bar_h - 0.002f);
        glVertex2f(bar_x + 0.002f, bar_y + bar_h - 0.002f);
    glEnd();
    
    // Shear portion (orange)
    glColor3f(1.0f, 0.6f, 0.2f);
    glBegin(GL_QUADS);
        glVertex2f(bar_x + bar_w * bend_frac, bar_y - bar_h + 0.002f);
        glVertex2f(bar_x + bar_w - 0.002f, bar_y - bar_h + 0.002f);
        glVertex2f(bar_x + bar_w - 0.002f, bar_y + bar_h - 0.002f);
        glVertex2f(bar_x + bar_w * bend_frac, bar_y + bar_h - 0.002f);
    glEnd();
    
    // Outline
    glColor3f(0.5f, 0.5f, 0.5f);
    glLineWidth(1.0f);
    glBegin(GL_LINE_LOOP);
        glVertex2f(bar_x, bar_y - bar_h);
        glVertex2f(bar_x + bar_w, bar_y - bar_h);
        glVertex2f(bar_x + bar_w, bar_y + bar_h);
        glVertex2f(bar_x, bar_y + bar_h);
    glEnd();
    
    // Labels
    char buf[64];
    glColor3f(0.3f, 0.5f, 0.9f);
    sprintf(buf, "Bending: %.0f%%", (1.0f - g_shear_fraction) * 100.0f);
    glRasterPos2f(bar_x, bar_y + bar_h + 0.03f);
    for (char* c = buf; *c; ++c)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
    
    glColor3f(1.0f, 0.6f, 0.2f);
    sprintf(buf, "Shear: %.0f%%", g_shear_fraction * 100.0f);
    glRasterPos2f(bar_x + bar_w * 0.6f, bar_y + bar_h + 0.03f);
    for (char* c = buf; *c; ++c)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
}

static void draw_stress_bar()
{
    float bar_x = 0.75f;
    float bar_w = 0.035f;
    float bar_h = 0.4f;
    
    glColor3f(0.15f, 0.15f, 0.15f);
    glBegin(GL_QUADS);
        glVertex2f(bar_x - bar_w, -bar_h);
        glVertex2f(bar_x + bar_w, -bar_h);
        glVertex2f(bar_x + bar_w, bar_h);
        glVertex2f(bar_x - bar_w, bar_h);
    glEnd();
    
    float fill = g_stress_ratio;
    if (fill > 1.2f) fill = 1.2f;
    float fill_h = fill * bar_h;
    
    float col[3];
    get_stress_color(g_stress_ratio, col);
    
    glBegin(GL_QUADS);
        glColor3f(0.2f, 0.5f, 0.2f);
        glVertex2f(bar_x - bar_w + 0.003f, 0.0f);
        glVertex2f(bar_x + bar_w - 0.003f, 0.0f);
        glColor3f(col[0], col[1], col[2]);
        glVertex2f(bar_x + bar_w - 0.003f, fill_h);
        glVertex2f(bar_x - bar_w + 0.003f, fill_h);
    glEnd();
    
    glColor3f(1.0f, 1.0f, 1.0f);
    glLineWidth(2.0f);
    glBegin(GL_LINES);
        glVertex2f(bar_x - bar_w - 0.015f, bar_h);
        glVertex2f(bar_x + bar_w + 0.015f, bar_h);
    glEnd();
    
    glColor3f(0.6f, 0.6f, 0.6f);
    glLineWidth(1.0f);
    glBegin(GL_LINE_LOOP);
        glVertex2f(bar_x - bar_w, -bar_h);
        glVertex2f(bar_x + bar_w, -bar_h);
        glVertex2f(bar_x + bar_w, bar_h);
        glVertex2f(bar_x - bar_w, bar_h);
    glEnd();
    
    glColor3f(0.7f, 0.7f, 0.7f);
    glRasterPos2f(bar_x - 0.05f, bar_h + 0.03f);
    const char* yl = "YIELD";
    for (const char* c = yl; *c; ++c)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
}

static void draw_info()
{
    char buf[128];
    float x = -0.98f;
    float y = 0.92f;
    float dy = -0.05f;
    
    // Title
    glColor3f(0.9f, 0.7f, 0.3f);
    glRasterPos2f(x, y); y += dy;
    const char* title = "TIMOSHENKO BEAM";
    for (const char* c = title; *c; ++c)
        glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    // Material
    glColor3f(0.8f, 0.8f, 0.5f);
    sprintf(buf, "Material: %s", mat_names[g_material]);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    // Moduli
    float E_GPa, G_GPa;
    switch (g_material) {
        case 0: E_GPa = E_steel / 1.0e9f; break;
        case 1: E_GPa = E_aluminum / 1.0e9f; break;
        case 2: E_GPa = E_bone / 1.0e9f; break;
        default: E_GPa = 0.0f;
    }
    G_GPa = g_G / 1.0e9f;
    
    glColor3f(0.6f, 0.6f, 0.6f);
    sprintf(buf, "E=%.0f GPa, G=%.1f GPa", E_GPa, G_GPa);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    y += dy * 0.3f;
    
    // Section
    sprintf(buf, "Section: %.0f x %.0f mm", 
            g_beam_width * 1000.0f, g_beam_height * 1000.0f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    // Slenderness - THIS IS THE KEY
    if (g_slenderness > 20.0f) {
        glColor3f(0.4f, 0.8f, 0.4f);
        sprintf(buf, "L/h = %.1f (slender - E-B valid)", g_slenderness);
    } else if (g_slenderness > 10.0f) {
        glColor3f(0.9f, 0.9f, 0.3f);
        sprintf(buf, "L/h = %.1f (moderate - shear matters)", g_slenderness);
    } else {
        glColor3f(1.0f, 0.5f, 0.3f);
        sprintf(buf, "L/h = %.1f (STUBBY - shear dominates!)", g_slenderness);
    }
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    y += dy * 0.3f;
    
    // Force
    glColor3f(0.7f, 0.7f, 0.7f);
    sprintf(buf, "P = %.0f N", g_force);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    y += dy * 0.3f;
    
    // Deflections
    glColor3f(0.8f, 0.8f, 0.8f);
    sprintf(buf, "Tip deflection: %.3f mm", g_w_tip * 1000.0f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    glColor3f(0.3f, 0.5f, 0.9f);
    sprintf(buf, "  Bending: %.3f mm", g_w_tip_bend * 1000.0f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    glColor3f(1.0f, 0.6f, 0.2f);
    sprintf(buf, "  Shear:   %.3f mm", g_w_tip_shear * 1000.0f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    y += dy * 0.3f;
    
    // Stress
    glColor3f(0.8f, 0.8f, 0.8f);
    sprintf(buf, "Max stress: %.1f MPa", g_sigma_max / 1.0e6f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    // Controls
    glColor3f(0.5f, 0.5f, 0.5f);
    glRasterPos2f(-0.98f, -0.92f);
    const char* hint = "1/2/3: material | Drag: force | Up/Down: height | R: reset";
    for (const char* c = hint; *c; ++c)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
}

static void display_func()
{
    glClear(GL_COLOR_BUFFER_BIT);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    
    draw_beam();
    draw_shear_bar();
    draw_stress_bar();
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

static void update_force_from_mouse(int my)
{
    float ndc_y = 1.0f - 2.0f * (float)my / (float)g_win_h;
    g_force = -ndc_y * g_force_max;
}

static void mouse_func(int button, int state, int x, int y)
{
    (void)x;
    g_mouse_y = y;
    
    if (button == GLUT_LEFT_BUTTON) {
        g_left_down = (state == GLUT_DOWN);
        if (g_left_down) update_force_from_mouse(y);
        else g_force = 0.0f;
    }
}

static void motion_func(int x, int y)
{
    (void)x;
    if (g_left_down) update_force_from_mouse(y);
}

static void keyboard_func(unsigned char key, int x, int y)
{
    (void)x; (void)y;
    
    if (key == 27 || key == 'q' || key == 'Q') {
        cudaDeviceReset();
        std::exit(0);
    }
    
    if (key == 'r' || key == 'R') {
        g_force = 0.0f;
        g_beam_height = 0.01f;
        init_cuda_state();
    }
    
    if (key == '1') { g_material = 0; update_material_properties(); }
    if (key == '2') { g_material = 1; update_material_properties(); }
    if (key == '3') { g_material = 2; update_material_properties(); }
}

static void special_func(int key, int x, int y)
{
    (void)x; (void)y;
    
    if (key == GLUT_KEY_UP) {
        g_beam_height += g_height_step;
        if (g_beam_height > g_height_max) g_beam_height = g_height_max;
        compute_section_properties();
    }
    if (key == GLUT_KEY_DOWN) {
        g_beam_height -= g_height_step;
        if (g_beam_height < g_height_min) g_beam_height = g_height_min;
        compute_section_properties();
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
    printf("Timoshenko Beam Simulator\n");
    printf("  CUDA CC 1.1 backend + OpenGL frontend\n");
    printf("  Includes shear deformation\n");
    printf("\n");
    printf("Key insight:\n");
    printf("  Euler-Bernoulli assumes shear deformation is negligible.\n");
    printf("  Timoshenko adds w_shear = PL / (kappa * G * A)\n");
    printf("  For stubby beams (L/h < 10), shear can be 10-20%% of deflection!\n");
    printf("\n");
    printf("Materials:\n");
    printf("  1: Steel (E=200 GPa, G=77 GPa)\n");
    printf("  2: Aluminum (E=69 GPa, G=26 GPa)\n");
    printf("  3: Cortical Bone (E=17 GPa, G=6.5 GPa)\n");
    printf("\n");
    printf("Controls:\n");
    printf("  1/2/3: select material\n");
    printf("  Left drag: transverse load at tip\n");
    printf("  Up/Down: beam height (watch shear fraction change!)\n");
    printf("  R: reset\n");
    printf("  Q/ESC: quit\n");
    printf("\n");
    
    // Initialize section properties before printing
    g_I = (g_beam_width * g_beam_height * g_beam_height * g_beam_height) / 12.0f;
    g_slenderness = g_beam_length / g_beam_height;
    
    printf("Initial: L/h = %.1f\n", g_slenderness);
    printf("Try increasing height to see shear contribution grow.\n");
    
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("Timoshenko Beam - Shear Deformation");
    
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
