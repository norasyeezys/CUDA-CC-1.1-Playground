// beam_combined_cuda_gl.cu
//
// Combined axial + bending loading on a cantilever beam.
// CUDA CC 1.1 backend + immediate-mode OpenGL frontend.
//
// Physics:
//   Stress at any point in cross-section:
//     sigma(y) = N/A + M*y/I
//
//   Where:
//     N = axial force (+ = tension, - = compression)
//     M = bending moment
//     y = distance from neutral axis (+ = top fiber)
//     A = cross-section area
//     I = second moment of area
//
//   Top fiber (y = +c):  sigma_top = N/A + M*c/I
//   Bot fiber (y = -c):  sigma_bot = N/A - M*c/I
//
//   Neutral axis shifts when N != 0:
//     y_na = -N*I / (M*A)   (where sigma = 0)
//
// Real-world relevance:
//   - Spear thrust: axial compression + bending from off-center grip
//   - Parry: transverse load + axial tension from muscle
//   - The humerus never sees pure loading
//
// Controls:
//   Left mouse drag vertical: transverse load P (bending)
//   Right mouse drag vertical: axial load N (tension/compression)
//   1 / 2 / 3: select material
//   Up / Down arrows: change beam height
//   R: reset
//   Q / ESC: quit
//
// Build:
//   nvcc -arch=sm_11 -c beam_combined_cuda_gl.cu -o beam_combined_cuda_gl.o
//   g++ beam_combined_cuda_gl.o -o beam_combined \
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
static const float E_steel     = 200.0e9f;
static const float nu_steel    = 0.30f;
static const float yield_steel_t = 250.0e6f;  // tension yield
static const float yield_steel_c = 250.0e6f;  // compression yield (same for steel)

// Aluminum 6061-T6
static const float E_aluminum     = 69.0e9f;
static const float nu_aluminum    = 0.33f;
static const float yield_aluminum_t = 276.0e6f;
static const float yield_aluminum_c = 276.0e6f;

// Cortical bone - ASYMMETRIC YIELD
static const float E_bone     = 17.0e9f;
static const float nu_bone    = 0.30f;
static const float yield_bone_t = 130.0e6f;   // tension yield (weaker!)
static const float yield_bone_c = 190.0e6f;   // compression yield (stronger)

static const char* mat_names[3] = { "Steel", "Aluminum 6061", "Cortical Bone" };

// ---------------- Beam geometry ----------------

static const float g_beam_length = 0.3f;        // m (300mm)
static const float g_beam_width  = 0.01f;       // m (10mm)
static float g_beam_height = 0.015f;            // m (15mm) - start thicker to show effect

static const float g_height_min  = 0.005f;
static const float g_height_max  = 0.04f;
static const float g_height_step = 0.001f;

// Shear correction (Timoshenko)
static const float g_kappa = 5.0f / 6.0f;

// ---------------- Discretization ----------------

static const int N_NODES = 64;
static const int N_DEPTH = 32;  // points through depth for stress visualization

// ---------------- Device state ----------------

__device__ float d_P;               // transverse load at tip (N)
__device__ float d_N;               // axial load (N), + = tension
__device__ float d_E;
__device__ float d_G;
__device__ float d_yield_t;         // tension yield
__device__ float d_yield_c;         // compression yield
__device__ float d_length;
__device__ float d_I;
__device__ float d_A;
__device__ float d_c;               // half-height
__device__ float d_kappa;

// Per-node outputs
__device__ float d_w[N_NODES];              // deflection
__device__ float d_axial_disp[N_NODES];     // axial displacement
__device__ float d_sigma_top[N_NODES];      // stress at top fiber
__device__ float d_sigma_bot[N_NODES];      // stress at bottom fiber
__device__ float d_M[N_NODES];              // bending moment

// Scalar outputs
__device__ float d_w_tip;
__device__ float d_axial_tip;
__device__ float d_sigma_top_root;      // top fiber stress at root
__device__ float d_sigma_bot_root;      // bottom fiber stress at root
__device__ float d_neutral_axis_y;      // shifted neutral axis position at root
__device__ float d_yield_ratio_top;     // |sigma_top| / yield
__device__ float d_yield_ratio_bot;     // |sigma_bot| / yield

// Host copies
static int   g_material = 0;
static float g_P = 0.0f;            // transverse load
static float g_N = 0.0f;            // axial load
static float g_w_tip = 0.0f;
static float g_axial_tip = 0.0f;
static float g_sigma_top_root = 0.0f;
static float g_sigma_bot_root = 0.0f;
static float g_neutral_axis_y = 0.0f;
static float g_yield_ratio_top = 0.0f;
static float g_yield_ratio_bot = 0.0f;
static float g_I = 0.0f;
static float g_A = 0.0f;
static float g_G = 0.0f;

static float g_w_host[N_NODES];
static float g_axial_host[N_NODES];
static float g_sigma_top_host[N_NODES];
static float g_sigma_bot_host[N_NODES];
static float g_M_host[N_NODES];

static const float g_P_max = 500.0f;    // transverse load range
static const float g_N_max = 20000.0f;  // axial load range (larger, since A is larger than c)

// Window
static int g_win_w = 1200;
static int g_win_h = 750;

// Mouse
static bool g_left_down = false;
static bool g_right_down = false;
static int  g_mouse_x = 0;
static int  g_mouse_y = 0;

// ---------------- CUDA kernel ----------------

__global__ void compute_combined(int n_nodes)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_nodes) return;
    
    float P = d_P;          // transverse
    float N = d_N;          // axial
    float L = d_length;
    float E = d_E;
    float G = d_G;
    float I = d_I;
    float A = d_A;
    float c = d_c;
    float kappa = d_kappa;
    float Y_t = d_yield_t;
    float Y_c = d_yield_c;
    
    // Position along beam
    float x = (float)idx / (float)(n_nodes - 1) * L;
    
    // === Bending deflection (Timoshenko) ===
    float EI = E * I;
    float kGA = kappa * G * A;
    float w_bend = (P * x * x / (6.0f * EI)) * (3.0f * L - x);
    float w_shear = (P * x) / kGA;
    float w = w_bend + w_shear;
    
    // === Axial displacement ===
    // u(x) = Nx / (EA)  (linear, assuming uniform axial load)
    float EA = E * A;
    float u = N * x / EA;
    
    // === Bending moment ===
    float M = P * (L - x);
    
    // === Combined stress at top and bottom fibers ===
    // sigma(y) = N/A + M*y/I
    // Top fiber: y = +c
    // Bot fiber: y = -c
    float sigma_axial = N / A;
    float sigma_bend_top = M * c / I;
    float sigma_bend_bot = -M * c / I;
    
    float sigma_top = sigma_axial + sigma_bend_top;
    float sigma_bot = sigma_axial + sigma_bend_bot;
    
    d_w[idx] = w;
    d_axial_disp[idx] = u;
    d_sigma_top[idx] = sigma_top;
    d_sigma_bot[idx] = sigma_bot;
    d_M[idx] = M;
    
    // Root node computes scalars
    if (idx == 0) {
        // Tip deflections
        d_w_tip = (P * L * L * L) / (3.0f * EI) + (P * L) / kGA;
        d_axial_tip = N * L / EA;
        
        // Root stresses (where M is maximum)
        float M_root = P * L;
        float sigma_ax = N / A;
        float sigma_b_top = M_root * c / I;
        float sigma_b_bot = -M_root * c / I;
        
        d_sigma_top_root = sigma_ax + sigma_b_top;
        d_sigma_bot_root = sigma_ax + sigma_b_bot;
        
        // Neutral axis location at root (where sigma = 0)
        // sigma(y) = N/A + M*y/I = 0
        // y = -N*I / (M*A)
        if (fabsf(M_root) > 1.0f) {
            d_neutral_axis_y = -N * I / (M_root * A);
        } else {
            d_neutral_axis_y = 0.0f;  // pure axial, NA undefined
        }
        
        // Yield ratios - check against appropriate yield (tension vs compression)
        float ratio_top, ratio_bot;
        
        if (d_sigma_top_root >= 0.0f) {
            ratio_top = d_sigma_top_root / Y_t;  // tension
        } else {
            ratio_top = -d_sigma_top_root / Y_c;  // compression
        }
        
        if (d_sigma_bot_root >= 0.0f) {
            ratio_bot = d_sigma_bot_root / Y_t;
        } else {
            ratio_bot = -d_sigma_bot_root / Y_c;
        }
        
        d_yield_ratio_top = ratio_top;
        d_yield_ratio_bot = ratio_bot;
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
    
    float kappa = g_kappa;
    cudaMemcpyToSymbol(d_kappa, &kappa, sizeof(float));
}

static void update_material_properties()
{
    float E, nu, Y_t, Y_c;
    
    switch (g_material) {
        case 0: 
            E = E_steel; nu = nu_steel; 
            Y_t = yield_steel_t; Y_c = yield_steel_c; 
            break;
        case 1: 
            E = E_aluminum; nu = nu_aluminum; 
            Y_t = yield_aluminum_t; Y_c = yield_aluminum_c; 
            break;
        case 2: 
            E = E_bone; nu = nu_bone; 
            Y_t = yield_bone_t; Y_c = yield_bone_c; 
            break;
        default: 
            E = E_steel; nu = nu_steel; 
            Y_t = yield_steel_t; Y_c = yield_steel_c;
    }
    
    g_G = E / (2.0f * (1.0f + nu));
    
    cudaMemcpyToSymbol(d_E, &E, sizeof(float));
    cudaMemcpyToSymbol(d_G, &g_G, sizeof(float));
    cudaMemcpyToSymbol(d_yield_t, &Y_t, sizeof(float));
    cudaMemcpyToSymbol(d_yield_c, &Y_c, sizeof(float));
}

static void init_cuda_state()
{
    g_P = 0.0f;
    g_N = 0.0f;
    g_w_tip = 0.0f;
    g_axial_tip = 0.0f;
    g_sigma_top_root = 0.0f;
    g_sigma_bot_root = 0.0f;
    g_neutral_axis_y = 0.0f;
    g_yield_ratio_top = 0.0f;
    g_yield_ratio_bot = 0.0f;
    
    for (int i = 0; i < N_NODES; i++) {
        g_w_host[i] = 0.0f;
        g_axial_host[i] = 0.0f;
        g_sigma_top_host[i] = 0.0f;
        g_sigma_bot_host[i] = 0.0f;
        g_M_host[i] = 0.0f;
    }
    
    float L = g_beam_length;
    cudaMemcpyToSymbol(d_length, &L, sizeof(float));
    
    float zero = 0.0f;
    cudaMemcpyToSymbol(d_P, &zero, sizeof(float));
    cudaMemcpyToSymbol(d_N, &zero, sizeof(float));
    
    compute_section_properties();
    update_material_properties();
}

static void step_simulation()
{
    cudaMemcpyToSymbol(d_P, &g_P, sizeof(float));
    cudaMemcpyToSymbol(d_N, &g_N, sizeof(float));
    
    int threads = 64;
    int blocks = (N_NODES + threads - 1) / threads;
    compute_combined<<<blocks, threads>>>(N_NODES);
    cudaDeviceSynchronize();
    
    cudaMemcpyFromSymbol(g_w_host, d_w, N_NODES * sizeof(float));
    cudaMemcpyFromSymbol(g_axial_host, d_axial_disp, N_NODES * sizeof(float));
    cudaMemcpyFromSymbol(g_sigma_top_host, d_sigma_top, N_NODES * sizeof(float));
    cudaMemcpyFromSymbol(g_sigma_bot_host, d_sigma_bot, N_NODES * sizeof(float));
    cudaMemcpyFromSymbol(g_M_host, d_M, N_NODES * sizeof(float));
    
    cudaMemcpyFromSymbol(&g_w_tip, d_w_tip, sizeof(float));
    cudaMemcpyFromSymbol(&g_axial_tip, d_axial_tip, sizeof(float));
    cudaMemcpyFromSymbol(&g_sigma_top_root, d_sigma_top_root, sizeof(float));
    cudaMemcpyFromSymbol(&g_sigma_bot_root, d_sigma_bot_root, sizeof(float));
    cudaMemcpyFromSymbol(&g_neutral_axis_y, d_neutral_axis_y, sizeof(float));
    cudaMemcpyFromSymbol(&g_yield_ratio_top, d_yield_ratio_top, sizeof(float));
    cudaMemcpyFromSymbol(&g_yield_ratio_bot, d_yield_ratio_bot, sizeof(float));
}

// ---------------- OpenGL rendering ----------------

static void get_stress_color(float sigma, float Y_t, float Y_c, float col[3])
{
    // Tension = blue tones, Compression = red/orange tones
    float ratio;
    
    if (sigma >= 0.0f) {
        // Tension
        ratio = sigma / Y_t;
        if (ratio < 0.5f) {
            col[0] = 0.2f;
            col[1] = 0.4f + 0.4f * (ratio * 2.0f);
            col[2] = 0.6f + 0.4f * (ratio * 2.0f);
        } else if (ratio < 1.0f) {
            float t = (ratio - 0.5f) * 2.0f;
            col[0] = 0.2f + 0.3f * t;
            col[1] = 0.8f - 0.3f * t;
            col[2] = 1.0f;
        } else {
            col[0] = 0.8f;
            col[1] = 0.2f;
            col[2] = 1.0f;  // magenta = yielded in tension
        }
    } else {
        // Compression
        ratio = -sigma / Y_c;
        if (ratio < 0.5f) {
            col[0] = 0.6f + 0.4f * (ratio * 2.0f);
            col[1] = 0.4f + 0.2f * (ratio * 2.0f);
            col[2] = 0.2f;
        } else if (ratio < 1.0f) {
            float t = (ratio - 0.5f) * 2.0f;
            col[0] = 1.0f;
            col[1] = 0.6f - 0.4f * t;
            col[2] = 0.2f - 0.2f * t;
        } else {
            col[0] = 1.0f;
            col[1] = 0.0f;
            col[2] = 0.3f;  // deep red = yielded in compression
        }
    }
}

static void draw_beam()
{
    float x_fixed = -0.55f;
    float beam_screen_len = 1.0f;
    float beam_screen_height = 0.06f * (g_beam_height / 0.015f);
    if (beam_screen_height > 0.2f) beam_screen_height = 0.2f;
    if (beam_screen_height < 0.03f) beam_screen_height = 0.03f;
    
    float deform_scale_w = 30.0f;       // bending
    float deform_scale_u = 500.0f;      // axial (smaller real values)
    
    // Get yield stresses for coloring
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
    
    // Undeformed neutral axis
    glColor3f(0.35f, 0.35f, 0.4f);
    glEnable(GL_LINE_STIPPLE);
    glLineStipple(2, 0x00FF);
    glBegin(GL_LINES);
        glVertex2f(x_fixed, 0.0f);
        glVertex2f(x_fixed + beam_screen_len, 0.0f);
    glEnd();
    glDisable(GL_LINE_STIPPLE);
    
    float dx = beam_screen_len / (float)(N_NODES - 1);
    
    // Draw beam segments with stress gradient through depth
    for (int i = 0; i < N_NODES - 1; i++) {
        float x0_base = x_fixed + i * dx;
        float x1_base = x_fixed + (i + 1) * dx;
        
        // Axial displacement shifts x position
        float u0 = g_axial_host[i] * deform_scale_u;
        float u1 = g_axial_host[i + 1] * deform_scale_u;
        
        // Clamp axial
        if (u0 > 0.15f) u0 = 0.15f;
        if (u0 < -0.15f) u0 = -0.15f;
        if (u1 > 0.15f) u1 = 0.15f;
        if (u1 < -0.15f) u1 = -0.15f;
        
        float x0 = x0_base + u0;
        float x1 = x1_base + u1;
        
        // Bending deflection
        float w0 = g_w_host[i] * deform_scale_w;
        float w1 = g_w_host[i + 1] * deform_scale_w;
        
        if (w0 > 0.35f) w0 = 0.35f;
        if (w0 < -0.35f) w0 = -0.35f;
        if (w1 > 0.35f) w1 = 0.35f;
        if (w1 < -0.35f) w1 = -0.35f;
        
        // Draw with vertical gradient showing stress distribution
        // Top fiber stress vs bottom fiber stress
        float sigma_top = g_sigma_top_host[i];
        float sigma_bot = g_sigma_bot_host[i];
        
        float col_top[3], col_bot[3];
        get_stress_color(sigma_top, Y_t, Y_c, col_top);
        get_stress_color(sigma_bot, Y_t, Y_c, col_bot);
        
        glBegin(GL_QUADS);
            // Bottom vertices
            glColor3f(col_bot[0], col_bot[1], col_bot[2]);
            glVertex2f(x0, -beam_screen_height + w0);
            glVertex2f(x1, -beam_screen_height + w1);
            // Top vertices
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
        float x = x_fixed + i * dx + g_axial_host[i] * deform_scale_u;
        float w = g_w_host[i] * deform_scale_w;
        if (w > 0.35f) w = 0.35f;
        if (w < -0.35f) w = -0.35f;
        glVertex2f(x, beam_screen_height + w);
    }
    glEnd();
    glBegin(GL_LINE_STRIP);
    for (int i = 0; i < N_NODES; i++) {
        float x = x_fixed + i * dx + g_axial_host[i] * deform_scale_u;
        float w = g_w_host[i] * deform_scale_w;
        if (w > 0.35f) w = 0.35f;
        if (w < -0.35f) w = -0.35f;
        glVertex2f(x, -beam_screen_height + w);
    }
    glEnd();
    
    // Draw shifted neutral axis at root (thick line segment)
    float na_y = g_neutral_axis_y;
    float na_screen = (na_y / (g_beam_height / 2.0f)) * beam_screen_height;
    if (na_screen > beam_screen_height) na_screen = beam_screen_height;
    if (na_screen < -beam_screen_height) na_screen = -beam_screen_height;
    
    if (fabsf(g_P) > 1.0f) {
        glColor3f(0.9f, 0.9f, 0.2f);
        glLineWidth(3.0f);
        glBegin(GL_LINES);
            glVertex2f(x_fixed, na_screen);
            glVertex2f(x_fixed + 0.15f, na_screen + g_w_host[10] * deform_scale_w * 0.3f);
        glEnd();
    }
    
    // Force arrows
    float tip_x = x_fixed + beam_screen_len + g_axial_host[N_NODES-1] * deform_scale_u;
    float tip_w = g_w_host[N_NODES - 1] * deform_scale_w;
    if (tip_w > 0.35f) tip_w = 0.35f;
    if (tip_w < -0.35f) tip_w = -0.35f;
    
    // Transverse force (vertical arrow)
    if (fabsf(g_P) > 1.0f) {
        float arrow_len = 0.12f * (g_P / g_P_max);
        
        if (g_P > 0) {
            glColor3f(1.0f, 0.4f, 0.2f);
        } else {
            glColor3f(0.2f, 0.6f, 1.0f);
        }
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
    
    // Axial force (horizontal arrow)
    if (fabsf(g_N) > 10.0f) {
        float arrow_len = 0.1f * (g_N / g_N_max);
        
        if (g_N > 0) {
            // Tension - arrow pointing right (pulling)
            glColor3f(0.3f, 0.7f, 1.0f);
            glLineWidth(3.0f);
            glBegin(GL_LINES);
                glVertex2f(tip_x + 0.03f, tip_w);
                glVertex2f(tip_x + 0.03f + arrow_len, tip_w);
            glEnd();
            glBegin(GL_TRIANGLES);
                glVertex2f(tip_x + 0.03f + arrow_len + 0.03f, tip_w);
                glVertex2f(tip_x + 0.03f + arrow_len, tip_w + 0.02f);
                glVertex2f(tip_x + 0.03f + arrow_len, tip_w - 0.02f);
            glEnd();
        } else {
            // Compression - arrow pointing left (pushing)
            glColor3f(1.0f, 0.5f, 0.2f);
            glLineWidth(3.0f);
            glBegin(GL_LINES);
                glVertex2f(tip_x + 0.03f - arrow_len, tip_w);
                glVertex2f(tip_x + 0.12f, tip_w);
            glEnd();
            glBegin(GL_TRIANGLES);
                glVertex2f(tip_x + 0.01f, tip_w);
                glVertex2f(tip_x + 0.04f, tip_w + 0.02f);
                glVertex2f(tip_x + 0.04f, tip_w - 0.02f);
            glEnd();
        }
    }
}

static void draw_stress_profile()
{
    // Draw stress distribution through depth at root
    float prof_x = 0.65f;
    float prof_w = 0.15f;
    float prof_h = 0.25f;
    
    float Y_t, Y_c;
    switch (g_material) {
        case 0: Y_t = yield_steel_t; Y_c = yield_steel_c; break;
        case 1: Y_t = yield_aluminum_t; Y_c = yield_aluminum_c; break;
        case 2: Y_t = yield_bone_t; Y_c = yield_bone_c; break;
        default: Y_t = yield_steel_t; Y_c = yield_steel_c;
    }
    
    // Background
    glColor3f(0.12f, 0.12f, 0.15f);
    glBegin(GL_QUADS);
        glVertex2f(prof_x - prof_w, -prof_h);
        glVertex2f(prof_x + prof_w, -prof_h);
        glVertex2f(prof_x + prof_w, prof_h);
        glVertex2f(prof_x - prof_w, prof_h);
    glEnd();
    
    // Center line (zero stress)
    glColor3f(0.4f, 0.4f, 0.4f);
    glBegin(GL_LINES);
        glVertex2f(prof_x, -prof_h);
        glVertex2f(prof_x, prof_h);
    glEnd();
    
    // Beam cross-section outline on left
    float beam_w = 0.03f;
    glColor3f(0.5f, 0.5f, 0.5f);
    glBegin(GL_LINE_LOOP);
        glVertex2f(prof_x - prof_w + 0.01f, -prof_h + 0.02f);
        glVertex2f(prof_x - prof_w + 0.01f + beam_w, -prof_h + 0.02f);
        glVertex2f(prof_x - prof_w + 0.01f + beam_w, prof_h - 0.02f);
        glVertex2f(prof_x - prof_w + 0.01f, prof_h - 0.02f);
    glEnd();
    
    // Stress distribution line
    // sigma(y) = N/A + M*y/I at root
    float M_root = g_P * g_beam_length;
    float c = g_beam_height / 2.0f;
    
    float stress_scale = prof_w * 0.8f / (Y_t > Y_c ? Y_t : Y_c);
    
    glLineWidth(2.0f);
    glBegin(GL_LINE_STRIP);
    for (int i = 0; i <= 20; i++) {
        float t = (float)i / 20.0f;
        float y = -c + t * 2.0f * c;  // from bottom to top
        float sigma = g_N / g_A + M_root * y / g_I;
        
        // Color based on tension/compression
        float col[3];
        get_stress_color(sigma, Y_t, Y_c, col);
        glColor3f(col[0], col[1], col[2]);
        
        float plot_y = -prof_h + t * 2.0f * prof_h;
        float plot_x = prof_x + sigma * stress_scale;
        
        // Clamp
        if (plot_x > prof_x + prof_w - 0.01f) plot_x = prof_x + prof_w - 0.01f;
        if (plot_x < prof_x - prof_w + 0.05f) plot_x = prof_x - prof_w + 0.05f;
        
        glVertex2f(plot_x, plot_y);
    }
    glEnd();
    
    // Neutral axis marker
    if (fabsf(M_root) > 1.0f) {
        float na_y = g_neutral_axis_y;
        float na_plot = (na_y / c) * prof_h;
        if (na_plot > prof_h - 0.02f) na_plot = prof_h - 0.02f;
        if (na_plot < -prof_h + 0.02f) na_plot = -prof_h + 0.02f;
        
        glColor3f(0.9f, 0.9f, 0.2f);
        glLineWidth(2.0f);
        glBegin(GL_LINES);
            glVertex2f(prof_x - 0.03f, na_plot);
            glVertex2f(prof_x + 0.03f, na_plot);
        glEnd();
        
        // NA label
        glRasterPos2f(prof_x + 0.04f, na_plot - 0.01f);
        const char* na_label = "NA";
        for (const char* ch = na_label; *ch; ++ch)
            glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *ch);
    }
    
    // Labels
    glColor3f(0.6f, 0.6f, 0.6f);
    glRasterPos2f(prof_x - 0.06f, prof_h + 0.03f);
    const char* title = "Root stress";
    for (const char* ch = title; *ch; ++ch)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *ch);
    
    glColor3f(0.4f, 0.6f, 0.9f);
    glRasterPos2f(prof_x + prof_w * 0.3f, -prof_h - 0.04f);
    const char* tl = "T";
    for (const char* ch = tl; *ch; ++ch)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *ch);
    
    glColor3f(0.9f, 0.5f, 0.3f);
    glRasterPos2f(prof_x - prof_w + 0.05f, -prof_h - 0.04f);
    const char* cl = "C";
    for (const char* ch = cl; *ch; ++ch)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *ch);
}

static void draw_yield_bars()
{
    // Two small bars showing top and bottom fiber yield ratios
    float bar_x = 0.88f;
    float bar_w = 0.025f;
    float bar_h = 0.18f;
    float bar_gap = 0.12f;
    
    // Top fiber bar (upper)
    float bar_top_y = 0.15f;
    
    glColor3f(0.12f, 0.12f, 0.15f);
    glBegin(GL_QUADS);
        glVertex2f(bar_x - bar_w, bar_top_y - bar_h);
        glVertex2f(bar_x + bar_w, bar_top_y - bar_h);
        glVertex2f(bar_x + bar_w, bar_top_y + bar_h);
        glVertex2f(bar_x - bar_w, bar_top_y + bar_h);
    glEnd();
    
    float fill_top = g_yield_ratio_top;
    if (fill_top > 1.2f) fill_top = 1.2f;
    
    float Y_t, Y_c;
    switch (g_material) {
        case 0: Y_t = yield_steel_t; Y_c = yield_steel_c; break;
        case 1: Y_t = yield_aluminum_t; Y_c = yield_aluminum_c; break;
        case 2: Y_t = yield_bone_t; Y_c = yield_bone_c; break;
        default: Y_t = yield_steel_t; Y_c = yield_steel_c;
    }
    
    float col_top[3];
    get_stress_color(g_sigma_top_root, Y_t, Y_c, col_top);
    
    glBegin(GL_QUADS);
        glColor3f(0.2f, 0.2f, 0.2f);
        glVertex2f(bar_x - bar_w + 0.003f, bar_top_y - bar_h + 0.003f);
        glVertex2f(bar_x + bar_w - 0.003f, bar_top_y - bar_h + 0.003f);
        glColor3f(col_top[0], col_top[1], col_top[2]);
        glVertex2f(bar_x + bar_w - 0.003f, bar_top_y - bar_h + fill_top * bar_h * 2.0f);
        glVertex2f(bar_x - bar_w + 0.003f, bar_top_y - bar_h + fill_top * bar_h * 2.0f);
    glEnd();
    
    // Yield line
    glColor3f(1.0f, 1.0f, 1.0f);
    glLineWidth(1.0f);
    glBegin(GL_LINES);
        glVertex2f(bar_x - bar_w - 0.01f, bar_top_y + bar_h);
        glVertex2f(bar_x + bar_w + 0.01f, bar_top_y + bar_h);
    glEnd();
    
    glColor3f(0.7f, 0.7f, 0.7f);
    glRasterPos2f(bar_x - 0.02f, bar_top_y + bar_h + 0.02f);
    const char* tl = "TOP";
    for (const char* ch = tl; *ch; ++ch)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *ch);
    
    // Bottom fiber bar (lower)
    float bar_bot_y = -0.15f;
    
    glColor3f(0.12f, 0.12f, 0.15f);
    glBegin(GL_QUADS);
        glVertex2f(bar_x - bar_w, bar_bot_y - bar_h);
        glVertex2f(bar_x + bar_w, bar_bot_y - bar_h);
        glVertex2f(bar_x + bar_w, bar_bot_y + bar_h);
        glVertex2f(bar_x - bar_w, bar_bot_y + bar_h);
    glEnd();
    
    float fill_bot = g_yield_ratio_bot;
    if (fill_bot > 1.2f) fill_bot = 1.2f;
    
    float col_bot[3];
    get_stress_color(g_sigma_bot_root, Y_t, Y_c, col_bot);
    
    glBegin(GL_QUADS);
        glColor3f(0.2f, 0.2f, 0.2f);
        glVertex2f(bar_x - bar_w + 0.003f, bar_bot_y - bar_h + 0.003f);
        glVertex2f(bar_x + bar_w - 0.003f, bar_bot_y - bar_h + 0.003f);
        glColor3f(col_bot[0], col_bot[1], col_bot[2]);
        glVertex2f(bar_x + bar_w - 0.003f, bar_bot_y - bar_h + fill_bot * bar_h * 2.0f);
        glVertex2f(bar_x - bar_w + 0.003f, bar_bot_y - bar_h + fill_bot * bar_h * 2.0f);
    glEnd();
    
    glColor3f(1.0f, 1.0f, 1.0f);
    glBegin(GL_LINES);
        glVertex2f(bar_x - bar_w - 0.01f, bar_bot_y + bar_h);
        glVertex2f(bar_x + bar_w + 0.01f, bar_bot_y + bar_h);
    glEnd();
    
    glColor3f(0.7f, 0.7f, 0.7f);
    glRasterPos2f(bar_x - 0.02f, bar_bot_y + bar_h + 0.02f);
    const char* bl = "BOT";
    for (const char* ch = bl; *ch; ++ch)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *ch);
}

static void draw_info()
{
    char buf[128];
    float x = -0.98f;
    float y = 0.92f;
    float dy = -0.045f;
    
    // Title
    glColor3f(0.9f, 0.6f, 0.3f);
    glRasterPos2f(x, y); y += dy;
    const char* title = "COMBINED LOADING";
    for (const char* ch = title; *ch; ++ch)
        glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *ch);
    
    // Material
    glColor3f(0.8f, 0.8f, 0.5f);
    sprintf(buf, "%s", mat_names[g_material]);
    glRasterPos2f(x, y); y += dy;
    for (char* ch = buf; *ch; ++ch) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *ch);
    
    // Yield info (important for bone!)
    float Y_t, Y_c;
    switch (g_material) {
        case 0: Y_t = yield_steel_t; Y_c = yield_steel_c; break;
        case 1: Y_t = yield_aluminum_t; Y_c = yield_aluminum_c; break;
        case 2: Y_t = yield_bone_t; Y_c = yield_bone_c; break;
        default: Y_t = yield_steel_t; Y_c = yield_steel_c;
    }
    
    glColor3f(0.5f, 0.5f, 0.5f);
    if (fabsf(Y_t - Y_c) > 1.0e6f) {
        glColor3f(0.9f, 0.7f, 0.4f);
        sprintf(buf, "Yield: T=%.0f / C=%.0f MPa", Y_t/1.0e6f, Y_c/1.0e6f);
    } else {
        sprintf(buf, "Yield: %.0f MPa", Y_t/1.0e6f);
    }
    glRasterPos2f(x, y); y += dy;
    for (char* ch = buf; *ch; ++ch) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *ch);
    
    y += dy * 0.3f;
    
    // Section
    glColor3f(0.6f, 0.6f, 0.6f);
    sprintf(buf, "Section: %.0f x %.0f mm", 
            g_beam_width * 1000.0f, g_beam_height * 1000.0f);
    glRasterPos2f(x, y); y += dy;
    for (char* ch = buf; *ch; ++ch) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *ch);
    
    y += dy * 0.3f;
    
    // Loads
    glColor3f(0.7f, 0.7f, 0.7f);
    sprintf(buf, "Transverse P = %.0f N", g_P);
    glRasterPos2f(x, y); y += dy;
    for (char* ch = buf; *ch; ++ch) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *ch);
    
    if (g_N >= 0) {
        glColor3f(0.4f, 0.7f, 1.0f);
        sprintf(buf, "Axial N = +%.0f N (tension)", g_N);
    } else {
        glColor3f(1.0f, 0.5f, 0.3f);
        sprintf(buf, "Axial N = %.0f N (compression)", g_N);
    }
    glRasterPos2f(x, y); y += dy;
    for (char* ch = buf; *ch; ++ch) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *ch);
    
    y += dy * 0.3f;
    
    // Deflections
    glColor3f(0.7f, 0.7f, 0.7f);
    sprintf(buf, "Tip: w=%.2f mm, u=%.3f mm", 
            g_w_tip * 1000.0f, g_axial_tip * 1000.0f);
    glRasterPos2f(x, y); y += dy;
    for (char* ch = buf; *ch; ++ch) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *ch);
    
    y += dy * 0.3f;
    
    // Root stresses
    glColor3f(0.8f, 0.8f, 0.8f);
    glRasterPos2f(x, y); y += dy;
    const char* rs = "Root stresses:";
    for (const char* ch = rs; *ch; ++ch) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *ch);
    
    // Top fiber
    if (g_sigma_top_root >= 0) {
        glColor3f(0.4f, 0.7f, 1.0f);
        sprintf(buf, "  Top: +%.1f MPa (T)", g_sigma_top_root / 1.0e6f);
    } else {
        glColor3f(1.0f, 0.5f, 0.3f);
        sprintf(buf, "  Top: %.1f MPa (C)", g_sigma_top_root / 1.0e6f);
    }
    glRasterPos2f(x, y); y += dy;
    for (char* ch = buf; *ch; ++ch) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *ch);
    
    // Bottom fiber
    if (g_sigma_bot_root >= 0) {
        glColor3f(0.4f, 0.7f, 1.0f);
        sprintf(buf, "  Bot: +%.1f MPa (T)", g_sigma_bot_root / 1.0e6f);
    } else {
        glColor3f(1.0f, 0.5f, 0.3f);
        sprintf(buf, "  Bot: %.1f MPa (C)", g_sigma_bot_root / 1.0e6f);
    }
    glRasterPos2f(x, y); y += dy;
    for (char* ch = buf; *ch; ++ch) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *ch);
    
    // Neutral axis shift
    if (fabsf(g_P) > 1.0f && fabsf(g_N) > 10.0f) {
        glColor3f(0.9f, 0.9f, 0.3f);
        sprintf(buf, "  NA shift: %.2f mm", g_neutral_axis_y * 1000.0f);
        glRasterPos2f(x, y); y += dy;
        for (char* ch = buf; *ch; ++ch) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *ch);
    }
    
    // Yield warnings
    float max_ratio = (g_yield_ratio_top > g_yield_ratio_bot) ? 
                       g_yield_ratio_top : g_yield_ratio_bot;
    
    if (max_ratio > 1.0f) {
        glColor3f(1.0f, 0.2f, 0.4f);
        const char* which = (g_yield_ratio_top > g_yield_ratio_bot) ? "TOP" : "BOT";
        sprintf(buf, "*** %s FIBER YIELDED ***", which);
        glRasterPos2f(x, y);
        for (char* ch = buf; *ch; ++ch) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *ch);
    }
    
    // Controls
    glColor3f(0.5f, 0.5f, 0.5f);
    glRasterPos2f(-0.98f, -0.90f);
    const char* h1 = "Drag: up/down=bending, left/right=axial";
    for (const char* ch = h1; *ch; ++ch)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *ch);
    
    glRasterPos2f(-0.98f, -0.95f);
    const char* h2 = "1/2/3: material | Up/Down: height | R: reset";
    for (const char* ch = h2; *ch; ++ch)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *ch);
}

static void display_func()
{
    glClear(GL_COLOR_BUFFER_BIT);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    
    draw_beam();
    draw_stress_profile();
    draw_yield_bars();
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
        // Vertical = transverse load (bending)
        float ndc_y = 1.0f - 2.0f * (float)y / (float)g_win_h;
        g_P = -ndc_y * g_P_max;
        
        // Horizontal = axial load (right = tension, left = compression)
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
        g_P = 0.0f;
        g_N = 0.0f;
        g_beam_height = 0.015f;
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
    printf("Combined Loading Beam Simulator\n");
    printf("  CUDA CC 1.1 backend + OpenGL frontend\n");
    printf("  Axial + bending superposition\n");
    printf("\n");
    printf("Key insight:\n");
    printf("  sigma(y) = N/A + M*y/I\n");
    printf("  Axial load shifts the neutral axis!\n");
    printf("  One surface may yield before the other.\n");
    printf("\n");
    printf("Bone note:\n");
    printf("  Cortical bone has ASYMMETRIC yield:\n");
    printf("    Tension:     130 MPa (weaker)\n");
    printf("    Compression: 190 MPa (stronger)\n");
    printf("  This changes which surface fails first!\n");
    printf("\n");
    printf("Controls:\n");
    printf("  Left drag vertical: transverse load P (bending)\n");
    printf("  Left drag horizontal: axial load N (right=tension, left=compression)\n");
    printf("  1/2/3: material\n");
    printf("  Up/Down: beam height\n");
    printf("  R: reset\n");
    printf("  Q/ESC: quit\n");
    printf("\n");
    
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("Combined Loading - Axial + Bending");
    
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
