// beam_bending_cuda_gl.cu
//
// Single cantilever beam under transverse bending load.
// CUDA CC 1.1 backend + immediate-mode OpenGL frontend.
//
// Physics (Euler-Bernoulli, elastic only):
//   w(x) = Px^2 / (6EI) * (3L - x)      deflection
//   theta(x) = Px / (2EI) * (2L - x)    slope
//   M(x) = P(L - x)                      bending moment
//   sigma_max = M * c / I = PL * c / I   max stress at root
//
// Where:
//   I = bh^3 / 12   (second moment of area, rectangular section)
//   c = h / 2       (distance from neutral axis to outer fiber)
//
// Three materials selectable via 1/2/3:
//   1. Steel (E = 200 GPa, yield = 250 MPa)
//   2. Aluminum (E = 69 GPa, yield = 276 MPa)
//   3. Bone (cortical, E = 17 GPa, yield = 130 MPa)
//
// Controls:
//   1 / 2 / 3: select material
//   Left mouse drag: apply transverse force at tip (up/down)
//   Up / Down arrows: change beam height (affects I cubically!)
//   R: reset
//   Q / ESC: quit
//
// Build:
//   nvcc -arch=sm_11 -c beam_bending_cuda_gl.cu -o beam_bending_cuda_gl.o
//   g++ beam_bending_cuda_gl.o -o beam_bending \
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

static const float E_steel       = 200.0e9f;
static const float yield_steel   = 250.0e6f;

static const float E_aluminum    = 69.0e9f;
static const float yield_aluminum = 276.0e6f;

static const float E_bone        = 17.0e9f;
static const float yield_bone    = 130.0e6f;

static const char* mat_names[3] = { "Steel", "Aluminum 6061", "Cortical Bone" };

// ---------------- Beam geometry ----------------

static const float g_beam_length = 0.3f;        // m (300mm)
static const float g_beam_width  = 0.01f;       // m (10mm) - fixed width
static float g_beam_height = 0.01f;             // m (10mm) - variable height

static const float g_height_min  = 0.005f;      // 5mm
static const float g_height_max  = 0.025f;      // 25mm
static const float g_height_step = 0.001f;      // 1mm per key press

// ---------------- Discretization for visualization ----------------

static const int N_NODES = 64;  // nodes along beam for curved drawing

// ---------------- Device state ----------------

__device__ float d_force;           // transverse load at tip (N)
__device__ float d_E;               // Young's modulus (Pa)
__device__ float d_yield;           // yield stress (Pa)
__device__ float d_length;          // beam length (m)
__device__ float d_I;               // second moment of area (m^4)
__device__ float d_c;               // distance to outer fiber (m)

// Device outputs (per-node)
__device__ float d_w[N_NODES];      // deflection at each node
__device__ float d_M[N_NODES];      // moment at each node
__device__ float d_sigma[N_NODES];  // bending stress (outer fiber)

// Scalar outputs
__device__ float d_w_tip;           // tip deflection
__device__ float d_sigma_max;       // max stress (at root)
__device__ float d_stress_ratio;    // |sigma_max| / yield

// Host copies
static int   g_material = 0;
static float g_force = 0.0f;
static float g_w_tip = 0.0f;
static float g_sigma_max = 0.0f;
static float g_stress_ratio = 0.0f;
static float g_I = 0.0f;

static float g_w_host[N_NODES];
static float g_M_host[N_NODES];
static float g_sigma_host[N_NODES];

static const float g_force_max = 500.0f;  // +/- 500 N

// Window
static int g_win_w = 1000;
static int g_win_h = 650;

// Mouse
static bool g_left_down = false;
static int  g_mouse_y = 0;

// ---------------- CUDA kernel ----------------

__global__ void compute_bending(int n_nodes)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_nodes) return;
    
    float P = d_force;
    float L = d_length;
    float E = d_E;
    float I = d_I;
    float c = d_c;
    float Y = d_yield;
    
    // Position along beam
    float x = (float)idx / (float)(n_nodes - 1) * L;
    
    // Euler-Bernoulli deflection: w(x) = Px^2 / (6EI) * (3L - x)
    float EI = E * I;
    float w = (P * x * x / (6.0f * EI)) * (3.0f * L - x);
    
    // Bending moment: M(x) = P(L - x)
    float M = P * (L - x);
    
    // Bending stress at outer fiber: sigma = M * c / I
    float sigma = M * c / I;
    
    d_w[idx] = w;
    d_M[idx] = M;
    d_sigma[idx] = sigma;
    
    // Root node computes scalar outputs
    if (idx == 0) {
        // Tip deflection (at x = L)
        d_w_tip = (P * L * L / (6.0f * EI)) * (3.0f * L - L);  // = PL^3 / 3EI
        
        // Max stress at root (x = 0, M = PL)
        float M_max = P * L;
        d_sigma_max = M_max * c / I;
        
        // Stress ratio
        d_stress_ratio = fabsf(d_sigma_max) / Y;
    }
}

// ---------------- CUDA state management ----------------

static void compute_section_properties()
{
    // Rectangular section: I = bh^3 / 12, c = h/2
    float b = g_beam_width;
    float h = g_beam_height;
    g_I = (b * h * h * h) / 12.0f;
    float c = h / 2.0f;
    
    cudaMemcpyToSymbol(d_I, &g_I, sizeof(float));
    cudaMemcpyToSymbol(d_c, &c, sizeof(float));
}

static void update_material_properties()
{
    float E, Y;
    
    switch (g_material) {
        case 0: E = E_steel; Y = yield_steel; break;
        case 1: E = E_aluminum; Y = yield_aluminum; break;
        case 2: E = E_bone; Y = yield_bone; break;
        default: E = E_steel; Y = yield_steel; break;
    }
    
    cudaMemcpyToSymbol(d_E, &E, sizeof(float));
    cudaMemcpyToSymbol(d_yield, &Y, sizeof(float));
}

static void init_cuda_state()
{
    g_force = 0.0f;
    g_w_tip = 0.0f;
    g_sigma_max = 0.0f;
    g_stress_ratio = 0.0f;
    
    for (int i = 0; i < N_NODES; i++) {
        g_w_host[i] = 0.0f;
        g_M_host[i] = 0.0f;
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
    
    // Launch kernel - one thread per node
    int threads = 64;
    int blocks = (N_NODES + threads - 1) / threads;
    compute_bending<<<blocks, threads>>>(N_NODES);
    cudaDeviceSynchronize();
    
    // Read back results
    cudaMemcpyFromSymbol(g_w_host, d_w, N_NODES * sizeof(float));
    cudaMemcpyFromSymbol(g_M_host, d_M, N_NODES * sizeof(float));
    cudaMemcpyFromSymbol(g_sigma_host, d_sigma, N_NODES * sizeof(float));
    cudaMemcpyFromSymbol(&g_w_tip, d_w_tip, sizeof(float));
    cudaMemcpyFromSymbol(&g_sigma_max, d_sigma_max, sizeof(float));
    cudaMemcpyFromSymbol(&g_stress_ratio, d_stress_ratio, sizeof(float));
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
    // Screen coordinates
    float x_fixed = -0.75f;
    float beam_screen_len = 1.4f;
    float beam_screen_height = 0.06f * (g_beam_height / 0.01f);  // scale with real height
    
    // Deformation scale (exaggerated massively for visibility)
    float deform_scale = 50.0f;
    
    // Draw wall (fixed support)
    glColor3f(0.4f, 0.4f, 0.4f);
    glBegin(GL_QUADS);
        glVertex2f(x_fixed - 0.05f, -0.3f);
        glVertex2f(x_fixed, -0.3f);
        glVertex2f(x_fixed, 0.3f);
        glVertex2f(x_fixed - 0.05f, 0.3f);
    glEnd();
    
    // Hatching
    glColor3f(0.3f, 0.3f, 0.3f);
    glBegin(GL_LINES);
    for (float y = -0.27f; y < 0.27f; y += 0.04f) {
        glVertex2f(x_fixed - 0.05f, y);
        glVertex2f(x_fixed, y + 0.04f);
    }
    glEnd();
    
    // Draw neutral axis (dashed, undeformed)
    glColor3f(0.4f, 0.4f, 0.5f);
    glEnable(GL_LINE_STIPPLE);
    glLineStipple(2, 0x00FF);
    glBegin(GL_LINES);
        glVertex2f(x_fixed, 0.0f);
        glVertex2f(x_fixed + beam_screen_len, 0.0f);
    glEnd();
    glDisable(GL_LINE_STIPPLE);
    
    // Draw deformed beam as filled polygon
    // Top surface
    float dx = beam_screen_len / (float)(N_NODES - 1);
    
    // Get max stress for color normalization
    float yield_stress;
    switch (g_material) {
        case 0: yield_stress = yield_steel; break;
        case 1: yield_stress = yield_aluminum; break;
        case 2: yield_stress = yield_bone; break;
        default: yield_stress = yield_steel;
    }
    
    // Draw beam segments with stress coloring
    for (int i = 0; i < N_NODES - 1; i++) {
        float x0 = x_fixed + i * dx;
        float x1 = x_fixed + (i + 1) * dx;
        float w0 = g_w_host[i] * deform_scale;
        float w1 = g_w_host[i + 1] * deform_scale;
        
        // Clamp deflection for display
        if (w0 > 0.5f) w0 = 0.5f;
        if (w0 < -0.5f) w0 = -0.5f;
        if (w1 > 0.5f) w1 = 0.5f;
        if (w1 < -0.5f) w1 = -0.5f;
        
        // Color based on stress at this segment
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
    
    // Beam outline
    glColor3f(0.2f, 0.2f, 0.2f);
    glLineWidth(2.0f);
    glBegin(GL_LINE_STRIP);
    for (int i = 0; i < N_NODES; i++) {
        float x = x_fixed + i * dx;
        float w = g_w_host[i] * deform_scale;
        if (w > 0.5f) w = 0.5f;
        if (w < -0.5f) w = -0.5f;
        glVertex2f(x, beam_screen_height + w);
    }
    glEnd();
    glBegin(GL_LINE_STRIP);
    for (int i = 0; i < N_NODES; i++) {
        float x = x_fixed + i * dx;
        float w = g_w_host[i] * deform_scale;
        if (w > 0.5f) w = 0.5f;
        if (w < -0.5f) w = -0.5f;
        glVertex2f(x, -beam_screen_height + w);
    }
    glEnd();
    
    // Draw force arrow at tip
    if (fabsf(g_force) > 1.0f) {
        float tip_x = x_fixed + beam_screen_len;
        float tip_w = g_w_host[N_NODES - 1] * deform_scale;
        if (tip_w > 0.5f) tip_w = 0.5f;
        if (tip_w < -0.5f) tip_w = -0.5f;
        
        float arrow_len = 0.12f * (g_force / g_force_max);
        
        if (g_force > 0) {
            // Downward force
            glColor3f(1.0f, 0.4f, 0.2f);
            glLineWidth(3.0f);
            glBegin(GL_LINES);
                glVertex2f(tip_x, tip_w + 0.15f);
                glVertex2f(tip_x, tip_w + 0.15f - arrow_len);
            glEnd();
            glBegin(GL_TRIANGLES);
                glVertex2f(tip_x, tip_w + 0.02f);
                glVertex2f(tip_x - 0.02f, tip_w + 0.06f);
                glVertex2f(tip_x + 0.02f, tip_w + 0.06f);
            glEnd();
        } else {
            // Upward force
            glColor3f(0.2f, 0.6f, 1.0f);
            glLineWidth(3.0f);
            glBegin(GL_LINES);
                glVertex2f(tip_x, tip_w - 0.15f);
                glVertex2f(tip_x, tip_w - 0.15f - arrow_len);
            glEnd();
            glBegin(GL_TRIANGLES);
                glVertex2f(tip_x, tip_w - 0.02f);
                glVertex2f(tip_x - 0.02f, tip_w - 0.06f);
                glVertex2f(tip_x + 0.02f, tip_w - 0.06f);
            glEnd();
        }
    }
    
    // Draw moment diagram (small, below beam)
    float moment_scale = 0.0003f;
    float moment_y_base = -0.55f;
    
    glColor3f(0.5f, 0.3f, 0.7f);
    glBegin(GL_LINE_STRIP);
    for (int i = 0; i < N_NODES; i++) {
        float x = x_fixed + i * dx;
        float m = g_M_host[i] * moment_scale;
        if (m > 0.2f) m = 0.2f;
        if (m < -0.2f) m = -0.2f;
        glVertex2f(x, moment_y_base + m);
    }
    glEnd();
    
    // Baseline for moment
    glColor3f(0.3f, 0.3f, 0.3f);
    glBegin(GL_LINES);
        glVertex2f(x_fixed, moment_y_base);
        glVertex2f(x_fixed + beam_screen_len, moment_y_base);
    glEnd();
    
    // Label
    glColor3f(0.5f, 0.3f, 0.7f);
    glRasterPos2f(x_fixed + beam_screen_len + 0.03f, moment_y_base);
    const char* ml = "M(x)";
    for (const char* c = ml; *c; ++c)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
}

static void draw_stress_bar()
{
    float bar_x = 0.88f;
    float bar_w = 0.04f;
    float bar_h = 0.5f;
    
    // Background
    glColor3f(0.15f, 0.15f, 0.15f);
    glBegin(GL_QUADS);
        glVertex2f(bar_x - bar_w, -bar_h);
        glVertex2f(bar_x + bar_w, -bar_h);
        glVertex2f(bar_x + bar_w, bar_h);
        glVertex2f(bar_x - bar_w, bar_h);
    glEnd();
    
    // Fill
    float fill = g_stress_ratio;
    if (fill > 1.2f) fill = 1.2f;
    float fill_h = fill * bar_h;
    
    float col[3];
    get_stress_color(g_stress_ratio, col);
    
    glBegin(GL_QUADS);
        glColor3f(0.2f, 0.5f, 0.2f);
        glVertex2f(bar_x - bar_w + 0.005f, 0.0f);
        glVertex2f(bar_x + bar_w - 0.005f, 0.0f);
        glColor3f(col[0], col[1], col[2]);
        glVertex2f(bar_x + bar_w - 0.005f, fill_h);
        glVertex2f(bar_x - bar_w + 0.005f, fill_h);
    glEnd();
    
    // Yield line
    glColor3f(1.0f, 1.0f, 1.0f);
    glLineWidth(2.0f);
    glBegin(GL_LINES);
        glVertex2f(bar_x - bar_w - 0.02f, bar_h);
        glVertex2f(bar_x + bar_w + 0.02f, bar_h);
    glEnd();
    
    // Outline
    glColor3f(0.6f, 0.6f, 0.6f);
    glLineWidth(1.0f);
    glBegin(GL_LINE_LOOP);
        glVertex2f(bar_x - bar_w, -bar_h);
        glVertex2f(bar_x + bar_w, -bar_h);
        glVertex2f(bar_x + bar_w, bar_h);
        glVertex2f(bar_x - bar_w, bar_h);
    glEnd();
    
    glColor3f(0.8f, 0.8f, 0.8f);
    glRasterPos2f(bar_x - 0.06f, bar_h + 0.04f);
    const char* yl = "YIELD";
    for (const char* c = yl; *c; ++c)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
}

static void draw_info()
{
    char buf[128];
    float x = -0.95f;
    float y = 0.92f;
    float dy = -0.055f;
    
    // Material
    glColor3f(0.9f, 0.9f, 0.5f);
    sprintf(buf, "Material: %s", mat_names[g_material]);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    // Young's modulus
    float E_GPa;
    switch (g_material) {
        case 0: E_GPa = E_steel / 1.0e9f; break;
        case 1: E_GPa = E_aluminum / 1.0e9f; break;
        case 2: E_GPa = E_bone / 1.0e9f; break;
        default: E_GPa = 0.0f;
    }
    glColor3f(0.7f, 0.7f, 0.7f);
    sprintf(buf, "E = %.0f GPa", E_GPa);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    y += dy * 0.3f;
    
    // Section properties
    sprintf(buf, "Section: %.0f x %.0f mm (b x h)", 
            g_beam_width * 1000.0f, g_beam_height * 1000.0f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    sprintf(buf, "I = %.2e mm^4", g_I * 1.0e12f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    y += dy * 0.3f;
    
    // Applied force
    if (g_force >= 0) {
        glColor3f(1.0f, 0.5f, 0.3f);
        sprintf(buf, "P = +%.1f N (downward)", g_force);
    } else {
        glColor3f(0.3f, 0.7f, 1.0f);
        sprintf(buf, "P = %.1f N (upward)", g_force);
    }
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    y += dy * 0.3f;
    
    // Results
    glColor3f(0.8f, 0.8f, 0.8f);
    sprintf(buf, "Tip deflection: %.3f mm", g_w_tip * 1000.0f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    sprintf(buf, "Max stress (root): %.2f MPa", g_sigma_max / 1.0e6f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    // Stress ratio
    if (g_stress_ratio > 1.0f) {
        glColor3f(1.0f, 0.2f, 0.5f);
        sprintf(buf, "*** YIELD EXCEEDED (%.0f%%) ***", g_stress_ratio * 100.0f);
    } else if (g_stress_ratio > 0.8f) {
        glColor3f(1.0f, 0.6f, 0.2f);
        sprintf(buf, "Stress ratio: %.0f%% (caution)", g_stress_ratio * 100.0f);
    } else {
        glColor3f(0.4f, 0.8f, 0.4f);
        sprintf(buf, "Stress ratio: %.0f%%", g_stress_ratio * 100.0f);
    }
    glRasterPos2f(x, y);
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    // Note about I scaling
    glColor3f(0.6f, 0.6f, 0.6f);
    glRasterPos2f(x, y + dy * 1.5f);
    const char* note = "(I scales with h^3 - try changing height!)";
    for (const char* c = note; *c; ++c)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
    
    // Controls hint
    glColor3f(0.5f, 0.5f, 0.5f);
    glRasterPos2f(-0.95f, -0.92f);
    const char* hint = "1/2/3: material | Drag: force | Up/Down: beam height | R: reset";
    for (const char* c = hint; *c; ++c)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
}

static void display_func()
{
    glClear(GL_COLOR_BUFFER_BIT);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    
    draw_beam();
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
    // Top = negative (upward), bottom = positive (downward)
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
    printf("Beam Bending Simulator (Euler-Bernoulli)\n");
    printf("  CUDA CC 1.1 backend + OpenGL frontend\n");
    printf("  Elastic deformation only\n");
    printf("\n");
    printf("Materials:\n");
    printf("  1: Steel (E=200 GPa, yield=250 MPa)\n");
    printf("  2: Aluminum 6061 (E=69 GPa, yield=276 MPa)\n");
    printf("  3: Cortical Bone (E=17 GPa, yield=130 MPa)\n");
    printf("\n");
    printf("Controls:\n");
    printf("  1/2/3: select material\n");
    printf("  Left drag: apply transverse load at tip\n");
    printf("  Up/Down arrows: change beam height (I ~ h^3)\n");
    printf("  R: reset\n");
    printf("  Q/ESC: quit\n");
    printf("\n");
    printf("Beam: %.0f mm long, %.0f x %.0f mm section\n",
           g_beam_length * 1000.0f,
           g_beam_width * 1000.0f,
           g_beam_height * 1000.0f);
    printf("Initial I = %.2e mm^4\n", g_I * 1.0e12f);
    
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("Beam Bending - Euler-Bernoulli");
    
    glClearColor(0.06f, 0.06f, 0.08f, 1.0f);
    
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
