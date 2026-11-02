// dual_cylinder_cuda_gl.cu
//
// Two hydraulic cylinders sharing a pressure rail.
// The fundamental coupling unit for Siegfried's antagonist pairs.
//
// Physics:
//   Rail dynamics:
//     dP_rail/dt = (beta / V_rail) * (Q_pump - Q_1 - Q_2)
//
//   Flow through orifices (simplified):
//     Q_i = Cd * sign(P_rail - P_i) * sqrt(|P_rail - P_i|)
//
//   Each cylinder:
//     dx_i/dt = v_i
//     dv_i/dt = (P_i * A - F_i - b * v_i) / m
//     dP_i/dt = (beta / V_i(x)) * (Q_i - A * v_i)
//
// This creates hydraulic coupling: when cylinder 1 moves fast,
// it drops rail pressure, starving cylinder 2 of flow.
// Exactly what happens in Siegfried's arm when bicep and tricep
// both demand pressure simultaneously.
//
// Controls:
//   - Left mouse drag (vertical): pump flow rate
//   - 1 / 2: apply 300N load to cylinder 1 / 2
//   - Space: simultaneous load on both (combat stress test)
//   - R: reset
//   - Q / ESC: quit
//
// Build:
//   nvcc -arch=sm_11 -c dual_cylinder_cuda_gl.cu -o dual_cylinder_cuda_gl.o
//   g++ dual_cylinder_cuda_gl.o -o dual_cylinder_cuda_gl \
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

// ---------------- Physical parameters ----------------

// Cylinder geometry (both identical for now)
static const float g_piston_area   = 4.91e-4f;   // m^2 (25mm bore)
static const float g_stroke_max    = 0.05f;      // m (50mm)
static const float g_dead_volume   = 5.0e-6f;    // m^3

// Dynamics
static const float g_piston_mass   = 0.5f;       // kg
static const float g_damping       = 50.0f;      // N·s/m
static const float g_bulk_modulus  = 1.4e9f;     // Pa

// Pressure rail
static const float g_rail_volume   = 2.0e-5f;   // m^3 (20 mL accumulator)

// Orifice flow coefficient (m^3/s per sqrt(Pa))
// Sized for reasonable flow at ~10 bar differential
static const float g_Cd            = 1.5e-8f;

// Inputs
static float g_Q_pump = 0.0f;      // pump flow into rail
static float g_F_1    = 0.0f;      // load on cylinder 1
static float g_F_2    = 0.0f;      // load on cylinder 2

static const float g_Q_max = 4.0e-5f;   // 40 mL/s max pump flow
static const float g_F_impulse = 300.0f; // N

// Window
static int g_win_w = 1100;
static int g_win_h = 700;

// Host state copies
static float g_x1_host = 0.0f, g_v1_host = 0.0f, g_P1_host = 1.0e5f;
static float g_x2_host = 0.0f, g_v2_host = 0.0f, g_P2_host = 1.0e5f;
static float g_Prail_host = 1.0e5f;

// Mouse
static bool g_left_down = false;
static int  g_mouse_y   = 0;

// Keyboard load states
static bool g_key_1_down = false;
static bool g_key_2_down = false;
static bool g_key_space_down = false;

// Time
static const float g_dt = 2.0e-6f;      // 2 microseconds (very stiff!)
static const int   g_steps_frame = 500; // 1ms per frame

// ---------------- CUDA device state ----------------

// Cylinder 1
__device__ float d_x1 = 0.0f;
__device__ float d_v1 = 0.0f;
__device__ float d_P1 = 1.0e5f;

// Cylinder 2
__device__ float d_x2 = 0.0f;
__device__ float d_v2 = 0.0f;
__device__ float d_P2 = 1.0e5f;

// Shared rail
__device__ float d_Prail = 1.0e5f;

#define CUDA_SAFE_CALL(call)                                             \
    do {                                                                 \
        cudaError_t err = call;                                          \
        if (err != cudaSuccess) {                                        \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n",             \
                    (int)err, cudaGetErrorString(err), __FILE__, __LINE__); \
            std::exit(EXIT_FAILURE);                                     \
        }                                                                \
    } while (0)

// ---------------- Physics ----------------

__device__ float chamber_volume(float x, float V0, float A)
{
    return V0 + A * x;
}

__device__ float orifice_flow(float P_up, float P_down, float Cd)
{
    // Q = Cd * sign(dP) * sqrt(|dP|)
    float dP = P_up - P_down;
    float sign = (dP >= 0.0f) ? 1.0f : -1.0f;
    return Cd * sign * sqrtf(fabsf(dP));
}

// State vector: [x1, v1, P1, x2, v2, P2, Prail]
// Indices:       0   1   2   3   4   5   6

__device__ void compute_derivs(const float* y,
                               float A, float m, float b, float beta,
                               float V0, float V_rail, float Cd,
                               float Q_pump, float F1, float F2,
                               float* dy)
{
    float x1 = y[0], v1 = y[1], P1 = y[2];
    float x2 = y[3], v2 = y[4], P2 = y[5];
    float Prail = y[6];
    
    // Orifice flows from rail to each cylinder
    float Q1 = orifice_flow(Prail, P1, Cd);
    float Q2 = orifice_flow(Prail, P2, Cd);
    
    // Chamber volumes
    float V1 = chamber_volume(x1, V0, A);
    float V2 = chamber_volume(x2, V0, A);
    
    // Cylinder 1 derivatives
    dy[0] = v1;                                          // dx1/dt
    dy[1] = (P1 * A - F1 - b * v1) / m;                 // dv1/dt
    dy[2] = (beta / V1) * (Q1 - A * v1);                // dP1/dt
    
    // Cylinder 2 derivatives
    dy[3] = v2;                                          // dx2/dt
    dy[4] = (P2 * A - F2 - b * v2) / m;                 // dv2/dt
    dy[5] = (beta / V2) * (Q2 - A * v2);                // dP2/dt
    
    // Rail derivative: pump in, flows out to cylinders
    dy[6] = (beta / V_rail) * (Q_pump - Q1 - Q2);       // dPrail/dt
}

__global__ void rk4_step_kernel(float A, float m, float b, float beta,
                                float V0, float stroke_max,
                                float V_rail, float Cd,
                                float Q_pump, float F1, float F2,
                                float dt)
{
    if (blockIdx.x || threadIdx.x) return;
    
    float y[7], dy1[7], dy2[7], dy3[7], dy4[7], yt[7];
    
    // Load state
    y[0] = d_x1; y[1] = d_v1; y[2] = d_P1;
    y[3] = d_x2; y[4] = d_v2; y[5] = d_P2;
    y[6] = d_Prail;
    
    // k1
    compute_derivs(y, A, m, b, beta, V0, V_rail, Cd, Q_pump, F1, F2, dy1);
    
    // k2
    for (int i = 0; i < 7; ++i) yt[i] = y[i] + 0.5f * dt * dy1[i];
    compute_derivs(yt, A, m, b, beta, V0, V_rail, Cd, Q_pump, F1, F2, dy2);
    
    // k3
    for (int i = 0; i < 7; ++i) yt[i] = y[i] + 0.5f * dt * dy2[i];
    compute_derivs(yt, A, m, b, beta, V0, V_rail, Cd, Q_pump, F1, F2, dy3);
    
    // k4
    for (int i = 0; i < 7; ++i) yt[i] = y[i] + dt * dy3[i];
    compute_derivs(yt, A, m, b, beta, V0, V_rail, Cd, Q_pump, F1, F2, dy4);
    
    // Integrate
    for (int i = 0; i < 7; ++i) {
        y[i] += dt / 6.0f * (dy1[i] + 2.0f*dy2[i] + 2.0f*dy3[i] + dy4[i]);
    }
    
    // Physical limits - cylinder 1
    if (y[0] < 0.0f) { y[0] = 0.0f; if (y[1] < 0.0f) y[1] = 0.0f; }
    if (y[0] > stroke_max) { y[0] = stroke_max; if (y[1] > 0.0f) y[1] = 0.0f; }
    if (y[2] < 0.0f) y[2] = 0.0f;
    
    // Physical limits - cylinder 2
    if (y[3] < 0.0f) { y[3] = 0.0f; if (y[4] < 0.0f) y[4] = 0.0f; }
    if (y[3] > stroke_max) { y[3] = stroke_max; if (y[4] > 0.0f) y[4] = 0.0f; }
    if (y[5] < 0.0f) y[5] = 0.0f;
    
    // Rail pressure floor
    if (y[6] < 0.0f) y[6] = 0.0f;
    
    // Store state
    d_x1 = y[0]; d_v1 = y[1]; d_P1 = y[2];
    d_x2 = y[3]; d_v2 = y[4]; d_P2 = y[5];
    d_Prail = y[6];
}

// ---------------- CUDA state management ----------------

static void init_cuda_state()
{
    CUDA_SAFE_CALL(cudaSetDevice(0));
    
    float zero = 0.0f;
    float P_atm = 1.0e5f;
    
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_x1, &zero, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_v1, &zero, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_P1, &P_atm, sizeof(float)));
    
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_x2, &zero, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_v2, &zero, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_P2, &P_atm, sizeof(float)));
    
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_Prail, &P_atm, sizeof(float)));
    
    g_x1_host = 0.0f; g_v1_host = 0.0f; g_P1_host = P_atm;
    g_x2_host = 0.0f; g_v2_host = 0.0f; g_P2_host = P_atm;
    g_Prail_host = P_atm;
    
    g_Q_pump = 0.0f;
    g_F_1 = 0.0f;
    g_F_2 = 0.0f;
}

static void step_simulation()
{
    // Update loads from keyboard state
    g_F_1 = 0.0f;
    g_F_2 = 0.0f;
    if (g_key_1_down || g_key_space_down) g_F_1 = g_F_impulse;
    if (g_key_2_down || g_key_space_down) g_F_2 = g_F_impulse;
    
    for (int i = 0; i < g_steps_frame; ++i) {
        rk4_step_kernel<<<1, 1>>>(g_piston_area, g_piston_mass, g_damping,
                                   g_bulk_modulus, g_dead_volume, g_stroke_max,
                                   g_rail_volume, g_Cd,
                                   g_Q_pump, g_F_1, g_F_2,
                                   g_dt);
        CUDA_SAFE_CALL(cudaGetLastError());
    }
    CUDA_SAFE_CALL(cudaDeviceSynchronize());
    
    CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_x1_host, d_x1, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_v1_host, d_v1, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_P1_host, d_P1, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_x2_host, d_x2, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_v2_host, d_v2, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_P2_host, d_P2, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_Prail_host, d_Prail, sizeof(float)));
}

// ---------------- OpenGL drawing ----------------

static void draw_cylinder(float cx, float cy, float x_pos, float P_cyl, float F_load, const char* label)
{
    float x_norm = x_pos / g_stroke_max;
    
    // Pressure color
    float P_norm = (P_cyl - 1.0e5f) / (10.0e6f - 1.0e5f);
    if (P_norm < 0.0f) P_norm = 0.0f;
    if (P_norm > 1.0f) P_norm = 1.0f;
    
    glPushMatrix();
    glTranslatef(cx, cy, 0.0f);
    
    // Scale down
    float sc = 0.6f;
    glScalef(sc, sc, 1.0f);
    
    // Cylinder body
    glColor3f(0.3f, 0.3f, 0.35f);
    glLineWidth(2.0f);
    glBegin(GL_LINE_LOOP);
    glVertex2f(-0.2f, -0.6f);
    glVertex2f( 0.2f, -0.6f);
    glVertex2f( 0.2f,  0.6f);
    glVertex2f(-0.2f,  0.6f);
    glEnd();
    
    // Chamber
    float chamber_top = -0.55f + x_norm * 1.1f;
    glColor3f(0.1f + 0.7f * P_norm, 0.2f * (1.0f - P_norm), 0.8f * (1.0f - P_norm));
    glBegin(GL_QUADS);
    glVertex2f(-0.17f, -0.55f);
    glVertex2f( 0.17f, -0.55f);
    glVertex2f( 0.17f, chamber_top);
    glVertex2f(-0.17f, chamber_top);
    glEnd();
    
    // Piston
    glColor3f(0.7f, 0.65f, 0.5f);
    glBegin(GL_QUADS);
    glVertex2f(-0.19f, chamber_top);
    glVertex2f( 0.19f, chamber_top);
    glVertex2f( 0.19f, chamber_top + 0.06f);
    glVertex2f(-0.19f, chamber_top + 0.06f);
    glEnd();
    
    // Rod
    glColor3f(0.6f, 0.6f, 0.6f);
    glBegin(GL_QUADS);
    glVertex2f(-0.04f, chamber_top + 0.06f);
    glVertex2f( 0.04f, chamber_top + 0.06f);
    glVertex2f( 0.04f, 0.7f);
    glVertex2f(-0.04f, 0.7f);
    glEnd();
    
    // Load indicator
    if (F_load > 10.0f) {
        glColor3f(1.0f, 0.3f, 0.2f);
        glLineWidth(3.0f);
        glBegin(GL_LINES);
        glVertex2f(0.0f, 0.75f);
        glVertex2f(0.0f, 0.55f);
        glVertex2f(0.0f, 0.55f);
        glVertex2f(-0.04f, 0.60f);
        glVertex2f(0.0f, 0.55f);
        glVertex2f( 0.04f, 0.60f);
        glEnd();
    }
    
    // Label
    glColor3f(0.8f, 0.8f, 0.8f);
    glRasterPos2f(-0.05f, -0.75f);
    for (const char* c = label; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    glPopMatrix();
}

static void draw_rail(float P_rail)
{
    // Pressure rail visualization (horizontal bar connecting cylinders)
    float P_norm = (P_rail - 1.0e5f) / (10.0e6f - 1.0e5f);
    if (P_norm < 0.0f) P_norm = 0.0f;
    if (P_norm > 1.0f) P_norm = 1.0f;
    
    // Rail body
    glColor3f(0.25f, 0.25f, 0.3f);
    glLineWidth(2.0f);
    glBegin(GL_LINE_LOOP);
    glVertex2f(-0.7f, -0.65f);
    glVertex2f( 0.7f, -0.65f);
    glVertex2f( 0.7f, -0.55f);
    glVertex2f(-0.7f, -0.55f);
    glEnd();
    
    // Rail fluid
    glColor3f(0.1f + 0.7f * P_norm, 0.2f * (1.0f - P_norm), 0.8f * (1.0f - P_norm));
    glBegin(GL_QUADS);
    glVertex2f(-0.68f, -0.63f);
    glVertex2f( 0.68f, -0.63f);
    glVertex2f( 0.68f, -0.57f);
    glVertex2f(-0.68f, -0.57f);
    glEnd();
    
    // Connections to cylinders (vertical lines)
    glColor3f(0.3f, 0.3f, 0.35f);
    glLineWidth(2.0f);
    glBegin(GL_LINES);
    // To cylinder 1
    glVertex2f(-0.45f, -0.55f);
    glVertex2f(-0.45f, -0.35f);
    // To cylinder 2
    glVertex2f(0.45f, -0.55f);
    glVertex2f(0.45f, -0.35f);
    glEnd();
    
    // Pump input arrow
    if (g_Q_pump > 1.0e-7f) {
        float arrow_len = 0.15f * (g_Q_pump / g_Q_max);
        glColor3f(0.2f, 0.9f, 0.3f);
        glLineWidth(3.0f);
        glBegin(GL_LINES);
        glVertex2f(-0.9f, -0.6f);
        glVertex2f(-0.9f + arrow_len, -0.6f);
        float tip = -0.9f + arrow_len;
        glVertex2f(tip, -0.6f);
        glVertex2f(tip - 0.03f, -0.55f);
        glVertex2f(tip, -0.6f);
        glVertex2f(tip - 0.03f, -0.65f);
        glEnd();
    }
    
    // Rail label
    glColor3f(0.6f, 0.6f, 0.6f);
    glRasterPos2f(-0.1f, -0.75f);
    const char* lbl = "RAIL";
    for (const char* c = lbl; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
}

static void draw_gauges()
{
    char buf[128];
    float y = 0.9f;
    float dy = -0.12f;
    
    glColor3f(0.9f, 0.9f, 0.5f);
    glRasterPos2f(-0.98f, y);
    const char* title = "DUAL CYLINDER - SHARED RAIL";
    for (const char* c = title; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    y += dy;
    glColor3f(0.7f, 0.7f, 0.7f);
    
    // Rail pressure
    sprintf(buf, "Rail: %.2f bar", g_Prail_host / 1.0e5f);
    glRasterPos2f(-0.98f, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    // Pump flow
    sprintf(buf, "Pump: %.1f mL/s", g_Q_pump * 1.0e6f);
    glRasterPos2f(-0.98f, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    y += dy * 0.5f;
    
    // Cylinder 1
    glColor3f(0.5f, 0.8f, 1.0f);
    sprintf(buf, "C1: x=%.1fmm P=%.1fbar", g_x1_host * 1000.0f, g_P1_host / 1.0e5f);
    glRasterPos2f(-0.98f, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    // Cylinder 2
    glColor3f(1.0f, 0.7f, 0.5f);
    sprintf(buf, "C2: x=%.1fmm P=%.1fbar", g_x2_host * 1000.0f, g_P2_host / 1.0e5f);
    glRasterPos2f(-0.98f, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    // Controls
    glColor3f(0.5f, 0.5f, 0.5f);
    glRasterPos2f(-0.98f, -0.92f);
    const char* hint = "L-drag: pump | 1/2: load C1/C2 | Space: both | R: reset";
    for (const char* c = hint; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
}

static void display_func()
{
    glClear(GL_COLOR_BUFFER_BIT);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    
    draw_rail(g_Prail_host);
    draw_cylinder(-0.45f, 0.15f, g_x1_host, g_P1_host, g_F_1, "C1");
    draw_cylinder( 0.45f, 0.15f, g_x2_host, g_P2_host, g_F_2, "C2");
    draw_gauges();
    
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
        gluOrtho2D(-1.1f * aspect, 1.1f * aspect, -1.1f, 1.1f);
    } else {
        gluOrtho2D(-1.1f, 1.1f, -1.1f / aspect, 1.1f / aspect);
    }
    glMatrixMode(GL_MODELVIEW);
}

static void update_pump_from_mouse(int my)
{
    float ndc_y = 1.0f - 2.0f * (float)my / (float)g_win_h;
    g_Q_pump = (ndc_y > 0.0f) ? ndc_y * g_Q_max : 0.0f;
}

static void mouse_func(int button, int state, int x, int y)
{
    (void)x;
    g_mouse_y = y;
    
    if (button == GLUT_LEFT_BUTTON) {
        g_left_down = (state == GLUT_DOWN);
        if (g_left_down) update_pump_from_mouse(y);
        else g_Q_pump = 0.0f;
    }
}

static void motion_func(int x, int y)
{
    (void)x;
    if (g_left_down) update_pump_from_mouse(y);
}

static void keyboard_func(unsigned char key, int x, int y)
{
    (void)x; (void)y;
    
    if (key == 27 || key == 'q' || key == 'Q') {
        cudaDeviceReset();
        std::exit(0);
    }
    if (key == 'r' || key == 'R') init_cuda_state();
    if (key == '1') g_key_1_down = true;
    if (key == '2') g_key_2_down = true;
    if (key == ' ') g_key_space_down = true;
}

static void keyboard_up_func(unsigned char key, int x, int y)
{
    (void)x; (void)y;
    if (key == '1') g_key_1_down = false;
    if (key == '2') g_key_2_down = false;
    if (key == ' ') g_key_space_down = false;
}

static void idle_func()
{
    step_simulation();
    glutPostRedisplay();
}

// ---------------- main ----------------

int main(int argc, char** argv)
{
    printf("Dual Hydraulic Cylinder - Shared Pressure Rail\n");
    printf("  Two 25mm bore cylinders sharing a 20mL rail\n");
    printf("  Orifice-coupled flow dynamics\n");
    printf("\n");
    printf("Controls:\n");
    printf("  Left drag (up): pump flow rate\n");
    printf("  1 (hold): 300N load on cylinder 1\n");
    printf("  2 (hold): 300N load on cylinder 2\n");
    printf("  Space (hold): 300N on BOTH (stress test)\n");
    printf("  R: reset\n");
    printf("  Q/ESC: quit\n");
    printf("\n");
    printf("Watch for: pressure coupling when both cylinders\n");
    printf("demand flow simultaneously.\n");
    
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("Siegfried Hydraulics - Antagonist Pair");
    
    glClearColor(0.05f, 0.05f, 0.08f, 1.0f);
    
    init_cuda_state();
    
    glutDisplayFunc(display_func);
    glutReshapeFunc(reshape_func);
    glutKeyboardFunc(keyboard_func);
    glutKeyboardUpFunc(keyboard_up_func);
    glutMouseFunc(mouse_func);
    glutMotionFunc(motion_func);
    glutIdleFunc(idle_func);
    
    glutMainLoop();
    return 0;
}
