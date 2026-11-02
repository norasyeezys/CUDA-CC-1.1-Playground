// cylinder_cuda_gl.cu
//
// Single hydraulic cylinder simulation with CUDA + immediate-mode OpenGL.
// The fundamental unit for Siegfried's hydraulic actuation system.
//
// Physics:
//   dx/dt = v
//   dv/dt = (P*A - F_load - b*v) / m
//   dP/dt = (beta / V(x)) * (Q_in - A*v)
//
// Where beta is bulk modulus (~1.4 GPa for oil), creating the
// characteristic stiffness of hydraulic systems.
//
// Integration: RK4 (needed for stiff pressure dynamics)
//
// Controls:
//   - Left mouse drag (vertical): set input flow rate
//   - Right mouse drag (vertical): set external load force
//   - Space: toggle load impulse (500N kick)
//   - R: reset state
//   - Q / ESC: quit
//
// Build (two step):
//   nvcc -arch=sm_11 -c cylinder_cuda_gl.cu -o cylinder_cuda_gl.o
//   g++ cylinder_cuda_gl.o -o cylinder_cuda_gl \
//       -L/usr/local/cuda/lib64 -lcudart \
//       -lGL -lGLU -lglut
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
// All SI units: m, kg, s, Pa, N

// Cylinder geometry (25mm bore, 50mm stroke - arm actuator scale)
static const float g_piston_area   = 4.91e-4f;   // m^2 (25mm dia)
static const float g_stroke_max    = 0.05f;      // m (50mm)
static const float g_dead_volume   = 5.0e-6f;    // m^3 (5 mL)

// Dynamics
static const float g_piston_mass   = 0.5f;       // kg
static const float g_damping       = 50.0f;      // N·s/m
static const float g_bulk_modulus  = 1.4e9f;     // Pa (hydraulic oil)

// Inputs (controlled by mouse)
static float g_Q_in   = 0.0f;      // m^3/s (flow rate in)
static float g_F_load = 0.0f;      // N (external load)

// Flow/load limits for mouse control
static const float g_Q_max = 2.0e-5f;    // 20 mL/s max flow
static const float g_F_max = 1000.0f;    // 1000N max load

// Window
static int g_win_w = 900;
static int g_win_h = 700;

// Host copies of state for rendering
static float g_x_host = 0.0f;
static float g_v_host = 0.0f;
static float g_P_host = 1.0e5f;

// Mouse state
static bool g_left_down  = false;
static bool g_right_down = false;
static int  g_mouse_y    = 0;

// Time step
static const float g_dt = 5.0e-6f;     // 5 microseconds (stiff system!)
static const int   g_steps_frame = 200; // 1ms per frame at 60fps

// ---------------- CUDA device state ----------------

__device__ float d_x = 0.0f;           // piston position [m]
__device__ float d_v = 0.0f;           // piston velocity [m/s]
__device__ float d_P = 1.0e5f;         // chamber pressure [Pa]

#define CUDA_SAFE_CALL(call)                                             \
    do {                                                                 \
        cudaError_t err = call;                                          \
        if (err != cudaSuccess) {                                        \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n",             \
                    (int)err, cudaGetErrorString(err), __FILE__, __LINE__); \
            std::exit(EXIT_FAILURE);                                     \
        }                                                                \
    } while (0)

// ---------------- Physics kernel (RK4) ----------------

__device__ float chamber_volume(float x, float V0, float A)
{
    return V0 + A * x;
}

__device__ void compute_derivs(float x, float v, float P,
                               float A, float m, float b, float beta, float V0,
                               float Q_in, float F_load,
                               float* dx, float* dv, float* dP)
{
    float V = chamber_volume(x, V0, A);
    
    *dx = v;
    *dv = (P * A - F_load - b * v) / m;
    *dP = (beta / V) * (Q_in - A * v);
}

__global__ void rk4_step_kernel(float A, float m, float b, float beta, float V0,
                                float stroke_max,
                                float Q_in, float F_load,
                                float dt)
{
    if (blockIdx.x || threadIdx.x) return;
    
    float x = d_x;
    float v = d_v;
    float P = d_P;
    
    float dx1, dv1, dP1;
    float dx2, dv2, dP2;
    float dx3, dv3, dP3;
    float dx4, dv4, dP4;
    
    // k1
    compute_derivs(x, v, P, A, m, b, beta, V0, Q_in, F_load,
                   &dx1, &dv1, &dP1);
    
    // k2
    compute_derivs(x + 0.5f*dt*dx1, v + 0.5f*dt*dv1, P + 0.5f*dt*dP1,
                   A, m, b, beta, V0, Q_in, F_load,
                   &dx2, &dv2, &dP2);
    
    // k3
    compute_derivs(x + 0.5f*dt*dx2, v + 0.5f*dt*dv2, P + 0.5f*dt*dP2,
                   A, m, b, beta, V0, Q_in, F_load,
                   &dx3, &dv3, &dP3);
    
    // k4
    compute_derivs(x + dt*dx3, v + dt*dv3, P + dt*dP3,
                   A, m, b, beta, V0, Q_in, F_load,
                   &dx4, &dv4, &dP4);
    
    // integrate
    x += dt / 6.0f * (dx1 + 2.0f*dx2 + 2.0f*dx3 + dx4);
    v += dt / 6.0f * (dv1 + 2.0f*dv2 + 2.0f*dv3 + dv4);
    P += dt / 6.0f * (dP1 + 2.0f*dP2 + 2.0f*dP3 + dP4);
    
    // physical limits
    if (x < 0.0f) { x = 0.0f; if (v < 0.0f) v = 0.0f; }
    if (x > stroke_max) { x = stroke_max; if (v > 0.0f) v = 0.0f; }
    if (P < 0.0f) P = 0.0f;  // cavitation floor
    
    d_x = x;
    d_v = v;
    d_P = P;
}

// ---------------- CUDA state management ----------------

static void init_cuda_state()
{
    CUDA_SAFE_CALL(cudaSetDevice(0));
    
    float x0 = 0.0f;
    float v0 = 0.0f;
    float P0 = 1.0e5f;  // atmospheric
    
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_x, &x0, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_v, &v0, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_P, &P0, sizeof(float)));
    
    g_x_host = x0;
    g_v_host = v0;
    g_P_host = P0;
    
    g_Q_in = 0.0f;
    g_F_load = 0.0f;
}

static void step_simulation()
{
    for (int i = 0; i < g_steps_frame; ++i) {
        rk4_step_kernel<<<1, 1>>>(g_piston_area, g_piston_mass, g_damping,
                                   g_bulk_modulus, g_dead_volume, g_stroke_max,
                                   g_Q_in, g_F_load,
                                   g_dt);
        CUDA_SAFE_CALL(cudaGetLastError());
    }
    CUDA_SAFE_CALL(cudaDeviceSynchronize());
    
    CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_x_host, d_x, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_v_host, d_v, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_P_host, d_P, sizeof(float)));
}

// ---------------- OpenGL drawing ----------------

static void draw_cylinder()
{
    // Normalized position (0 to 1)
    float x_norm = g_x_host / g_stroke_max;
    
    // Pressure color: blue (low) -> red (high)
    // Map 0.1 MPa to 10 MPa onto color
    float P_norm = (g_P_host - 1.0e5f) / (10.0e6f - 1.0e5f);
    if (P_norm < 0.0f) P_norm = 0.0f;
    if (P_norm > 1.0f) P_norm = 1.0f;
    
    // Cylinder body (outer casing)
    glColor3f(0.3f, 0.3f, 0.35f);
    glLineWidth(2.0f);
    glBegin(GL_LINE_LOOP);
    glVertex2f(-0.3f, -0.8f);
    glVertex2f( 0.3f, -0.8f);
    glVertex2f( 0.3f,  0.8f);
    glVertex2f(-0.3f,  0.8f);
    glEnd();
    
    // Chamber (fluid volume) - height based on position
    float chamber_top = -0.75f + x_norm * 1.5f;
    float chamber_bot = -0.75f;
    
    // Fluid color based on pressure
    glColor3f(0.1f + 0.7f * P_norm, 0.2f * (1.0f - P_norm), 0.8f * (1.0f - P_norm));
    glBegin(GL_QUADS);
    glVertex2f(-0.25f, chamber_bot);
    glVertex2f( 0.25f, chamber_bot);
    glVertex2f( 0.25f, chamber_top);
    glVertex2f(-0.25f, chamber_top);
    glEnd();
    
    // Piston head
    glColor3f(0.7f, 0.65f, 0.5f);
    glBegin(GL_QUADS);
    glVertex2f(-0.28f, chamber_top);
    glVertex2f( 0.28f, chamber_top);
    glVertex2f( 0.28f, chamber_top + 0.08f);
    glVertex2f(-0.28f, chamber_top + 0.08f);
    glEnd();
    
    // Piston rod
    glColor3f(0.6f, 0.6f, 0.6f);
    glBegin(GL_QUADS);
    glVertex2f(-0.06f, chamber_top + 0.08f);
    glVertex2f( 0.06f, chamber_top + 0.08f);
    glVertex2f( 0.06f, 0.9f);
    glVertex2f(-0.06f, 0.9f);
    glEnd();
    
    // Load force indicator (arrow pointing down on piston)
    if (g_F_load > 10.0f) {
        float arrow_len = 0.3f * (g_F_load / g_F_max);
        glColor3f(1.0f, 0.3f, 0.2f);
        glLineWidth(3.0f);
        glBegin(GL_LINES);
        glVertex2f(0.0f, 0.95f);
        glVertex2f(0.0f, 0.95f - arrow_len);
        // arrowhead
        glVertex2f(0.0f, 0.95f - arrow_len);
        glVertex2f(-0.05f, 0.95f - arrow_len + 0.05f);
        glVertex2f(0.0f, 0.95f - arrow_len);
        glVertex2f( 0.05f, 0.95f - arrow_len + 0.05f);
        glEnd();
    }
    
    // Flow indicator (arrow into chamber)
    if (fabsf(g_Q_in) > 1.0e-7f) {
        float arrow_len = 0.25f * (g_Q_in / g_Q_max);
        if (g_Q_in > 0) {
            glColor3f(0.2f, 0.9f, 0.3f);  // green = flow in
        } else {
            glColor3f(0.9f, 0.5f, 0.2f);  // orange = flow out
            arrow_len = -arrow_len;
        }
        glLineWidth(3.0f);
        glBegin(GL_LINES);
        glVertex2f(-0.6f, -0.6f);
        glVertex2f(-0.6f + arrow_len, -0.6f);
        // arrowhead
        float tip = -0.6f + arrow_len;
        float dir = (g_Q_in > 0) ? 1.0f : -1.0f;
        glVertex2f(tip, -0.6f);
        glVertex2f(tip - dir*0.04f, -0.55f);
        glVertex2f(tip, -0.6f);
        glVertex2f(tip - dir*0.04f, -0.65f);
        glEnd();
    }
}

static void draw_gauges()
{
    char buf[128];
    
    glColor3f(0.8f, 0.8f, 0.8f);
    
    // Position
    sprintf(buf, "x: %.2f mm", g_x_host * 1000.0f);
    glRasterPos2f(0.5f, 0.7f);
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    // Velocity
    sprintf(buf, "v: %.1f mm/s", g_v_host * 1000.0f);
    glRasterPos2f(0.5f, 0.55f);
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    // Pressure (in bar, 1 bar = 100 kPa)
    sprintf(buf, "P: %.2f bar", g_P_host / 1.0e5f);
    glRasterPos2f(0.5f, 0.4f);
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    // Flow rate
    sprintf(buf, "Q: %.2f mL/s", g_Q_in * 1.0e6f);
    glRasterPos2f(0.5f, 0.2f);
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    // Load
    sprintf(buf, "F: %.0f N", g_F_load);
    glRasterPos2f(0.5f, 0.05f);
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    // Controls hint
    glColor3f(0.5f, 0.5f, 0.5f);
    glRasterPos2f(-0.95f, -0.9f);
    const char* hint = "L-drag: flow | R-drag: load | Space: impulse | R: reset";
    for (const char* c = hint; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
}

static void display_func()
{
    glClear(GL_COLOR_BUFFER_BIT);
    
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    
    draw_cylinder();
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
    glLoadIdentity();
}

static void update_flow_from_mouse(int my)
{
    // map window y to flow: top = max flow in, bottom = max flow out
    float ndc_y = 1.0f - 2.0f * (float)my / (float)g_win_h;
    g_Q_in = ndc_y * g_Q_max;
}

static void update_load_from_mouse(int my)
{
    // map window y to load: top = 0, bottom = max load
    float ndc_y = (float)my / (float)g_win_h;
    g_F_load = ndc_y * g_F_max;
    if (g_F_load < 0.0f) g_F_load = 0.0f;
}

static void mouse_func(int button, int state, int x, int y)
{
    g_mouse_y = y;
    
    if (button == GLUT_LEFT_BUTTON) {
        g_left_down = (state == GLUT_DOWN);
        if (g_left_down) update_flow_from_mouse(y);
        else g_Q_in = 0.0f;  // release stops flow
    }
    
    if (button == GLUT_RIGHT_BUTTON) {
        g_right_down = (state == GLUT_DOWN);
        if (g_right_down) update_load_from_mouse(y);
        else g_F_load = 0.0f;  // release removes load
    }
}

static void motion_func(int x, int y)
{
    (void)x;
    g_mouse_y = y;
    
    if (g_left_down) update_flow_from_mouse(y);
    if (g_right_down) update_load_from_mouse(y);
}

static void keyboard_func(unsigned char key, int x, int y)
{
    (void)x;
    (void)y;
    
    if (key == 27 || key == 'q' || key == 'Q') {
        cudaDeviceReset();
        std::exit(0);
    }
    
    if (key == 'r' || key == 'R') {
        init_cuda_state();
    }
    
    if (key == ' ') {
        // impulse load - 500N kick
        g_F_load = 500.0f;
    }
}

static void keyboard_up_func(unsigned char key, int x, int y)
{
    (void)x;
    (void)y;
    
    if (key == ' ') {
        g_F_load = 0.0f;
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
    printf("Hydraulic Cylinder Simulation (CUDA + OpenGL)\n");
    printf("  Bore: 25mm, Stroke: 50mm, Mass: 500g\n");
    printf("  Bulk modulus: %.1f GPa\n", g_bulk_modulus / 1.0e9f);
    printf("\n");
    printf("Controls:\n");
    printf("  Left mouse drag (vertical): flow rate (up=in, down=out)\n");
    printf("  Right mouse drag (vertical): external load (down=more)\n");
    printf("  Space (hold): 500N impulse load\n");
    printf("  R: reset\n");
    printf("  Q / ESC: quit\n");
    
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("Hydraulic Cylinder - Siegfried Actuation Unit");
    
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
