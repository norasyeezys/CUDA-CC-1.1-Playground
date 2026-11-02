// antagonist_arm_cuda_gl.cu
//
// Mechanically coupled antagonist cylinders through a rigid arm.
// THIS is the elbow joint. THIS is what makes Siegfried's arm work.
//
// Physics:
//   The arm is a rigid lever rotating about a pivot.
//   Cylinder 1 pushes on one side (flexion).
//   Cylinder 2 pushes on the other side (extension).
//   
//   Kinematic constraint:
//     x1 = r * sin(theta)      ≈ r * theta (small angle)
//     x2 = r * sin(-theta)     ≈ -r * theta
//     v1 = r * omega * cos(theta)
//     v2 = -r * omega * cos(theta)
//
//   Arm dynamics:
//     I * d(omega)/dt = (P1*A - P2*A) * r * cos(theta) - b*omega + tau_ext
//
//   Pressure dynamics (unchanged, but now velocities are coupled):
//     dP1/dt = (beta/V1) * (Q1 - A*v1)
//     dP2/dt = (beta/V2) * (Q2 - A*v2)
//     dP_rail/dt = (beta/V_rail) * (Q_pump - Q1 - Q2)
//
//   The magic: when the arm rotates, one cylinder compresses (pressure rises)
//   while the other expands (pressure drops). They FIGHT through the arm
//   and through the shared pressure rail.
//
// Controls:
//   - A / D: bias pump flow to cylinder 1 / 2 (flex / extend)
//   - Space: external torque impulse (combat load)
//   - Left drag: pump flow magnitude
//   - R: reset
//   - Q / ESC: quit
//
// Build:
//   nvcc -arch=sm_11 -c antagonist_arm_cuda_gl.cu -o antagonist_arm_cuda_gl.o
//   g++ antagonist_arm_cuda_gl.o -o antagonist_arm_cuda_gl \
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

// Arm geometry
static const float g_arm_length    = 0.3f;       // m (forearm length)
static const float g_moment_arm    = 0.03f;      // m (cylinder attachment radius)
static const float g_arm_inertia   = 0.05f;      // kg·m² (forearm + hand)
static const float g_arm_damping   = 0.5f;       // N·m·s/rad

// Cylinder geometry (both identical)
static const float g_piston_area   = 4.91e-4f;   // m² (25mm bore)
static const float g_stroke_max    = 0.05f;      // m (50mm stroke)
static const float g_dead_volume   = 5.0e-6f;    // m³

// Cylinder dynamics
static const float g_bulk_modulus  = 1.4e9f;     // Pa

// Pressure rail
static const float g_rail_volume   = 2.0e-5f;    // m³ (20mL)
static const float g_Cd            = 1.5e-8f;    // orifice coefficient

// Inputs
static float g_Q_pump   = 0.0f;      // additional pump flow from mouse
static float g_tau_ext  = 0.0f;      // external torque (combat load)

static const float g_Q_max     = 5.0e-5f;    // 50 mL/s max pump
static const float g_tau_max   = 15.0f;      // N·m max external torque

// Angle limits
static const float g_theta_max = 1.2f;       // ~69 degrees max flexion/extension

// Window
static int g_win_w = 1200;
static int g_win_h = 800;

// Host state
static float g_theta_host  = 0.0f;
static float g_omega_host  = 0.0f;
static float g_P1_host     = 5.0e5f;
static float g_P2_host     = 5.0e5f;
static float g_Prail_host  = 5.0e5f;

// Mouse / keyboard
static bool g_left_down  = false;
static bool g_key_a_down = false;
static bool g_key_d_down = false;
static bool g_key_space_down = false;

// Time
static const float g_dt = 1.0e-6f;       // 1 microsecond (VERY stiff!)
static const int   g_steps_frame = 1000; // 1ms per frame

// ---------------- CUDA device state ----------------

__device__ float d_theta  = 0.0f;    // arm angle [rad]
__device__ float d_omega  = 0.0f;    // arm angular velocity [rad/s]
__device__ float d_P1     = 5.0e5f;  // cylinder 1 pressure [Pa]
__device__ float d_P2     = 5.0e5f;  // cylinder 2 pressure [Pa]
__device__ float d_Prail  = 5.0e5f;  // rail pressure [Pa]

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

__device__ float orifice_flow(float P_up, float P_down, float Cd)
{
    float dP = P_up - P_down;
    float sign = (dP >= 0.0f) ? 1.0f : -1.0f;
    return Cd * sign * sqrtf(fabsf(dP));
}

__device__ float cylinder_volume(float x, float V0, float A)
{
    // Clamp x to valid range
    if (x < 0.0f) x = 0.0f;
    return V0 + A * x;
}

// State: [theta, omega, P1, P2, Prail]
// Indices:  0      1     2   3    4

__device__ void compute_derivs(const float* y,
                               float I_arm, float b_arm, float r, float A,
                               float beta, float V0, float V_rail, float Cd,
                               float Q1_in, float Q2_in, float tau_ext,
                               float theta_max,
                               float* dy)
{
    float theta = y[0];
    float omega = y[1];
    float P1    = y[2];
    float P2    = y[3];
    float Prail = y[4];
    
    // Kinematic relationships
    float cos_th = cosf(theta);
    float sin_th = sinf(theta);
    
    // Piston positions from arm angle
    // C1 extends when theta > 0, C2 compresses
    float x1 = r * sin_th + g_stroke_max * 0.5f;  // offset to middle of stroke
    float x2 = -r * sin_th + g_stroke_max * 0.5f;
    
    // Clamp positions
    if (x1 < 0.0f) x1 = 0.0f;
    if (x1 > g_stroke_max) x1 = g_stroke_max;
    if (x2 < 0.0f) x2 = 0.0f;
    if (x2 > g_stroke_max) x2 = g_stroke_max;
    
    // Piston velocities from arm angular velocity
    float v1 = r * omega * cos_th;
    float v2 = -r * omega * cos_th;
    
    // Chamber volumes
    float V1 = cylinder_volume(x1, V0, A);
    float V2 = cylinder_volume(x2, V0, A);
    
    // Orifice flows from rail to each cylinder
    float Q1_orifice = orifice_flow(Prail, P1, Cd);
    float Q2_orifice = orifice_flow(Prail, P2, Cd);
    
    // Net flow into each cylinder (orifice + directed pump flow)
    float Q1_net = Q1_orifice + Q1_in;
    float Q2_net = Q2_orifice + Q2_in;
    
    // Torques on arm
    float tau_1 = P1 * A * r * cos_th;   // C1 pushes for positive theta
    float tau_2 = -P2 * A * r * cos_th;  // C2 pushes for negative theta
    float tau_total = tau_1 + tau_2 - b_arm * omega + tau_ext;
    
    // Derivatives
    dy[0] = omega;                                           // dtheta/dt
    dy[1] = tau_total / I_arm;                              // domega/dt
    dy[2] = (beta / V1) * (Q1_net - A * v1);                // dP1/dt
    dy[3] = (beta / V2) * (Q2_net - A * v2);                // dP2/dt
    dy[4] = (beta / V_rail) * (-Q1_orifice - Q2_orifice);   // dPrail/dt (pump adds separately)
}

__global__ void rk4_step_kernel(float I_arm, float b_arm, float r, float A,
                                float beta, float V0, float stroke_max,
                                float V_rail, float Cd,
                                float Q1_in, float Q2_in, float tau_ext,
                                float theta_max,
                                float dt)
{
    if (blockIdx.x || threadIdx.x) return;
    
    float y[5], dy1[5], dy2[5], dy3[5], dy4[5], yt[5];
    
    y[0] = d_theta;
    y[1] = d_omega;
    y[2] = d_P1;
    y[3] = d_P2;
    y[4] = d_Prail;
    
    // k1
    compute_derivs(y, I_arm, b_arm, r, A, beta, V0, V_rail, Cd,
                   Q1_in, Q2_in, tau_ext, theta_max, dy1);
    
    // k2
    for (int i = 0; i < 5; ++i) yt[i] = y[i] + 0.5f * dt * dy1[i];
    compute_derivs(yt, I_arm, b_arm, r, A, beta, V0, V_rail, Cd,
                   Q1_in, Q2_in, tau_ext, theta_max, dy2);
    
    // k3
    for (int i = 0; i < 5; ++i) yt[i] = y[i] + 0.5f * dt * dy2[i];
    compute_derivs(yt, I_arm, b_arm, r, A, beta, V0, V_rail, Cd,
                   Q1_in, Q2_in, tau_ext, theta_max, dy3);
    
    // k4
    for (int i = 0; i < 5; ++i) yt[i] = y[i] + dt * dy3[i];
    compute_derivs(yt, I_arm, b_arm, r, A, beta, V0, V_rail, Cd,
                   Q1_in, Q2_in, tau_ext, theta_max, dy4);
    
    // Integrate
    for (int i = 0; i < 5; ++i) {
        y[i] += dt / 6.0f * (dy1[i] + 2.0f*dy2[i] + 2.0f*dy3[i] + dy4[i]);
    }
    
    // Angle limits (hard stops)
    if (y[0] < -theta_max) {
        y[0] = -theta_max;
        if (y[1] < 0.0f) y[1] = 0.0f;
    }
    if (y[0] > theta_max) {
        y[0] = theta_max;
        if (y[1] > 0.0f) y[1] = 0.0f;
    }
    
    // Pressure floors
    if (y[2] < 1.0e4f) y[2] = 1.0e4f;  // 0.1 bar minimum
    if (y[3] < 1.0e4f) y[3] = 1.0e4f;
    if (y[4] < 1.0e4f) y[4] = 1.0e4f;
    
    d_theta = y[0];
    d_omega = y[1];
    d_P1    = y[2];
    d_P2    = y[3];
    d_Prail = y[4];
}

// ---------------- CUDA state management ----------------

static void init_cuda_state()
{
    CUDA_SAFE_CALL(cudaSetDevice(0));
    
    float zero = 0.0f;
    float P_init = 5.0e5f;  // 5 bar initial (pressurized system)
    
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_theta, &zero, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_omega, &zero, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_P1, &P_init, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_P2, &P_init, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_Prail, &P_init, sizeof(float)));
    
    g_theta_host = 0.0f;
    g_omega_host = 0.0f;
    g_P1_host = P_init;
    g_P2_host = P_init;
    g_Prail_host = P_init;
    
    g_Q_pump = 0.0f;
    g_tau_ext = 0.0f;
}

static void step_simulation()
{
    // A/D directly commands flow to each cylinder
    // No need to hold mouse - keys alone drive the arm
    float Q1_in = 0.0f;
    float Q2_in = 0.0f;
    
    float Q_command = g_Q_max * 0.6f;  // 60% of max when key held
    
    if (g_key_a_down) {
        Q1_in = Q_command;  // flex
    }
    if (g_key_d_down) {
        Q2_in = Q_command;  // extend
    }
    
    // Mouse adds additional pump flow, split by current key state
    if (g_Q_pump > 0.0f) {
        if (g_key_a_down && !g_key_d_down) {
            Q1_in += g_Q_pump;
        } else if (g_key_d_down && !g_key_a_down) {
            Q2_in += g_Q_pump;
        } else {
            // No key or both keys: split evenly
            Q1_in += g_Q_pump * 0.5f;
            Q2_in += g_Q_pump * 0.5f;
        }
    }
    
    // External torque from space bar
    g_tau_ext = g_key_space_down ? g_tau_max : 0.0f;
    
    for (int i = 0; i < g_steps_frame; ++i) {
        rk4_step_kernel<<<1, 1>>>(g_arm_inertia, g_arm_damping, g_moment_arm,
                                   g_piston_area, g_bulk_modulus, g_dead_volume,
                                   g_stroke_max, g_rail_volume, g_Cd,
                                   Q1_in, Q2_in, g_tau_ext, g_theta_max,
                                   g_dt);
        CUDA_SAFE_CALL(cudaGetLastError());
    }
    CUDA_SAFE_CALL(cudaDeviceSynchronize());
    
    CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_theta_host, d_theta, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_omega_host, d_omega, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_P1_host, d_P1, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_P2_host, d_P2, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_Prail_host, d_Prail, sizeof(float)));
}

// ---------------- OpenGL drawing ----------------

static void pressure_color(float P, float* r, float* g, float* b)
{
    // Map 1 bar to 50 bar onto blue -> red
    float P_norm = (P - 1.0e5f) / (50.0e5f - 1.0e5f);
    if (P_norm < 0.0f) P_norm = 0.0f;
    if (P_norm > 1.0f) P_norm = 1.0f;
    
    *r = 0.1f + 0.8f * P_norm;
    *g = 0.2f * (1.0f - P_norm);
    *b = 0.8f * (1.0f - P_norm);
}

static void draw_arm()
{
    float theta = g_theta_host;
    float L = 0.7f;  // visual arm length
    
    glPushMatrix();
    
    // Pivot point
    glTranslatef(0.0f, 0.0f, 0.0f);
    
    // Draw arm
    glRotatef(theta * 180.0f / 3.14159265f, 0.0f, 0.0f, 1.0f);
    
    // Upper arm (to pivot)
    glColor3f(0.6f, 0.55f, 0.5f);
    glLineWidth(8.0f);
    glBegin(GL_LINES);
    glVertex2f(0.0f, 0.0f);
    glVertex2f(0.0f, -L);
    glEnd();
    
    // Forearm
    glColor3f(0.7f, 0.65f, 0.55f);
    glLineWidth(6.0f);
    glBegin(GL_LINES);
    glVertex2f(0.0f, -L);
    glVertex2f(0.0f, -L - 0.4f);
    glEnd();
    
    // Hand
    glColor3f(0.75f, 0.7f, 0.6f);
    glPointSize(12.0f);
    glBegin(GL_POINTS);
    glVertex2f(0.0f, -L - 0.45f);
    glEnd();
    
    // Elbow joint
    glColor3f(0.4f, 0.4f, 0.45f);
    glPointSize(16.0f);
    glBegin(GL_POINTS);
    glVertex2f(0.0f, -L);
    glEnd();
    
    glPopMatrix();
    
    // Shoulder pivot
    glColor3f(0.5f, 0.5f, 0.55f);
    glPointSize(20.0f);
    glBegin(GL_POINTS);
    glVertex2f(0.0f, 0.0f);
    glEnd();
}

static void draw_cylinders()
{
    float theta = g_theta_host;
    float r = 0.15f;  // visual moment arm
    
    // Cylinder attachment points (in rotated frame)
    float c1_x = -r;
    float c1_y = -0.1f;
    float c2_x = r;
    float c2_y = -0.1f;
    
    // Rotate to arm frame
    float cos_th = cosf(theta);
    float sin_th = sinf(theta);
    
    float c1_wx = c1_x * cos_th - c1_y * sin_th;
    float c1_wy = c1_x * sin_th + c1_y * cos_th;
    float c2_wx = c2_x * cos_th - c2_y * sin_th;
    float c2_wy = c2_x * sin_th + c2_y * cos_th;
    
    // Cylinder 1 (flexor) - left side, pushes arm right
    float r1, g1, b1;
    pressure_color(g_P1_host, &r1, &g1, &b1);
    
    glColor3f(r1, g1, b1);
    glLineWidth(12.0f);
    glBegin(GL_LINES);
    glVertex2f(-0.5f, 0.3f);           // cylinder body (fixed)
    glVertex2f(c1_wx, c1_wy);          // piston rod (attached to arm)
    glEnd();
    
    // Cylinder body
    glColor3f(0.35f, 0.35f, 0.4f);
    glLineWidth(16.0f);
    glBegin(GL_LINES);
    glVertex2f(-0.5f, 0.3f);
    glVertex2f(-0.7f, 0.5f);
    glEnd();
    
    // Cylinder 2 (extensor) - right side, pushes arm left
    float r2, g2, b2;
    pressure_color(g_P2_host, &r2, &g2, &b2);
    
    glColor3f(r2, g2, b2);
    glLineWidth(12.0f);
    glBegin(GL_LINES);
    glVertex2f(0.5f, 0.3f);
    glVertex2f(c2_wx, c2_wy);
    glEnd();
    
    // Cylinder body
    glColor3f(0.35f, 0.35f, 0.4f);
    glLineWidth(16.0f);
    glBegin(GL_LINES);
    glVertex2f(0.5f, 0.3f);
    glVertex2f(0.7f, 0.5f);
    glEnd();
    
    // Labels
    glColor3f(0.6f, 0.8f, 1.0f);
    glRasterPos2f(-0.75f, 0.55f);
    const char* l1 = "C1 FLEX";
    for (const char* c = l1; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
    
    glColor3f(1.0f, 0.8f, 0.6f);
    glRasterPos2f(0.55f, 0.55f);
    const char* l2 = "C2 EXT";
    for (const char* c = l2; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
}

static void draw_pressure_rail()
{
    float rr, rg, rb;
    pressure_color(g_Prail_host, &rr, &rg, &rb);
    
    // Rail (horizontal bar at top)
    glColor3f(rr, rg, rb);
    glLineWidth(8.0f);
    glBegin(GL_LINES);
    glVertex2f(-0.7f, 0.7f);
    glVertex2f(0.7f, 0.7f);
    glEnd();
    
    // Connections to cylinders
    glColor3f(0.3f, 0.3f, 0.35f);
    glLineWidth(4.0f);
    glBegin(GL_LINES);
    glVertex2f(-0.6f, 0.7f);
    glVertex2f(-0.65f, 0.5f);
    glVertex2f(0.6f, 0.7f);
    glVertex2f(0.65f, 0.5f);
    glEnd();
    
    // Pump input
    if (g_Q_pump > 1.0e-7f) {
        glColor3f(0.2f, 0.9f, 0.3f);
        glLineWidth(4.0f);
        float arrow_x = -0.9f + 0.15f * (g_Q_pump / g_Q_max);
        glBegin(GL_LINES);
        glVertex2f(-0.9f, 0.7f);
        glVertex2f(arrow_x, 0.7f);
        glVertex2f(arrow_x, 0.7f);
        glVertex2f(arrow_x - 0.03f, 0.73f);
        glVertex2f(arrow_x, 0.7f);
        glVertex2f(arrow_x - 0.03f, 0.67f);
        glEnd();
    }
    
    // Active cylinder indicator
    glPointSize(10.0f);
    if (g_key_a_down) {
        glColor3f(0.5f, 0.8f, 1.0f);  // blue for flex
        glBegin(GL_POINTS);
        glVertex2f(-0.2f, 0.7f);
        glEnd();
    }
    if (g_key_d_down) {
        glColor3f(1.0f, 0.7f, 0.5f);  // orange for extend
        glBegin(GL_POINTS);
        glVertex2f(0.2f, 0.7f);
        glEnd();
    }
    
    // Rail label
    glColor3f(0.6f, 0.6f, 0.6f);
    glRasterPos2f(-0.1f, 0.75f);
    const char* lbl = "RAIL";
    for (const char* c = lbl; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
}

static void draw_gauges()
{
    char buf[128];
    float x = -0.98f;
    float y = -0.5f;
    float dy = -0.08f;
    
    glColor3f(0.9f, 0.9f, 0.4f);
    sprintf(buf, "SIEGFRIED ELBOW JOINT");
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    y += dy * 0.5f;
    glColor3f(0.7f, 0.7f, 0.7f);
    
    sprintf(buf, "Angle: %+.1f deg", g_theta_host * 180.0f / 3.14159265f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    sprintf(buf, "Omega: %+.1f deg/s", g_omega_host * 180.0f / 3.14159265f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    y += dy * 0.5f;
    
    glColor3f(0.5f, 0.8f, 1.0f);
    sprintf(buf, "P1 (flex): %.1f bar", g_P1_host / 1.0e5f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    glColor3f(1.0f, 0.7f, 0.5f);
    sprintf(buf, "P2 (ext):  %.1f bar", g_P2_host / 1.0e5f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    glColor3f(0.7f, 0.7f, 0.7f);
    sprintf(buf, "Rail:      %.1f bar", g_Prail_host / 1.0e5f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    y += dy * 0.5f;
    
    sprintf(buf, "Pump: %.1f mL/s", g_Q_pump * 1.0e6f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    // Show which key is active
    const char* cmd_str = (g_key_a_down && !g_key_d_down) ? "A: FLEXING" :
                          (g_key_d_down && !g_key_a_down) ? "D: EXTENDING" :
                          (g_key_a_down && g_key_d_down)  ? "A+D: CO-CONTRACT" : "(idle)";
    glColor3f(0.9f, 0.9f, 0.4f);
    sprintf(buf, "Command: %s", cmd_str);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    if (g_tau_ext > 1.0f) {
        glColor3f(1.0f, 0.3f, 0.3f);
        sprintf(buf, "EXT TORQUE: %.1f Nm", g_tau_ext);
        glRasterPos2f(x, y);
        for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    }
    
    glColor3f(0.5f, 0.5f, 0.5f);
    glRasterPos2f(-0.98f, -0.95f);
    const char* hint = "A: flex | D: extend | A+D: co-contract | Space: ext torque | R: reset";
    for (const char* c = hint; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
}

static void display_func()
{
    glClear(GL_COLOR_BUFFER_BIT);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    
    draw_pressure_rail();
    draw_cylinders();
    draw_arm();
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
        gluOrtho2D(-1.1f * aspect, 1.1f * aspect, -1.2f, 1.0f);
    } else {
        gluOrtho2D(-1.1f, 1.1f, -1.2f / aspect, 1.0f / aspect);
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
    if (key == 'a' || key == 'A') g_key_a_down = true;
    if (key == 'd' || key == 'D') g_key_d_down = true;
    if (key == ' ') g_key_space_down = true;
}

static void keyboard_up_func(unsigned char key, int x, int y)
{
    (void)x; (void)y;
    if (key == 'a' || key == 'A') g_key_a_down = false;
    if (key == 'd' || key == 'D') g_key_d_down = false;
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
    printf("Antagonist Arm - Mechanically Coupled Hydraulic Joint\n");
    printf("  Two cylinders fighting through a rigid arm\n");
    printf("  Shared pressure rail with direct valve control\n");
    printf("\n");
    printf("Controls:\n");
    printf("  A (hold): FLEX - flow to C1\n");
    printf("  D (hold): EXTEND - flow to C2\n");
    printf("  A+D (hold both): CO-CONTRACT - stiffen joint\n");
    printf("  Space (hold): external torque (combat load)\n");
    printf("  Left drag (up): additional pump flow\n");
    printf("  R: reset\n");
    printf("  Q/ESC: quit\n");
    printf("\n");
    printf("The magic: watch pressure dynamics when both cylinders\n");
    printf("fight through the rigid arm coupling.\n");
    
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("Siegfried Elbow - Antagonist Hydraulics");
    
    glClearColor(0.05f, 0.05f, 0.08f, 1.0f);
    glEnable(GL_LINE_SMOOTH);
    glEnable(GL_POINT_SMOOTH);
    glHint(GL_LINE_SMOOTH_HINT, GL_NICEST);
    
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
