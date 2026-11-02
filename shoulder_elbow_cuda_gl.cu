// shoulder_elbow_cuda_gl.cu
//
// TWO-JOINT ARM: Shoulder + Elbow
// Four antagonist cylinders, one shared pressure rail.
// This is Siegfried's arm.
//
// Kinematics:
//   Link 1 (upper arm): pivot at origin, angle theta_s
//   Link 2 (forearm): pivot at end of link 1, angle theta_e (relative)
//
// Dynamics (2-link planar arm):
//   M(q) * q'' + C(q,q') * q' + G(q) = tau_hydraulic + tau_external
//
//   M = [M11  M12]    mass matrix (configuration dependent)
//       [M21  M22]
//
//   The coupling term M12 = M21 is what makes this interesting:
//   shoulder acceleration creates elbow torque and vice versa.
//
// Hydraulics:
//   4 cylinders: S1, S2 (shoulder), E1, E2 (elbow)
//   All fed from one pressure rail
//   When the arm moves fast, all 4 compete for flow
//
// Controls:
//   W/S: shoulder flex/extend
//   A/D: elbow flex/extend
//   Space: external force at hand (combat load)
//   R: reset
//   Q/ESC: quit
//
// Build:
//   nvcc -arch=sm_11 -c shoulder_elbow_cuda_gl.cu -o shoulder_elbow_cuda_gl.o
//   g++ shoulder_elbow_cuda_gl.o -o shoulder_elbow \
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

// Link geometry
static float g_L1 = 0.30f;    // upper arm length [m]
static float g_L2 = 0.28f;    // forearm length [m]
static float g_m1 = 2.0f;     // upper arm mass [kg]
static float g_m2 = 1.5f;     // forearm + hand mass [kg]

// Link inertias (about own COM, approximated as rods)
static float g_I1 = 0.015f;   // kg·m²
static float g_I2 = 0.010f;   // kg·m²

// COM positions (fraction of link length from proximal joint)
static const float g_c1 = 0.5f;
static const float g_c2 = 0.5f;

// Joint damping
static const float g_b_shoulder = 0.8f;   // N·m·s/rad
static const float g_b_elbow    = 0.5f;   // N·m·s/rad

// Gravity
static const float g_gravity = 9.81f;     // m/s²

// Cylinder geometry (all identical)
static const float g_piston_area  = 4.91e-4f;   // m² (25mm bore)
static const float g_stroke_max   = 0.05f;      // m
static const float g_dead_volume  = 5.0e-6f;    // m³

// Moment arms (cylinder attachment radius from joint)
static const float g_r_shoulder = 0.035f;   // m
static const float g_r_elbow    = 0.030f;   // m

// Hydraulic parameters
static const float g_bulk_modulus = 1.4e9f;     // Pa
static const float g_rail_volume  = 4.0e-5f;    // m³ (40 mL - bigger for 4 cylinders)
static const float g_Cd           = 2.0e-8f;    // orifice coefficient

// Angle limits
static const float g_theta_s_min = -1.0f;    // shoulder limits [rad]
static const float g_theta_s_max =  2.0f;
static const float g_theta_e_min = -0.2f;    // elbow limits (can't hyperextend much)
static const float g_theta_e_max =  2.5f;

// Flow command magnitude
static const float g_Q_command = 3.5e-5f;   // m³/s when key held

// External force at hand
static const float g_F_ext_max = 200.0f;    // N

// Window
static int g_win_w = 1400;
static int g_win_h = 900;

// Host state copies
static float g_theta_s_host = 0.0f, g_omega_s_host = 0.0f;
static float g_theta_e_host = 0.0f, g_omega_e_host = 0.0f;
static float g_Ps1_host = 5.0e5f, g_Ps2_host = 5.0e5f;
static float g_Pe1_host = 5.0e5f, g_Pe2_host = 5.0e5f;
static float g_Prail_host = 5.0e5f;

// Keyboard state
static bool g_key_w_down = false;  // shoulder flex
static bool g_key_s_down = false;  // shoulder extend
static bool g_key_a_down = false;  // elbow flex
static bool g_key_d_down = false;  // elbow extend
static bool g_key_space_down = false;

// Time
static const float g_dt = 5.0e-7f;       // 0.5 microseconds (very stiff!)
static const int   g_steps_frame = 2000; // 1ms per frame

// ---------------- CUDA device state ----------------

// Joint states
__device__ float d_theta_s = 0.5f;   // shoulder angle [rad]
__device__ float d_omega_s = 0.0f;   // shoulder angular velocity
__device__ float d_theta_e = 1.0f;   // elbow angle [rad] (starts bent)
__device__ float d_omega_e = 0.0f;   // elbow angular velocity

// Cylinder pressures
__device__ float d_Ps1 = 5.0e5f;     // shoulder flexor
__device__ float d_Ps2 = 5.0e5f;     // shoulder extensor
__device__ float d_Pe1 = 5.0e5f;     // elbow flexor
__device__ float d_Pe2 = 5.0e5f;     // elbow extensor

// Shared rail
__device__ float d_Prail = 5.0e5f;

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

__device__ float cylinder_position(float theta, float r)
{
    // Piston position from joint angle
    // Offset to middle of stroke at theta=0
    return r * sinf(theta) + 0.025f;
}

__device__ float clamp(float x, float lo, float hi)
{
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

// State vector: [theta_s, omega_s, theta_e, omega_e, Ps1, Ps2, Pe1, Pe2, Prail]
// Indices:         0        1        2        3       4    5    6    7     8

__device__ void compute_derivs(
    const float* y,
    float L1, float L2, float m1, float m2, float I1, float I2,
    float c1, float c2, float gravity,
    float b_s, float b_e, float r_s, float r_e, float A,
    float beta, float V0, float V_rail, float Cd,
    float Qs1_in, float Qs2_in, float Qe1_in, float Qe2_in,
    float F_ext_x, float F_ext_y,
    float* dy)
{
    float theta_s = y[0], omega_s = y[1];
    float theta_e = y[2], omega_e = y[3];
    float Ps1 = y[4], Ps2 = y[5];
    float Pe1 = y[6], Pe2 = y[7];
    float Prail = y[8];
    
    // Trig values
    float c_s = cosf(theta_s);
    float s_s = sinf(theta_s);
    float c_e = cosf(theta_e);
    float s_e = sinf(theta_e);
    float c_se = cosf(theta_s + theta_e);
    float s_se = sinf(theta_s + theta_e);
    
    // ========== 2-LINK ARM DYNAMICS ==========
    // Mass matrix elements (Spong robotics textbook formulation)
    float lc1 = c1 * L1;
    float lc2 = c2 * L2;
    
    float M11 = I1 + I2 + m1*lc1*lc1 + m2*(L1*L1 + lc2*lc2 + 2.0f*L1*lc2*c_e);
    float M12 = I2 + m2*(lc2*lc2 + L1*lc2*c_e);
    float M22 = I2 + m2*lc2*lc2;
    
    // Coriolis/centrifugal terms
    float h = m2 * L1 * lc2 * s_e;
    float C1 = -h * omega_e * omega_e - 2.0f * h * omega_s * omega_e;
    float C2 = h * omega_s * omega_s;
    
    // Gravity terms
    float G1 = (m1*lc1 + m2*L1) * gravity * c_s + m2*lc2*gravity*c_se;
    float G2 = m2 * lc2 * gravity * c_se;
    
    // ========== HYDRAULIC TORQUES ==========
    // Shoulder cylinders
    float tau_s1 = Ps1 * A * r_s * cosf(theta_s);   // flexor (positive theta)
    float tau_s2 = -Ps2 * A * r_s * cosf(theta_s);  // extensor (negative theta)
    float tau_s_hyd = tau_s1 + tau_s2;
    
    // Elbow cylinders
    float tau_e1 = Pe1 * A * r_e * cosf(theta_e);
    float tau_e2 = -Pe2 * A * r_e * cosf(theta_e);
    float tau_e_hyd = tau_e1 + tau_e2;
    
    // ========== EXTERNAL FORCE (at hand) ==========
    // Jacobian transpose maps hand force to joint torques
    // Hand position: x = L1*s_s + L2*s_se, y = -L1*c_s - L2*c_se
    // J = [L1*c_s + L2*c_se,  L2*c_se]
    //     [L1*s_s + L2*s_se,  L2*s_se]
    float tau_ext_s = F_ext_x * (L1*c_s + L2*c_se) + F_ext_y * (L1*s_s + L2*s_se);
    float tau_ext_e = F_ext_x * L2*c_se + F_ext_y * L2*s_se;
    
    // ========== TOTAL JOINT TORQUES ==========
    float tau_s = tau_s_hyd - b_s * omega_s - G1 - C1 + tau_ext_s;
    float tau_e = tau_e_hyd - b_e * omega_e - G2 - C2 + tau_ext_e;
    
    // ========== SOLVE FOR ACCELERATIONS ==========
    // M * [alpha_s; alpha_e] = [tau_s; tau_e]
    // Invert 2x2 mass matrix
    float det = M11 * M22 - M12 * M12;
    float inv_det = 1.0f / det;
    
    float alpha_s = inv_det * (M22 * tau_s - M12 * tau_e);
    float alpha_e = inv_det * (-M12 * tau_s + M11 * tau_e);
    
    // ========== PISTON KINEMATICS ==========
    // Shoulder pistons
    float v_s1 = r_s * omega_s * cosf(theta_s);
    float v_s2 = -r_s * omega_s * cosf(theta_s);
    
    // Elbow pistons
    float v_e1 = r_e * omega_e * cosf(theta_e);
    float v_e2 = -r_e * omega_e * cosf(theta_e);
    
    // ========== CYLINDER VOLUMES ==========
    float x_s1 = clamp(cylinder_position(theta_s, r_s), 0.0f, 0.05f);
    float x_s2 = clamp(cylinder_position(-theta_s, r_s), 0.0f, 0.05f);
    float x_e1 = clamp(cylinder_position(theta_e, r_e), 0.0f, 0.05f);
    float x_e2 = clamp(cylinder_position(-theta_e, r_e), 0.0f, 0.05f);
    
    float Vs1 = V0 + A * x_s1;
    float Vs2 = V0 + A * x_s2;
    float Ve1 = V0 + A * x_e1;
    float Ve2 = V0 + A * x_e2;
    
    // ========== ORIFICE FLOWS ==========
    float Qs1_orif = orifice_flow(Prail, Ps1, Cd);
    float Qs2_orif = orifice_flow(Prail, Ps2, Cd);
    float Qe1_orif = orifice_flow(Prail, Pe1, Cd);
    float Qe2_orif = orifice_flow(Prail, Pe2, Cd);
    
    // ========== DERIVATIVES ==========
    // Joint angles
    dy[0] = omega_s;
    dy[1] = alpha_s;
    dy[2] = omega_e;
    dy[3] = alpha_e;
    
    // Cylinder pressures
    dy[4] = (beta / Vs1) * (Qs1_orif + Qs1_in - A * v_s1);
    dy[5] = (beta / Vs2) * (Qs2_orif + Qs2_in - A * v_s2);
    dy[6] = (beta / Ve1) * (Qe1_orif + Qe1_in - A * v_e1);
    dy[7] = (beta / Ve2) * (Qe2_orif + Qe2_in - A * v_e2);
    
    // Rail pressure (all 4 orifices draw from it)
    dy[8] = (beta / V_rail) * (-Qs1_orif - Qs2_orif - Qe1_orif - Qe2_orif);
}

__global__ void rk4_step_kernel(
    float L1, float L2, float m1, float m2, float I1, float I2,
    float c1, float c2, float gravity,
    float b_s, float b_e, float r_s, float r_e, float A,
    float beta, float V0, float stroke_max, float V_rail, float Cd,
    float Qs1_in, float Qs2_in, float Qe1_in, float Qe2_in,
    float F_ext_x, float F_ext_y,
    float theta_s_min, float theta_s_max,
    float theta_e_min, float theta_e_max,
    float dt)
{
    if (blockIdx.x || threadIdx.x) return;
    
    float y[9], dy1[9], dy2[9], dy3[9], dy4[9], yt[9];
    
    // Load state
    y[0] = d_theta_s; y[1] = d_omega_s;
    y[2] = d_theta_e; y[3] = d_omega_e;
    y[4] = d_Ps1; y[5] = d_Ps2;
    y[6] = d_Pe1; y[7] = d_Pe2;
    y[8] = d_Prail;
    
    // RK4
    compute_derivs(y, L1, L2, m1, m2, I1, I2, c1, c2, gravity,
                   b_s, b_e, r_s, r_e, A, beta, V0, V_rail, Cd,
                   Qs1_in, Qs2_in, Qe1_in, Qe2_in, F_ext_x, F_ext_y, dy1);
    
    for (int i = 0; i < 9; ++i) yt[i] = y[i] + 0.5f * dt * dy1[i];
    compute_derivs(yt, L1, L2, m1, m2, I1, I2, c1, c2, gravity,
                   b_s, b_e, r_s, r_e, A, beta, V0, V_rail, Cd,
                   Qs1_in, Qs2_in, Qe1_in, Qe2_in, F_ext_x, F_ext_y, dy2);
    
    for (int i = 0; i < 9; ++i) yt[i] = y[i] + 0.5f * dt * dy2[i];
    compute_derivs(yt, L1, L2, m1, m2, I1, I2, c1, c2, gravity,
                   b_s, b_e, r_s, r_e, A, beta, V0, V_rail, Cd,
                   Qs1_in, Qs2_in, Qe1_in, Qe2_in, F_ext_x, F_ext_y, dy3);
    
    for (int i = 0; i < 9; ++i) yt[i] = y[i] + dt * dy3[i];
    compute_derivs(yt, L1, L2, m1, m2, I1, I2, c1, c2, gravity,
                   b_s, b_e, r_s, r_e, A, beta, V0, V_rail, Cd,
                   Qs1_in, Qs2_in, Qe1_in, Qe2_in, F_ext_x, F_ext_y, dy4);
    
    for (int i = 0; i < 9; ++i) {
        y[i] += dt / 6.0f * (dy1[i] + 2.0f*dy2[i] + 2.0f*dy3[i] + dy4[i]);
    }
    
    // Joint limits
    if (y[0] < theta_s_min) { y[0] = theta_s_min; if (y[1] < 0) y[1] = 0; }
    if (y[0] > theta_s_max) { y[0] = theta_s_max; if (y[1] > 0) y[1] = 0; }
    if (y[2] < theta_e_min) { y[2] = theta_e_min; if (y[3] < 0) y[3] = 0; }
    if (y[2] > theta_e_max) { y[2] = theta_e_max; if (y[3] > 0) y[3] = 0; }
    
    // Pressure floors
    float P_min = 1.0e4f;
    if (y[4] < P_min) y[4] = P_min;
    if (y[5] < P_min) y[5] = P_min;
    if (y[6] < P_min) y[6] = P_min;
    if (y[7] < P_min) y[7] = P_min;
    if (y[8] < P_min) y[8] = P_min;
    
    // Store
    d_theta_s = y[0]; d_omega_s = y[1];
    d_theta_e = y[2]; d_omega_e = y[3];
    d_Ps1 = y[4]; d_Ps2 = y[5];
    d_Pe1 = y[6]; d_Pe2 = y[7];
    d_Prail = y[8];
}

// ---------------- State management ----------------

static void init_cuda_state()
{
    CUDA_SAFE_CALL(cudaSetDevice(0));
    
    float theta_s_init = 0.5f;
    float theta_e_init = 1.2f;
    float zero = 0.0f;
    float P_init = 5.0e5f;
    
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_theta_s, &theta_s_init, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_omega_s, &zero, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_theta_e, &theta_e_init, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_omega_e, &zero, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_Ps1, &P_init, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_Ps2, &P_init, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_Pe1, &P_init, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_Pe2, &P_init, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_Prail, &P_init, sizeof(float)));
    
    g_theta_s_host = theta_s_init;
    g_omega_s_host = 0.0f;
    g_theta_e_host = theta_e_init;
    g_omega_e_host = 0.0f;
    g_Ps1_host = P_init;
    g_Ps2_host = P_init;
    g_Pe1_host = P_init;
    g_Pe2_host = P_init;
    g_Prail_host = P_init;
}

static void step_simulation()
{
    // Commanded flows from keyboard
    float Qs1_in = 0.0f, Qs2_in = 0.0f;
    float Qe1_in = 0.0f, Qe2_in = 0.0f;
    
    if (g_key_w_down) Qs1_in = g_Q_command;  // shoulder flex
    if (g_key_s_down) Qs2_in = g_Q_command;  // shoulder extend
    if (g_key_a_down) Qe1_in = g_Q_command;  // elbow flex
    if (g_key_d_down) Qe2_in = g_Q_command;  // elbow extend
    
    // External force at hand
    float F_ext_x = 0.0f, F_ext_y = 0.0f;
    if (g_key_space_down) {
        // Force pointing inward/downward (like blocking a strike)
        F_ext_y = g_F_ext_max;
    }
    
    for (int i = 0; i < g_steps_frame; ++i) {
        rk4_step_kernel<<<1, 1>>>(
            g_L1, g_L2, g_m1, g_m2, g_I1, g_I2, g_c1, g_c2, g_gravity,
            g_b_shoulder, g_b_elbow, g_r_shoulder, g_r_elbow, g_piston_area,
            g_bulk_modulus, g_dead_volume, g_stroke_max, g_rail_volume, g_Cd,
            Qs1_in, Qs2_in, Qe1_in, Qe2_in,
            F_ext_x, F_ext_y,
            g_theta_s_min, g_theta_s_max, g_theta_e_min, g_theta_e_max,
            g_dt);
        CUDA_SAFE_CALL(cudaGetLastError());
    }
    CUDA_SAFE_CALL(cudaDeviceSynchronize());
    
    CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_theta_s_host, d_theta_s, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_omega_s_host, d_omega_s, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_theta_e_host, d_theta_e, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_omega_e_host, d_omega_e, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_Ps1_host, d_Ps1, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_Ps2_host, d_Ps2, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_Pe1_host, d_Pe1, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_Pe2_host, d_Pe2, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_Prail_host, d_Prail, sizeof(float)));
}

// ---------------- OpenGL ----------------

static void pressure_color(float P, float* r, float* g, float* b)
{
    float P_norm = (P - 1.0e5f) / (30.0e5f - 1.0e5f);
    if (P_norm < 0.0f) P_norm = 0.0f;
    if (P_norm > 1.0f) P_norm = 1.0f;
    *r = 0.15f + 0.75f * P_norm;
    *g = 0.25f * (1.0f - P_norm);
    *b = 0.75f * (1.0f - P_norm);
}

static void draw_arm()
{
    float theta_s = g_theta_s_host;
    float theta_e = g_theta_e_host;
    
    float L1 = 0.5f;  // visual scale
    float L2 = 0.45f;
    
    // Shoulder pivot at origin (shifted up for visibility)
    float ox = -0.2f, oy = 0.3f;
    
    // Upper arm endpoint
    float x1 = ox + L1 * sinf(theta_s);
    float y1 = oy - L1 * cosf(theta_s);
    
    // Hand endpoint
    float x2 = x1 + L2 * sinf(theta_s + theta_e);
    float y2 = y1 - L2 * cosf(theta_s + theta_e);
    
    // Upper arm
    glColor3f(0.6f, 0.55f, 0.5f);
    glLineWidth(12.0f);
    glBegin(GL_LINES);
    glVertex2f(ox, oy);
    glVertex2f(x1, y1);
    glEnd();
    
    // Forearm
    glColor3f(0.65f, 0.6f, 0.52f);
    glLineWidth(10.0f);
    glBegin(GL_LINES);
    glVertex2f(x1, y1);
    glVertex2f(x2, y2);
    glEnd();
    
    // Hand
    glColor3f(0.7f, 0.65f, 0.55f);
    glPointSize(18.0f);
    glBegin(GL_POINTS);
    glVertex2f(x2, y2);
    glEnd();
    
    // Shoulder joint
    glColor3f(0.4f, 0.4f, 0.45f);
    glPointSize(22.0f);
    glBegin(GL_POINTS);
    glVertex2f(ox, oy);
    glEnd();
    
    // Elbow joint
    glColor3f(0.45f, 0.45f, 0.5f);
    glPointSize(18.0f);
    glBegin(GL_POINTS);
    glVertex2f(x1, y1);
    glEnd();
    
    // External force indicator
    if (g_key_space_down) {
        glColor3f(1.0f, 0.3f, 0.2f);
        glLineWidth(3.0f);
        glBegin(GL_LINES);
        glVertex2f(x2, y2);
        glVertex2f(x2, y2 + 0.15f);
        glVertex2f(x2, y2 + 0.15f);
        glVertex2f(x2 - 0.03f, y2 + 0.12f);
        glVertex2f(x2, y2 + 0.15f);
        glVertex2f(x2 + 0.03f, y2 + 0.12f);
        glEnd();
    }
}

static void draw_cylinder_indicator(float cx, float cy, float P, const char* label, bool active)
{
    float r, g, b;
    pressure_color(P, &r, &g, &b);
    
    // Cylinder body
    if (active) {
        glColor3f(r + 0.2f, g + 0.2f, b + 0.1f);
    } else {
        glColor3f(r, g, b);
    }
    
    glBegin(GL_QUADS);
    glVertex2f(cx - 0.04f, cy - 0.06f);
    glVertex2f(cx + 0.04f, cy - 0.06f);
    glVertex2f(cx + 0.04f, cy + 0.06f);
    glVertex2f(cx - 0.04f, cy + 0.06f);
    glEnd();
    
    // Border
    glColor3f(0.4f, 0.4f, 0.45f);
    glLineWidth(2.0f);
    glBegin(GL_LINE_LOOP);
    glVertex2f(cx - 0.04f, cy - 0.06f);
    glVertex2f(cx + 0.04f, cy - 0.06f);
    glVertex2f(cx + 0.04f, cy + 0.06f);
    glVertex2f(cx - 0.04f, cy + 0.06f);
    glEnd();
    
    // Label
    glColor3f(0.8f, 0.8f, 0.8f);
    glRasterPos2f(cx - 0.02f, cy - 0.1f);
    for (const char* c = label; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
}

static void draw_hydraulics()
{
    // Pressure rail (top bar)
    float rr, rg, rb;
    pressure_color(g_Prail_host, &rr, &rg, &rb);
    
    glColor3f(rr, rg, rb);
    glLineWidth(10.0f);
    glBegin(GL_LINES);
    glVertex2f(-0.95f, 0.85f);
    glVertex2f(-0.45f, 0.85f);
    glEnd();
    
    // Rail border
    glColor3f(0.3f, 0.3f, 0.35f);
    glLineWidth(2.0f);
    glBegin(GL_LINE_LOOP);
    glVertex2f(-0.96f, 0.82f);
    glVertex2f(-0.44f, 0.82f);
    glVertex2f(-0.44f, 0.88f);
    glVertex2f(-0.96f, 0.88f);
    glEnd();
    
    // Rail label
    glColor3f(0.7f, 0.7f, 0.7f);
    glRasterPos2f(-0.78f, 0.9f);
    const char* rl = "PRESSURE RAIL";
    for (const char* c = rl; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
    
    // Cylinder indicators
    draw_cylinder_indicator(-0.88f, 0.7f, g_Ps1_host, "S1", g_key_w_down);
    draw_cylinder_indicator(-0.76f, 0.7f, g_Ps2_host, "S2", g_key_s_down);
    draw_cylinder_indicator(-0.60f, 0.7f, g_Pe1_host, "E1", g_key_a_down);
    draw_cylinder_indicator(-0.48f, 0.7f, g_Pe2_host, "E2", g_key_d_down);
    
    // Connection lines
    glColor3f(0.35f, 0.35f, 0.4f);
    glLineWidth(2.0f);
    glBegin(GL_LINES);
    glVertex2f(-0.88f, 0.76f); glVertex2f(-0.88f, 0.82f);
    glVertex2f(-0.76f, 0.76f); glVertex2f(-0.76f, 0.82f);
    glVertex2f(-0.60f, 0.76f); glVertex2f(-0.60f, 0.82f);
    glVertex2f(-0.48f, 0.76f); glVertex2f(-0.48f, 0.82f);
    glEnd();
    
    // Labels for shoulder/elbow groups
    glColor3f(0.6f, 0.8f, 1.0f);
    glRasterPos2f(-0.88f, 0.56f);
    const char* sl = "SHOULDER";
    for (const char* c = sl; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
    
    glColor3f(1.0f, 0.8f, 0.6f);
    glRasterPos2f(-0.6f, 0.56f);
    const char* el = "ELBOW";
    for (const char* c = el; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
}

static void draw_gauges()
{
    char buf[128];
    float x = 0.5f;
    float y = 0.85f;
    float dy = -0.07f;
    
    glColor3f(0.95f, 0.9f, 0.4f);
    sprintf(buf, "SIEGFRIED ARM");
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    y += dy * 0.3f;
    glColor3f(0.7f, 0.7f, 0.7f);
    
    sprintf(buf, "Shoulder: %+5.1f deg  %+6.1f deg/s", 
            g_theta_s_host * 180.0f / 3.14159f, g_omega_s_host * 180.0f / 3.14159f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    sprintf(buf, "Elbow:    %+5.1f deg  %+6.1f deg/s",
            g_theta_e_host * 180.0f / 3.14159f, g_omega_e_host * 180.0f / 3.14159f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    y += dy * 0.5f;
    
    sprintf(buf, "Rail: %.1f bar", g_Prail_host / 1.0e5f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    glColor3f(0.5f, 0.8f, 1.0f);
    sprintf(buf, "S1: %5.1f bar  S2: %5.1f bar", g_Ps1_host / 1.0e5f, g_Ps2_host / 1.0e5f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    glColor3f(1.0f, 0.8f, 0.5f);
    sprintf(buf, "E1: %5.1f bar  E2: %5.1f bar", g_Pe1_host / 1.0e5f, g_Pe2_host / 1.0e5f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    // Command state
    y += dy * 0.5f;
    glColor3f(0.9f, 0.9f, 0.5f);
    
    const char* s_cmd = g_key_w_down ? "FLEX" : (g_key_s_down ? "EXTEND" : "-");
    const char* e_cmd = g_key_a_down ? "FLEX" : (g_key_d_down ? "EXTEND" : "-");
    sprintf(buf, "Shoulder: %s  Elbow: %s", s_cmd, e_cmd);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    if (g_key_space_down) {
        glColor3f(1.0f, 0.4f, 0.3f);
        sprintf(buf, "** EXTERNAL LOAD **");
        glRasterPos2f(x, y);
        for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    }
    
    // Controls hint
    glColor3f(0.5f, 0.5f, 0.5f);
    glRasterPos2f(-0.98f, -0.95f);
    const char* hint = "W/S: shoulder | A/D: elbow | Space: combat load | R: reset | Q: quit";
    for (const char* c = hint; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
}

static void display_func()
{
    glClear(GL_COLOR_BUFFER_BIT);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    
    draw_arm();
    draw_hydraulics();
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
    gluOrtho2D(-1.1f * aspect, 1.1f * aspect, -1.1f, 1.1f);
    glMatrixMode(GL_MODELVIEW);
}

static void keyboard_func(unsigned char key, int x, int y)
{
    (void)x; (void)y;
    
    if (key == 27 || key == 'q' || key == 'Q') {
        cudaDeviceReset();
        std::exit(0);
    }
    if (key == 'r' || key == 'R') init_cuda_state();
    if (key == 'w' || key == 'W') g_key_w_down = true;
    if (key == 's' || key == 'S') g_key_s_down = true;
    if (key == 'a' || key == 'A') g_key_a_down = true;
    if (key == 'd' || key == 'D') g_key_d_down = true;
    if (key == ' ') g_key_space_down = true;
}

static void keyboard_up_func(unsigned char key, int x, int y)
{
    (void)x; (void)y;
    if (key == 'w' || key == 'W') g_key_w_down = false;
    if (key == 's' || key == 'S') g_key_s_down = false;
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
    if (argc >= 2) g_L1 = (float)std::atof(argv[1]);
    if (argc >= 3) g_L2 = (float)std::atof(argv[2]);
    if (argc >= 4) g_m1 = (float)std::atof(argv[3]);
    if (argc >= 5) g_m2 = (float)std::atof(argv[4]);

    g_I1 = (1.0f/12.0f) * g_m1 * g_L1 * g_L1;
    g_I2 = (1.0f/12.0f) * g_m2 * g_L2 * g_L2;

    printf("========================================\n");
    printf("  SIEGFRIED ARM - Shoulder + Elbow\n");
    printf("  4 Antagonist Cylinders, Shared Rail\n");
    printf("========================================\n\n");
    printf("Values:\n");
    printf("Upper Length = %f m\n", g_L1);
    printf("Lower Length = %f m\n", g_L2);
    printf("Upper Mass = %f kg\n", g_m1);
    printf("Lower Mass = %f kg\n", g_m2);
    printf("Physics:\n");
    printf("  - 2-link planar arm with full coupling\n");
    printf("  - Mass matrix, Coriolis, gravity\n");
    printf("  - 4 hydraulic cylinders (2 per joint)\n");
    printf("  - Single pressure rail for all\n\n");
    printf("Controls:\n");
    printf("  W: shoulder flex    S: shoulder extend\n");
    printf("  A: elbow flex       D: elbow extend\n");
    printf("  Space: external force at hand\n");
    printf("  R: reset   Q/ESC: quit\n\n");
    printf("Watch for:\n");
    printf("  - Coupling: shoulder motion affects elbow\n");
    printf("  - Flow competition when multiple joints move\n");
    printf("  - Pressure transients during impacts\n\n");
    
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("Siegfried Arm - Hydraulic 2-DOF");
    
    glClearColor(0.05f, 0.05f, 0.08f, 1.0f);
    glEnable(GL_LINE_SMOOTH);
    glEnable(GL_POINT_SMOOTH);
    glHint(GL_LINE_SMOOTH_HINT, GL_NICEST);
    
    init_cuda_state();
    
    glutDisplayFunc(display_func);
    glutReshapeFunc(reshape_func);
    glutKeyboardFunc(keyboard_func);
    glutKeyboardUpFunc(keyboard_up_func);
    glutIdleFunc(idle_func);
    
    glutMainLoop();
    return 0;
}
