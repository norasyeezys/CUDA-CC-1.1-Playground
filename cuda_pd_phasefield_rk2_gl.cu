// cuda_pd_phasefield_rk2_gl.cu
//
// Phase portrait / vector field for a PD-controlled joint under gravity.
// State: (theta, omega)
//   dtheta/dt = omega
//   domega/dt = -Kp * theta - Kd * omega - G * sin(theta)
//
// GPU does both:
//   1) Vector field over a grid in (theta, omega) space
//   2) One RK2 trajectory from (theta0, omega0)
//
// OpenGL draws:
//   - Grid + axes
//   - Vector field arrows (lines)
//   - RK2 trajectory (line strip)
//
// Build:
//   nvcc -arch=sm_11 -c cuda_pd_phasefield_rk2_gl.cu -o cuda_pd_phasefield_rk2_gl.o
//   g++ cuda_pd_phasefield_rk2_gl.o -o cuda_pd_phasefield_rk2_gl \
//       -L/usr/local/cuda/lib64 -lcudart -lGL -lGLU -lglut
//
// Run (all args optional):
//   ./cuda_pd_phasefield_rk2_gl [Kp] [Kd] [G] [theta0] [omega0] [T]
//
//   Kp     = proportional gain (default 20)
//   Kd     = derivative gain   (default 4)
//   G      = gravity torque gain (default 9.81)
//   theta0 = initial angle (rad, default 0.5)
//   omega0 = initial angular velocity (rad/s, default 0)
//   T      = total simulation time (default 10)
//
// Controls in window:
//   Q / A  : increase / decrease Kp
//   W / S  : increase / decrease Kd
//   E / D  : increase / decrease G
//   R      : recompute vector field + trajectory
//   ESC    : quit

#include <cstdio>
#include <cstdlib>
#include <cmath>

#include <GL/gl.h>
#include <GL/glu.h>
#include <GL/glut.h>

#include <cuda_runtime.h>

// -----------------------------------------
// Discretization
// -----------------------------------------
#define NX 32               // grid in theta-space
#define NY 32               // grid in omega-space
#define TRAJ_STEPS 2048     // points along the RK2 trajectory

// Phase-space ranges
#define THETA_MAX 3.14159265f   // +/- pi
#define OMEGA_MAX 10.0f         // +/- 10 rad/s

// -----------------------------------------
// Host/device parameter struct
// -----------------------------------------
struct PDParams {
    float Kp;      // proportional gain
    float Kd;      // derivative gain
    float G;       // gravity gain
    float theta0;  // initial angle
    float omega0;  // initial angular velocity
    float T;       // total simulation time
};

static PDParams h_params;
__constant__ PDParams d_params;

// -----------------------------------------
// CUDA buffers
// -----------------------------------------
// For vector field: each entry has (x0, y0, x1, y1) in NDC
static float4 *d_arrows = 0;
static float4 *h_arrows = 0;

// For trajectory: each entry has (x, y) in NDC
static float2 *d_traj = 0;
static float2 *h_traj = 0;

// GL window
static int g_win_w = 800;
static int g_win_h = 600;

// -----------------------------------------
// CUDA error macro
// -----------------------------------------
#define CUDA_SAFE_CALL(call)                                             \
    do {                                                                 \
        cudaError_t err = (call);                                        \
        if (err != cudaSuccess) {                                        \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n",             \
                    (int)err, cudaGetErrorString(err), __FILE__, __LINE__); \
            std::exit(EXIT_FAILURE);                                     \
        }                                                                \
    } while (0)

// -----------------------------------------
// Device-side dynamics
// -----------------------------------------
// Given (theta, omega), compute (dtheta, domega)
__device__ void joint_dynamics(float theta, float omega,
                               float &dtheta, float &domega)
{
    dtheta = omega;
    domega = -d_params.Kp * theta
             -d_params.Kd * omega
             -d_params.G  * sinf(theta);
}

// -----------------------------------------
// Kernel: compute vector field arrows
//
// For each grid cell (i,j) in (theta, omega) space:
//   - Map to phase point (theta, omega)
//   - Compute derivative (dtheta, domega)
//   - Normalize derivative to unit vector
//   - Store NDC start/end points for arrow
// -----------------------------------------
__global__ void vector_field_kernel(float4 *arrows)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix >= NX || iy >= NY) return;

    // Map grid index -> physical state
    float theta = -THETA_MAX + 2.0f * THETA_MAX * (float)ix / (float)(NX - 1);
    float omega = -OMEGA_MAX + 2.0f * OMEGA_MAX * (float)iy / (float)(NY - 1);

    // Dynamics
    float dtheta, domega;
    joint_dynamics(theta, omega, dtheta, domega);

    // Normalize derivative
    float mag = sqrtf(dtheta * dtheta + domega * domega);
    if (mag < 1e-6f) {
        dtheta = 0.0f;
        domega = 0.0f;
    } else {
        dtheta /= mag;
        domega /= mag;
    }

    // Map (theta, omega) to NDC
    float x0 = theta / THETA_MAX;   // [-1,1]
    float y0 = omega / OMEGA_MAX;   // [-1,1]

    // Arrow length in NDC units
    const float arrow_scale = 0.05f;
    float x1 = x0 + arrow_scale * dtheta;
    float y1 = y0 + arrow_scale * domega;

    int idx = iy * NX + ix;
    arrows[idx] = make_float4(x0, y0, x1, y1);
}

// -----------------------------------------
// Kernel: RK2 trajectory integration
//
// Integrates one trajectory from (theta0, omega0)
// using RK2 (midpoint) over TRAJ_STEPS points.
// -----------------------------------------
__global__ void rk2_traj_kernel(float2 *traj)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    float dt = d_params.T / (float)(TRAJ_STEPS - 1);

    float theta = d_params.theta0;
    float omega = d_params.omega0;
    float t     = 0.0f;

    for (int i = 0; i < TRAJ_STEPS; ++i) {
        // Map to NDC for plotting
        float x = theta / THETA_MAX;
        float y = omega / OMEGA_MAX;

        // Clamp to [-1,1] just in case
        if (x < -1.0f) x = -1.0f;
        if (x >  1.0f) x =  1.0f;
        if (y < -1.0f) y = -1.0f;
        if (y >  1.0f) y =  1.0f;

        traj[i] = make_float2(x, y);

        // RK2 step
        float k1_theta, k1_omega;
        joint_dynamics(theta, omega, k1_theta, k1_omega);

        float mid_theta = theta + 0.5f * dt * k1_theta;
        float mid_omega = omega + 0.5f * dt * k1_omega;

        float k2_theta, k2_omega;
        joint_dynamics(mid_theta, mid_omega, k2_theta, k2_omega);

        theta += dt * k2_theta;
        omega += dt * k2_omega;
        t     += dt;
    }
}

// -----------------------------------------
// Simulation wrapper: allocate buffers,
// upload params, run kernels, copy to host.
// -----------------------------------------
static void upload_params()
{
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_params,
                                      &h_params,
                                      sizeof(PDParams),
                                      0,
                                      cudaMemcpyHostToDevice));
}

static void run_simulation()
{
    if (!d_arrows) {
        CUDA_SAFE_CALL(cudaMalloc((void**)&d_arrows,
                                  NX * NY * sizeof(float4)));
    }
    if (!d_traj) {
        CUDA_SAFE_CALL(cudaMalloc((void**)&d_traj,
                                  TRAJ_STEPS * sizeof(float2)));
    }
    if (!h_arrows) {
        h_arrows = (float4*)std::malloc(NX * NY * sizeof(float4));
        if (!h_arrows) {
            fprintf(stderr, "Failed to allocate host arrows\n");
            std::exit(EXIT_FAILURE);
        }
    }
    if (!h_traj) {
        h_traj = (float2*)std::malloc(TRAJ_STEPS * sizeof(float2));
        if (!h_traj) {
            fprintf(stderr, "Failed to allocate host traj\n");
            std::exit(EXIT_FAILURE);
        }
    }

    upload_params();

    // Vector field
    dim3 block(8, 8, 1);
    dim3 grid((NX + block.x - 1) / block.x,
              (NY + block.y - 1) / block.y,
              1);
    vector_field_kernel<<<grid, block>>>(d_arrows);

    // Trajectory
    dim3 block_traj(1, 1, 1);
    dim3 grid_traj(1, 1, 1);
    rk2_traj_kernel<<<grid_traj, block_traj>>>(d_traj);

    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    // Copy back
    CUDA_SAFE_CALL(cudaMemcpy(h_arrows, d_arrows,
                              NX * NY * sizeof(float4),
                              cudaMemcpyDeviceToHost));
    CUDA_SAFE_CALL(cudaMemcpy(h_traj, d_traj,
                              TRAJ_STEPS * sizeof(float2),
                              cudaMemcpyDeviceToHost));

    float dt = h_params.T / (float)(TRAJ_STEPS - 1);
    printf("Recomputed: Kp=%.3f, Kd=%.3f, G=%.3f, theta0=%.3f, omega0=%.3f, T=%.3f, dt=%.5f\n",
           h_params.Kp, h_params.Kd, h_params.G,
           h_params.theta0, h_params.omega0, h_params.T, dt);
}

// -----------------------------------------
// Mode-ish defaults (just one "mode": PD joint)
// -----------------------------------------
static void set_defaults()
{
    h_params.Kp     = 20.0f;
    h_params.Kd     = 4.0f;
    h_params.G      = 9.81f;
    h_params.theta0 = 0.5f;   // rad
    h_params.omega0 = 0.0f;   // rad/s
    h_params.T      = 10.0f;  // seconds
}

// -----------------------------------------
// OpenGL drawing
// -----------------------------------------
static void draw_grid()
{
    glLineWidth(1.0f);
    glColor3f(0.2f, 0.2f, 0.2f);

    glBegin(GL_LINES);

    // vertical grid lines
    for (int i = -4; i <= 4; ++i) {
        float x = (float)i / 4.0f;
        glVertex2f(x, -1.0f);
        glVertex2f(x,  1.0f);
    }

    // horizontal grid lines
    for (int j = -4; j <= 4; ++j) {
        float y = (float)j / 4.0f;
        glVertex2f(-1.0f, y);
        glVertex2f( 1.0f, y);
    }

    glEnd();
}

static void draw_axes()
{
    glLineWidth(2.0f);
    glColor3f(0.7f, 0.7f, 0.7f);

    glBegin(GL_LINES);
    // x-axis = omega = 0
    glVertex2f(-1.0f, 0.0f);
    glVertex2f( 1.0f, 0.0f);

    // y-axis = theta = 0
    glVertex2f(0.0f, -1.0f);
    glVertex2f(0.0f,  1.0f);
    glEnd();
}

static void draw_vector_field()
{
    if (!h_arrows) return;

    glLineWidth(1.0f);
    glColor3f(0.4f, 0.7f, 1.0f);

    glBegin(GL_LINES);
    for (int i = 0; i < NX * NY; ++i) {
        float4 a = h_arrows[i];
        glVertex2f(a.x, a.y);
        glVertex2f(a.z, a.w);
    }
    glEnd();
}

static void draw_trajectory()
{
    if (!h_traj) return;

    glLineWidth(2.0f);
    glColor3f(1.0f, 0.3f, 0.3f);

    glBegin(GL_LINE_STRIP);
    for (int i = 0; i < TRAJ_STEPS; ++i) {
        glVertex2f(h_traj[i].x, h_traj[i].y);
    }
    glEnd();
}

static void display_func(void)
{
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    draw_grid();
    draw_axes();
    draw_vector_field();
    draw_trajectory();

    glutSwapBuffers();
}

static void reshape_func(int w, int h)
{
    g_win_w = w;
    g_win_h = h;

    glViewport(0, 0, w, h);

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0);
}

// -----------------------------------------
// Keyboard controls
// -----------------------------------------
static void keyboard_func(unsigned char key, int x, int y)
{
    (void)x;
    (void)y;

    const float dKp = 1.0f;
    const float dKd = 0.5f;
    const float dG  = 1.0f;

    switch (key) {
    case 27: // ESC
        std::exit(0);
        break;

    case 'q':
    case 'Q':
        h_params.Kp += dKp;
        printf("Kp -> %.3f\n", h_params.Kp);
        run_simulation();
        glutPostRedisplay();
        break;

    case 'a':
    case 'A':
        h_params.Kp -= dKp;
        if (h_params.Kp < 0.0f) h_params.Kp = 0.0f;
        printf("Kp -> %.3f\n", h_params.Kp);
        run_simulation();
        glutPostRedisplay();
        break;

    case 'w':
    case 'W':
        h_params.Kd += dKd;
        printf("Kd -> %.3f\n", h_params.Kd);
        run_simulation();
        glutPostRedisplay();
        break;

    case 's':
    case 'S':
        h_params.Kd -= dKd;
        if (h_params.Kd < 0.0f) h_params.Kd = 0.0f;
        printf("Kd -> %.3f\n", h_params.Kd);
        run_simulation();
        glutPostRedisplay();
        break;

    case 'e':
    case 'E':
        h_params.G += dG;
        printf("G  -> %.3f\n", h_params.G);
        run_simulation();
        glutPostRedisplay();
        break;

    case 'd':
    case 'D':
        h_params.G -= dG;
        if (h_params.G < 0.0f) h_params.G = 0.0f;
        printf("G  -> %.3f\n", h_params.G);
        run_simulation();
        glutPostRedisplay();
        break;

    case 'r':
    case 'R':
        printf("Re-running with current params.\n");
        run_simulation();
        glutPostRedisplay();
        break;

    default:
        break;
    }
}

static void idle_func(void)
{
    glutPostRedisplay();
}

// -----------------------------------------
// Main
// -----------------------------------------
int main(int argc, char **argv)
{
    set_defaults();

    if (argc >= 2) h_params.Kp     = (float)std::atof(argv[1]);
    if (argc >= 3) h_params.Kd     = (float)std::atof(argv[2]);
    if (argc >= 4) h_params.G      = (float)std::atof(argv[3]);
    if (argc >= 5) h_params.theta0 = (float)std::atof(argv[4]);
    if (argc >= 6) h_params.omega0 = (float)std::atof(argv[5]);
    if (argc >= 7) h_params.T      = (float)std::atof(argv[6]);

    printf("Controls: \n");
    printf("Q/A → Kp +/-\n");
    printf("W/S → Kd +/-\n");
    printf("E/D → G +/-\n");
    printf("R → recompute & redraw with current params\n");
    printf("Esc → quit\n");

    printf("Initial params: Kp=%.3f, Kd=%.3f, G=%.3f, theta0=%.3f, omega0=%.3f, T=%.3f\n",
           h_params.Kp, h_params.Kd, h_params.G,
           h_params.theta0, h_params.omega0, h_params.T);

    // Init GLUT / GL
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("CUDA PD Joint Phase Field (RK2)");

    // Init CUDA + simulation
    CUDA_SAFE_CALL(cudaSetDevice(0));
    run_simulation();

    // Callbacks
    glutDisplayFunc(display_func);
    glutReshapeFunc(reshape_func);
    glutKeyboardFunc(keyboard_func);
    glutIdleFunc(idle_func);

    glutMainLoop();
    return 0;
}

