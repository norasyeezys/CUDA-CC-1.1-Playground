// guard_torque_atlas_cuda_gl.cu
//
// Guard Torque Atlas: static workspace map of joint utilization
// using CUDA to compute torques on a 2-DOF planar arm, and OpenGL
// (immediate mode + GLUT) to display a 2D heatmap.
// Target: CC 1.1 / old Quadro-style hardware.
//
// Build (two-stage, like your other programs):
//
//   nvcc -arch=sm_11 -c guard_torque_atlas_cuda_gl.cu -o guard_torque_atlas_cuda_gl.o
//   g++ guard_torque_atlas_cuda_gl.o -o guard_torque_atlas_cuda_gl \
//       -lGL -lGLU -lglut -lcuda -lcudart
//
// Controls (at runtime):
//   Q / ESC : quit
//   W / S   : increase / decrease downward external load at the hand (|Fy_ext|)
//   A / D   : increase / decrease sword mass MS
//   Z / X   : decrease / increase color scaling (how quickly colors saturate)
//
// Angle space (in degrees):
//   Shoulder θ1: from TH1_MIN_DEG to TH1_MAX_DEG
//   Elbow    θ2: from TH2_MIN_DEG to TH2_MAX_DEG
//
// Color meaning:
//   Blue-ish  → small utilization (configuration is trivial)
//   Yellow/Red→ high utilization (closer to torque limits)
//   Over-limit (>100% utilization) is clamped to hottest color.
//
// ---------------------------------------------------------------------

#include <cstdio>
#include <cstdlib>
#include <cmath>

#include <cuda_runtime.h>
#include <GL/glut.h>

// ---------------------------------------------------------------------
// Grid / window configuration
// ---------------------------------------------------------------------

#define NX 128
#define NY 128
#define N  (NX * NY)

static int   g_win_w = 800;
static int   g_win_h = 800;

// Angle bounds in degrees
static const float TH1_MIN_DEG = -20.0f;
static const float TH1_MAX_DEG = 110.0f;
static const float TH2_MIN_DEG =   0.0f;
static const float TH2_MAX_DEG = 140.0f;

// Geometry / mass model (same spirit as guard_stability.cu)
static const float L1   = 0.32f;  // upper arm length (m)
static const float L2   = 0.35f;  // forearm + hand length (m)
static const float L1C  = 0.16f;  // COM of upper arm from shoulder (m)
static const float L2C  = 0.18f;  // COM of forearm+hand from elbow (m)

static float M1   = 4.0f;   // mass of upper arm (kg)
static float M2   = 3.0f;   // mass of forearm+hand (kg)
static float MS   = 2.0f;   // sword mass at tip (kg), adjustable

static const float G          = 9.81f;    // m/s^2
static const float TAU1_MAX   = 1200.0f;  // shoulder torque limit (Nm)
static const float TAU2_MAX   = 800.0f;   // elbow torque limit (Nm)

// External force at hand (global frame)
static float g_Fx_ext = 0.0f;
static float g_Fy_ext = -200.0f; // downward baseline, adjustable

// Color scaling: util_scaled = min(util * g_color_scale, 1)
static float g_color_scale = 10.0f;

// Host/device buffers
static float *h_util = 0;   // utilization per (theta1, theta2)
static float *d_util = 0;

static bool   g_needs_recompute = true;

#define DEG2RAD (3.14159265358979323846f / 180.0f)

// ---------------------------------------------------------------------
// CUDA error helper
// ---------------------------------------------------------------------

#define CUDA_SAFE_CALL(call)                                              \
    do {                                                                  \
        cudaError_t err = call;                                           \
        if (err != cudaSuccess) {                                         \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n",              \
                    (int)err, cudaGetErrorString(err), __FILE__, __LINE__); \
            std::exit(EXIT_FAILURE);                                      \
        }                                                                 \
    } while (0)

// ---------------------------------------------------------------------
// CUDA kernel: compute utilization over angle grid
// ---------------------------------------------------------------------

__global__ void torque_atlas_kernel(float *util_out,
                                    int    nx,
                                    int    ny,
                                    float  th1_min_deg,
                                    float  th1_max_deg,
                                    float  th2_min_deg,
                                    float  th2_max_deg,
                                    float  L1,
                                    float  L2,
                                    float  L1C,
                                    float  L2C,
                                    float  m1,
                                    float  m2,
                                    float  ms,
                                    float  g,
                                    float  tau1_max,
                                    float  tau2_max,
                                    float  Fx_ext,
                                    float  Fy_ext)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix < 0 || ix >= nx || iy < 0 || iy >= ny)
        return;

    int id = iy * nx + ix;

    // Map grid indices to angles in degrees
    float u1 = (nx > 1) ? ((float)ix / (float)(nx - 1)) : 0.0f;
    float u2 = (ny > 1) ? ((float)iy / (float)(ny - 1)) : 0.0f;

    float t1_deg = th1_min_deg + u1 * (th1_max_deg - th1_min_deg);
    float t2_deg = th2_min_deg + u2 * (th2_max_deg - th2_min_deg);

    float t1 = t1_deg * DEG2RAD;
    float t2 = t2_deg * DEG2RAD;

    float t12 = t1 + t2;

    float s1  = sinf(t1);
    float c1  = cosf(t1);
    float s12 = sinf(t12);
    float c12 = cosf(t12);

    // --- External load contribution at hand ---
    //
    // x = L1 cos(t1) + L2 cos(t1 + t2)
    // y = L1 sin(t1) + L2 sin(t1 + t2)
    //
    // ∂x/∂t1 = -L1 sin(t1) - L2 sin(t1 + t2)
    // ∂x/∂t2 = -L2 sin(t1 + t2)
    // ∂y/∂t1 =  L1 cos(t1) + L2 cos(t1 + t2)
    // ∂y/∂t2 =  L2 cos(t1 + t2)

    float dx_dt1 = -L1 * s1  - L2 * s12;
    float dx_dt2 = -L2 * s12;
    float dy_dt1 =  L1 * c1  + L2 * c12;
    float dy_dt2 =  L2 * c12;

    float tau1_ext = dx_dt1 * Fx_ext + dy_dt1 * Fy_ext;
    float tau2_ext = dx_dt2 * Fx_ext + dy_dt2 * Fy_ext;

    // --- Gravity contribution from link masses + sword ---
    //
    // Shoulder joint at origin:
    //   COM1: x1 = L1C cos(t1)
    //   Elbow: xE = L1 cos(t1)
    //   COM2: x2 = xE + L2C cos(t1 + t2)
    //   Sword tip: xe = xE + L2 cos(t1 + t2)
    //
    // Elbow joint at (L1 cos t1, L1 sin t1):
    //   relative COM2 x' = L2C cos(t1 + t2)
    //   relative tip  x' = L2 cos(t1 + t2)
    //
    // Gravity F = (0, -m g) → τ = x * Fy = -m g * x

    float x1   = L1C * c1;
    float xE   = L1   * c1;
    float x2   = xE   + L2C * c12;
    float xe   = xE   + L2   * c12;
    float x2_e = L2C * c12;
    float xe_e = L2   * c12;

    float tau1_grav = -g * (m1 * x1 + m2 * x2 + ms * xe);
    float tau2_grav = -g * (m2 * x2_e + ms * xe_e);

    float tau1 = tau1_ext + tau1_grav;
    float tau2 = tau2_ext + tau2_grav;

    float u1_abs = fabsf(tau1) / tau1_max;
    float u2_abs = fabsf(tau2) / tau2_max;
    float util   = fmaxf(u1_abs, u2_abs);

    util_out[id] = util;
}

// ---------------------------------------------------------------------
// CUDA side: init + recompute wrapper
// ---------------------------------------------------------------------

static void compute_atlas_on_gpu()
{
    if (!h_util) {
        h_util = (float*)std::malloc(N * sizeof(float));
        if (!h_util) {
            fprintf(stderr, "Host allocation failed\n");
            std::exit(EXIT_FAILURE);
        }
    }

    if (!d_util) {
        CUDA_SAFE_CALL(cudaMalloc((void**)&d_util, N * sizeof(float)));
    }

    dim3 block(16, 16, 1);
    dim3 grid((NX + block.x - 1) / block.x,
              (NY + block.y - 1) / block.y,
              1);

    torque_atlas_kernel<<<grid, block>>>(
        d_util,
        NX, NY,
        TH1_MIN_DEG, TH1_MAX_DEG,
        TH2_MIN_DEG, TH2_MAX_DEG,
        L1, L2,
        L1C, L2C,
        M1, M2, MS,
        G,
        TAU1_MAX, TAU2_MAX,
        g_Fx_ext, g_Fy_ext);

    CUDA_SAFE_CALL(cudaGetLastError());
    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    CUDA_SAFE_CALL(cudaMemcpy(h_util,
                              d_util,
                              N * sizeof(float),
                              cudaMemcpyDeviceToHost));

    g_needs_recompute = false;
}

// ---------------------------------------------------------------------
// OpenGL helpers
// ---------------------------------------------------------------------

static void setup_projection()
{
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();

    // Simple 2D view in [-1,1] x [-1,1]
    gluOrtho2D(-1.0, 1.0, -1.0, 1.0);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
}

// Map utilization value (0..1+) to an RGB color
static void color_for_util(float util)
{
    // Scale and clamp
    float c = util * g_color_scale;
    if (c < 0.0f) c = 0.0f;
    if (c > 1.0f) c = 1.0f;

    // Blue → green → yellow → red-ish
    float r = 0.2f * (1.0f - c) + c;       // grows with c
    float g = 0.3f * (1.0f - c) + c * 0.8f;
    float b = 1.0f - c * 0.5f;

    glColor3f(r, g, b);
}

// Draw the heatmap based on h_util
static void draw_heatmap()
{
    if (!h_util) return;

    glDisable(GL_DEPTH_TEST);
    glShadeModel(GL_SMOOTH);

    for (int iy = 0; iy < NY - 1; ++iy) {
        glBegin(GL_TRIANGLE_STRIP);
        for (int ix = 0; ix < NX; ++ix) {
            int id0 = iy * NX + ix;
            int id1 = (iy + 1) * NX + ix;

            float u0 = h_util[id0];
            float u1 = h_util[id1];

            float x  = -1.0f + 2.0f * (float)ix / (float)(NX - 1);
            float y0 = -1.0f + 2.0f * (float)iy / (float)(NY - 1);
            float y1 = -1.0f + 2.0f * (float)(iy + 1) / (float)(NY - 1);

            // upper vertex color
            color_for_util(u0);
            glVertex3f(x, y0, 0.0f);

            // lower vertex color
            color_for_util(u1);
            glVertex3f(x, y1, 0.0f);
        }
        glEnd();
    }

    // Outline box
    glColor3f(1.0f, 1.0f, 1.0f);
    glBegin(GL_LINE_LOOP);
    glVertex3f(-1.0f, -1.0f, 0.01f);
    glVertex3f( 1.0f, -1.0f, 0.01f);
    glVertex3f( 1.0f,  1.0f, 0.01f);
    glVertex3f(-1.0f,  1.0f, 0.01f);
    glEnd();
}

static void display_func()
{
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    if (g_needs_recompute) {
        compute_atlas_on_gpu();
    }

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    draw_heatmap();

    glutSwapBuffers();
}

static void reshape_func(int w, int h)
{
    g_win_w = w;
    g_win_h = h;

    glViewport(0, 0, w, h);
    setup_projection();
}

static void keyboard_func(unsigned char key, int x, int y)
{
    (void)x;
    (void)y;

    if (key == 27 || key == 'q' || key == 'Q') {
        if (h_util) {
            std::free(h_util);
            h_util = 0;
        }
        if (d_util) {
            cudaFree(d_util);
            d_util = 0;
        }
        cudaDeviceReset();
        std::exit(0);
    }

    // Adjust external load and sword mass
    if (key == 'w') {
        g_Fy_ext -= 20.0f; // more downward load (more demanding)
        printf("Fy_ext = %g N\n", g_Fy_ext);
        g_needs_recompute = true;
    }
    if (key == 's') {
        g_Fy_ext += 20.0f; // less downward load
        printf("Fy_ext = %g N\n", g_Fy_ext);
        g_needs_recompute = true;
    }
    if (key == 'a') {
        MS += 0.5f;
        if (MS < 0.0f) MS = 0.0f;
        printf("Sword mass MS = %g kg\n", MS);
        g_needs_recompute = true;
    }
    if (key == 'd') {
        MS -= 0.5f;
        if (MS < 0.0f) MS = 0.0f;
        printf("Sword mass MS = %g kg\n", MS);
        g_needs_recompute = true;
    }
    if (key == 'z') {
        g_color_scale *= 0.8f;
        if (g_color_scale < 1.0f) g_color_scale = 1.0f;
        printf("Color scale = %g\n", g_color_scale);
    }
    if (key == 'x') {
        g_color_scale *= 1.25f;
        if (g_color_scale > 50.0f) g_color_scale = 50.0f;
        printf("Color scale = %g\n", g_color_scale);
    }

    glutPostRedisplay();
}

static void idle_func()
{
    // No time integration here; only redraw as needed
    glutPostRedisplay();
}

// ---------------------------------------------------------------------
// main
// ---------------------------------------------------------------------

int main(int argc, char **argv)
{
    printf("Guard Torque Atlas (CUDA + immediate-mode OpenGL, CC 1.1)\n");
    printf("  Grid: %d x %d (%d samples)\n", NX, NY, N);
    printf("  Theta1 range: [%g, %g] deg\n", TH1_MIN_DEG, TH1_MAX_DEG);
    printf("  Theta2 range: [%g, %g] deg\n", TH2_MIN_DEG, TH2_MAX_DEG);
    printf("  Initial sword mass MS = %g kg\n", MS);
    printf("  Initial external Fy_ext = %g N\n", g_Fy_ext);
    printf("  Controls:\n");
    printf("    Q / ESC : quit\n");
    printf("    W / S   : increase / decrease downward load (Fy_ext)\n");
    printf("    A / D   : increase / decrease sword mass MS\n");
    printf("    Z / X   : decrease / increase color scaling\n");

    // Init GLUT / GL
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("Guard Torque Atlas (CUDA + GL)");

    glClearColor(0.03f, 0.03f, 0.05f, 1.0f);
    setup_projection();

    // Init CUDA
    CUDA_SAFE_CALL(cudaSetDevice(0));

    // Precompute once so first frame is not blank
    compute_atlas_on_gpu();

    // Callbacks
    glutDisplayFunc(display_func);
    glutReshapeFunc(reshape_func);
    glutKeyboardFunc(keyboard_func);
    glutIdleFunc(idle_func);

    glutMainLoop();
    return 0;
}

