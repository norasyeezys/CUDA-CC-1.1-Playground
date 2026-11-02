// ode1d_euler_gl.cu
//
// Simple 1D ODE solved with forward Euler in CUDA and rendered
// as a 2D graph with immediate-mode OpenGL (GLUT).
//
// Example system: y' = -k * y
// State: y(t) (scalar)
// Plot:  x-axis = time in [-1,1], y-axis = y(t) scaled into [-1,1]
//
// This follows the same style as your other CC 1.1 friendly CUDA+GL
// programs (two-step build).
//
// Build:
//   nvcc -arch=sm_11 -c ode1d_euler_gl.cu -o ode1d_euler_gl.o
//   g++ ode1d_euler_gl.o -o ode1d_euler_gl \
//       -L/usr/local/cuda/lib64 -lcudart -lGL -lGLU -lglut
//
// Usage (optional args):
//   ./ode1d_euler_gl [k] [y0] [T]
//
//   k  = decay rate in y' = -k*y        (default 1.0)
//   y0 = initial value y(0)             (default 1.0)
//   T  = total simulated time (seconds) (default 10.0)

#include <cstdio>
#include <cstdlib>
#include <cmath>

#include <GL/gl.h>
#include <GL/glu.h>
#include <GL/glut.h>

#include <cuda_runtime.h>

#define NUM_SAMPLES 2048

// ODE parameters
static float g_k  = 1.0f;  // decay rate
static float g_y0 = 1.0f;  // initial state
static float g_T  = 10.0f; // total duration

// Window
static int g_win_w = 800;
static int g_win_h = 600;

// Host buffer: y(t) mapped to NDC as (time, value)
static float2 *h_points = 0;

// Marker along the curve (0..1), optional
static float g_marker = 0.0f;

#define CUDA_SAFE_CALL(call)                                             \
    do {                                                                 \
        cudaError_t err = (call);                                        \
        if (err != cudaSuccess) {                                        \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n",             \
                    (int)err, cudaGetErrorString(err), __FILE__, __LINE__); \
            std::exit(EXIT_FAILURE);                                     \
        }                                                                \
    } while (0)

// --------------------------------------------------------------------
// Device-side ODE: y' = f(t, y)
// --------------------------------------------------------------------

__device__ float ode_rhs(float t, float y, float k)
{
    // Example: exponential decay
    //   y' = -k * y
    (void)t; // not used here, but kept for generality
    return -k * y;
}

// --------------------------------------------------------------------
// CUDA kernel: forward Euler integration
// --------------------------------------------------------------------

__global__ void ode_euler_kernel(float2 *points,
                                 int     N,
                                 float   y0,
                                 float   k,
                                 float   T)
{
    // Single-thread integrator, same pattern as your templates
    if (blockIdx.x || threadIdx.x) return;

    float dt = T / (float)(N - 1);

    float y = y0;

    // vertical scaling so the graph fits nicely
    const float y_scale = 0.8f;

    for (int i = 0; i < N; ++i) {
        float t = dt * (float)i;

        // map to clip-space x in [-1,1]
        float x_ndc = -1.0f + 2.0f * (float)i / (float)(N - 1);
        float y_ndc = y * y_scale;

        // clamp y to [-1,1] so it stays in-view
        if (y_ndc < -1.0f) y_ndc = -1.0f;
        if (y_ndc >  1.0f) y_ndc =  1.0f;

        points[i] = make_float2(x_ndc, y_ndc);

        // Forward Euler step:
        //   y_{n+1} = y_n + dt * f(t_n, y_n)
        float dy = ode_rhs(t, y, k);
        y += dy * dt;
    }
}

// --------------------------------------------------------------------
// CUDA side init
// --------------------------------------------------------------------

static void run_simulation_to_host()
{
    float2 *d_points = 0;

    CUDA_SAFE_CALL(cudaMalloc((void**)&d_points,
                              NUM_SAMPLES * sizeof(float2)));

    dim3 block(1, 1, 1);
    dim3 grid(1, 1, 1);

    ode_euler_kernel<<<grid, block>>>(d_points,
                                      NUM_SAMPLES,
                                      g_y0,
                                      g_k,
                                      g_T);

    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    CUDA_SAFE_CALL(cudaMemcpy(h_points,
                              d_points,
                              NUM_SAMPLES * sizeof(float2),
                              cudaMemcpyDeviceToHost));

    CUDA_SAFE_CALL(cudaFree(d_points));
}

static void init_simulation()
{
    if (!h_points) {
        h_points = (float2*)std::malloc(NUM_SAMPLES * sizeof(float2));
        if (!h_points) {
            fprintf(stderr, "Failed to allocate host buffer\n");
            std::exit(EXIT_FAILURE);
        }
    }

    run_simulation_to_host();
}

// --------------------------------------------------------------------
// OpenGL rendering
// --------------------------------------------------------------------

static void draw_axes()
{
    glLineWidth(1.0f);
    glColor3f(0.4f, 0.4f, 0.4f);

    glBegin(GL_LINES);
    // time axis baseline (x from -1 to 1, y = 0)
    glVertex2f(-1.0f, 0.0f);
    glVertex2f( 1.0f, 0.0f);

    // vertical axis at t = 0 (left edge)
    glVertex2f(-1.0f, -1.0f);
    glVertex2f(-1.0f,  1.0f);

    glEnd();
}

static void draw_curve()
{
    glColor3f(0.2f, 1.0f, 0.2f);
    glLineWidth(2.0f);

    glBegin(GL_LINE_STRIP);
    for (int i = 0; i < NUM_SAMPLES; ++i) {
        glVertex2f(h_points[i].x, h_points[i].y);
    }
    glEnd();

    // Optional marker along the curve
    if (g_marker > 0.0f && g_marker < 1.0f) {
        int idx = (int)(g_marker * (NUM_SAMPLES - 1));
        float2 p = h_points[idx];

        glPointSize(6.0f);
        glColor3f(1.0f, 0.2f, 0.2f);
        glBegin(GL_POINTS);
        glVertex2f(p.x, p.y);
        glEnd();
    }
}

static void display_func(void)
{
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    draw_axes();
    draw_curve();

    glutSwapBuffers();
}

static void reshape_func(int w, int h)
{
    g_win_w = w;
    g_win_h = h;

    glViewport(0, 0, w, h);

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();

    // simple orthographic projection [-1,1] in both axes
    glOrtho(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0);
}

static void keyboard_func(unsigned char key, int x, int y)
{
    (void)x;
    (void)y;

    switch (key) {
    case 27: // ESC
        std::exit(0);
        break;
    case 'r':
    case 'R':
        // Reset marker and rerun simulation (in case params changed)
        g_marker = 0.0f;
        run_simulation_to_host();
        glutPostRedisplay();
        break;
    default:
        break;
    }
}

static void idle_func(void)
{
    // simple marker animation (0..1)
    g_marker += 0.001f;
    if (g_marker > 1.0f) g_marker = 0.0f;

    glutPostRedisplay();
}

// --------------------------------------------------------------------
// Main
// --------------------------------------------------------------------

int main(int argc, char **argv)
{
    if (argc >= 2) g_k  = (float)std::atof(argv[1]);
    if (argc >= 3) g_y0 = (float)std::atof(argv[2]);
    if (argc >= 4) g_T  = (float)std::atof(argv[3]);

    // Init GLUT
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("CUDA ODE (Forward Euler, 1D -> 2D graph)");

    // Init CUDA + simulation
    CUDA_SAFE_CALL(cudaSetDevice(0));
    init_simulation();

    // Callbacks
    glutDisplayFunc(display_func);
    glutReshapeFunc(reshape_func);
    glutKeyboardFunc(keyboard_func);
    glutIdleFunc(idle_func);

    glutMainLoop();

    return 0;
}

