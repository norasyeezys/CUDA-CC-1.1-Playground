// cuda_ode_euler_fb_gl.cu
//
// Modular CUDA + OpenGL ODE visualizer with BOTH forward and backward Euler.
// Plots y(t) as a 2D line graph (time on x, y on y).
//
// Modes (1D ODEs):
//   mode 0: y' = -k * y
//           p0 = k
//
//   mode 1: y' = -k * (y - y_eq)
//           p0 = k
//           p1 = y_eq
//
//   mode 2: y' = r * y * (1 - y / K)   (logistic)
//           p0 = r
//           p1 = K
//
// Integrators (scheme):
//   scheme 0: Forward Euler
//   scheme 1: Backward Euler (implicit, closed-form per mode)
//
// Build:
//   nvcc -arch=sm_11 -c cuda_ode_euler_fb_gl.cu -o cuda_ode_euler_fb_gl.o
//   g++ cuda_ode_euler_fb_gl.o -o cuda_ode_euler_fb_gl \
//       -L/usr/local/cuda/lib64 -lcudart -lGL -lGLU -lglut
//
// Run (all args optional):
//   ./cuda_ode_euler_fb_gl [mode] [y0] [T] [p0] [p1] [p2] [scheme]
//
//   mode   = 0,1,2
//   y0     = initial y(0)
//   T      = total simulation time
//   p0,p1,p2 = mode-specific parameters
//   scheme = 0 (forward), 1 (backward)

#include <cstdio>
#include <cstdlib>

#include <GL/gl.h>
#include <GL/glu.h>
#include <GL/glut.h>

#include <cuda_runtime.h>

#define NUM_SAMPLES 2048

// -----------------------------------------------------------------------------
// Host-side ODE parameter struct
// -----------------------------------------------------------------------------
struct ODEParams {
    int   mode;    // which ODE to use
    int   scheme;  // 0 = forward, 1 = backward
    float y0;      // initial y(0)
    float T;       // total time horizon
    float p0;      // parameter 0 (e.g. k or r)
    float p1;      // parameter 1 (e.g. y_eq or K)
    float p2;      // spare
};

// Device-side constant copy
__constant__ ODEParams d_params;

// Global host-side config
static ODEParams h_params;

// Host buffers and GL state
static float2 *h_points = 0;
static float2 *d_points = 0;

static int g_win_w = 800;
static int g_win_h = 600;

// -----------------------------------------------------------------------------
// CUDA error macro
// -----------------------------------------------------------------------------
#define CUDA_SAFE_CALL(call)                                             \
    do {                                                                 \
        cudaError_t err = (call);                                        \
        if (err != cudaSuccess) {                                        \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n",             \
                    (int)err, cudaGetErrorString(err), __FILE__, __LINE__); \
            std::exit(EXIT_FAILURE);                                     \
        }                                                                \
    } while (0)

// -----------------------------------------------------------------------------
// Device-side RHS: y' = f(t, y)  (for forward Euler use)
// Reads from d_params.
// -----------------------------------------------------------------------------
__device__ float ode_rhs(float t, float y)
{
    (void)t; // time unused in current modes, but left for extension

    switch (d_params.mode) {
    case 0:
        // Exponential decay: y' = -k * y   (k = p0)
        return -d_params.p0 * y;

    case 1:
        // Exponential approach to equilibrium:
        //   y' = -k * (y - y_eq)
        // p0 = k, p1 = y_eq
        return -d_params.p0 * (y - d_params.p1);

    case 2: {
        // Logistic growth:
        //   y' = r * y * (1 - y / K)
        // p0 = r, p1 = K
        float r = d_params.p0;
        float K = d_params.p1;
        return r * y * (1.0f - y / K);
    }

    default:
        // Unknown mode -> zero derivative (flat line)
        return 0.0f;
    }
}

// -----------------------------------------------------------------------------
// Device-side backward Euler step: y_{n+1} from y_n for each mode.
//
// We solve the implicit equation:
//   y_{n+1} = y_n + dt * f(t_{n+1}, y_{n+1})
//
// For our modes we can do it in closed form per-step.
// -----------------------------------------------------------------------------
__device__ float backward_euler_step(float t_next, float y_n, float dt)
{
    (void)t_next; // not used in these time-invariant modes

    switch (d_params.mode) {
    case 0: {
        // y' = -k * y
        // Implicit step:
        //   y_{n+1} = y_n + dt*(-k*y_{n+1})
        // => y_{n+1} (1 + k dt) = y_n
        // => y_{n+1} = y_n / (1 + k dt)
        float k = d_params.p0;
        float denom = 1.0f + k * dt;
        if (denom == 0.0f) return y_n; // fallback
        return y_n / denom;
    }

    case 1: {
        // y' = -k*(y - y_eq)
        // Implicit:
        //   y_{n+1} = y_n + dt * [-k (y_{n+1} - y_eq)]
        // => y_{n+1} + k dt y_{n+1} = y_n + k dt y_eq
        // => y_{n+1} (1 + k dt)   = y_n + k dt y_eq
        // => y_{n+1} = (y_n + k dt y_eq) / (1 + k dt)
        float k    = d_params.p0;
        float y_eq = d_params.p1;
        float denom = 1.0f + k * dt;
        if (denom == 0.0f) return y_n; // fallback
        return (y_n + k * dt * y_eq) / denom;
    }

    case 2: {
        // Logistic: y' = r y (1 - y/K)
        // Implicit step:
        //   y_{n+1} = y_n + dt * r y_{n+1} (1 - y_{n+1}/K)
        // Let a = dt * r:
        //   y_{n+1} = y_n + a y_{n+1} - a y_{n+1}^2 / K
        // Rearr:
        //   0 = y_n + a y_{n+1} - a y_{n+1}^2 / K - y_{n+1}
        //     = y_n + (a - 1) y_{n+1} - (a/K) y_{n+1}^2
        // Multiply by -1:
        //   0 = -y_n + (1 - a) y_{n+1} + (a/K) y_{n+1}^2
        //
        // Quadratic in y_{n+1}:
        //   (a/K) y^2 + (1 - a) y - y_n = 0
        //
        // Solution:
        //   y_{n+1} = [-(1-a) ± sqrt((1-a)^2 + 4 (a/K) y_n)] / [2(a/K)]
        //
        // For r>0, K>0, we pick the '+' root (gives a positive solution).
        float r = d_params.p0;
        float K = d_params.p1;
        if (r == 0.0f || dt == 0.0f || K == 0.0f) {
            // no change or degenerate -> identity
            return y_n;
        }

        float a = dt * r;
        float A = a / K;
        float B = 1.0f - a;
        float C = -y_n;

        // Disc = B^2 - 4AC  (but note C negative, so disc is > B^2)
        float disc = B * B - 4.0f * A * C;
        if (disc < 0.0f) disc = 0.0f; // clamp
        float sqrt_disc = sqrtf(disc);

        // '+' root chosen as physically meaningful (positive)
        float denom = 2.0f * A;
        if (denom == 0.0f) return y_n; // fallback
        float y_plus = (-B + sqrt_disc) / denom;

        // Guard against NaN / inf
        if (!(y_plus == y_plus))       return y_n; // NaN check
        if (y_plus > 1e6f || y_plus < -1e6f) return y_n; // crude clamp

        return y_plus;
    }

    default:
        // Unknown mode: fallback to forward Euler step
        return y_n + dt * ode_rhs(t_next, y_n);
    }
}

// -----------------------------------------------------------------------------
// Forward + backward Euler kernel: integrates one trajectory and writes points
// NUM_SAMPLES points -> line graph.
// -----------------------------------------------------------------------------
__global__ void ode_euler_kernel(float2 *points, int N)
{
    // Single-thread integrator, same style as before
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    float dt = d_params.T / (float)(N - 1);
    float y  = d_params.y0;

    const float y_scale = 0.8f;

    for (int i = 0; i < N; ++i) {
        float t      = dt * (float)i;
        float x_ndc  = -1.0f + 2.0f * (float)i / (float)(N - 1);
        float y_ndc  = y * y_scale;

        if (y_ndc < -1.0f) y_ndc = -1.0f;
        if (y_ndc >  1.0f) y_ndc =  1.0f;

        points[i] = make_float2(x_ndc, y_ndc);

        // choose integrator
        if (d_params.scheme == 0) {
            // Forward Euler: y_{n+1} = y_n + dt f(t_n, y_n)
            float dy = ode_rhs(t, y);
            y += dy * dt;
        } else {
            // Backward Euler: y_{n+1} from implicit equation
            float t_next = t + dt;
            y = backward_euler_step(t_next, y, dt);
        }
    }
}

// -----------------------------------------------------------------------------
// Simulation: upload params, run kernel, copy to host
// -----------------------------------------------------------------------------
static void upload_params_to_device()
{
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_params,
                                      &h_params,
                                      sizeof(ODEParams),
                                      0,
                                      cudaMemcpyHostToDevice));
}

static void run_simulation()
{
    if (!d_points) {
        CUDA_SAFE_CALL(cudaMalloc((void**)&d_points,
                                  NUM_SAMPLES * sizeof(float2)));
    }

    if (!h_points) {
        h_points = (float2*)std::malloc(NUM_SAMPLES * sizeof(float2));
        if (!h_points) {
            fprintf(stderr, "Failed to allocate host buffer\n");
            std::exit(EXIT_FAILURE);
        }
    }

    upload_params_to_device();

    dim3 block(1, 1, 1);
    dim3 grid (1, 1, 1);
    ode_euler_kernel<<<grid, block>>>(d_points, NUM_SAMPLES);
    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    CUDA_SAFE_CALL(cudaMemcpy(h_points,
                              d_points,
                              NUM_SAMPLES * sizeof(float2),
                              cudaMemcpyDeviceToHost));
}

// -----------------------------------------------------------------------------
// Mode presets
// -----------------------------------------------------------------------------
static void set_mode_defaults(int mode)
{
    h_params.mode   = mode;
    h_params.scheme = h_params.scheme; // keep current scheme

    switch (mode) {
    case 0:
        // Exponential decay: y' = -k y
        h_params.y0 = 1.0f;
        h_params.T  = 10.0f;
        h_params.p0 = 1.0f;  // k
        h_params.p1 = 0.0f;
        h_params.p2 = 0.0f;
        printf("Mode 0: y' = -k*y (k=%g)\n", h_params.p0);
        break;

    case 1:
        // Exponential approach: y' = -k (y - y_eq)
        h_params.y0 = 0.0f;
        h_params.T  = 10.0f;
        h_params.p0 = 1.0f;   // k
        h_params.p1 = 1.0f;   // y_eq
        h_params.p2 = 0.0f;
        printf("Mode 1: y' = -k*(y - y_eq) (k=%g, y_eq=%g)\n",
               h_params.p0, h_params.p1);
        break;

    case 2:
        // Logistic: y' = r y (1 - y/K)
        h_params.y0 = 0.2f;
        h_params.T  = 20.0f;
        h_params.p0 = 0.7f;   // r
        h_params.p1 = 1.0f;   // K
        h_params.p2 = 0.0f;
        printf("Mode 2: y' = r*y*(1 - y/K) (r=%g, K=%g)\n",
               h_params.p0, h_params.p1);
        break;

    default:
        // Fallback
        h_params.mode = 0;
        h_params.y0   = 1.0f;
        h_params.T    = 10.0f;
        h_params.p0   = 1.0f;
        h_params.p1   = 0.0f;
        h_params.p2   = 0.0f;
        printf("Unknown mode; defaulting to mode 0.\n");
        break;
    }
}

// -----------------------------------------------------------------------------
// OpenGL drawing: grid, axes, curve
// -----------------------------------------------------------------------------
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
    // x-axis (y=0)
    glVertex2f(-1.0f, 0.0f);
    glVertex2f( 1.0f, 0.0f);

    // y-axis at t=0 (left edge)
    glVertex2f(-1.0f, -1.0f);
    glVertex2f(-1.0f,  1.0f);
    glEnd();
}

static void draw_curve()
{
    if (!h_points) return;

    glColor3f(0.0f, 1.0f, 0.3f);
    glLineWidth(2.0f);

    glBegin(GL_LINE_STRIP);
    for (int i = 0; i < NUM_SAMPLES; ++i) {
        glVertex2f(h_points[i].x, h_points[i].y);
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
    glOrtho(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0);
}

// -----------------------------------------------------------------------------
// Keyboard controls
// -----------------------------------------------------------------------------
static void print_scheme()
{
    if (h_params.scheme == 0)
        printf("Integrator: Forward Euler\n");
    else
        printf("Integrator: Backward Euler\n");
}

static void keyboard_func(unsigned char key, int x, int y)
{
    (void)x;
    (void)y;

    switch (key) {
    case 27: // Esc
        std::exit(0);
        break;

    case '1':
        set_mode_defaults(0);
        run_simulation();
        glutPostRedisplay();
        break;

    case '2':
        set_mode_defaults(1);
        run_simulation();
        glutPostRedisplay();
        break;

    case '3':
        set_mode_defaults(2);
        run_simulation();
        glutPostRedisplay();
        break;

    case 'f':
    case 'F':
        h_params.scheme = 0;
        print_scheme();
        run_simulation();
        glutPostRedisplay();
        break;

    case 'b':
    case 'B':
        h_params.scheme = 1;
        print_scheme();
        run_simulation();
        glutPostRedisplay();
        break;

    case 'r':
    case 'R':
        // Reset current mode to its defaults, keep current scheme
        set_mode_defaults(h_params.mode);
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

// -----------------------------------------------------------------------------
// Main
// -----------------------------------------------------------------------------
int main(int argc, char **argv)
{
    // Default: mode 0, backward Euler (scheme = 1) or forward if you want
    h_params.mode   = 0;
    h_params.scheme = 1;
    set_mode_defaults(h_params.mode);

    // Override from command line if provided:
    if (argc >= 2) h_params.mode   = std::atoi(argv[1]);
    if (argc >= 3) h_params.y0     = (float)std::atof(argv[2]);
    if (argc >= 4) h_params.T      = (float)std::atof(argv[3]);
    if (argc >= 5) h_params.p0     = (float)std::atof(argv[4]);
    if (argc >= 6) h_params.p1     = (float)std::atof(argv[5]);
    if (argc >= 7) h_params.p2     = (float)std::atof(argv[6]);
    if (argc >= 8) h_params.scheme = std::atoi(argv[7]);

    printf("Initial params: mode=%d, scheme=%d, y0=%g, T=%g, p0=%g, p1=%g, p2=%g\n",
           h_params.mode, h_params.scheme, h_params.y0, h_params.T,
           h_params.p0, h_params.p1, h_params.p2);

    // Apply defaults for that mode unless user overrode more than just mode
    if (argc == 2) {
        set_mode_defaults(h_params.mode);
    }

    print_scheme();

    // Init GLUT / GL
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("CUDA ODE (Forward/Backward Euler, modular, line graph)");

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

