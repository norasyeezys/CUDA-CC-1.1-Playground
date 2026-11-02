// msd_cuda_gl.cu
//
// Mass–Spring–Damper step response, computed in CUDA and rendered
// with immediate-mode OpenGL (GLUT). CC 1.1 / CUDA 4.x friendly.
//
// System: m x'' + c x' + k x = F (step input)
// State:  x = position, v = velocity
//
// Integration: semi-implicit Euler
//   a = (F - c*v - k*x) / m
//   v += a*dt
//   x += v*dt
//
// Build (two-step, like your other working programs):
//   nvcc -arch=sm_11 -c msd_cuda_gl.cu -o msd_cuda_gl.o
//   g++ msd_cuda_gl.o -o msd_cuda_gl \
//       -L/usr/local/cuda/lib64 -lcudart \
//       -lGL -lGLU -lglut
//
// Adjust CUDA lib path if needed (e.g. /usr/local/cuda-4.2/lib64)
//
// Run examples:
//   LIBGL_ALWAYS_INDIRECT=0 ./msd_cuda_gl
//   LIBGL_ALWAYS_INDIRECT=0 ./msd_cuda_gl  1 0.5 4 1 10
//     args: m c k F T

#include <cstdio>
#include <cstdlib>
#include <cmath>

#include <GL/gl.h>
#include <GL/glu.h>
#include <GL/glut.h>

#include <cuda_runtime.h>

#define NUM_SAMPLES 2048

// Mass-spring-damper params
static float g_m = 1.0f;   // mass
static float g_c = 0.5f;   // damping
static float g_k = 4.0f;   // stiffness
static float g_F = 1.0f;   // step force
static float g_T = 10.0f;  // total duration (seconds)

// Window
static int g_win_w = 800;
static int g_win_h = 600;

// Host buffer: x(t) mapped to NDC as (time, position)
static float2 *h_points = 0;

// Marker along the curve (0..1)
static float g_marker = 0.0f;

#define CUDA_SAFE_CALL(call)                                             \
    do {                                                                 \
        cudaError_t err = call;                                          \
        if (err != cudaSuccess) {                                        \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n",             \
                    (int)err, cudaGetErrorString(err), __FILE__, __LINE__); \
            std::exit(EXIT_FAILURE);                                     \
        }                                                                \
    } while (0)


// --------------------------------------------------------------------
// CUDA kernel: integrate mass-spring-damper, store x(t) in NDC
// --------------------------------------------------------------------

__global__ void msd_kernel(float2 *points,
                           int     N,
                           float   m,
                           float   c,
                           float   k,
                           float   F,
                           float   T)
{
    if (blockIdx.x || threadIdx.x) return;

    float dt = T / (float)(N - 1);

    float x = 0.0f;  // position
    float v = 0.0f;  // velocity

    // vertical scaling so the graph fits nicely
    const float y_scale = 0.5f;

    for (int i = 0; i < N; ++i) {
        float t = dt * (float)i;
        (void)t; // t not used inside dynamics here, F is constant step

        // acceleration from MSD equation
        float a = (F - c * v - k * x) / m;

        // semi-implicit Euler
        v += a * dt;
        x += v * dt;

        // time → x in [-1,1]
        float x_ndc = -1.0f + 2.0f * (float)i / (float)(N - 1);
        float y_ndc = x * y_scale;

        if (y_ndc < -1.0f) y_ndc = -1.0f;
        if (y_ndc >  1.0f) y_ndc =  1.0f;

        points[i] = make_float2(x_ndc, y_ndc);
    }
}


// --------------------------------------------------------------------
// CUDA side init
// --------------------------------------------------------------------

static void init_simulation()
{
    h_points = (float2*)std::malloc(NUM_SAMPLES * sizeof(float2));
    if (!h_points) {
        fprintf(stderr, "Host alloc failed\n");
        std::exit(1);
    }

    float2 *d_points = 0;
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_points,
                              NUM_SAMPLES * sizeof(float2)));

    dim3 block(1, 1, 1);
    dim3 grid(1, 1, 1);

    msd_kernel<<<grid, block>>>(d_points,
                                NUM_SAMPLES,
                                g_m, g_c, g_k, g_F, g_T);
    CUDA_SAFE_CALL(cudaGetLastError());
    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    CUDA_SAFE_CALL(cudaMemcpy(h_points,
                              d_points,
                              NUM_SAMPLES * sizeof(float2),
                              cudaMemcpyDeviceToHost));

    CUDA_SAFE_CALL(cudaFree(d_points));
}


// --------------------------------------------------------------------
// OpenGL rendering
// --------------------------------------------------------------------

static void draw_axes()
{
    glLineWidth(1.0f);
    glColor3f(0.4f, 0.4f, 0.4f);

    glBegin(GL_LINES);
    // time axis baseline (x from -1 to 1, y=0)
    glVertex2f(-1.0f, 0.0f);
    glVertex2f( 1.0f, 0.0f);

    // center vertical line at t=0 (left edge)
    glVertex2f(-1.0f, -1.0f);
    glVertex2f(-1.0f,  1.0f);
    glEnd();
}

static void display_func()
{
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    draw_axes();

    // plot x(t)
    glLineWidth(2.0f);
    glColor3f(0.2f, 1.0f, 0.2f);
    glBegin(GL_LINE_STRIP);
    for (int i = 0; i < NUM_SAMPLES; ++i) {
        glVertex2f(h_points[i].x, h_points[i].y);
    }
    glEnd();

    // moving marker along the curve
    int idx = (int)(g_marker * (NUM_SAMPLES - 1));
    if (idx < 0) idx = 0;
    if (idx >= NUM_SAMPLES) idx = NUM_SAMPLES - 1;

    float2 p = h_points[idx];

    glPointSize(6.0f);
    glColor3f(1.0f, 0.8f, 0.2f);
    glBegin(GL_POINTS);
    glVertex2f(p.x, p.y);
    glEnd();

    glutSwapBuffers();
}

static void reshape_func(int w, int h)
{
    g_win_w = w;
    g_win_h = h;

    glViewport(0, 0, w, h);

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    gluOrtho2D(-1.0, 1.0, -1.2, 1.2);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
}

static void keyboard_func(unsigned char key, int x, int y)
{
    (void)x;
    (void)y;

    if (key == 27 || key == 'q' || key == 'Q') {
        if (h_points) {
            std::free(h_points);
            h_points = 0;
        }
        cudaDeviceReset();
        std::exit(0);
    }
}

// advance marker over time
static void idle_func()
{
    g_marker += 0.002f;   // speed of marker along curve
    if (g_marker > 1.0f) g_marker = 0.0f;

    glutPostRedisplay();
}


// --------------------------------------------------------------------
// Main
// --------------------------------------------------------------------

int main(int argc, char **argv)
{
    if (argc >= 2) g_m = (float)std::atof(argv[1]);
    if (argc >= 3) g_c = (float)std::atof(argv[2]);
    if (argc >= 4) g_k = (float)std::atof(argv[3]);
    if (argc >= 5) g_F = (float)std::atof(argv[4]);
    if (argc >= 6) g_T = (float)std::atof(argv[5]);

    printf("Mass-Spring-Damper Step Response (CUDA + OpenGL)\n");
    printf("  m = %f\n", g_m);
    printf("  c = %f\n", g_c);
    printf("  k = %f\n", g_k);
    printf("  F = %f\n", g_F);
    printf("  T = %f s\n", g_T);
    printf("  Samples = %d\n", NUM_SAMPLES);
    printf("Controls: Q / ESC to quit.\n");

    // Init GLUT window
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("CUDA Mass-Spring-Damper (Immediate GL, CC 1.1)");

    glClearColor(0.05f, 0.05f, 0.08f, 1.0f);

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

