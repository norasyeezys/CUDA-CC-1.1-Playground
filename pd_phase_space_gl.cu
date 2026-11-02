// pd_phase_space_gl.cu
//
// PD controller phase portrait (e vs de/dt) computed in CUDA and
// rendered with immediate-mode OpenGL (GLUT). CC 1.1 / CUDA 4.x friendly.
//
// Plant: y_dot = u
// PD:    u = Kp * e + Kd * de/dt, e = r - y, r = 1 (step)
//
// We record (e, de/dt) at each timestep and draw the trajectory
// in the (e, de) phase plane.
//
// Build (two-step, like your other working program):
//   nvcc -arch=sm_11 -c pd_phase_space_gl.cu -o pd_phase_space_gl.o
//   g++ pd_phase_space_gl.o -o pd_phase_space_gl \
//       -L/usr/local/cuda/lib64 -lcudart \
//       -lGL -lGLU -lglut
//
// Adjust CUDA lib path if needed (e.g. /usr/local/cuda-4.2/lib64).
//
// Run:
//   LIBGL_ALWAYS_INDIRECT=0 ./pd_phase_space_gl
//   LIBGL_ALWAYS_INDIRECT=0 ./pd_phase_space_gl  5 0.5 5   # Kp Kd T

#include <cstdio>
#include <cstdlib>
#include <cmath>

#include <GL/gl.h>
#include <GL/glu.h>
#include <GL/glut.h>

#include <cuda_runtime.h>

#define NUM_SAMPLES 2048

// PD parameters
static float g_Kp = 10.0f;
static float g_Kd =  1.0f;
static float g_T  =  5.0f;   // total simulation time

// Window
static int g_win_w = 800;
static int g_win_h = 600;

// Host buffer of phase-space points (x = e, y = de/dt) mapped to [-1,1]^2
static float2 *h_phase = 0;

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
// CUDA: simulate PD + integrator, record (e, de) and map into [-1,1]^2
// --------------------------------------------------------------------

__global__ void pd_phase_kernel(float2 *phase,
                                int     N,
                                float   Kp,
                                float   Kd,
                                float   T)
{
    if (blockIdx.x || threadIdx.x) return;

    float dt = T / (float)(N - 1);
    const float r = 1.0f;  // reference

    float y      = 0.0f;      // plant output
    float e_prev = r - y;
    float de_prev = 0.0f;

    // We'll track approximate max magnitudes to normalize later.
    // For CC1.1 simplicity, we just use some fixed scaling; this
    // keeps us in a safe region visually.
    const float e_scale  = 1.0f;   // expect |e| ~ O(1)
    const float de_scale = 5.0f;   // derivative can be larger

    for (int i = 0; i < N; ++i) {
        float e  = r - y;
        float de = (i == 0) ? 0.0f : (e - e_prev) / dt;

        // PD control
        float u    = Kp * e + Kd * de;
        float ydot = u;
        y += ydot * dt;

        e_prev  = e;
        de_prev = de;

        // Map phase coords (e, de) to NDC in [-1, 1]
        float x_ndc = e  / e_scale;
        float y_ndc = de / de_scale;

        // clamp to [-1,1] to avoid disappearing off-screen
        if (x_ndc < -1.0f) x_ndc = -1.0f;
        if (x_ndc >  1.0f) x_ndc =  1.0f;
        if (y_ndc < -1.0f) y_ndc = -1.0f;
        if (y_ndc >  1.0f) y_ndc =  1.0f;

        phase[i] = make_float2(x_ndc, y_ndc);
    }
}

// --------------------------------------------------------------------
// CUDA side init
// --------------------------------------------------------------------

static void init_simulation()
{
    h_phase = (float2*)std::malloc(NUM_SAMPLES * sizeof(float2));
    if (!h_phase) {
        fprintf(stderr, "Host alloc failed\n");
        std::exit(1);
    }

    float2 *d_phase = 0;
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_phase,
                              NUM_SAMPLES * sizeof(float2)));

    dim3 block(1, 1, 1);
    dim3 grid(1, 1, 1);
    pd_phase_kernel<<<grid, block>>>(d_phase,
                                     NUM_SAMPLES,
                                     g_Kp,
                                     g_Kd,
                                     g_T);
    CUDA_SAFE_CALL(cudaGetLastError());
    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    CUDA_SAFE_CALL(cudaMemcpy(h_phase,
                              d_phase,
                              NUM_SAMPLES * sizeof(float2),
                              cudaMemcpyDeviceToHost));

    CUDA_SAFE_CALL(cudaFree(d_phase));
}


// --------------------------------------------------------------------
// OpenGL rendering
// --------------------------------------------------------------------

static void draw_axes()
{
    glLineWidth(1.0f);
    glColor3f(0.4f, 0.4f, 0.4f);

    glBegin(GL_LINES);
    // x-axis (e axis)
    glVertex2f(-1.0f, 0.0f);
    glVertex2f( 1.0f, 0.0f);
    // y-axis (de/dt axis)
    glVertex2f(0.0f, -1.0f);
    glVertex2f(0.0f,  1.0f);
    glEnd();

    // Small ticks
    glBegin(GL_LINES);
    for (int i = -4; i <= 4; ++i) {
        float x = (float)i / 4.0f;
        glVertex2f(x, -0.02f);
        glVertex2f(x,  0.02f);
    }
    for (int j = -4; j <= 4; ++j) {
        float y = (float)j / 4.0f;
        glVertex2f(-0.02f, y);
        glVertex2f( 0.02f, y);
    }
    glEnd();
}

static void display_func()
{
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    // Draw axes
    draw_axes();

    // Draw phase trajectory
    glLineWidth(2.0f);
    glColor3f(0.2f, 1.0f, 0.2f);

    glBegin(GL_LINE_STRIP);
    for (int i = 0; i < NUM_SAMPLES; ++i) {
        glVertex2f(h_phase[i].x, h_phase[i].y);
    }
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
    // Square-ish view; we keep coordinates in [-1,1]^2
    gluOrtho2D(-1.2, 1.2, -1.2, 1.2);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
}

static void keyboard_func(unsigned char key, int x, int y)
{
    (void)x;
    (void)y;

    if (key == 27 || key == 'q' || key == 'Q') {
        if (h_phase) {
            std::free(h_phase);
            h_phase = 0;
        }
        cudaDeviceReset();
        std::exit(0);
    }
}

static void idle_func()
{
    glutPostRedisplay();
}


// --------------------------------------------------------------------
// Main
// --------------------------------------------------------------------

int main(int argc, char **argv)
{
    if (argc >= 2) g_Kp = (float)std::atof(argv[1]);
    if (argc >= 3) g_Kd = (float)std::atof(argv[2]);
    if (argc >= 4) g_T  = (float)std::atof(argv[3]);

    printf("PD Phase Portrait (CUDA + OpenGL)\n");
    printf("  Kp = %f\n", g_Kp);
    printf("  Kd = %f\n", g_Kd);
    printf("  T  = %f s\n", g_T);
    printf("  Samples = %d\n", NUM_SAMPLES);
    printf("Controls: Q / ESC to quit.\n");

    // Init GLUT + window
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("CUDA PD Phase Space (Immediate GL, CC 1.1)");

    glClearColor(0.05f, 0.05f, 0.08f, 1.0f);

    // Init CUDA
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

