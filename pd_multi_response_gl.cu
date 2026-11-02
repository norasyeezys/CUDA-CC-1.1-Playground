// pd_multi_response_gl.cu
//
// Multi-curve PD step responses computed in CUDA and rendered with
// immediate-mode OpenGL (GLUT). CC 1.1 / CUDA 4.x friendly.
//
// Plant: y_dot = u
// PD:    u = Kp * e + Kd * de/dt, e = r - y, r = 1 (step)
//
// We simulate 3 different (Kp, Kd) pairs and draw their step responses
// overlaid in different colors.
//
// Build (two-step, like the others):
//   nvcc -arch=sm_11 -c pd_multi_response_gl.cu -o pd_multi_response_gl.o
//   g++ pd_multi_response_gl.o -o pd_multi_response_gl \
//       -L/usr/local/cuda/lib64 -lcudart \
//       -lGL -lGLU -lglut
//
// Adjust CUDA lib path if needed (e.g. /usr/local/cuda-4.2/lib64)
//
// Run examples:
//   LIBGL_ALWAYS_INDIRECT=0 ./pd_multi_response_gl
//   LIBGL_ALWAYS_INDIRECT=0 ./pd_multi_response_gl  10 1 5
//     -> base Kp=10, Kd=1, T=5s
//        curves use scaled gains: 0.5x, 1x, 2x

#include <cstdio>
#include <cstdlib>
#include <cmath>

#include <GL/gl.h>
#include <GL/glu.h>
#include <GL/glut.h>

#include <cuda_runtime.h>

#define NUM_SAMPLES 2048
#define N_CURVES    3

// Base PD parameters (others are scaled from these)
static float g_Kp_base = 10.0f;
static float g_Kd_base =  1.0f;
static float g_T       =  5.0f;   // total sim time (seconds)

// Window
static int g_win_w = 800;
static int g_win_h = 600;

// Host buffer: [curve][sample] -> float2 (x=time, y=response) in NDC
static float2 *h_curves = 0;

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
// CUDA: simulate multiple PD responses
// --------------------------------------------------------------------

// Kp_arr, Kd_arr: size N_CURVES
// curves: size N_CURVES * N (layout: curve-major: curve*c_stride + i)
__global__ void pd_multi_kernel(float2 *curves,
                                int     N,
                                int     nCurves,
                                const float *Kp_arr,
                                const float *Kd_arr,
                                float   T)
{
    if (blockIdx.x || threadIdx.x) return;

    float dt = T / (float)(N - 1);
    const float r = 1.0f;

    // vertical scaling so y(t) stays inside [-1,1]
    const float y_scale = 0.5f;

    for (int c = 0; c < nCurves; ++c) {
        float Kp = Kp_arr[c];
        float Kd = Kd_arr[c];

        float y      = 0.0f;
        float e_prev = r - y;

        for (int i = 0; i < N; ++i) {
            float t = dt * (float)i;

            float e  = r - y;
            float de = (i == 0) ? 0.0f : (e - e_prev) / dt;

            float u    = Kp * e + Kd * de;
            float ydot = u;
            y += ydot * dt;

            e_prev = e;

            // time mapped to [-1,1] horizontally
            float x_ndc = -1.0f + 2.0f * (float)i / (float)(N - 1);
            float y_ndc = y * y_scale;

            if (y_ndc < -1.0f) y_ndc = -1.0f;
            if (y_ndc >  1.0f) y_ndc =  1.0f;

            int idx = c * N + i;
            curves[idx] = make_float2(x_ndc, y_ndc);
        }
    }
}


// --------------------------------------------------------------------
// CUDA side init
// --------------------------------------------------------------------

static void init_simulation()
{
    h_curves = (float2*)std::malloc(N_CURVES * NUM_SAMPLES * sizeof(float2));
    if (!h_curves) {
        fprintf(stderr, "Host alloc failed\n");
        std::exit(1);
    }

    float2 *d_curves = 0;
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_curves,
                              N_CURVES * NUM_SAMPLES * sizeof(float2)));

    // Device arrays for Kp and Kd
    float Kp_host[N_CURVES];
    float Kd_host[N_CURVES];

    // Scale patterns: 0.5x, 1x, 2x (tweak these however you like)
    const float scale_vals[N_CURVES] = { 0.5f, 1.0f, 2.0f };

    for (int c = 0; c < N_CURVES; ++c) {
        Kp_host[c] = g_Kp_base * scale_vals[c];
        Kd_host[c] = g_Kd_base * scale_vals[c];
    }

    float *d_Kp = 0;
    float *d_Kd = 0;
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_Kp, N_CURVES * sizeof(float)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_Kd, N_CURVES * sizeof(float)));

    CUDA_SAFE_CALL(cudaMemcpy(d_Kp, Kp_host,
                              N_CURVES * sizeof(float),
                              cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(d_Kd, Kd_host,
                              N_CURVES * sizeof(float),
                              cudaMemcpyHostToDevice));

    dim3 block(1, 1, 1);
    dim3 grid(1, 1, 1);

    pd_multi_kernel<<<grid, block>>>(d_curves,
                                     NUM_SAMPLES,
                                     N_CURVES,
                                     d_Kp,
                                     d_Kd,
                                     g_T);
    CUDA_SAFE_CALL(cudaGetLastError());
    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    CUDA_SAFE_CALL(cudaMemcpy(h_curves,
                              d_curves,
                              N_CURVES * NUM_SAMPLES * sizeof(float2),
                              cudaMemcpyDeviceToHost));

    CUDA_SAFE_CALL(cudaFree(d_curves));
    CUDA_SAFE_CALL(cudaFree(d_Kp));
    CUDA_SAFE_CALL(cudaFree(d_Kd));
}


// --------------------------------------------------------------------
// OpenGL rendering
// --------------------------------------------------------------------

static void draw_axes()
{
    glLineWidth(1.0f);
    glColor3f(0.4f, 0.4f, 0.4f);

    glBegin(GL_LINES);
    // Time axis baseline: y = 0 at center
    glVertex2f(-1.0f, 0.0f);
    glVertex2f( 1.0f, 0.0f);

    // Reference = 1 line (approx y=1 step), mapped using y_scale=0.5
    float ref_ndc = 1.0f * 0.5f;
    glVertex2f(-1.0f, ref_ndc);
    glVertex2f( 1.0f, ref_ndc);
    glEnd();
}

static void display_func()
{
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    draw_axes();

    glLineWidth(2.0f);

    // Curve 0: soft (greenish)
    glColor3f(0.2f, 1.0f, 0.2f);
    glBegin(GL_LINE_STRIP);
    for (int i = 0; i < NUM_SAMPLES; ++i) {
        float2 p = h_curves[0 * NUM_SAMPLES + i];
        glVertex2f(p.x, p.y);
    }
    glEnd();

    // Curve 1: medium (yellow)
    glColor3f(1.0f, 0.9f, 0.2f);
    glBegin(GL_LINE_STRIP);
    for (int i = 0; i < NUM_SAMPLES; ++i) {
        float2 p = h_curves[1 * NUM_SAMPLES + i];
        glVertex2f(p.x, p.y);
    }
    glEnd();

    // Curve 2: aggressive (red)
    glColor3f(1.0f, 0.2f, 0.2f);
    glBegin(GL_LINE_STRIP);
    for (int i = 0; i < NUM_SAMPLES; ++i) {
        float2 p = h_curves[2 * NUM_SAMPLES + i];
        glVertex2f(p.x, p.y);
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
    // y range a bit above/below [-1,1] to give some headroom
    gluOrtho2D(-1.0, 1.0, -1.2, 1.2);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
}

static void keyboard_func(unsigned char key, int x, int y)
{
    (void)x;
    (void)y;

    if (key == 27 || key == 'q' || key == 'Q') {
        if (h_curves) {
            std::free(h_curves);
            h_curves = 0;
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
    if (argc >= 2) g_Kp_base = (float)std::atof(argv[1]);
    if (argc >= 3) g_Kd_base = (float)std::atof(argv[2]);
    if (argc >= 4) g_T       = (float)std::atof(argv[3]);

    printf("Multi-curve PD Step Response (CUDA + OpenGL)\n");
    printf("  Base Kp = %f\n", g_Kp_base);
    printf("  Base Kd = %f\n", g_Kd_base);
    printf("  T       = %f s\n", g_T);
    printf("  Samples = %d\n", NUM_SAMPLES);
    printf("Curves:\n");
    printf("  Curve 0 (green):  0.5 * base gains\n");
    printf("  Curve 1 (yellow): 1.0 * base gains\n");
    printf("  Curve 2 (red):    2.0 * base gains\n");
    printf("Controls: Q / ESC to quit.\n");

    // Init GLUT + window
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("CUDA PD Multi-Step Response (Immediate GL, CC 1.1)");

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

