// fft_cuda_gl.cu
//
// 1D FFT visualizer (CUDA + cuFFT + immediate-mode OpenGL/GLUT).
// Matches the style of msd_cuda_gl.cu and laplace_cuda_gl.cu:
//   - CUDA does compute
//   - results copied to host
//   - OpenGL draws using glBegin/glEnd
//
// Build (two-step, like your other programs):
//
//   nvcc -arch=sm_11 -c fft_cuda_gl.cu -o fft_cuda_gl.o
//   g++ fft_cuda_gl.o -o fft_cuda_gl \
//       -L/usr/local/cuda/lib64 -lcudart -lcufft \
//       -lGL -lGLU -lglut
//
// Run:
//   ./fft_cuda_gl
//
// Controls:
//   Q / ESC  -> quit
//

#include <cstdio>
#include <cstdlib>
#include <cmath>

#include <GL/gl.h>
#include <GL/glu.h>
#include <GL/glut.h>

#include <cuda_runtime.h>
#include <cufft.h>

// --------------------------------------------------------------------
// Config
// --------------------------------------------------------------------

#define NUM_SAMPLES 1024

// Window
static int g_win_w = 800;
static int g_win_h = 600;

// Host buffer: FFT magnitude mapped to NDC as (freq_index, magnitude)
static float2 *h_points = 0;

// Time for animation
static float g_time = 0.0f;
static const float g_dt = 0.03f;

// CUDA device buffers
static cufftComplex *d_signal = 0;   // time-domain and in-place frequency-domain
static float2       *d_points = 0;   // NDC (x,y) points for plotting

// cuFFT plan
static cufftHandle g_fftPlan;


// --------------------------------------------------------------------
// Error macros
// --------------------------------------------------------------------

#define CUDA_SAFE_CALL(call)                                             \
    do {                                                                 \
        cudaError_t err = call;                                          \
        if (err != cudaSuccess) {                                        \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n",             \
                    (int)err, cudaGetErrorString(err), __FILE__, __LINE__); \
            std::exit(EXIT_FAILURE);                                     \
        }                                                                \
    } while (0)

#define CUFFT_SAFE_CALL(call)                                            \
    do {                                                                 \
        cufftResult err = call;                                          \
        if (err != CUFFT_SUCCESS) {                                      \
            fprintf(stderr, "cuFFT error %d at %s:%d\n",                 \
                    (int)err, __FILE__, __LINE__);                       \
            std::exit(EXIT_FAILURE);                                     \
        }                                                                \
    } while (0)


// --------------------------------------------------------------------
// CUDA kernels
// --------------------------------------------------------------------

// Generate a synthetic time-domain signal: sum of sines
// signal[i] = s(t_i), with t_i normalized to [0,1]
__global__ void generate_signal_kernel(cufftComplex *signal,
                                       int           n,
                                       float         t_global)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float fi  = (float)i;
    float n_f = (float)n;
    float x   = fi / n_f;  // in [0,1)

    // A few frequencies and time modulation
    float f1 = 5.0f;
    float f2 = 13.0f;
    float f3 = 3.0f;

    float s =
        sinf(2.0f * 3.14159265f * (f1 * x + 0.20f * t_global)) +
        0.6f * sinf(2.0f * 3.14159265f * (f2 * x - 0.15f * t_global)) +
        0.3f * sinf(2.0f * 3.14159265f * (f3 * x + 0.05f * t_global));

    signal[i].x = s;
    signal[i].y = 0.0f;    // imaginary part
}

// Convert complex frequency bins -> NDC points
// x in [-1,1] mapped from bin index
// y in [-1,1] from log magnitude
__global__ void fft_to_points_kernel(const cufftComplex *freq,
                                     float2            *points,
                                     int                n,
                                     float              y_scale)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    // Map frequency index to NDC x:
    float x = -1.0f + 2.0f * (float)i / (float)(n - 1);

    float re  = freq[i].x;
    float im  = freq[i].y;
    float mag = sqrtf(re * re + im * im);

    // Log-like scaling to compress range
    float y = logf(1.0f + mag) * y_scale;

    if (y >  1.0f) y =  1.0f;
    if (y < -1.0f) y = -1.0f;

    points[i] = make_float2(x, y);
}


// --------------------------------------------------------------------
// CUDA-side init + update
// --------------------------------------------------------------------

static void init_fft()
{
    // Host buffer
    h_points = (float2*)std::malloc(NUM_SAMPLES * sizeof(float2));
    if (!h_points) {
        fprintf(stderr, "Host alloc failed\n");
        std::exit(1);
    }

    // Device buffers
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_signal,
                              NUM_SAMPLES * sizeof(cufftComplex)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_points,
                              NUM_SAMPLES * sizeof(float2)));

    // cuFFT plan: in-place complex-to-complex
    CUFFT_SAFE_CALL(cufftPlan1d(&g_fftPlan,
                                NUM_SAMPLES,
                                CUFFT_C2C,
                                1));

    // Do an initial compute at t = 0 so we have something to plot
    float t0 = 0.0f;
    dim3 block(128, 1, 1);
    dim3 grid((NUM_SAMPLES + block.x - 1) / block.x, 1, 1);

    generate_signal_kernel<<<grid, block>>>(d_signal,
                                            NUM_SAMPLES,
                                            t0);
    CUDA_SAFE_CALL(cudaGetLastError());
    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    CUFFT_SAFE_CALL(cufftExecC2C(g_fftPlan,
                                 d_signal,
                                 d_signal,
                                 CUFFT_FORWARD));

    fft_to_points_kernel<<<grid, block>>>(d_signal,
                                          d_points,
                                          NUM_SAMPLES,
                                          0.2f);
    CUDA_SAFE_CALL(cudaGetLastError());
    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    CUDA_SAFE_CALL(cudaMemcpy(h_points,
                              d_points,
                              NUM_SAMPLES * sizeof(float2),
                              cudaMemcpyDeviceToHost));
}

// Called every frame to refresh spectrum with current g_time
static void update_fft()
{
    dim3 block(128, 1, 1);
    dim3 grid((NUM_SAMPLES + block.x - 1) / block.x, 1, 1);

    // 1) Generate time-domain signal
    generate_signal_kernel<<<grid, block>>>(d_signal,
                                            NUM_SAMPLES,
                                            g_time);
    CUDA_SAFE_CALL(cudaGetLastError());
    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    // 2) FFT in-place
    CUFFT_SAFE_CALL(cufftExecC2C(g_fftPlan,
                                 d_signal,
                                 d_signal,
                                 CUFFT_FORWARD));

    // 3) Convert to NDC points
    fft_to_points_kernel<<<grid, block>>>(d_signal,
                                          d_points,
                                          NUM_SAMPLES,
                                          0.2f);
    CUDA_SAFE_CALL(cudaGetLastError());
    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    // 4) Copy to host for immediate-mode GL plotting
    CUDA_SAFE_CALL(cudaMemcpy(h_points,
                              d_points,
                              NUM_SAMPLES * sizeof(float2),
                              cudaMemcpyDeviceToHost));
}


// --------------------------------------------------------------------
// OpenGL drawing (immediate mode, same vibe as msd_cuda_gl.cu)
// --------------------------------------------------------------------

// Simple axes: horizontal baseline, vertical at left
static void draw_axes()
{
    glLineWidth(1.0f);
    glColor3f(0.4f, 0.4f, 0.4f);

    glBegin(GL_LINES);
    // horizontal axis at y = 0
    glVertex2f(-1.0f, 0.0f);
    glVertex2f( 1.0f, 0.0f);

    // vertical axis at x = -1
    glVertex2f(-1.0f, -1.0f);
    glVertex2f(-1.0f,  1.0f);
    glEnd();
}

static void display_func()
{
    // Update FFT for current time
    update_fft();

    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    draw_axes();

    // Plot magnitude spectrum
    glLineWidth(2.0f);
    glColor3f(0.2f, 1.0f, 0.2f);
    glBegin(GL_LINE_STRIP);
    for (int i = 0; i < NUM_SAMPLES; ++i) {
        glVertex2f(h_points[i].x, h_points[i].y);
    }
    glEnd();

    glutSwapBuffers();
}

// Reshape: fixed orthographic view [-1,1] x [-1,1.2] like your MSD code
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

// Keyboard: ESC / Q quits and cleans up
static void keyboard_func(unsigned char key, int x, int y)
{
    (void)x;
    (void)y;

    if (key == 27 || key == 'q' || key == 'Q') {
        if (h_points) {
            std::free(h_points);
            h_points = 0;
        }
        if (d_signal) {
            CUDA_SAFE_CALL(cudaFree(d_signal));
            d_signal = 0;
        }
        if (d_points) {
            CUDA_SAFE_CALL(cudaFree(d_points));
            d_points = 0;
        }

        CUFFT_SAFE_CALL(cufftDestroy(g_fftPlan));

        cudaDeviceReset();
        std::exit(0);
    }
}

// Idle: advance time and redraw
static void idle_func()
{
    g_time += g_dt;
    glutPostRedisplay();
}


// --------------------------------------------------------------------
// Main
// --------------------------------------------------------------------

int main(int argc, char **argv)
{
    printf("CUDA FFT Visualizer (1D, immediate GL)\n");
    printf("  NUM_SAMPLES = %d\n", NUM_SAMPLES);
    printf("Controls: Q / ESC to quit.\n");

    // Init GLUT window (matching your working programs)
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("CUDA FFT Visualizer (Immediate GL, CC 1.1)");

    glClearColor(0.05f, 0.05f, 0.08f, 1.0f);

    // Init CUDA + FFT
    CUDA_SAFE_CALL(cudaSetDevice(0));
    init_fft();

    // Callbacks
    glutDisplayFunc(display_func);
    glutReshapeFunc(reshape_func);
    glutKeyboardFunc(keyboard_func);
    glutIdleFunc(idle_func);

    glutMainLoop();
    return 0;
}

