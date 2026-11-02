// laplace_heatmap_cuda_gl.cu
//
// 2D Laplace solver (Jacobi iterations on CUDA) visualized as a
// 2D color heatmap using immediate-mode OpenGL (glDrawPixels).
//
// Equation: ∇²φ = 0 on a rectangular grid
// Discretization (Jacobi):
//   φ_new(i,j) = 0.25 * (φ(i+1,j) + φ(i-1,j) + φ(i,j+1) + φ(i,j-1))
// for non-fixed interior points.
//
// Boundary conditions:
//   - Outer border fixed at φ = 0
//   - Central disk fixed at φ = 1
//
// Build (two-step, CC 1.1 / CUDA 4.x friendly):
//   nvcc -arch=sm_11 -c laplace_heatmap_cuda_gl.cu -o laplace_heatmap_cuda_gl.o
//   g++ laplace_heatmap_cuda_gl.o -o laplace_heatmap_cuda_gl \
//       -L/usr/local/cuda/lib64 -lcudart \
//       -lGL -lGLU -lglut
//
// Adjust CUDA path if needed (e.g. /usr/local/cuda-4.2/lib64).
//
// Run:
//   export LIBGL_ALWAYS_INDIRECT=0
//   ./laplace_heatmap_cuda_gl
//
// Controls:
//   Q / ESC : quit

#include <cstdio>
#include <cstdlib>
#include <cmath>

#include <GL/gl.h>
#include <GL/glu.h>
#include <GL/glut.h>

#include <cuda_runtime.h>

// Grid resolution
#define NX 256
#define NY 256
#define N  (NX * NY)

// Jacobi iterations per frame
static const int g_iters_per_frame = 50;

// Host / device arrays
static float         *h_phi     = 0;  // potential field on host
static unsigned char *h_img     = 0;  // RGB image buffer on host
static float         *d_phi     = 0;  // device current
static float         *d_phi_new = 0;  // device next
static unsigned char *d_fixed   = 0;  // device mask: 1 = fixed, 0 = free

// Window
static int g_win_w = 800;
static int g_win_h = 800;

#define CUDA_SAFE_CALL(call)                                             \
    do {                                                                 \
        cudaError_t err = call;                                          \
        if (err != cudaSuccess) {                                        \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n",             \
                    (int)err, cudaGetErrorString(err), __FILE__, __LINE__); \
            std::exit(EXIT_FAILURE);                                     \
        }                                                                \
    } while (0)

// Index helper
__host__ __device__ inline int idx(int ix, int iy)
{
    return iy * NX + ix;
}

// ---------------- CUDA kernel: one Jacobi iteration ----------------

__global__ void jacobi_step_heat(float *phi,
                                 float *phi_new,
                                 const unsigned char *fixed_mask,
                                 int nx,
                                 int ny)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix < 0 || ix >= nx || iy < 0 || iy >= ny)
        return;

    int id = iy * nx + ix;

    // Fixed nodes (boundaries or electrode) stay constant
    if (fixed_mask[id]) {
        phi_new[id] = phi[id];
        return;
    }

    // Interior Jacobi update (neighbors are guaranteed in-bounds
    // because boundaries are all fixed and masked)
    float phi_left  = phi[id - 1];
    float phi_right = phi[id + 1];
    float phi_down  = phi[id - nx];
    float phi_up    = phi[id + nx];

    phi_new[id] = 0.25f * (phi_left + phi_right + phi_down + phi_up);
}

// ---------------- Simulation init ----------------

static void init_laplace()
{
    // Host allocations
    h_phi = (float*)std::malloc(N * sizeof(float));
    if (!h_phi) {
        fprintf(stderr, "Host allocation failed\n");
        std::exit(1);
    }

    h_img = (unsigned char*)std::malloc(N * 3 * sizeof(unsigned char));
    if (!h_img) {
        fprintf(stderr, "Host image allocation failed\n");
        std::exit(1);
    }

    // Device allocations
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_phi,     N * sizeof(float)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_phi_new, N * sizeof(float)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_fixed,   N * sizeof(unsigned char)));

    // Initialize host potential and fixed mask
    unsigned char *h_fixed = (unsigned char*)std::malloc(N * sizeof(unsigned char));
    if (!h_fixed) {
        fprintf(stderr, "Host fixed-mask allocation failed\n");
        std::exit(1);
    }

    int cx = NX / 2;
    int cy = NY / 2;
    float R = (float)(NX / 8);

    for (int iy = 0; iy < NY; ++iy) {
        for (int ix = 0; ix < NX; ++ix) {
            int id = idx(ix, iy);

            float val = 0.0f;
            unsigned char fixed = 0;

            // Outer borders fixed at 0
            if (ix == 0 || ix == NX - 1 || iy == 0 || iy == NY - 1) {
                val   = 0.0f;
                fixed = 1;
            }

            // Central circular electrode fixed at 1
            int dx = ix - cx;
            int dy = iy - cy;
            float r2 = (float)(dx * dx + dy * dy);
            if (r2 <= R * R) {
                val   = 1.0f;
                fixed = 1;
            }

            h_phi[id]   = val;
            h_fixed[id] = fixed;
        }
    }

    // Copy initial state to device
    CUDA_SAFE_CALL(cudaMemcpy(d_phi,
                              h_phi,
                              N * sizeof(float),
                              cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(d_phi_new,
                              h_phi,
                              N * sizeof(float),
                              cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(d_fixed,
                              h_fixed,
                              N * sizeof(unsigned char),
                              cudaMemcpyHostToDevice));

    std::free(h_fixed);
}

// Run several Jacobi iterations, then copy phi back
static void step_laplace()
{
    dim3 block(16, 16, 1);
    dim3 grid((NX + block.x - 1) / block.x,
              (NY + block.y - 1) / block.y,
              1);

    for (int it = 0; it < g_iters_per_frame; ++it) {
        jacobi_step_heat<<<grid, block>>>(d_phi,
                                          d_phi_new,
                                          d_fixed,
                                          NX,
                                          NY);
        CUDA_SAFE_CALL(cudaGetLastError());

        // swap pointers
        float *tmp = d_phi;
        d_phi      = d_phi_new;
        d_phi_new  = tmp;
    }

    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    CUDA_SAFE_CALL(cudaMemcpy(h_phi,
                              d_phi,
                              N * sizeof(float),
                              cudaMemcpyDeviceToHost));
}

// Map φ field to RGB image buffer
static void update_image()
{
    // Find min/max for simple normalization
    float phi_min = h_phi[0];
    float phi_max = h_phi[0];

    for (int i = 1; i < N; ++i) {
        float v = h_phi[i];
        if (v < phi_min) phi_min = v;
        if (v > phi_max) phi_max = v;
    }

    float range = phi_max - phi_min;
    if (range < 1e-6f) range = 1e-6f;

    // Fill image
    for (int iy = 0; iy < NY; ++iy) {
        for (int ix = 0; ix < NX; ++ix) {
            int id = idx(ix, iy);
            float v = h_phi[id];

            float c = (v - phi_min) / range;  // [0,1]
            if (c < 0.0f) c = 0.0f;
            if (c > 1.0f) c = 1.0f;

            // Simple "heat" map:
            // low -> dark blue, mid -> green, high -> yellow/white
            float r = c;
            float g = c;
            float b = (1.0f - c) * 0.8f + 0.2f;

            unsigned char R = (unsigned char)(255.0f * r);
            unsigned char G = (unsigned char)(255.0f * g);
            unsigned char B = (unsigned char)(255.0f * b);

            int pix = (iy * NX + ix) * 3;
            h_img[pix + 0] = R;
            h_img[pix + 1] = G;
            h_img[pix + 2] = B;
        }
    }
}

// ---------------- OpenGL rendering ----------------

static void display_func()
{
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    // Draw image covering the [-1,1]x[-1,1] quad
    glRasterPos2f(-1.0f, -1.0f);

    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glDrawPixels(NX, NY, GL_RGB, GL_UNSIGNED_BYTE, h_img);

    glutSwapBuffers();
}

static void reshape_func(int w, int h)
{
    g_win_w = w;
    g_win_h = h;

    glViewport(0, 0, w, h);

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    // Keep a simple 2D ortho; we use glRasterPos in NDC-like coords
    gluOrtho2D(-1.0, 1.0, -1.0, 1.0);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
}

static void keyboard_func(unsigned char key, int x, int y)
{
    (void)x;
    (void)y;

    if (key == 27 || key == 'q' || key == 'Q') {
        if (h_phi) {
            std::free(h_phi);
            h_phi = 0;
        }
        if (h_img) {
            std::free(h_img);
            h_img = 0;
        }
        if (d_phi) {
            cudaFree(d_phi);
            d_phi = 0;
        }
        if (d_phi_new) {
            cudaFree(d_phi_new);
            d_phi_new = 0;
        }
        if (d_fixed) {
            cudaFree(d_fixed);
            d_fixed = 0;
        }
        cudaDeviceReset();
        std::exit(0);
    }
}

static void idle_func()
{
    step_laplace();
    update_image();
    glutPostRedisplay();
}

// ---------------- main ----------------

int main(int argc, char **argv)
{
    printf("CUDA Laplace Heatmap (Immediate GL, CC 1.1)\n");
    printf("  Grid: %d x %d (%d nodes)\n", NX, NY, N);
    printf("  Boundary: outer border φ=0, central disk φ=1\n");
    printf("  Controls:\n");
    printf("    Q / ESC : quit\n");

    // Init GLUT
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("CUDA Laplace Heatmap (Immediate GL, CC 1.1)");

    glClearColor(0.05f, 0.05f, 0.08f, 1.0f);

    // Init CUDA + Laplace field
    CUDA_SAFE_CALL(cudaSetDevice(0));
    init_laplace();
    update_image();

    // Callbacks
    glutDisplayFunc(display_func);
    glutReshapeFunc(reshape_func);
    glutKeyboardFunc(keyboard_func);
    glutIdleFunc(idle_func);

    glutMainLoop();
    return 0;
}

