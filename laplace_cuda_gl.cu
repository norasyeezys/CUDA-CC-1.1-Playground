// laplace_cuda_gl.cu
//
// 2D Laplace solver (potential field) using CUDA + Jacobi iterations,
// visualized as a 3D heightfield in immediate-mode OpenGL (GLUT).
//
// Equation: ∇²φ = 0 on a rectangular grid
// Discretization (Jacobi):
//    φ_new(i,j) = 0.25 * (φ(i+1,j) + φ(i-1,j) + φ(i,j+1) + φ(i,j-1))
// for non-fixed interior points.
//
// Boundary conditions:
//   - Outer border fixed at φ = 0
//   - Circular "electrode" in the center fixed at φ = 1
//
// Build (two-step, like your other programs):
//
//   nvcc -arch=sm_11 -c laplace_cuda_gl.cu -o laplace_cuda_gl.o
//   g++ laplace_cuda_gl.o -o laplace_cuda_gl \
//       -L/usr/local/cuda/lib64 -lcudart \
//       -lGL -lGLU -lglut
//
// Adjust CUDA path if needed (e.g. /usr/local/cuda-4.2/lib64).
//
// Run:
//   export LIBGL_ALWAYS_INDIRECT=0
//   ./laplace_cuda_gl
//
// Controls:
//   Q / ESC : quit
//   W/S     : tilt up/down
//   A/D     : rotate left/right
//   Z/X     : zoom in/out

#include <cstdio>
#include <cstdlib>
#include <cmath>

#include <GL/gl.h>
#include <GL/glu.h>
#include <GL/glut.h>

#include <cuda_runtime.h>

// Grid resolution
#define NX 128
#define NY 128
#define N  (NX * NY)

// Jacobi iterations per frame
static const int   g_iters_per_frame = 50;

// Height scaling for visualization
static const float g_height_scale = 0.7f;

// Host / device arrays
static float         *h_phi      = 0;  // host potential field
static float         *d_phi      = 0;  // device current
static float         *d_phi_new  = 0;  // device next
static unsigned char *d_fixed    = 0;  // device mask: 1 = fixed, 0 = free

// Window + camera
static int   g_win_w     = 800;
static int   g_win_h     = 600;
static float g_cam_rot_x = 45.0f;
static float g_cam_rot_y = -45.0f;
static float g_cam_dist  = 3.0f;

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

__global__ void jacobi_step(float *phi,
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

    if (fixed_mask[id]) {
        // Fixed value (boundary or electrode)
        phi_new[id] = phi[id];
        return;
    }

    // For interior free nodes, apply Laplace stencil
    // NOTE: edges are fixed, so we won't hit boundary here
    float phi_left  = phi[id - 1];
    float phi_right = phi[id + 1];
    float phi_down  = phi[id - nx];
    float phi_up    = phi[id + nx];

    phi_new[id] = 0.25f * (phi_left + phi_right + phi_down + phi_up);
}

// ---------------- Simulation init ----------------

static void init_laplace()
{
    // Host allocation
    h_phi = (float*)std::malloc(N * sizeof(float));
    if (!h_phi) {
        fprintf(stderr, "Host allocation failed\n");
        std::exit(1);
    }

    // Device allocations
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_phi,     N * sizeof(float)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_phi_new, N * sizeof(float)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_fixed,   N * sizeof(unsigned char)));

    // Initialize host arrays: boundary 0, interior 0, central electrode 1
    for (int iy = 0; iy < NY; ++iy) {
        for (int ix = 0; ix < NX; ++ix) {
            int id = idx(ix, iy);

            float val = 0.0f;
            unsigned char fixed = 0;

            // Outer border: φ = 0, fixed
            if (ix == 0 || ix == NX - 1 || iy == 0 || iy == NY - 1) {
                val   = 0.0f;
                fixed = 1;
            }

            // Central circular electrode: φ = 1, fixed
            int cx = NX / 2;
            int cy = NY / 2;
            int dx = ix - cx;
            int dy = iy - cy;
            float r2 = (float)(dx * dx + dy * dy);
            float R  = (float)(NX / 8);   // radius
            if (r2 <= R * R) {
                val   = 1.0f;
                fixed = 1;
            }

            h_phi[id] = val;

            // We'll fill fixed mask on host array then copy
        }
    }

    // Create fixed mask on host
    unsigned char *h_fixed = (unsigned char*)std::malloc(N * sizeof(unsigned char));
    if (!h_fixed) {
        fprintf(stderr, "Host fixed-mask allocation failed\n");
        std::exit(1);
    }

    // Regenerate mask consistent with above
    for (int iy = 0; iy < NY; ++iy) {
        for (int ix = 0; ix < NX; ++ix) {
            int id = idx(ix, iy);

            unsigned char fixed = 0;

            if (ix == 0 || ix == NX - 1 || iy == 0 || iy == NY - 1) {
                fixed = 1;
            }

            int cx = NX / 2;
            int cy = NY / 2;
            int dx = ix - cx;
            int dy = iy - cy;
            float r2 = (float)(dx * dx + dy * dy);
            float R  = (float)(NX / 8);
            if (r2 <= R * R) {
                fixed = 1;
                h_phi[id] = 1.0f;  // ensure
            }

            h_fixed[id] = fixed;
        }
    }

    // Copy to device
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

// Do several Jacobi sweeps per frame, then copy to host
static void step_laplace()
{
    dim3 block(16, 16, 1);
    dim3 grid((NX + block.x - 1) / block.x,
              (NY + block.y - 1) / block.y,
              1);

    for (int iter = 0; iter < g_iters_per_frame; ++iter) {
        jacobi_step<<<grid, block>>>(d_phi,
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

// ---------------- OpenGL rendering ----------------

static void setup_projection()
{
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();

    float aspect = (g_win_h > 0) ? (float)g_win_w / (float)g_win_h : 1.0f;
    gluPerspective(50.0, aspect, 0.1, 20.0);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
}

static void display_func()
{
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    glTranslatef(0.0f, 0.0f, -g_cam_dist);
    glRotatef(g_cam_rot_x, 1.0f, 0.0f, 0.0f);
    glRotatef(g_cam_rot_y, 0.0f, 1.0f, 0.0f);

    glEnable(GL_DEPTH_TEST);
    glShadeModel(GL_SMOOTH);

    // Draw heightfield
    for (int iy = 0; iy < NY - 1; ++iy) {
        glBegin(GL_TRIANGLE_STRIP);
        for (int ix = 0; ix < NX; ++ix) {
            int id0 = iy * NX + ix;
            int id1 = (iy + 1) * NX + ix;

            float phi0 = h_phi[id0];  // potential at row iy
            float phi1 = h_phi[id1];  // potential at row iy+1

            // map grid to world coords in [-1,1] x [-1,1]
            float x = -1.0f + 2.0f * (float)ix / (float)(NX - 1);
            float z0 = -1.0f + 2.0f * (float)iy / (float)(NY - 1);
            float z1 = -1.0f + 2.0f * (float)(iy + 1) / (float)(NY - 1);

            float y0 = phi0 * g_height_scale;
            float y1 = phi1 * g_height_scale;

            // color: blue (low) → green → yellow → red (high-ish)
            float c0 = phi0;
            if (c0 < 0.0f) c0 = 0.0f;
            if (c0 > 1.0f) c0 = 1.0f;

            float c1 = phi1;
            if (c1 < 0.0f) c1 = 0.0f;
            if (c1 > 1.0f) c1 = 1.0f;

            // simple gradient: (r,g,b) based on c
            // here: low = dark blue, high = bright yellow/white-ish
            glColor3f(0.2f * (1.0f - c0) + c0,
                      c0,
                      0.6f * (1.0f - c0));
            glVertex3f(x, y0, z0);

            glColor3f(0.2f * (1.0f - c1) + c1,
                      c1,
                      0.6f * (1.0f - c1));
            glVertex3f(x, y1, z1);
        }
        glEnd();
    }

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
        if (h_phi) {
            std::free(h_phi);
            h_phi = 0;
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

    // camera: WASD / ZX
    if (key == 'w') g_cam_rot_x -= 3.0f;
    if (key == 's') g_cam_rot_x += 3.0f;
    if (key == 'a') g_cam_rot_y -= 3.0f;
    if (key == 'd') g_cam_rot_y += 3.0f;
    if (key == 'z') g_cam_dist  -= 0.1f;
    if (key == 'x') g_cam_dist  += 0.1f;
}

static void idle_func()
{
    step_laplace();
    glutPostRedisplay();
}

// ---------------- main ----------------

int main(int argc, char **argv)
{
    printf("CUDA Laplace Solver (Immediate GL, CC 1.1)\n");
    printf("  Grid: %d x %d (%d nodes)\n", NX, NY, N);
    printf("  Boundary: outer border φ=0, central disk φ=1\n");
    printf("  Controls:\n");
    printf("    Q / ESC : quit\n");
    printf("    W/S     : tilt up/down\n");
    printf("    A/D     : rotate left/right\n");
    printf("    Z/X     : zoom in/out\n");

    // Init GLUT
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("CUDA Laplace Field (Immediate GL, CC 1.1)");

    glClearColor(0.05f, 0.05f, 0.08f, 1.0f);
    setup_projection();

    // Init CUDA + Laplace field
    CUDA_SAFE_CALL(cudaSetDevice(0));
    init_laplace();

    // Callbacks
    glutDisplayFunc(display_func);
    glutReshapeFunc(reshape_func);
    glutKeyboardFunc(keyboard_func);
    glutIdleFunc(idle_func);

    glutMainLoop();
    return 0;
}

