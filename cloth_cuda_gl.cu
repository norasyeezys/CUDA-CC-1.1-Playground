// cloth_cuda_gl.cu
//
// 2D cloth simulation using CUDA + OpenGL (immediate mode).
// Style matches msd_cuda_gl.cu / laplace_cuda_gl.cu:
//   - CUDA does physics (mass-spring-damper)
//   - Positions copied back to host
//   - OpenGL draws with glBegin/glEnd
//
// Build:
//   nvcc -arch=sm_11 -c cloth_cuda_gl.cu -o cloth_cuda_gl.o
//   g++ cloth_cuda_gl.o -o cloth_cuda_gl \
//       -L/usr/local/cuda/lib64 -lcudart \
//       -lGL -lGLU -lglut
//
// Run:
//   ./cloth_cuda_gl [k] [damping] [gravity_y] [width] [height]
//
//   k          = spring stiffness          (default 1200.0)
//   damping    = velocity damping coeff    (default 2.0)
//   gravity_y  = acceleration in Y (N/kg)  (default -9.0)
//   width      = cloth width in NDC units  (default 1.8)
//   height     = cloth height in NDC units (default 1.2)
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

// --------------------------------------------------------------------
// Cloth configuration
// --------------------------------------------------------------------

// Grid size
#define CLOTH_NX  32
#define CLOTH_NY  32
#define NUM_PARTICLES (CLOTH_NX * CLOTH_NY)

// Simulation parameters with defaults (can be overridden by argv)
static float g_dt          = 0.002f;  // time step per frame
static int   g_substeps    = 2;       // integration substeps per frame
static float g_spring_k    = 1200.0f; // spring stiffness
static float g_damping     = 2.0f;    // velocity damping coefficient
static float g_gravity_y   = -9.8f;   // gravity (downwards)

// Geometry (NDC coordinates)
static float g_cloth_width  = 1.8f;   // width in NDC units
static float g_cloth_height = 1.2f;   // height in NDC units
// Top row around y ~ 0.8, hanging down

// Window
static int g_win_w = 800;
static int g_win_h = 600;

// Host positions (for rendering)
static float2 *h_pos = 0;

// Device arrays
static float2 *d_pos      = 0;  // current positions
static float2 *d_vel      = 0;  // current velocities
static float2 *d_pos_next = 0;  // next positions
static float2 *d_vel_next = 0;  // next velocities
static float2 *d_pos_init = 0;  // initial positions (for pinned row)

// Time accumulator
static float g_time_accum = 0.0f;

// --------------------------------------------------------------------
// Error macro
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


// --------------------------------------------------------------------
// Helpers
// --------------------------------------------------------------------

__host__ __device__ inline int idx2d(int x, int y, int nx)
{
    return y * nx + x;
}

// --------------------------------------------------------------------
// CUDA kernel: integrate cloth one step
// --------------------------------------------------------------------

// Each particle connects structurally to:
//   - left / right (spring rest length = rest_dx)
//   - up / down   (spring rest length = rest_dy)
// Top row (y == CLOTH_NY - 1) is pinned to d_pos_init.
//
__global__ void cloth_step_kernel(const float2 *pos,
                                  const float2 *vel,
                                  float2       *pos_out,
                                  float2       *vel_out,
                                  const float2 *pos_init,
                                  int           nx,
                                  int           ny,
                                  float         dt,
                                  float         k,
                                  float         damping,
                                  float         rest_dx,
                                  float         rest_dy,
                                  float         gravity_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n = nx * ny;
    if (i >= n) return;

    int x = i % nx;
    int y = i / nx;

    // Pinned top row
    if (y == ny - 1) {
        pos_out[i] = pos_init[i];
        float2 vzero = {0.0f, 0.0f};
        vel_out[i] = vzero;
        return;
    }

    float2 p = pos[i];
    float2 v = vel[i];

    float2 force;
    force.x = 0.0f;
    force.y = gravity_y; // mass = 1

    // Structural springs: left / right / up / down

    // Right neighbor
    if (x + 1 < nx) {
        int j = idx2d(x + 1, y, nx);
        float2 pj = pos[j];
        float dx = pj.x - p.x;
        float dy = pj.y - p.y;
        float dist = sqrtf(dx * dx + dy * dy);
        if (dist > 1e-6f) {
            float2 dir = { dx / dist, dy / dist };
            float stretch = dist - rest_dx;
            float fmag = k * stretch;
            force.x += fmag * dir.x;
            force.y += fmag * dir.y;
        }
    }

    // Left neighbor
    if (x - 1 >= 0) {
        int j = idx2d(x - 1, y, nx);
        float2 pj = pos[j];
        float dx = pj.x - p.x;
        float dy = pj.y - p.y;
        float dist = sqrtf(dx * dx + dy * dy);
        if (dist > 1e-6f) {
            float2 dir = { dx / dist, dy / dist };
            float stretch = dist - rest_dx;
            float fmag = k * stretch;
            force.x += fmag * dir.x;
            force.y += fmag * dir.y;
        }
    }

    // Up neighbor
    if (y + 1 < ny) {
        int j = idx2d(x, y + 1, nx);
        float2 pj = pos[j];
        float dx = pj.x - p.x;
        float dy = pj.y - p.y;
        float dist = sqrtf(dx * dx + dy * dy);
        if (dist > 1e-6f) {
            float2 dir = { dx / dist, dy / dist };
            float stretch = dist - rest_dy;
            float fmag = k * stretch;
            force.x += fmag * dir.x;
            force.y += fmag * dir.y;
        }
    }

    // Down neighbor
    if (y - 1 >= 0) {
        int j = idx2d(x, y - 1, nx);
        float2 pj = pos[j];
        float dx = pj.x - p.x;
        float dy = pj.y - p.y;
        float dist = sqrtf(dx * dx + dy * dy);
        if (dist > 1e-6f) {
            float2 dir = { dx / dist, dy / dist };
            float stretch = dist - rest_dy;
            float fmag = k * stretch;
            force.x += fmag * dir.x;
            force.y += fmag * dir.y;
        }
    }

    // Damping
    force.x += -damping * v.x;
    force.y += -damping * v.y;

    // mass = 1
    float2 a;
    a.x = force.x;
    a.y = force.y;

    // Semi-implicit Euler
    v.x += a.x * dt;
    v.y += a.y * dt;

    p.x += v.x * dt;
    p.y += v.y * dt;

    pos_out[i] = p;
    vel_out[i] = v;
}


// --------------------------------------------------------------------
// CUDA-side initialization and update
// --------------------------------------------------------------------

static void init_cloth_cuda()
{
    // Host positions
    h_pos = (float2*)std::malloc(NUM_PARTICLES * sizeof(float2));
    if (!h_pos) {
        fprintf(stderr, "Host alloc failed\n");
        std::exit(1);
    }

    // Allocate device arrays
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_pos,
                              NUM_PARTICLES * sizeof(float2)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_vel,
                              NUM_PARTICLES * sizeof(float2)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_pos_next,
                              NUM_PARTICLES * sizeof(float2)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_vel_next,
                              NUM_PARTICLES * sizeof(float2)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_pos_init,
                              NUM_PARTICLES * sizeof(float2)));

    // Initialize positions in host memory
    // Cloth spans [-g_cloth_width/2, +g_cloth_width/2] in x
    // and from y_top downwards.
    float x_start = -g_cloth_width * 0.5f;
    float y_top   =  0.8f;
    float dx      = g_cloth_width  / (float)(CLOTH_NX - 1);
    float dy      = g_cloth_height / (float)(CLOTH_NY - 1);

    for (int y = 0; y < CLOTH_NY; ++y) {
        for (int x = 0; x < CLOTH_NX; ++x) {
            int i = idx2d(x, y, CLOTH_NX);
            float2 p;
            p.x = x_start + dx * (float)x;
            p.y = y_top   - dy * (float)y;
            h_pos[i] = p;
        }
    }

    // Copy initial positions to device pos and pos_init
    CUDA_SAFE_CALL(cudaMemcpy(d_pos,
                              h_pos,
                              NUM_PARTICLES * sizeof(float2),
                              cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(d_pos_init,
                              h_pos,
                              NUM_PARTICLES * sizeof(float2),
                              cudaMemcpyHostToDevice));

    // Initialize velocities to zero
    float2 *h_vel_zero = (float2*)std::malloc(NUM_PARTICLES * sizeof(float2));
    for (int i = 0; i < NUM_PARTICLES; ++i) {
        h_vel_zero[i].x = 0.0f;
        h_vel_zero[i].y = 0.0f;
    }
    CUDA_SAFE_CALL(cudaMemcpy(d_vel,
                              h_vel_zero,
                              NUM_PARTICLES * sizeof(float2),
                              cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(d_vel_next,
                              h_vel_zero,
                              NUM_PARTICLES * sizeof(float2),
                              cudaMemcpyHostToDevice));
    std::free(h_vel_zero);
}

// One or more substeps per frame
static void update_cloth()
{
    dim3 block(128, 1, 1);
    dim3 grid((NUM_PARTICLES + block.x - 1) / block.x, 1, 1);

    float dx = g_cloth_width  / (float)(CLOTH_NX - 1);
    float dy = g_cloth_height / (float)(CLOTH_NY - 1);

    int   substeps = g_substeps;
    float dt_sub   = g_dt / (float)substeps;

    for (int s = 0; s < substeps; ++s) {
        cloth_step_kernel<<<grid, block>>>(d_pos,
                                           d_vel,
                                           d_pos_next,
                                           d_vel_next,
                                           d_pos_init,
                                           CLOTH_NX,
                                           CLOTH_NY,
                                           dt_sub,
                                           g_spring_k,
                                           g_damping,
                                           dx,
                                           dy,
                                           g_gravity_y);
        CUDA_SAFE_CALL(cudaGetLastError());
        CUDA_SAFE_CALL(cudaDeviceSynchronize());

        // Swap buffers
        float2 *tmp_pos = d_pos;
        d_pos = d_pos_next;
        d_pos_next = tmp_pos;

        float2 *tmp_vel = d_vel;
        d_vel = d_vel_next;
        d_vel_next = tmp_vel;
    }

    // Copy current positions to host for drawing
    CUDA_SAFE_CALL(cudaMemcpy(h_pos,
                              d_pos,
                              NUM_PARTICLES * sizeof(float2),
                              cudaMemcpyDeviceToHost));

    g_time_accum += g_dt;
}


// --------------------------------------------------------------------
// OpenGL drawing
// --------------------------------------------------------------------

static void draw_cloth()
{
    // Draw springs as lines
    glLineWidth(1.0f);
    glColor3f(0.2f, 0.9f, 0.2f);

    glBegin(GL_LINES);
    // Horizontal springs
    for (int y = 0; y < CLOTH_NY; ++y) {
        for (int x = 0; x < CLOTH_NX - 1; ++x) {
            int i0 = idx2d(x,     y, CLOTH_NX);
            int i1 = idx2d(x + 1, y, CLOTH_NX);
            glVertex2f(h_pos[i0].x, h_pos[i0].y);
            glVertex2f(h_pos[i1].x, h_pos[i1].y);
        }
    }
    // Vertical springs
    for (int y = 0; y < CLOTH_NY - 1; ++y) {
        for (int x = 0; x < CLOTH_NX; ++x) {
            int i0 = idx2d(x, y,     CLOTH_NX);
            int i1 = idx2d(x, y + 1, CLOTH_NX);
            glVertex2f(h_pos[i0].x, h_pos[i0].y);
            glVertex2f(h_pos[i1].x, h_pos[i1].y);
        }
    }
    glEnd();

    // Draw particles as points
    glPointSize(3.0f);
    glColor3f(0.9f, 0.3f, 0.3f);
    glBegin(GL_POINTS);
    for (int i = 0; i < NUM_PARTICLES; ++i) {
        glVertex2f(h_pos[i].x, h_pos[i].y);
    }
    glEnd();
}

static void display_func()
{
    update_cloth();

    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    draw_cloth();

    glutSwapBuffers();
}

static void reshape_func(int w, int h)
{
    g_win_w = w;
    g_win_h = h;

    glViewport(0, 0, w, h);

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    // Slight padding around [-1,1] box
    gluOrtho2D(-1.2, 1.2, -1.2, 1.2);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
}

static void keyboard_func(unsigned char key, int x, int y)
{
    (void)x;
    (void)y;

    if (key == 27 || key == 'q' || key == 'Q') {
        if (h_pos) {
            std::free(h_pos);
            h_pos = 0;
        }
        if (d_pos) {
            CUDA_SAFE_CALL(cudaFree(d_pos));
            d_pos = 0;
        }
        if (d_vel) {
            CUDA_SAFE_CALL(cudaFree(d_vel));
            d_vel = 0;
        }
        if (d_pos_next) {
            CUDA_SAFE_CALL(cudaFree(d_pos_next));
            d_pos_next = 0;
        }
        if (d_vel_next) {
            CUDA_SAFE_CALL(cudaFree(d_vel_next));
            d_vel_next = 0;
        }
        if (d_pos_init) {
            CUDA_SAFE_CALL(cudaFree(d_pos_init));
            d_pos_init = 0;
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
    // Parse optional command-line args, same style as msd_cuda_gl:
    //   ./cloth_cuda_gl [k] [damping] [gravity_y] [width] [height]
    if (argc >= 2) g_spring_k     = (float)std::atof(argv[1]);
    if (argc >= 3) g_damping      = (float)std::atof(argv[2]);
    if (argc >= 4) g_gravity_y    = (float)std::atof(argv[3]);
    if (argc >= 5) g_cloth_width  = (float)std::atof(argv[4]);
    if (argc >= 6) g_cloth_height = (float)std::atof(argv[5]);

    printf("CUDA Cloth Simulation (2D grid, mass-spring, immediate GL)\n");
    printf("  Grid: %d x %d = %d particles\n", CLOTH_NX, CLOTH_NY, NUM_PARTICLES);
    printf("  k (spring stiffness)   = %f\n", g_spring_k);
    printf("  damping                = %f\n", g_damping);
    printf("  gravity_y              = %f\n", g_gravity_y);
    printf("  cloth width  (NDC)     = %f\n", g_cloth_width);
    printf("  cloth height (NDC)     = %f\n", g_cloth_height);
    printf("  dt per frame           = %f\n", g_dt);
    printf("  substeps per frame     = %d\n", g_substeps);
    printf("Controls: Q / ESC to quit.\n");

    // Init GLUT
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("CUDA Cloth (CC 1.1 friendly)");

    glClearColor(0.02f, 0.02f, 0.05f, 1.0f);

    // Init CUDA
    CUDA_SAFE_CALL(cudaSetDevice(0));
    init_cloth_cuda();

    // Callbacks
    glutDisplayFunc(display_func);
    glutReshapeFunc(reshape_func);
    glutKeyboardFunc(keyboard_func);
    glutIdleFunc(idle_func);

    glutMainLoop();
    return 0;
}

