// cuda_cloth_gl.cu
//
// Simple CUDA-driven cloth simulation rendered with immediate-mode OpenGL.
// CC 1.1 / CUDA 4.x friendly, no interop, no VBOs, no GLEW.
//
// Cloth model:
//   - Grid of NX x NY point masses
//   - Structural springs to up/down/left/right neighbors
//   - Gravity and velocity damping
//   - Top-left and top-right masses are pinned (anchors)
//
// Build (two-step, like your other programs):
//
//   nvcc -arch=sm_11 -c cuda_cloth_gl.cu -o cuda_cloth_gl.o
//   g++ cuda_cloth_gl.o -o cuda_cloth_gl \
//       -L/usr/local/cuda/lib64 -lcudart \
//       -lGL -lGLU -lglut
//
// Adjust CUDA path if needed (e.g. /usr/local/cuda-4.2/lib64).
//
// Run:
//   export LIBGL_ALWAYS_INDIRECT=0
//   ./cuda_cloth_gl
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

// Cloth resolution
#define NX 30
#define NY 30
#define N_VERTS (NX * NY)

// Host / device buffers
static float3 *h_pos = 0;      // host positions
static float3 *d_pos = 0;      // device positions
static float3 *d_vel = 0;      // device velocities

// Simulation parameters - Fixed
static const float g_dt             = 0.004f;  // time step
static const int   g_steps_per_frame = 5;      // integration substeps per frame
static const float g_mass           = 1.0f;    // mass per node
static const float g_damp_vel       = 0.995f;  // velocity damping factor

// Simulation parameters - Changeable
static float g_k_struct       = 80.0f;   // spring stiffness
static float g_gravity        = -3.0f;   // gravity in -Y

// Rest lengths (computed from initial grid)
// Horizontal and vertical
static float g_rest_x = 0.0f;
static float g_rest_y = 0.0f;

// Window + camera
static int   g_win_w = 800;
static int   g_win_h = 600;
static float g_cam_rot_x = 30.0f;
static float g_cam_rot_y = -30.0f;
static float g_cam_dist  = 3.0f;

// CUDA safety macro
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

// ---------------------- CUDA math helpers -------------------------

__host__ __device__ inline float3 f3_add(const float3 &a, const float3 &b)
{
    float3 r; r.x = a.x + b.x; r.y = a.y + b.y; r.z = a.z + b.z; return r;
}

__host__ __device__ inline float3 f3_sub(const float3 &a, const float3 &b)
{
    float3 r; r.x = a.x - b.x; r.y = a.y - b.y; r.z = a.z - b.z; return r;
}

__host__ __device__ inline float3 f3_scale(const float3 &a, float s)
{
    float3 r; r.x = a.x * s; r.y = a.y * s; r.z = a.z * s; return r;
}

// ---------------------- CUDA kernel -------------------------

__global__ void cloth_step_kernel(float3 *pos,
                                  float3 *vel,
                                  float   dt,
                                  float   mass,
                                  float   k_struct,
                                  float   rest_x,
                                  float   rest_y,
                                  float   gravity,
                                  float   damp_vel)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix < 0 || ix >= NX || iy < 0 || iy >= NY)
        return;

    // Pinned corners: skip integration
    bool pinned = (iy == NY - 1 && (ix == 0 || ix == NX - 1));
    int  id     = idx(ix, iy);

    float3 p = pos[id];
    float3 v = vel[id];

    if (!pinned) {
        float3 force;
        force.x = 0.0f;
        force.y = gravity * mass;  // gravity downwards
        force.z = 0.0f;

        // Structural springs: left, right, up, down
        // left neighbor
        if (ix > 0) {
            int n_id = idx(ix - 1, iy);
            float3 pn = pos[n_id];
            float3 d  = f3_sub(pn, p);
            float dist = sqrtf(d.x*d.x + d.y*d.y + d.z*d.z) + 1e-6f;
            float3 dir = f3_scale(d, 1.0f / dist);
            float  fmag = k_struct * (dist - rest_x);
            force = f3_add(force, f3_scale(dir, fmag));
        }
        // right neighbor
        if (ix < NX - 1) {
            int n_id = idx(ix + 1, iy);
            float3 pn = pos[n_id];
            float3 d  = f3_sub(pn, p);
            float dist = sqrtf(d.x*d.x + d.y*d.y + d.z*d.z) + 1e-6f;
            float3 dir = f3_scale(d, 1.0f / dist);
            float  fmag = k_struct * (dist - rest_x);
            force = f3_add(force, f3_scale(dir, fmag));
        }
        // down neighbor
        if (iy > 0) {
            int n_id = idx(ix, iy - 1);
            float3 pn = pos[n_id];
            float3 d  = f3_sub(pn, p);
            float dist = sqrtf(d.x*d.x + d.y*d.y + d.z*d.z) + 1e-6f;
            float3 dir = f3_scale(d, 1.0f / dist);
            float  fmag = k_struct * (dist - rest_y);
            force = f3_add(force, f3_scale(dir, fmag));
        }
        // up neighbor
        if (iy < NY - 1) {
            int n_id = idx(ix, iy + 1);
            float3 pn = pos[n_id];
            float3 d  = f3_sub(pn, p);
            float dist = sqrtf(d.x*d.x + d.y*d.y + d.z*d.z) + 1e-6f;
            float3 dir = f3_scale(d, 1.0f / dist);
            float  fmag = k_struct * (dist - rest_y);
            force = f3_add(force, f3_scale(dir, fmag));
        }

        float inv_m = 1.0f / mass;
        float3 a = f3_scale(force, inv_m);

        // integrate
        v = f3_add(v, f3_scale(a, dt));
        v = f3_scale(v, damp_vel);
        p = f3_add(p, f3_scale(v, dt));
    } else {
        // keep pinned points fixed and velocity zero
        v.x = v.y = v.z = 0.0f;
    }

    pos[id] = p;
    vel[id] = v;
}

// ---------------------- Simulation init -------------------------

static void init_cloth()
{
    // allocate host + device
    h_pos = (float3*)std::malloc(N_VERTS * sizeof(float3));
    if (!h_pos) {
        fprintf(stderr, "Host alloc failed\n");
        std::exit(1);
    }

    CUDA_SAFE_CALL(cudaMalloc((void**)&d_pos, N_VERTS * sizeof(float3)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_vel, N_VERTS * sizeof(float3)));

    // initial grid in X-Z plane, Y = 0
    // width and height of cloth
    float width  = 1.8f;
    float height = 1.2f;

    g_rest_x = width  / (float)(NX - 1);
    g_rest_y = height / (float)(NY - 1);

    float x0 = -width * 0.5f;
    float z0 = -height * 0.5f;

    for (int iy = 0; iy < NY; ++iy) {
        for (int ix = 0; ix < NX; ++ix) {
            int id = idx(ix, iy);
            float3 p;
            p.x = x0 + g_rest_x * (float)ix;
            p.y = 0.0f;
            p.z = z0 + g_rest_y * (float)iy;
            h_pos[id] = p;
        }
    }

    CUDA_SAFE_CALL(cudaMemcpy(d_pos, h_pos,
                              N_VERTS * sizeof(float3),
                              cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemset(d_vel, 0, N_VERTS * sizeof(float3)));
}

// multiple integration steps per frame, then copy back to host
static void step_cloth()
{
    dim3 block(16, 16, 1);
    dim3 grid((NX + block.x - 1) / block.x,
              (NY + block.y - 1) / block.y,
              1);

    for (int i = 0; i < g_steps_per_frame; ++i) {
        cloth_step_kernel<<<grid, block>>>(d_pos, d_vel,
                                           g_dt,
                                           g_mass,
                                           g_k_struct,
                                           g_rest_x,
                                           g_rest_y,
                                           g_gravity,
                                           g_damp_vel);
        CUDA_SAFE_CALL(cudaGetLastError());
    }
    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    CUDA_SAFE_CALL(cudaMemcpy(h_pos, d_pos,
                              N_VERTS * sizeof(float3),
                              cudaMemcpyDeviceToHost));
}

// ---------------------- OpenGL rendering -------------------------

static void setup_projection()
{
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();

    float aspect = (g_win_h > 0) ? (float)g_win_w / (float)g_win_h : 1.0f;
    gluPerspective(45.0, aspect, 0.1, 20.0);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
}

static void draw_cloth_mesh()
{
    glEnable(GL_DEPTH_TEST);
    glShadeModel(GL_SMOOTH);

    for (int iy = 0; iy < NY - 1; ++iy) {
        glBegin(GL_TRIANGLE_STRIP);
        for (int ix = 0; ix < NX; ++ix) {
            int id0 = idx(ix, iy);
            int id1 = idx(ix, iy + 1);
            float3 p0 = h_pos[id0];
            float3 p1 = h_pos[id1];

            // Color based on height (y)
            float c0 = 0.5f - 0.7f * p0.y;
            float c1 = 0.5f - 0.7f * p1.y;
            if (c0 < 0.0f) c0 = 0.0f; if (c0 > 1.0f) c0 = 1.0f;
            if (c1 < 0.0f) c1 = 0.0f; if (c1 > 1.0f) c1 = 1.0f;

            glColor3f(0.2f, c0, 0.4f);
            glVertex3f(p0.x, p0.y, p0.z);

            glColor3f(0.2f, c1, 0.4f);
            glVertex3f(p1.x, p1.y, p1.z);
        }
        glEnd();
    }

    // highlight pinned corners
    glPointSize(6.0f);
    glBegin(GL_POINTS);
    glColor3f(1.0f, 0.8f, 0.2f);
    float3 pL = h_pos[idx(0, NY - 1)];
    float3 pR = h_pos[idx(NX - 1, NY - 1)];
    glVertex3f(pL.x, pL.y, pL.z);
    glVertex3f(pR.x, pR.y, pR.z);
    glEnd();
}

static void display_func()
{
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    glTranslatef(0.0f, 0.0f, -g_cam_dist);
    glRotatef(g_cam_rot_x, 1.0f, 0.0f, 0.0f);
    glRotatef(g_cam_rot_y, 0.0f, 1.0f, 0.0f);

    draw_cloth_mesh();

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
    (void)x; (void)y;

    if (key == 27 || key == 'q' || key == 'Q') {
        if (h_pos) {
            std::free(h_pos);
            h_pos = 0;
        }
        if (d_pos) {
            cudaFree(d_pos);
            d_pos = 0;
        }
        if (d_vel) {
            cudaFree(d_vel);
            d_vel = 0;
        }
        cudaDeviceReset();
        std::exit(0);
    }

    // simple camera controls: WASD / ZX
    if (key == 'w') g_cam_rot_x -= 3.0f;
    if (key == 's') g_cam_rot_x += 3.0f;
    if (key == 'a') g_cam_rot_y -= 3.0f;
    if (key == 'd') g_cam_rot_y += 3.0f;
    if (key == 'z') g_cam_dist  -= 0.1f;
    if (key == 'x') g_cam_dist  += 0.1f;
}

static void idle_func()
{
    step_cloth();
    glutPostRedisplay();
}

// ---------------------- main -------------------------

int main(int argc, char **argv){
    if (argc >= 2) g_k_struct  = (float)std::atof(argv[1]);
    if (argc >= 3) g_gravity   = (float)std::atof(argv[2]);

    printf("CUDA Cloth Simulation (Immediate GL, CC 1.1)\n");
    printf("  Stiffness k = %f\n", g_k_struct);
    printf("  Gravity = %f\n", g_gravity);
    printf("  Grid: %d x %d (%d vertices)\n", NX, NY, N_VERTS);
    printf("  Controls:\n");
    printf("    Q / ESC : quit\n");
    printf("    W/S     : tilt up/down\n");
    printf("    A/D     : rotate left/right\n");
    printf("    Z/X     : zoom in/out\n");

    // Init GLUT
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("CUDA Cloth (Immediate GL, CC 1.1)");

    glClearColor(0.05f, 0.05f, 0.08f, 1.0f);
    setup_projection();

    // Init CUDA + cloth
    CUDA_SAFE_CALL(cudaSetDevice(0));
    init_cloth();

    // Callbacks
    glutDisplayFunc(display_func);
    glutReshapeFunc(reshape_func);
    glutKeyboardFunc(keyboard_func);
    glutIdleFunc(idle_func);

    glutMainLoop();
    return 0;
}

