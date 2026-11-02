// arm_workspace_ik_gl.cu
//
// CUDA + immediate-mode OpenGL visualizer for a 2-link planar arm.
// - CUDA computes the forward kinematics over a grid of (theta1, theta2)
//   and stores end-effector positions.
// - OpenGL draws the reachable workspace as a point cloud.
// - Left-click sets a target point; the program finds the closest
//   sampled configuration and draws the arm reaching for it.
//
// CC 1.1 / CUDA 4.x friendly.
// No GLEW, no VBOs, no CUDA-GL interop.
//
// Build (two-step, like your other programs):
//   nvcc -arch=sm_11 -c arm_workspace_ik_gl.cu -o arm_workspace_ik_gl.o
//   g++ arm_workspace_ik_gl.o -o arm_workspace_ik_gl \
//       -L/usr/local/cuda/lib64 -lcudart \
//       -lGL -lGLU -lglut
//
// Adjust CUDA lib path as needed (e.g. /usr/local/cuda-4.2/lib64)
//
// Run:
//   LIBGL_ALWAYS_INDIRECT=0 ./arm_workspace_ik_gl
//   LIBGL_ALWAYS_INDIRECT=0 ./arm_workspace_ik_gl  1.0 0.7
//     args: L1 L2  (link lengths)

#include <cstdio>
#include <cstdlib>
#include <cmath>

#include <GL/gl.h>
#include <GL/glu.h>
#include <GL/glut.h>

#include <cuda_runtime.h>

// Grid resolution in joint space
#define N_TH1 128
#define N_TH2 128
#define N_POINTS (N_TH1 * N_TH2)

// Joint angle ranges
static const float g_th1_min = -3.14159265f;
static const float g_th1_max =  3.14159265f;
static const float g_th2_min = -3.14159265f;
static const float g_th2_max =  3.14159265f;

// Link lengths
static float g_L1 = 1.0f;
static float g_L2 = 0.7f;
static float g_reach_R = 1.7f; // L1+L2, set later

// Host buffer of reachable positions (world coordinates)
static float2 *h_pos = 0;

// Window
static int g_win_w = 800;
static int g_win_h = 800;

// Target point in world coordinates
static float g_target_x = 0.0f;
static float g_target_y = 0.0f;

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


// -------------------------------------------------------------
// CUDA kernel: forward kinematics over grid of joint angles
// -------------------------------------------------------------

__global__ void fk_kernel(float2 *pos,
                          int     nTh1,
                          int     nTh2,
                          float   L1,
                          float   L2,
                          float   th1_min,
                          float   th1_max,
                          float   th2_min,
                          float   th2_max)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int N   = nTh1 * nTh2;
    if (tid >= N) return;

    int i = tid % nTh1;  // theta1 index
    int j = tid / nTh1;  // theta2 index

    float t1 = th1_min + (th1_max - th1_min) * (float)i / (float)(nTh1 - 1);
    float t2 = th2_min + (th2_max - th2_min) * (float)j / (float)(nTh2 - 1);

    float c1  = cosf(t1);
    float s1  = sinf(t1);
    float c12 = cosf(t1 + t2);
    float s12 = sinf(t1 + t2);

    float x = L1 * c1  + L2 * c12;
    float y = L1 * s1  + L2 * s12;

    pos[tid] = make_float2(x, y);
}


// -------------------------------------------------------------
// CUDA init
// -------------------------------------------------------------

static void init_cuda_workspace()
{
    g_reach_R = g_L1 + g_L2;
    g_target_x = 0.7f * g_reach_R;
    g_target_y = 0.0f;

    h_pos = (float2*)std::malloc(N_POINTS * sizeof(float2));
    if (!h_pos) {
        fprintf(stderr, "Host alloc failed\n");
        std::exit(1);
    }

    float2 *d_pos = 0;
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_pos,
                              N_POINTS * sizeof(float2)));

    dim3 block(128, 1, 1);
    dim3 grid((N_POINTS + block.x - 1) / block.x, 1, 1);

    fk_kernel<<<grid, block>>>(d_pos,
                               N_TH1, N_TH2,
                               g_L1, g_L2,
                               g_th1_min, g_th1_max,
                               g_th2_min, g_th2_max);
    CUDA_SAFE_CALL(cudaGetLastError());
    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    CUDA_SAFE_CALL(cudaMemcpy(h_pos,
                              d_pos,
                              N_POINTS * sizeof(float2),
                              cudaMemcpyDeviceToHost));

    CUDA_SAFE_CALL(cudaFree(d_pos));
}


// -------------------------------------------------------------
// OpenGL helpers
// -------------------------------------------------------------

static void draw_axes()
{
    glLineWidth(1.0f);
    glColor3f(0.4f, 0.4f, 0.4f);

    glBegin(GL_LINES);
    // x-axis
    glVertex2f(-g_reach_R, 0.0f);
    glVertex2f( g_reach_R, 0.0f);
    // y-axis
    glVertex2f(0.0f, -g_reach_R);
    glVertex2f(0.0f,  g_reach_R);
    glEnd();
}

static void draw_target()
{
    float s = 0.03f * g_reach_R;
    glLineWidth(2.0f);
    glColor3f(1.0f, 0.8f, 0.2f);
    glBegin(GL_LINES);
    glVertex2f(g_target_x - s, g_target_y);
    glVertex2f(g_target_x + s, g_target_y);
    glVertex2f(g_target_x, g_target_y - s);
    glVertex2f(g_target_x, g_target_y + s);
    glEnd();
}


// -------------------------------------------------------------
// Display: draw workspace points + best IK configuration
// -------------------------------------------------------------

static void display_func()
{
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    draw_axes();
    draw_target();

    // Draw workspace points, highlight those near target
    float tol = 0.05f * g_reach_R;
    float tol2 = tol * tol;

    glPointSize(2.0f);
    glBegin(GL_POINTS);
    float best_d2 = 1e30f;
    int   best_idx = -1;

    for (int idx = 0; idx < N_POINTS; ++idx) {
        float2 p = h_pos[idx];
        float dx = p.x - g_target_x;
        float dy = p.y - g_target_y;
        float d2 = dx * dx + dy * dy;

        if (d2 < best_d2) {
            best_d2  = d2;
            best_idx = idx;
        }

        // Color based on proximity
        if (d2 < tol2) {
            glColor3f(1.0f, 1.0f, 0.2f); // bright near target
        } else {
            float t = d2 / (g_reach_R * g_reach_R);
            if (t > 1.0f) t = 1.0f;
            float c = 0.2f + 0.5f * (1.0f - t);
            glColor3f(0.2f, c, 0.2f); // greenish fading with distance
        }

        glVertex2f(p.x, p.y);
    }
    glEnd();

    // Draw the arm for the best configuration
    if (best_idx >= 0) {
        int j = best_idx / N_TH1;
        int i = best_idx % N_TH1;

        float t1 = g_th1_min + (g_th1_max - g_th1_min) * (float)i / (float)(N_TH1 - 1);
        float t2 = g_th2_min + (g_th2_max - g_th2_min) * (float)j / (float)(N_TH2 - 1);

        float x1 = g_L1 * cosf(t1);
        float y1 = g_L1 * sinf(t1);
        float x2 = x1 + g_L2 * cosf(t1 + t2);
        float y2 = y1 + g_L2 * sinf(t1 + t2);

        glLineWidth(3.0f);
        glColor3f(0.2f, 0.8f, 1.0f);
        glBegin(GL_LINES);
        glVertex2f(0.0f, 0.0f);
        glVertex2f(x1,   y1);
        glVertex2f(x1,   y1);
        glVertex2f(x2,   y2);
        glEnd();

        // End-effector point
        glPointSize(6.0f);
        glColor3f(1.0f, 0.5f, 0.3f);
        glBegin(GL_POINTS);
        glVertex2f(x2, y2);
        glEnd();
    }

    glutSwapBuffers();
}

static void reshape_func(int w, int h)
{
    g_win_w = w;
    g_win_h = h;

    glViewport(0, 0, w, h);

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    gluOrtho2D(-g_reach_R, g_reach_R, -g_reach_R, g_reach_R);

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
        cudaDeviceReset();
        std::exit(0);
    }

    if (key == 'r' || key == 'R') {
        g_target_x = 0.7f * g_reach_R;
        g_target_y = 0.0f;
    }
}

// Mouse click sets new target in world coordinates
static void mouse_func(int button, int state, int x, int y)
{
    if (button != GLUT_LEFT_BUTTON || state != GLUT_DOWN) return;

    // window coords -> normalized [-1,1]
    float nx =  2.0f * (float)x / (float)(g_win_w  - 1) - 1.0f;
    float ny = -2.0f * (float)y / (float)(g_win_h - 1) + 1.0f;

    g_target_x = nx * g_reach_R;
    g_target_y = ny * g_reach_R;
}

static void idle_func()
{
    glutPostRedisplay();
}


// -------------------------------------------------------------
// Main
// -------------------------------------------------------------

int main(int argc, char **argv)
{
    if (argc >= 2) g_L1 = (float)std::atof(argv[1]);
    if (argc >= 3) g_L2 = (float)std::atof(argv[2]);

    g_reach_R = g_L1 + g_L2;

    printf("2-Link Arm Workspace + IK (CUDA + OpenGL)\n");
    printf("  L1 = %f\n", g_L1);
    printf("  L2 = %f\n", g_L2);
    printf("  Joint grid: %d x %d = %d samples\n", N_TH1, N_TH2, N_POINTS);
    printf("Controls:\n");
    printf("  Left click: set target\n");
    printf("  R: reset target\n");
    printf("  Q / ESC: quit\n");

    // Init GLUT
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("CUDA 2-Link Arm Workspace + IK (Immediate GL, CC 1.1)");

    glClearColor(0.05f, 0.05f, 0.08f, 1.0f);

    // Init CUDA + workspace
    CUDA_SAFE_CALL(cudaSetDevice(0));
    init_cuda_workspace();

    // Callbacks
    glutDisplayFunc(display_func);
    glutReshapeFunc(reshape_func);
    glutKeyboardFunc(keyboard_func);
    glutMouseFunc(mouse_func);
    glutIdleFunc(idle_func);

    glutMainLoop();
    return 0;
}

