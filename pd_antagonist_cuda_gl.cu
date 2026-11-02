// pd_antagonist_cuda_gl.cu
//
// Single-joint PD + antagonist + gravity demo using CUDA + immediate-mode OpenGL.
// CC 1.1 / CUDA 4.x friendly.
//
// Equation (unit inertia I):
//   theta'' = (tau_PD1 + tau_PD2 + tau_g) / I
//
// where
//   tau_PD1 = Kp1 * (theta_target - theta) - Kd1 * theta'
//   tau_PD2 = Kp2 * (theta_rest   - theta) - Kd2 * theta'
//   tau_g   = -gravity_scale * sin(theta)
//
// Integration: semi-implicit Euler.
//
// Controls:
//   - Left mouse drag (horizontal): set target angle (~±60°)
//   - R: reset angle/velocity
//   - Q / ESC: quit
//
// Build (two step, like your others):
//   nvcc -arch=sm_11 -c pd_antagonist_cuda_gl.cu -o pd_antagonist_cuda_gl.o
//   g++ pd_antagonist_cuda_gl.o -o pd_antagonist_cuda_gl \
//       -L/usr/local/cuda/lib64 -lcudart \
//       -lGL -lGLU -lglut
//
// Adjust CUDA/lib paths as needed for your system.

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <GL/gl.h>
#include <GL/glu.h>
#include <GL/glut.h>
#include <cuda_runtime.h>

// ---------------- Simulation parameters ----------------

// Inertia (normalized)
static float g_I = 1.0f;

// Gravity torque scale
static float g_gravity = 5.0f;

// PD agonist gains (toward theta_target)
static float g_Kp1 = 100.0f;
static float g_Kd1 =  6.0f;

// PD antagonist gains (toward theta_rest)
static float g_Kp2 = 1.0f;
static float g_Kd2 =  10.0f;

// Target angle (radians) and antagonist rest angle (radians)
static float g_theta_target = 0.0f;
static float g_theta_rest   = -10.0f * 3.14159265f / 180.0f; // -10 degrees

// Time step and integration steps per frame
static const float g_dt          = 0.001f;
static const int   g_steps_frame = 8;

// Window
static int g_win_w = 800;
static int g_win_h = 600;

// Host copy of current angle
static float g_theta_host = 0.0f;

// Mouse state
static bool g_mouse_down = false;

// ---------------- CUDA device globals for state ----------------

__device__ float d_theta = 0.0f;
__device__ float d_omega = 0.0f;

// ---------------- CUDA helpers ----------------

#define CUDA_SAFE_CALL(call)                                             \
    do {                                                                 \
        cudaError_t err = call;                                          \
        if (err != cudaSuccess) {                                        \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n",             \
                    (int)err, cudaGetErrorString(err), __FILE__, __LINE__); \
            std::exit(EXIT_FAILURE);                                     \
        }                                                                \
    } while (0)

// One PD-antagonist step for theta/omega
__global__ void pd_step_kernel(float I,
                               float gravity_scale,
                               float Kp1, float Kd1,
                               float Kp2, float Kd2,
                               float theta_target,
                               float theta_rest,
                               float dt)
{
    if (blockIdx.x || threadIdx.x) return;

    float th = d_theta;
    float om = d_omega;

    // Errors for agonist and antagonist
    float err1 = theta_target - th;
    float err2 = theta_rest   - th;

    // PD torques
    float tau1 = Kp1 * err1 - Kd1 * om;
    float tau2 = Kp2 * err2 - Kd2 * om;

    // Gravity torque (pendulum-like)
    float tau_g = -gravity_scale * sinf(th);

    float tau = tau1 + tau2 + tau_g;

    // Semi-implicit Euler
    float alpha = tau / I;
    om += alpha * dt;
    th += om * dt;

    d_theta = th;
    d_omega = om;
}

static void init_cuda_state()
{
    CUDA_SAFE_CALL(cudaSetDevice(0));

    // Start with arm raised ~40 degrees
    float th0 = 40.0f * 3.14159265f / 180.0f;
    float om0 = 0.0f;

    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_theta, &th0, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_omega, &om0, sizeof(float)));

    g_theta_host = th0;
}

static void step_simulation()
{
    for (int i = 0; i < g_steps_frame; ++i) {
        pd_step_kernel<<<1, 1>>>(g_I,
                                 g_gravity,
                                 g_Kp1, g_Kd1,
                                 g_Kp2, g_Kd2,
                                 g_theta_target,
                                 g_theta_rest,
                                 g_dt);
        CUDA_SAFE_CALL(cudaGetLastError());
    }
    CUDA_SAFE_CALL(cudaDeviceSynchronize());
    CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_theta_host, d_theta, sizeof(float)));
}

// ---------------- OpenGL drawing ----------------

static void draw_axes()
{
    glLineWidth(1.0f);
    glColor3f(0.3f, 0.3f, 0.3f);

    glBegin(GL_LINES);
    // horizontal axis
    glVertex2f(-1.2f, 0.0f);
    glVertex2f( 1.2f, 0.0f);
    // vertical axis
    glVertex2f(0.0f, -1.2f);
    glVertex2f(0.0f,  1.2f);
    glEnd();
}

static void draw_joint(float theta, float theta_target)
{
    float L      = 0.9f;   // arm length
    float half_w = 0.06f;  // arm half-width

    glPushMatrix();

    // pivot at origin

    // target direction: thin cyan line
    glPushMatrix();
    glRotatef(theta_target * 180.0f / 3.14159265f, 0.0f, 0.0f, 1.0f);
    glColor3f(0.2f, 0.8f, 1.0f);
    glLineWidth(2.0f);
    glBegin(GL_LINES);
    glVertex2f(0.0f, 0.0f);
    glVertex2f(0.0f, -L);
    glEnd();
    glPopMatrix();

    // actual arm: thicker yellow bar
    glRotatef(theta * 180.0f / 3.14159265f, 0.0f, 0.0f, 1.0f);
    glColor3f(0.9f, 0.7f, 0.2f);
    glBegin(GL_QUADS);
    glVertex2f(-half_w, 0.0f);
    glVertex2f( half_w, 0.0f);
    glVertex2f( half_w,-L);
    glVertex2f(-half_w,-L);
    glEnd();

    // pivot disk
    glPointSize(8.0f);
    glColor3f(0.95f, 0.95f, 0.95f);
    glBegin(GL_POINTS);
    glVertex2f(0.0f, 0.0f);
    glEnd();

    glPopMatrix();
}

static void display_func()
{
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    draw_axes();
    draw_joint(g_theta_host, g_theta_target);

    glutSwapBuffers();
}

// ---------------- GLUT callbacks ----------------

static void reshape_func(int w, int h)
{
    g_win_w = w;
    g_win_h = h;

    glViewport(0, 0, w, h);

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    // square-ish world around the joint
    gluOrtho2D(-1.3f, 1.3f, -1.3f, 1.3f);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
}

// Map mouse x to target angle (about ±60 degrees)
static void update_mouse_target(int mx)
{
    float ndc_x = 2.0f * (float)mx / (float)g_win_w - 1.0f;
    float max_deg = 60.0f;
    g_theta_target = ndc_x * max_deg * 3.14159265f / 180.0f;
}

static void mouse_func(int button, int state, int x, int y)
{
    (void)y;

    if (button == GLUT_LEFT_BUTTON) {
        if (state == GLUT_DOWN) {
            g_mouse_down = true;
            update_mouse_target(x);
        } else {
            g_mouse_down = false;
        }
    }
}

static void motion_func(int x, int y)
{
    (void)y;
    if (!g_mouse_down) return;
    update_mouse_target(x);
}

static void keyboard_func(unsigned char key, int x, int y)
{
    (void)x;
    (void)y;

    if (key == 27 || key == 'q' || key == 'Q') {
        cudaDeviceReset();
        std::exit(0);
    }

    if (key == 'r' || key == 'R') {
        init_cuda_state();
    }
}

static void idle_func()
{
    step_simulation();
    glutPostRedisplay();
}

// ---------------- main ----------------

int main(int argc, char **argv)
{
    // Optional: override gains from CLI
    //   ./pd_antagonist_cuda_gl Kp1 Kd1 Kp2 Kd2
    if (argc >= 2) g_Kp1 = (float)std::atof(argv[1]);
    if (argc >= 3) g_Kd1 = (float)std::atof(argv[2]);
    if (argc >= 4) g_Kp2 = (float)std::atof(argv[3]);
    if (argc >= 5) g_Kd2 = (float)std::atof(argv[4]);

    printf("CUDA PD Antagonist Joint (CUDA + immediate-mode OpenGL)\n");
    printf("  Kp1 = %f, Kd1 = %f\n", g_Kp1, g_Kd1);
    printf("  Kp2 = %f, Kd2 = %f\n", g_Kp2, g_Kd2);
    printf("Controls:\n");
    printf("  Left mouse drag: set target angle (~±60 deg)\n");
    printf("  R: reset\n");
    printf("  Q / ESC: quit\n");

    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("CUDA PD Antagonist Joint (Immediate GL, CC 1.1)");

    glClearColor(0.05f, 0.05f, 0.08f, 1.0f);

    init_cuda_state();

    glutDisplayFunc(display_func);
    glutReshapeFunc(reshape_func);
    glutKeyboardFunc(keyboard_func);
    glutMouseFunc(mouse_func);
    glutMotionFunc(motion_func);
    glutIdleFunc(idle_func);

    glutMainLoop();
    return 0;
}

