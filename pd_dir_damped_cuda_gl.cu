// pd_dir_damped_cuda_gl.cu
//
// Single-joint PD with direction-dependent Kp and Kd (forward vs reverse)
// using CUDA + immediate-mode OpenGL.
//
// Equation (unit inertia I):
//   theta'' = (tau_PD + tau_g) / I
//
//   err = theta_target - theta
//   vel = omega
//   ev  = err * vel
//
//   if (ev > 0) { // moving toward target
//       Kp = Kp_forward
//       Kd = Kd_forward
//   } else {      // moving away / rebounding / drifting
//       Kp = Kp_reverse
//       Kd = Kd_reverse
//   }
//
//   tau_PD = Kp * err - Kd * vel
//   tau_g  = -gravity_scale * sin(theta)
//
// Integration: semi-implicit Euler.
//
// Controls:
//   - Left mouse drag (horizontal): set target angle (~±60°)
//   - R: reset angle/velocity
//   - Q / ESC: quit
//
// Build (two step):
//   nvcc -arch=sm_11 -c pd_dir_damped_cuda_gl.cu -o pd_dir_damped_cuda_gl.o
//   g++ pd_dir_damped_cuda_gl.o -o pd_dir_damped_cuda_gl \
//       -L/usr/local/cuda/lib64 -lcudart \
//       -lGL -lGLU -lglut
//
// Adjust CUDA/lib paths as needed.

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

// PD gains (directional)
static float g_Kp_forward = 30.0f;  // Kp when moving toward target
static float g_Kd_forward =  2.0f;  // Kd when moving toward target

static float g_Kp_reverse = 60.0f;  // Kp when moving away from target
static float g_Kd_reverse = 10.0f;  // Kd when moving away from target

// Target angle (radians)
static float g_theta_target = 0.0f;

// Window
static int g_win_w = 800;
static int g_win_h = 600;

// Host copy of current angle
static float g_theta_host = 0.0f;

// Mouse state
static bool g_mouse_down = false;

// Time step and integration steps per frame
static const float g_dt          = 0.001f;
static const int   g_steps_frame = 8;

// ---------------- CUDA device globals for state ----------------

__device__ float d_theta = 0.0f;
__device__ float d_omega = 0.0f;

#define CUDA_SAFE_CALL(call)                                             \
    do {                                                                 \
        cudaError_t err = call;                                          \
        if (err != cudaSuccess) {                                        \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n",             \
                    (int)err, cudaGetErrorString(err), __FILE__, __LINE__); \
            std::exit(EXIT_FAILURE);                                     \
        }                                                                \
    } while (0)

// One PD step with direction-dependent Kp and Kd
__global__ void pd_dir_step_kernel(float I,
                                   float gravity_scale,
                                   float Kp_forward,
                                   float Kd_forward,
                                   float Kp_reverse,
                                   float Kd_reverse,
                                   float theta_target,
                                   float dt)
{
    if (blockIdx.x || threadIdx.x) return;

    float th = d_theta;
    float om = d_omega;

    float err = theta_target - th;
    float vel = om;

    float ev = err * vel;

    // Direction-sensitive gains
    float Kp = (ev > 0.0f) ? Kp_forward : Kp_reverse;
    float Kd = (ev > 0.0f) ? Kd_forward : Kd_reverse;

    float tau_pd = Kp * err - Kd * vel;

    // Gravity torque (pendulum-like)
    float tau_g = -gravity_scale * sinf(th);

    float tau   = tau_pd + tau_g;
    float alpha = tau / I;

    // Semi-implicit Euler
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
        pd_dir_step_kernel<<<1, 1>>>(g_I,
                                     g_gravity,
                                     g_Kp_forward,
                                     g_Kd_forward,
                                     g_Kp_reverse,
                                     g_Kd_reverse,
                                     g_theta_target,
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
    // Optional CLI overrides:
    //   ./pd_dir_damped_cuda_gl Kp_f Kd_f Kp_r Kd_r
    if (argc >= 2) g_Kp_forward = (float)std::atof(argv[1]);
    if (argc >= 3) g_Kd_forward = (float)std::atof(argv[2]);
    if (argc >= 4) g_Kp_reverse = (float)std::atof(argv[3]);
    if (argc >= 5) g_Kd_reverse = (float)std::atof(argv[4]);

    printf("CUDA PD with Direction-Dependent Kp & Kd (Immediate GL)\n");
    printf("  Forward: Kp = %f, Kd = %f\n", g_Kp_forward, g_Kd_forward);
    printf("  Reverse: Kp = %f, Kd = %f\n", g_Kp_reverse, g_Kd_reverse);
    printf("Controls:\n");
    printf("  Left mouse drag: set target angle (~±60 deg)\n");
    printf("  R: reset\n");
    printf("  Q / ESC: quit\n");

    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("CUDA PD Dir-Damped Joint (Kp+Kd, Immediate GL)");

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

