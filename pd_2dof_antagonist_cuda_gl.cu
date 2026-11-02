// pd_2dof_antagonist_cuda_gl.cu
//
// 2-DoF (two-joint) PD control with antagonist (direction-dependent) gains
// per DoF:
//
// For each joint i in {1,2}:
//   If err*omega > 0  (moving toward target):   use (Kp_i_f, Kd_i_f)
//   Else             (moving away / rebounding): use (Kp_i_r, Kd_i_r)
//
// Total gains = 8 (4 per DoF).
//
// Each joint is simulated as an independent pendulum-like DOF with a simple
// gravity torque term for feel/visualization.
//
// Build (example):
//   nvcc -O2 -arch=sm_11 -c pd_2dof_antagonist_cuda_gl.cu -o pd_2dof_antagonist_cuda_gl.o
//   g++ pd_2dof_antagonist_cuda_gl.o -o pd_2dof_antagonist_cuda_gl \
//       -L/usr/local/cuda/lib64 -lcudart \
//       -lGL -lGLU -lglut
//
// Controls:
//   Left mouse drag: set targets (x -> joint1 target, y -> joint2 target)
//   R: reset
//   Q / ESC: quit
//
// CLI overrides (8 params):
//   ./pd_2dof_antagonist_cuda_gl Kp1_f Kd1_f Kp1_r Kd1_r Kp2_f Kd2_f Kp2_r Kd2_r

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <GL/gl.h>
#include <GL/glu.h>
#include <GL/glut.h>
#include <cuda_runtime.h>

// ---------------- Simulation parameters ----------------

static float g_I1 = 1.0f;
static float g_I2 = 1.0f;

static float g_gravity1 = 5.0f;
static float g_gravity2 = 3.5f;

// Antagonist gains (4 per DoF)
static float g_Kp1_f = 30.0f;
static float g_Kd1_f =  2.0f;
static float g_Kp1_r = 60.0f;
static float g_Kd1_r = 10.0f;

static float g_Kp2_f = 25.0f;
static float g_Kd2_f =  1.6f;
static float g_Kp2_r = 50.0f;
static float g_Kd2_r =  8.0f;

// Targets (radians)
static float g_theta1_target = 0.0f;
static float g_theta2_target = 0.0f;

// integration
static const float g_dt = 0.001f;
static const int   g_steps_frame = 8;

// window + input
static int  g_win_w = 900;
static int  g_win_h = 700;
static bool g_mouse_down = false;

// host copies for rendering
static float g_theta1_host = 0.0f;
static float g_theta2_host = 0.0f;

// ---------------- CUDA device globals for state ----------------

__device__ float d_theta1 = 0.0f;
__device__ float d_omega1 = 0.0f;
__device__ float d_theta2 = 0.0f;
__device__ float d_omega2 = 0.0f;

#define CUDA_SAFE_CALL(call)                                             \
    do {                                                                 \
        cudaError_t err = call;                                          \
        if (err != cudaSuccess) {                                        \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n",             \
                    (int)err, cudaGetErrorString(err), __FILE__, __LINE__); \
            std::exit(EXIT_FAILURE);                                     \
        }                                                                \
    } while (0)

// 2-DoF antagonist PD step (independent joints)
__global__ void pd2_antagonist_step_kernel(float I1, float I2,
                                          float gravity1, float gravity2,
                                          float Kp1_f, float Kd1_f,
                                          float Kp1_r, float Kd1_r,
                                          float Kp2_f, float Kd2_f,
                                          float Kp2_r, float Kd2_r,
                                          float theta1_target,
                                          float theta2_target,
                                          float dt)
{
    float th1 = d_theta1;
    float om1 = d_omega1;
    float th2 = d_theta2;
    float om2 = d_omega2;

    // Joint 1
    float err1 = theta1_target - th1;
    float ev1  = err1 * om1;
    float Kp1  = (ev1 > 0.0f) ? Kp1_f : Kp1_r;
    float Kd1  = (ev1 > 0.0f) ? Kd1_f : Kd1_r;

    float tau_pd1 = Kp1 * err1 - Kd1 * om1;
    float tau_g1  = -gravity1 * sinf(th1);
    float alpha1  = (tau_pd1 + tau_g1) / I1;

    // Joint 2
    float err2 = theta2_target - th2;
    float ev2  = err2 * om2;
    float Kp2  = (ev2 > 0.0f) ? Kp2_f : Kp2_r;
    float Kd2  = (ev2 > 0.0f) ? Kd2_f : Kd2_r;

    float tau_pd2 = Kp2 * err2 - Kd2 * om2;
    float tau_g2  = -gravity2 * sinf(th2);
    float alpha2  = (tau_pd2 + tau_g2) / I2;

    // Semi-implicit Euler (per joint)
    om1 += alpha1 * dt;
    th1 += om1 * dt;

    om2 += alpha2 * dt;
    th2 += om2 * dt;

    d_theta1 = th1;
    d_omega1 = om1;
    d_theta2 = th2;
    d_omega2 = om2;
}

static void init_cuda_state()
{
    CUDA_SAFE_CALL(cudaSetDevice(0));

    // Start pose: shoulder up a bit, elbow slightly bent
    float th1 =  35.0f * 3.14159265f / 180.0f;
    float om1 =  0.0f;
    float th2 = -20.0f * 3.14159265f / 180.0f;
    float om2 =  0.0f;

    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_theta1, &th1, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_omega1, &om1, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_theta2, &th2, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_omega2, &om2, sizeof(float)));

    g_theta1_host = th1;
    g_theta2_host = th2;
}

static void reset_state()
{
    init_cuda_state();
}

static void step_simulation()
{
    for (int i = 0; i < g_steps_frame; ++i) {
        pd2_antagonist_step_kernel<<<1, 1>>>(g_I1, g_I2,
                                             g_gravity1, g_gravity2,
                                             g_Kp1_f, g_Kd1_f, g_Kp1_r, g_Kd1_r,
                                             g_Kp2_f, g_Kd2_f, g_Kp2_r, g_Kd2_r,
                                             g_theta1_target,
                                             g_theta2_target,
                                             g_dt);
        CUDA_SAFE_CALL(cudaGetLastError());
    }
    CUDA_SAFE_CALL(cudaDeviceSynchronize());
    CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_theta1_host, d_theta1, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_theta2_host, d_theta2, sizeof(float)));
}

// ---------------- OpenGL drawing ----------------

static void draw_axes()
{
    glLineWidth(1.0f);
    glColor3f(0.3f, 0.3f, 0.3f);

    glBegin(GL_LINES);
    glVertex2f(-1.2f, 0.0f);
    glVertex2f( 1.2f, 0.0f);
    glVertex2f(0.0f, -1.2f);
    glVertex2f(0.0f,  1.2f);
    glEnd();
}

static void draw_circle(float x, float y, float r, int segs)
{
    glBegin(GL_TRIANGLE_FAN);
    glVertex2f(x, y);
    for (int i = 0; i <= segs; ++i) {
        float a = (float)i * 2.0f * 3.14159265f / (float)segs;
        glVertex2f(x + r * cosf(a), y + r * sinf(a));
    }
    glEnd();
}

static void fk_2link(float th1, float th2, float L1, float L2,
                     float &x1, float &y1, float &x2, float &y2)
{
    float s1 = sinf(th1), c1 = cosf(th1);
    x1 = 0.0f + (0.0f * c1 - (-L1) * s1);
    y1 = 0.0f + (0.0f * s1 + (-L1) * c1);

    float th12 = th1 + th2;
    float s12 = sinf(th12), c12 = cosf(th12);
    x2 = x1 + (0.0f * c12 - (-L2) * s12);
    y2 = y1 + (0.0f * s12 + (-L2) * c12);
}

static void draw_arm(float th1, float th2, bool is_target)
{
    const float L1 = 0.65f;
    const float L2 = 0.45f;

    float x1, y1, x2, y2;
    fk_2link(th1, th2, L1, L2, x1, y1, x2, y2);

    if (is_target) {
        glColor3f(0.2f, 0.8f, 1.0f);
        glLineWidth(2.0f);
    } else {
        glColor3f(0.95f, 0.55f, 0.2f);
        glLineWidth(6.0f);
    }

    glBegin(GL_LINES);
    glVertex2f(0.0f, 0.0f);
    glVertex2f(x1, y1);
    glVertex2f(x1, y1);
    glVertex2f(x2, y2);
    glEnd();

    glLineWidth(1.0f);
    if (is_target) glColor3f(0.2f, 0.8f, 1.0f);
    else           glColor3f(0.9f, 0.85f, 0.75f);

    draw_circle(0.0f, 0.0f, 0.04f, 24);
    draw_circle(x1,   y1,   0.035f, 24);
    draw_circle(x2,   y2,   0.03f, 24);
}

static void display_func()
{
    step_simulation();

    char title[512];
    float th1_deg = g_theta1_host * 180.0f / 3.14159265f;
    float th2_deg = g_theta2_host * 180.0f / 3.14159265f;
    float t1_deg  = g_theta1_target * 180.0f / 3.14159265f;
    float t2_deg  = g_theta2_target * 180.0f / 3.14159265f;

    std::snprintf(title, sizeof(title),
                  "2-DoF Antagonist PD | th=[%.1f, %.1f] deg | tgt=[%.1f, %.1f] deg | J1(f:%.0f/%.1f r:%.0f/%.1f) J2(f:%.0f/%.1f r:%.0f/%.1f)",
                  th1_deg, th2_deg, t1_deg, t2_deg,
                  g_Kp1_f, g_Kd1_f, g_Kp1_r, g_Kd1_r,
                  g_Kp2_f, g_Kd2_f, g_Kp2_r, g_Kd2_r);
    glutSetWindowTitle(title);

    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glLoadIdentity();

    draw_axes();

    draw_arm(g_theta1_target, g_theta2_target, true);
    draw_arm(g_theta1_host,   g_theta2_host,   false);

    glutSwapBuffers();
}

static void reshape_func(int w, int h)
{
    g_win_w = (w > 1) ? w : 1;
    g_win_h = (h > 1) ? h : 1;

    glViewport(0, 0, g_win_w, g_win_h);

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    gluOrtho2D(-1.3f, 1.3f, -1.3f, 1.3f);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
}

// Map mouse (x,y) -> targets (about ±70 degrees each)
static void update_mouse_targets(int mx, int my)
{
    float ndc_x =  2.0f * (float)mx / (float)g_win_w - 1.0f;
    float ndc_y =  2.0f * (float)my / (float)g_win_h - 1.0f;

    const float max_deg1 = 70.0f;
    const float max_deg2 = 70.0f;

    g_theta1_target = ndc_x * max_deg1 * 3.14159265f / 180.0f;
    g_theta2_target = (-ndc_y) * max_deg2 * 3.14159265f / 180.0f;
}

static void mouse_func(int button, int state, int x, int y)
{
    if (button == GLUT_LEFT_BUTTON) {
        if (state == GLUT_DOWN) {
            g_mouse_down = true;
            update_mouse_targets(x, y);
        } else {
            g_mouse_down = false;
        }
    }
}

static void motion_func(int x, int y)
{
    if (g_mouse_down) update_mouse_targets(x, y);
}

static void keyboard_func(unsigned char key, int, int)
{
    switch (key) {
        case 'r':
        case 'R':
            reset_state();
            break;
        case 27:
        case 'q':
        case 'Q':
            std::exit(0);
            break;
        default:
            break;
    }
}

static void idle_func()
{
    glutPostRedisplay();
}

// ---------------- main ----------------

int main(int argc, char **argv)
{
    if (argc >= 2) g_Kp1_f = (float)std::atof(argv[1]);
    if (argc >= 3) g_Kd1_f = (float)std::atof(argv[2]);
    if (argc >= 4) g_Kp1_r = (float)std::atof(argv[3]);
    if (argc >= 5) g_Kd1_r = (float)std::atof(argv[4]);
    if (argc >= 6) g_Kp2_f = (float)std::atof(argv[5]);
    if (argc >= 7) g_Kd2_f = (float)std::atof(argv[6]);
    if (argc >= 8) g_Kp2_r = (float)std::atof(argv[7]);
    if (argc >= 9) g_Kd2_r = (float)std::atof(argv[8]);

    printf("CUDA 2-DoF Antagonist PD (Immediate GL)\n");
    printf("  Joint1 Forward: Kp=%f Kd=%f | Reverse: Kp=%f Kd=%f\n",
           g_Kp1_f, g_Kd1_f, g_Kp1_r, g_Kd1_r);
    printf("  Joint2 Forward: Kp=%f Kd=%f | Reverse: Kp=%f Kd=%f\n",
           g_Kp2_f, g_Kd2_f, g_Kp2_r, g_Kd2_r);
    printf("Controls:\n");
    printf("  Left mouse drag: set targets (x -> joint1, y -> joint2)\n");
    printf("  R: reset\n");
    printf("  Q / ESC: quit\n");

    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("2-DoF Antagonist PD (CUDA + Immediate GL)");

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
