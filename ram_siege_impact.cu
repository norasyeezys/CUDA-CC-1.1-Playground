// ram_siege_impact.cu
//
// CUDA + OpenGL "siege ram" pendulum demo, CC 1.1 friendly.
// A rigid beam (ram) hangs from a pivot and swings in 2D.
// Dynamics integrated on the GPU, drawn with immediate-mode GL.
//
// Equation (unit mass, planar):
//   theta'' = -(g/L)*sin(theta) - damp*theta' + tau_ext / (L*L)
//
// Integration: semi-implicit Euler.
//
// Controls:
//   - Left mouse drag (horizontal): apply torque (drive the ram)
//   - Release mouse: torque = 0, free swing with damping + impacts
//   - Q / ESC: quit
//
// Build (two step, like your others):
//   nvcc -arch=sm_11 -c ram_siege_impact.cu -o ram_siege_impact.o
//   g++ ram_siege_impact.o -o ram_siege_impact \
//       -L/usr/local/cuda/lib64 -lcudart \
//       -lGL -lGLU -lglut
//
// Adjust CUDA lib path if needed (e.g. /usr/local/cuda-4.2/lib64)
// Run:
//   export LIBGL_ALWAYS_INDIRECT=0
//   ./ram_siege_impact

#include <cstdio>
#include <cstdlib>
#include <cmath>

#include <GL/gl.h>
#include <GL/glu.h>
#include <GL/glut.h>

#include <cuda_runtime.h>

// Pendulum parameters
static float g_L     = 1.2f;   // beam length (world units)
static float g_g     = 9.81f;  // gravity
static float g_damp  = 0.25f;  // damping on theta_dot

// Wall / impact parameters
static float g_impact_damp  = 0.2f;   // coefficient of restitution at impact [0..1]
static float g_theta_wall   = 0.0f;   // angle where ram contacts wall (rad)

// External torque from mouse
static float g_tau_ext = 0.0f;

// Time step and integration steps per frame
static const float g_dt          = 0.001f;
static const int   g_steps_frame = 8;

// Window
static int g_win_w = 800;
static int g_win_h = 600;

// Host copy of angle
static float g_theta_host = 0.0f;

// Mouse state
static bool g_mouse_down = false;

// CUDA device globals for state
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

// One integration step for theta/omega
__global__ void ram_step_kernel(float L, float g, float damp,
                                float tau_ext, float dt,
                                float theta_wall, float impact_damp)
{
    if (blockIdx.x || threadIdx.x) return;

    float th = d_theta;
    float om = d_omega;

    float I = L * L; // moment for unit mass at end (proportional)
    float alpha = -(g / L) * sinf(th) - damp * om + tau_ext / I;

    om += alpha * dt;
    th += om * dt;

    // Simple wall collision model:
    //   - theta_wall defines the contact angle
    //   - motion is constrained to one side of the wall
    //   - at impact, angular velocity is reflected and scaled by impact_damp
    if (theta_wall >= 0.0f) {
        // Allowed region: th <= theta_wall (ram on the "left")
        if (th > theta_wall) {
            th = theta_wall;
            if (om > 0.0f) {
                om = -om * impact_damp;
            }
        }
    } else {
        // Allowed region: th >= theta_wall (ram on the "right")
        if (th < theta_wall) {
            th = theta_wall;
            if (om < 0.0f) {
                om = -om * impact_damp;
            }
        }
    }

    d_theta = th;
    d_omega = om;
}

static void init_cuda_state()
{
    CUDA_SAFE_CALL(cudaSetDevice(0));
    float th0 = -0.4f; // small initial offset (start "behind" the wall)
    float om0 =  0.0f;
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_theta, &th0, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_omega, &om0, sizeof(float)));
    g_theta_host = th0;
}

static void step_simulation()
{
    for (int i = 0; i < g_steps_frame; ++i) {
        ram_step_kernel<<<1, 1>>>(g_L, g_g, g_damp, g_tau_ext, g_dt,
                                  g_theta_wall, g_impact_damp);
        CUDA_SAFE_CALL(cudaGetLastError());
    }
    CUDA_SAFE_CALL(cudaDeviceSynchronize());
    CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_theta_host, d_theta, sizeof(float)));
}

// ---------------- OpenGL drawing ----------------

static void draw_support()
{
    glColor3f(0.7f, 0.7f, 0.7f);
    glLineWidth(3.0f);

    glBegin(GL_LINES);
    // top beam
    glVertex2f(-0.8f, 1.0f);
    glVertex2f( 0.8f, 1.0f);
    // side posts
    glVertex2f(-0.8f, 1.0f);
    glVertex2f(-0.8f,-0.8f);
    glVertex2f( 0.8f, 1.0f);
    glVertex2f( 0.8f,-0.8f);
    glEnd();

    // pivot block at center top
    glColor3f(0.9f, 0.9f, 0.9f);
    glBegin(GL_QUADS);
    glVertex2f(-0.08f, 0.96f);
    glVertex2f( 0.08f, 0.96f);
    glVertex2f( 0.08f, 1.04f);
    glVertex2f(-0.08f, 1.04f);
    glEnd();
}

static void draw_ram(float theta)
{
    // pivot at (0, 1.0)
    float pivot_x = 0.0f;
    float pivot_y = 1.0f;

    glPushMatrix();
    glTranslatef(pivot_x, pivot_y, 0.0f);
    glRotatef(theta * 180.0f / 3.14159265f, 0.0f, 0.0f, 1.0f);

    float L = g_L;
    float half_w = 0.08f;

    // ropes
    glColor3f(0.7f, 0.7f, 0.7f);
    glLineWidth(2.0f);
    glBegin(GL_LINES);
    glVertex2f(-half_w * 0.6f, 0.0f);
    glVertex2f(-half_w * 0.6f, -L * 0.2f);
    glVertex2f( half_w * 0.6f, 0.0f);
    glVertex2f( half_w * 0.6f, -L * 0.2f);
    glEnd();

    // beam body
    glColor3f(0.5f, 0.3f, 0.1f);
    glBegin(GL_QUADS);
    glVertex2f(-half_w, 0.0f);
    glVertex2f( half_w, 0.0f);
    glVertex2f( half_w,-L);
    glVertex2f(-half_w,-L);
    glEnd();

    // heavy front "ram head"
    glColor3f(0.3f, 0.3f, 0.3f);
    glBegin(GL_QUADS);
    glVertex2f(-half_w * 1.1f, -L);
    glVertex2f( half_w * 1.1f, -L);
    glVertex2f( half_w * 1.1f, -L - 0.12f);
    glVertex2f(-half_w * 1.1f, -L - 0.12f);
    glEnd();

    glPopMatrix();
}

static void draw_wall_target()
{
    // Solid impact wall corresponding to g_theta_wall.
    // We place it at the approximate impact x-position of the ram head.
    float pivot_x = 0.0f;
    float pivot_y = 1.0f;

    // Approximate contact point using the ram length and impact angle.
    float x_center = pivot_x + g_L * sinf(g_theta_wall);

    float thickness = 0.05f;
    float top      = 0.4f;
    float bottom   = -0.6f;

    glColor3f(0.6f, 0.1f, 0.1f);
    glBegin(GL_QUADS);
    glVertex2f(x_center - 0.5f * thickness, top);
    glVertex2f(x_center + 0.5f * thickness, top);
    glVertex2f(x_center + 0.5f * thickness, bottom);
    glVertex2f(x_center - 0.5f * thickness, bottom);
    glEnd();
}

static void draw_torque_indicator()
{
    if (g_tau_ext == 0.0f) return;

    float dir = (g_tau_ext > 0.0f) ? 1.0f : -1.0f;
    float mag = fabsf(g_tau_ext);

    float R = 0.25f;
    float cx = -0.6f;
    float cy = 0.7f;

    glColor3f(1.0f, 0.8f, 0.2f);
    glLineWidth(3.0f);

    glBegin(GL_LINE_STRIP);
    for (int i = 0; i <= 20; ++i) {
        float t = (float)i / 20.0f;
        float angle = (dir > 0.0f ? 1.0f : -1.0f) * t * 3.14159265f * 0.75f;
        float x = cx + R * cosf(angle);
        float y = cy + R * sinf(angle);
        glVertex2f(x, y);
    }
    glEnd();
}

static void display_func()
{
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    draw_support();
    draw_wall_target();
    draw_ram(g_theta_host);
    draw_torque_indicator();

    glutSwapBuffers();
}

// -------------- GLUT callbacks --------------

static void reshape_func(int w, int h)
{
    g_win_w = w;
    g_win_h = h;

    glViewport(0, 0, w, h);

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    float aspect = (float)w / (float)h;
    float view_h = 2.2f;
    float view_w = view_h * aspect;
    glOrtho(-view_w * 0.5f, view_w * 0.5f,
            -view_h * 0.5f, view_h * 0.5f,
            -1.0f, 1.0f);
}

static void keyboard_func(unsigned char key, int, int)
{
    if (key == 27 || key == 'q' || key == 'Q') {
        std::exit(0);
    }
}

static void update_mouse_torque(int x)
{
    float ndc_x = (2.0f * x / (float)g_win_w - 1.0f);
    g_tau_ext = ndc_x * 5.0f;
}

static void mouse_func(int button, int state, int x, int y)
{
    if (button == GLUT_LEFT_BUTTON) {
        if (state == GLUT_DOWN) {
            g_mouse_down = true;
            update_mouse_torque(x);
        } else {
            g_mouse_down = false;
            g_tau_ext = 0.0f;
        }
    }
}

static void motion_func(int x, int y)
{
    if (!g_mouse_down) return;
    update_mouse_torque(x);
}

static void idle_func()
{
    step_simulation();
    glutPostRedisplay();
}

// ---------------- main ----------------

int main(int argc, char **argv) {

    if (argc >= 2) g_L = (float)std::atof(argv[1]);
    if (argc >= 3) g_damp = (float)std::atof(argv[2]);
    if (argc >= 4) g_g = (float)std::atof(argv[3]);
    if (argc >= 5) g_impact_damp = (float)std::atof(argv[4]);
    if (argc >= 6) g_theta_wall = (float)std::atof(argv[5]);

    printf("CUDA Siege Ram Impact (CUDA + immediate-mode OpenGL)\n");
    printf("  L           = %f\n", g_L);
    printf("  c           = %f\n", g_damp);
    printf("  g           = %f\n", g_g);
    printf("  impact_damp = %f\n", g_impact_damp);
    printf("  theta_wall  = %f rad\n", g_theta_wall);

    printf("Controls:\n");
    printf("  Left mouse drag: apply torque (drive the swing)\n");
    printf("  Release mouse:   free swing (damped + wall impacts)\n");
    printf("  Q / ESC:         quit\n");

    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("CUDA Siege Ram Impact (Immediate GL, CC 1.1)");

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

