// msd_interactive_cuda_gl.cu
//
// Interactive mass–spring–damper system driven by mouse force,
// simulated in CUDA and rendered with immediate-mode OpenGL (GLUT).
//
// Equation: m x'' + c x' + k x = F_ext
// State:    x = position, v = velocity
//
// Integration (per small timestep dt)
//   a = (F_ext - c*v - k*x)/m
//   v += a*dt
//   x += v*dt
//
// CUDA side keeps x,v in device globals, host pulls x back each frame.
// Mouse left-drag sets F_ext; releasing sets F_ext = 0.
//
// Build (two-step):
//   nvcc -arch=sm_11 -c msd_interactive_cuda_gl.cu -o msd_interactive_cuda_gl.o
//   g++ msd_interactive_cuda_gl.o -o msd_interactive_cuda_gl \
//       -L/usr/local/cuda/lib64 -lcudart \
//       -lGL -lGLU -lglut
//
// Run:
//   LIBGL_ALWAYS_INDIRECT=0 ./msd_interactive_cuda_gl
//   LIBGL_ALWAYS_INDIRECT=0 ./msd_interactive_cuda_gl  1 0.5 10
//     args: m c k

#include <cstdio>
#include <cstdlib>
#include <cmath>

#include <GL/gl.h>
#include <GL/glu.h>
#include <GL/glut.h>

#include <cuda_runtime.h>

// Mass–spring–damper parameters (host)
static float g_m = 1.0f;    // mass
static float g_c = 0.5f;    // damping
static float g_k = 10.0f;   // stiffness

// External force from mouse (host)
static float g_F_ext = 0.0f;

// Simulation timestep and steps per frame
static const float g_dt          = 0.001f;
static const int   g_steps_frame = 8;

// Window
static int g_win_w = 800;
static int g_win_h = 600;

// Host copy of position
static float g_x_host = 0.0f;

// Mouse state
static bool  g_mouse_down = false;

// CUDA device globals for state
__device__ float d_x = 0.0f;
__device__ float d_v = 0.0f;

// -------------------------------------------------------------------------------------------------
// CUDA helpers
// -------------------------------------------------------------------------------------------------

#define CUDA_SAFE_CALL(call)                                             \
    do {                                                                 \
        cudaError_t err = call;                                          \
        if (err != cudaSuccess) {                                        \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n",             \
                    (int)err, cudaGetErrorString(err), __FILE__, __LINE__); \
            std::exit(EXIT_FAILURE);                                     \
        }                                                                \
    } while (0)

// One integration step on device globals d_x, d_v
__global__ void msd_step_kernel(float m, float c, float k, float F_ext, float dt)
{
    if (blockIdx.x || threadIdx.x) return;

    float x = d_x;
    float v = d_v;

    float a = (F_ext - c * v - k * x) / m;

    v += a * dt;
    x += v * dt;

    d_x = x;
    d_v = v;
}

static void init_cuda_state()
{
    CUDA_SAFE_CALL(cudaSetDevice(0));
    float x0 = 0.0f;
    float v0 = 0.0f;
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_x, &x0, sizeof(float)));
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(d_v, &v0, sizeof(float)));
}

// Advance simulation a few small steps per frame
static void step_simulation()
{
    for (int i = 0; i < g_steps_frame; ++i) {
        msd_step_kernel<<<1,1>>>(g_m, g_c, g_k, g_F_ext, g_dt);
        CUDA_SAFE_CALL(cudaGetLastError());
    }
    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    CUDA_SAFE_CALL(cudaMemcpyFromSymbol(&g_x_host, d_x, sizeof(float)));
}

// -------------------------------------------------------------------------------------------------
// OpenGL drawing
// -------------------------------------------------------------------------------------------------

static void draw_axes()
{
    glLineWidth(1.0f);
    glColor3f(0.4f, 0.4f, 0.4f);

    glBegin(GL_LINES);
    // center baseline
    glVertex2f(-1.0f, 0.0f);
    glVertex2f( 1.0f, 0.0f);
    glEnd();
}

// Simple zig-zag spring between wall_x and mass_x
static void draw_spring(float wall_x, float mass_x)
{
    const int   num_coils = 10;
    const float r         = 0.03f;

    // Effective spring length (space between wall and mass minus block width)
    float length = mass_x - wall_x - 0.1f; // 0.1f leaves a gap for mass
    if (length < 0.1f) length = 0.1f;

    float start_x = wall_x + 0.02f;
    float end_x   = wall_x + length;

    glColor3f(0.7f, 0.7f, 0.7f);
    glLineWidth(2.0f);

    glBegin(GL_LINE_STRIP);
    glVertex2f(start_x, 0.0f);

    for (int i = 0; i <= num_coils; ++i) {
        float t = (float)i / (float)num_coils;
        float x = start_x + t * (end_x - start_x);
        float y = (i % 2 == 0) ? r : -r;
        glVertex2f(x, y);
    }

    glVertex2f(end_x, 0.0f);
    glEnd();
}

// Draw mass as a square at (mass_x, 0)
static void draw_mass(float mass_x)
{
    float half_w = 0.06f;
    float half_h = 0.06f;

    glColor3f(0.2f, 1.0f, 0.2f);

    glBegin(GL_QUADS);
    glVertex2f(mass_x - half_w, -half_h);
    glVertex2f(mass_x + half_w, -half_h);
    glVertex2f(mass_x + half_w,  half_h);
    glVertex2f(mass_x - half_w,  half_h);
    glEnd();
}

// Draw wall at fixed position
static void draw_wall(float wall_x)
{
    glColor3f(0.8f, 0.2f, 0.2f);
    glBegin(GL_QUADS);
    glVertex2f(wall_x - 0.02f, -0.4f);
    glVertex2f(wall_x + 0.02f, -0.4f);
    glVertex2f(wall_x + 0.02f,  0.4f);
    glVertex2f(wall_x - 0.02f,  0.4f);
    glEnd();
}

// Draw force arrow from mass
static void draw_force_arrow(float mass_x, float F)
{
    if (F == 0.0f) return;

    float dir = (F > 0.0f) ? 1.0f : -1.0f;
    float mag = fabsf(F);

    // Scale magnitude for display
    float L = 0.1f + 0.15f * (mag / (mag + 5.0f)); // saturating length

    float x0 = mass_x;
    float x1 = mass_x + dir * L;

    glLineWidth(3.0f);
    glColor3f(1.0f, 0.8f, 0.2f);

    glBegin(GL_LINES);
    glVertex2f(x0, 0.0f);
    glVertex2f(x1, 0.0f);
    glEnd();

    // Arrow head
    float ah = 0.03f;
    glBegin(GL_TRIANGLES);
    glVertex2f(x1, 0.0f);
    glVertex2f(x1 - dir * 0.04f,  ah);
    glVertex2f(x1 - dir * 0.04f, -ah);
    glEnd();
}

static void display_func()
{
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    glDisable(GL_DEPTH_TEST);

    draw_axes();

    // wall fixed on the left
    float wall_x = -0.9f;

    // map x_host (physical-ish) to screen
    float x_clamped = g_x_host;
    if (x_clamped < -1.0f) x_clamped = -1.0f;
    if (x_clamped >  1.0f) x_clamped =  1.0f;
    float mass_x = -0.3f + 0.5f * x_clamped;  // shift to center-ish

    draw_wall(wall_x);
    draw_spring(wall_x, mass_x);
    draw_mass(mass_x);
    draw_force_arrow(mass_x, g_F_ext);

    glutSwapBuffers();
}

// -------------------------------------------------------------------------------------------------
// GLUT callbacks
// -------------------------------------------------------------------------------------------------

static void reshape_func(int w, int h)
{
    g_win_w = w;
    g_win_h = h;

    glViewport(0, 0, w, h);

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    gluOrtho2D(-1.0, 1.0, -1.0, 1.0);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
}

static void keyboard_func(unsigned char key, int x, int y)
{
    (void)x;
    (void)y;

    if (key == 27 || key == 'q' || key == 'Q') {
        cudaDeviceReset();
        std::exit(0);
    }
}

// Map mouse x position to external force
static void update_mouse_force(int mx)
{
    // mouse x in [0, w] -> ndc [-1,1]
    float ndc_x = 2.0f * (float)mx / (float)g_win_w - 1.0f;

    // Gain from mouse to force
    const float F_gain = 15.0f;
    g_F_ext = F_gain * ndc_x;
}

static void mouse_func(int button, int state, int x, int y)
{
    (void)y;

    if (button == GLUT_LEFT_BUTTON) {
        if (state == GLUT_DOWN) {
            g_mouse_down = true;
            update_mouse_force(x);
        } else {
            g_mouse_down = false;
            g_F_ext = 0.0f;
        }
    }
}

static void motion_func(int x, int y)
{
    (void)y;
    if (!g_mouse_down) return;
    update_mouse_force(x);
}

static void idle_func()
{
    step_simulation();
    glutPostRedisplay();
}

// -------------------------------------------------------------------------------------------------
// Main
// -------------------------------------------------------------------------------------------------

int main(int argc, char **argv)
{
    if (argc >= 2) g_m = (float)std::atof(argv[1]);
    if (argc >= 3) g_c = (float)std::atof(argv[2]);
    if (argc >= 4) g_k = (float)std::atof(argv[3]);

    printf("Interactive Mass-Spring-Damper (CUDA + OpenGL)\n");
    printf("  m = %f\n", g_m);
    printf("  c = %f\n", g_c);
    printf("  k = %f\n", g_k);
    printf("Controls:\n");
    printf("  Left mouse drag: apply force\n");
    printf("  Release mouse:   free oscillation\n");
    printf("  Q / ESC:         quit\n");

    // Init GLUT
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("CUDA Interactive MSD (Immediate GL, CC 1.1)");

    glClearColor(0.05f, 0.05f, 0.08f, 1.0f);

    // Init CUDA state
    init_cuda_state();

    // Callbacks
    glutDisplayFunc(display_func);
    glutReshapeFunc(reshape_func);
    glutKeyboardFunc(keyboard_func);
    glutMouseFunc(mouse_func);
    glutMotionFunc(motion_func);
    glutIdleFunc(idle_func);

    glutMainLoop();
    return 0;
}

