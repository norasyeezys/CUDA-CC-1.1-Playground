// cuda_heightfield_gl.cu
//
// Animated 3D heightfield computed in CUDA and rendered with
// immediate-mode OpenGL (GLUT). CC 1.1 / CUDA 4.x friendly.
//
// Heightfield: damped radial wave z(x,y,t) on a grid.
//
// Build (two-step, like your PD program):
//   nvcc -arch=sm_11 -c cuda_heightfield_gl.cu -o cuda_heightfield_gl.o
//   g++ cuda_heightfield_gl.o -o cuda_heightfield_gl \
//       -L/usr/local/cuda/lib64 -lcudart \
//       -lGL -lGLU -lglut
//
// (Adjust CUDA lib path if needed, e.g. /usr/local/cuda-4.2/lib64)
//
// Run:
//   LIBGL_ALWAYS_INDIRECT=0 ./cuda_heightfield_gl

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

// Globals
static float *h_height = 0;   // host heightfield (size NX*NY)
static float *d_height = 0;   // device heightfield
static float  g_time   = 0.0f;

// Camera / interaction
static int   g_win_w = 800;
static int   g_win_h = 600;
static float g_rot_x = 40.0f;
static float g_rot_y = -45.0f;
static float g_dist  = 3.0f;
static int   g_last_mouse_x = 0;
static int   g_last_mouse_y = 0;
static bool  g_mouse_down = false;

#define CUDA_SAFE_CALL(call)                                             \
    do {                                                                 \
        cudaError_t err = call;                                          \
        if (err != cudaSuccess) {                                        \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n",             \
                    (int)err, cudaGetErrorString(err), __FILE__, __LINE__); \
            std::exit(EXIT_FAILURE);                                     \
        }                                                                \
    } while (0)


// ---------------------------------------------------------
// CUDA kernel: compute damped radial wave heightfield
// ---------------------------------------------------------

__global__ void height_kernel(float *h, int nx, int ny, float t)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x; // x index
    int j = blockIdx.y * blockDim.y + threadIdx.y; // y index

    if (i >= nx || j >= ny) return;

    // Map grid to world coords in [-1.5, 1.5]
    float x = -1.5f + 3.0f * (float)i / (float)(nx - 1);
    float y = -1.5f + 3.0f * (float)j / (float)(ny - 1);

    float r = sqrtf(x * x + y * y);

    // Damped radial wave
    // z = A * sin(k*r - w*t) * exp(-d*r)
    const float A = 0.4f;   // amplitude
    const float k = 4.0f;   // spatial frequency
    const float w = 2.0f;   // temporal frequency
    const float d = 0.6f;   // damping

    float z = A * sinf(k * r - w * t) * expf(-d * r);

    h[j * nx + i] = z;
}


// ---------------------------------------------------------
// CUDA side: init + update
// ---------------------------------------------------------

static void update_heightfield()
{
    dim3 block(16, 16, 1);
    dim3 grid((NX + block.x - 1) / block.x,
              (NY + block.y - 1) / block.y,
              1);

    height_kernel<<<grid, block>>>(d_height, NX, NY, g_time);
    CUDA_SAFE_CALL(cudaGetLastError());
    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    CUDA_SAFE_CALL(cudaMemcpy(h_height,
                              d_height,
                              NX * NY * sizeof(float),
                              cudaMemcpyDeviceToHost));
}

static void init_cuda()
{
    CUDA_SAFE_CALL(cudaSetDevice(0));

    h_height = (float*)std::malloc(NX * NY * sizeof(float));
    if (!h_height) {
        fprintf(stderr, "Host alloc failed\n");
        std::exit(EXIT_FAILURE);
    }

    CUDA_SAFE_CALL(cudaMalloc((void**)&d_height,
                              NX * NY * sizeof(float)));

    update_heightfield();
}


// ---------------------------------------------------------
// OpenGL rendering
// ---------------------------------------------------------

static void setup_projection()
{
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();

    float aspect = (g_win_h > 0) ? (float)g_win_w / (float)g_win_h : 1.0f;
    gluPerspective(60.0, aspect, 0.1, 20.0);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
}

static void display_func()
{
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glLoadIdentity();
    glTranslatef(0.0f, 0.0f, -g_dist);
    glRotatef(g_rot_x, 1.0f, 0.0f, 0.0f);
    glRotatef(g_rot_y, 0.0f, 1.0f, 0.0f);

    glEnable(GL_DEPTH_TEST);
    glShadeModel(GL_SMOOTH);

    // Simple directional light-ish coloring using height as color
    for (int j = 0; j < NY - 1; ++j) {
        glBegin(GL_TRIANGLE_STRIP);
        for (int i = 0; i < NX; ++i) {
            float fx0 = -1.5f + 3.0f * (float)i / (float)(NX - 1);
            float fy0 = -1.5f + 3.0f * (float)j / (float)(NY - 1);
            float fy1 = -1.5f + 3.0f * (float)(j + 1) / (float)(NY - 1);

            float z0 = h_height[j * NX + i];
            float z1 = h_height[(j + 1) * NX + i];

            // Color based on height (mapped to [0,1])
            float c0 = 0.5f + 0.7f * z0;
            float c1 = 0.5f + 0.7f * z1;
            if (c0 < 0.0f) c0 = 0.0f; if (c0 > 1.0f) c0 = 1.0f;
            if (c1 < 0.0f) c1 = 0.0f; if (c1 > 1.0f) c1 = 1.0f;

            glColor3f(0.2f, c0, 0.2f);
            glVertex3f(fx0, z0, fy0);

            glColor3f(0.2f, c1, 0.2f);
            glVertex3f(fx0, z1, fy1);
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
        if (h_height) {
            std::free(h_height);
            h_height = 0;
        }
        if (d_height) {
            CUDA_SAFE_CALL(cudaFree(d_height));
            d_height = 0;
        }
        cudaDeviceReset();
        std::exit(0);
    }

    if (key == 'w') g_dist -= 0.1f;
    if (key == 's') g_dist += 0.1f;
}

static void mouse_func(int button, int state, int x, int y)
{
    if (button == GLUT_LEFT_BUTTON) {
        if (state == GLUT_DOWN) {
            g_mouse_down = true;
            g_last_mouse_x = x;
            g_last_mouse_y = y;
        } else {
            g_mouse_down = false;
        }
    }
}

static void motion_func(int x, int y)
{
    if (!g_mouse_down) return;

    int dx = x - g_last_mouse_x;
    int dy = y - g_last_mouse_y;

    g_rot_y += (float)dx * 0.5f;
    g_rot_x += (float)dy * 0.5f;

    g_last_mouse_x = x;
    g_last_mouse_y = y;
}

static void idle_func()
{
    // Advance time and recompute heightfield
    g_time += 0.03f;
    update_heightfield();

    glutPostRedisplay();
}


// ---------------------------------------------------------
// Main
// ---------------------------------------------------------

int main(int argc, char **argv)
{
    printf("CUDA + OpenGL Heightfield Wave\n");
    printf("Grid: %dx%d\n", NX, NY);
    printf("Controls:\n");
    printf("  Mouse drag: rotate view\n");
    printf("  W/S: zoom in/out\n");
    printf("  Q / ESC: quit\n");

    // Init GLUT + window
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("CUDA Heightfield Wave (Immediate GL, CC 1.1)");

    glClearColor(0.05f, 0.05f, 0.08f, 1.0f);
    setup_projection();

    // Init CUDA + heightfield
    init_cuda();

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


