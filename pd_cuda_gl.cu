// pd_cuda_gl.cu

// Compile with
// nvcc -arch=sm_11 pd_cuda_gl.cu -o pd_cuda_gl.o
// g++ pd_cuda_gl.o -o pd_cuda_gl -L/usr/local/cuda/lib64 -lcudart -lGL -lGLU -lglut

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <GL/gl.h>
#include <GL/glu.h>
#include <GL/glut.h>
#include <cuda_runtime.h>

#define NUM_SAMPLES 2048

static float g_Kp = 10.0f;
static float g_Kd =  1.0f;
static float g_T  =  5.0f;   // seconds

static int g_window_width  = 800;
static int g_window_height = 600;

static float2 *h_points = 0;
#define CUDA_SAFE_CALL(call)                                             \
    do {                                                                 \
        cudaError_t err = call;                                          \
        if (err != cudaSuccess) {                                        \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n",             \
                    (int)err, cudaGetErrorString(err), __FILE__, __LINE__); \
            exit(EXIT_FAILURE);                                          \
        }                                                                \
    } while (0)

__global__ void compute_pd_curve(float2 *points,
                                 int     N,
                                 float   Kp,
                                 float   Kd,
                                 float   T){
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        float dt = T / (float)(N - 1);
        const float r = 1.0f;

        float y      = 0.0f;
        float e_prev = r - y;

        const float scale = 0.5f;

        for (int i = 0; i < N; ++i) {
            float e = r - y;
            float de = (i == 0) ? 0.0f : (e - e_prev) / dt;

            float u = Kp * e + Kd * de;
            float y_dot = u;
            y += y_dot * dt;

            e_prev = e;

            float x_ndc = -1.0f + 2.0f * (float)i / (float)(N - 1);
            float y_ndc = y * scale;

            points[i] = make_float2(x_ndc, y_ndc);
        }
    }
}

static void display_func(void){
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    glColor3f(0.2f, 1.0f, 0.2f);
    glLineWidth(2.0f);

    glBegin(GL_LINE_STRIP);
    for (int i = 0; i < NUM_SAMPLES; ++i) {
        glVertex2f(h_points[i].x, h_points[i].y);
    }
    glEnd();

    glutSwapBuffers();
}

static void reshape_func(int w, int h){
    g_window_width  = w;
    g_window_height = h;

    glViewport(0, 0, w, h);

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    gluOrtho2D(-1.0, 1.0, -1.0, 1.0);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
}

static void keyboard_func(unsigned char key, int x, int y){
    (void)x; (void)y;

    if (key == 27 || key == 'q' || key == 'Q') {
        if (h_points) {
            free(h_points);
            h_points = 0;
        }
        cudaDeviceReset();
        std::exit(0);
    }
}

static void idle_func(void){
    glutPostRedisplay();
}

static void init_simulation(void){
    h_points = (float2*)std::malloc(NUM_SAMPLES * sizeof(float2));
    if (!h_points) {
        fprintf(stderr, "Failed to allocate host buffer\n");
        std::exit(1);
    }

    float2 *d_points = 0;
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_points,
                              NUM_SAMPLES * sizeof(float2)));

    dim3 block(1, 1, 1);
    dim3 grid(1, 1, 1);

    compute_pd_curve<<<grid, block>>>(d_points,
                                      NUM_SAMPLES,
                                      g_Kp,
                                      g_Kd,
                                      g_T);
    CUDA_SAFE_CALL(cudaGetLastError());
    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    CUDA_SAFE_CALL(cudaMemcpy(h_points,
                              d_points,
                              NUM_SAMPLES * sizeof(float2),
                              cudaMemcpyDeviceToHost));

    CUDA_SAFE_CALL(cudaFree(d_points));
}

int main(int argc, char **argv){
    if (argc >= 2) g_Kp = (float)std::atof(argv[1]);
    if (argc >= 3) g_Kd = (float)std::atof(argv[2]);
    if (argc >= 4) g_T  = (float)std::atof(argv[3]);

    printf("PD simulation parameters:\n");
    printf("  Kp = %f\n", g_Kp);
    printf("  Kd = %f\n", g_Kd);
    printf("  T  = %f seconds\n", g_T);
    printf("  Samples = %d\n", NUM_SAMPLES);

    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH);
    glutInitWindowSize(g_window_width, g_window_height);
    glutCreateWindow("CUDA PD Controller Response (Immediate GL, CC 1.1)");

    glClearColor(0.05f, 0.05f, 0.08f, 1.0f);

    CUDA_SAFE_CALL(cudaSetDevice(0));

    init_simulation();

    glutDisplayFunc(display_func);
    glutReshapeFunc(reshape_func);
    glutKeyboardFunc(keyboard_func);
    glutIdleFunc(idle_func);

    glutMainLoop();

    return 0;
}

