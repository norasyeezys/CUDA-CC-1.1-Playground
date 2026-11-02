// cuda_ode_fieldengine_rk2_gl.cu
//
// CUDA + OpenGL vector-field engine (phase portrait) with RK2 trajectory.
// 5 real ODE modes, live-tunable params, arrow keys change dt.
//
// Modes (press 1–5):
// 1. PD joint + gravity (θ, ω)
// 2. Mass–spring–damper (x, v)
// 3. Van der Pol oscillator (x, y)
// 4. Duffing oscillator (x, v)
// 5. Lotka–Volterra predator–prey (x, y)
//
// Build:
//   nvcc -arch=sm_11 -c cuda_ode_fieldengine_rk2_gl.cu -o cuda_ode_fieldengine_rk2_gl.o
//   g++ cuda_ode_fieldengine_rk2_gl.o -o cuda_ode_fieldengine_rk2_gl \
//       -L/usr/local/cuda/lib64 -lcudart -lGL -lGLU -lglut
//
// Keys:
//   1..5 : switch ODE modes
//   Q/A  : p0 +/-
//   W/S  : p1 +/-
//   E/D  : p2 +/-
//   Z/C  : p3 +/-
//   I/K  : x0 +/-
//   O/L  : y0 +/-
//   Arrow keys: dt change (step size)
//     Left  : dt *= 0.9
//     Right : dt *= 1.1
//     Up    : dt *= 0.5
//     Down  : dt *= 2.0
//   R    : recompute
//   ESC  : quit

#include <cstdio>
#include <cstdlib>
#include <cmath>

#include <GL/gl.h>
#include <GL/glu.h>
#include <GL/glut.h>

#include <cuda_runtime.h>

// ----------------------------
// Grid + trajectory resolution
// ----------------------------
#define NX 40
#define NY 40
#define TRAJ_MAX 4096

// ----------------------------
// Parameter struct (host + device constant)
// ----------------------------
struct FieldParams {
    int   mode;        // 0..4
    int   traj_steps;  // computed on host from T and dt, clamped to [2, TRAJ_MAX]
    float dt;          // integrator step size
    float T;           // total simulated time horizon (seconds)

    float x0;          // initial x
    float y0;          // initial y

    // ODE parameters (meaning depends on mode)
    float p0, p1, p2, p3;

    // Plot domain mapping:
    // physical domain is [xc-xspan, xc+xspan] × [yc-yspan, yc+yspan]
    float xc, xspan;
    float yc, yspan;
};

static FieldParams hP;
__constant__ FieldParams dP;

// ----------------------------
// CUDA buffers
// ----------------------------
static float4 *d_arrows = 0;
static float4 *h_arrows = 0;

static float2 *d_traj = 0;
static float2 *h_traj = 0;

static int g_win_w = 900;
static int g_win_h = 700;

// ----------------------------
// CUDA error macro
// ----------------------------
#define CUDA_SAFE_CALL(call)                                             \
    do {                                                                 \
        cudaError_t err = (call);                                        \
        if (err != cudaSuccess) {                                        \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n",             \
                    (int)err, cudaGetErrorString(err), __FILE__, __LINE__); \
            std::exit(EXIT_FAILURE);                                     \
        }                                                                \
    } while (0)

// ----------------------------
// Helpers: mapping physical -> NDC
// ----------------------------
__device__ __forceinline__ float map_x(float x) { return (x - dP.xc) / dP.xspan; }
__device__ __forceinline__ float map_y(float y) { return (y - dP.yc) / dP.yspan; }

// ----------------------------
// RHS dispatcher: dx/dt, dy/dt for each mode
// ----------------------------
//
// Mode 0: PD joint + gravity
//   x=theta, y=omega
//   dx = omega
//   dy = -Kp*theta - Kd*omega - G*sin(theta)
//   p0=Kp, p1=Kd, p2=G
//
// Mode 1: Mass-spring-damper
//   x=position, y=velocity
//   dx = v
//   dy = -k*x - c*v
//   p0=k, p1=c
//
// Mode 2: Van der Pol
//   xdot = y
//   ydot = mu*(1-x^2)*y - x
//   p0=mu
//
// Mode 3: Duffing (autonomous)
//   xdot = y
//   ydot = -delta*y - alpha*x - beta*x^3
//   p0=delta, p1=alpha, p2=beta
//
// Mode 4: Lotka-Volterra (predator-prey)
//   xdot = a*x - b*x*y
//   ydot = -c*y + d*x*y
//   p0=a, p1=b, p2=c, p3=d
//
__device__ void rhs(float t, float x, float y, float &dx, float &dy)
{
    (void)t;

    switch (dP.mode) {
    case 0: {
        float Kp = dP.p0;
        float Kd = dP.p1;
        float G  = dP.p2;
        dx = y;
        dy = -Kp * x - Kd * y - G * sinf(x);
    } break;

    case 1: {
        float k = dP.p0;
        float c = dP.p1;
        dx = y;
        dy = -k * x - c * y;
    } break;

    case 2: {
        float mu = dP.p0;
        dx = y;
        dy = mu * (1.0f - x*x) * y - x;
    } break;

    case 3: {
        float delta = dP.p0;
        float alpha = dP.p1;
        float beta  = dP.p2;
        dx = y;
        dy = -delta * y - alpha * x - beta * x*x*x;
    } break;

    case 4: {
        float a = dP.p0;
        float b = dP.p1;
        float c = dP.p2;
        float d = dP.p3;
        dx = a * x - b * x * y;
        dy = -c * y + d * x * y;
    } break;

    default:
        dx = 0.0f; dy = 0.0f;
        break;
    }
}

// ----------------------------
// Vector field kernel: arrows on grid
// Stores arrow endpoints in NDC in float4 (x0,y0,x1,y1)
// ----------------------------
__global__ void vector_field_kernel(float4 *arrows)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= NX || iy >= NY) return;

    float xmin = dP.xc - dP.xspan;
    float xmax = dP.xc + dP.xspan;
    float ymin = dP.yc - dP.yspan;
    float ymax = dP.yc + dP.yspan;

    float x = xmin + (xmax - xmin) * (float)ix / (float)(NX - 1);
    float y = ymin + (ymax - ymin) * (float)iy / (float)(NY - 1);

    float dx, dy;
    rhs(0.0f, x, y, dx, dy);

    float mag = sqrtf(dx*dx + dy*dy);

    // Direction normalized (avoid NaN)
    float ux = 0.0f, uy = 0.0f;
    if (mag > 1e-8f) {
        ux = dx / mag;
        uy = dy / mag;
    }

    // Magnitude -> arrow length (saturating), so strong regions look strong
    float m = mag / (mag + 1.0f);        // in [0,1)
    float base = 0.018f;                 // minimum arrow length in NDC
    float extra = 0.055f;                // additional length
    float L = base + extra * m;

    float x0 = map_x(x);
    float y0 = map_y(y);
    float x1 = x0 + L * ux;
    float y1 = y0 + L * uy;

    int idx = iy * NX + ix;
    arrows[idx] = make_float4(x0, y0, x1, y1);
}

// ----------------------------
// Trajectory kernel: RK2 (midpoint) integration in phase space
// Writes first dP.traj_steps points in NDC
// ----------------------------
__global__ void rk2_traj_kernel(float2 *traj)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    float dt = dP.dt;
    int   N  = dP.traj_steps;

    float x = dP.x0;
    float y = dP.y0;
    float t = 0.0f;

    for (int i = 0; i < N; ++i) {
        float xn = map_x(x);
        float yn = map_y(y);

        // clamp for display
        if (xn < -1.0f) xn = -1.0f;
        if (xn >  1.0f) xn =  1.0f;
        if (yn < -1.0f) yn = -1.0f;
        if (yn >  1.0f) yn =  1.0f;

        traj[i] = make_float2(xn, yn);

        float k1x, k1y;
        rhs(t, x, y, k1x, k1y);

        float mx = x + 0.5f * dt * k1x;
        float my = y + 0.5f * dt * k1y;

        float k2x, k2y;
        rhs(t + 0.5f * dt, mx, my, k2x, k2y);

        x += dt * k2x;
        y += dt * k2y;
        t += dt;
    }
}

// ----------------------------
// Host: mode defaults + param increments
// ----------------------------
static const char* mode_name(int m)
{
    switch (m) {
    case 0: return "PD joint + gravity (theta, omega)";
    case 1: return "Mass-spring-damper (x, v)";
    case 2: return "Van der Pol oscillator (x, y)";
    case 3: return "Duffing oscillator (x, v)";
    case 4: return "Lotka-Volterra (prey, predator)";
    default: return "Unknown";
    }
}

static void set_mode_defaults(int m)
{
    hP.mode = m;

    // Reasonable per-mode plot windows + starting points + params.
    // (You tune live; these are just stable launch points.)

    if (m == 0) {
        // theta in [-pi, pi], omega in [-10, 10]
        hP.xc = 0.0f; hP.xspan = 3.14159265f;
        hP.yc = 0.0f; hP.yspan = 10.0f;

        hP.p0 = 20.0f;   // Kp
        hP.p1 = 4.0f;    // Kd
        hP.p2 = 9.81f;   // G
        hP.p3 = 0.0f;

        hP.x0 = 0.6f;    // theta0
        hP.y0 = 0.0f;    // omega0

        hP.T  = 8.0f;
        hP.dt = 0.01f;
    }
    else if (m == 1) {
        // x in [-2,2], v in [-6,6]
        hP.xc = 0.0f; hP.xspan = 2.0f;
        hP.yc = 0.0f; hP.yspan = 6.0f;

        hP.p0 = 20.0f;   // k
        hP.p1 = 2.0f;    // c
        hP.p2 = 0.0f;
        hP.p3 = 0.0f;

        hP.x0 = 1.5f;
        hP.y0 = 0.0f;

        hP.T  = 6.0f;
        hP.dt = 0.01f;
    }
    else if (m == 2) {
        // Van der Pol: typical window [-3,3]
        hP.xc = 0.0f; hP.xspan = 3.0f;
        hP.yc = 0.0f; hP.yspan = 3.0f;

        hP.p0 = 2.0f;    // mu
        hP.p1 = 0.0f;
        hP.p2 = 0.0f;
        hP.p3 = 0.0f;

        hP.x0 = 2.0f;
        hP.y0 = 0.0f;

        hP.T  = 20.0f;
        hP.dt = 0.01f;
    }
    else if (m == 3) {
        // Duffing: window [-2,2] × [-3,3]
        hP.xc = 0.0f; hP.xspan = 2.0f;
        hP.yc = 0.0f; hP.yspan = 3.0f;

        hP.p0 = 0.3f;    // delta
        hP.p1 = -1.0f;   // alpha (negative gives double-well)
        hP.p2 = 1.0f;    // beta
        hP.p3 = 0.0f;

        hP.x0 = 0.2f;
        hP.y0 = 0.0f;

        hP.T  = 20.0f;
        hP.dt = 0.01f;
    }
    else if (m == 4) {
        // Lotka-Volterra: positive domain [0,6] × [0,6]
        hP.xc = 3.0f; hP.xspan = 3.0f;   // center 3, span 3 -> [0,6]
        hP.yc = 3.0f; hP.yspan = 3.0f;

        hP.p0 = 1.0f;   // a
        hP.p1 = 0.5f;   // b
        hP.p2 = 1.0f;   // c
        hP.p3 = 0.5f;   // d

        hP.x0 = 2.0f;
        hP.y0 = 1.0f;

        hP.T  = 30.0f;
        hP.dt = 0.02f;
    }

    printf("\nMode %d: %s\n", hP.mode, mode_name(hP.mode));
}

static void param_steps_for_mode(int mode, float &dp0, float &dp1, float &dp2, float &dp3)
{
    // Tuned so key taps feel sane per system.
    switch (mode) {
    case 0: // PD + gravity
        dp0 = 1.0f;  dp1 = 0.2f; dp2 = 0.5f; dp3 = 0.0f;
        break;
    case 1: // MSD
        dp0 = 1.0f;  dp1 = 0.2f; dp2 = 0.0f; dp3 = 0.0f;
        break;
    case 2: // VdP
        dp0 = 0.2f;  dp1 = 0.0f; dp2 = 0.0f; dp3 = 0.0f;
        break;
    case 3: // Duffing
        dp0 = 0.05f; dp1 = 0.1f; dp2 = 0.1f; dp3 = 0.0f;
        break;
    case 4: // Lotka-Volterra
        dp0 = 0.1f;  dp1 = 0.05f; dp2 = 0.1f; dp3 = 0.05f;
        break;
    default:
        dp0 = dp1 = dp2 = dp3 = 0.1f;
        break;
    }
}

// ----------------------------
// Host: dt clamp + traj steps compute
// ----------------------------
static void clamp_dt_and_steps()
{
    // Guarantee we can cover the full T with <= TRAJ_MAX points:
    float dt_min = hP.T / (float)(TRAJ_MAX - 1);
    if (hP.dt < dt_min) hP.dt = dt_min;

    // Avoid dt <= 0
    if (hP.dt < 1e-6f) hP.dt = 1e-6f;

    int steps = (int)(hP.T / hP.dt) + 1;
    if (steps < 2) steps = 2;
    if (steps > TRAJ_MAX) steps = TRAJ_MAX;
    hP.traj_steps = steps;
}

// ----------------------------
// Host: upload params + run kernels + copy back
// ----------------------------
static void upload_params()
{
    clamp_dt_and_steps();
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(dP, &hP, sizeof(FieldParams), 0, cudaMemcpyHostToDevice));
}

static void run_simulation()
{
    if (!d_arrows) CUDA_SAFE_CALL(cudaMalloc((void**)&d_arrows, NX * NY * sizeof(float4)));
    if (!d_traj)   CUDA_SAFE_CALL(cudaMalloc((void**)&d_traj,   TRAJ_MAX * sizeof(float2)));

    if (!h_arrows) {
        h_arrows = (float4*)std::malloc(NX * NY * sizeof(float4));
        if (!h_arrows) { fprintf(stderr, "Host alloc failed (arrows)\n"); std::exit(1); }
    }
    if (!h_traj) {
        h_traj = (float2*)std::malloc(TRAJ_MAX * sizeof(float2));
        if (!h_traj) { fprintf(stderr, "Host alloc failed (traj)\n"); std::exit(1); }
    }

    upload_params();

    dim3 block(8, 8, 1);
    dim3 grid((NX + block.x - 1) / block.x, (NY + block.y - 1) / block.y, 1);
    vector_field_kernel<<<grid, block>>>(d_arrows);

    dim3 gridT(1,1,1), blockT(1,1,1);
    rk2_traj_kernel<<<gridT, blockT>>>(d_traj);

    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    CUDA_SAFE_CALL(cudaMemcpy(h_arrows, d_arrows, NX * NY * sizeof(float4), cudaMemcpyDeviceToHost));
    CUDA_SAFE_CALL(cudaMemcpy(h_traj,   d_traj,   TRAJ_MAX * sizeof(float2), cudaMemcpyDeviceToHost));

    printf("dt=%.6f, T=%.3f, traj_steps=%d | x0=%.4f y0=%.4f | p=[%.4f %.4f %.4f %.4f]\n",
           hP.dt, hP.T, hP.traj_steps, hP.x0, hP.y0, hP.p0, hP.p1, hP.p2, hP.p3);
}

// ----------------------------
// OpenGL drawing
// ----------------------------
static void draw_grid()
{
    glLineWidth(1.0f);
    glColor3f(0.18f, 0.18f, 0.18f);

    glBegin(GL_LINES);
    for (int i = -5; i <= 5; ++i) {
        float x = (float)i / 5.0f;
        glVertex2f(x, -1.0f);
        glVertex2f(x,  1.0f);
    }
    for (int j = -5; j <= 5; ++j) {
        float y = (float)j / 5.0f;
        glVertex2f(-1.0f, y);
        glVertex2f( 1.0f, y);
    }
    glEnd();
}

static void draw_axes()
{
    // Draw axes at x=0 and y=0 if those are inside the domain.
    float x0 = (0.0f - hP.xc) / hP.xspan;
    float y0 = (0.0f - hP.yc) / hP.yspan;

    glLineWidth(2.0f);
    glColor3f(0.65f, 0.65f, 0.65f);

    glBegin(GL_LINES);
    if (y0 >= -1.0f && y0 <= 1.0f) {
        glVertex2f(-1.0f, y0);
        glVertex2f( 1.0f, y0);
    }
    if (x0 >= -1.0f && x0 <= 1.0f) {
        glVertex2f(x0, -1.0f);
        glVertex2f(x0,  1.0f);
    }
    glEnd();
}

static void draw_vector_field()
{
    if (!h_arrows) return;

    glLineWidth(1.0f);
    glColor3f(0.35f, 0.75f, 1.0f);

    glBegin(GL_LINES);
    for (int i = 0; i < NX * NY; ++i) {
        float4 a = h_arrows[i];
        glVertex2f(a.x, a.y);
        glVertex2f(a.z, a.w);
    }
    glEnd();
}

static void draw_trajectory()
{
    if (!h_traj) return;

    glLineWidth(2.5f);
    glColor3f(1.0f, 0.25f, 0.25f);

    glBegin(GL_LINE_STRIP);
    for (int i = 0; i < hP.traj_steps; ++i) {
        glVertex2f(h_traj[i].x, h_traj[i].y);
    }
    glEnd();
}

static void display_func(void)
{
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    draw_grid();
    draw_axes();
    draw_vector_field();
    draw_trajectory();

    glutSwapBuffers();
}

static void reshape_func(int w, int h)
{
    g_win_w = w;
    g_win_h = h;

    glViewport(0, 0, w, h);

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0);
}

// ----------------------------
// Keyboard controls
// ----------------------------
static void keyboard_func(unsigned char key, int x, int y)
{
    (void)x; (void)y;

    float dp0, dp1, dp2, dp3;
    param_steps_for_mode(hP.mode, dp0, dp1, dp2, dp3);

    float dx0 = 0.05f * hP.xspan;
    float dy0 = 0.05f * hP.yspan;

    switch (key) {
    case 27: // ESC
        cudaDeviceReset();
        std::exit(0);
        break;

    case '1': set_mode_defaults(0); run_simulation(); break;
    case '2': set_mode_defaults(1); run_simulation(); break;
    case '3': set_mode_defaults(2); run_simulation(); break;
    case '4': set_mode_defaults(3); run_simulation(); break;
    case '5': set_mode_defaults(4); run_simulation(); break;

    // Params p0..p3
    case 'q': case 'Q': hP.p0 += dp0; run_simulation(); break;
    case 'a': case 'A': hP.p0 -= dp0; run_simulation(); break;

    case 'w': case 'W': hP.p1 += dp1; run_simulation(); break;
    case 's': case 'S': hP.p1 -= dp1; run_simulation(); break;

    case 'e': case 'E': hP.p2 += dp2; run_simulation(); break;
    case 'd': case 'D': hP.p2 -= dp2; run_simulation(); break;

    case 'z': case 'Z': hP.p3 += dp3; run_simulation(); break;
    case 'c': case 'C': hP.p3 -= dp3; run_simulation(); break;

    // Initial condition
    case 'i': case 'I': hP.x0 += dx0; run_simulation(); break;
    case 'k': case 'K': hP.x0 -= dx0; run_simulation(); break;

    case 'o': case 'O': hP.y0 += dy0; run_simulation(); break;
    case 'l': case 'L': hP.y0 -= dy0; run_simulation(); break;

    case 'r': case 'R':
        run_simulation();
        break;

    default:
        break;
    }

    glutPostRedisplay();
}

// Arrow keys for dt control
static void special_func(int key, int x, int y)
{
    (void)x; (void)y;

    // dt scaling (fine + coarse)
    if (key == GLUT_KEY_LEFT)  hP.dt *= 0.9f;
    if (key == GLUT_KEY_RIGHT) hP.dt *= 1.1f;
    if (key == GLUT_KEY_UP)    hP.dt *= 0.5f;
    if (key == GLUT_KEY_DOWN)  hP.dt *= 2.0f;

    run_simulation();
    glutPostRedisplay();
}

static void idle_func(void)
{
    glutPostRedisplay();
}

// ----------------------------
// Main
// ----------------------------
int main(int argc, char **argv)
{
    // Default mode 0
    hP.mode = 0;
    set_mode_defaults(hP.mode);

    if (argc >= 2) {
        int m = std::atoi(argv[1]);
        if (m >= 0 && m <= 4) set_mode_defaults(m);
    }

    printf("Field Engine RK2 | Mode %d: %s\n", hP.mode, mode_name(hP.mode));
    printf("Controls: 1..5 modes | Q/A W/S E/D Z/C params | I/K O/L init | arrows dt | R recompute | ESC exit\n");

    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("CUDA ODE Field Engine (RK2): Vector Field + Trajectory");

    CUDA_SAFE_CALL(cudaSetDevice(0));
    run_simulation();

    glutDisplayFunc(display_func);
    glutReshapeFunc(reshape_func);
    glutKeyboardFunc(keyboard_func);
    glutSpecialFunc(special_func);
    glutIdleFunc(idle_func);

    glutMainLoop();
    return 0;
}

