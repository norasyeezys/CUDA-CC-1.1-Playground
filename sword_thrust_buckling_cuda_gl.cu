// sword_thrust_buckling_cuda_gl.cu
//
// Sword thrust simulator with buckling / bending visualization.
// CUDA CC 1.1 backend + immediate-mode OpenGL frontend.
//
// Differences vs sword_thrust_cuda_gl.cu:
//   - Sword thickness is ALWAYS 2 * tip_radius (derived, not independent).
//   - Buckling added via Euler critical load P_cr = pi^2 * E * I / (K * L)^2.
//   - When F > P_cr, sword "buckles" and is drawn with a sinusoidal lateral
//     deflection. Buckling ratio F/P_cr drives failure more than pure compression.
//
// Usage:
//   ./sword_thrust_buckling_cuda_gl 1.2
//     -> sword length = 1.2 m
//
// Controls:
//   Space      : start / stop force ramp
//   r          : reset simulation
//   1..4       : select sword material   (Wood / Aluminum / Titanium / Steel)
//   Shift+1..4 : select target material  (Flesh / Bone / Wood / Shield metal)
//   Arrow Up   : increase target thickness
//   Arrow Down : decrease target thickness
//   Arrow Right: increase tip radius (and thus sword thickness)
//   Arrow Left : decrease tip radius (and thus sword thickness)
//   q or ESC   : quit
//
//   (Brackets / - = are removed here; tip radius + thickness are tied.)

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <GL/gl.h>
#include <GL/glu.h>
#include <GL/glut.h>
#include <cuda_runtime.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ---------------- Configuration ----------------

#define N_SWORD_SEGMENTS 64

// Time step for host-side integration / force ramp
static const float k_dt = 0.001f;

// ---------------- Material models ----------------

enum SwordMaterial {
    SWORD_WOOD = 0,
    SWORD_ALUMINUM,
    SWORD_TITANIUM,
    SWORD_STEEL,
    NUM_SWORD_MATERIALS
};

enum TargetMaterial {
    TARGET_FLESH = 0,
    TARGET_BONE,
    TARGET_WOOD,
    TARGET_SHIELD_METAL,
    NUM_TARGET_MATERIALS
};

struct MaterialProps {
    const char* name;
    float E;        // Young's modulus [Pa]
    float sigma_y;  // Yield strength [Pa]
    float sigma_u;  // Ultimate strength [Pa]
    float density;  // Density [kg/m^3]
};

// Sword materials (rough, order-of-magnitude values)
static MaterialProps g_sword_materials[NUM_SWORD_MATERIALS] = {
    // name       E           sigma_y      sigma_u      density
    { "Wood",     10.0e9f,    40.0e6f,    80.0e6f,    600.0f  },
    { "Aluminum", 70.0e9f,   200.0e6f,   300.0e6f,  2700.0f  },
    { "Titanium",110.0e9f,   800.0e6f,  1000.0e6f,  4500.0f  },
    { "Steel",   210.0e9f,   900.0e6f,  1200.0e6f,  7800.0f  }
};

// Target materials (effective compressive yield / penetration threshold)
static MaterialProps g_target_materials[NUM_TARGET_MATERIALS] = {
    // name        E         sigma_y      sigma_u      density
    { "Flesh",    0.5e6f,    0.3e6f,     1.0e6f,     1000.0f },
    { "Bone",    15.0e9f,   80.0e6f,   150.0e6f,     1900.0f },
    { "Wood",    10.0e9f,   40.0e6f,    80.0e6f,      600.0f },
    { "Shield", 150.0e9f,  400.0e6f,   800.0e6f,     7800.0f }
};

// ---------------- Device-side data ----------------

__device__ float d_sigma_sword[N_SWORD_SEGMENTS];  // axial stress per segment
__device__ float d_sword_length;
__device__ float d_force;
__device__ float d_max_sigma_sword;
__device__ float d_penetration;

// ---------------- Host-side state ----------------

// Geometry / inputs
static float g_sword_length     = 1.0f;   // [m], set from CLI
static float g_sword_width      = 0.04f;  // [m], flat blade width
static float g_sword_thickness  = 0.006f; // [m], ALWAYS = 2 * tip_radius
static float g_tip_radius       = 0.003f; // [m], tip radius
static float g_target_thickness = 0.20f;  // [m]

// Derived
static float g_sword_area = 0.0f; // cross-section area [m^2]
static float g_tip_area   = 0.0f; // contact area [m^2]
static float g_I_sword    = 0.0f; // second moment of area [m^4]

// Simulation
static float g_time        = 0.0f;
static float g_force       = 0.0f;     // current thrust force [N]
static float g_force_rate  = 2000.0f;  // [N/s]
static float g_force_max   = 10000.0f;  // [N]
static int   g_running     = 0;

// Material selection
static int g_sword_mat_index  = SWORD_STEEL;
static int g_target_mat_index = TARGET_BONE;

// Failure / status flags
static int g_sword_yielded   = 0;
static int g_sword_broken    = 0;
static int g_target_yielded  = 0;
static int g_sword_buckled   = 0;

// Last-computed scalar diagnostics (for on-screen text)
static float g_sigma_sword_last    = 0.0f;
static float g_sigma_contact_last  = 0.0f;
static float g_penetration_last    = 0.0f;
static float g_P_cr_last           = 0.0f;
static float g_buckling_ratio_last = 0.0f;

// Visualization
static int   g_win_w = 1280;
static int   g_win_h = 720;
static float g_sigma_sword_host[N_SWORD_SEGMENTS];

// ---------------- CUDA kernel ----------------

__global__ void compute_sword_field(int n_segments)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_segments) return;

    // Axial stress (uniform along the blade in this simple model)
    float sigma = d_max_sigma_sword;
    d_sigma_sword[idx] = sigma;
}

// ---------------- Utility: error checking ----------------

static void check_cuda(cudaError_t err, const char* msg)
{
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", msg, cudaGetErrorString(err));
        std::exit(1);
    }
}

// ---------------- Host-side helpers ----------------

static void update_derived_geometry()
{
    // Sword thickness is always 2 * tip radius
    g_sword_thickness = 2.0f * g_tip_radius;

    if (g_sword_thickness < 0.001f) {
        g_sword_thickness = 0.001f;
    }
    if (g_sword_thickness > 0.05f) {
        g_sword_thickness = 0.05f;
    }

    g_sword_area = g_sword_width * g_sword_thickness;
    if (g_sword_area <= 0.0f) {
        g_sword_area = 1.0e-6f;
    }

    // Second moment of area about the weak axis: I = b * h^3 / 12
    // Treat width in-plane, thickness as the small dimension that wants to buckle.
    g_I_sword = g_sword_width * g_sword_thickness * g_sword_thickness * g_sword_thickness / 12.0f;
    if (g_I_sword <= 0.0f) {
        g_I_sword = 1.0e-12f;
    }

    g_tip_area = (float)M_PI * g_tip_radius * g_tip_radius;
    if (g_tip_area <= 0.0f) {
        g_tip_area = 1.0e-6f;
    }
}

static void reset_simulation()
{
    g_time        = 0.0f;
    g_force       = 0.0f;
    g_running     = 0;
    g_sword_yielded   = 0;
    g_sword_broken    = 0;
    g_target_yielded  = 0;
    g_sword_buckled   = 0;
    g_sigma_sword_last    = 0.0f;
    g_sigma_contact_last  = 0.0f;
    g_penetration_last    = 0.0f;
    g_P_cr_last           = 0.0f;
    g_buckling_ratio_last = 0.0f;

    float zero = 0.0f;
    check_cuda(cudaMemcpyToSymbol(d_force, &zero, sizeof(float)), "cudaMemcpyToSymbol(d_force)");
    check_cuda(cudaMemcpyToSymbol(d_max_sigma_sword, &zero, sizeof(float)), "cudaMemcpyToSymbol(d_max_sigma_sword)");
    check_cuda(cudaMemcpyToSymbol(d_penetration, &zero, sizeof(float)), "cudaMemcpyToSymbol(d_penetration)");

    for (int i = 0; i < N_SWORD_SEGMENTS; ++i) {
        g_sigma_sword_host[i] = 0.0f;
    }
}

static void init_cuda_state()
{
    update_derived_geometry();

    check_cuda(cudaMemcpyToSymbol(d_sword_length, &g_sword_length, sizeof(float)),
               "cudaMemcpyToSymbol(d_sword_length)");

    float zero = 0.0f;
    check_cuda(cudaMemcpyToSymbol(d_force, &zero, sizeof(float)), "cudaMemcpyToSymbol(d_force)");
    check_cuda(cudaMemcpyToSymbol(d_max_sigma_sword, &zero, sizeof(float)),
               "cudaMemcpyToSymbol(d_max_sigma_sword)");
    check_cuda(cudaMemcpyToSymbol(d_penetration, &zero, sizeof(float)),
               "cudaMemcpyToSymbol(d_penetration)");

    for (int i = 0; i < N_SWORD_SEGMENTS; ++i) {
        g_sigma_sword_host[i] = 0.0f;
    }
}

// Single time step: update force, compute stresses, buckling, and device arrays
static void step_simulation()
{
    // 1. Time + force ramp
    if (g_running && !g_sword_broken) {
        g_time  += k_dt;
        g_force += g_force_rate * k_dt;
        if (g_force > g_force_max) g_force = g_force_max;
    }

    MaterialProps& sm = g_sword_materials[g_sword_mat_index];
    MaterialProps& tm = g_target_materials[g_target_mat_index];

    // 2. Compute stresses on host
    float sigma_sword   = 0.0f;
    float sigma_contact = 0.0f;

    if (g_sword_area > 0.0f) {
        sigma_sword = g_force / g_sword_area;
    }
    if (g_tip_area > 0.0f) {
        sigma_contact = g_force / g_tip_area;
    }

    // 3. Buckling: Euler critical load
    // Treat sword as pinned-pinned column: K = 1.0
    float K      = 1.0f;
    float L_eff  = K * g_sword_length;
    float P_cr   = 0.0f;
    if (L_eff > 0.0f && g_I_sword > 0.0f) {
        P_cr = (float)(M_PI * M_PI) * sm.E * g_I_sword / (L_eff * L_eff);
    }
    g_P_cr_last = P_cr;

    float buckling_ratio = 0.0f;
    if (P_cr > 0.0f) {
        buckling_ratio = g_force / P_cr;
    }
    g_buckling_ratio_last = buckling_ratio;

    if (!g_sword_buckled && buckling_ratio >= 1.0f) {
        g_sword_buckled = 1;
    }

    // 4. Update yield / failure flags
    // Prefer buckling as the main failure mode; axial yield is backup.
    if (!g_sword_yielded) {
        if (buckling_ratio >= 1.0f) {
            g_sword_yielded = 1;
        } else if (std::fabs(sigma_sword) >= sm.sigma_y) {
            g_sword_yielded = 1;
        }
    }

    if (!g_sword_broken) {
        // Break when buckling is significantly beyond critical,
        // or if axial stress is absurdly high.
        if (buckling_ratio >= 1.3f) {
            g_sword_broken = 1;
        } else if (std::fabs(sigma_sword) >= sm.sigma_u) {
            g_sword_broken = 1;
        }
    }

    // Target yield from contact stress
    float thickness_ref = 0.10f; // 10 cm reference
    float scale = g_target_thickness / thickness_ref;
    if (scale < 0.25f) scale = 0.25f;
    if (scale > 4.0f)  scale = 4.0f;
    float sigma_y_target_eff = tm.sigma_y * scale;

    if (!g_target_yielded && sigma_contact >= sigma_y_target_eff) {
        g_target_yielded = 1;
    }

    // 5. Crude penetration model
    float penetration = 0.0f;
    if (g_target_yielded) {
        float excess = sigma_contact - sigma_y_target_eff;
        if (excess < 0.0f) excess = 0.0f;
        float ratio = sigma_y_target_eff > 0.0f ? (excess / sigma_y_target_eff) : 0.0f;
        if (ratio > 3.0f) ratio = 3.0f;
        penetration = ratio / 3.0f * g_target_thickness;
    }

    g_sigma_sword_last   = sigma_sword;
    g_sigma_contact_last = sigma_contact;
    g_penetration_last   = penetration;

    // 6. Push scalars to device and run kernel
    check_cuda(cudaMemcpyToSymbol(d_sword_length, &g_sword_length, sizeof(float)),
               "cudaMemcpyToSymbol(d_sword_length)");
    check_cuda(cudaMemcpyToSymbol(d_force, &g_force, sizeof(float)),
               "cudaMemcpyToSymbol(d_force)");
    check_cuda(cudaMemcpyToSymbol(d_max_sigma_sword, &sigma_sword, sizeof(float)),
               "cudaMemcpyToSymbol(d_max_sigma_sword)");
    check_cuda(cudaMemcpyToSymbol(d_penetration, &penetration, sizeof(float)),
               "cudaMemcpyToSymbol(d_penetration)");

    int threads = 64;
    int blocks  = (N_SWORD_SEGMENTS + threads - 1) / threads;
    compute_sword_field<<<blocks, threads>>>(N_SWORD_SEGMENTS);
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize() in step_simulation");

    check_cuda(cudaMemcpyFromSymbol(g_sigma_sword_host, d_sigma_sword,
                                    N_SWORD_SEGMENTS * sizeof(float)),
               "cudaMemcpyFromSymbol(g_sigma_sword_host)");
}

// ---------------- OpenGL drawing ----------------

static void set_color_for_stress(float sigma, float sigma_u)
{
    // Simple blue -> yellow -> red ramp based on |sigma| / sigma_u
    float t = 0.0f;
    if (sigma_u > 0.0f) {
        t = std::fabs(sigma) / sigma_u;
    }
    if (t > 1.5f) t = 1.5f;

    if (t < 0.5f) {
        // 0..0.5: blue to green
        float u = t / 0.5f;
        glColor3f(0.0f * (1.0f - u) + 0.0f * u,
                  0.0f * (1.0f - u) + 1.0f * u,
                  1.0f * (1.0f - u) + 0.0f * u);
    } else {
        // 0.5..1.5: green to red
        float u = (t - 0.5f) / 1.0f;
        if (u > 1.0f) u = 1.0f;
        glColor3f(0.0f * (1.0f - u) + 1.0f * u,
                  1.0f * (1.0f - u) + 0.0f * u,
                  0.0f);
    }
}

static void draw_sword()
{
    MaterialProps& sm = g_sword_materials[g_sword_mat_index];

    // Buckling shape amplitude (world units)
    float A = 0.0f;
    if (g_buckling_ratio_last > 1.0f) {
        float r = g_buckling_ratio_last - 1.0f;
        // Scale amplitude with how far beyond critical we are,
        // clamp to avoid flying off-screen.
        A = r * 0.3f;
        if (A > 0.5f) A = 0.5f;
    }

    glLineWidth(4.0f);
    glBegin(GL_LINE_STRIP);
    for (int i = 0; i < N_SWORD_SEGMENTS; ++i) {
        float x_local = 0.0f;
        if (N_SWORD_SEGMENTS > 1) {
            x_local = (float)i / (float)(N_SWORD_SEGMENTS - 1) * g_sword_length;
        }

        float sigma = g_sigma_sword_host[i];
        set_color_for_stress(sigma, sm.sigma_u);

        // Base sword line: from -0.1 to L-0.1
        float x_world = -0.1f + x_local;
        float y_world = 0.0f;

        // Apply lateral buckling deflection if triggered
        if (g_sword_buckled) {
            float L = (g_sword_length > 1.0e-6f) ? g_sword_length : 1.0e-6f;
            float s = x_local / L; // 0..1
            float y_deflect = A * std::sin((float)M_PI * s);
            y_world += y_deflect;
        }

        glVertex2f(x_world, y_world);
    }
    glEnd();

    // Draw hilt as a small box (no buckling, just fixed reference)
    glColor3f(0.6f, 0.4f, 0.2f);
    float h0 = -0.12f;
    float h1 = -0.08f;
    float y0 = -0.03f;
    float y1 =  0.03f;
    glBegin(GL_QUADS);
    glVertex2f(h0, y0);
    glVertex2f(h1, y0);
    glVertex2f(h1, y1);
    glVertex2f(h0, y1);
    glEnd();
}

static void draw_target()
{
    // Target block in front of sword tip
    float x0 = g_sword_length - 0.05f;
    float x1 = x0 + 0.10f;
    float y0 = -0.15f;
    float y1 =  0.15f;

    if (g_target_yielded) {
        glColor3f(0.8f, 0.1f, 0.1f);
    } else {
        glColor3f(0.2f, 0.7f, 0.3f);
    }

    glBegin(GL_QUADS);
    glVertex2f(x0, y0);
    glVertex2f(x1, y0);
    glVertex2f(x1, y1);
    glVertex2f(x0, y1);
    glEnd();

    // Penetration indicator as a horizontal bar on target
    if (g_penetration_last > 0.0f) {
        float p_norm = g_penetration_last / g_target_thickness;
        if (p_norm > 1.0f) p_norm = 1.0f;

        float px = x0 + p_norm * (x1 - x0);
        glColor3f(1.0f, 1.0f, 0.0f);
        glBegin(GL_LINES);
        glVertex2f(x0, y0 - 0.02f);
        glVertex2f(px,  y0 - 0.02f);
        glEnd();
    }
}

static void draw_text(float x, float y, const char* s)
{
    glRasterPos2f(x, y);
    while (*s) {
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *s);
        ++s;
    }
}

static void draw_info()
{
    char buf[256];

    glColor3f(1.0f, 1.0f, 1.0f);

    std::snprintf(buf, sizeof(buf),
                  "Sword: %s   L = %.3f m   w = %.3f m   t = %.3f m (2r)   tip r = %.3f m",
                  g_sword_materials[g_sword_mat_index].name,
                  g_sword_length,
                  g_sword_width,
                  g_sword_thickness,
                  g_tip_radius);
    draw_text(-1.7f, 0.9f, buf);

    std::snprintf(buf, sizeof(buf),
                  "Target: %s   thickness = %.3f m",
                  g_target_materials[g_target_mat_index].name,
                  g_target_thickness);
    draw_text(-1.7f, 0.8f, buf);

    std::snprintf(buf, sizeof(buf),
                  "Force F = %.1f N   sigma_sword = %.1f MPa   sigma_contact = %.1f MPa",
                  g_force,
                  g_sigma_sword_last * 1.0e-6f,
                  g_sigma_contact_last * 1.0e-6f);
    draw_text(-1.7f, 0.7f, buf);

    std::snprintf(buf, sizeof(buf),
                  "Buckling: P_cr = %.1f N   F/P_cr = %.2f",
                  g_P_cr_last,
                  g_buckling_ratio_last);
    draw_text(-1.7f, 0.6f, buf);

    std::snprintf(buf, sizeof(buf),
                  "Penetration ~ %.3f m   [space: run, 1-4 sword, !-$$ target, arrows: radius/thickness]",
                  g_penetration_last);
    draw_text(-1.7f, 0.5f, buf);

    std::snprintf(buf, sizeof(buf),
                  "Status: buckled=%d sword_yielded=%d sword_broken=%d target_yielded=%d running=%d",
                  g_sword_buckled,
                  g_sword_yielded,
                  g_sword_broken,
                  g_target_yielded,
                  g_running);
    draw_text(-1.7f, 0.4f, buf);
}

static void display_func()
{
    glClear(GL_COLOR_BUFFER_BIT);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    draw_sword();
    draw_target();
    draw_info();

    glutSwapBuffers();
}

static void reshape_func(int w, int h)
{
    g_win_w = w;
    g_win_h = h;
    glViewport(0, 0, w, h);

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();

    // Simple orthographic view big enough for sword + target + text
    float left   = -1.8f;
    float right  =  2.2f;
    float bottom = -1.0f;
    float top    =  1.0f;
    glOrtho(left, right, bottom, top, -1.0f, 1.0f);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
}

// ---------------- Input handling ----------------

static void keyboard_func(unsigned char key, int x, int y)
{
    (void)x; (void)y;

    if (key == 27 || key == 'q' || key == 'Q') {
        cudaDeviceReset();
        std::exit(0);
    }

    if (key == ' ') {
        g_running = !g_running;
    }

    if (key == 'r' || key == 'R') {
        reset_simulation();
    }

    // Sword material 1..4
    if (key == '1') { g_sword_mat_index = 0; reset_simulation(); }
    if (key == '2') { g_sword_mat_index = 1; reset_simulation(); }
    if (key == '3') { g_sword_mat_index = 2; reset_simulation(); }
    if (key == '4') { g_sword_mat_index = 3; reset_simulation(); }

    // Target material via Shift+1..4 (GLUT encodes '!' '@' '#' '$')
    if (key == '!') { g_target_mat_index = 0; reset_simulation(); }
    if (key == '@') { g_target_mat_index = 1; reset_simulation(); }
    if (key == '#') { g_target_mat_index = 2; reset_simulation(); }
    if (key == '$') { g_target_mat_index = 3; reset_simulation(); }
}

static void special_func(int key, int x, int y)
{
    (void)x; (void)y;

    switch (key) {
    case GLUT_KEY_UP:
        g_target_thickness += 0.01f;
        if (g_target_thickness > 0.50f) g_target_thickness = 0.50f;
        reset_simulation();
        break;

    case GLUT_KEY_DOWN:
        g_target_thickness -= 0.01f;
        if (g_target_thickness < 0.02f) g_target_thickness = 0.02f;
        reset_simulation();
        break;

    case GLUT_KEY_RIGHT:
        g_tip_radius += 0.0005f;
        if (g_tip_radius > 0.01f) g_tip_radius = 0.01f;
        update_derived_geometry();
        reset_simulation();
        break;

    case GLUT_KEY_LEFT:
        g_tip_radius -= 0.0005f;
        if (g_tip_radius < 0.0005f) g_tip_radius = 0.0005f;
        update_derived_geometry();
        reset_simulation();
        break;

    default:
        break;
    }
}

static void idle_func()
{
    step_simulation();
    glutPostRedisplay();
}

// ---------------- main ----------------

int main(int argc, char** argv)
{
    std::printf("Sword Thrust Buckling Simulator\n");
    std::printf("  CUDA CC 1.1 backend + OpenGL frontend\n");
    std::printf("\n");
    std::printf("Usage: %s [sword_length_m]\n",
                (argc > 0 ? argv[0] : "./sword_thrust_buckling_cuda_gl"));
    std::printf("Example: %s 1.2\n",
                (argc > 0 ? argv[0] : "./sword_thrust_buckling_cuda_gl"));
    std::printf("\n");

    if (argc >= 2) {
        float L = std::atof(argv[1]);
        if (L > 0.1f && L < 3.0f) {
            g_sword_length = L;
        }
    }

    update_derived_geometry();

    int dev = 0;
    cudaError_t err = cudaSetDevice(dev);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "Failed to set CUDA device %d: %s\n",
                     dev, cudaGetErrorString(err));
        return 1;
    }

    init_cuda_state();
    reset_simulation();

    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("Sword Thrust Buckling Simulator - CUDA CC 1.1");

    glClearColor(0.02f, 0.02f, 0.05f, 1.0f);

    glutDisplayFunc(display_func);
    glutReshapeFunc(reshape_func);
    glutKeyboardFunc(keyboard_func);
    glutSpecialFunc(special_func);
    glutIdleFunc(idle_func);

    glutMainLoop();

    return 0;
}

