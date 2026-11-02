// beam_tension_cuda_gl.cu
//
// Single cantilever beam under axial tension/compression.
// CUDA CC 1.1 backend + immediate-mode OpenGL frontend.
//
// Physics (elastic only):
//   sigma = F / A           (axial stress)
//   epsilon = sigma / E     (strain)
//   delta_L = epsilon * L   (elongation/compression)
//
// Three materials selectable via 1/2/3:
//   1. Steel (E = 200 GPa, yield = 250 MPa)
//   2. Aluminum (E = 69 GPa, yield = 276 MPa) 
//   3. Bone (cortical, E = 17 GPa, yield = 130 MPa)
//
// Controls:
//   1 / 2 / 3: select material
//   Left mouse drag: apply axial force (up = tension, down = compression)
//   Up / Down arrows: change cross-sectional area
//   R: reset
//   Q / ESC: quit
//
// Build:
//   nvcc -arch=sm_11 -c beam_tension_cuda_gl.cu -o beam_tension_cuda_gl.o
//   g++ beam_tension_cuda_gl.o -o beam_tension \
//       -L/usr/local/cuda/lib64 -lcudart -lGL -lGLU -lglut
//
// Dae / 2025

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <GL/gl.h>
#include <GL/glu.h>
#include <GL/glut.h>
#include <cuda_runtime.h>

// ---------------- Material properties ----------------

// Material 0: Steel
static const float E_steel    = 200.0e9f;   // Pa
static const float yield_steel = 250.0e6f;  // Pa
static const float rho_steel  = 7850.0f;    // kg/m^3

// Material 1: Aluminum 6061-T6
static const float E_aluminum    = 69.0e9f;
static const float yield_aluminum = 276.0e6f;
static const float rho_aluminum  = 2700.0f;

// Material 2: Cortical bone (human humerus-like)
static const float E_bone    = 17.0e9f;
static const float yield_bone = 130.0e6f;
static const float rho_bone  = 1900.0f;

// Material names
static const char* mat_names[3] = { "Steel", "Aluminum 6061", "Cortical Bone" };

// ---------------- Beam geometry ----------------

static const float g_beam_length = 0.3f;        // m (300mm)
static float g_cross_area = 1.0e-4f;            // m^2 (10mm x 10mm square)
static const float g_area_min = 2.5e-5f;        // 5mm x 5mm
static const float g_area_max = 4.0e-4f;        // 20mm x 20mm
static const float g_area_step = 1.0e-5f;       // step per key press

// ---------------- Simulation state ----------------

// Device globals (for kernel access)
__device__ float d_force;           // applied axial force (N)
__device__ float d_E;               // Young's modulus (Pa)
__device__ float d_yield;           // yield stress (Pa)
__device__ float d_area;            // cross-section (m^2)
__device__ float d_length;          // beam length (m)

// Device outputs
__device__ float d_stress;          // axial stress (Pa)
__device__ float d_strain;          // axial strain (dimensionless)
__device__ float d_delta_L;         // elongation (m)
__device__ float d_stress_ratio;    // |sigma| / yield (for color)

// Host state
static int   g_material = 0;        // 0=steel, 1=aluminum, 2=bone
static float g_force = 0.0f;        // current applied force
static float g_stress = 0.0f;
static float g_strain = 0.0f;
static float g_delta_L = 0.0f;
static float g_stress_ratio = 0.0f;

static const float g_force_max = 50000.0f;  // +/- 50 kN

// Window
static int g_win_w = 900;
static int g_win_h = 600;

// Mouse state
static bool g_left_down = false;
static int  g_mouse_y = 0;

// ---------------- CUDA kernel ----------------

__global__ void compute_beam_state()
{
    // Single thread computes everything (this is trivial for one beam)
    // Later with discretization this becomes parallel
    
    float F = d_force;
    float A = d_area;
    float E = d_E;
    float L = d_length;
    float Y = d_yield;
    
    // Axial stress
    float sigma = F / A;
    
    // Strain (Hooke's law)
    float eps = sigma / E;
    
    // Elongation
    float dL = eps * L;
    
    // Stress ratio for visualization
    float ratio = fabsf(sigma) / Y;
    
    // Write outputs
    d_stress = sigma;
    d_strain = eps;
    d_delta_L = dL;
    d_stress_ratio = ratio;
}

// ---------------- CUDA state management ----------------

static void update_material_properties()
{
    float E, Y;
    
    switch (g_material) {
        case 0: E = E_steel; Y = yield_steel; break;
        case 1: E = E_aluminum; Y = yield_aluminum; break;
        case 2: E = E_bone; Y = yield_bone; break;
        default: E = E_steel; Y = yield_steel; break;
    }
    
    cudaMemcpyToSymbol(d_E, &E, sizeof(float));
    cudaMemcpyToSymbol(d_yield, &Y, sizeof(float));
}

static void init_cuda_state()
{
    g_force = 0.0f;
    g_stress = 0.0f;
    g_strain = 0.0f;
    g_delta_L = 0.0f;
    g_stress_ratio = 0.0f;
    
    float L = g_beam_length;
    float A = g_cross_area;
    float F = 0.0f;
    
    cudaMemcpyToSymbol(d_length, &L, sizeof(float));
    cudaMemcpyToSymbol(d_area, &A, sizeof(float));
    cudaMemcpyToSymbol(d_force, &F, sizeof(float));
    
    update_material_properties();
}

static void step_simulation()
{
    // Update force from mouse
    cudaMemcpyToSymbol(d_force, &g_force, sizeof(float));
    cudaMemcpyToSymbol(d_area, &g_cross_area, sizeof(float));
    
    // Run kernel (single thread for now)
    compute_beam_state<<<1, 1>>>();
    cudaDeviceSynchronize();
    
    // Read back results
    cudaMemcpyFromSymbol(&g_stress, d_stress, sizeof(float));
    cudaMemcpyFromSymbol(&g_strain, d_strain, sizeof(float));
    cudaMemcpyFromSymbol(&g_delta_L, d_delta_L, sizeof(float));
    cudaMemcpyFromSymbol(&g_stress_ratio, d_stress_ratio, sizeof(float));
}

// ---------------- OpenGL rendering ----------------

static void get_material_color(float r[3])
{
    // Base colors per material
    switch (g_material) {
        case 0:  // Steel - gray/blue
            r[0] = 0.6f; r[1] = 0.65f; r[2] = 0.7f;
            break;
        case 1:  // Aluminum - silver
            r[0] = 0.75f; r[1] = 0.75f; r[2] = 0.78f;
            break;
        case 2:  // Bone - off-white/ivory
            r[0] = 0.9f; r[1] = 0.85f; r[2] = 0.7f;
            break;
    }
}

static void get_stress_color(float r[3])
{
    // Green = no stress
    // Yellow = moderate stress
    // Red = near yield
    // Magenta = beyond yield (would be plastic)
    
    float ratio = g_stress_ratio;
    
    if (ratio < 0.5f) {
        // Green to yellow
        float t = ratio * 2.0f;
        r[0] = t;
        r[1] = 0.8f;
        r[2] = 0.2f * (1.0f - t);
    } else if (ratio < 1.0f) {
        // Yellow to red
        float t = (ratio - 0.5f) * 2.0f;
        r[0] = 1.0f;
        r[1] = 0.8f * (1.0f - t);
        r[2] = 0.0f;
    } else {
        // Beyond yield - magenta flash
        r[0] = 1.0f;
        r[1] = 0.0f;
        r[2] = 0.5f;
    }
}

static void draw_beam()
{
    // Beam dimensions in screen coords
    float beam_width = 0.08f;  // base width (scales with area)
    float beam_len = 1.2f;     // screen length
    
    // Scale width by sqrt(area / base_area) to show area change
    float area_ratio = sqrtf(g_cross_area / 1.0e-4f);
    beam_width *= area_ratio;
    
    // Deformation scale (exaggerated for visibility)
    // Real delta_L might be 0.1mm, we scale it up
    float deform_scale = 500.0f;  // 1mm real = 0.5 units screen
    float deformed_len = beam_len + g_delta_L * deform_scale;
    
    // Clamp to reasonable range
    if (deformed_len < 0.3f) deformed_len = 0.3f;
    if (deformed_len > 2.0f) deformed_len = 2.0f;
    
    // Fixed end (left)
    float x_fixed = -0.8f;
    float x_free = x_fixed + deformed_len;
    
    // Get colors
    float col[3];
    get_stress_color(col);
    
    // Draw wall (fixed support)
    glColor3f(0.4f, 0.4f, 0.4f);
    glBegin(GL_QUADS);
        glVertex2f(x_fixed - 0.05f, -0.25f);
        glVertex2f(x_fixed, -0.25f);
        glVertex2f(x_fixed, 0.25f);
        glVertex2f(x_fixed - 0.05f, 0.25f);
    glEnd();
    
    // Hatching on wall
    glColor3f(0.3f, 0.3f, 0.3f);
    glBegin(GL_LINES);
    for (float y = -0.22f; y < 0.22f; y += 0.04f) {
        glVertex2f(x_fixed - 0.05f, y);
        glVertex2f(x_fixed, y + 0.04f);
    }
    glEnd();
    
    // Draw beam body
    glColor3f(col[0], col[1], col[2]);
    glBegin(GL_QUADS);
        glVertex2f(x_fixed, -beam_width);
        glVertex2f(x_free, -beam_width);
        glVertex2f(x_free, beam_width);
        glVertex2f(x_fixed, beam_width);
    glEnd();
    
    // Beam outline
    glColor3f(0.2f, 0.2f, 0.2f);
    glLineWidth(2.0f);
    glBegin(GL_LINE_LOOP);
        glVertex2f(x_fixed, -beam_width);
        glVertex2f(x_free, -beam_width);
        glVertex2f(x_free, beam_width);
        glVertex2f(x_fixed, beam_width);
    glEnd();
    
    // Draw force arrow
    if (fabsf(g_force) > 10.0f) {
        float arrow_len = 0.15f * (g_force / g_force_max);
        float arrow_x = x_free + 0.05f;
        
        if (g_force > 0) {
            // Tension - arrow pointing right (pulling)
            glColor3f(0.2f, 0.6f, 1.0f);
            glBegin(GL_LINES);
                glVertex2f(arrow_x, 0.0f);
                glVertex2f(arrow_x + arrow_len, 0.0f);
            glEnd();
            glBegin(GL_TRIANGLES);
                glVertex2f(arrow_x + arrow_len + 0.03f, 0.0f);
                glVertex2f(arrow_x + arrow_len - 0.01f, 0.02f);
                glVertex2f(arrow_x + arrow_len - 0.01f, -0.02f);
            glEnd();
        } else {
            // Compression - arrow pointing left (pushing)
            glColor3f(1.0f, 0.4f, 0.2f);
            glBegin(GL_LINES);
                glVertex2f(arrow_x + fabsf(arrow_len), 0.0f);
                glVertex2f(arrow_x, 0.0f);
            glEnd();
            glBegin(GL_TRIANGLES);
                glVertex2f(arrow_x - 0.03f, 0.0f);
                glVertex2f(arrow_x + 0.01f, 0.02f);
                glVertex2f(arrow_x + 0.01f, -0.02f);
            glEnd();
        }
    }
    
    // Original length indicator (dashed)
    glColor3f(0.5f, 0.5f, 0.5f);
    glLineWidth(1.0f);
    glEnable(GL_LINE_STIPPLE);
    glLineStipple(1, 0x00FF);
    float x_orig = x_fixed + beam_len;
    glBegin(GL_LINES);
        glVertex2f(x_orig, -0.2f);
        glVertex2f(x_orig, 0.2f);
    glEnd();
    glDisable(GL_LINE_STIPPLE);
}

static void draw_stress_bar()
{
    // Vertical stress indicator on right side
    float bar_x = 0.85f;
    float bar_w = 0.04f;
    float bar_h = 0.6f;
    
    // Background
    glColor3f(0.15f, 0.15f, 0.15f);
    glBegin(GL_QUADS);
        glVertex2f(bar_x - bar_w, -bar_h);
        glVertex2f(bar_x + bar_w, -bar_h);
        glVertex2f(bar_x + bar_w, bar_h);
        glVertex2f(bar_x - bar_w, bar_h);
    glEnd();
    
    // Fill based on stress ratio
    float fill = g_stress_ratio;
    if (fill > 1.2f) fill = 1.2f;
    float fill_h = fill * bar_h;
    
    // Color gradient
    float col[3];
    get_stress_color(col);
    
    glBegin(GL_QUADS);
        glColor3f(0.2f, 0.5f, 0.2f);  // bottom green
        glVertex2f(bar_x - bar_w + 0.005f, 0.0f);
        glVertex2f(bar_x + bar_w - 0.005f, 0.0f);
        glColor3f(col[0], col[1], col[2]);  // current color at top
        glVertex2f(bar_x + bar_w - 0.005f, fill_h);
        glVertex2f(bar_x - bar_w + 0.005f, fill_h);
    glEnd();
    
    // Yield line
    glColor3f(1.0f, 1.0f, 1.0f);
    glLineWidth(2.0f);
    glBegin(GL_LINES);
        glVertex2f(bar_x - bar_w - 0.02f, bar_h);
        glVertex2f(bar_x + bar_w + 0.02f, bar_h);
    glEnd();
    
    // Outline
    glColor3f(0.6f, 0.6f, 0.6f);
    glLineWidth(1.0f);
    glBegin(GL_LINE_LOOP);
        glVertex2f(bar_x - bar_w, -bar_h);
        glVertex2f(bar_x + bar_w, -bar_h);
        glVertex2f(bar_x + bar_w, bar_h);
        glVertex2f(bar_x - bar_w, bar_h);
    glEnd();
    
    // Labels
    glColor3f(0.8f, 0.8f, 0.8f);
    glRasterPos2f(bar_x - 0.06f, bar_h + 0.05f);
    const char* yl = "YIELD";
    for (const char* c = yl; *c; ++c) 
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
}

static void draw_info()
{
    char buf[128];
    float x = -0.95f;
    float y = 0.85f;
    float dy = -0.06f;
    
    // Material
    glColor3f(0.9f, 0.9f, 0.5f);
    sprintf(buf, "Material: %s", mat_names[g_material]);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    // Young's modulus
    float E_GPa;
    switch (g_material) {
        case 0: E_GPa = E_steel / 1.0e9f; break;
        case 1: E_GPa = E_aluminum / 1.0e9f; break;
        case 2: E_GPa = E_bone / 1.0e9f; break;
        default: E_GPa = 0.0f;
    }
    glColor3f(0.7f, 0.7f, 0.7f);
    sprintf(buf, "E = %.0f GPa", E_GPa);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    y += dy * 0.5f;
    
    // Cross-section
    float side_mm = sqrtf(g_cross_area) * 1000.0f;
    sprintf(buf, "A = %.1f mm^2  (%.1f x %.1f mm)", 
            g_cross_area * 1.0e6f, side_mm, side_mm);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    // Applied force
    if (g_force >= 0) {
        glColor3f(0.3f, 0.7f, 1.0f);
        sprintf(buf, "F = +%.1f kN (tension)", g_force / 1000.0f);
    } else {
        glColor3f(1.0f, 0.5f, 0.3f);
        sprintf(buf, "F = %.1f kN (compression)", g_force / 1000.0f);
    }
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    y += dy * 0.5f;
    
    // Results
    glColor3f(0.8f, 0.8f, 0.8f);
    sprintf(buf, "sigma = %.2f MPa", g_stress / 1.0e6f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    sprintf(buf, "epsilon = %.4f %%", g_strain * 100.0f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    sprintf(buf, "delta_L = %.3f mm", g_delta_L * 1000.0f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    // Stress ratio
    if (g_stress_ratio > 1.0f) {
        glColor3f(1.0f, 0.2f, 0.5f);
        sprintf(buf, "*** YIELD EXCEEDED (%.0f%%) ***", g_stress_ratio * 100.0f);
    } else if (g_stress_ratio > 0.8f) {
        glColor3f(1.0f, 0.6f, 0.2f);
        sprintf(buf, "Stress ratio: %.0f%% (caution)", g_stress_ratio * 100.0f);
    } else {
        glColor3f(0.4f, 0.8f, 0.4f);
        sprintf(buf, "Stress ratio: %.0f%%", g_stress_ratio * 100.0f);
    }
    glRasterPos2f(x, y);
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    // Controls hint
    glColor3f(0.5f, 0.5f, 0.5f);
    glRasterPos2f(-0.95f, -0.92f);
    const char* hint = "1/2/3: material | Drag L/R: force | Up/Down: area | R: reset";
    for (const char* c = hint; *c; ++c) 
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
}

static void display_func()
{
    glClear(GL_COLOR_BUFFER_BIT);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    
    draw_beam();
    draw_stress_bar();
    draw_info();
    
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
    float aspect = (float)w / (float)h;
    if (aspect > 1.0f) {
        gluOrtho2D(-1.0f * aspect, 1.0f * aspect, -1.0f, 1.0f);
    } else {
        gluOrtho2D(-1.0f, 1.0f, -1.0f / aspect, 1.0f / aspect);
    }
    glMatrixMode(GL_MODELVIEW);
}

static void update_force_from_mouse(int mx)
{
    // Right = tension, left = compression
    float ndc_x = 2.0f * (float)mx / (float)g_win_w - 1.0f;
    g_force = ndc_x * g_force_max;
}

static void mouse_func(int button, int state, int x, int y)
{
    (void)y;
    g_mouse_y = y;
    
    if (button == GLUT_LEFT_BUTTON) {
        g_left_down = (state == GLUT_DOWN);
        if (g_left_down) update_force_from_mouse(x);
        else g_force = 0.0f;
    }
}

static void motion_func(int x, int y)
{
    (void)y;
    if (g_left_down) update_force_from_mouse(x);
}

static void keyboard_func(unsigned char key, int x, int y)
{
    (void)x; (void)y;
    
    if (key == 27 || key == 'q' || key == 'Q') {
        cudaDeviceReset();
        std::exit(0);
    }
    
    if (key == 'r' || key == 'R') {
        g_force = 0.0f;
        g_cross_area = 1.0e-4f;
        init_cuda_state();
    }
    
    // Material selection
    if (key == '1') { g_material = 0; update_material_properties(); }
    if (key == '2') { g_material = 1; update_material_properties(); }
    if (key == '3') { g_material = 2; update_material_properties(); }
}

static void special_func(int key, int x, int y)
{
    (void)x; (void)y;
    
    if (key == GLUT_KEY_UP) {
        g_cross_area += g_area_step;
        if (g_cross_area > g_area_max) g_cross_area = g_area_max;
    }
    if (key == GLUT_KEY_DOWN) {
        g_cross_area -= g_area_step;
        if (g_cross_area < g_area_min) g_cross_area = g_area_min;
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
    printf("Beam Tension/Compression Simulator\n");
    printf("  CUDA CC 1.1 backend + OpenGL frontend\n");
    printf("  Elastic deformation only\n");
    printf("\n");
    printf("Materials:\n");
    printf("  1: Steel (E=200 GPa, yield=250 MPa)\n");
    printf("  2: Aluminum 6061 (E=69 GPa, yield=276 MPa)\n");
    printf("  3: Cortical Bone (E=17 GPa, yield=130 MPa)\n");
    printf("\n");
    printf("Controls:\n");
    printf("  1/2/3: select material\n");
    printf("  Left drag horizontal: apply force (right=tension, left=compression)\n");
    printf("  Up/Down arrows: change cross-sectional area\n");
    printf("  R: reset\n");
    printf("  Q/ESC: quit\n");
    printf("\n");
    printf("Beam: %.0f mm length, %.1f mm^2 initial area\n",
           g_beam_length * 1000.0f, g_cross_area * 1.0e6f);
    
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("Beam Tension/Compression - Elastic");
    
    glClearColor(0.06f, 0.06f, 0.08f, 1.0f);
    
    init_cuda_state();
    
    glutDisplayFunc(display_func);
    glutReshapeFunc(reshape_func);
    glutKeyboardFunc(keyboard_func);
    glutSpecialFunc(special_func);
    glutMouseFunc(mouse_func);
    glutMotionFunc(motion_func);
    glutIdleFunc(idle_func);
    
    glutMainLoop();
    return 0;
}
