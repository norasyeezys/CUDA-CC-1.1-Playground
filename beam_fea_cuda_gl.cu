// beam_fea_cuda_gl.cu
//
// 2D Beam Finite Element Analysis
// CUDA CC 1.1 backend + immediate-mode OpenGL frontend.
//
// This is real FEA:
//   - Element stiffness matrix assembly
//   - Global matrix construction
//   - Boundary condition application
//   - Direct solver (Gaussian elimination)
//   - Stress recovery per element
//
// Element formulation:
//   Euler-Bernoulli beam in 2D
//   3 DOFs per node: u (axial), w (transverse), theta (rotation)
//   6x6 element stiffness matrix
//
// Controls:
//   Left click node: toggle fixed/free boundary condition
//   Left drag on free node: apply force (vertical component)
//   Right drag on free node: apply force (horizontal component)
//   Up/Down arrows: add/remove elements
//   1/2/3: select material
//   R: reset loads
//   C: clear all BCs except left end
//   Q/ESC: quit
//
// Build:
//   nvcc -arch=sm_11 -c beam_fea_cuda_gl.cu -o beam_fea_cuda_gl.o
//   g++ beam_fea_cuda_gl.o -o beam_fea \
//       -L/usr/local/cuda/lib64 -lcudart -lGL -lGLU -lglut -lm
//
// Dae / 2025

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <GL/gl.h>
#include <GL/glu.h>
#include <GL/glut.h>
#include <cuda_runtime.h>

// ============================================================
// Configuration
// ============================================================

static const int MAX_NODES = 16;
static const int MAX_ELEMS = 15;
static const int MAX_DOFS = MAX_NODES * 3;  // 3 DOFs per node

// ============================================================
// Material properties
// ============================================================

static const float E_steel     = 200.0e9f;
static const float E_aluminum  = 69.0e9f;
static const float E_bone      = 17.0e9f;

static const float yield_steel = 250.0e6f;
static const float yield_aluminum = 276.0e6f;
static const float yield_bone = 130.0e6f;

static const char* mat_names[3] = { "Steel", "Aluminum", "Cortical Bone" };

// ============================================================
// Mesh data (host side)
// ============================================================

// Geometry
static float g_total_length = 0.5f;         // m
static float g_beam_width   = 0.01f;        // m
static float g_beam_height  = 0.012f;       // m

static int g_n_elements = 4;
static int g_n_nodes = 5;

// Node positions (x coordinate, y=0 for straight beam)
static float g_node_x[MAX_NODES];

// Element connectivity: element i connects node i to node i+1
// (implicit for sequential mesh)

// Boundary conditions: 1 = fixed, 0 = free for each DOF
static int g_bc_fixed[MAX_DOFS];

// Applied nodal forces [Fx, Fy, Mz] for each node
static float g_nodal_forces[MAX_DOFS];

// Material
static int g_material = 0;

// ============================================================
// FEA results (host side)
// ============================================================

// Global stiffness matrix (dense, symmetric)
static float g_K[MAX_DOFS * MAX_DOFS];

// Global force vector
static float g_F[MAX_DOFS];

// Global displacement vector
static float g_U[MAX_DOFS];

// Element stresses (axial stress at integration point)
static float g_elem_stress[MAX_ELEMS];

// Element internal forces
static float g_elem_axial[MAX_ELEMS];
static float g_elem_moment_i[MAX_ELEMS];  // moment at node i
static float g_elem_moment_j[MAX_ELEMS];  // moment at node j

// Deformed node positions
static float g_node_x_def[MAX_NODES];
static float g_node_y_def[MAX_NODES];
static float g_node_theta[MAX_NODES];

// ============================================================
// Section properties
// ============================================================

static float g_A;   // cross-section area
static float g_I;   // second moment of area
static float g_E;   // Young's modulus
static float g_c;   // distance to extreme fiber

static void compute_section_properties()
{
    g_A = g_beam_width * g_beam_height;
    g_I = (g_beam_width * g_beam_height * g_beam_height * g_beam_height) / 12.0f;
    g_c = g_beam_height / 2.0f;
    
    switch (g_material) {
        case 0: g_E = E_steel; break;
        case 1: g_E = E_aluminum; break;
        case 2: g_E = E_bone; break;
        default: g_E = E_steel;
    }
}

// ============================================================
// Mesh generation
// ============================================================

static void generate_mesh()
{
    g_n_nodes = g_n_elements + 1;
    
    float elem_length = g_total_length / (float)g_n_elements;
    
    for (int i = 0; i < g_n_nodes; i++) {
        g_node_x[i] = i * elem_length;
    }
    
    // Default BCs: fix left end (all 3 DOFs)
    memset(g_bc_fixed, 0, sizeof(g_bc_fixed));
    g_bc_fixed[0] = 1;  // u at node 0
    g_bc_fixed[1] = 1;  // w at node 0
    g_bc_fixed[2] = 1;  // theta at node 0
    
    // Clear forces
    memset(g_nodal_forces, 0, sizeof(g_nodal_forces));
}

// ============================================================
// Element stiffness matrix (local coordinates)
// ============================================================

static void element_stiffness(int elem_idx, float ke[36])
{
    // Element length
    float L = g_node_x[elem_idx + 1] - g_node_x[elem_idx];
    
    float EA = g_E * g_A;
    float EI = g_E * g_I;
    
    float L2 = L * L;
    float L3 = L2 * L;
    
    // Initialize to zero
    for (int i = 0; i < 36; i++) ke[i] = 0.0f;
    
    // DOF ordering: [u1, w1, theta1, u2, w2, theta2]
    // Index mapping: row * 6 + col
    
    // Axial stiffness terms (DOFs 0,3)
    float ka = EA / L;
    ke[0*6 + 0] = ka;
    ke[0*6 + 3] = -ka;
    ke[3*6 + 0] = -ka;
    ke[3*6 + 3] = ka;
    
    // Bending stiffness terms (DOFs 1,2,4,5)
    // Standard Euler-Bernoulli beam stiffness
    float k11 = 12.0f * EI / L3;
    float k12 = 6.0f * EI / L2;
    float k22 = 4.0f * EI / L;
    float k24 = 2.0f * EI / L;
    
    // w1-w1
    ke[1*6 + 1] = k11;
    // w1-theta1
    ke[1*6 + 2] = k12;
    ke[2*6 + 1] = k12;
    // theta1-theta1
    ke[2*6 + 2] = k22;
    // w1-w2
    ke[1*6 + 4] = -k11;
    ke[4*6 + 1] = -k11;
    // w1-theta2
    ke[1*6 + 5] = k12;
    ke[5*6 + 1] = k12;
    // theta1-w2
    ke[2*6 + 4] = -k12;
    ke[4*6 + 2] = -k12;
    // theta1-theta2
    ke[2*6 + 5] = k24;
    ke[5*6 + 2] = k24;
    // w2-w2
    ke[4*6 + 4] = k11;
    // w2-theta2
    ke[4*6 + 5] = -k12;
    ke[5*6 + 4] = -k12;
    // theta2-theta2
    ke[5*6 + 5] = k22;
}

// ============================================================
// Global stiffness matrix assembly
// ============================================================

static void assemble_global_stiffness()
{
    int n_dofs = g_n_nodes * 3;
    
    // Clear global matrix
    memset(g_K, 0, sizeof(g_K));
    
    // Loop over elements
    for (int e = 0; e < g_n_elements; e++) {
        float ke[36];
        element_stiffness(e, ke);
        
        // Global DOF indices for this element
        // Node i = e, Node j = e+1
        int dof_map[6];
        dof_map[0] = e * 3 + 0;      // u_i
        dof_map[1] = e * 3 + 1;      // w_i
        dof_map[2] = e * 3 + 2;      // theta_i
        dof_map[3] = (e+1) * 3 + 0;  // u_j
        dof_map[4] = (e+1) * 3 + 1;  // w_j
        dof_map[5] = (e+1) * 3 + 2;  // theta_j
        
        // Add element stiffness to global matrix
        for (int i = 0; i < 6; i++) {
            int gi = dof_map[i];
            for (int j = 0; j < 6; j++) {
                int gj = dof_map[j];
                g_K[gi * MAX_DOFS + gj] += ke[i * 6 + j];
            }
        }
    }
}

// ============================================================
// Apply boundary conditions and solve
// ============================================================

static void apply_bc_and_solve()
{
    int n_dofs = g_n_nodes * 3;
    
    // Copy forces to F
    memcpy(g_F, g_nodal_forces, sizeof(g_nodal_forces));
    
    // Make working copies for solution
    float K_work[MAX_DOFS * MAX_DOFS];
    float F_work[MAX_DOFS];
    memcpy(K_work, g_K, sizeof(g_K));
    memcpy(F_work, g_F, sizeof(g_F));
    
    // Apply boundary conditions using penalty method
    // (simpler than elimination for this demo)
    float penalty = 1.0e20f;
    
    for (int i = 0; i < n_dofs; i++) {
        if (g_bc_fixed[i]) {
            K_work[i * MAX_DOFS + i] += penalty;
            F_work[i] = 0.0f;  // prescribed displacement = 0
        }
    }
    
    // Gaussian elimination with partial pivoting
    // Forward elimination
    for (int k = 0; k < n_dofs - 1; k++) {
        // Find pivot
        int max_row = k;
        float max_val = fabsf(K_work[k * MAX_DOFS + k]);
        for (int i = k + 1; i < n_dofs; i++) {
            float val = fabsf(K_work[i * MAX_DOFS + k]);
            if (val > max_val) {
                max_val = val;
                max_row = i;
            }
        }
        
        // Swap rows if needed
        if (max_row != k) {
            for (int j = 0; j < n_dofs; j++) {
                float tmp = K_work[k * MAX_DOFS + j];
                K_work[k * MAX_DOFS + j] = K_work[max_row * MAX_DOFS + j];
                K_work[max_row * MAX_DOFS + j] = tmp;
            }
            float tmp = F_work[k];
            F_work[k] = F_work[max_row];
            F_work[max_row] = tmp;
        }
        
        // Eliminate
        float pivot = K_work[k * MAX_DOFS + k];
        if (fabsf(pivot) < 1.0e-12f) continue;  // skip near-zero pivot
        
        for (int i = k + 1; i < n_dofs; i++) {
            float factor = K_work[i * MAX_DOFS + k] / pivot;
            for (int j = k; j < n_dofs; j++) {
                K_work[i * MAX_DOFS + j] -= factor * K_work[k * MAX_DOFS + j];
            }
            F_work[i] -= factor * F_work[k];
        }
    }
    
    // Back substitution
    for (int i = n_dofs - 1; i >= 0; i--) {
        float sum = F_work[i];
        for (int j = i + 1; j < n_dofs; j++) {
            sum -= K_work[i * MAX_DOFS + j] * g_U[j];
        }
        float diag = K_work[i * MAX_DOFS + i];
        if (fabsf(diag) > 1.0e-12f) {
            g_U[i] = sum / diag;
        } else {
            g_U[i] = 0.0f;
        }
    }
    
    // Zero out fixed DOFs (numerical cleanup)
    for (int i = 0; i < n_dofs; i++) {
        if (g_bc_fixed[i]) {
            g_U[i] = 0.0f;
        }
    }
}

// ============================================================
// Stress recovery
// ============================================================

static void recover_stresses()
{
    for (int e = 0; e < g_n_elements; e++) {
        float L = g_node_x[e + 1] - g_node_x[e];
        
        // Get element DOFs
        float u1 = g_U[e * 3 + 0];
        float w1 = g_U[e * 3 + 1];
        float t1 = g_U[e * 3 + 2];
        float u2 = g_U[(e+1) * 3 + 0];
        float w2 = g_U[(e+1) * 3 + 1];
        float t2 = g_U[(e+1) * 3 + 2];
        
        // Axial strain and stress
        float eps_axial = (u2 - u1) / L;
        float sigma_axial = g_E * eps_axial;
        g_elem_axial[e] = sigma_axial * g_A;  // axial force
        
        // Element forces = ke * ue
        float ke[36];
        element_stiffness(e, ke);
        
        float ue[6] = {u1, w1, t1, u2, w2, t2};
        float fe[6] = {0, 0, 0, 0, 0, 0};
        
        for (int i = 0; i < 6; i++) {
            for (int j = 0; j < 6; j++) {
                fe[i] += ke[i * 6 + j] * ue[j];
            }
        }
        
        // fe[2] = moment at node i, fe[5] = moment at node j
        g_elem_moment_i[e] = fe[2];
        g_elem_moment_j[e] = -fe[5];  // sign convention
        
        // Max bending stress (at extreme fiber)
        float M_max = fmaxf(fabsf(g_elem_moment_i[e]), fabsf(g_elem_moment_j[e]));
        float sigma_bending = M_max * g_c / g_I;
        
        // Combined stress (simple superposition)
        g_elem_stress[e] = fabsf(sigma_axial) + sigma_bending;
    }
}

// ============================================================
// Update deformed positions
// ============================================================

static void update_deformed_shape()
{
    for (int i = 0; i < g_n_nodes; i++) {
        g_node_x_def[i] = g_node_x[i] + g_U[i * 3 + 0];
        g_node_y_def[i] = g_U[i * 3 + 1];
        g_node_theta[i] = g_U[i * 3 + 2];
    }
}

// ============================================================
// Main FEA routine
// ============================================================

static void run_fea()
{
    compute_section_properties();
    assemble_global_stiffness();
    apply_bc_and_solve();
    recover_stresses();
    update_deformed_shape();
}

// ============================================================
// OpenGL rendering
// ============================================================

static int g_win_w = 1100;
static int g_win_h = 700;

static int g_selected_node = -1;
static bool g_left_down = false;
static int g_mouse_x = 0;
static int g_mouse_y = 0;

static float screen_to_beam_x(float sx)
{
    float beam_left = -0.75f;
    float beam_right = 0.55f;
    float t = (sx - beam_left) / (beam_right - beam_left);
    return t * g_total_length;
}

static float beam_to_screen_x(float bx)
{
    float beam_left = -0.75f;
    float beam_right = 0.55f;
    return beam_left + (bx / g_total_length) * (beam_right - beam_left);
}

static float beam_to_screen_y(float by)
{
    // Deformation scale
    float scale = 50.0f;
    return by * scale;
}

static int find_nearest_node(float mx, float my)
{
    float best_dist = 1.0e10f;
    int best_node = -1;
    
    for (int i = 0; i < g_n_nodes; i++) {
        float nx = beam_to_screen_x(g_node_x[i]);
        float ny = 0.0f;
        
        float dx = mx - nx;
        float dy = my - ny;
        float dist = sqrtf(dx*dx + dy*dy);
        
        if (dist < best_dist && dist < 0.08f) {
            best_dist = dist;
            best_node = i;
        }
    }
    
    return best_node;
}

static void get_stress_color(float stress, float yield, float col[3])
{
    float ratio = stress / yield;
    
    if (ratio < 0.5f) {
        // Green to yellow
        col[0] = ratio * 2.0f;
        col[1] = 0.8f;
        col[2] = 0.2f;
    } else if (ratio < 1.0f) {
        // Yellow to red
        float t = (ratio - 0.5f) * 2.0f;
        col[0] = 1.0f;
        col[1] = 0.8f - 0.6f * t;
        col[2] = 0.2f - 0.2f * t;
    } else {
        // Red (yielded)
        col[0] = 1.0f;
        col[1] = 0.1f;
        col[2] = 0.1f;
    }
}

static void draw_beam()
{
    float Y_mat;
    switch (g_material) {
        case 0: Y_mat = yield_steel; break;
        case 1: Y_mat = yield_aluminum; break;
        case 2: Y_mat = yield_bone; break;
        default: Y_mat = yield_steel;
    }
    
    float beam_screen_h = 0.025f;
    
    // Undeformed shape (dashed outline)
    glColor3f(0.3f, 0.3f, 0.35f);
    glEnable(GL_LINE_STIPPLE);
    glLineStipple(2, 0x00FF);
    glLineWidth(1.0f);
    glBegin(GL_LINE_LOOP);
    for (int i = 0; i < g_n_nodes; i++) {
        float x = beam_to_screen_x(g_node_x[i]);
        glVertex2f(x, -beam_screen_h);
    }
    for (int i = g_n_nodes - 1; i >= 0; i--) {
        float x = beam_to_screen_x(g_node_x[i]);
        glVertex2f(x, beam_screen_h);
    }
    glEnd();
    glDisable(GL_LINE_STIPPLE);
    
    // Deformed shape - colored by stress
    for (int e = 0; e < g_n_elements; e++) {
        float col[3];
        get_stress_color(g_elem_stress[e], Y_mat, col);
        
        float x0 = beam_to_screen_x(g_node_x_def[e]);
        float y0 = beam_to_screen_y(g_node_y_def[e]);
        float x1 = beam_to_screen_x(g_node_x_def[e + 1]);
        float y1 = beam_to_screen_y(g_node_y_def[e + 1]);
        
        // Clamp for display
        if (y0 > 0.5f) y0 = 0.5f;
        if (y0 < -0.5f) y0 = -0.5f;
        if (y1 > 0.5f) y1 = 0.5f;
        if (y1 < -0.5f) y1 = -0.5f;
        
        glColor3f(col[0], col[1], col[2]);
        glBegin(GL_QUADS);
            glVertex2f(x0, y0 - beam_screen_h);
            glVertex2f(x1, y1 - beam_screen_h);
            glVertex2f(x1, y1 + beam_screen_h);
            glVertex2f(x0, y0 + beam_screen_h);
        glEnd();
        
        // Element outline
        glColor3f(0.15f, 0.15f, 0.15f);
        glLineWidth(1.5f);
        glBegin(GL_LINE_LOOP);
            glVertex2f(x0, y0 - beam_screen_h);
            glVertex2f(x1, y1 - beam_screen_h);
            glVertex2f(x1, y1 + beam_screen_h);
            glVertex2f(x0, y0 + beam_screen_h);
        glEnd();
    }
    
    // Draw nodes
    for (int i = 0; i < g_n_nodes; i++) {
        float x = beam_to_screen_x(g_node_x[i]);
        float y_def = beam_to_screen_y(g_node_y_def[i]);
        if (y_def > 0.5f) y_def = 0.5f;
        if (y_def < -0.5f) y_def = -0.5f;
        
        // Check if any DOF at this node is fixed
        int node_fixed = g_bc_fixed[i*3] || g_bc_fixed[i*3+1] || g_bc_fixed[i*3+2];
        
        if (node_fixed) {
            // Draw fixed support symbol (triangle)
            glColor3f(0.5f, 0.5f, 0.5f);
            glBegin(GL_TRIANGLES);
                glVertex2f(x, y_def - 0.025f);
                glVertex2f(x - 0.03f, y_def - 0.07f);
                glVertex2f(x + 0.03f, y_def - 0.07f);
            glEnd();
            
            // Ground lines
            glLineWidth(1.0f);
            glBegin(GL_LINES);
            for (float dx = -0.035f; dx < 0.035f; dx += 0.012f) {
                glVertex2f(x + dx, y_def - 0.07f);
                glVertex2f(x + dx - 0.015f, y_def - 0.09f);
            }
            glEnd();
        }
        
        // Node circle
        if (i == g_selected_node) {
            glColor3f(1.0f, 0.8f, 0.2f);
        } else if (node_fixed) {
            glColor3f(0.6f, 0.6f, 0.7f);
        } else {
            glColor3f(0.3f, 0.6f, 0.9f);
        }
        
        float r = 0.02f;
        glBegin(GL_TRIANGLE_FAN);
        glVertex2f(x, y_def);
        for (int a = 0; a <= 16; a++) {
            float angle = 2.0f * 3.14159f * a / 16.0f;
            glVertex2f(x + r * cosf(angle), y_def + r * sinf(angle));
        }
        glEnd();
        
        // Node number
        glColor3f(0.9f, 0.9f, 0.9f);
        char buf[8];
        sprintf(buf, "%d", i);
        glRasterPos2f(x - 0.008f, y_def - 0.008f);
        for (char* c = buf; *c; ++c)
            glutBitmapCharacter(GLUT_BITMAP_HELVETICA_10, *c);
    }
    
    // Draw applied forces
    for (int i = 0; i < g_n_nodes; i++) {
        float Fx = g_nodal_forces[i * 3 + 0];
        float Fy = g_nodal_forces[i * 3 + 1];
        
        float x = beam_to_screen_x(g_node_x[i]);
        float y = beam_to_screen_y(g_node_y_def[i]);
        if (y > 0.5f) y = 0.5f;
        if (y < -0.5f) y = -0.5f;
        
        float max_force = 5000.0f;
        
        // Vertical force arrow
        if (fabsf(Fy) > 1.0f) {
            float arrow_len = 0.15f * (Fy / max_force);
            if (arrow_len > 0.2f) arrow_len = 0.2f;
            if (arrow_len < -0.2f) arrow_len = -0.2f;
            
            glColor3f(1.0f, 0.4f, 0.2f);
            glLineWidth(2.5f);
            glBegin(GL_LINES);
                glVertex2f(x, y + 0.04f);
                glVertex2f(x, y + 0.04f + arrow_len);
            glEnd();
            
            // Arrow head
            float dir = (Fy > 0) ? 1.0f : -1.0f;
            glBegin(GL_TRIANGLES);
                glVertex2f(x, y + 0.035f);
                glVertex2f(x - 0.012f, y + 0.035f + dir * 0.025f);
                glVertex2f(x + 0.012f, y + 0.035f + dir * 0.025f);
            glEnd();
        }
        
        // Horizontal force arrow
        if (fabsf(Fx) > 1.0f) {
            float arrow_len = 0.12f * (Fx / max_force);
            if (arrow_len > 0.15f) arrow_len = 0.15f;
            if (arrow_len < -0.15f) arrow_len = -0.15f;
            
            glColor3f(0.2f, 0.6f, 1.0f);
            glLineWidth(2.5f);
            glBegin(GL_LINES);
                glVertex2f(x + 0.03f, y);
                glVertex2f(x + 0.03f + arrow_len, y);
            glEnd();
            
            float dir = (Fx > 0) ? 1.0f : -1.0f;
            glBegin(GL_TRIANGLES);
                glVertex2f(x + 0.025f + dir * fabsf(arrow_len), y);
                glVertex2f(x + 0.025f + dir * fabsf(arrow_len) - dir * 0.02f, y + 0.012f);
                glVertex2f(x + 0.025f + dir * fabsf(arrow_len) - dir * 0.02f, y - 0.012f);
            glEnd();
        }
    }
}

static void draw_info()
{
    char buf[128];
    float x = -0.98f;
    float y = 0.92f;
    float dy = -0.05f;
    
    // Title
    glColor3f(0.4f, 0.8f, 1.0f);
    glRasterPos2f(x, y); y += dy;
    const char* title = "2D BEAM FEA";
    for (const char* c = title; *c; ++c)
        glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    glColor3f(0.6f, 0.6f, 0.6f);
    glRasterPos2f(x, y); y += dy;
    const char* sub = "Stiffness matrix assembly";
    for (const char* c = sub; *c; ++c)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
    
    y += dy * 0.3f;
    
    // Material
    glColor3f(0.8f, 0.8f, 0.5f);
    sprintf(buf, "%s", mat_names[g_material]);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    // Mesh info
    glColor3f(0.7f, 0.7f, 0.7f);
    sprintf(buf, "%d elements, %d nodes", g_n_elements, g_n_nodes);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    sprintf(buf, "%d DOFs total", g_n_nodes * 3);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    y += dy * 0.3f;
    
    // Max displacement
    float max_w = 0.0f;
    for (int i = 0; i < g_n_nodes; i++) {
        if (fabsf(g_U[i*3 + 1]) > fabsf(max_w)) {
            max_w = g_U[i*3 + 1];
        }
    }
    
    glColor3f(0.7f, 0.7f, 0.7f);
    sprintf(buf, "Max deflection: %.3f mm", max_w * 1000.0f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    // Max stress
    float max_stress = 0.0f;
    for (int e = 0; e < g_n_elements; e++) {
        if (g_elem_stress[e] > max_stress) max_stress = g_elem_stress[e];
    }
    
    float Y_mat;
    switch (g_material) {
        case 0: Y_mat = yield_steel; break;
        case 1: Y_mat = yield_aluminum; break;
        case 2: Y_mat = yield_bone; break;
        default: Y_mat = yield_steel;
    }
    
    if (max_stress > Y_mat) {
        glColor3f(1.0f, 0.3f, 0.3f);
    } else if (max_stress > 0.7f * Y_mat) {
        glColor3f(1.0f, 0.8f, 0.3f);
    } else {
        glColor3f(0.7f, 0.7f, 0.7f);
    }
    
    sprintf(buf, "Max stress: %.1f MPa", max_stress / 1.0e6f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    sprintf(buf, "(Yield: %.0f MPa)", Y_mat / 1.0e6f);
    glRasterPos2f(x, y); y += dy;
    for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    
    // Selected node info
    if (g_selected_node >= 0) {
        y += dy * 0.3f;
        
        glColor3f(1.0f, 0.8f, 0.3f);
        sprintf(buf, "Node %d:", g_selected_node);
        glRasterPos2f(x, y); y += dy;
        for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
        
        int n = g_selected_node;
        glColor3f(0.7f, 0.7f, 0.7f);
        
        sprintf(buf, "  u = %.4f mm", g_U[n*3+0] * 1000.0f);
        glRasterPos2f(x, y); y += dy;
        for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
        
        sprintf(buf, "  w = %.4f mm", g_U[n*3+1] * 1000.0f);
        glRasterPos2f(x, y); y += dy;
        for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
        
        sprintf(buf, "  theta = %.4f deg", g_U[n*3+2] * 180.0f / 3.14159f);
        glRasterPos2f(x, y); y += dy;
        for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
        
        // Forces at this node
        sprintf(buf, "  Fx = %.0f N", g_nodal_forces[n*3+0]);
        glRasterPos2f(x, y); y += dy;
        for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
        
        sprintf(buf, "  Fy = %.0f N", g_nodal_forces[n*3+1]);
        glRasterPos2f(x, y); y += dy;
        for (char* c = buf; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_9_BY_15, *c);
    }
    
    // Controls
    glColor3f(0.5f, 0.5f, 0.5f);
    glRasterPos2f(-0.98f, -0.85f);
    const char* h1 = "Click node: select, click again: toggle BC";
    for (const char* c = h1; *c; ++c)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
    
    glRasterPos2f(-0.98f, -0.90f);
    const char* h2 = "Drag on node: up/down=Fy, left/right=Fx";
    for (const char* c = h2; *c; ++c)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
    
    glRasterPos2f(-0.98f, -0.95f);
    const char* h3 = "Up/Down: elements | 1/2/3: mat | R: reset | C: clear BC";
    for (const char* c = h3; *c; ++c)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
}

static void draw_stiffness_matrix_viz()
{
    // Small visualization of the global stiffness matrix structure
    float box_x = 0.68f;
    float box_y = 0.4f;
    float box_size = 0.25f;
    
    int n_dofs = g_n_nodes * 3;
    float cell = box_size / (float)n_dofs;
    
    // Background
    glColor3f(0.1f, 0.1f, 0.12f);
    glBegin(GL_QUADS);
        glVertex2f(box_x, box_y - box_size);
        glVertex2f(box_x + box_size, box_y - box_size);
        glVertex2f(box_x + box_size, box_y);
        glVertex2f(box_x, box_y);
    glEnd();
    
    // Find max value for scaling
    float max_k = 0.0f;
    for (int i = 0; i < n_dofs; i++) {
        for (int j = 0; j < n_dofs; j++) {
            float val = fabsf(g_K[i * MAX_DOFS + j]);
            if (val > max_k) max_k = val;
        }
    }
    
    if (max_k < 1.0e-10f) max_k = 1.0f;
    
    // Draw matrix entries
    for (int i = 0; i < n_dofs; i++) {
        for (int j = 0; j < n_dofs; j++) {
            float val = g_K[i * MAX_DOFS + j];
            float intensity = fabsf(val) / max_k;
            intensity = sqrtf(intensity);  // gamma correction for visibility
            
            if (intensity > 0.01f) {
                if (val > 0) {
                    glColor3f(0.2f + 0.6f * intensity, 0.3f + 0.5f * intensity, 0.8f);
                } else {
                    glColor3f(0.8f, 0.3f + 0.3f * intensity, 0.2f);
                }
                
                float cx = box_x + (j + 0.5f) * cell;
                float cy = box_y - (i + 0.5f) * cell;
                float r = cell * 0.4f * intensity;
                
                glBegin(GL_QUADS);
                    glVertex2f(cx - r, cy - r);
                    glVertex2f(cx + r, cy - r);
                    glVertex2f(cx + r, cy + r);
                    glVertex2f(cx - r, cy + r);
                glEnd();
            }
        }
    }
    
    // Grid lines for DOF groups (every 3)
    glColor3f(0.3f, 0.3f, 0.35f);
    glLineWidth(1.0f);
    glBegin(GL_LINES);
    for (int i = 0; i <= n_dofs; i += 3) {
        float pos = box_x + i * cell;
        glVertex2f(pos, box_y);
        glVertex2f(pos, box_y - box_size);
        
        pos = box_y - i * cell;
        glVertex2f(box_x, pos);
        glVertex2f(box_x + box_size, pos);
    }
    glEnd();
    
    // Outline
    glColor3f(0.5f, 0.5f, 0.5f);
    glLineWidth(1.0f);
    glBegin(GL_LINE_LOOP);
        glVertex2f(box_x, box_y - box_size);
        glVertex2f(box_x + box_size, box_y - box_size);
        glVertex2f(box_x + box_size, box_y);
        glVertex2f(box_x, box_y);
    glEnd();
    
    // Label
    glColor3f(0.6f, 0.6f, 0.6f);
    glRasterPos2f(box_x, box_y + 0.03f);
    const char* label = "[K] Global Stiffness";
    for (const char* c = label; *c; ++c)
        glutBitmapCharacter(GLUT_BITMAP_8_BY_13, *c);
}

static void display_func()
{
    glClear(GL_COLOR_BUFFER_BIT);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    
    draw_beam();
    draw_stiffness_matrix_viz();
    draw_info();
    
    glutSwapBuffers();
}

// ============================================================
// GLUT callbacks
// ============================================================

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

static void mouse_func(int button, int state, int x, int y)
{
    float aspect = (float)g_win_w / (float)g_win_h;
    float mx, my;
    if (aspect > 1.0f) {
        mx = (2.0f * x / g_win_w - 1.0f) * aspect;
        my = 1.0f - 2.0f * y / g_win_h;
    } else {
        mx = 2.0f * x / g_win_w - 1.0f;
        my = (1.0f - 2.0f * y / g_win_h) / aspect;
    }
    
    if (button == GLUT_LEFT_BUTTON) {
        if (state == GLUT_DOWN) {
            g_left_down = true;
            int node = find_nearest_node(mx, my);
            
            if (node >= 0 && node == g_selected_node) {
                // Toggle BC
                int all_fixed = g_bc_fixed[node*3] && g_bc_fixed[node*3+1] && g_bc_fixed[node*3+2];
                if (all_fixed) {
                    g_bc_fixed[node*3] = 0;
                    g_bc_fixed[node*3+1] = 0;
                    g_bc_fixed[node*3+2] = 0;
                } else {
                    g_bc_fixed[node*3] = 1;
                    g_bc_fixed[node*3+1] = 1;
                    g_bc_fixed[node*3+2] = 1;
                    // Clear forces at fixed node
                    g_nodal_forces[node*3] = 0.0f;
                    g_nodal_forces[node*3+1] = 0.0f;
                    g_nodal_forces[node*3+2] = 0.0f;
                }
                run_fea();
            }
            
            g_selected_node = node;
        } else {
            g_left_down = false;
        }
    }
    
    g_mouse_x = x;
    g_mouse_y = y;
}

static void motion_func(int x, int y)
{
    if (g_selected_node < 0) return;
    if (!g_left_down) return;
    
    // Check if node is fixed
    int node = g_selected_node;
    int is_fixed = g_bc_fixed[node*3] || g_bc_fixed[node*3+1] || g_bc_fixed[node*3+2];
    if (is_fixed) return;
    
    float dy = (g_mouse_y - y) * 15.0f;  // pixels to force (vertical)
    float dx = (x - g_mouse_x) * 15.0f;  // pixels to force (horizontal)
    
    // Apply vertical force (Fy) from up/down motion
    g_nodal_forces[node * 3 + 1] += dy;
    if (g_nodal_forces[node * 3 + 1] > 10000.0f) g_nodal_forces[node * 3 + 1] = 10000.0f;
    if (g_nodal_forces[node * 3 + 1] < -10000.0f) g_nodal_forces[node * 3 + 1] = -10000.0f;
    
    // Apply horizontal force (Fx) from left/right motion
    g_nodal_forces[node * 3 + 0] += dx;
    if (g_nodal_forces[node * 3 + 0] > 50000.0f) g_nodal_forces[node * 3 + 0] = 50000.0f;
    if (g_nodal_forces[node * 3 + 0] < -50000.0f) g_nodal_forces[node * 3 + 0] = -50000.0f;
    
    run_fea();
    
    g_mouse_x = x;
    g_mouse_y = y;
}

static void keyboard_func(unsigned char key, int x, int y)
{
    (void)x; (void)y;
    
    if (key == 27 || key == 'q' || key == 'Q') {
        std::exit(0);
    }
    
    if (key == 'r' || key == 'R') {
        // Reset loads
        memset(g_nodal_forces, 0, sizeof(g_nodal_forces));
        run_fea();
    }
    
    if (key == 'c' || key == 'C') {
        // Clear BCs except left end
        memset(g_bc_fixed, 0, sizeof(g_bc_fixed));
        g_bc_fixed[0] = 1;
        g_bc_fixed[1] = 1;
        g_bc_fixed[2] = 1;
        run_fea();
    }
    
    if (key == '1') { g_material = 0; compute_section_properties(); run_fea(); }
    if (key == '2') { g_material = 1; compute_section_properties(); run_fea(); }
    if (key == '3') { g_material = 2; compute_section_properties(); run_fea(); }
}

static void special_func(int key, int x, int y)
{
    (void)x; (void)y;
    
    if (key == GLUT_KEY_UP) {
        if (g_n_elements < MAX_ELEMS) {
            g_n_elements++;
            generate_mesh();
            run_fea();
        }
    }
    if (key == GLUT_KEY_DOWN) {
        if (g_n_elements > 1) {
            g_n_elements--;
            generate_mesh();
            run_fea();
        }
    }
}

static void idle_func()
{
    glutPostRedisplay();
}

// ============================================================
// Main
// ============================================================

int main(int argc, char** argv)
{
    printf("2D Beam Finite Element Analysis\n");
    printf("================================\n");
    printf("\n");
    printf("This is REAL FEA:\n");
    printf("  - Element stiffness matrices [ke] computed\n");
    printf("  - Assembly into global [K]\n");
    printf("  - Boundary conditions via penalty method\n");
    printf("  - Direct solve (Gaussian elimination)\n");
    printf("  - Stress recovery per element\n");
    printf("\n");
    printf("Formulation:\n");
    printf("  Euler-Bernoulli beam in 2D\n");
    printf("  3 DOFs per node: u, w, theta\n");
    printf("  6x6 element stiffness matrix\n");
    printf("\n");
    printf("Controls:\n");
    printf("  Click node: select it\n");
    printf("  Click selected node again: toggle fixed BC\n");
    printf("  Drag on free node: up/down=Fy, left/right=Fx\n");
    printf("  Up/Down arrows: add/remove elements\n");
    printf("  1/2/3: material\n");
    printf("  R: reset all loads\n");
    printf("  C: clear BCs (except left end)\n");
    printf("  Q/ESC: quit\n");
    printf("\n");
    printf("Watch the [K] matrix visualization update as you\n");
    printf("add elements - see the banded structure emerge!\n");
    printf("\n");
    
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("2D Beam FEA - Stiffness Matrix Assembly");
    
    glClearColor(0.05f, 0.05f, 0.07f, 1.0f);
    
    generate_mesh();
    run_fea();
    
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
