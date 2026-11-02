// rheinland_cuda_gl.cu
//
// Late Antique Rhineland terrain visualization using CUDA + OpenGL.
// Reconstructs ~400 AD tribal territories, terrain, and forest cover
// from historical settlement data.
//
// Origin: Xanten (Colonia Ulpia Traiana) at (0,0)
// Coordinates: East +X, West -X, North +Y, South -Y
// Units: kilometers
//
// Build (two-step, CC 1.1 compatible):
//
//   nvcc -arch=sm_11 -c rheinland_cuda_gl.cu -o rheinland_cuda_gl.o
//   g++ rheinland_cuda_gl.o -o rheinland_cuda_gl \
//       -L/usr/local/cuda/lib64 -lcudart \
//       -lGL -lGLU -lglut
//
// Run:
//   export LIBGL_ALWAYS_INDIRECT=0
//   ./rheinland_cuda_gl
//
// Controls:
//   Q / ESC : quit
//   W/S     : tilt up/down
//   A/D     : rotate left/right
//   Z/X     : zoom in/out
//   T       : toggle tribal territories / forest probability
//   R       : toggle Rhine river overlay

#include <cstdio>
#include <cstdlib>
#include <cmath>

#include <GL/gl.h>
#include <GL/glu.h>
#include <GL/glut.h>

#include <cuda_runtime.h>

// ============================================================================
// Grid configuration
// ============================================================================

#define GRID_NX 256
#define GRID_NY 256
#define GRID_N  (GRID_NX * GRID_NY)

// World bounds (km from Xanten origin)
static const float WORLD_X_MIN = -280.0f;  // West (past Arras)
static const float WORLD_X_MAX =  300.0f;  // East (past Braunschweig)
static const float WORLD_Y_MIN = -680.0f;  // South (past Lyon)
static const float WORLD_Y_MAX =  180.0f;  // North (past Bremen)

// Height scaling for visualization
static const float HEIGHT_SCALE = 1.5f;

// ============================================================================
// Settlement data structures
// ============================================================================

struct Settlement {
    float x;      // km East of Xanten
    float y;      // km North of Xanten
    float z;      // elevation (km)
    int   tribe;  // 1=Ripuarian, 2=Alemannic/Burg, 3=Salian, 4=Saxon, 5=Gaul, 0=modern
};

// Tribe IDs
// Note: Saxons (4) had tribal territories but no urbanized settlements in ~400 AD.
// Their "landmarks" (Münster, Paderborn, etc.) are Carolingian-era foundations.
// They're used for territorial Voronoi but NOT for forest clearing calculations.
#define TRIBE_RIPUARIAN  1
#define TRIBE_ALEMANNIC  2
#define TRIBE_SALIAN     3
#define TRIBE_SAXON      4
#define TRIBE_GAUL       5
#define TRIBE_MODERN     0

// ============================================================================
// Settlement database (~80 points from your MATLAB)
// ============================================================================

#define N_SETTLEMENTS 77

static Settlement h_settlements[N_SETTLEMENTS] = {
    // --- Ripuarian Franks (Lower Rhine) ---
    {   0.00f,    0.00f, 0.029f, TRIBE_RIPUARIAN },  // Xanten (origin)
    {  21.52f,  -25.90f, 0.031f, TRIBE_RIPUARIAN },  // Duisburg
    {  35.23f,  -81.20f, 0.037f, TRIBE_RIPUARIAN },  // Cologne
    {  44.82f, -103.51f, 0.060f, TRIBE_RIPUARIAN },  // Bonn
    {  16.30f,  -51.50f, 0.040f, TRIBE_RIPUARIAN },  // Neuss
    {  -6.10f,  -83.10f, 0.083f, TRIBE_RIPUARIAN },  // Jülich
    {  14.00f, -108.50f, 0.180f, TRIBE_RIPUARIAN },  // Zülpich (Tolbiacum)
    { -25.50f,  -99.30f, 0.225f, TRIBE_RIPUARIAN },  // Aachen
    {  65.70f, -137.40f, 0.060f, TRIBE_RIPUARIAN },  // Andernach
    {  78.80f, -145.90f, 0.064f, TRIBE_RIPUARIAN },  // Koblenz
    {  11.50f,  -37.70f, 0.037f, TRIBE_RIPUARIAN },  // Krefeld-Gellep
    {  53.80f, -121.10f, 0.060f, TRIBE_RIPUARIAN },  // Remagen
    {  26.30f,  -63.50f, 0.045f, TRIBE_RIPUARIAN },  // Dormagen

    // --- Upper Rhine / Alemannic-Burgundian ---
    { 126.00f, -185.50f, 0.132f, TRIBE_ALEMANNIC },  // Mainz
    { 132.10f, -226.50f, 0.105f, TRIBE_ALEMANNIC },  // Worms
    {  12.90f, -213.30f, 0.137f, TRIBE_ALEMANNIC },  // Trier
    { 137.60f, -261.60f, 0.092f, TRIBE_ALEMANNIC },  // Speyer
    {  90.10f, -344.40f, 0.144f, TRIBE_ALEMANNIC },  // Strasbourg
    {  78.70f, -457.30f, 0.261f, TRIBE_ALEMANNIC },  // Basel
    { 144.70f, -477.70f, 0.408f, TRIBE_ALEMANNIC },  // Zürich
    { 188.60f, -446.00f, 0.405f, TRIBE_ALEMANNIC },  // Konstanz
    { -21.40f, -608.20f, 0.373f, TRIBE_ALEMANNIC },  // Geneva
    {-111.90f, -657.10f, 0.197f, TRIBE_ALEMANNIC },  // Lyon
    { -29.60f, -493.10f, 0.307f, TRIBE_ALEMANNIC },  // Besançon
    { -97.30f, -483.70f, 0.245f, TRIBE_ALEMANNIC },  // Dijon
    { -19.00f, -283.60f, 0.182f, TRIBE_ALEMANNIC },  // Metz
    {-149.00f, -525.10f, 0.320f, TRIBE_ALEMANNIC },  // Autun
    {  87.60f, -460.20f, 0.275f, TRIBE_ALEMANNIC },  // Augst

    // --- Salian Franks (Coastal/Low Countries) ---
    { -41.50f,   19.80f, 0.029f, TRIBE_SALIAN },  // Nijmegen
    { -92.10f,   47.10f, 0.005f, TRIBE_SALIAN },  // Utrecht
    { -52.70f,  -90.80f, 0.049f, TRIBE_SALIAN },  // Maastricht
    { -68.40f,  -98.80f, 0.101f, TRIBE_SALIAN },  // Tongeren
    {-212.20f, -118.20f, 0.024f, TRIBE_SALIAN },  // Tournai
    {-222.80f, -165.90f, 0.078f, TRIBE_SALIAN },  // Cambrai
    {-184.80f, -152.20f, 0.149f, TRIBE_SALIAN },  // Bavay
    {-254.40f, -153.20f, 0.072f, TRIBE_SALIAN },  // Arras
    {-141.90f,  -49.80f, 0.008f, TRIBE_SALIAN },  // Antwerp

    // --- Saxons ---
    {  81.30f,   32.90f, 0.061f, TRIBE_SAXON },  // Münster
    { 110.50f,   68.20f, 0.063f, TRIBE_SAXON },  // Osnabrück
    { 159.70f,    5.80f, 0.155f, TRIBE_SAXON },  // Paderborn
    { 166.50f,  -23.80f, 0.330f, TRIBE_SAXON },  // Eresburg
    { 170.60f,   69.30f, 0.042f, TRIBE_SAXON },  // Minden
    { 153.90f,   49.80f, 0.065f, TRIBE_SAXON },  // Herford
    { 192.90f,  139.90f, 0.020f, TRIBE_SAXON },  // Verden
    { 162.80f,  157.20f, 0.015f, TRIBE_SAXON },  // Bremen
    { 242.80f,   54.30f, 0.081f, TRIBE_SAXON },  // Hildesheim
    { 282.30f,   67.00f, 0.075f, TRIBE_SAXON },  // Braunschweig

    // --- Romanized Gauls ---
    {-167.10f, -268.20f, 0.130f, TRIBE_GAUL },  // Reims
    {-216.60f, -254.40f, 0.055f, TRIBE_GAUL },  // Soissons
    {-219.40f, -386.20f, 0.135f, TRIBE_GAUL },  // Sens

    // --- Modern cities (for terrain interpolation only) ---
    {-106.80f,   78.00f, -0.020f, TRIBE_MODERN },  // Amsterdam
    { 213.40f, -536.00f,  0.594f, TRIBE_MODERN },  // Chur
    {  22.30f,  -48.90f,  0.063f, TRIBE_MODERN },  // Düsseldorf
    {  30.60f,   61.70f,  0.042f, TRIBE_MODERN },  // Enschede
    { 154.50f, -173.20f,  0.118f, TRIBE_MODERN },  // Frankfurt
    {  96.00f, -408.30f,  0.278f, TRIBE_MODERN },  // Freiburg
    {-188.80f,  -68.20f,  0.007f, TRIBE_MODERN },  // Ghent
    { 239.20f,  -14.00f,  0.150f, TRIBE_MODERN },  // Göttingen
    { 226.50f,   78.90f,  0.055f, TRIBE_MODERN },  // Hanover
    { 153.30f, -252.50f,  0.114f, TRIBE_MODERN },  // Heidelberg
    { 134.80f, -296.10f,  0.115f, TRIBE_MODERN },  // Karlsruhe
    { 209.10f,  -39.50f,  0.167f, TRIBE_MODERN },  // Kassel
    { -21.60f,   13.50f,  0.015f, TRIBE_MODERN },  // Kleve
    {  12.50f, -573.00f,  0.542f, TRIBE_MODERN },  // Lausanne
    {-234.30f, -115.60f,  0.047f, TRIBE_MODERN },  // Lille
    { -22.10f, -228.80f,  0.313f, TRIBE_MODERN },  // Luxembourg
    { 139.10f, -242.60f,  0.097f, TRIBE_MODERN },  // Mannheim
    {  61.10f, -436.00f,  0.239f, TRIBE_MODERN },  // Mulhouse
    { -18.40f, -331.20f,  0.230f, TRIBE_MODERN },  // Nancy
    {-136.30f,   28.60f,  0.000f, TRIBE_MODERN },  // Rotterdam
    {  37.70f, -270.20f,  0.230f, TRIBE_MODERN },  // Saarbrücken
    { 151.20f, -441.90f,  0.403f, TRIBE_MODERN },  // Schaffhausen
    { 188.60f, -321.90f,  0.245f, TRIBE_MODERN },  // Stuttgart
    {-148.50f,   44.90f,  0.001f, TRIBE_MODERN },  // The Hague
    { 244.20f, -363.60f,  0.478f, TRIBE_MODERN },  // Ulm
    {-209.50f, -616.60f,  0.255f, TRIBE_MODERN },  // Vichy
    { 241.80f, -208.80f,  0.177f, TRIBE_MODERN },  // Würzburg
};

// Rhine river trajectory (21 points)
#define N_RHINE 21

static float h_rhine[N_RHINE][3] = {
    {-136.30f,   28.60f, 0.000f },  // Rotterdam
    { -41.50f,   19.80f, 0.029f },  // Nijmegen
    {   0.00f,    0.00f, 0.029f },  // Xanten
    {  21.52f,  -25.90f, 0.031f },  // Duisburg
    {  22.30f,  -48.90f, 0.063f },  // Düsseldorf
    {  26.30f,  -63.50f, 0.045f },  // Dormagen
    {  35.23f,  -81.20f, 0.037f },  // Cologne
    {  44.82f, -103.51f, 0.060f },  // Bonn
    {  53.80f, -121.10f, 0.060f },  // Remagen
    {  65.70f, -137.40f, 0.060f },  // Andernach
    {  78.80f, -145.90f, 0.064f },  // Koblenz
    { 126.00f, -185.50f, 0.132f },  // Mainz
    { 132.10f, -226.50f, 0.105f },  // Worms
    { 139.10f, -242.60f, 0.097f },  // Mannheim
    { 137.60f, -261.60f, 0.092f },  // Speyer
    { 134.80f, -296.10f, 0.115f },  // Karlsruhe
    {  90.10f, -344.40f, 0.144f },  // Strasbourg
    {  78.70f, -457.30f, 0.261f },  // Basel
    {  87.60f, -460.20f, 0.275f },  // Augst
    { 151.20f, -441.90f, 0.403f },  // Schaffhausen
    { 213.40f, -536.00f, 0.594f },  // Chur
};

// ============================================================================
// Device memory
// ============================================================================

static float *d_settlements = NULL;  // N_SETTLEMENTS * 4 floats (x, y, z, tribe)
static float *d_height      = NULL;  // GRID_N floats
static float *d_forest      = NULL;  // GRID_N floats
static int   *d_tribe       = NULL;  // GRID_N ints

// Host memory for rendering
static float *h_height = NULL;
static float *h_forest = NULL;
static int   *h_tribe  = NULL;

// ============================================================================
// Rendering state
// ============================================================================

static int   g_win_w       = 1024;
static int   g_win_h       = 768;
static float g_cam_rot_x   = 55.0f;
static float g_cam_rot_y   = -30.0f;
static float g_cam_dist    = 3.5f;
static int   g_show_tribes = 1;      // 1 = tribal territories, 0 = forest prob
static int   g_show_rhine  = 1;      // toggle Rhine overlay
static int   g_show_xanten = 1;      // toggle Xanten marker

// Tribal colors (matches your MATLAB colormap)
static float g_tribe_colors[6][3] = {
    { 0.3f, 0.3f, 0.3f },  // 0 = modern (gray, shouldn't appear)
    { 0.2f, 0.4f, 1.0f },  // 1 = Ripuarian (blue)
    { 1.0f, 0.5f, 0.2f },  // 2 = Alemannic/Burgundian (orange)
    { 1.0f, 0.9f, 0.2f },  // 3 = Salian (yellow)
    { 0.6f, 0.2f, 0.8f },  // 4 = Saxon (purple)
    { 0.6f, 0.8f, 0.2f },  // 5 = Romanized Gauls (olive)
};

// ============================================================================
// CUDA error checking
// ============================================================================

#define CUDA_SAFE_CALL(call)                                                 \
    do {                                                                     \
        cudaError_t err = call;                                              \
        if (err != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n",                 \
                    (int)err, cudaGetErrorString(err), __FILE__, __LINE__);  \
            std::exit(EXIT_FAILURE);                                         \
        }                                                                    \
    } while (0)

// ============================================================================
// CUDA kernels
// ============================================================================

// Inverse Distance Weighting for terrain height
__global__ void kernel_idw_height(const float *settlements,
                                  int n_settlements,
                                  float *height,
                                  int nx, int ny,
                                  float x_min, float x_max,
                                  float y_min, float y_max)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix >= nx || iy >= ny) return;

    int idx = iy * nx + ix;

    // Grid point in world coordinates
    float gx = x_min + (x_max - x_min) * (float)ix / (float)(nx - 1);
    float gy = y_min + (y_max - y_min) * (float)iy / (float)(ny - 1);

    float z_sum = 0.0f;
    float w_sum = 0.0f;

    for (int k = 0; k < n_settlements; ++k) {
        float sx = settlements[k * 4 + 0];
        float sy = settlements[k * 4 + 1];
        float sz = settlements[k * 4 + 2];

        float dx = gx - sx;
        float dy = gy - sy;
        float d2 = dx * dx + dy * dy + 1.0f;  // epsilon to avoid singularity

        // Quartic falloff (1/d^4) for smoother interpolation
        float w = 1.0f / (d2 * d2);
        z_sum += w * sz;
        w_sum += w;
    }

    height[idx] = z_sum / w_sum;
}

// Forest probability: distance from settlements + altitude band preference
__global__ void kernel_forest_prob(const float *settlements,
                                   int n_settlements,
                                   const float *height,
                                   float *forest,
                                   int nx, int ny,
                                   float x_min, float x_max,
                                   float y_min, float y_max)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix >= nx || iy >= ny) return;

    int idx = iy * nx + ix;

    float gx = x_min + (x_max - x_min) * (float)ix / (float)(nx - 1);
    float gy = y_min + (y_max - y_min) * (float)iy / (float)(ny - 1);

    // Find minimum distance to any tribal settlement (not modern helper cities or Saxon landmarks)
    // Saxon "cities" are Carolingian-era, not 400 AD clearings
    float d_min = 1e9f;
    for (int k = 0; k < n_settlements; ++k) {
        int tribe = (int)settlements[k * 4 + 3];
        if (tribe == 0) continue;  // skip modern cities
        if (tribe == 4) continue;  // skip Saxon landmarks (not urbanized in 400 AD)

        float sx = settlements[k * 4 + 0];
        float sy = settlements[k * 4 + 1];

        float dx = gx - sx;
        float dy = gy - sy;
        float d = sqrtf(dx * dx + dy * dy);

        if (d < d_min) d_min = d;
    }

    // Distance-based forest probability
    float r_clear  = 30.0f;   // km: inside this, mostly cleared farmland
    float r_forest = 120.0f;  // km: beyond this, mostly forest

    float p = (d_min - r_clear) / (r_forest - r_clear);
    if (p < 0.0f) p = 0.0f;
    if (p > 1.0f) p = 1.0f;

    // Favor mid-altitudes for heavy forest (bell curve around z=0.4 km)
    float z = height[idx];
    float midband = expf(-((z - 0.4f) * (z - 0.4f)) / (2.0f * 0.15f * 0.15f));
    p = p * midband;

    forest[idx] = p;
}

// Tribal territory assignment (Voronoi)
__global__ void kernel_tribal_voronoi(const float *settlements,
                                      int n_settlements,
                                      int *tribe_map,
                                      int nx, int ny,
                                      float x_min, float x_max,
                                      float y_min, float y_max)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix >= nx || iy >= ny) return;

    int idx = iy * nx + ix;

    float gx = x_min + (x_max - x_min) * (float)ix / (float)(nx - 1);
    float gy = y_min + (y_max - y_min) * (float)iy / (float)(ny - 1);

    // Find nearest tribal settlement
    float d_min = 1e9f;
    int nearest_tribe = 0;

    for (int k = 0; k < n_settlements; ++k) {
        int tribe = (int)settlements[k * 4 + 3];
        if (tribe == 0) continue;  // skip modern cities

        float sx = settlements[k * 4 + 0];
        float sy = settlements[k * 4 + 1];

        float dx = gx - sx;
        float dy = gy - sy;
        float d2 = dx * dx + dy * dy;

        if (d2 < d_min) {
            d_min = d2;
            nearest_tribe = tribe;
        }
    }

    tribe_map[idx] = nearest_tribe;
}

// ============================================================================
// Initialization
// ============================================================================

static void init_cuda()
{
    printf("Initializing CUDA...\n");

    // Allocate host arrays
    h_height = (float*)std::malloc(GRID_N * sizeof(float));
    h_forest = (float*)std::malloc(GRID_N * sizeof(float));
    h_tribe  = (int*)std::malloc(GRID_N * sizeof(int));

    if (!h_height || !h_forest || !h_tribe) {
        fprintf(stderr, "Host allocation failed\n");
        std::exit(1);
    }

    // Allocate device arrays
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_settlements, N_SETTLEMENTS * 4 * sizeof(float)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_height, GRID_N * sizeof(float)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_forest, GRID_N * sizeof(float)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_tribe,  GRID_N * sizeof(int)));

    // Pack settlements into flat array [x, y, z, tribe] for device
    float *h_settle_flat = (float*)std::malloc(N_SETTLEMENTS * 4 * sizeof(float));
    for (int i = 0; i < N_SETTLEMENTS; ++i) {
        h_settle_flat[i * 4 + 0] = h_settlements[i].x;
        h_settle_flat[i * 4 + 1] = h_settlements[i].y;
        h_settle_flat[i * 4 + 2] = h_settlements[i].z;
        h_settle_flat[i * 4 + 3] = (float)h_settlements[i].tribe;
    }

    CUDA_SAFE_CALL(cudaMemcpy(d_settlements, h_settle_flat,
                              N_SETTLEMENTS * 4 * sizeof(float),
                              cudaMemcpyHostToDevice));
    std::free(h_settle_flat);

    // Launch kernels
    dim3 block(16, 16, 1);
    dim3 grid((GRID_NX + block.x - 1) / block.x,
              (GRID_NY + block.y - 1) / block.y,
              1);

    printf("Computing terrain (IDW interpolation)...\n");
    kernel_idw_height<<<grid, block>>>(d_settlements, N_SETTLEMENTS,
                                       d_height, GRID_NX, GRID_NY,
                                       WORLD_X_MIN, WORLD_X_MAX,
                                       WORLD_Y_MIN, WORLD_Y_MAX);
    CUDA_SAFE_CALL(cudaGetLastError());

    printf("Computing forest probability...\n");
    kernel_forest_prob<<<grid, block>>>(d_settlements, N_SETTLEMENTS,
                                        d_height, d_forest,
                                        GRID_NX, GRID_NY,
                                        WORLD_X_MIN, WORLD_X_MAX,
                                        WORLD_Y_MIN, WORLD_Y_MAX);
    CUDA_SAFE_CALL(cudaGetLastError());

    printf("Computing tribal territories...\n");
    kernel_tribal_voronoi<<<grid, block>>>(d_settlements, N_SETTLEMENTS,
                                           d_tribe, GRID_NX, GRID_NY,
                                           WORLD_X_MIN, WORLD_X_MAX,
                                           WORLD_Y_MIN, WORLD_Y_MAX);
    CUDA_SAFE_CALL(cudaGetLastError());

    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    // Copy results to host
    CUDA_SAFE_CALL(cudaMemcpy(h_height, d_height, GRID_N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_SAFE_CALL(cudaMemcpy(h_forest, d_forest, GRID_N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_SAFE_CALL(cudaMemcpy(h_tribe,  d_tribe,  GRID_N * sizeof(int),   cudaMemcpyDeviceToHost));

    printf("GPU computation complete.\n");
}

// ============================================================================
// OpenGL rendering
// ============================================================================

static void setup_projection()
{
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();

    float aspect = (g_win_h > 0) ? (float)g_win_w / (float)g_win_h : 1.0f;
    gluPerspective(45.0, aspect, 0.1, 50.0);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
}

static void display_func()
{
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    glTranslatef(0.0f, 0.0f, -g_cam_dist);
    glRotatef(g_cam_rot_x, 1.0f, 0.0f, 0.0f);
    glRotatef(g_cam_rot_y, 0.0f, 1.0f, 0.0f);

    glEnable(GL_DEPTH_TEST);
    glShadeModel(GL_SMOOTH);

    // Normalize world coords to [-1, 1] for display
    float x_range = WORLD_X_MAX - WORLD_X_MIN;
    float y_range = WORLD_Y_MAX - WORLD_Y_MIN;
    float max_range = (x_range > y_range) ? x_range : y_range;

    // Draw terrain mesh
    for (int iy = 0; iy < GRID_NY - 1; ++iy) {
        glBegin(GL_TRIANGLE_STRIP);
        for (int ix = 0; ix < GRID_NX; ++ix) {
            for (int dy = 0; dy <= 1; ++dy) {
                int jy = iy + dy;
                int idx = jy * GRID_NX + ix;

                // World position
                float wx = WORLD_X_MIN + x_range * (float)ix / (float)(GRID_NX - 1);
                float wy = WORLD_Y_MIN + y_range * (float)jy / (float)(GRID_NY - 1);
                float wz = h_height[idx];

                // Normalized display coords (negate X so East is right)
                float dx = -(2.0f * (wx - WORLD_X_MIN) / max_range - 1.0f);
                float dz = 2.0f * (wy - WORLD_Y_MIN) / max_range - 1.0f;
                float dh = wz * HEIGHT_SCALE;

                // Color by tribe or forest
                float r, g, b;
                if (g_show_tribes) {
                    int t = h_tribe[idx];
                    if (t < 0 || t > 5) t = 0;
                    r = g_tribe_colors[t][0];
                    g = g_tribe_colors[t][1];
                    b = g_tribe_colors[t][2];

                    // Darken by height for depth cue
                    float shade = 0.6f + 0.4f * (wz / 0.6f);
                    if (shade > 1.0f) shade = 1.0f;
                    if (shade < 0.4f) shade = 0.4f;
                    r *= shade;
                    g *= shade;
                    b *= shade;
                } else {
                    // Forest probability: green (forest) to tan (cleared)
                    float f = h_forest[idx];
                    r = 0.9f * (1.0f - f) + 0.1f * f;
                    g = 0.8f * (1.0f - f) + 0.5f * f;
                    b = 0.5f * (1.0f - f) + 0.2f * f;
                }

                glColor3f(r, g, b);
                glVertex3f(dx, dh, dz);
            }
        }
        glEnd();
    }

    // Draw Rhine river
    if (g_show_rhine) {
        glLineWidth(4.0f);
        glBegin(GL_LINE_STRIP);
        glColor3f(0.2f, 0.7f, 1.0f);  // cyan
        for (int i = 0; i < N_RHINE; ++i) {
            float wx = h_rhine[i][0];
            float wy = h_rhine[i][1];
            float wz = h_rhine[i][2];

            float dx = -(2.0f * (wx - WORLD_X_MIN) / max_range - 1.0f);
            float dz = 2.0f * (wy - WORLD_Y_MIN) / max_range - 1.0f;
            float dh = wz * HEIGHT_SCALE + 0.01f;  // slight offset above terrain

            glVertex3f(dx, dh, dz);
        }
        glEnd();
    }

    // Mark Xanten (origin) - Colonia Ulpia Traiana
    if (g_show_xanten) {
        glPointSize(10.0f);
        glBegin(GL_POINTS);
        glColor3f(1.0f, 0.2f, 0.2f);  // red
        float xan_dx = -(2.0f * (0.0f - WORLD_X_MIN) / max_range - 1.0f);
        float xan_dz = 2.0f * (0.0f - WORLD_Y_MIN) / max_range - 1.0f;
        float xan_dh = 0.029f * HEIGHT_SCALE + 0.02f;
        glVertex3f(xan_dx, xan_dh, xan_dz);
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
        // Cleanup
        if (h_height) { std::free(h_height); h_height = NULL; }
        if (h_forest) { std::free(h_forest); h_forest = NULL; }
        if (h_tribe)  { std::free(h_tribe);  h_tribe  = NULL; }
        if (d_settlements) { cudaFree(d_settlements); d_settlements = NULL; }
        if (d_height) { cudaFree(d_height); d_height = NULL; }
        if (d_forest) { cudaFree(d_forest); d_forest = NULL; }
        if (d_tribe)  { cudaFree(d_tribe);  d_tribe  = NULL; }
        cudaDeviceReset();
        std::exit(0);
    }

    // Camera controls
    if (key == 'w' || key == 'W') g_cam_rot_x -= 3.0f;
    if (key == 's' || key == 'S') g_cam_rot_x += 3.0f;
    if (key == 'a' || key == 'A') g_cam_rot_y -= 3.0f;
    if (key == 'd' || key == 'D') g_cam_rot_y += 3.0f;
    if (key == 'z' || key == 'Z') g_cam_dist  -= 0.15f;
    if (key == 'x' || key == 'X') g_cam_dist  += 0.15f;

    // Toggle tribal territories / forest
    if (key == 't' || key == 'T') {
        g_show_tribes = !g_show_tribes;
        printf("Display mode: %s\n", g_show_tribes ? "Tribal territories" : "Forest probability");
    }

    // Toggle Rhine
    if (key == 'r' || key == 'R') {
        g_show_rhine = !g_show_rhine;
        printf("Rhine overlay: %s\n", g_show_rhine ? "ON" : "OFF");
    }

    // Toggle Xanten marker
    if (key == 'e' || key == 'E') {
        g_show_xanten = !g_show_xanten;
        printf("Xanten marker: %s\n", g_show_xanten ? "ON" : "OFF");
    }

    glutPostRedisplay();
}

static void idle_func()
{
    // Static visualization - just redraw occasionally for smoothness
    glutPostRedisplay();
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char **argv)
{
    printf("==============================================\n");
    printf("  Rheinland Terrain Visualization (CC 1.1)\n");
    printf("  Late Antique tribal territories, ~400 AD\n");
    printf("==============================================\n");
    printf("\n");
    printf("Grid: %d x %d (%d cells)\n", GRID_NX, GRID_NY, GRID_N);
    printf("World bounds: [%.0f, %.0f] x [%.0f, %.0f] km\n",
           WORLD_X_MIN, WORLD_X_MAX, WORLD_Y_MIN, WORLD_Y_MAX);
    printf("Settlements: %d total (40 urbanized tribal, 10 Saxon landmarks, 27 modern)\n",
           N_SETTLEMENTS);
    printf("\n");
    printf("Controls:\n");
    printf("  Q / ESC : quit\n");
    printf("  W/S     : tilt up/down\n");
    printf("  A/D     : rotate left/right\n");
    printf("  Z/X     : zoom in/out\n");
    printf("  T       : toggle tribal / forest view\n");
    printf("  R       : toggle Rhine\n");
    printf("  E       : toggle Xanten marker\n");
    printf("\n");

    // Init GLUT
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH);
    glutInitWindowSize(g_win_w, g_win_h);
    glutCreateWindow("Rheinland ~400 AD (CUDA + OpenGL, CC 1.1)");

    glClearColor(0.02f, 0.02f, 0.05f, 1.0f);
    setup_projection();

    // Init CUDA
    CUDA_SAFE_CALL(cudaSetDevice(0));
    init_cuda();

    // Callbacks
    glutDisplayFunc(display_func);
    glutReshapeFunc(reshape_func);
    glutKeyboardFunc(keyboard_func);
    glutIdleFunc(idle_func);

    glutMainLoop();
    return 0;
}
