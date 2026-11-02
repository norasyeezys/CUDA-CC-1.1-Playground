// pd_dir_sweep.cu
//
// Massive sweep of direction-dependent PD gains for a single joint.
// CC1.1-friendly, console-only CUDA program.
//
// One thread = one (Kp_forward, Kd_forward) combo.
// Reverse-side gains are fixed ratios of forward gains:
//   Kp_reverse = ratio_p * Kp_forward
//   Kd_reverse = ratio_d * Kd_forward
//
// Dynamics (unit inertia I):
//   theta'' = (tau_pd + tau_g) / I
//
//   err = theta_target - theta
//   vel = omega
//   ev  = err * vel
//
//   if (ev > 0)   // moving toward the target
//       Kp = Kp_forward
//       Kd = Kd_forward
//   else          // moving away / rebounding / drifting
//       Kp = Kp_reverse
//       Kd = Kd_reverse
//
//   tau_pd = Kp * err - Kd * vel
//   tau_g  = -gravity_scale * sin(theta)
//
// Integration: semi-implicit Euler.
//
// Score per config:
//   overshoot_true = max(|err|) - |initial_err|, clamped >= 0
//   score = overshoot_true + 0.5 * tail_amp + 0.1 * settling_time
//   +1000 if never settles.
//
// Build:
//   nvcc -arch=sm_11 pd_dir_sweep.cu -o pd_dir_sweep
//
// Run:
//   ./pd_dir_sweep

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                        \
                    cudaGetErrorString(err), __FILE__, __LINE__);              \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

// -------------------- Device kernel --------------------

__global__ void dirPdSweepKernel(
    int   nConfigs,
    int   nKp, int nKd,
    float Kp_f_min, float dKp_f,
    float Kd_f_min, float dKd_f,
    float ratio_Kp_rev,
    float ratio_Kd_rev,
    float inertia_I,
    float gravity_scale,
    float theta_target,
    float theta0,
    float omega0,
    float dt,
    int   nSteps,
    float settle_eps,
    int   settle_window,
    int   tail_start_step,
    float *overshoot_out,
    float *settling_time_out,
    float *tail_amp_out,
    float *score_out)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nConfigs) return;

    // Map flat index -> (iKp, iKd)
    int iKp = idx % nKp;
    int iKd = idx / nKp;

    // Forward-side gains
    float Kp_forward = Kp_f_min + dKp_f * (float)iKp;
    float Kd_forward = Kd_f_min + dKd_f * (float)iKd;

    // Reverse-side gains
    float Kp_reverse = ratio_Kp_rev * Kp_forward;
    float Kd_reverse = ratio_Kd_rev * Kd_forward;

    // Initial state
    float theta = theta0;
    float omega = omega0;

    float initial_err = theta0 - theta_target;
    float abs_initial_err = fabsf(initial_err);

    float max_abs_err   = fabsf(initial_err);
    float tail_max_err  = 0.0f;

    int   settle_counter = 0;
    int   settle_step    = -1;

    for (int step = 0; step < nSteps; ++step) {
        float err = theta_target - theta;
        float vel = omega;

        float ev = err * vel;

        // Direction-sensitive gains
        float Kp = (ev > 0.0f) ? Kp_forward : Kp_reverse;
        float Kd = (ev > 0.0f) ? Kd_forward : Kd_reverse;

        float tau_pd = Kp * err - Kd * vel;
        float tau_g  = -gravity_scale * sinf(theta);
        float tau    = tau_pd + tau_g;

        float alpha = tau / inertia_I;

        // Semi-implicit Euler
        omega += alpha * dt;
        theta += omega * dt;

        float err_now     = theta - theta_target;
        float abs_err_now = fabsf(err_now);

        if (abs_err_now > max_abs_err) {
            max_abs_err = abs_err_now;
        }

        // Tail amplitude in the late window
        if (step >= tail_start_step) {
            if (abs_err_now > tail_max_err) {
                tail_max_err = abs_err_now;
            }
        }

        // Settling detection: consecutive steps with |err| < settle_eps
        if (abs_err_now < settle_eps) {
            settle_counter++;
            if (settle_counter >= settle_window && settle_step < 0) {
                settle_step = step - settle_window + 1;
            }
        } else {
            settle_counter = 0;
        }
    }

    // "True" overshoot: extra beyond initial error
    float overshoot_true = max_abs_err - abs_initial_err;
    if (overshoot_true < 0.0f) overshoot_true = 0.0f;

    overshoot_out[idx] = overshoot_true;
    tail_amp_out[idx]  = tail_max_err;

    float settling_time;
    if (settle_step >= 0) {
        settling_time = dt * (float)settle_step;
    } else {
        settling_time = -1.0f;
    }
    settling_time_out[idx] = settling_time;

    // Score: smaller is better
    float score = overshoot_true + 0.5f * tail_max_err;
    if (settling_time > 0.0f) {
        score += 0.1f * settling_time;
    } else {
        score += 1000.0f; // never settled
    }

    score_out[idx] = score;
}

// -------------------- Host side --------------------

int main(int argc, char **argv)
{
    // ----- Parameter grid -----
    // You can tweak these ranges however you like.
    const int   nKp = 32;
    const int   nKd = 32;
    const int   nConfigs = nKp * nKd;

    const float Kp_f_min = 10.0f;
    const float Kp_f_max = 300.0f;

    const float Kd_f_min = 0.5f;
    const float Kd_f_max = 25.0f;

    // Reverse gains as ratios of forward gains:
    const float ratio_Kp_rev = 2.0f;  // reverse side stiffer
    const float ratio_Kd_rev = 5.0f;  // reverse side more heavily damped

    const float inertia_I     = 1.0f; // normalized inertia
    const float gravity_scale = 5.0f; // gravity torque scale

    // Angles in degrees for readability
    const float theta_target_deg = 0.0f;
    const float theta0_deg       = 40.0f; // initial raised angle

    const float deg2rad = 3.14159265358979323846f / 180.0f;
    const float theta_target = theta_target_deg * deg2rad;
    const float theta0       = theta0_deg       * deg2rad;
    const float omega0       = 0.0f;

    // Integration parameters
    const float dt     = 0.001f; // 1 ms
    const int   nSteps = 4000;   // 4 seconds

    // Settling criteria
    const float settle_eps_deg = 0.5f;              // within 0.5 degrees
    const float settle_eps     = settle_eps_deg * deg2rad;
    const float min_settle_time = 0.2f;             // must stay settled for 0.2s
    const int   settle_window   = (int)(min_settle_time / dt);

    // Tail window: last portion of simulation
    const float tail_window_time = 1.0f; // last 1 second
    int tail_window_steps = (int)(tail_window_time / dt);
    if (tail_window_steps > nSteps) tail_window_steps = nSteps;
    const int tail_start_step = nSteps - tail_window_steps;

    // Precompute steps for forward Kp/Kd
    float dKp_f = 0.0f;
    float dKd_f = 0.0f;
    if (nKp > 1) dKp_f = (Kp_f_max - Kp_f_min) / (float)(nKp - 1);
    if (nKd > 1) dKd_f = (Kd_f_max - Kd_f_min) / (float)(nKd - 1);

    // ----- Allocate host memory for outputs -----
    float *h_overshoot     = (float*)malloc(nConfigs * sizeof(float));
    float *h_settling_time = (float*)malloc(nConfigs * sizeof(float));
    float *h_tail_amp      = (float*)malloc(nConfigs * sizeof(float));
    float *h_score         = (float*)malloc(nConfigs * sizeof(float));

    if (!h_overshoot || !h_settling_time || !h_tail_amp || !h_score) {
        fprintf(stderr, "Host malloc failed\n");
        return EXIT_FAILURE;
    }

    // ----- Allocate device memory -----
    float *d_overshoot     = NULL;
    float *d_settling_time = NULL;
    float *d_tail_amp      = NULL;
    float *d_score         = NULL;

    CUDA_CHECK(cudaMalloc((void**)&d_overshoot,     nConfigs * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_settling_time, nConfigs * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_tail_amp,      nConfigs * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_score,         nConfigs * sizeof(float)));

    // ----- Launch kernel -----
    int threadsPerBlock = 256;
    int blocks = (nConfigs + threadsPerBlock - 1) / threadsPerBlock;

    dirPdSweepKernel<<<blocks, threadsPerBlock>>>(
        nConfigs,
        nKp, nKd,
        Kp_f_min, dKp_f,
        Kd_f_min, dKd_f,
        ratio_Kp_rev,
        ratio_Kd_rev,
        inertia_I,
        gravity_scale,
        theta_target,
        theta0,
        omega0,
        dt,
        nSteps,
        settle_eps,
        settle_window,
        tail_start_step,
        d_overshoot,
        d_settling_time,
        d_tail_amp,
        d_score
    );

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // ----- Copy results back -----
    CUDA_CHECK(cudaMemcpy(h_overshoot,     d_overshoot,     nConfigs * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_settling_time, d_settling_time, nConfigs * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_tail_amp,      d_tail_amp,      nConfigs * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_score,         d_score,         nConfigs * sizeof(float), cudaMemcpyDeviceToHost));

    // ----- Find best config -----
    int   best_idx   = 0;
    float best_score = h_score[0];

    for (int i = 1; i < nConfigs; ++i) {
        if (h_score[i] < best_score) {
            best_score = h_score[i];
            best_idx   = i;
        }
    }

    int best_iKp = best_idx % nKp;
    int best_iKd = best_idx / nKp;

    float best_Kp_f = Kp_f_min + dKp_f * (float)best_iKp;
    float best_Kd_f = Kd_f_min + dKd_f * (float)best_iKd;
    float best_Kp_r = ratio_Kp_rev * best_Kp_f;
    float best_Kd_r = ratio_Kd_rev * best_Kd_f;

    float best_over_true = h_overshoot[best_idx];
    float best_settl     = h_settling_time[best_idx];
    float best_tail      = h_tail_amp[best_idx];

    // ----- Print summary -----
    printf("=== Directional PD Sweep Results ===\n");
    printf("Grid: nKp = %d, nKd = %d, total configs = %d\n", nKp, nKd, nConfigs);
    printf("Forward Kp range: [%.3f, %.3f]\n", Kp_f_min, Kp_f_max);
    printf("Forward Kd range: [%.3f, %.3f]\n", Kd_f_min, Kd_f_max);
    printf("Reverse gain ratios: Kp_rev = %.3f * Kp_f, Kd_rev = %.3f * Kd_f\n",
           ratio_Kp_rev, ratio_Kd_rev);
    printf("Time step dt = %.6f, steps = %d (total %.3f s)\n", dt, nSteps, dt * (float)nSteps);
    printf("Settle eps = %.4f rad (%.3f deg), window = %d steps\n",
           settle_eps, settle_eps / deg2rad, settle_window);
    printf("Tail window: last %d steps (%.3f s)\n",
           nSteps - tail_start_step,
           (nSteps - tail_start_step) * dt);

    printf("\n--- Best configuration (minimal score) ---\n");
    printf("Index: %d (iKp = %d, iKd = %d)\n", best_idx, best_iKp, best_iKd);
    printf("Forward side:\n");
    printf("  Kp_f = %.3f\n", best_Kp_f);
    printf("  Kd_f = %.3f\n", best_Kd_f);
    printf("Reverse side:\n");
    printf("  Kp_r = %.3f\n", best_Kp_r);
    printf("  Kd_r = %.3f\n", best_Kd_r);
    printf("Overshoot (true, rad) = %.6f (%.4f deg)\n",
           best_over_true, best_over_true / deg2rad);
    printf("Tail amp (rad)        = %.6f (%.4f deg)\n",
           best_tail, best_tail / deg2rad);
    printf("Settling time         = %.6f s\n", best_settl);
    printf("Score                 = %.6f\n", best_score);

    // Sample some configs
    printf("\n--- Sample of first 10 configurations ---\n");
    int sampleCount = (nConfigs < 10) ? nConfigs : 10;
    for (int i = 0; i < sampleCount; ++i) {
        int iKp = i % nKp;
        int iKd = i / nKp;
        float Kp_f = Kp_f_min + dKp_f * (float)iKp;
        float Kd_f = Kd_f_min + dKd_f * (float)iKd;
        float Kp_r = ratio_Kp_rev * Kp_f;
        float Kd_r = ratio_Kd_rev * Kd_f;
        printf("#%4d: Kp_f=%.3f  Kd_f=%.3f  Kp_r=%.3f  Kd_r=%.3f"
               "  over=%.5f  tail=%.5f  settle=%.5f  score=%.5f\n",
               i, Kp_f, Kd_f, Kp_r, Kd_r,
               h_overshoot[i],
               h_tail_amp[i],
               h_settling_time[i],
               h_score[i]);
    }

    // ----- Cleanup -----
    CUDA_CHECK(cudaFree(d_overshoot));
    CUDA_CHECK(cudaFree(d_settling_time));
    CUDA_CHECK(cudaFree(d_tail_amp));
    CUDA_CHECK(cudaFree(d_score));

    free(h_overshoot);
    free(h_settling_time);
    free(h_tail_amp);
    free(h_score);

    return 0;
}

