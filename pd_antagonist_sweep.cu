// pd_antagonist_sweep.cu
// Massive PD + antagonist sweep for a single joint
// CC1.1–compatible: simple math, no fancy features.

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

__global__ void pdAntagonistSweepKernel(
    int   nConfigs,
    int   nKp, int nKd,
    float Kp1_min, float dKp1,
    float Kd1_min, float dKd1,
    float antagonistic_ratio_p,
    float antagonistic_ratio_d,
    float inertia_I,
    float gravity_scale,
    float theta_target,
    float theta_rest,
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

    // Agonist gains
    float Kp1 = Kp1_min + dKp1 * (float)iKp;
    float Kd1 = Kd1_min + dKd1 * (float)iKd;

    // Antagonist gains as ratios
    float Kp2 = antagonistic_ratio_p * Kp1;
    float Kd2 = antagonistic_ratio_d * Kd1;

    // Initial state
    float theta = theta0;
    float omega = omega0;

    float max_err      = fabsf(theta - theta_target);
    float tail_max_err = 0.0f;

    int   settle_counter = 0;
    int   settle_step    = -1;

    for (int step = 0; step < nSteps; ++step) {
        // Errors relative to each "muscle"'s preferred angle
        float err_target = theta_target - theta; // agonist
        float err_rest   = theta_rest   - theta; // antagonist

        // Torques
        float tau1 = Kp1 * err_target - Kd1 * omega;
        float tau2 = Kp2 * err_rest   - Kd2 * omega;
        float tau_g = -gravity_scale * sinf(theta);

        float tau = tau1 + tau2 + tau_g;

        // Dynamics: semi-implicit Euler
        float alpha = tau / inertia_I;
        omega += alpha * dt;
        theta += omega * dt;

        float err = theta - theta_target;
        float abs_err = fabsf(err);

        // Global max error (overshoot)
        if (abs_err > max_err) {
            max_err = abs_err;
        }

        // Track error near the end of the simulation (tail amplitude)
        if (step >= tail_start_step) {
            if (abs_err > tail_max_err) {
                tail_max_err = abs_err;
            }
        }

        // Settling detection:
        // consecutive steps where |error| < settle_eps
        if (abs_err < settle_eps) {
            settle_counter++;
            if (settle_counter >= settle_window && settle_step < 0) {
                settle_step = step - settle_window + 1;
            }
        } else {
            settle_counter = 0;
        }
    }

    overshoot_out[idx] = max_err;

    float settling_time;
    if (settle_step >= 0) {
        settling_time = dt * (float)settle_step;
    } else {
        settling_time = -1.0f;
    }
    settling_time_out[idx] = settling_time;

    tail_amp_out[idx] = tail_max_err;

    // Simple score: smaller is better.
    // Penalize not settling very heavily.
    float score = max_err + 0.5f * tail_max_err;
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
    // You can tweak these ranges as you like.
    const int   nKp = 64;
    const int   nKd = 64;
    const int   nConfigs = nKp * nKd;

    const float Kp1_min = 10.0f;
    const float Kp1_max = 400.0f;
    const float Kd1_min = 0.1f;
    const float Kd1_max = 30.0f;

    const float antagonistic_ratio_p = 0.4f; // Kp2 = 0.4 * Kp1
    const float antagonistic_ratio_d = 0.8f; // Kd2 = 0.8 * Kd1

    const float inertia_I     = 1.0f;   // normalized inertia
    const float gravity_scale = 5.0f;   // strength of gravity torque

    // Target and rest angles (radians)
    const float theta_target_deg = 0.0f;    // final desired angle
    const float theta_rest_deg   = -10.0f;  // antagonist prefers slightly down
    const float theta0_deg       = 40.0f;   // initial angle (raised)

    const float deg2rad = 3.14159265358979323846f / 180.0f;
    const float theta_target = theta_target_deg * deg2rad;
    const float theta_rest   = theta_rest_deg   * deg2rad;
    const float theta0       = theta0_deg       * deg2rad;
    const float omega0       = 0.0f;

    // Integration parameters
    const float dt     = 0.001f; // 1 ms
    const int   nSteps = 4000;   // 4 seconds

    // Settling criteria
    const float settle_eps_deg = 0.5f;               // within 0.5 degrees
    const float settle_eps     = settle_eps_deg * deg2rad;
    const float min_settle_time = 0.2f;              // must stay settled for 0.2s
    const int   settle_window   = (int)(min_settle_time / dt);

    // Tail window: last portion of simulation to measure residual motion
    const float tail_window_time = 1.0f; // last 1 second
    int tail_window_steps = (int)(tail_window_time / dt);
    if (tail_window_steps > nSteps) tail_window_steps = nSteps;
    const int tail_start_step = nSteps - tail_window_steps;

    // Precompute steps for Kp/Kd
    float dKp1 = 0.0f;
    float dKd1 = 0.0f;
    if (nKp > 1) dKp1 = (Kp1_max - Kp1_min) / (float)(nKp - 1);
    if (nKd > 1) dKd1 = (Kd1_max - Kd1_min) / (float)(nKd - 1);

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

    pdAntagonistSweepKernel<<<blocks, threadsPerBlock>>>(
        nConfigs,
        nKp, nKd,
        Kp1_min, dKp1,
        Kd1_min, dKd1,
        antagonistic_ratio_p,
        antagonistic_ratio_d,
        inertia_I,
        gravity_scale,
        theta_target,
        theta_rest,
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

    float best_Kp1 = Kp1_min + dKp1 * (float)best_iKp;
    float best_Kd1 = Kd1_min + dKd1 * (float)best_iKd;
    float best_Kp2 = antagonistic_ratio_p * best_Kp1;
    float best_Kd2 = antagonistic_ratio_d * best_Kd1;

    float best_over  = h_overshoot[best_idx];
    float best_settl = h_settling_time[best_idx];
    float best_tail  = h_tail_amp[best_idx];

    // ----- Print summary -----
    printf("=== PD + Antagonist Sweep Results ===\n");
    printf("Grid: nKp = %d, nKd = %d, total configs = %d\n", nKp, nKd, nConfigs);
    printf("Kp1 range: [%.3f, %.3f]\n", Kp1_min, Kp1_max);
    printf("Kd1 range: [%.3f, %.3f]\n", Kd1_min, Kd1_max);
    printf("Antagonist ratios: Kp2 = %.3f * Kp1, Kd2 = %.3f * Kd1\n",
           antagonistic_ratio_p, antagonistic_ratio_d);
    printf("Time step dt = %.6f, steps = %d (total %.3f s)\n", dt, nSteps, dt * (float)nSteps);
    printf("Settle eps = %.4f rad (%.3f deg), window = %d steps\n",
           settle_eps, settle_eps / deg2rad, settle_window);
    printf("Tail window: last %d steps (%.3f s)\n",
           nSteps - tail_start_step,
           (nSteps - tail_start_step) * dt);

    printf("\n--- Best configuration (minimal score) ---\n");
    printf("Index: %d (iKp = %d, iKd = %d)\n", best_idx, best_iKp, best_iKd);
    printf("Kp1 (agonist)   = %.3f\n", best_Kp1);
    printf("Kd1 (agonist)   = %.3f\n", best_Kd1);
    printf("Kp2 (antagonist)= %.3f\n", best_Kp2);
    printf("Kd2 (antagonist)= %.3f\n", best_Kd2);
    printf("Overshoot (rad) = %.6f (%.4f deg)\n",
           best_over, best_over / deg2rad);
    printf("Tail amp (rad)  = %.6f (%.4f deg)\n",
           best_tail, best_tail / deg2rad);
    printf("Settling time   = %.6f s\n", best_settl);
    printf("Score           = %.6f\n", best_score);

    // Optionally print a few sample entries to inspect the field.
    printf("\n--- Sample of first 10 configurations ---\n");
    int sampleCount = (nConfigs < 10) ? nConfigs : 10;
    for (int i = 0; i < sampleCount; ++i) {
        int iKp = i % nKp;
        int iKd = i / nKp;
        float Kp1 = Kp1_min + dKp1 * (float)iKp;
        float Kd1 = Kd1_min + dKd1 * (float)iKd;
        printf("#%4d: Kp1=%.3f  Kd1=%.3f  over=%.5f  tail=%.5f  settle=%.5f  score=%.5f\n",
               i, Kp1, Kd1,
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

