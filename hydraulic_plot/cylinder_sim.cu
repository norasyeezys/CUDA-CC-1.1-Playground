/*
 * Single Hydraulic Cylinder Simulation
 * Target: CUDA Compute Capability 1.1
 * 
 * The fundamental unit for Siegfried's hydraulic actuation system.
 * One cylinder, one load, RK4 integration in single precision.
 * 
 * Dae / 2025
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

/* ============================================================
 * PHYSICAL PARAMETERS
 * All SI units: meters, kg, seconds, Pascals, N
 * ============================================================ */

typedef struct {
    float piston_area;      // A [m^2]
    float piston_mass;      // m [kg] - moving mass
    float damping;          // b [N·s/m] - viscous damping
    float bulk_modulus;     // beta [Pa] - fluid compressibility (~1.4e9 for oil)
    float dead_volume;      // V0 [m^3] - chamber volume at x=0
    float stroke_max;       // maximum piston travel [m]
} CylinderParams;

typedef struct {
    float x;    // piston position [m]
    float v;    // piston velocity [m/s]
    float P;    // chamber pressure [Pa]
} CylinderState;

typedef struct {
    float Q_in;     // volumetric flow rate into chamber [m^3/s]
    float F_load;   // external load force [N] (positive opposes extension)
} CylinderInput;

/* ============================================================
 * DEVICE FUNCTIONS - The Physics
 * ============================================================ */

__device__ float chamber_volume(float x, float V0, float A)
{
    return V0 + A * x;
}

__device__ void compute_derivatives(
    const CylinderState* state,
    const CylinderParams* params,
    const CylinderInput* input,
    float* dx, float* dv, float* dP)
{
    float V = chamber_volume(state->x, params->dead_volume, params->piston_area);
    
    // dx/dt = v
    *dx = state->v;
    
    // dv/dt = (P*A - F_load - b*v) / m
    float F_pressure = state->P * params->piston_area;
    float F_damping = params->damping * state->v;
    *dv = (F_pressure - input->F_load - F_damping) / params->piston_mass;
    
    // dP/dt = (beta / V) * (Q_in - A * v)
    float volume_rate = params->piston_area * state->v;  // volume change from piston motion
    float flow_mismatch = input->Q_in - volume_rate;
    *dP = (params->bulk_modulus / V) * flow_mismatch;
}

/* ============================================================
 * RK4 INTEGRATOR KERNEL
 * Single thread for now - parallelism comes with multiple cylinders
 * ============================================================ */

__global__ void rk4_step_kernel(
    CylinderState* state,
    const CylinderParams* params,
    const CylinderInput* input,
    float dt)
{
    // Only one thread does the work for now
    if (threadIdx.x != 0) return;
    
    CylinderState s = *state;
    CylinderParams p = *params;
    CylinderInput in = *input;
    
    float dx1, dv1, dP1;
    float dx2, dv2, dP2;
    float dx3, dv3, dP3;
    float dx4, dv4, dP4;
    
    CylinderState temp;
    
    // k1 = f(t, y)
    compute_derivatives(&s, &p, &in, &dx1, &dv1, &dP1);
    
    // k2 = f(t + dt/2, y + dt/2 * k1)
    temp.x = s.x + 0.5f * dt * dx1;
    temp.v = s.v + 0.5f * dt * dv1;
    temp.P = s.P + 0.5f * dt * dP1;
    compute_derivatives(&temp, &p, &in, &dx2, &dv2, &dP2);
    
    // k3 = f(t + dt/2, y + dt/2 * k2)
    temp.x = s.x + 0.5f * dt * dx2;
    temp.v = s.v + 0.5f * dt * dv2;
    temp.P = s.P + 0.5f * dt * dP2;
    compute_derivatives(&temp, &p, &in, &dx3, &dv3, &dP3);
    
    // k4 = f(t + dt, y + dt * k3)
    temp.x = s.x + dt * dx3;
    temp.v = s.v + dt * dv3;
    temp.P = s.P + dt * dP3;
    compute_derivatives(&temp, &p, &in, &dx4, &dv4, &dP4);
    
    // y(t+dt) = y(t) + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
    s.x += dt / 6.0f * (dx1 + 2.0f*dx2 + 2.0f*dx3 + dx4);
    s.v += dt / 6.0f * (dv1 + 2.0f*dv2 + 2.0f*dv3 + dv4);
    s.P += dt / 6.0f * (dP1 + 2.0f*dP2 + 2.0f*dP3 + dP4);
    
    // Clamp position to physical limits
    if (s.x < 0.0f) {
        s.x = 0.0f;
        if (s.v < 0.0f) s.v = 0.0f;  // stop at end
    }
    if (s.x > p.stroke_max) {
        s.x = p.stroke_max;
        if (s.v > 0.0f) s.v = 0.0f;
    }
    
    // Pressure can't go negative (cavitation limit - in reality more complex)
    if (s.P < 0.0f) s.P = 0.0f;
    
    *state = s;
}

/* ============================================================
 * HOST CODE
 * ============================================================ */

void print_state(float t, const CylinderState* s)
{
    printf("%8.5f  %10.6f  %10.6f  %12.1f\n", 
           t, s->x * 1000.0f, s->v * 1000.0f, s->P / 1000.0f);
}

int main(int argc, char** argv)
{
    /* 
     * Cylinder sized for Siegfried's arm actuation
     * Rough scale: 25mm bore, 50mm stroke
     */
    CylinderParams h_params;
    h_params.piston_area = 4.91e-4f;    // 25mm diameter -> ~491 mm^2
    h_params.piston_mass = 0.5f;         // 500g moving mass
    h_params.damping = 50.0f;            // moderate damping
    h_params.bulk_modulus = 1.4e9f;      // hydraulic oil
    h_params.dead_volume = 5.0e-6f;      // 5 mL dead volume
    h_params.stroke_max = 0.05f;         // 50mm stroke
    
    CylinderState h_state;
    h_state.x = 0.0f;                    // start at bottom
    h_state.v = 0.0f;                    // at rest
    h_state.P = 1.0e5f;                  // 1 bar initial (atmospheric)
    
    CylinderInput h_input;
    h_input.Q_in = 0.0f;                 // will vary
    h_input.F_load = 0.0f;               // will vary
    
    // Allocate device memory
    CylinderState* d_state;
    CylinderParams* d_params;
    CylinderInput* d_input;
    
    cudaMalloc((void**)&d_state, sizeof(CylinderState));
    cudaMalloc((void**)&d_params, sizeof(CylinderParams));
    cudaMalloc((void**)&d_input, sizeof(CylinderInput));
    
    cudaMemcpy(d_params, &h_params, sizeof(CylinderParams), cudaMemcpyHostToDevice);
    cudaMemcpy(d_state, &h_state, sizeof(CylinderState), cudaMemcpyHostToDevice);
    
    // Simulation parameters
    float dt = 1.0e-5f;          // 10 microsecond timestep (stiff system!)
    float t_end = 0.1f;          // 100ms simulation
    int steps_per_output = 100;  // output every 1ms
    
    printf("# Single Hydraulic Cylinder Simulation\n");
    printf("# Bore: 25mm, Stroke: 50mm, Mass: 500g\n");
    printf("# Scenario: Step input of 10 mL/s flow at t=0, then 500N load at t=50ms\n");
    printf("#\n");
    printf("# t[s]      x[mm]       v[mm/s]     P[kPa]\n");
    printf("# ------------------------------------------------\n");
    
    float t = 0.0f;
    int step = 0;
    
    print_state(t, &h_state);
    
    while (t < t_end) {
        // Update inputs based on time
        // Scenario: flow step at t=0, load step at t=50ms
        if (t < 0.001f) {
            h_input.Q_in = 0.0f;         // brief delay
        } else {
            h_input.Q_in = 1.0e-5f;      // 10 mL/s flow
        }
        
        if (t >= 0.05f) {
            h_input.F_load = 500.0f;     // 500N load kicks in at 50ms
        } else {
            h_input.F_load = 0.0f;
        }
        
        cudaMemcpy(d_input, &h_input, sizeof(CylinderInput), cudaMemcpyHostToDevice);
        
        // Run one RK4 step on GPU
        rk4_step_kernel<<<1, 1>>>(d_state, d_params, d_input, dt);
        
        t += dt;
        step++;
        
        // Periodic output
        if (step % steps_per_output == 0) {
            cudaMemcpy(&h_state, d_state, sizeof(CylinderState), cudaMemcpyDeviceToHost);
            print_state(t, &h_state);
        }
    }
    
    // Final state
    cudaMemcpy(&h_state, d_state, sizeof(CylinderState), cudaMemcpyDeviceToHost);
    printf("#\n# Final state: x=%.3f mm, v=%.3f mm/s, P=%.1f kPa\n",
           h_state.x * 1000.0f, h_state.v * 1000.0f, h_state.P / 1000.0f);
    
    // Cleanup
    cudaFree(d_state);
    cudaFree(d_params);
    cudaFree(d_input);
    
    return 0;
}
