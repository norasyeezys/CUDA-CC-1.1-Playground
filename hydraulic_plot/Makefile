# Makefile for Hydraulic Cylinder Simulation
# Target: CUDA Compute Capability 1.1 (Tesla G80/G92)

NVCC = nvcc

# CC 1.1 specific flags
# -arch=sm_11 targets the Tesla architecture
# --use_fast_math is safe here - we're not doing precision-critical work yet
# -O3 for host code optimization
NVCC_FLAGS = -arch=sm_11 -O3 --use_fast_math

# Add these if you have an older CUDA toolkit that complains
# NVCC_FLAGS += -Xcompiler -w

TARGET = cylinder_sim
SRC = cylinder_sim.cu

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(NVCC_FLAGS) -o $@ $<

run: $(TARGET)
	./$(TARGET)

# Output to file for plotting
data: $(TARGET)
	./$(TARGET) > cylinder_data.txt

clean:
	rm -f $(TARGET) cylinder_data.txt

# For debugging - show generated PTX
ptx: $(SRC)
	$(NVCC) $(NVCC_FLAGS) -ptx -o cylinder_sim.ptx $<

.PHONY: all run data clean ptx
