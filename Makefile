NVCC       := nvcc
ARCH       := sm_86
NVCC_FLAGS := -O3 -arch=$(ARCH) -std=c++14 -lineinfo -Icommon --ptxas-options=-v
LDFLAGS    := -lcublas
RUN_ENV    := LD_LIBRARY_PATH=/usr/lib/wsl/lib
NCU        := /usr/local/NVIDIA-Nsight-Compute-2026.4/ncu

BUILD_DIR  := build
PROBLEMS   := \
	01_elementwise_vec_add \
	02_transpose \
	03_reduce_sum \
	04_softmax \
	05_layernorm \
	06_rmsnorm \
	07_fused_activations \
	08_gemm_fp32 \
	09_gemm_fp16_tc \
	10_rope \
	11_flash_attention \
	12_flash_decoding_kv_cache \
	13_fused_cross_entropy \
	14_dequant_gemv_int4

P          ?= 01_elementwise_vec_add
SOL        ?= 0
ARGS       ?=

ifeq ($(SOL),1)
KERNEL_SRC := solutions/$(P)/kernel.cu
TARGET_BIN := $(BUILD_DIR)/$(P)_sol
else
KERNEL_SRC := problems/$(P)/kernel.cu
TARGET_BIN := $(BUILD_DIR)/$(P)
endif

.PHONY: help probe build run ptx ncu build-all build-solutions test-solutions clean

help:
	@echo "Targets:"
	@echo "  make probe                             Build & run GPU roofline probe"
	@echo "  make build P=<prob> [SOL=1]            Build starter (or solution with SOL=1)"
	@echo "  make run P=<prob> [SOL=1] [ARGS=...]   Build & run problem"
	@echo "  make ptx P=<prob> [SOL=1]              Inspect ptxas regs/SMEM and SASS stats"
	@echo "  make ncu P=<prob> [SOL=1] [ARGS=...]   Run Nsight Compute"
	@echo "  make build-all                         Compile all 14 starter harnesses"
	@echo "  make build-solutions                   Compile all 14 reference solutions"
	@echo "  make test-solutions                    Compile & verify all 14 solutions on GPU"
	@echo "  make clean                             Remove build directory"

probe:
	@mkdir -p $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) tools/device_probe.cu -o $(BUILD_DIR)/device_probe $(LDFLAGS)
	$(RUN_ENV) ./$(BUILD_DIR)/device_probe

build:
	@mkdir -p $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -Iproblems/$(P) problems/$(P)/main.cu $(KERNEL_SRC) -o $(TARGET_BIN) $(LDFLAGS)

run: build
	$(RUN_ENV) ./$(TARGET_BIN) $(ARGS)

ptx: build
	@echo "=== SASS Instruction Summary ($(TARGET_BIN)) ==="
	@cuobjdump --dump-sass $(TARGET_BIN) | grep -E "Function :|LDG|STG|LDS|STS|HMMA|FFMA|SHFL|LDGSTS|LDSM" | head -n 80

ncu: build
	$(RUN_ENV) $(NCU) --set full ./$(TARGET_BIN) $(ARGS)

build-all:
	@mkdir -p $(BUILD_DIR)
	@for p in $(PROBLEMS); do \
		echo ">>> Building starter: $$p"; \
		$(NVCC) -O3 -arch=$(ARCH) -std=c++14 -lineinfo -Icommon -Iproblems/$$p \
			problems/$$p/main.cu problems/$$p/kernel.cu -o $(BUILD_DIR)/$$p $(LDFLAGS) || exit 1; \
	done
	@echo "All 14 starters compiled cleanly."

build-solutions:
	@mkdir -p $(BUILD_DIR)
	@for p in $(PROBLEMS); do \
		echo ">>> Building solution: $$p"; \
		$(NVCC) -O3 -arch=$(ARCH) -std=c++14 -lineinfo -Icommon -Iproblems/$$p \
			problems/$$p/main.cu solutions/$$p/kernel.cu -o $(BUILD_DIR)/$${p}_sol $(LDFLAGS) || exit 1; \
	done
	@echo "All 14 solutions compiled cleanly."

test-solutions: build-solutions
	@for p in $(PROBLEMS); do \
		echo "========================================"; \
		echo ">>> Testing solution: $$p (all versions)"; \
		$(RUN_ENV) ./$(BUILD_DIR)/$${p}_sol --all-versions --iters 10 --warmup 3 || exit 1; \
	done
	@echo "ALL 14 SOLUTIONS PASSED!"

clean:
	rm -rf $(BUILD_DIR)
