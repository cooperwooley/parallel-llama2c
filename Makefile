# No -march=native and no -ffast-math on purpose: every backend must stay
# bit-identical to the sequential one (the SIMD build opts in to its own flags and is checked separately).
CXX      ?= g++
CC       ?= gcc
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -pthread

BUILD := build

.PHONY: all seq thr simd ref stream tsan test clean cuda test-cuda clean-cuda
all: seq thr simd

# --- project binaries -------------------------------------------------------
seq: $(BUILD)/llama_seq
$(BUILD)/llama_seq: src/llama_seq.cpp src/common.h src/numa.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ $<

thr: $(BUILD)/llama_thr
$(BUILD)/llama_thr: src/llama_thr.cpp src/pool_backend.h src/thread_pool.h src/affinity.h src/common.h src/numa.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ $<

# -ffp-contract=off: GCC defaults to contracting a*b+c into FMAs once -mfma is
# on. That would also fuse the scalar serial code (rmsnorm, RoPE, SwiGLU,
# attention, ...), so the only difference from seq would no longer be the
# explicit matmul intrinsics. With contraction off, FMAs come only from them.
simd: $(BUILD)/llama_simd
$(BUILD)/llama_simd: src/llama_simd.cpp src/pool_backend.h src/thread_pool.h src/affinity.h src/common.h src/numa.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -mavx2 -mfma -ffp-contract=off -o $@ $<

# --- GPU (optional, not part of `all`) ---------------------------------------
# Host code is compiled by $(CXX); only cuda_kernels.cu needs nvcc, which also
# does the final link (it adds cudart). On the Mill: `module load cuda`, then
# `make cuda`. Without a system toolkit point CUDA_HOME at one (bin/nvcc).
# CUDA_ARCH is a list of SM numbers; the default is every one of 70 80 86 90 that
# this nvcc can still target (CUDA 13 dropped sm_70), plus PTX for the newest.
CUDA_HOME ?=
NVCC      ?= $(if $(CUDA_HOME),$(CUDA_HOME)/bin/nvcc,nvcc)
CUDA_ARCH ?= $(filter 70 80 86 90,$(patsubst sm_%,%,$(shell $(NVCC) --list-gpu-code 2>/dev/null)))
CUDA_GENCODE = $(foreach a,$(CUDA_ARCH),-gencode arch=compute_$(a),code=sm_$(a)) \
               -gencode arch=compute_$(lastword $(CUDA_ARCH)),code=compute_$(lastword $(CUDA_ARCH))
NVCCFLAGS ?= -O3 -std=c++17 -ccbin $(CXX) -Xcompiler -Wall,-Wextra

cuda: $(BUILD)/llama_cuda
$(BUILD)/llama_cuda: $(BUILD)/llama_cuda.o $(BUILD)/cuda_kernels.o
	$(NVCC) -ccbin $(CXX) -o $@ $^
$(BUILD)/llama_cuda.o: src/llama_cuda.cpp src/cuda_kernels.h src/common.h src/numa.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -c -o $@ $<
$(BUILD)/cuda_kernels.o: src/cuda_kernels.cu src/cuda_kernels.h | $(BUILD)
	$(if $(strip $(CUDA_ARCH)),,$(error nvcc not found or it supports none of sm_70/80/86/90; set CUDA_HOME or CUDA_ARCH))
	$(NVCC) $(NVCCFLAGS) $(CUDA_GENCODE) -c -o $@ $<

clean-cuda:
	rm -f $(BUILD)/llama_cuda $(BUILD)/llama_cuda.o $(BUILD)/cuda_kernels.o

# --- reference and micro-benchmarks -----------------------------------------
# Unmodified upstream run.c, plain -O3, no OpenMP.
ref: $(BUILD)/run_ref
$(BUILD)/run_ref: third_party/llama2c/run.c | $(BUILD)
	$(CC) -O3 -o $@ $< -lm

stream: $(BUILD)/stream
$(BUILD)/stream: bench/stream.cpp src/affinity.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ $<

# --- tests --------------------------------------------------------------------
test: seq ref thr simd
	tests/test_correctness.sh

# Needs a GPU: greedy tokens of llama_cuda vs llama_seq.
test-cuda: seq cuda
	tests/test_cuda.sh

# ThreadSanitizer run of the thread pool: both sync modes, a --bench run
# that opens many fork-join regions, and the first-touch weight copy. Any
# report aborts (halt_on_error) with exit code 66, which fails the target. TSAN maps shadow memory at fixed
# addresses; if it dies at start-up with a memory-mapping error (some WSL2 /
# high-entropy-ASLR kernels), run it under `setarch $(uname -m) -R` instead
# (set TSAN_RUN="setarch $(uname -m) -R"). Not needed on the dev WSL2 box.
TSAN_RUN ?=
TSAN_ENV  = TSAN_OPTIONS="halt_on_error=1 exitcode=66"
TSAN_ARGS = models/stories15M.bin -z models/tokenizer.bin -t 0 -i "Once upon a time"
tsan: $(BUILD)/llama_thr_tsan
	$(TSAN_ENV) $(TSAN_RUN) $< $(TSAN_ARGS) -n 48 --tokens --threads 4 --sync spin > /dev/null
	$(TSAN_ENV) $(TSAN_RUN) $< $(TSAN_ARGS) -n 48 --tokens --threads 4 --sync cv > /dev/null
	$(TSAN_ENV) $(TSAN_RUN) $< $(TSAN_ARGS) -n 16 --bench --runs 1 --warmup 0 --threads 3 > /dev/null
	$(TSAN_ENV) $(TSAN_RUN) $< $(TSAN_ARGS) -n 16 --tokens --threads 4 --pin --weights first-touch > /dev/null
	@echo "tsan: clean"
$(BUILD)/llama_thr_tsan: src/llama_thr.cpp src/pool_backend.h src/thread_pool.h src/affinity.h src/common.h src/numa.h | $(BUILD)
	$(CXX) -O1 -g -fsanitize=thread -std=c++17 -Wall -Wextra -pthread -o $@ $<

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)
