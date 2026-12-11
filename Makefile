# No -march=native and no -ffast-math on purpose: every backend must stay
# bit-identical to the sequential one (the SIMD build opts in to its own flags).
CXX      ?= g++
CC       ?= gcc
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -pthread

BUILD := build

.PHONY: all seq ref stream test clean
all: seq

# --- project binaries -------------------------------------------------------
seq: $(BUILD)/llama_seq
$(BUILD)/llama_seq: src/llama_seq.cpp src/common.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ $<

# Add further backends here, following the pattern above, e.g.
#   thr:  build/llama_thr  from src/llama_thr.cpp src/thread_pool.h src/common.h
#   simd: build/llama_simd from src/llama_simd.cpp src/common.h, extra flags -mavx2 -mfma
# and append them to the .PHONY list and the `test` prerequisites.

# --- reference and micro-benchmarks -----------------------------------------
# Unmodified upstream run.c, plain -O3, no OpenMP.
ref: $(BUILD)/run_ref
$(BUILD)/run_ref: third_party/llama2c/run.c | $(BUILD)
	$(CC) -O3 -o $@ $< -lm

stream: $(BUILD)/stream
$(BUILD)/stream: bench/stream.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ $<

# --- tests --------------------------------------------------------------------
test: seq ref
	tests/test_correctness.sh

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)
