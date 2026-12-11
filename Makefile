# No -march=native and no -ffast-math on purpose: every backend must stay
# bit-identical to the sequential one (the SIMD build opts in to its own flags).
CXX      ?= g++
CC       ?= gcc
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -pthread

BUILD := build

.PHONY: all seq thr ref stream tsan test clean
all: seq thr

# --- project binaries -------------------------------------------------------
seq: $(BUILD)/llama_seq
$(BUILD)/llama_seq: src/llama_seq.cpp src/common.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ $<

thr: $(BUILD)/llama_thr
$(BUILD)/llama_thr: src/llama_thr.cpp src/thread_pool.h src/common.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ $<

# Add further backends here, following the pattern above, e.g.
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
test: seq ref thr
	tests/test_correctness.sh

# ThreadSanitizer run of the thread pool: both sync modes, plus a --bench run
# that opens many fork-join regions. Any report aborts (halt_on_error) with
# exit code 66, which fails the target. TSAN maps shadow memory at fixed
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
	@echo "tsan: clean"
$(BUILD)/llama_thr_tsan: src/llama_thr.cpp src/thread_pool.h src/common.h | $(BUILD)
	$(CXX) -O1 -g -fsanitize=thread -std=c++17 -Wall -Wextra -pthread -o $@ $<

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)
