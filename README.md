# parallel-llama2c

Parallel inference for tiny LLaMA-2-architecture models (TinyStories 15M/42M/110M),
built on Andrej Karpathy's [llama2.c](https://github.com/karpathy/llama2.c) (MIT).
Term project for COMP_SCI 5802 (Intro to Parallel Programming & Algorithms), Missouri S&T, Fall 2026.

| Binary | What it is |
|---|---|
| `build/llama_seq`  | sequential baseline (C++ port of `run.c`, no OpenMP) |
| `build/llama_thr`  | persistent `std::thread` pool: matmul rows and attention heads split statically |
| `build/llama_simd` | `llama_thr` + AVX2/FMA dot product |
| `build/llama_cuda` | optional CUDA build: weights and KV cache stay on the GPU, one kernel chain per token (`make cuda`) |
| `build/stream`     | STREAM-style triad/read bandwidth benchmark (roofline ceiling) |

All implementations share the serial code (`src/common.h`); only the matmul/attention
backends differ. `llama_thr` is bit-identical to `llama_seq`, and greedy decoding
produces the same tokens for every implementation (`make test`).

## Build and test

```sh
scripts/download_models.sh        # models/ (≈ 670 MB) + tokenizer
make                              # build/llama_seq llama_thr llama_simd
make test                         # token-for-token checks vs upstream run.c and seq
make tsan                         # ThreadSanitizer run of the thread pool
```

Requires a C++17 compiler (GCC ≥ 8) on Linux; `llama_simd` needs AVX2 + FMA.

## Run

```sh
build/llama_thr models/stories42M.bin -t 0 -i "Once upon a time" --threads 8
build/llama_thr models/stories42M.bin -t 0 -i "Once upon a time" --threads 8 --bench --pin
```

Options beyond upstream's (`-t -p -s -n -i -z`): `--threads N`, `--pin` (one thread per
physical core, SMT siblings last), `--sync spin|cv`, `--bench [--runs 5 --warmup 1]`
(CSV `impl,model,threads,run,tok_per_s`, decode time only), `--profile`, `--tokens`,
`--weights mmap|interleave|first-touch` (where the weights live: the memory-mapped file, or a
copy whose pages are interleaved over the NUMA nodes or first-touched by the thread that
computes those rows; `llama_thr`/`llama_simd` only), and `--numa-report FILE` (append the
NUMA node of every weight page to a CSV).

## Experiments on the Mill

On a login node (compute nodes may not have internet access):

```sh
git clone https://github.com/cooperwooley/parallel-llama2c.git
cd parallel-llama2c
scripts/download_models.sh
sinfo -s                                   # partitions your account may use
PARTITION=requeue MODULES="gcc/12.2.0" \
  SBATCH_ARGS="--exclude=<gpu nodes>" bench/submit_all.sh
squeue -u $USER                            # jobs write results/mill/
```

`bench/slurm/cpu_scaling.sbatch` takes an exclusive node, builds there, records the
hardware (`results/mill/sysinfo.txt`), and runs STREAM, the strong-scaling sweep
(`e1_scaling.csv`), profiling (`profile.csv`), and the spin-vs-cv ablation (`sync.csv`).
`bench/slurm/numa.sbatch` (E6) compares the three `--weights` placements at 8–64 threads and
writes `results/mill/numa/` (`numa.csv`, `numa_pages.csv`, and its own STREAM run).
`SBATCH_ARGS` passes extra options to both, e.g. `--exclude` to keep them off GPU nodes, or
`--nodelist` to reuse a node. Set `MODULES="gcc/<version>"` if the default compiler is older
than GCC 8. Locally, `bench/run_bench.sh results/local` runs the same sweeps.

Figures and report numbers:

```sh
.venv/bin/python scripts/plot.py --results results/mill --out figures/mill \
  --tex report/generated/mill --prefix Mill --clock-ghz 2.5 \
  --l3-note "16 MB per 4-core CCX, 256 MB total" --l3-per-group-mb 16 --cores-per-l3 4
cd report && latexmk -pdf main.tex
```

## GPU (optional)

`llama_cuda` is not part of `make`. It needs a CUDA toolkit (nvcc; the host code is
built with the normal C++ compiler) and an NVIDIA GPU:

```sh
module load cuda                  # on the Mill; or: make cuda CUDA_HOME=/path/to/cuda
make cuda                         # build/llama_cuda; CUDA_ARCH="80 86" to pick SM targets
make test-cuda                    # greedy tokens vs llama_seq (prints how far they agree)
build/llama_cuda models/stories42M.bin -t 0 -i "Once upon a time" --bench
```

Summation order on the GPU differs from the CPU's, so token-for-token agreement with
`llama_seq` is checked but not guaranteed; `--threads` and `--profile` do not apply.
On the Mill, add the GPU job to the submission with
`GPU_PARTITION=requeue GPU_SBATCH_ARGS="--gres=gpu:V100-SXM2-32GB:1" GPU_MODULES="gcc/12.2.0 cuda-toolkit/12.9" bench/submit_all.sh`
(`bench/slurm/gpu.sbatch`; `sinfo -o "%N %G"` lists the GPU types). It writes
`results/mill/e5_cuda.csv` and `gpu_sysinfo.txt`, which `scripts/plot.py` picks up for the E5 figure.

## Credit

The model and tokenizer formats, and the reference `run.c` in `third_party/llama2c/`, come from
[karpathy/llama2.c](https://github.com/karpathy/llama2.c) (MIT License, Copyright (c) 2023 Andrej).
