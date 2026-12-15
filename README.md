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

`scripts/make_overleaf.sh` packages the report (`main.tex`, `refs.bib`, the figures it
includes, and the generated macros) as `build/overleaf.zip`, ready for Overleaf's
New Project → Upload Project.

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

## Results

Mill CPU node: 2× AMD EPYC 7502 (64 cores, 8 NUMA nodes of 8 cores, 16 MB of L3 per 4-core
CCX). GPU node: one V100-SXM2-32GB. Every figure is the median of 5 runs of 256 generated
tokens, in tokens/s. Speedup is relative to `llama_seq`.

| Model | `llama_seq` | best `llama_thr` | best `llama_simd` | best `llama_simd`, first-touch weights | `llama_cuda` (V100) |
|---|---:|---:|---:|---:|---:|
| 15M  | 73.9 | 1649 (64 threads, 22.3×) | 3176 (32 threads, 43.0×) | 3127 (32 threads, 42.3×) | 3030 |
| 42M  | 26.4 | 695 (64 threads, 26.3×)  | 903 (64 threads, 34.2×)  | 1006 (64 threads, 38.1×) | 1837 |
| 110M | 9.9  | 85.9 (16 threads, 8.7×)  | 87.3 (16 threads, 8.8×)  | 300 (64 threads, 30.4×) | 990  |

The first three columns use the memory-mapped checkpoint, as `llama2.c` does. The
first-touch column (experiment E6, `--weights first-touch`) copies the weights at load time so
that each thread's rows sit in its own NUMA node's memory.

- **Within one NUMA node, scaling is near-linear.** For 110M, `llama_thr` reaches 7.1× on 8
  threads (88% efficiency).
- **Beyond one node, the memory-mapped 110M model stops scaling.** It peaks at 16 threads,
  where its weight reads run at 38–39 GB/s, and slows down after that. STREAM reaches 35 GB/s
  on one node and 246 GB/s on the whole machine.
- **Weight placement fixes it.** All the mapped pages sit on NUMA node 0, so threads on the other
  seven nodes read through node 0's two memory channels. With first-touch placement, 110M
  scales to 300 tok/s at 64 threads, 4.5× the mapped run. Interleaving the pages over all
  nodes reaches 211 tok/s.
- **Speedup jumps where a model's weights fit in L3.** The L3 counted here is that of the CCXs in
  use: 15M jumps at 16 threads and 42M at 64 threads. 110M never fits.
- **Synchronization costs more than serial code.** The profiled serial fraction is only
  0.33–0.58%. Yet at 64 threads, the spin-waiting pool is 17× faster than a mutex and
  condition-variable pool: 12 µs against 215 µs per parallel region.
- **The GPU wins only on the large model.** The V100 is 11× faster than the best mapped CPU run
  on 110M and 3.3× faster than the best first-touch run. On 15M it is about even with the CPU
  (0.95×), which runs that model from L3 on 32 cores.
- **One anomaly is still unexplained.** At 8 threads, with the mapped and copied weights on the
  same node, `llama_simd` runs 2.6× faster from the copy on 15M, while `llama_thr` runs equally
  fast from both.

The report (`report/main.tex`) explains each result. It compares the measurements with
Amdahl's law and with a bandwidth ceiling taken from STREAM.

## Credit

The model and tokenizer formats, and the reference `run.c` in `third_party/llama2c/`, come from
[karpathy/llama2.c](https://github.com/karpathy/llama2.c) (MIT License, Copyright (c) 2023 Andrej).
