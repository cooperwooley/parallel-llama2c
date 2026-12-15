#!/usr/bin/env bash
#SBATCH --job-name=llama-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=results/mill/slurm-gpu-%j.out
#
# E5 GPU run: builds llama_cuda on a GPU node, runs the correctness test, and
# benchmarks all three models. Submit with bench/submit_all.sh (GPU_PARTITION=<name>)
# or: mkdir -p results/mill && sbatch --partition=<gpu-partition> bench/slurm/gpu.sbatch
# from the project root (Slurm needs the --output directory to exist at submit time).
#
# Environment (forwarded by sbatch --export=ALL):
#   GPU_MODULES  modules to load, default "cuda"; falls back to MODULES if only that
#                is set (so one MODULES="gcc/12 cuda/12.2" serves both jobs).
#                Set GPU_MODULES="" to load nothing.
#   CUDA_ARCH    SM numbers to compile for, e.g. CUDA_ARCH="80" (default: see Makefile)
#   RUNS         timed runs per model, default 5
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR not set; submit with sbatch from the project root}"

modules="${GPU_MODULES-${MODULES-cuda}}"
if [ -n "$modules" ]; then
    # batch shells are non-interactive: make sure the `module` function is defined
    if ! type module >/dev/null 2>&1; then
        # shellcheck disable=SC1091
        set +u; source /etc/profile >/dev/null 2>&1 || true; set -u
    fi
    # shellcheck disable=SC2086  # a space-separated list
    set +u  # some module implementations read unset variables
    module load $modules
    set -u
fi

echo "node: $(hostname)  job: ${SLURM_JOB_ID:-none}"
g++ --version | head -n 1
nvcc --version | tail -n 2
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

# Compute nodes may have no internet access: models are fetched on the login node.
for f in models/stories15M.bin models/stories42M.bin models/stories110M.bin models/tokenizer.bin; do
    if [ ! -f "$f" ]; then
        echo "error: $f is missing." >&2
        echo "Download the models on the login node first: scripts/download_models.sh" >&2
        exit 1
    fi
done

out=results/mill
mkdir -p "$out"

make clean-cuda
make seq cuda  # CUDA_ARCH, if set, is picked up from the environment

{
    echo "# gpu sysinfo"
    echo "== hostname =="; hostname
    echo "== nvcc --version =="; nvcc --version
    echo "== gpu (nvidia-smi --query-gpu) =="
    nvidia-smi --query-gpu=name,memory.total,driver_version,clocks.max.sm,clocks.max.mem,pci.bus_id --format=csv
    echo "== nvidia-smi -q -d CLOCK =="
    nvidia-smi -q -d CLOCK
} > "$out/gpu_sysinfo.txt"

echo "== test-cuda =="
tests/test_cuda.sh || echo "warning: tests/test_cuda.sh reported failures (benchmark continues)"

echo "== benchmark =="
csv="$out/e5_cuda.csv"
echo "impl,model,threads,run,tok_per_s" > "$csv"
for model in stories15M stories42M stories110M; do
    build/llama_cuda "models/$model.bin" -z models/tokenizer.bin -t 0 -n 256 -i "Once upon a time" \
        --bench --runs "${RUNS:-5}" >> "$csv"
done
cat "$csv"
