#!/usr/bin/env bash
# Submit the benchmark jobs to Slurm. Run from anywhere on the Mill login node.
#
# Usage: [PARTITION=name] [MODULES="gcc/12"] [BENCH_ARGS="..."] [SBATCH_ARGS="..."] bench/submit_all.sh
# Submits two exclusive CPU jobs: cpu_scaling.sbatch (STREAM, E1-E4 sweeps) and numa.sbatch (E6).
# SBATCH_ARGS are extra sbatch options for both, e.g. SBATCH_ARGS="--exclude=gpu-node-[1-4]".
# Optional: GPU_PARTITION=name also submits bench/slurm/gpu.sbatch (llama_cuda, needs a CUDA
# module; override with GPU_MODULES="cuda/12.2"); GPU_SBATCH_ARGS="--gres=gpu:<type>:1" picks the GPU.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

missing=0
for f in models/stories15M.bin models/stories42M.bin models/stories110M.bin models/tokenizer.bin; do
    if [ ! -f "$f" ]; then
        echo "error: $f is missing" >&2
        missing=1
    fi
done
if [ "$missing" -ne 0 ]; then
    echo "Compute nodes may have no internet; download the models on the login node first:" >&2
    echo "  scripts/download_models.sh" >&2
    exit 1
fi

mkdir -p results/mill

# SBATCH_ARGS / GPU_SBATCH_ARGS are intentionally word-split into separate options.
# shellcheck disable=SC2086
out="$(sbatch ${PARTITION:+--partition="$PARTITION"} ${SBATCH_ARGS:-} --export=ALL bench/slurm/cpu_scaling.sbatch)"
echo "$out"
jobid="$(awk '{print $NF}' <<<"$out")"
echo "CPU scaling job id: $jobid"

# shellcheck disable=SC2086
out="$(sbatch ${PARTITION:+--partition="$PARTITION"} ${SBATCH_ARGS:-} --export=ALL bench/slurm/numa.sbatch)"
echo "$out"
numajob="$(awk '{print $NF}' <<<"$out")"
echo "NUMA placement (E6) job id: $numajob"

# --- GPU job ------------------------------------------------------------------
# Submitted only when GPU_PARTITION is set.
gpu_note="GPU job: not submitted (GPU_PARTITION=<gpu-partition> adds it; sinfo -s lists partitions)"
if [ -n "${GPU_PARTITION:-}" ] && [ -f bench/slurm/gpu.sbatch ]; then
    # shellcheck disable=SC2086
    out="$(sbatch --partition="$GPU_PARTITION" ${GPU_SBATCH_ARGS:-} --export=ALL bench/slurm/gpu.sbatch)"
    echo "$out"
    gpujob="$(awk '{print $NF}' <<<"$out")"
    echo "GPU job id: $gpujob"
    gpu_note="tail -f results/mill/slurm-gpu-$gpujob.out  # GPU job log"
fi
# --- end GPU job -------------------------------------------------------------

cat <<MSG

Next steps:
  squeue -u $USER                      # job state
  tail -f results/mill/slurm-$jobid.out  # live log
  tail -f results/mill/slurm-numa-$numajob.out  # E6 log (results in results/mill/numa/)
  sinfo -s                             # list partitions (if you need to pick PARTITION)

  $gpu_note

Results are written to $ROOT/results/mill/ (GPU job: e5_cuda.csv, gpu_sysinfo.txt).
Copy them back to your machine with:
  rsync -av <user>@<mill-login-host>:$ROOT/results/mill/ results/mill/
MSG
