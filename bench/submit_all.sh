#!/usr/bin/env bash
# Submit the benchmark jobs to Slurm. Run from anywhere on the Mill login node.
#
# Usage: [PARTITION=name] [MODULES="gcc/12"] [BENCH_ARGS="..."] bench/submit_all.sh
# Optional: GPU_PARTITION=name also submits bench/slurm/gpu.sbatch (llama_cuda, needs a CUDA
# module; override with GPU_MODULES="cuda/12.2").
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

out="$(sbatch ${PARTITION:+--partition="$PARTITION"} --export=ALL bench/slurm/cpu_scaling.sbatch)"
echo "$out"
jobid="$(awk '{print $NF}' <<<"$out")"
echo "CPU scaling job id: $jobid"

# --- GPU job ------------------------------------------------------------------
# Submitted only when GPU_PARTITION is set.
gpu_note="GPU job: not submitted (GPU_PARTITION=<gpu-partition> adds it; sinfo -s lists partitions)"
if [ -n "${GPU_PARTITION:-}" ] && [ -f bench/slurm/gpu.sbatch ]; then
    out="$(sbatch --partition="$GPU_PARTITION" --export=ALL bench/slurm/gpu.sbatch)"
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
  sinfo -s                             # list partitions (if you need to pick PARTITION)

  $gpu_note

Results are written to $ROOT/results/mill/ (GPU job: e5_cuda.csv, gpu_sysinfo.txt).
Copy them back to your machine with:
  rsync -av <user>@<mill-login-host>:$ROOT/results/mill/ results/mill/
MSG
