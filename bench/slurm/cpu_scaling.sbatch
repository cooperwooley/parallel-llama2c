#!/usr/bin/env bash
#SBATCH --job-name=llama-scaling
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --output=results/mill/slurm-%j.out
#
# CPU scaling experiments (STREAM, E1 scaling, profile, sync) on one exclusive node.
# Submit with bench/submit_all.sh, which creates results/mill and picks a partition.
#
# Environment (forwarded by sbatch --export=ALL):
#   MODULES     modules to load before building, e.g. MODULES="gcc/12"
#   BENCH_ARGS  extra arguments for bench/run_bench.sh, e.g. BENCH_ARGS="--runs 3"
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR not set; submit with sbatch from the project root}"

if [ -n "${MODULES:-}" ]; then
    # batch shells are non-interactive: make sure the `module` function is defined
    if ! type module >/dev/null 2>&1; then
        # shellcheck disable=SC1091
        set +u; source /etc/profile >/dev/null 2>&1 || true; set -u
    fi
    # shellcheck disable=SC2086  # MODULES is a space-separated list
    set +u  # some module implementations read unset variables
    module load $MODULES
    set -u
fi

echo "node: $(hostname)  job: ${SLURM_JOB_ID:-none}  cpus: $(nproc)"
g++ --version | head -n 1

# Compute nodes may have no internet access: models are fetched on the login node.
for f in models/stories15M.bin models/stories42M.bin models/stories110M.bin models/tokenizer.bin; do
    if [ ! -f "$f" ]; then
        echo "error: $f is missing." >&2
        echo "Download the models on the login node first: scripts/download_models.sh" >&2
        exit 1
    fi
done

targets="seq thr stream"
if make -n simd >/dev/null 2>&1; then
    targets="$targets simd"
else
    echo "note: Makefile has no simd target, skipping it"
fi

make clean
# shellcheck disable=SC2086
make $targets

# BENCH_ARGS is intentionally word-split into separate arguments.
# shellcheck disable=SC2086
bench/run_bench.sh results/mill ${BENCH_ARGS:-}
