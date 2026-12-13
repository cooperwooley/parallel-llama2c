#!/usr/bin/env bash
# Benchmark driver for the parallel LLaMA-2 inference project.
#
# Usage: bench/run_bench.sh <outdir> [options]
#   --models "stories15M stories42M stories110M"   models to benchmark (default: all three)
#   --impls  "seq thr simd"                         implementations (missing binaries are skipped)
#   --threads "1 2 4 ..."                           thread counts (default: derived from the CPU)
#   --runs N         timed runs per configuration (default 5)
#   --warmup N       untimed warmup runs (default 1)
#   --steps N        tokens generated per run (default 256)
#   --prompt STR     prompt (default "Once upon a time")
#   --pin | --no-pin pin worker threads to cores (default --pin)
#   --skip-stream | --skip-e1 | --skip-profile | --skip-sync | --skip-numa
# Environment: STREAM_N  doubles per stream array (default: stream's own default).
#
# Writes sysinfo.txt, stream.csv, e1_scaling.csv, profile.csv, sync.csv, numa.csv and
# numa_pages.csv (weight pages per NUMA node) to <outdir>, overwriting any previous copies. Progress goes to stderr.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODELS="stories15M stories42M stories110M"
IMPLS="seq thr simd"
THREADS=""
RUNS=5
WARMUP=1
STEPS=256
PROMPT="Once upon a time"
PIN=1
SKIP_STREAM=0
SKIP_E1=0
SKIP_PROFILE=0
SKIP_SYNC=0
SKIP_NUMA=0
TOKENIZER="models/tokenizer.bin"
STREAM_N="${STREAM_N:-}"

usage() {
    sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//' >&2
}

die() { echo "run_bench: error: $*" >&2; exit 1; }
log() { echo "[$(date +%H:%M:%S) +$((SECONDS - T0))s] $*" >&2; }

# ---------------------------------------------------------------------------
# Arguments

[ $# -ge 1 ] || { usage; exit 2; }
case "$1" in -h|--help) usage; exit 0 ;; esac
OUTDIR="$1"; shift
ORIG_ARGS="$*"

while [ $# -gt 0 ]; do
    case "$1" in
        --models)       [ $# -ge 2 ] || die "--models needs a value"; MODELS="$2"; shift 2 ;;
        --impls)        [ $# -ge 2 ] || die "--impls needs a value"; IMPLS="$2"; shift 2 ;;
        --threads)      [ $# -ge 2 ] || die "--threads needs a value"; THREADS="$2"; shift 2 ;;
        --runs)         [ $# -ge 2 ] || die "--runs needs a value"; RUNS="$2"; shift 2 ;;
        --warmup)       [ $# -ge 2 ] || die "--warmup needs a value"; WARMUP="$2"; shift 2 ;;
        --steps)        [ $# -ge 2 ] || die "--steps needs a value"; STEPS="$2"; shift 2 ;;
        --prompt)       [ $# -ge 2 ] || die "--prompt needs a value"; PROMPT="$2"; shift 2 ;;
        --pin)          PIN=1; shift ;;
        --no-pin)       PIN=0; shift ;;
        --skip-stream)  SKIP_STREAM=1; shift ;;
        --skip-e1)      SKIP_E1=1; shift ;;
        --skip-profile) SKIP_PROFILE=1; shift ;;
        --skip-sync)    SKIP_SYNC=1; shift ;;
        --skip-numa)    SKIP_NUMA=1; shift ;;
        -h|--help)      usage; exit 0 ;;
        *)              usage; die "unknown option: $1" ;;
    esac
done

# ---------------------------------------------------------------------------
# Thread list: powers of two below P, then P, then L if L > P.
# P = physical cores among the CPUs this process may run on, L = logical CPUs.

allowed_cpus() {
    # One CPU number per line, from the affinity mask.
    local list part a b
    list="$(awk '/^Cpus_allowed_list:/ {print $2}' /proc/self/status 2>/dev/null)" || return 1
    [ -n "$list" ] || return 1
    local IFS=,
    for part in $list; do
        a="${part%-*}"; b="${part#*-}"
        [[ "$a" =~ ^[0-9]+$ && "$b" =~ ^[0-9]+$ ]] || return 1
        seq "$a" "$b"
    done
}

physical_cores() {
    local allowed
    allowed="$(allowed_cpus)" || return 1
    [ -n "$allowed" ] || return 1
    lscpu -p=CPU,CORE,SOCKET 2>/dev/null | awk -F, -v allowed="$allowed" '
        BEGIN { n = split(allowed, a, "\n"); for (i = 1; i <= n; i++) ok[a[i]] = 1 }
        /^#/ { next }
        ($1 in ok) { seen[$2 "," $3] = 1 }
        END { c = 0; for (k in seen) c++; if (c < 1) exit 1; print c }'
}

default_thread_list() {
    local L P t out
    L="$(nproc)"
    if ! P="$(physical_cores)" || ! [[ "$P" =~ ^[0-9]+$ ]] || [ "$P" -lt 1 ] || [ "$P" -gt "$L" ]; then
        echo "run_bench: warning: could not determine physical core count, using $L" >&2
        P="$L"
    fi
    out=""
    t=1
    while [ "$t" -lt "$P" ]; do out="$out $t"; t=$((t * 2)); done
    out="$out $P"
    [ "$L" -gt "$P" ] && out="$out $L"
    echo "${out# }"
}

T0=$SECONDS
[ -n "$THREADS" ] || THREADS="$(default_thread_list)"
for t in $THREADS; do
    [[ "$t" =~ ^[1-9][0-9]*$ ]] || die "bad thread count '$t'"
done
THREADS_CSV="${THREADS// /,}"

# ---------------------------------------------------------------------------
# Binaries and models

RUN_IMPLS=""
for impl in $IMPLS; do
    case "$impl" in seq|thr|simd) ;; *) die "unknown impl '$impl'" ;; esac
    if [ -x "build/llama_$impl" ]; then
        RUN_IMPLS="$RUN_IMPLS $impl"
    else
        echo "run_bench: warning: build/llama_$impl not found, skipping $impl" >&2
    fi
done
RUN_IMPLS="${RUN_IMPLS# }"
has_impl() { case " $RUN_IMPLS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }

[ -f "$TOKENIZER" ] || die "$TOKENIZER missing (run scripts/download_models.sh)"
SYNC_MODEL="stories15M"
for m in $MODELS $SYNC_MODEL; do
    [ -f "models/$m.bin" ] || die "models/$m.bin missing (run scripts/download_models.sh)"
done
if [ "$SKIP_STREAM" -eq 0 ] && [ ! -x build/stream ]; then
    die "build/stream missing (make stream), or pass --skip-stream"
fi

mkdir -p "$OUTDIR"

PIN_FLAG=()
[ "$PIN" -eq 1 ] && PIN_FLAG=(--pin)

# ---------------------------------------------------------------------------
# Running binaries with validated output

# check_lines <nfields> <label>: read stdin, abort on any line without exactly
# <nfields> comma-separated, non-empty fields; echo the lines on success.
check_lines() {
    local nf="$1" label="$2" out
    out="$(cat)"
    [ -n "$out" ] || die "no output from: $label"
    awk -F, -v nf="$nf" -v label="$label" '
        { bad = (NF != nf); for (i = 1; i <= NF; i++) if ($i == "") bad = 1
          if (bad) { printf "run_bench: error: malformed line from %s: %s\n", label, $0 > "/dev/stderr"; exit 1 } }
    ' <<<"$out" || exit 1
    printf '%s\n' "$out"
}

# run_to <file> <nfields> <prefix> <cmd...>: run cmd, validate, append to <file>.
# <prefix> (may be empty) is prepended to every line.
run_to() {
    local file="$1" nf="$2" prefix="$3" out
    shift 3
    log "run: $*"
    out="$("$@")" || die "command failed: $*"
    out="$(check_lines "$nf" "$*" <<<"$out")"
    if [ -n "$prefix" ]; then
        sed "s/^/$prefix/" <<<"$out" >>"$file"
    else
        printf '%s\n' "$out" >>"$file"
    fi
}

# exec_llama <file> <nfields> <prefix> <impl> <model> <extra args...>
exec_llama() {
    local file="$1" nf="$2" prefix="$3" impl="$4" model="$5"
    shift 5
    run_to "$file" "$nf" "$prefix" "build/llama_$impl" "models/$model.bin" \
        -z "$TOKENIZER" -t 0 -n "$STEPS" -i "$PROMPT" --bench "$@"
}

new_csv() { printf '%s\n' "$2" >"$1"; }
rows() { echo $(($(wc -l <"$1") - 1)); }

# ---------------------------------------------------------------------------
# sysinfo.txt

write_sysinfo() {
    local f="$OUTDIR/sysinfo.txt"
    {
        echo "# sysinfo"
        echo "== date =="; date -u +"%Y-%m-%dT%H:%M:%SZ"
        echo "== hostname =="; hostname
        echo "== uname -a =="; uname -a
        echo "== lscpu =="; lscpu 2>&1 || true
        if command -v numactl >/dev/null 2>&1; then
            echo "== numactl --hardware =="; numactl --hardware 2>&1 || true
        fi
        echo "== free -g =="; free -g 2>&1 || true
        echo "== g++ --version =="; g++ --version 2>&1 | head -n 1 || true
        echo "== git =="
        git rev-parse HEAD 2>&1 || true
        echo "-- git status --short --"
        git status --short 2>&1 || true
        echo "== slurm =="
        echo "SLURM_JOB_ID=${SLURM_JOB_ID:-}"
        echo "SLURM_JOB_PARTITION=${SLURM_JOB_PARTITION:-}"
        echo "SLURM_JOB_NODELIST=${SLURM_JOB_NODELIST:-}"
        if command -v nvidia-smi >/dev/null 2>&1; then
            echo "== nvidia-smi =="; nvidia-smi 2>&1 || true
        fi
        echo "== benchmark settings =="
        echo "thread list: $THREADS"
        echo "impls run: $RUN_IMPLS"
        echo "models: $MODELS"
        echo "runs=$RUNS warmup=$WARMUP steps=$STEPS pin=$PIN prompt=\"$PROMPT\" stream_n=${STREAM_N:-default}"
        echo "skip: stream=$SKIP_STREAM e1=$SKIP_E1 profile=$SKIP_PROFILE sync=$SKIP_SYNC numa=$SKIP_NUMA"
        echo "options: $ORIG_ARGS"
    } >"$f"
}

log "thread list: $THREADS"
log "impls: $RUN_IMPLS"
write_sysinfo

SUMMARY=()

# ---------------------------------------------------------------------------
# 2. stream.csv

if [ "$SKIP_STREAM" -eq 0 ]; then
    F="$OUTDIR/stream.csv"
    new_csv "$F" "threads,kernel,best_gbs,median_gbs"
    stream_cmd=(build/stream --threads-list "$THREADS_CSV" "${PIN_FLAG[@]}")
    [ -z "$STREAM_N" ] || stream_cmd+=(--n "$STREAM_N")
    run_to "$F" 4 "" "${stream_cmd[@]}"
    SUMMARY+=("stream.csv: $(rows "$F") rows")
fi

# ---------------------------------------------------------------------------
# 3. e1_scaling.csv

if [ "$SKIP_E1" -eq 0 ]; then
    F="$OUTDIR/e1_scaling.csv"
    new_csv "$F" "impl,model,threads,run,tok_per_s"
    for m in $MODELS; do
        if has_impl seq; then
            exec_llama "$F" 5 "" seq "$m" --threads 1 --runs "$RUNS" --warmup "$WARMUP"
        fi
        for impl in thr simd; do
            has_impl "$impl" || continue
            for t in $THREADS; do
                exec_llama "$F" 5 "" "$impl" "$m" --threads "$t" "${PIN_FLAG[@]}" \
                    --sync spin --runs "$RUNS" --warmup "$WARMUP"
            done
        done
    done
    SUMMARY+=("e1_scaling.csv: $(rows "$F") rows")
fi

# ---------------------------------------------------------------------------
# 4. profile.csv (separate runs so the timers do not perturb e1)

if [ "$SKIP_PROFILE" -eq 0 ]; then
    F="$OUTDIR/profile.csv"
    new_csv "$F" "impl,model,threads,matmul_s,attn_s,serial_s,total_s,steps"
    for m in $MODELS; do
        if has_impl seq; then
            exec_llama "$F" 8 "" seq "$m" --threads 1 --profile --runs 1 --warmup 1
        fi
        if has_impl thr; then
            for t in $THREADS; do
                exec_llama "$F" 8 "" thr "$m" --threads "$t" "${PIN_FLAG[@]}" \
                    --profile --runs 1 --warmup 1
            done
        fi
    done
    SUMMARY+=("profile.csv: $(rows "$F") rows")
fi

# ---------------------------------------------------------------------------
# 5. sync.csv (smallest model: most sensitive to synchronisation cost)

if [ "$SKIP_SYNC" -eq 0 ] && has_impl thr; then
    F="$OUTDIR/sync.csv"
    new_csv "$F" "sync,impl,model,threads,run,tok_per_s"
    for mode in spin cv; do
        for t in $THREADS; do
            exec_llama "$F" 5 "$mode," thr "$SYNC_MODEL" --threads "$t" "${PIN_FLAG[@]}" \
                --sync "$mode" --runs 3 --warmup "$WARMUP"
        done
    done
    SUMMARY+=("sync.csv: $(rows "$F") rows")
fi

# ---------------------------------------------------------------------------
# 6. numa.csv (weight placement: page-cache mmap vs interleaved vs first-touch copy)
#
# The mmap variant runs first for each model, so if the file is not yet in the
# page cache, the first mmap run's pinned threads fault it in; numa_pages.csv
# records which node(s) the weights actually ended up on.

if [ "$SKIP_NUMA" -eq 0 ]; then
    F="$OUTDIR/numa.csv"
    PAGES="$OUTDIR/numa_pages.csv"
    new_csv "$F" "placement,impl,model,threads,run,tok_per_s"
    new_csv "$PAGES" "placement,impl,model,threads,node,pages"
    for m in $MODELS; do
        for impl in thr simd; do
            has_impl "$impl" || continue
            for placement in mmap interleave first-touch; do
                for t in $THREADS; do
                    exec_llama "$F" 5 "$placement," "$impl" "$m" --threads "$t" "${PIN_FLAG[@]}" \
                        --sync spin --weights "$placement" --runs "$RUNS" --warmup "$WARMUP" \
                        --numa-report "$PAGES"
                done
            done
        done
    done
    SUMMARY+=("numa.csv: $(rows "$F") rows")
    SUMMARY+=("numa_pages.csv: $(rows "$PAGES") rows")
fi

# ---------------------------------------------------------------------------

log "done"
echo "---- summary ----" >&2
printf '%s\n' "${SUMMARY[@]}" >&2
echo "total elapsed: $((SECONDS - T0))s; output in $OUTDIR" >&2
