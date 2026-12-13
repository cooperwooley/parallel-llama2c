#!/usr/bin/env bash
# Correctness tests for the LLaMA-2 inference binaries (run from anywhere; `make test`).
#
# Env: MODELS (model dir, default "models"), STEPS_SMALL (default 256, used for
# stories15M/42M), STEPS_LARGE (default 128, used for stories110M).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

MODELS=${MODELS:-models}
STEPS_SMALL=${STEPS_SMALL:-256}
STEPS_LARGE=${STEPS_LARGE:-128}
PROMPT="Once upon a time"
SEQ=build/llama_seq
THR=build/llama_thr
SIMD=build/llama_simd
REF=build/run_ref
TOKENIZER="$MODELS/tokenizer.bin"

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

PASSED=0
FAILED=0

pass() { echo "PASS  $1"; PASSED=$((PASSED + 1)); }
fail() { echo "FAIL  $1${2:+ ($2)}"; FAILED=$((FAILED + 1)); }

# Compares two files; on mismatch reports where they first differ.
compare_files() { # <label> <expected-file> <actual-file>
    local label=$1 expected=$2 actual=$3 where
    if where=$(cmp "$expected" "$actual" 2>&1); then
        pass "$label"
    else
        fail "$label" "${where#"$expected" "$actual" }"
    fi
}

# check_text <label> <reference-cmd...> -- <candidate-cmd...>
# stdout of both commands must be byte-identical.
check_text() {
    local label=$1; shift
    local ref=() cand=()
    while [[ $1 != -- ]]; do ref+=("$1"); shift; done
    shift
    cand=("$@")
    "${ref[@]}" > "$TMP/text.ref" 2> /dev/null
    "${cand[@]}" > "$TMP/text.cand" 2> /dev/null
    compare_files "$label" "$TMP/text.ref" "$TMP/text.cand"
}

# check_tokens <label> <reference-cmd...> -- <candidate-cmd...>
# Both commands must print the same token ids (one per line, e.g. via --tokens).
# On failure the first differing line number is reported.
check_tokens() {
    local label=$1; shift
    local ref=() cand=()
    while [[ $1 != -- ]]; do ref+=("$1"); shift; done
    shift
    cand=("$@")
    "${ref[@]}" > "$TMP/tok.ref" 2> /dev/null
    "${cand[@]}" > "$TMP/tok.cand" 2> /dev/null
    compare_files "$label" "$TMP/tok.ref" "$TMP/tok.cand"
}

# Reference token sequence for a model, produced once by llama_seq and cached.
# Later checks (thr, simd, ...) compare against it: check_tokens "..." cat "$(ref_tokens m n)" -- <cmd>
ref_tokens() { # <model-name> <steps>
    local file="$TMP/$1.$2.tokens"
    [[ -f $file ]] || "$SEQ" "$MODELS/$1.bin" -z "$TOKENIZER" -t 0 -n "$2" -i "$PROMPT" --tokens > "$file" 2> /dev/null
    echo "$file"
}

# check_tokens_prefix <label> <reference-cmd...> -- <candidate-cmd...>
# Like check_tokens, but a failure reports the first differing token index and
# the common-prefix length (the SIMD backend may legitimately round differently
# from seq, so how far it agrees is the useful number).
check_tokens_prefix() {
    local label=$1; shift
    local ref=() cand=()
    while [[ $1 != -- ]]; do ref+=("$1"); shift; done
    shift
    cand=("$@")
    "${ref[@]}" > "$TMP/tok.ref" 2> /dev/null
    "${cand[@]}" > "$TMP/tok.cand" 2> /dev/null
    if cmp -s "$TMP/tok.ref" "$TMP/tok.cand"; then
        pass "$label"
    else
        local first total
        first=$(paste -d' ' "$TMP/tok.ref" "$TMP/tok.cand" | awk '$1 != $2 { print NR - 1; exit }')
        total=$(wc -l < "$TMP/tok.ref")
        fail "$label" "first differing token index ${first:-?}; ${first:-?} of $total tokens match"
    fi
}

for bin in "$SEQ" "$REF" "$THR" "$SIMD"; do
    [[ -x $bin ]] || { echo "missing $bin (run 'make seq ref thr simd')"; exit 1; }
done

for model in stories15M stories42M stories110M; do
    if [[ ! -f $MODELS/$model.bin ]]; then
        echo "SKIP  $model (no $MODELS/$model.bin)"
        continue
    fi
    steps=$STEPS_SMALL
    [[ $model == stories110M ]] && steps=$STEPS_LARGE
    args=("$MODELS/$model.bin" -z "$TOKENIZER" -t 0 -n "$steps" -i "$PROMPT")

    check_text "$model: seq text matches upstream run.c" "$REF" "${args[@]}" -- "$SEQ" "${args[@]}"
    check_tokens "$model: seq --tokens is deterministic" \
        "$SEQ" "${args[@]}" --tokens -- cat "$(ref_tokens "$model" "$steps")"

    # thr must reproduce seq's tokens exactly. Odd thread counts give uneven
    # partitions; 12 > n_heads (6 or 8) leaves some attention workers idle.
    if [[ $model == stories110M ]]; then thread_counts=(4 12); else thread_counts=(1 2 3 4 7 8 12); fi
    for t in "${thread_counts[@]}"; do
        for sync in spin cv; do
            check_tokens "$model: thr --threads $t --sync $sync matches seq tokens" \
                cat "$(ref_tokens "$model" "$steps")" -- "$THR" "${args[@]}" --tokens --threads "$t" --sync "$sync"
        done
    done
    if [[ $model == stories15M ]]; then
        check_tokens "$model: thr --threads 4 --pin matches seq tokens" \
            cat "$(ref_tokens "$model" "$steps")" -- "$THR" "${args[@]}" --tokens --threads 4 --pin
    fi

    # Placed weights are a byte-for-byte copy, so tokens must not change.
    if [[ $model == stories110M ]]; then
        check_tokens "$model: thr --threads 4 --pin --weights first-touch matches seq tokens" \
            cat "$(ref_tokens "$model" "$steps")" -- "$THR" "${args[@]}" --tokens --threads 4 --pin --weights first-touch
    else
        check_tokens "$model: thr --threads 3 --pin --weights first-touch matches seq tokens" \
            cat "$(ref_tokens "$model" "$steps")" -- "$THR" "${args[@]}" --tokens --threads 3 --pin --weights first-touch
        check_tokens "$model: thr --threads 4 --weights interleave matches seq tokens" \
            cat "$(ref_tokens "$model" "$steps")" -- "$THR" "${args[@]}" --tokens --threads 4 --weights interleave
    fi
done

# simd must reproduce seq's tokens exactly (strict), and its output must not
# depend on the thread count (each row is one thread's fixed-order dot product).
for model in stories15M stories42M stories110M; do
    [[ -f $MODELS/$model.bin ]] || continue
    steps=$STEPS_SMALL
    [[ $model == stories110M ]] && steps=$STEPS_LARGE
    args=("$MODELS/$model.bin" -z "$TOKENIZER" -t 0 -n "$steps" -i "$PROMPT")
    if [[ $model == stories110M ]]; then thread_counts=(4 12); else thread_counts=(1 4 12); fi
    for t in "${thread_counts[@]}"; do
        check_tokens_prefix "$model: simd --threads $t matches seq tokens" \
            cat "$(ref_tokens "$model" "$steps")" -- "$SIMD" "${args[@]}" --tokens --threads "$t"
    done
    check_tokens_prefix "$model: simd tokens identical for --threads 1 and 12" \
        "$SIMD" "${args[@]}" --tokens --threads 1 -- "$SIMD" "${args[@]}" --tokens --threads 12
done

# Weight placement for simd, and its rejection by backends without a thread pool.
if [[ -f $MODELS/stories15M.bin ]]; then
    args=("$MODELS/stories15M.bin" -z "$TOKENIZER" -t 0 -n "$STEPS_SMALL" -i "$PROMPT")
    check_tokens_prefix "stories15M: simd --threads 3 --weights first-touch matches simd mmap" \
        "$SIMD" "${args[@]}" --tokens --threads 3 -- "$SIMD" "${args[@]}" --tokens --threads 3 --weights first-touch
    if "$SEQ" "${args[@]}" --tokens --weights first-touch > /dev/null 2>&1; then
        fail "seq rejects --weights first-touch"
    else
        pass "seq rejects --weights first-touch"
    fi
fi

# --numa-report: one row per node, 6 non-empty fields, page counts add up to the
# weight region, and some pages have a known node (a failed move_pages would
# report every page as node -1). Both regions (file mapping, anonymous copy) are
# page aligned and file_size bytes long. 5 threads: uneven row blocks.
if [[ -f $MODELS/stories15M.bin ]]; then
    pages=$(( ($(stat -c %s "$MODELS/stories15M.bin") + 4095) / 4096 ))
    for placement in mmap interleave first-touch; do
        label="thr --weights $placement --numa-report rows"
        rm -f "$TMP/numa.csv"
        "$THR" "$MODELS/stories15M.bin" -z "$TOKENIZER" -t 0 -n 4 -i "$PROMPT" --bench --runs 1 --warmup 0 \
            --threads 5 --weights "$placement" --numa-report "$TMP/numa.csv" > /dev/null 2> /dev/null
        if [[ -s $TMP/numa.csv ]] \
            && awk -F, -v p="$placement" -v pages="$pages" '
                NF != 6 || $1 != p || $2 != "thr" || $3 != "stories15M" || $4 != 5 || $5 !~ /^-?[0-9]+$/ || $6 !~ /^[0-9]+$/ { bad = 1 }
                { sum += $6; if ($5 >= 0) known += $6 }
                END { exit bad || sum != pages || known == 0 }' "$TMP/numa.csv"; then
            pass "$label"
        else
            fail "$label" "expected $pages pages, got: $(tr '\n' '|' < "$TMP/numa.csv")"
        fi
    done
fi

# --bench output format
bench_model=$MODELS/stories15M.bin
if [[ -f $bench_model ]]; then
    bench=("$SEQ" "$bench_model" -z "$TOKENIZER" -t 0 -n 32 -i "$PROMPT" --bench --runs 2 --warmup 0)

    "${bench[@]}" > "$TMP/bench.out" 2> /dev/null
    if [[ $(wc -l < "$TMP/bench.out") -eq 2 ]] \
        && ! grep -qvE '^seq,stories15M,1,[1-5],[0-9]+\.[0-9]{3}$' "$TMP/bench.out"; then
        pass "--bench prints one CSV line per run"
    else
        fail "--bench prints one CSV line per run" "got: $(tr '\n' '|' < "$TMP/bench.out")"
    fi

    "${bench[@]}" --profile > "$TMP/prof.out" 2> /dev/null
    if [[ $(wc -l < "$TMP/prof.out") -eq 1 ]] \
        && grep -qE '^seq,stories15M,1,([0-9]+\.[0-9]{6},){4}64$' "$TMP/prof.out"; then
        pass "--bench --profile prints one summed line with 8 fields"
    else
        fail "--bench --profile prints one summed line with 8 fields" "got: $(tr '\n' '|' < "$TMP/prof.out")"
    fi

    "$THR" "$bench_model" -z "$TOKENIZER" -t 0 -n 32 -i "$PROMPT" --bench --runs 2 --warmup 0 \
        --threads 3 > "$TMP/thrbench.out" 2> /dev/null
    if [[ $(wc -l < "$TMP/thrbench.out") -eq 2 ]] \
        && ! grep -qvE '^thr,stories15M,3,[1-2],[0-9]+\.[0-9]{3}$' "$TMP/thrbench.out"; then
        pass "thr --bench reports the requested thread count"
    else
        fail "thr --bench reports the requested thread count" "got: $(tr '\n' '|' < "$TMP/thrbench.out")"
    fi
else
    echo "SKIP  --bench format (no $bench_model)"
fi

echo
echo "$PASSED passed, $FAILED failed"
[[ $FAILED -eq 0 ]]
