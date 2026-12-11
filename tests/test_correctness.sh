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

for bin in "$SEQ" "$REF"; do
    [[ -x $bin ]] || { echo "missing $bin (run 'make seq ref')"; exit 1; }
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
done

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
else
    echo "SKIP  --bench format (no $bench_model)"
fi

echo
echo "$PASSED passed, $FAILED failed"
[[ $FAILED -eq 0 ]]
