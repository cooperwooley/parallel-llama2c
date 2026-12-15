#!/usr/bin/env bash
# GPU correctness tests (run from anywhere; `make test-cuda`). Needs build/llama_cuda
# and build/llama_seq plus a CUDA device.
#
# The GPU sums dot products in a different order than the CPU, so greedy tokens
# are not guaranteed to match llama_seq bit for bit. The check is strict anyway:
# any difference fails, and the report says how many tokens agreed and where the
# first difference is.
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
CUDA=build/llama_cuda
TOKENIZER="$MODELS/tokenizer.bin"

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

PASSED=0
FAILED=0

pass() { echo "PASS  $1${2:+ ($2)}"; PASSED=$((PASSED + 1)); }
fail() { echo "FAIL  $1${2:+ ($2)}"; FAILED=$((FAILED + 1)); }

for bin in "$SEQ" "$CUDA"; do
    [[ -x $bin ]] || { echo "missing $bin (run 'make seq cuda')"; exit 1; }
done

for model in stories15M stories42M stories110M; do
    if [[ ! -f $MODELS/$model.bin ]]; then
        echo "SKIP  $model (no $MODELS/$model.bin)"
        continue
    fi
    steps=$STEPS_SMALL
    [[ $model == stories110M ]] && steps=$STEPS_LARGE
    args=("$MODELS/$model.bin" -z "$TOKENIZER" -t 0 -n "$steps" -i "$PROMPT" --tokens)

    "$SEQ" "${args[@]}" > "$TMP/seq.tok" 2> /dev/null
    "$CUDA" "${args[@]}" > "$TMP/cuda.tok" 2> /dev/null
    total=$(wc -l < "$TMP/seq.tok")
    if cmp -s "$TMP/seq.tok" "$TMP/cuda.tok"; then
        pass "$model: cuda --tokens matches seq" "$total of $total tokens match"
    else
        # lines of a missing tail count as differences (paste leaves them empty)
        first=$(paste -d' ' "$TMP/seq.tok" "$TMP/cuda.tok" | awk '$1 != $2 { print NR - 1; exit }')
        fail "$model: cuda --tokens matches seq" "first differing token index ${first:-?}; ${first:-?} of $total tokens match"
    fi
done

# --bench output format: one CSV line per run, threads reported as 1
bench_model=$MODELS/stories15M.bin
if [[ -f $bench_model ]]; then
    "$CUDA" "$bench_model" -z "$TOKENIZER" -t 0 -n 32 -i "$PROMPT" --bench --runs 2 --warmup 0 \
        --threads 4 > "$TMP/bench.out" 2> /dev/null
    if [[ $(wc -l < "$TMP/bench.out") -eq 2 ]] \
        && ! grep -qvE '^cuda,stories15M,1,[1-2],[0-9]+\.[0-9]{3}$' "$TMP/bench.out"; then
        pass "cuda --bench prints one CSV line per run with threads=1"
    else
        fail "cuda --bench prints one CSV line per run with threads=1" "got: $(tr '\n' '|' < "$TMP/bench.out")"
    fi
else
    echo "SKIP  --bench format (no $bench_model)"
fi

echo
echo "$PASSED passed, $FAILED failed"
[[ $FAILED -eq 0 ]]
