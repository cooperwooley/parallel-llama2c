#!/usr/bin/env bash
# Download the TinyStories checkpoints (karpathy/tinyllamas) and the llama2.c tokenizer.
# Usage: scripts/download_models.sh [model ...]   (default: stories15M stories42M stories110M)
# Run on a login node: compute nodes may not have internet access.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/models"
mkdir -p "$DEST"

HF="https://huggingface.co/karpathy/tinyllamas/resolve/main"
TOK="https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin"

fetch() {  # fetch URL FILE: skip if present, download atomically otherwise
  local url="$1" out="$2"
  if [[ -s "$out" ]]; then echo "have   $(basename "$out")"; return; fi
  echo "fetch  $(basename "$out")"
  curl -fL --retry 3 --progress-bar -o "$out.part" "$url"
  mv "$out.part" "$out"
}

models=("$@")
[[ ${#models[@]} -eq 0 ]] && models=(stories15M stories42M stories110M)

fetch "$TOK" "$DEST/tokenizer.bin"
for m in "${models[@]}"; do
  fetch "$HF/$m.bin" "$DEST/$m.bin"
done
ls -l "$DEST"
