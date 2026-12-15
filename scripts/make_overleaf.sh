#!/usr/bin/env bash
# Package the report as a self-contained Overleaf project:
#   build/overleaf/      the project directory
#   build/overleaf.zip   upload this in Overleaf: New Project -> Upload Project
#
# The package holds main.tex (with \graphicspath pointing at its own figures/
# folder), refs.bib, the figures main.tex includes, and the generated number
# and table macros. Re-run after scripts/plot.py to refresh the numbers.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
out="$root/build/overleaf"
zipfile="$root/build/overleaf.zip"
repo_url="https://github.com/cooperwooley/parallel-llama2c"

rm -rf "$out" "$zipfile"
mkdir -p "$out/figures" "$out/generated/mill" "$out/generated/local"

sed 's|\\graphicspath{{../figures/mill/}}|\\graphicspath{{figures/}}|' \
    "$root/report/main.tex" > "$out/main.tex"
if ! grep -qF '\graphicspath{{figures/}}' "$out/main.tex"; then
    echo "error: could not rewrite \\graphicspath in report/main.tex" >&2
    exit 1
fi

cp "$root/report/refs.bib" "$out/"
for m in mill local; do
    cp "$root/report/generated/$m/numbers.tex" "$root/report/generated/$m/tables.tex" \
       "$out/generated/$m/"
done

# Every figure that main.tex includes, taken from figures/mill/.
figs=$(grep -o '\\includegraphics\[[^]]*\]{[^}]*}' "$out/main.tex" | sed 's/.*{\(.*\)}$/\1/')
for f in $figs; do
    cp "$root/figures/mill/$f" "$out/figures/"
done

commit=$(git -C "$root" rev-parse --short HEAD 2>/dev/null || echo unknown)
cat > "$out/README.md" <<EOF
# Report: How Far Does Tiny-LLaMA Decoding Scale on a Multicore Server?

Overleaf copy of \`report/\` from $repo_url
(packaged from commit $commit by \`scripts/make_overleaf.sh\`).

- \`main.tex\`: the paper (IEEEtran conference class). Compile with pdfLaTeX and BibTeX,
  which are Overleaf's defaults.
- \`refs.bib\`: references.
- \`figures/\`: the figures that \`main.tex\` includes, produced by \`scripts/plot.py\` from the
  raw benchmark CSVs in the repository.
- \`generated/mill/\`, \`generated/local/\`: every number in the text is a macro defined in
  \`numbers.tex\`, for example \`\\MillBestSimdToksOneTen\`, with a comment explaining each one.
  \`tables.tex\` holds the bodies of the generated tables. Mill is the 64-core cluster node,
  and Desk (\`local\`) is the desktop.

To change a number, replace the macro in \`main.tex\` with plain text, or edit its
definition in \`numbers.tex\`. In the repository, \`scripts/plot.py\` regenerates these
files from the data and \`scripts/make_overleaf.sh\` rebuilds this package.
EOF

if command -v zip >/dev/null 2>&1; then
    (cd "$out" && zip -qr "$zipfile" .)
else
    (cd "$out" && python3 -m zipfile -c "$zipfile" main.tex refs.bib README.md figures generated)
fi
echo "$zipfile"
