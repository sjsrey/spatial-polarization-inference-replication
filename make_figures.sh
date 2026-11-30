#!/usr/bin/env bash
# Regenerate all figures and Table 1 from the cached simulation results.
# Notebooks are executed into a temporary directory so the stored copies are not rewritten.
set -euo pipefail
cd "$(dirname "$0")/code"
mkdir -p fig
tmp=$(mktemp -d)
for nb in stylized reg_results nat_results reg_results-k mexico; do
  echo "== $nb.ipynb"
  jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=3600 \
    --output-dir "$tmp" "$nb.ipynb" >/dev/null
done
cp rincome.png rincomebar.png   # file name used in the paper
for py in mexico_fig9 run_uscounty_allyears; do
  echo "== $py.py"
  python "$py.py"
done
echo "Done. Figures in code/ (Figs 1-2) and code/fig/ (Figs 3-12, Table 1)."
