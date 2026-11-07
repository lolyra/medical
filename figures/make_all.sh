#!/usr/bin/env bash
# Regenerate the result figures of the paper from the result files.
#   Figures 4-10 of the paper: fig_heads, fig_e6, fig_sweep, fig_kgrid, fig_failures (+ fig_confusion), fig_robust.
#   Figures 1-3 are not produced here (TikZ diagrams in the manuscript; MedMNIST overview from the benchmark paper).
# Inputs:  $FV_RESULTS (default ../results): results_heads.jsonl, results_e6.jsonl, results_sweeps.jsonl,
#          results_robust.jsonl, interp_<dataset>.json and figures/<dataset>/ written by run_interp.py.
# Outputs: $FV_FIGDIR (default ./out).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
for s in fig_heads fig_e6 fig_sweep fig_kgrid fig_failures fig_robust; do
  echo "########## $s"; "$PY" "$s.py"
done
