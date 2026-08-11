#!/usr/bin/env bash
set -euo pipefail

# Frozen confirmatory grid. Do not change cells after inspecting outcomes; add a separately
# labeled sensitivity grid instead. At true 95% coverage, 300 repetitions give a Monte
# Carlo standard error of 1.26 percentage points (the worst case over probabilities is 2.89).
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ML_SIM_JOBS="${ML_SIM_JOBS:-4}"

cd "$PROJECT_ROOT"
PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
  python3 scripts/run_simulation.py \
  --n 400,800,1600 \
  --degree-regimes 2log,log2,sqrt \
  --scenarios strong_spectrum \
  --fit-ranks 2 \
  --oracle-omega \
  --replications 300 \
  --seed 20260810 \
  --jobs "$ML_SIM_JOBS" \
  --output-dir results/confirmatory_20260810
