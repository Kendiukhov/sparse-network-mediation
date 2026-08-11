#!/usr/bin/env bash
set -euo pipefail

# Null behavior is kept outside the main grid: each single-path zero, the double-zero
# nonregularity, and cancellation between two nonzero coordinate paths.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ML_SIM_JOBS="${ML_SIM_JOBS:-4}"

cd "$PROJECT_ROOT"
PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
  python3 scripts/run_simulation.py \
  --n 800,1600 \
  --degree-regimes log2 \
  --scenarios null_treatment_mediator,null_outcome_mediator,double_zero,cancellation_null \
  --fit-ranks 2 \
  --replications 300 \
  --seed 20260810 \
  --jobs "$ML_SIM_JOBS" \
  --output-dir results/null_stress_20260810
