#!/usr/bin/env bash
set -euo pipefail

# Negative controls: nonlinear outcome regression and an omitted pretreatment confounder.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ML_SIM_JOBS="${ML_SIM_JOBS:-4}"

cd "$PROJECT_ROOT"
PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
  python3 scripts/run_simulation.py \
  --n 800,1600 \
  --degree-regimes log2 \
  --scenarios nonlinear_outcome,omitted_confounder \
  --fit-ranks 2 \
  --replications 300 \
  --seed 20260810 \
  --jobs "$ML_SIM_JOBS" \
  --output-dir results/misspec_stress_20260810
