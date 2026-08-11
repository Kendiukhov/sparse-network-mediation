#!/usr/bin/env bash
set -euo pipefail

# Deliberately weak second graph eigenvalue. This is a boundary/failure study, not part of
# the correctly specified well-conditioned confirmatory grid.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ML_SIM_JOBS="${ML_SIM_JOBS:-4}"

cd "$PROJECT_ROOT"
PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
  python3 scripts/run_simulation.py \
  --n 400,800,1600 \
  --degree-regimes 2log,log2,sqrt \
  --scenarios main \
  --fit-ranks 2 \
  --oracle-omega \
  --replications 200 \
  --seed 20260810 \
  --jobs "$ML_SIM_JOBS" \
  --output-dir results/boundary_stress_20260810
