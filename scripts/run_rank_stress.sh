#!/usr/bin/env bash
set -euo pipefail

# Prespecified under-, correct-, and over-embedding sensitivity on common graph draws.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ML_SIM_JOBS="${ML_SIM_JOBS:-4}"

cd "$PROJECT_ROOT"
PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
  python3 scripts/run_simulation.py \
  --n 800,1600 \
  --degree-regimes log2 \
  --scenarios strong_spectrum \
  --fit-ranks 1,2,3 \
  --replications 300 \
  --seed 20260810 \
  --jobs "$ML_SIM_JOBS" \
  --output-dir results/rank_stress_20260810
