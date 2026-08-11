# Debiased causal mediation with sparse networks

This repository contains the code, synthetic data, and complete simulation
outputs for **"Debiased Causal Mediation with Sparse Networks via Repeated
Spectral Proxies."**

The paper studies a common problem: a treatment may affect an outcome partly
through a hidden trait, such as social position, that is measured only through
a sparse network. Standard network embeddings are noisy in this setting. The
proposed anchored repeated-proxy estimator constructs two spectral
measurements from non-overlapping edge sets and uses each measurement to
correct error in the other.

All research data in this repository are synthetic. No human, clinical, or
restricted-access data are included.

## Repository contents

- `src/sparsemed`: estimator and simulation-library source code.
- `scripts`: production runners, strict analysis, and figure-generation code.
- `configs/design_manifest.md`: dated, frozen simulation design.
- `tests`: estimator, inference, analysis, and provenance tests.
- `results/confirmatory_20260810`, `null_stress_20260810`,
  `boundary_stress_20260810`, `rank_stress_20260810`, and
  `misspec_stress_20260810`: the five production raw-result grids.
- `results/analysis_20260810`: validated derived metrics, tables, and manifest.
- `figures`: publication figures generated from the validated outputs.
- `references/reference_audit.md` and `paper/references.bib`: the
  per-reference internet-verification audit and exact submitted bibliography.
- `references/analysis_script_provenance.md` and `references/provenance`:
  reconciliation of generation-time and final analysis-script hashes.

## Setup and tests

Run from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e '.[test]'
python3 -m pytest -q
```

The test suite contains 50 tests covering estimation, inference, simulation
dispatch, result validation, and provenance checks.

## Re-analyze the archived outputs

```bash
python3 scripts/analyze_results.py
python3 scripts/make_method_figure.py
```

The analyzer validates the frozen design, task and row counts, raw-input
hashes, interval semantics, and output schema before regenerating the derived
tables and figures. The supplied software implements the binary treatment
contrast from 0 to 1 used throughout the manuscript.

## Rerun all five simulation grids

The shell scripts refuse to overwrite an existing dated production directory.
To rerun from scratch, first move the five dated raw-result directories listed
above outside the repository, then execute:

```bash
bash scripts/run_confirmatory.sh
bash scripts/run_null_stress.sh
bash scripts/run_boundary_stress.sh
bash scripts/run_rank_stress.sh
bash scripts/run_misspec_stress.sh
```

Task-level seeds are deterministic functions of the seed root, sample size,
degree-regime string, scenario string, and replication index, so process count
does not change simulated draws. Wall-clock fields are intentionally
nondeterministic.

## Data and code availability

The public repository is
<https://github.com/Kendiukhov/sparse-network-mediation>. A versioned Zenodo
DOI will be added after the repository release has been archived.

## Scope of this release

Pilot, timing, scratch, third-party-replication, superseded pre-plot-fix,
cache, and operating-system metadata files are intentionally excluded. The
superseded pre-plot-fix outputs were never reported. See the provenance note
for the analysis-only refinements made after production simulation.
