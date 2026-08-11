# Simulation workflow

`run_simulation.py` is the production Monte Carlo runner for the sparse-network mediation
study. The shell scripts freeze the reviewed grids before their outputs are inspected:

- `run_confirmatory.sh`: the correctly specified, well-conditioned rank-two alternative;
- `run_null_stress.sh`: separate treatment-to-mediator zero, mediator-to-outcome zero,
  double-zero, and nonzero-path cancellation nulls on the same well-conditioned graph
  geometry;
- `run_boundary_stress.sh`: a deliberately weak second graph eigenvalue;
- `run_rank_stress.sh`: ranks one, two, and three on common rank-two graph draws;
- `run_misspec_stress.sh`: nonlinear outcome and omitted-confounder negative controls.

The confirmatory grid contains 300 repetitions in each of 9 cells: three sample sizes and
the degree scales (2\log n,(\log n)^2,\sqrt n). The first is a boundary sequence because
its degree-to-log ratio does not diverge; the latter two satisfy the theorem's asymptotic
degree condition. Null and rank experiments use ((\log n)^2) degree at (n=800,1600).
The weak-spectrum boundary grid uses 200 repetitions per cell; all other grids use 300.
At 300 repetitions, the Monte Carlo standard error is 1.26 percentage points when
the true coverage probability is 0.95 (the worst-case value over all probabilities is
2.89 percentage points).

Before launching any production grid, run unit tests:

```bash
python3 -m pytest -q
```

Set `ML_SIM_JOBS` only to change parallelism without changing task seeds, then launch an
approved grid from the project root. For example:

```bash
ML_SIM_JOBS=4 scripts/run_confirmatory.sh
```

## Inferential output conventions

For three-fold rotating vertex-anchor IV, `joint_row` is the primary theorem interval. Its
name refers to combining stages and proxy directions within one scalar effect; it is not a
joint direct--indirect confidence region and does not assert literal independence of
graph-dependent folds.
`fold_dependence_bound` is the finite-sample arbitrary-fold-covariance sensitivity bound.
`bonferroni_ellipsoid` is the null-safe, pre-balancing, coordinate-invariant path-vector
interval. Its 12-vector Bonferroni family spans three folds, two directions, and both path
vectors. Each vector uses an HC covariance and a chi-square-d ellipsoid at error
`alpha/12`; the old coordinatewise rectangle is not emitted.

One task-level three-way partition is passed unchanged to every fitted spectral rank. The
matched true-position oracle uses those same three target groups. It fits separate mediator
and outcome regressions in each group, averages scalar effects with weights `m_f/n`, and
forms its row-HC variance by summing the squared disjoint-node influence contributions
weighted by `(m_f/n)^2`, including the fold-specific HC1 factor `m_f/(m_f-p-d)`.

The confirmatory and weak-spectrum scripts additionally pass `--oracle-omega`. This emits
`nath_eiv_oracle_omega`, an explicitly infeasible ablation that substitutes the true
first-order ASE row covariance into the all-row analytic EIV correction. Both row-HC and
dyad-adjusted intervals are emitted; the latter also substitutes the true probability
matrix and the Gram inverse of the true positions rotated into the fitted ASE coordinates.
It is not a primary method.

Every nonpositive anchor signal eigenvalue, weak canonical moment, singular/nonfinite IV or
sandwich calculation, and inadmissible analytic-EIV corrected Gram fails closed. A failed
fit has no point estimate, an explicit `failure_reason`, and the full real line as its
confidence set. Summaries therefore report both:

- `unconditional_set_coverage` and `unconditional_mean_set_length`, including full-line
  failures;
- `conditional_coverage` and `conditional_mean_interval_length`, restricted to successful
  fits, always alongside `failure_rate`.

The summary includes Wilson intervals and Monte Carlo standard errors for coverage and
failure rates. The diagnostic coverage figure uses only conditional-on-success coverage and
labels it accordingly; it never presents full-line failures as ordinary finite-interval
coverage.

Frozen numerical tolerances are `1e-12` relative to the largest residual self-Gram
eigenvalue, `1e-8` relative to the raw residual-Gram scale for the adapted EIV baseline,
and `1e-11` for pseudoinverses used only in baseline covariance diagnostics. ARPACK uses
`1e-7` iteration tolerance. The proposed estimator uses ordinary inverses after its checks;
no eigenvalue is floored and a failed split is not redrawn.

The analytic EIV baseline is a Nath--Warren--Paul-inspired adaptation, not a literal
implementation of their differently normalized [Equation (7) and Algorithm
1](https://doi.org/10.1214/24-AOAS1971).  It subtracts the finite-sample first-order ASE
row-error covariance from the raw residual Gram; the exact point and dyad-variance formulas
are given in the manuscript appendix.  No eigenvalue floor or ridge is added: an
inadmissible corrected Gram is reported as a failure.  The older dyad-fission prototype is
intentionally excluded from production code.
