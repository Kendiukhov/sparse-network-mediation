# Frozen experimental design

Frozen on 2026-08-10 before any production-grid output was generated. Exploratory smoke
tests and a six-task runtime benchmark were used only to debug code and size the compute
budget; their outputs are excluded from every manuscript result.

## Confirmatory claim

On a bounded rank-two PSD random dot product graph with well-conditioned population graph
and mediator-residual spectra, compare the proposed three-fold anchored repeated-proxy IV
estimator with true-position oracle regression, naive full-graph ASE regression, and a
Nath--Warren--Paul covariance-subtraction adaptation. Use common random draws within every
replication. The primary proposed interval is `joint_row`; the primary baseline interval is
`dyad`. The favorable full-sample true-position oracle remains `oracle_positions` with
`hc`. The fair sample-splitting ablation is `oracle_positions_matched_folds` with
`combined_row_hc`: it uses the exact target groups drawn for `vertex_rotate_iv`, fits the
mediator and outcome regressions separately inside each group, and combines scalar effects
with the same fold-size weights. It replaces the preliminary one-target-group oracle, which
discarded two thirds of the nodes and was not exposure-matched to the rotating estimator.

- `n`: 400, 800, 1600
- expected-degree targets: `2log`, `log2`, `sqrt`
- scenario: `strong_spectrum`
- fitted rank: 2
- repetitions per cell: 300
- task seed root: 20260810

One task-level permutation creates target groups \(I_1,I_2,I_3\); those identical index
arrays are passed to every fitted rank, the matched oracle, and rotating IV. No method or
rank redraws a partition. For \(m_f=|I_f|\), \(n=\sum_fm_f\), \(q=p+d\), a fold-specific
scalar estimate \(\widehat\psi_f\), and its row influence contributions
\(\widehat\phi_{fi}\), where each contribution includes the inverse sample
normal matrices and is already \(O(m_f^{-1})\), the matched oracle is frozen as
\[
 \widehat\psi_{\rm MO}=\sum_{f=1}^3\frac{m_f}{n}\widehat\psi_f,
 \qquad
 \widehat V_{\rm MO}=\sum_{f=1}^3\left(\frac{m_f}{n}\right)^2
 \frac{m_f}{m_f-q}\sum_{i\in I_f}\widehat\phi_{fi}^2.
\]
Its confidence interval is \(\widehat\psi_{\rm MO}\pm1.96\sqrt{\widehat V_{\rm MO}}\).

The confirmatory and weak-spectrum grids also include the explicitly infeasible
`nath_eiv_oracle_omega` ablation (`hc` and `dyad` intervals). It supplies the analytic
all-row EIV regression with the true first-order ASE row covariance computed from the
latent positions and probability matrix. Its dyad interval additionally uses the true
probability matrix and the Gram inverse of the true positions rotated into the fitted ASE
coordinates. This isolates plug-in covariance-estimation error while retaining the same
first-order shared-dyad variance correction as the feasible analytic EIV estimator. The
ablation is excluded from primary rankings. The `--oracle-omega` flag is therefore present
only in `run_confirmatory.sh` and `run_boundary_stress.sh`.

Primary estimands are the scalar natural direct and indirect regression functionals. Report
conditional-on-success bias, RMSE, coverage, and finite interval length, always beside the
unconditional failure rate. Also report unconditional set coverage, where a failed analysis
returns the full real line. Wilson intervals quantify Monte Carlo uncertainty for binomial
rates.

## Prespecified stress tests

- Product nulls: four distinct null structures, `n` 800 and 1600, `log2` degree, 300
  repetitions. Compare the ordinary Wald and coordinate-invariant Bonferroni ellipsoid
  intervals.
- Weak graph spectrum: `n` 400, 800, 1600; all three degree targets; 200 repetitions.
- Rank: fitted ranks 1, 2, 3 on the same rank-two draws, `n` 800 and 1600, `log2` degree,
  300 repetitions. These draws intentionally coincide with the matching confirmatory
  cells and are a sensitivity analysis, not independent evidence.
- Model misspecification: nonlinear outcome and omitted confounder, `n` 800 and 1600,
  `log2` degree, 300 repetitions. These are negative controls, not robustness claims.

No cell, threshold, partition-redraw rule, or estimator rescue may be changed after a
production output is inspected. Any subsequent run must be separately labeled exploratory
or post-hoc.

## Null-safe invariant interval

The primary null-safe interval is `bonferroni_ellipsoid`; the earlier coordinatewise
rectangle is not a production output. In each of three folds there are two directional
path products and hence 12 path vectors total: one treatment-to-mediator vector \(a\) and
one mediator-to-outcome vector \(b\) for each direction. Every vector receives its row-HC
covariance and a Bonferroni chi-square ellipsoid at marginal error \(\alpha/12\). With
\(r=\sqrt{\chi^2_{d,1-\alpha/12}}\), covariance matrices
\(\widehat\Sigma_a,\widehat\Sigma_b\), and roots
\(L_aL_a'=\widehat\Sigma_a\), \(L_bL_b'=\widehat\Sigma_b\), the directional product
interval is centered at \(\widehat a'\widehat b\) with radius
\[
r\sqrt{\widehat b'\widehat\Sigma_a\widehat b}
+r\sqrt{\widehat a'\widehat\Sigma_b\widehat a}
+r^2\lVert L_a'L_b\rVert_{\mathrm{op}}.
\]
The six directional bounds are summed with weights \(m_f/(2n)\). This construction is
invariant to any nonsingular change of proxy coordinates and is valid when either path is
zero. A nonpositive-definite or nonfinite path covariance returns the full real line; it is
never ridged or projected to a positive-definite matrix.
