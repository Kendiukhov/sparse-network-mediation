"""Core simulation routines for sparse-network mediation experiments.

The implementation favors transparent linear algebra over framework abstractions. It
provides the prespecified simulation DGPs, full-sample and partition-matched oracle
baselines, analytic errors-in-variables baselines, the three-fold rotating vertex-anchor
IV estimator, and its confidence intervals.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import log, sqrt
from typing import Iterable, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import ArpackError, eigsh
from scipy.stats import chi2


Array = NDArray[np.float64]

# Frozen numerical tolerances.  These are diagnostics, not statistical tuning
# parameters; the manuscript and scripts/README.md record their roles.
ARPACK_TOLERANCE = 1e-7
SELF_GRAM_RELATIVE_TOLERANCE = 1e-12
BASELINE_PSEUDOINVERSE_RCOND = 1e-11
CORRECTED_GRAM_RELATIVE_TOLERANCE = 1e-8


class NonPositiveSignalEigenvalueError(ValueError):
    """Raised when a requested positive-signal ASE dimension is not present."""

    def __init__(self, eigenvalues: Array):
        self.eigenvalues = eigenvalues
        super().__init__(
            "requested ASE rank includes a nonpositive signal eigenvalue: "
            f"lambda_d={float(eigenvalues[-1]):.6g}"
        )


@dataclass(frozen=True)
class SimulationSample:
    """One generated network and its node-level mediation data."""

    adjacency: Array
    fit_covariates: Array
    normalized_positions: Array
    graph_positions: Array
    outcome: Array
    probabilities: Array
    true_direct: float
    true_indirect: float
    true_treatment_mediator_slope: Array
    true_mediator_outcome_slope: Array
    target_degree: float
    expected_degree: float
    realized_degree: float
    sparsity: float


@dataclass(frozen=True)
class RegressionFit:
    """Quantities needed for point estimates and sandwich calculations."""

    theta: Array
    beta: Array
    residuals: Array
    mediator_residuals: Array
    normal_inverse: Array
    omega: Array
    treatment_index: int
    failed: bool
    failure_reason: str
    raw_min_eigenvalue: float
    condition_number: float


@dataclass(frozen=True)
class VertexSplitIVFit:
    """Two directional IV fits from independent anchored vertex-split proxies."""

    theta_first: Array
    theta_second: Array
    beta_first: Array
    beta_second: Array
    first_design: Array
    second_design: Array
    first_mediator_residuals: Array
    second_mediator_residuals: Array
    first_normal_inverse: Array
    second_normal_inverse: Array
    treatment_index: int
    regular: bool
    failure_reason: str
    canonical_minimum: float
    canonical_maximum: float
    condition_number: float
    projection_state: DirectionalProjectionState | None


@dataclass(frozen=True)
class DirectionalProjectionState:
    """Unbalanced proxy coordinates used for null-safe path projection."""

    theta_first: Array
    theta_second: Array
    beta_first: Array
    beta_second: Array
    first_design: Array
    second_design: Array
    first_mediator_residuals: Array
    second_mediator_residuals: Array
    first_normal_inverse: Array
    second_normal_inverse: Array


@dataclass(frozen=True)
class VertexProxyFold:
    """One target role in a fixed three-way rotating vertex partition."""

    target_indices: NDArray[np.int64]
    first_proxy: Array
    second_proxy: Array
    first_anchor_eigenvalue: float
    second_anchor_eigenvalue: float
    first_anchor_signal_ratio: float
    second_anchor_signal_ratio: float


def target_average_degree(n: int, degree_regime: str) -> float:
    """Translate an asymptotic degree label into its finite-sample target."""

    regimes = {
        "2log": 2.0 * log(n),
        "log2": log(n) ** 2,
        "sqrt": sqrt(n),
        "dense": 0.15 * n,
    }
    try:
        return float(regimes[degree_regime])
    except KeyError as exc:
        valid = ", ".join(regimes)
        raise ValueError(f"Unknown degree regime {degree_regime!r}; choose {valid}") from exc


def generate_sample(
    n: int,
    degree_regime: str,
    scenario: str,
    rng: np.random.Generator,
) -> SimulationSample:
    """Generate a bounded two-dimensional RDPG mediation model.

    The stable latent positions ``Z`` obey a linear mediator model exactly.  A scalar
    sparsity factor then creates graph positions ``X = sqrt(rho) Z``.  Regressing on
    either scale gives the same product-of-coefficients indirect effect.

    ``nonlinear_outcome`` violates the linear working model and
    ``omitted_confounder`` violates causal identification.  They are negative controls,
    not robustness claims.
    """

    valid_scenarios = {
        "main",
        "strong_spectrum",
        "null_treatment_mediator",
        "null_outcome_mediator",
        "double_zero",
        "cancellation_null",
        "nonlinear_outcome",
        "omitted_confounder",
    }
    if scenario not in valid_scenarios:
        raise ValueError(f"Unknown scenario {scenario!r}")

    # The confirmatory and inferential-stress scenarios use a well-conditioned
    # population graph spectrum.  Only ``main`` is the deliberately weak-spectrum
    # boundary design; keeping that failure mode isolated prevents it from obscuring
    # the product-null and model-misspecification experiments.
    well_conditioned_spectrum = scenario != "main"

    confounder = rng.uniform(-1.0, 1.0, size=n)
    if scenario == "omitted_confounder":
        treatment_probability = 1.0 / (1.0 + np.exp(-1.4 * confounder))
        treatment = rng.binomial(1, treatment_probability, size=n).astype(float)
    else:
        treatment = rng.binomial(1, 0.5, size=n).astype(float)

    full_covariates = np.column_stack((np.ones(n), treatment, confounder))
    fit_covariates = (
        full_covariates[:, :2]
        if scenario == "omitted_confounder"
        else full_covariates
    )

    if well_conditioned_spectrum:
        theta = np.array(
            [
                [0.265, 0.265],
                [0.02, -0.02],
                [0.005, -0.005],
            ]
        )
    else:
        theta = np.array(
            [
                [0.56, 0.56],
                [0.08, -0.08],
                [0.03, -0.03],
            ]
        )
    if scenario in {"null_treatment_mediator", "double_zero"}:
        theta[1] = 0.0

    # Independent bounded contrasts give the mediator residual covariance two comparable
    # eigenvalues.  This matters: an almost rank-one residual design would confound sparse
    # spectral error with weak identification of the outcome regression.
    if well_conditioned_spectrum:
        # Residual-coordinate switches are independent and make each full coordinate
        # approximately 0.10 or 0.76; full coordinates still share treatment and control.
        # The resulting population graph eigenvalues are substantially better balanced
        # than in ``main`` while the mediator residual Gram remains well conditioned.
        latent_noise = 0.66 * (rng.binomial(1, 0.25, size=(n, 2)) - 0.25)
        latent_noise += rng.uniform(-0.005, 0.005, size=(n, 2))
    else:
        independent_contrasts = rng.choice((-1.0, 1.0), size=(n, 2))
        latent_noise = 0.36 * independent_contrasts
        latent_noise += rng.uniform(-0.025, 0.025, size=(n, 2))
    normalized_positions = full_covariates @ theta + latent_noise
    if np.min(normalized_positions) <= 0.0:
        raise RuntimeError("DGP produced a non-positive latent coordinate")

    base_probability = normalized_positions @ normalized_positions.T
    np.fill_diagonal(base_probability, 0.0)
    target_degree = target_average_degree(n, degree_regime)
    # Keep rho_n deterministic, as in the theorem.  For independent nodes,
    # E[Z_i' Z_j] = ||E Z_i||^2; symmetry gives E[T]=1/2 even in the omitted-
    # confounder design.  The conditional expected degree is retained below as a
    # diagnostic and fluctuates around the target instead of defining rho_n.
    population_mean_position = theta[0] + 0.5 * theta[1]
    population_base_degree = (n - 1) * float(
        population_mean_position @ population_mean_position
    )
    sparsity = target_degree / population_base_degree
    probabilities = sparsity * base_probability
    max_probability = float(np.max(probabilities))
    if max_probability >= 0.95:
        raise ValueError(
            f"Requested regime gives max edge probability {max_probability:.3f}; "
            "increase n or lower the degree target"
        )

    graph_positions = sqrt(sparsity) * normalized_positions
    upper = np.triu_indices(n, k=1)
    upper_edges = rng.binomial(1, probabilities[upper]).astype(float)
    adjacency = np.zeros((n, n), dtype=float)
    adjacency[upper] = upper_edges
    adjacency[(upper[1], upper[0])] = upper_edges

    mediator_outcome_slope = (
        np.array([8.0, -4.0])
        if well_conditioned_spectrum
        else np.array([2.0, -1.0])
    )
    if scenario in {"null_outcome_mediator", "double_zero"}:
        mediator_outcome_slope = np.zeros(2)
    elif scenario == "cancellation_null":
        # theta_t dot gamma = 0.02 * 1.0 - 0.02 * 1.0 = 0 exactly.
        mediator_outcome_slope = np.array([1.0, 1.0])

    outcome_coefficients = np.array([0.0, 0.30, 0.40])
    outcome_scale = 0.70 + 0.30 * np.abs(confounder)
    standardized_t5 = rng.standard_t(df=5, size=n) / sqrt(5.0 / 3.0)
    outcome = (
        full_covariates @ outcome_coefficients
        + normalized_positions @ mediator_outcome_slope
        + outcome_scale * standardized_t5
    )

    true_indirect = float(theta[1] @ mediator_outcome_slope)
    if scenario == "nonlinear_outcome":
        # This term breaks the linear outcome model.  We nevertheless compare with the
        # fixed population natural indirect effect implied by the known DGP, rather than
        # changing the target from replication to replication.
        curvature = 4.0
        outcome += curvature * (normalized_positions[:, 0] - 0.60) ** 2
        control_position_mean = theta[0, 0]  # E[C] = E[xi_1] = 0.
        nonlinear_contrast = curvature * (
            2.0
            * theta[1, 0]
            * (control_position_mean - 0.60)
            + theta[1, 0] ** 2
        )
        true_indirect += float(nonlinear_contrast)

    return SimulationSample(
        adjacency=adjacency,
        fit_covariates=fit_covariates,
        normalized_positions=normalized_positions,
        graph_positions=graph_positions,
        outcome=outcome,
        probabilities=probabilities,
        true_direct=float(outcome_coefficients[1]),
        true_indirect=true_indirect,
        true_treatment_mediator_slope=theta[1].copy(),
        true_mediator_outcome_slope=mediator_outcome_slope.copy(),
        target_degree=target_degree,
        expected_degree=float(probabilities.sum() / n),
        realized_degree=float(adjacency.sum() / n),
        sparsity=sparsity,
    )


def adjacency_spectral_embedding(
    adjacency: Array,
    rank: int,
    return_eigenvalues: bool = False,
    require_positive: bool = True,
) -> Array | tuple[Array, Array]:
    """Return the leading positive-eigenvalue ASE of an undirected graph."""

    n = adjacency.shape[0]
    if adjacency.shape != (n, n):
        raise ValueError("adjacency must be square")
    if not 1 <= rank < n:
        raise ValueError("rank must lie between 1 and n - 1")

    if not np.any(adjacency):
        eigenvalues = np.zeros(rank, dtype=float)
        if require_positive:
            raise NonPositiveSignalEigenvalueError(eigenvalues)
        embedding = np.zeros((n, rank), dtype=float)
        if return_eigenvalues:
            return embedding, eigenvalues
        return embedding

    # A deterministic initial vector removes an otherwise unnecessary source of tiny
    # run-to-run ARPACK differences.
    initial_vector = np.linspace(1.0, 2.0, n)
    try:
        eigenvalues, eigenvectors = eigsh(
            csr_matrix(adjacency),
            k=rank,
            which="LA",
            v0=initial_vector,
            tol=ARPACK_TOLERANCE,
            maxiter=max(1000, 10 * n),
        )
    except ArpackError:
        # Degenerate spectra can defeat ARPACK's starting-vector normalization. The dense
        # symmetric fallback is deterministic and is reached only on this exceptional path.
        all_eigenvalues, all_eigenvectors = np.linalg.eigh(adjacency)
        eigenvalues = all_eigenvalues[-rank:]
        eigenvectors = all_eigenvectors[:, -rank:]
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    if require_positive and float(eigenvalues[-1]) <= 0.0:
        raise NonPositiveSignalEigenvalueError(eigenvalues)
    embedding = eigenvectors * np.sqrt(eigenvalues)
    if return_eigenvalues:
        return embedding, eigenvalues
    return embedding


def vertex_split_proxies(
    adjacency: Array,
    rank: int,
    rng: np.random.Generator,
) -> tuple[NDArray[np.int64], Array, Array]:
    """Construct two conditionally independent proxies on held-out target vertices.

    Vertices are partitioned into targets I and two anchors S1, S2.  Each anchor is
    embedded using only its induced subgraph; target positions are then obtained by the
    standard linear out-of-sample extension through I--Sk edges.  Conditional on the two
    anchor subgraphs and latent positions, proxy errors are independent across targets and
    across the two views.
    """

    first_fold = vertex_split_proxy_folds(adjacency, rank, rng)[0]
    return (
        first_fold.target_indices,
        first_fold.first_proxy,
        first_fold.second_proxy,
    )


def _validated_three_way_partition(
    n: int, target_groups: Sequence[NDArray[np.int64]]
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Validate that three target groups partition ``0, ..., n-1`` exactly once."""

    if len(target_groups) != 3:
        raise ValueError("vertex rotation requires exactly three target groups")
    groups = tuple(np.asarray(group, dtype=np.int64) for group in target_groups)
    if any(group.ndim != 1 or len(group) == 0 for group in groups):
        raise ValueError("each target group must be a nonempty one-dimensional index array")
    concatenated = np.concatenate(groups)
    if (
        len(concatenated) != n
        or np.any(concatenated < 0)
        or np.any(concatenated >= n)
        or not np.array_equal(np.sort(concatenated), np.arange(n))
    ):
        raise ValueError("target groups must partition every vertex exactly once")
    return groups


def three_way_vertex_partition(
    n: int, rng: np.random.Generator
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Draw the one task-level partition shared by all ranks and matched baselines."""

    if n < 3:
        raise ValueError("three-way vertex partition requires at least three vertices")
    groups = tuple(
        group.astype(np.int64) for group in np.array_split(rng.permutation(n), 3)
    )
    return _validated_three_way_partition(n, groups)


def vertex_split_proxy_folds(
    adjacency: Array,
    rank: int,
    rng: np.random.Generator | None = None,
    target_groups: Sequence[NDArray[np.int64]] | None = None,
) -> list[VertexProxyFold]:
    """Build proxies on an explicit partition, or draw one when none is supplied."""

    n = adjacency.shape[0]
    if adjacency.shape != (n, n):
        raise ValueError("adjacency must be square")
    if (rng is None) == (target_groups is None):
        raise ValueError("provide exactly one of rng or target_groups")
    groups = (
        three_way_vertex_partition(n, rng)
        if rng is not None
        else _validated_three_way_partition(n, target_groups)
    )
    anchor_embeddings: list[Array] = []
    anchor_inverses: list[Array] = []
    anchor_eigenvalues: list[float] = []
    anchor_signal_ratios: list[float] = []
    anchor_valid: list[bool] = []
    for group in groups:
        anchor_adjacency = adjacency[np.ix_(group, group)]
        try:
            embedding, eigenvalues = adjacency_spectral_embedding(
                anchor_adjacency,
                rank,
                return_eigenvalues=True,
                require_positive=True,
            )
            is_valid = True
        except NonPositiveSignalEigenvalueError as error:
            eigenvalues = error.eigenvalues
            embedding = np.full((len(group), rank), np.nan)
            is_valid = False
        anchor_embeddings.append(embedding)
        anchor_inverses.append(
            np.linalg.inv(embedding.T @ embedding)
            if is_valid
            else np.full((rank, rank), np.nan)
        )
        anchor_eigenvalues.append(float(eigenvalues[-1]))
        anchor_signal_ratios.append(
            float(eigenvalues[-1] / max(eigenvalues[0], 1e-14))
        )
        anchor_valid.append(is_valid)

    folds: list[VertexProxyFold] = []
    for target_group in range(3):
        first_anchor_group = (target_group + 1) % 3
        second_anchor_group = (target_group + 2) % 3
        target_indices = groups[target_group]
        proxies: list[Array] = []
        for anchor_group in (first_anchor_group, second_anchor_group):
            cross_adjacency = csr_matrix(
                adjacency[np.ix_(target_indices, groups[anchor_group])]
            )
            proxy = (
                cross_adjacency
                @ anchor_embeddings[anchor_group]
                @ anchor_inverses[anchor_group]
                if anchor_valid[anchor_group]
                else np.full((len(target_indices), rank), np.nan)
            )
            proxies.append(np.asarray(proxy))
        folds.append(
            VertexProxyFold(
                target_indices=target_indices,
                first_proxy=proxies[0],
                second_proxy=proxies[1],
                first_anchor_eigenvalue=anchor_eigenvalues[first_anchor_group],
                second_anchor_eigenvalue=anchor_eigenvalues[second_anchor_group],
                first_anchor_signal_ratio=anchor_signal_ratios[first_anchor_group],
                second_anchor_signal_ratio=anchor_signal_ratios[second_anchor_group],
            )
        )
    return folds


def _inverse_square_root(matrix: Array) -> Array | None:
    """Return a symmetric inverse square root, or None if not positive definite."""

    matrix = 0.5 * (matrix + matrix.T)
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    smallest_eigenvalue = float(eigenvalues[0])
    largest_eigenvalue = float(eigenvalues[-1])
    # Raw proxy Grams are O(rho_n), so an absolute floor would eventually reject
    # well-conditioned sparse-graph sequences merely because their scale vanishes.
    # This ratio check is invariant to any common nonzero rescaling of a proxy view.
    if (
        not np.isfinite(smallest_eigenvalue)
        or not np.isfinite(largest_eigenvalue)
        or largest_eigenvalue <= 0.0
        or smallest_eigenvalue
        <= SELF_GRAM_RELATIVE_TOLERANCE * largest_eigenvalue
    ):
        return None
    return (eigenvectors * np.power(eigenvalues, -0.5)) @ eigenvectors.T


def fit_vertex_split_iv(
    covariates: Array,
    first_proxy: Array,
    second_proxy: Array,
    outcome: Array,
    treatment_index: int = 1,
    minimum_canonical_correlation: float = 0.2,
    anchors_positive: bool = True,
) -> VertexSplitIVFit:
    """Fit averaged forward/reverse IV using separately whitened proxy coordinates."""

    if first_proxy.shape != second_proxy.shape:
        raise ValueError("the two proxies must have the same shape")
    target_count, rank = first_proxy.shape
    covariate_count = covariates.shape[1]
    nan_beta = np.full(covariate_count + rank, np.nan)
    nan_inverse = np.full(
        (covariate_count + rank, covariate_count + rank), np.nan
    )
    covariate_gram = covariates.T @ covariates
    if _inverse_square_root(covariate_gram) is None:
        nan_theta = np.full((covariate_count, rank), np.nan)
        nan_residual = np.full((target_count, rank), np.nan)
        return VertexSplitIVFit(
            theta_first=nan_theta,
            theta_second=nan_theta.copy(),
            beta_first=nan_beta,
            beta_second=nan_beta.copy(),
            first_design=np.column_stack((covariates, first_proxy)),
            second_design=np.column_stack((covariates, second_proxy)),
            first_mediator_residuals=nan_residual,
            second_mediator_residuals=nan_residual.copy(),
            first_normal_inverse=nan_inverse,
            second_normal_inverse=nan_inverse.copy(),
            treatment_index=treatment_index,
            regular=False,
            failure_reason="covariate_gram_singular_or_nonfinite",
            canonical_minimum=0.0,
            canonical_maximum=np.nan,
            condition_number=np.inf,
            projection_state=None,
        )
    covariate_gram_inverse = np.linalg.inv(covariate_gram)
    if (
        not anchors_positive
        or not np.all(np.isfinite(first_proxy))
        or not np.all(np.isfinite(second_proxy))
    ):
        nan_theta = np.full((covariate_count, rank), np.nan)
        nan_residual = np.full((target_count, rank), np.nan)
        return VertexSplitIVFit(
            theta_first=nan_theta,
            theta_second=nan_theta.copy(),
            beta_first=nan_beta,
            beta_second=nan_beta.copy(),
            first_design=np.column_stack((covariates, first_proxy)),
            second_design=np.column_stack((covariates, second_proxy)),
            first_mediator_residuals=nan_residual,
            second_mediator_residuals=nan_residual.copy(),
            first_normal_inverse=nan_inverse,
            second_normal_inverse=nan_inverse.copy(),
            treatment_index=treatment_index,
            regular=False,
            failure_reason=(
                "anchor_nonpositive_signal_eigenvalue"
                if not anchors_positive
                else "nonfinite_anchor_proxy"
            ),
            canonical_minimum=0.0,
            canonical_maximum=np.nan,
            condition_number=np.inf,
            projection_state=None,
        )

    initial_theta_first = covariate_gram_inverse @ covariates.T @ first_proxy
    initial_theta_second = covariate_gram_inverse @ covariates.T @ second_proxy
    initial_first_residual = first_proxy - covariates @ initial_theta_first
    initial_second_residual = second_proxy - covariates @ initial_theta_second
    unbalanced_first_proxy = first_proxy.copy()
    unbalanced_second_proxy = second_proxy.copy()
    first_whitening = _inverse_square_root(
        initial_first_residual.T @ initial_first_residual / target_count
    )
    second_whitening = _inverse_square_root(
        initial_second_residual.T @ initial_second_residual / target_count
    )

    if first_whitening is None or second_whitening is None:
        return VertexSplitIVFit(
            theta_first=initial_theta_first,
            theta_second=initial_theta_second,
            beta_first=nan_beta,
            beta_second=nan_beta.copy(),
            first_design=np.column_stack((covariates, first_proxy)),
            second_design=np.column_stack((covariates, second_proxy)),
            first_mediator_residuals=initial_first_residual,
            second_mediator_residuals=initial_second_residual,
            first_normal_inverse=nan_inverse,
            second_normal_inverse=nan_inverse.copy(),
            treatment_index=treatment_index,
            regular=False,
            failure_reason="proxy_residual_gram_not_positive_definite",
            canonical_minimum=0.0,
            canonical_maximum=np.nan,
            condition_number=np.inf,
            projection_state=None,
        )

    first_proxy = first_proxy @ first_whitening
    second_proxy = second_proxy @ second_whitening
    theta_first = covariate_gram_inverse @ covariates.T @ first_proxy
    theta_second = covariate_gram_inverse @ covariates.T @ second_proxy
    first_residual = first_proxy - covariates @ theta_first
    second_residual = second_proxy - covariates @ theta_second
    canonical_cross_moment = first_residual.T @ second_residual / target_count
    canonical_left, singular_values, canonical_right_t = np.linalg.svd(
        canonical_cross_moment, full_matrices=False
    )
    canonical_maximum = float(singular_values[0])
    canonical_minimum = float(singular_values[-1])
    regular = bool(
        anchors_positive
        and canonical_minimum >= minimum_canonical_correlation
    )

    first_design = np.column_stack((covariates, first_proxy))
    second_design = np.column_stack((covariates, second_proxy))
    if not regular:
        return VertexSplitIVFit(
            theta_first=theta_first,
            theta_second=theta_second,
            beta_first=nan_beta,
            beta_second=nan_beta.copy(),
            first_design=first_design,
            second_design=second_design,
            first_mediator_residuals=first_residual,
            second_mediator_residuals=second_residual,
            first_normal_inverse=nan_inverse,
            second_normal_inverse=nan_inverse.copy(),
            treatment_index=treatment_index,
            regular=False,
            failure_reason="weak_cross_proxy_canonical_correlation",
            canonical_minimum=canonical_minimum,
            canonical_maximum=canonical_maximum,
            condition_number=np.inf,
            projection_state=None,
        )

    projection_first_design = np.column_stack(
        (covariates, unbalanced_first_proxy)
    )
    projection_second_design = np.column_stack(
        (covariates, unbalanced_second_proxy)
    )
    projection_first_normal = (
        projection_second_design.T @ projection_first_design
    )
    projection_second_normal = (
        projection_first_design.T @ projection_second_design
    )
    try:
        projection_first_inverse = np.linalg.inv(projection_first_normal)
        projection_second_inverse = np.linalg.inv(projection_second_normal)
        projection_beta_first = (
            projection_first_inverse @ projection_second_design.T @ outcome
        )
        projection_beta_second = (
            projection_second_inverse @ projection_first_design.T @ outcome
        )
        if not all(
            np.all(np.isfinite(value))
            for value in (
                projection_first_inverse,
                projection_second_inverse,
                projection_beta_first,
                projection_beta_second,
            )
        ):
            raise FloatingPointError("nonfinite projection solve")
    except (np.linalg.LinAlgError, FloatingPointError):
        return VertexSplitIVFit(
            theta_first=theta_first,
            theta_second=theta_second,
            beta_first=nan_beta,
            beta_second=nan_beta.copy(),
            first_design=first_design,
            second_design=second_design,
            first_mediator_residuals=first_residual,
            second_mediator_residuals=second_residual,
            first_normal_inverse=nan_inverse,
            second_normal_inverse=nan_inverse.copy(),
            treatment_index=treatment_index,
            regular=False,
            failure_reason="projection_normal_matrix_singular_or_nonfinite",
            canonical_minimum=canonical_minimum,
            canonical_maximum=canonical_maximum,
            condition_number=np.inf,
            projection_state=None,
        )
    projection_state = DirectionalProjectionState(
        theta_first=initial_theta_first,
        theta_second=initial_theta_second,
        beta_first=projection_beta_first,
        beta_second=projection_beta_second,
        first_design=projection_first_design,
        second_design=projection_second_design,
        first_mediator_residuals=initial_first_residual,
        second_mediator_residuals=initial_second_residual,
        first_normal_inverse=projection_first_inverse,
        second_normal_inverse=projection_second_inverse,
    )

    # Two-sided canonical balancing makes the residual cross Gram the identity while
    # preserving each directional scalar effect exactly.  If C12 = U S V', then the
    # orientation below ensures V2*' M_W V1* / m = I.
    inverse_sqrt_singular = np.power(singular_values, -0.5)
    first_balance = canonical_left * inverse_sqrt_singular
    second_balance = canonical_right_t.T * inverse_sqrt_singular
    first_proxy = first_proxy @ first_balance
    second_proxy = second_proxy @ second_balance
    theta_first = covariate_gram_inverse @ covariates.T @ first_proxy
    theta_second = covariate_gram_inverse @ covariates.T @ second_proxy
    first_residual = first_proxy - covariates @ theta_first
    second_residual = second_proxy - covariates @ theta_second

    # Forward: V1 is the regressor and V2 the instrument.  Reverse swaps the roles.
    first_design = np.column_stack((covariates, first_proxy))
    second_design = np.column_stack((covariates, second_proxy))
    first_normal = second_design.T @ first_design
    second_normal = first_design.T @ second_design
    try:
        beta_first = np.linalg.solve(first_normal, second_design.T @ outcome)
        beta_second = np.linalg.solve(second_normal, first_design.T @ outcome)
        first_normal_inverse = np.linalg.inv(first_normal)
        second_normal_inverse = np.linalg.inv(second_normal)
        if not all(
            np.all(np.isfinite(value))
            for value in (
                beta_first,
                beta_second,
                first_normal_inverse,
                second_normal_inverse,
            )
        ):
            raise FloatingPointError("nonfinite balanced IV solve")
    except (np.linalg.LinAlgError, FloatingPointError):
        return VertexSplitIVFit(
            theta_first=theta_first,
            theta_second=theta_second,
            beta_first=nan_beta,
            beta_second=nan_beta.copy(),
            first_design=first_design,
            second_design=second_design,
            first_mediator_residuals=first_residual,
            second_mediator_residuals=second_residual,
            first_normal_inverse=nan_inverse,
            second_normal_inverse=nan_inverse.copy(),
            treatment_index=treatment_index,
            regular=False,
            failure_reason="balanced_iv_normal_matrix_singular_or_nonfinite",
            canonical_minimum=canonical_minimum,
            canonical_maximum=canonical_maximum,
            condition_number=np.inf,
            projection_state=None,
        )
    return VertexSplitIVFit(
        theta_first=theta_first,
        theta_second=theta_second,
        beta_first=beta_first,
        beta_second=beta_second,
        first_design=first_design,
        second_design=second_design,
        first_mediator_residuals=first_residual,
        second_mediator_residuals=second_residual,
        first_normal_inverse=first_normal_inverse,
        second_normal_inverse=second_normal_inverse,
        treatment_index=treatment_index,
        regular=True,
        failure_reason="",
        canonical_minimum=canonical_minimum,
        canonical_maximum=canonical_maximum,
        condition_number=canonical_maximum / canonical_minimum,
        projection_state=projection_state,
    )


def align_embedding(reference: Array, estimate: Array) -> tuple[Array, Array]:
    """Orthogonally align an estimated embedding to a same-rank reference."""

    if reference.shape != estimate.shape:
        raise ValueError("reference and estimate must have identical shapes")
    left, _, right_t = np.linalg.svd(reference.T @ estimate, full_matrices=False)
    rotation = left @ right_t
    return estimate @ rotation.T, rotation


def estimate_rowwise_omega(positions: Array) -> tuple[Array, Array, Array]:
    """Estimate first-order rowwise ASE covariance matrices.

    For K = Z'Z and reconstructed probabilities p_ij, the returned covariance is

        K^{-1} sum_j p_ij(1-p_ij) z_j z_j' K^{-1}.

    The implementation computes each matrix entry with matrix multiplication, avoiding
    an n-by-n-by-d-by-d temporary array.
    """

    n, rank = positions.shape
    gram_inverse = np.linalg.pinv(
        positions.T @ positions, rcond=BASELINE_PSEUDOINVERSE_RCOND
    )
    reconstructed = np.clip(positions @ positions.T, 0.0, 1.0)
    np.fill_diagonal(reconstructed, 0.0)
    edge_variance = reconstructed * (1.0 - reconstructed)

    middle = np.empty((n, rank, rank), dtype=float)
    for first in range(rank):
        for second in range(first, rank):
            coordinate_product = positions[:, first] * positions[:, second]
            entry = edge_variance @ coordinate_product
            middle[:, first, second] = entry
            middle[:, second, first] = entry
    omega = np.einsum(
        "ab,ibc,cd->iad",
        gram_inverse,
        middle,
        gram_inverse,
        optimize=True,
    )
    return omega, reconstructed, gram_inverse


def oracle_rowwise_omega(
    true_positions: Array,
    probabilities: Array,
    rotation_to_estimate: Array,
) -> tuple[Array, Array]:
    """Compute an oracle covariance ablation in the estimated coordinate system."""

    n, rank = true_positions.shape
    gram_inverse = np.linalg.pinv(
        true_positions.T @ true_positions,
        rcond=BASELINE_PSEUDOINVERSE_RCOND,
    )
    edge_variance = probabilities * (1.0 - probabilities)
    middle = np.empty((n, rank, rank), dtype=float)
    for first in range(rank):
        for second in range(first, rank):
            coordinate_product = true_positions[:, first] * true_positions[:, second]
            entry = edge_variance @ coordinate_product
            middle[:, first, second] = entry
            middle[:, second, first] = entry
    omega_true = np.einsum(
        "ab,ibc,cd->iad",
        gram_inverse,
        middle,
        gram_inverse,
        optimize=True,
    )
    omega_rotated = np.einsum(
        "ab,ibc,cd->iad",
        rotation_to_estimate.T,
        omega_true,
        rotation_to_estimate,
        optimize=True,
    )
    rotated_positions = true_positions @ rotation_to_estimate
    rotated_gram_inverse = np.linalg.pinv(
        rotated_positions.T @ rotated_positions,
        rcond=BASELINE_PSEUDOINVERSE_RCOND,
    )
    return omega_rotated, rotated_gram_inverse


def fit_regression(
    covariates: Array,
    positions: Array,
    outcome: Array,
    omega: Array | None,
    treatment_index: int = 1,
) -> RegressionFit:
    """Fit mediator and outcome models, optionally subtracting ASE error covariance."""

    n, rank = positions.shape
    covariate_count = covariates.shape[1]
    if omega is None:
        omega = np.zeros((n, rank, rank), dtype=float)
    if omega.shape != (n, rank, rank):
        raise ValueError("omega has incompatible shape")

    covariate_gram_inverse = np.linalg.inv(covariates.T @ covariates)
    theta = covariate_gram_inverse @ covariates.T @ positions
    residualized_positions = positions - covariates @ theta
    residualized_outcome = outcome - covariates @ (
        covariate_gram_inverse @ covariates.T @ outcome
    )

    correction = omega.sum(axis=0)
    corrected_position_gram = residualized_positions.T @ residualized_positions - correction
    corrected_position_gram = 0.5 * (
        corrected_position_gram + corrected_position_gram.T
    )
    eigenvalues = np.linalg.eigvalsh(corrected_position_gram)
    raw_min_eigenvalue = float(eigenvalues[0])
    scale = max(
        1.0,
        float(np.trace(residualized_positions.T @ residualized_positions) / rank),
    )
    minimum_admissible_eigenvalue = CORRECTED_GRAM_RELATIVE_TOLERANCE * scale
    nonregular = bool(raw_min_eigenvalue <= minimum_admissible_eigenvalue)
    if nonregular:
        parameter_count = covariate_count + rank
        return RegressionFit(
            theta=theta,
            beta=np.full(parameter_count, np.nan),
            residuals=np.full(n, np.nan),
            mediator_residuals=residualized_positions,
            normal_inverse=np.full((parameter_count, parameter_count), np.nan),
            omega=omega,
            treatment_index=treatment_index,
            failed=True,
            failure_reason=(
                "corrected_position_gram_nonpositive_or_ill_conditioned"
            ),
            raw_min_eigenvalue=raw_min_eigenvalue,
            condition_number=np.inf,
        )
    used_position_gram = corrected_position_gram

    mediator_slope = np.linalg.solve(
        used_position_gram,
        residualized_positions.T @ residualized_outcome,
    )
    covariate_slope = covariate_gram_inverse @ covariates.T @ (
        outcome - positions @ mediator_slope
    )
    beta = np.concatenate((covariate_slope, mediator_slope))

    # Construct the exact block normal matrix corresponding to the FWL solution.  This uses
    # the raw covariance subtraction from Nath--Warren--Paul; nonregular corrected Grams
    # have already failed above rather than being rescued with an unreported ridge.
    effective_correction = (
        residualized_positions.T @ residualized_positions - used_position_gram
    )
    design = np.column_stack((covariates, positions))
    corrected_normal = design.T @ design
    corrected_normal[covariate_count:, covariate_count:] -= effective_correction
    corrected_normal = 0.5 * (corrected_normal + corrected_normal.T)
    normal_inverse = np.linalg.inv(corrected_normal)
    residuals = outcome - design @ beta
    mediator_residuals = positions - covariates @ theta
    condition_number = float(np.linalg.cond(used_position_gram))

    return RegressionFit(
        theta=theta,
        beta=beta,
        residuals=residuals,
        mediator_residuals=mediator_residuals,
        normal_inverse=normal_inverse,
        omega=omega,
        treatment_index=treatment_index,
        failed=False,
        failure_reason="",
        raw_min_eigenvalue=raw_min_eigenvalue,
        condition_number=condition_number,
    )


def point_estimates(fit: RegressionFit, covariate_count: int) -> dict[str, float]:
    """Extract direct and product-of-coefficients indirect estimates."""

    theta_treatment = fit.theta[fit.treatment_index]
    mediator_slope = fit.beta[covariate_count:]
    return {
        "direct": float(fit.beta[fit.treatment_index]),
        "indirect": float(theta_treatment @ mediator_slope),
    }


def _positive_definite_covariance_root(covariance: Array) -> Array | None:
    """Return ``L`` with ``L L' = covariance``, failing on non-PD input."""

    if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
        return None
    covariance = 0.5 * (covariance + covariance.T)
    if not np.all(np.isfinite(covariance)):
        return None
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if float(eigenvalues[0]) <= 0.0:
        return None
    return eigenvectors * np.sqrt(eigenvalues)


def _directional_path_statistics(
    fit: VertexSplitIVFit,
    covariates: Array,
    outcome: Array,
) -> tuple[tuple[Array, Array, Array, Array], tuple[Array, Array, Array, Array]]:
    """Return path estimates and HC covariance matrices in both raw proxy views."""

    if not fit.regular or fit.projection_state is None:
        raise ValueError("directional path statistics require a regular IV fit")
    state = fit.projection_state
    target_count = len(outcome)
    rank = state.theta_first.shape[1]
    covariate_count = covariates.shape[1]
    covariate_gram_inverse = np.linalg.inv(covariates.T @ covariates)
    treatment_weights = covariates @ covariate_gram_inverse[:, fit.treatment_index]
    hc_factor = target_count / max(
        1, target_count - covariate_count - rank
    )

    first_theta_influence = treatment_weights[:, None] * state.first_mediator_residuals
    second_theta_influence = treatment_weights[:, None] * state.second_mediator_residuals
    first_residual = outcome - state.first_design @ state.beta_first
    second_residual = outcome - state.second_design @ state.beta_second
    first_beta_influence = (
        state.second_design * first_residual[:, None]
    ) @ state.first_normal_inverse.T
    second_beta_influence = (
        state.first_design * second_residual[:, None]
    ) @ state.second_normal_inverse.T

    return (
        (
            state.theta_first[fit.treatment_index],
            state.beta_first[covariate_count:],
            hc_factor * (first_theta_influence.T @ first_theta_influence),
            hc_factor
            * (
                first_beta_influence[:, covariate_count:].T
                @ first_beta_influence[:, covariate_count:]
            ),
        ),
        (
            state.theta_second[fit.treatment_index],
            state.beta_second[covariate_count:],
            hc_factor * (second_theta_influence.T @ second_theta_influence),
            hc_factor
            * (
                second_beta_influence[:, covariate_count:].T
                @ second_beta_influence[:, covariate_count:]
            ),
        ),
    )


def bonferroni_ellipsoid_projection_interval(
    fit: VertexSplitIVFit,
    covariates: Array,
    outcome: Array,
    family_vector_count: int,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Project simultaneous path-vector ellipsoids to an invariant NIE interval.

    Each path vector receives a chi-square ellipsoid at marginal error
    ``alpha / family_vector_count``.  For estimates ``a, b``, HC covariances
    ``Sigma_a, Sigma_b``, covariance roots ``L_a, L_b``, and
    ``r = sqrt(chi2.ppf(1 - alpha / family_vector_count, rank))``, the product radius is

    ``r sqrt(b' Sigma_a b) + r sqrt(a' Sigma_b a)``
    ``+ r^2 ||L_a' L_b||_op``.

    The construction is invariant under any nonsingular coordinate change and remains
    valid at either product-null singularity.  A non-PD or nonfinite path covariance
    returns the full real line rather than silently regularizing the ellipsoid.
    """

    if not fit.regular or fit.projection_state is None:
        return -np.inf, np.inf
    if family_vector_count <= 0:
        raise ValueError("family_vector_count must be positive")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between zero and one")

    rank = fit.projection_state.theta_first.shape[1]
    radius = float(
        np.sqrt(chi2.ppf(1.0 - alpha / family_vector_count, df=rank))
    )
    if not np.isfinite(radius):
        return -np.inf, np.inf

    directional_intervals = []
    for theta_path, beta_path, theta_covariance, beta_covariance in (
        _directional_path_statistics(fit, covariates, outcome)
    ):
        theta_root = _positive_definite_covariance_root(theta_covariance)
        beta_root = _positive_definite_covariance_root(beta_covariance)
        required_values = (theta_path, beta_path, theta_covariance, beta_covariance)
        if (
            theta_root is None
            or beta_root is None
            or not all(np.all(np.isfinite(value)) for value in required_values)
        ):
            return -np.inf, np.inf
        theta_linear = float(beta_path @ theta_covariance @ beta_path)
        beta_linear = float(theta_path @ beta_covariance @ theta_path)
        if theta_linear < 0.0 or beta_linear < 0.0:
            return -np.inf, np.inf
        cross_supremum = float(
            np.linalg.norm(theta_root.T @ beta_root, ord=2)
        )
        center = float(theta_path @ beta_path)
        product_radius = (
            radius * sqrt(theta_linear)
            + radius * sqrt(beta_linear)
            + radius**2 * cross_supremum
        )
        if not all(np.isfinite(value) for value in (center, product_radius)):
            return -np.inf, np.inf
        directional_intervals.append(
            (center - product_radius, center + product_radius)
        )
    return (
        0.5 * sum(interval[0] for interval in directional_intervals),
        0.5 * sum(interval[1] for interval in directional_intervals),
    )


def evaluate_vertex_split_iv(
    fit: VertexSplitIVFit,
    covariates: Array,
    outcome: Array,
    truths: dict[str, float],
) -> list[dict[str, float | str | bool]]:
    """Evaluate averaged directional effects with a stacked row-sandwich interval."""

    shared_diagnostics: dict[str, float | bool | str] = {
        "failure_reason": fit.failure_reason,
        "raw_min_eigenvalue": fit.canonical_minimum,
        "raw_max_eigenvalue": fit.canonical_maximum,
        "condition_number": fit.condition_number,
        "independent_edge_variance": np.nan,
        "dyad_edge_variance": np.nan,
        "variance_invalid": 0.0,
    }

    def failed_rows(reason: str) -> list[dict[str, float | str | bool]]:
        failed_diagnostics = {**shared_diagnostics, "failure_reason": reason}
        failed_rows = [
            {
                "method": "vertex_split_iv",
                "interval": "stacked_row",
                "estimand": estimand,
                "estimate": np.nan,
                "truth": truths[estimand],
                "error": np.nan,
                "squared_error": np.nan,
                "se": np.nan,
                "ci_lower": -np.inf,
                "ci_upper": np.inf,
                "covered": True,
                "interval_length": np.inf,
                "failed": True,
                "row_variance": np.nan,
                **failed_diagnostics,
            }
            for estimand in ("direct", "indirect")
        ]
        failed_rows.append(
            {
                **failed_rows[-1],
                "interval": "bonferroni_ellipsoid",
                "estimand": "indirect",
                "truth": truths["indirect"],
            }
        )
        return failed_rows

    if not fit.regular:
        return failed_rows(fit.failure_reason)

    target_count = len(outcome)
    covariate_count = covariates.shape[1]
    rank = fit.theta_first.shape[1]
    first_mediator_slope = fit.beta_first[covariate_count:]
    second_mediator_slope = fit.beta_second[covariate_count:]
    first_theta_treatment = fit.theta_first[fit.treatment_index]
    second_theta_treatment = fit.theta_second[fit.treatment_index]

    direct_estimate = 0.5 * (
        fit.beta_first[fit.treatment_index]
        + fit.beta_second[fit.treatment_index]
    )
    indirect_estimate = 0.5 * (
        first_theta_treatment @ first_mediator_slope
        + second_theta_treatment @ second_mediator_slope
    )
    reduced_treatment = float(
        (
            np.linalg.solve(
                covariates.T @ covariates,
                covariates.T @ outcome,
            )
        )[fit.treatment_index]
    )
    total_identity_error = abs(
        float(direct_estimate + indirect_estimate) - reduced_treatment
    )
    shared_diagnostics["total_identity_error"] = total_identity_error

    covariate_gram_inverse = np.linalg.inv(covariates.T @ covariates)
    treatment_weights = covariates @ covariate_gram_inverse[:, fit.treatment_index]
    first_theta_influence = (
        treatment_weights[:, None] * fit.first_mediator_residuals
    )
    second_theta_influence = (
        treatment_weights[:, None] * fit.second_mediator_residuals
    )
    first_outcome_residual = outcome - fit.first_design @ fit.beta_first
    second_outcome_residual = outcome - fit.second_design @ fit.beta_second
    first_beta_influence = (
        fit.second_design * first_outcome_residual[:, None]
    ) @ fit.first_normal_inverse.T
    second_beta_influence = (
        fit.first_design * second_outcome_residual[:, None]
    ) @ fit.second_normal_inverse.T

    direct_influence = 0.5 * (
        first_beta_influence[:, fit.treatment_index]
        + second_beta_influence[:, fit.treatment_index]
    )
    indirect_influence = 0.5 * (
        first_theta_influence @ first_mediator_slope
        + first_beta_influence[:, covariate_count:] @ first_theta_treatment
        + second_theta_influence @ second_mediator_slope
        + second_beta_influence[:, covariate_count:] @ second_theta_treatment
    )
    hc_factor = target_count / max(1, target_count - covariate_count - rank)

    rows: list[dict[str, float | str | bool]] = []
    for estimand, estimate, influence in (
        ("direct", direct_estimate, direct_influence),
        ("indirect", indirect_estimate, indirect_influence),
    ):
        with np.errstate(over="ignore", invalid="ignore"):
            variance = float(hc_factor * np.sum(influence**2))
        se = sqrt(max(variance, 0.0))
        lower = estimate - 1.959963984540054 * se
        upper = estimate + 1.959963984540054 * se
        if not all(
            np.isfinite(value)
            for value in (estimate, variance, se, lower, upper)
        ):
            return failed_rows("nonfinite_effect_or_standard_error")
        truth = truths[estimand]
        rows.append(
            {
                "method": "vertex_split_iv",
                "interval": "stacked_row",
                "estimand": estimand,
                "estimate": float(estimate),
                "truth": truth,
                "error": float(estimate - truth),
                "squared_error": float((estimate - truth) ** 2),
                "se": se,
                "ci_lower": lower,
                "ci_upper": upper,
                "covered": bool(lower <= truth <= upper),
                "interval_length": upper - lower,
                "failed": False,
                "row_variance": variance,
                **shared_diagnostics,
            }
        )
    projection_lower, projection_upper = bonferroni_ellipsoid_projection_interval(
        fit,
        covariates,
        outcome,
        family_vector_count=4,
    )
    projection_length = projection_upper - projection_lower
    projection_valid = all(
        np.isfinite(value)
        for value in (projection_lower, projection_upper, projection_length)
    )
    if projection_valid:
        rows.append(
            {
                "method": "vertex_split_iv",
                "interval": "bonferroni_ellipsoid",
                "estimand": "indirect",
                "estimate": float(indirect_estimate),
                "truth": truths["indirect"],
                "error": float(indirect_estimate - truths["indirect"]),
                "squared_error": float(
                    (indirect_estimate - truths["indirect"]) ** 2
                ),
                "se": np.nan,
                "ci_lower": projection_lower,
                "ci_upper": projection_upper,
                "covered": bool(
                    projection_lower <= truths["indirect"] <= projection_upper
                ),
                "interval_length": projection_length,
                "failed": False,
                "row_variance": np.nan,
                **shared_diagnostics,
            }
        )
    else:
        rows.append(
            {
                "method": "vertex_split_iv",
                "interval": "bonferroni_ellipsoid",
                "estimand": "indirect",
                "estimate": np.nan,
                "truth": truths["indirect"],
                "error": np.nan,
                "squared_error": np.nan,
                "se": np.nan,
                "ci_lower": -np.inf,
                "ci_upper": np.inf,
                "covered": True,
                "interval_length": np.inf,
                "failed": True,
                "row_variance": np.nan,
                **shared_diagnostics,
                "failure_reason": (
                    "ellipsoid_path_covariance_nonpositive_or_nonfinite"
                ),
            }
        )
    return rows


def evaluate_rotating_vertex_iv(
    fits: list[VertexSplitIVFit],
    covariates_by_fold: list[Array],
    outcomes_by_fold: list[Array],
    truths: dict[str, float],
    anchor_eigenvalues: list[float],
    anchor_signal_ratios: list[float],
) -> list[dict[str, float | str | bool]]:
    """Fold-size-weight scalar effects across all three target roles.

    ``joint_row`` is the primary theorem interval: it combines the row influence functions
    across the three disjoint target roles without naming the graph-dependent folds
    independent. ``fold_dependence_bound`` uses the Cauchy upper bound
    ``sum_f w_f se_f`` and is reported only as a finite-sample sensitivity analysis that
    permits arbitrary covariance among fold estimates. The null-safe Bonferroni ellipsoid
    interval separately uses a familywise union bound over all folds and directions.
    """

    if not (
        len(fits) == len(covariates_by_fold) == len(outcomes_by_fold) == 3
    ):
        raise ValueError("rotating vertex IV requires exactly three folds")
    fold_sizes = np.asarray([len(outcome) for outcome in outcomes_by_fold], dtype=float)
    weights = fold_sizes / fold_sizes.sum()
    fold_rows = [
        evaluate_vertex_split_iv(fit, covariates, outcome, truths)
        for fit, covariates, outcome in zip(
            fits, covariates_by_fold, outcomes_by_fold
        )
    ]
    evaluated_failure_reasons = [
        str(row["failure_reason"])
        for rows_for_fold in fold_rows
        for row in rows_for_fold
        if (
            row["interval"] == "stacked_row"
            and bool(row["failed"])
            and str(row["failure_reason"])
        )
    ]
    failed = any(not fit.regular for fit in fits) or bool(
        evaluated_failure_reasons
    )
    failure_reason = ";".join(
        dict.fromkeys(
            [fit.failure_reason for fit in fits if fit.failure_reason]
            + evaluated_failure_reasons
        )
    )
    minimum_canonical = float(min(fit.canonical_minimum for fit in fits))
    maximum_canonical = float(max(fit.canonical_maximum for fit in fits))
    maximum_condition = float(max(fit.condition_number for fit in fits))
    minimum_anchor_eigenvalue = float(min(anchor_eigenvalues))
    minimum_anchor_signal_ratio = float(min(anchor_signal_ratios))
    maximum_identity_error = float(
        max(
            row[0].get("total_identity_error", np.nan)
            for row in fold_rows
            if row
        )
    )

    if failed:
        return [
            {
                "method": "vertex_rotate_iv",
                "interval": interval_type,
                "estimand": estimand,
                "estimate": np.nan,
                "truth": truths[estimand],
                "error": np.nan,
                "squared_error": np.nan,
                "se": np.nan,
                "ci_lower": -np.inf,
                "ci_upper": np.inf,
                "covered": True,
                "interval_length": np.inf,
                "failed": True,
                "failure_reason": failure_reason,
                "raw_min_eigenvalue": minimum_canonical,
                "raw_max_eigenvalue": maximum_canonical,
                "condition_number": maximum_condition,
                "row_variance": np.nan,
                "independent_edge_variance": np.nan,
                "dyad_edge_variance": np.nan,
                "variance_invalid": 0.0,
                "minimum_anchor_eigenvalue": minimum_anchor_eigenvalue,
                "minimum_anchor_signal_ratio": minimum_anchor_signal_ratio,
                "total_identity_error": maximum_identity_error,
            }
            for interval_type, estimand in (
                ("joint_row", "direct"),
                ("joint_row", "indirect"),
                ("fold_dependence_bound", "direct"),
                ("fold_dependence_bound", "indirect"),
                ("bonferroni_ellipsoid", "indirect"),
            )
        ]

    rows: list[dict[str, float | str | bool]] = []
    for estimand in ("direct", "indirect"):
        effect_rows = [
            next(
                row
                for row in rows_for_fold
                if row["estimand"] == estimand
                and row["interval"] == "stacked_row"
            )
            for rows_for_fold in fold_rows
        ]
        estimates = np.asarray([float(row["estimate"]) for row in effect_rows])
        fold_standard_errors = np.asarray([float(row["se"]) for row in effect_rows])
        estimate = float(weights @ estimates)
        standard_errors = {
            "joint_row": float(
                np.sqrt(np.sum((weights * fold_standard_errors) ** 2))
            ),
            "fold_dependence_bound": float(
                np.sum(weights * fold_standard_errors)
            ),
        }
        for interval_type, se in standard_errors.items():
            lower = estimate - 1.959963984540054 * se
            upper = estimate + 1.959963984540054 * se
            truth = truths[estimand]
            rows.append(
                {
                    "method": "vertex_rotate_iv",
                    "interval": interval_type,
                    "estimand": estimand,
                    "estimate": estimate,
                    "truth": truth,
                    "error": estimate - truth,
                    "squared_error": (estimate - truth) ** 2,
                    "se": se,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "covered": bool(lower <= truth <= upper),
                    "interval_length": upper - lower,
                    "failed": False,
                    "failure_reason": "",
                    "raw_min_eigenvalue": minimum_canonical,
                    "raw_max_eigenvalue": maximum_canonical,
                    "condition_number": maximum_condition,
                    "row_variance": se**2,
                    "independent_edge_variance": np.nan,
                    "dyad_edge_variance": np.nan,
                    "variance_invalid": 0.0,
                    "minimum_anchor_eigenvalue": minimum_anchor_eigenvalue,
                    "minimum_anchor_signal_ratio": minimum_anchor_signal_ratio,
                    "total_identity_error": maximum_identity_error,
                }
            )

    projection_intervals = [
        bonferroni_ellipsoid_projection_interval(
            fit,
            covariates,
            outcome,
            family_vector_count=12,
        )
        for fit, covariates, outcome in zip(
            fits, covariates_by_fold, outcomes_by_fold
        )
    ]
    projection_lower = float(
        weights @ np.asarray([interval[0] for interval in projection_intervals])
    )
    projection_upper = float(
        weights @ np.asarray([interval[1] for interval in projection_intervals])
    )
    indirect_point_rows = [
        next(
            row
            for row in rows_for_fold
            if row["estimand"] == "indirect"
            and row["interval"] == "stacked_row"
        )
        for rows_for_fold in fold_rows
    ]
    indirect_estimate = float(
        weights
        @ np.asarray([float(row["estimate"]) for row in indirect_point_rows])
    )
    projection_length = projection_upper - projection_lower
    projection_valid = all(
        np.isfinite(value)
        for value in (projection_lower, projection_upper, projection_length)
    )
    projection_row = {
        "method": "vertex_rotate_iv",
        "interval": "bonferroni_ellipsoid",
        "estimand": "indirect",
        "truth": truths["indirect"],
        "se": np.nan,
        "row_variance": np.nan,
        "independent_edge_variance": np.nan,
        "dyad_edge_variance": np.nan,
        "variance_invalid": 0.0,
        "raw_min_eigenvalue": minimum_canonical,
        "raw_max_eigenvalue": maximum_canonical,
        "condition_number": maximum_condition,
        "minimum_anchor_eigenvalue": minimum_anchor_eigenvalue,
        "minimum_anchor_signal_ratio": minimum_anchor_signal_ratio,
        "total_identity_error": maximum_identity_error,
    }
    if projection_valid:
        rows.append(
            {
                **projection_row,
                "estimate": indirect_estimate,
                "error": indirect_estimate - truths["indirect"],
                "squared_error": (indirect_estimate - truths["indirect"]) ** 2,
                "ci_lower": projection_lower,
                "ci_upper": projection_upper,
                "covered": bool(
                    projection_lower <= truths["indirect"] <= projection_upper
                ),
                "interval_length": projection_length,
                "failed": False,
                "failure_reason": "",
            }
        )
    else:
        rows.append(
            {
                **projection_row,
                "estimate": np.nan,
                "error": np.nan,
                "squared_error": np.nan,
                "ci_lower": -np.inf,
                "ci_upper": np.inf,
                "covered": True,
                "interval_length": np.inf,
                "failed": True,
                "failure_reason": (
                    "ellipsoid_path_covariance_nonpositive_or_nonfinite"
                ),
            }
        )
    return rows


def _row_influence(
    fit: RegressionFit,
    covariates: Array,
    positions: Array,
    outcome: Array,
    estimand: str,
) -> tuple[Array, Array]:
    """Return rowwise target influence and derivative with respect to each position."""

    n, rank = positions.shape
    covariate_count = covariates.shape[1]
    design = np.column_stack((covariates, positions))
    mediator_slope = fit.beta[covariate_count:]
    theta_treatment = fit.theta[fit.treatment_index]

    covariate_gram_inverse = np.linalg.inv(covariates.T @ covariates)
    treatment_weights = covariates @ covariate_gram_inverse[:, fit.treatment_index]
    theta_influence = treatment_weights[:, None] * fit.mediator_residuals

    beta_score = design * fit.residuals[:, None]
    beta_score[:, covariate_count:] += np.einsum(
        "ijk,k->ij", fit.omega, mediator_slope, optimize=True
    )
    beta_influence = beta_score @ fit.normal_inverse.T

    beta_gradient = np.zeros(covariate_count + rank)
    if estimand == "indirect":
        beta_gradient[covariate_count:] = theta_treatment
        target_influence = (
            theta_influence @ mediator_slope
            + beta_influence[:, covariate_count:] @ theta_treatment
        )
        direct_position_term = treatment_weights[:, None] * mediator_slope
    elif estimand == "direct":
        beta_gradient[fit.treatment_index] = 1.0
        target_influence = beta_influence[:, fit.treatment_index]
        direct_position_term = np.zeros((n, rank))
    else:
        raise ValueError("estimand must be 'direct' or 'indirect'")

    # Differentiate the corrected normal equations while holding the plug-in covariance
    # fixed.  The omitted derivative of Omega is second order under the intended regime;
    # the simulation is specifically designed to reveal if that approximation is inadequate.
    left_normal = beta_gradient @ fit.normal_inverse
    left_position = left_normal[covariate_count:]
    left_design = design @ left_normal
    position_gradient = (
        direct_position_term
        + fit.residuals[:, None] * left_position[None, :]
        - left_design[:, None] * mediator_slope[None, :]
    )
    return target_influence, position_gradient


def evaluate_matched_oracle_folds(
    covariates: Array,
    true_positions: Array,
    outcome: Array,
    target_groups: Sequence[NDArray[np.int64]],
    truths: dict[str, float],
) -> list[dict[str, float | str | bool]]:
    """Fit and combine true-position regressions on the IV target partition.

    In each target group ``I_f``, the mediator and outcome regressions are fitted using
    only rows in ``I_f``.  For scalar effect ``psi``, group size ``m_f``, total size
    ``n``, parameter count ``q = p + d``, and the usual fold-regression influence
    contribution ``phi_fi``, this matched oracle reports

    ``psi_hat = sum_f (m_f / n) psi_hat_f`` and
    ``V_hat = sum_f (m_f / n)^2 [m_f / (m_f - q)] sum_i phi_fi^2``.

    Thus the point aggregation exactly matches rotating IV's fold-size weights, while
    the row-HC variance is formed from the combined influence contributions of the
    disjoint target-node groups.
    """

    n, rank = true_positions.shape
    if covariates.shape[0] != n or len(outcome) != n:
        raise ValueError("matched oracle inputs must have the same row count")
    groups = _validated_three_way_partition(n, target_groups)
    covariate_count = covariates.shape[1]
    parameter_count = covariate_count + rank
    fold_sizes = np.asarray([len(group) for group in groups], dtype=float)
    weights = fold_sizes / float(n)
    fits = [
        fit_regression(
            covariates[group],
            true_positions[group],
            outcome[group],
            omega=None,
        )
        for group in groups
    ]

    minimum_eigenvalue = float(min(fit.raw_min_eigenvalue for fit in fits))
    maximum_condition = float(max(fit.condition_number for fit in fits))
    failure_reasons = [fit.failure_reason for fit in fits if fit.failure_reason]
    if any(fit.failed for fit in fits):
        failure_reason = ";".join(dict.fromkeys(failure_reasons))
    elif np.any(fold_sizes <= parameter_count):
        failure_reason = "matched_oracle_fold_has_insufficient_residual_degrees_of_freedom"
    else:
        failure_reason = ""

    shared_diagnostics: dict[str, float | str] = {
        "raw_min_eigenvalue": minimum_eigenvalue,
        "raw_max_eigenvalue": np.nan,
        "condition_number": maximum_condition,
        "independent_edge_variance": np.nan,
        "dyad_edge_variance": np.nan,
        "variance_invalid": 0.0,
    }

    def failed_rows(reason: str) -> list[dict[str, float | str | bool]]:
        return [
            {
                "method": "oracle_positions_matched_folds",
                "interval": "combined_row_hc",
                "estimand": estimand,
                "estimate": np.nan,
                "truth": truths[estimand],
                "error": np.nan,
                "squared_error": np.nan,
                "se": np.nan,
                "ci_lower": -np.inf,
                "ci_upper": np.inf,
                "covered": True,
                "interval_length": np.inf,
                "failed": True,
                "failure_reason": reason,
                "row_variance": np.nan,
                **shared_diagnostics,
            }
            for estimand in ("direct", "indirect")
        ]

    if failure_reason:
        return failed_rows(failure_reason)

    fold_estimates = [point_estimates(fit, covariate_count) for fit in fits]
    identity_errors = []
    for group, fit, estimates in zip(groups, fits, fold_estimates):
        reduced_treatment = float(
            np.linalg.solve(
                covariates[group].T @ covariates[group],
                covariates[group].T @ outcome[group],
            )[fit.treatment_index]
        )
        identity_errors.append(
            abs(estimates["direct"] + estimates["indirect"] - reduced_treatment)
        )
    shared_diagnostics["total_identity_error"] = float(max(identity_errors))

    rows: list[dict[str, float | str | bool]] = []
    for estimand in ("direct", "indirect"):
        estimates = np.asarray(
            [fold[estimand] for fold in fold_estimates], dtype=float
        )
        estimate = float(weights @ estimates)
        variance = 0.0
        for weight, fold_size, group, fit in zip(
            weights, fold_sizes, groups, fits
        ):
            influence, _ = _row_influence(
                fit,
                covariates[group],
                true_positions[group],
                outcome[group],
                estimand,
            )
            hc_factor = fold_size / (fold_size - parameter_count)
            variance += float(weight**2 * hc_factor * np.sum(influence**2))
        se = sqrt(max(variance, 0.0))
        lower = estimate - 1.959963984540054 * se
        upper = estimate + 1.959963984540054 * se
        if not all(np.isfinite(value) for value in (estimate, variance, se, lower, upper)):
            return failed_rows("matched_oracle_nonfinite_effect_or_standard_error")
        truth = truths[estimand]
        rows.append(
            {
                "method": "oracle_positions_matched_folds",
                "interval": "combined_row_hc",
                "estimand": estimand,
                "estimate": estimate,
                "truth": truth,
                "error": estimate - truth,
                "squared_error": (estimate - truth) ** 2,
                "se": se,
                "ci_lower": lower,
                "ci_upper": upper,
                "covered": bool(lower <= truth <= upper),
                "interval_length": upper - lower,
                "failed": False,
                "failure_reason": "",
                "row_variance": variance,
                **shared_diagnostics,
            }
        )
    return rows


def standard_error(
    fit: RegressionFit,
    covariates: Array,
    positions: Array,
    outcome: Array,
    estimand: str,
    edge_probabilities: Array | None = None,
    embedding_gram_inverse: Array | None = None,
    spectral_omega: Array | None = None,
) -> tuple[float, dict[str, float]]:
    """Compute row-HC or dyad-adjusted delta-method standard errors.

    When graph quantities are supplied, the independent-row approximation to embedding
    noise is removed and replaced by the covariance induced by shared undirected dyads.
    This is a first-order multiplier-equivalent calculation and is much faster than
    repeatedly recomputing an eigendecomposition.
    """

    n = positions.shape[0]
    parameter_count = covariates.shape[1] + positions.shape[1]
    row_influence, position_gradient = _row_influence(
        fit, covariates, positions, outcome, estimand
    )
    hc_factor = n / max(1, n - parameter_count)
    with np.errstate(over="ignore", invalid="ignore"):
        row_variance = float(hc_factor * np.sum(row_influence**2))
    diagnostics = {
        "row_variance": row_variance,
        "independent_edge_variance": np.nan,
        "dyad_edge_variance": np.nan,
        "variance_invalid": 0.0,
    }

    if (
        edge_probabilities is None
        or embedding_gram_inverse is None
        or spectral_omega is None
    ):
        if not np.isfinite(row_variance) or row_variance < 0.0:
            diagnostics["variance_invalid"] = 1.0
            return np.nan, diagnostics
        return sqrt(row_variance), diagnostics

    independent_edge_variance = float(
        np.einsum(
            "ij,ijk,ik->",
            position_gradient,
            spectral_omega,
            position_gradient,
            optimize=True,
        )
    )
    edge_variance = edge_probabilities * (1.0 - edge_probabilities)
    propagation = positions @ embedding_gram_inverse
    endpoint_contribution = position_gradient @ propagation.T
    dyad_coefficient = endpoint_contribution + endpoint_contribution.T
    np.fill_diagonal(dyad_coefficient, 0.0)
    dyad_edge_variance = float(
        0.5 * np.sum(edge_variance * dyad_coefficient**2)
    )
    adjusted_variance = row_variance - independent_edge_variance + dyad_edge_variance
    variance_invalid = float(
        not np.isfinite(adjusted_variance) or adjusted_variance < 0.0
    )
    diagnostics.update(
        {
            "independent_edge_variance": independent_edge_variance,
            "dyad_edge_variance": dyad_edge_variance,
            "variance_invalid": variance_invalid,
        }
    )
    if variance_invalid:
        return np.nan, diagnostics
    return sqrt(adjusted_variance), diagnostics


def evaluate_fit(
    fit: RegressionFit,
    covariates: Array,
    positions: Array,
    outcome: Array,
    method: str,
    truths: dict[str, float],
    graph_variance: tuple[Array, Array, Array] | None = None,
) -> list[dict[str, float | str | bool]]:
    """Create tidy result rows for both estimands and available interval types."""

    interval_types: Iterable[str] = (
        ("hc", "dyad") if graph_variance is not None else ("hc",)
    )
    if fit.failed:
        return [
            {
                "method": method,
                "interval": interval_type,
                "estimand": estimand,
                "estimate": np.nan,
                "truth": truths[estimand],
                "error": np.nan,
                "squared_error": np.nan,
                "se": np.nan,
                "ci_lower": -np.inf,
                "ci_upper": np.inf,
                "covered": True,
                "interval_length": np.inf,
                "failed": True,
                "failure_reason": fit.failure_reason,
                "raw_min_eigenvalue": fit.raw_min_eigenvalue,
                "raw_max_eigenvalue": np.nan,
                "condition_number": np.inf,
                "row_variance": np.nan,
                "independent_edge_variance": np.nan,
                "dyad_edge_variance": np.nan,
                "variance_invalid": 0.0,
            }
            for interval_type in interval_types
            for estimand in ("direct", "indirect")
        ]

    estimates = point_estimates(fit, covariates.shape[1])
    rows: list[dict[str, float | str | bool]] = []
    for estimand, estimate in estimates.items():
        for interval_type in interval_types:
            if interval_type == "dyad":
                (
                    edge_probabilities,
                    embedding_gram_inverse,
                    spectral_omega,
                ) = graph_variance
            else:
                edge_probabilities = None
                embedding_gram_inverse = None
                spectral_omega = None
            se, diagnostics = standard_error(
                fit,
                covariates,
                positions,
                outcome,
                estimand,
                edge_probabilities=edge_probabilities,
                embedding_gram_inverse=embedding_gram_inverse,
                spectral_omega=spectral_omega,
            )
            lower = estimate - 1.959963984540054 * se
            upper = estimate + 1.959963984540054 * se
            truth = truths[estimand]
            if not all(
                np.isfinite(value)
                for value in (estimate, se, lower, upper)
            ):
                rows.append(
                    {
                        "method": method,
                        "interval": interval_type,
                        "estimand": estimand,
                        "estimate": np.nan,
                        "truth": truth,
                        "error": np.nan,
                        "squared_error": np.nan,
                        "se": np.nan,
                        "ci_lower": -np.inf,
                        "ci_upper": np.inf,
                        "covered": True,
                        "interval_length": np.inf,
                        "failed": True,
                        "failure_reason": "nonfinite_or_negative_variance",
                        "raw_min_eigenvalue": fit.raw_min_eigenvalue,
                        "raw_max_eigenvalue": np.nan,
                        "condition_number": fit.condition_number,
                        **diagnostics,
                    }
                )
                continue
            rows.append(
                {
                    "method": method,
                    "interval": interval_type,
                    "estimand": estimand,
                    "estimate": estimate,
                    "truth": truth,
                    "error": estimate - truth,
                    "squared_error": (estimate - truth) ** 2,
                    "se": se,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "covered": bool(lower <= truth <= upper),
                    "interval_length": upper - lower,
                    "failed": False,
                    "failure_reason": "",
                    "raw_min_eigenvalue": fit.raw_min_eigenvalue,
                    "raw_max_eigenvalue": np.nan,
                    "condition_number": fit.condition_number,
                    **diagnostics,
                }
            )
    return rows
