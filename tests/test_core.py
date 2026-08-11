"""Focused correctness tests for the sparse-network mediation implementation."""

from __future__ import annotations

from dataclasses import replace

import numpy as np


from sparsemed.core import (
    _inverse_square_root,
    _row_influence,
    adjacency_spectral_embedding,
    bonferroni_ellipsoid_projection_interval,
    estimate_rowwise_omega,
    evaluate_fit,
    evaluate_matched_oracle_folds,
    evaluate_rotating_vertex_iv,
    evaluate_vertex_split_iv,
    fit_regression,
    fit_vertex_split_iv,
    generate_sample,
    oracle_rowwise_omega,
    point_estimates,
    NonPositiveSignalEigenvalueError,
    three_way_vertex_partition,
    vertex_split_proxy_folds,
)


def test_inverse_square_root_uses_a_scale_relative_pd_check() -> None:
    """Sparse proxy Grams may vanish in scale without losing conditioning."""

    well_conditioned = 1e-20 * np.array([[2.0, 0.3], [0.3, 1.0]])
    inverse_root = _inverse_square_root(well_conditioned)
    assert inverse_root is not None
    assert np.allclose(
        inverse_root @ well_conditioned @ inverse_root,
        np.eye(2),
        rtol=1e-10,
        atol=1e-10,
    )

    scale_invariant_near_singularity = np.diag([1e-34, 1e-20])
    assert _inverse_square_root(scale_invariant_near_singularity) is None


def test_dgp_uses_deterministic_degree_calibration_without_clipping() -> None:
    sample = generate_sample(
        n=180,
        degree_regime="2log",
        scenario="main",
        rng=np.random.default_rng(12),
    )
    expected_sparsity = sample.target_degree / (
        179 * (0.60**2 + 0.52**2)
    )
    assert np.isclose(sample.sparsity, expected_sparsity)
    assert abs(sample.expected_degree - sample.target_degree) / sample.target_degree < 0.15
    assert np.min(sample.probabilities) >= 0.0
    assert np.max(sample.probabilities) < 0.95
    assert np.allclose(sample.adjacency, sample.adjacency.T)
    assert np.all(np.diag(sample.adjacency) == 0.0)
    theta = np.linalg.solve(
        sample.fit_covariates.T @ sample.fit_covariates,
        sample.fit_covariates.T @ sample.normalized_positions,
    )
    mediator_residuals = (
        sample.normalized_positions - sample.fit_covariates @ theta
    )
    residual_condition = np.linalg.cond(
        mediator_residuals.T @ mediator_residuals
    )
    assert residual_condition < 1.5


def test_plugin_omega_is_symmetric_positive_semidefinite() -> None:
    sample = generate_sample(
        n=160,
        degree_regime="2log",
        scenario="main",
        rng=np.random.default_rng(19),
    )
    embedding = adjacency_spectral_embedding(sample.adjacency, rank=2)
    omega, reconstructed, _ = estimate_rowwise_omega(embedding)
    assert np.allclose(omega, np.swapaxes(omega, 1, 2), atol=1e-10)
    assert np.min(np.linalg.eigvalsh(omega)) >= -1e-10
    assert np.all((0.0 <= reconstructed) & (reconstructed <= 1.0))


def test_oracle_rowwise_omega_is_orthogonally_equivariant() -> None:
    rng = np.random.default_rng(205)
    true_positions = rng.uniform(0.04, 0.20, size=(80, 2))
    probabilities = true_positions @ true_positions.T
    np.fill_diagonal(probabilities, 0.0)
    angle = 0.73
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )

    omega, gram_inverse = oracle_rowwise_omega(
        true_positions, probabilities, np.eye(2)
    )
    rotated_omega, rotated_gram_inverse = oracle_rowwise_omega(
        true_positions, probabilities, rotation
    )

    expected_omega = np.einsum(
        "ab,ibc,cd->iad",
        rotation.T,
        omega,
        rotation,
        optimize=True,
    )
    assert np.allclose(rotated_omega, expected_omega, rtol=1e-11, atol=1e-12)
    assert np.allclose(
        rotated_gram_inverse,
        rotation.T @ gram_inverse @ rotation,
        rtol=1e-11,
        atol=1e-12,
    )


def test_position_derivative_matches_finite_difference() -> None:
    rng = np.random.default_rng(4)
    n = 120
    treatment = rng.binomial(1, 0.5, n)
    control = rng.normal(size=n)
    covariates = np.column_stack((np.ones(n), treatment, control))
    positions = covariates @ np.array([[0.4, 0.3], [0.1, -0.08], [0.05, 0.03]])
    positions += rng.normal(scale=0.08, size=(n, 2))
    outcome = covariates @ np.array([0.2, 0.3, -0.1])
    outcome += positions @ np.array([1.2, -0.7]) + rng.normal(scale=0.5, size=n)

    fit = fit_regression(covariates, positions, outcome, omega=None)
    _, derivative = _row_influence(fit, covariates, positions, outcome, "indirect")
    row = 17
    direction = np.array([0.6, -0.8])
    epsilon = 1e-6
    perturbed = positions.copy()
    perturbed[row] += epsilon * direction
    perturbed_fit = fit_regression(covariates, perturbed, outcome, omega=None)
    base = point_estimates(fit, covariates.shape[1])["indirect"]
    changed = point_estimates(perturbed_fit, covariates.shape[1])["indirect"]
    numerical = (changed - base) / epsilon
    analytic = float(derivative[row] @ direction)
    assert np.isclose(numerical, analytic, rtol=3e-4, atol=3e-6)


def test_eiv_subtraction_reduces_classical_attenuation() -> None:
    rng = np.random.default_rng(44)
    n = 12_000
    treatment = rng.binomial(1, 0.5, n)
    control = rng.normal(size=n)
    covariates = np.column_stack((np.ones(n), treatment, control))
    theta = np.array([[0.3, 0.2], [0.12, -0.07], [0.04, 0.05]])
    positions = covariates @ theta + rng.normal(scale=0.25, size=(n, 2))
    mediator_slope = np.array([1.4, -0.9])
    outcome = (
        covariates @ np.array([0.0, 0.25, 0.1])
        + positions @ mediator_slope
        + rng.normal(scale=0.7, size=n)
    )
    measurement_sd = 0.18
    noisy_positions = positions + rng.normal(
        scale=measurement_sd, size=positions.shape
    )
    omega = np.repeat(
        (measurement_sd**2 * np.eye(2))[None, :, :], n, axis=0
    )

    naive = fit_regression(covariates, noisy_positions, outcome, omega=None)
    corrected = fit_regression(covariates, noisy_positions, outcome, omega=omega)
    truth = float(theta[1] @ mediator_slope)
    naive_error = abs(point_estimates(naive, 3)["indirect"] - truth)
    corrected_error = abs(point_estimates(corrected, 3)["indirect"] - truth)
    assert corrected_error < 0.5 * naive_error


def test_vertex_anchor_iv_reduces_independent_proxy_attenuation() -> None:
    rng = np.random.default_rng(91)
    n = 20_000
    treatment = rng.binomial(1, 0.5, n)
    control = rng.normal(size=n)
    covariates = np.column_stack((np.ones(n), treatment, control))
    theta = np.array([[0.2, 0.4], [0.10, -0.06], [0.03, 0.02]])
    positions = covariates @ theta + rng.normal(scale=0.30, size=(n, 2))
    mediator_slope = np.array([1.3, -0.8])
    outcome = (
        covariates @ np.array([0.0, 0.2, -0.1])
        + positions @ mediator_slope
        + rng.normal(scale=0.8, size=n)
    )
    first_proxy = positions + rng.normal(scale=0.24, size=positions.shape)
    second_proxy = positions + rng.normal(scale=0.24, size=positions.shape)
    average_proxy = 0.5 * (first_proxy + second_proxy)

    naive = fit_regression(covariates, average_proxy, outcome, omega=None)
    truth = float(theta[1] @ mediator_slope)
    naive_error = abs(point_estimates(naive, 3)["indirect"] - truth)

    vertex_split = fit_vertex_split_iv(
        covariates, first_proxy, second_proxy, outcome
    )
    assert vertex_split.regular
    vertex_estimate = 0.5 * (
        vertex_split.theta_first[1]
        @ vertex_split.beta_first[covariates.shape[1] :]
        + vertex_split.theta_second[1]
        @ vertex_split.beta_second[covariates.shape[1] :]
    )
    assert abs(vertex_estimate - truth) < 0.5 * naive_error

    first_transform = np.array([[1.7, 0.3], [-0.2, 0.8]])
    second_transform = np.array([[0.9, -0.4], [0.25, 1.4]])
    transformed_fit = fit_vertex_split_iv(
        covariates,
        first_proxy @ first_transform,
        second_proxy @ second_transform,
        outcome,
    )
    transformed_estimate = 0.5 * (
        transformed_fit.theta_first[1]
        @ transformed_fit.beta_first[covariates.shape[1] :]
        + transformed_fit.theta_second[1]
        @ transformed_fit.beta_second[covariates.shape[1] :]
    )
    transformed_direct = 0.5 * (
        transformed_fit.beta_first[1] + transformed_fit.beta_second[1]
    )
    original_direct = 0.5 * (
        vertex_split.beta_first[1] + vertex_split.beta_second[1]
    )
    assert transformed_fit.regular
    assert np.isclose(transformed_estimate, vertex_estimate, atol=1e-10)
    assert np.isclose(transformed_direct, original_direct, atol=1e-10)

    reduced_treatment = np.linalg.solve(
        covariates.T @ covariates, covariates.T @ outcome
    )[1]
    assert np.isclose(
        vertex_estimate + original_direct, reduced_treatment, atol=1e-10
    )

    original_projection = bonferroni_ellipsoid_projection_interval(
        vertex_split,
        covariates,
        outcome,
        family_vector_count=12,
    )
    # Full nonsingular shears exercise general-linear, not merely scale/sign,
    # invariance of the path-vector confidence sets.
    first_shear = np.array([[12.0, 7.0], [0.1, 0.35]])
    second_shear = np.array([[0.18, -4.0], [0.03, 6.0]])
    sheared_fit = fit_vertex_split_iv(
        covariates,
        first_proxy @ first_shear,
        second_proxy @ second_shear,
        outcome,
    )
    sheared_projection = bonferroni_ellipsoid_projection_interval(
        sheared_fit,
        covariates,
        outcome,
        family_vector_count=12,
    )
    assert np.allclose(original_projection, sheared_projection, atol=1e-8)


def test_vertex_proxy_rotation_covers_every_node_once() -> None:
    sample = generate_sample(
        n=181,
        degree_regime="2log",
        scenario="strong_spectrum",
        rng=np.random.default_rng(130),
    )
    folds = vertex_split_proxy_folds(
        sample.adjacency, rank=2, rng=np.random.default_rng(991)
    )
    concatenated = np.concatenate([fold.target_indices for fold in folds])
    assert len(folds) == 3
    assert np.array_equal(np.sort(concatenated), np.arange(181))
    assert len(np.unique(concatenated)) == 181
    for fold in folds:
        assert fold.first_proxy.shape == (len(fold.target_indices), 2)
        assert fold.second_proxy.shape == (len(fold.target_indices), 2)


def test_one_explicit_partition_is_reused_at_every_fitted_rank() -> None:
    sample = generate_sample(
        n=181,
        degree_regime="2log",
        scenario="strong_spectrum",
        rng=np.random.default_rng(132),
    )
    target_groups = three_way_vertex_partition(181, np.random.default_rng(993))
    rank_one_folds = vertex_split_proxy_folds(
        sample.adjacency, rank=1, target_groups=target_groups
    )
    rank_two_folds = vertex_split_proxy_folds(
        sample.adjacency, rank=2, target_groups=target_groups
    )

    for target_group, rank_one, rank_two in zip(
        target_groups, rank_one_folds, rank_two_folds
    ):
        assert np.array_equal(rank_one.target_indices, target_group)
        assert np.array_equal(rank_two.target_indices, target_group)


def test_anchor_rank_failure_does_not_poison_lower_rank() -> None:
    adjacency = np.ones((30, 30), dtype=float) - np.eye(30)
    rank_one_folds = vertex_split_proxy_folds(
        adjacency, rank=1, rng=np.random.default_rng(151)
    )
    rank_two_folds = vertex_split_proxy_folds(
        adjacency, rank=2, rng=np.random.default_rng(151)
    )
    assert all(np.all(np.isfinite(fold.first_proxy)) for fold in rank_one_folds)
    assert all(np.all(np.isfinite(fold.second_proxy)) for fold in rank_one_folds)
    assert all(not np.all(np.isfinite(fold.first_proxy)) for fold in rank_two_folds)
    assert all(not np.all(np.isfinite(fold.second_proxy)) for fold in rank_two_folds)


def test_vertex_iv_fails_closed_for_weak_cross_view_geometry() -> None:
    rng = np.random.default_rng(202)
    n = 600
    treatment = rng.binomial(1, 0.5, n)
    control = rng.normal(size=n)
    covariates = np.column_stack((np.ones(n), treatment, control))
    first_proxy = rng.normal(size=(n, 2))
    # The second view has no shared latent component, so its sample canonical
    # correlations vanish and should not produce a finite Wald result.
    second_proxy = rng.normal(size=(n, 2))
    outcome = 0.3 * treatment + rng.normal(size=n)
    fit = fit_vertex_split_iv(
        covariates, first_proxy, second_proxy, outcome
    )
    assert not fit.regular
    assert fit.canonical_minimum < 0.2
    assert fit.failure_reason == "weak_cross_proxy_canonical_correlation"
    failed_rows = evaluate_rotating_vertex_iv(
        [fit, fit, fit],
        [covariates, covariates, covariates],
        [outcome, outcome, outcome],
        truths={"direct": 0.3, "indirect": 0.0},
        anchor_eigenvalues=[1.0, 1.0, 1.0],
        anchor_signal_ratios=[0.5, 0.5, 0.5],
    )
    assert all(row["covered"] for row in failed_rows)
    assert all(np.isinf(row["interval_length"]) for row in failed_rows)


def test_vertex_iv_fails_closed_for_singular_covariate_gram() -> None:
    rng = np.random.default_rng(251)
    n = 200
    treatment = rng.binomial(1, 0.5, n)
    # The duplicated treatment column makes W'W singular.
    covariates = np.column_stack((np.ones(n), treatment, treatment))
    positions = rng.normal(size=(n, 2))
    first_proxy = positions + rng.normal(scale=0.1, size=positions.shape)
    second_proxy = positions + rng.normal(scale=0.1, size=positions.shape)
    outcome = 0.3 * treatment + positions[:, 0] + rng.normal(size=n)

    fit = fit_vertex_split_iv(
        covariates, first_proxy, second_proxy, outcome
    )

    assert not fit.regular
    assert fit.failure_reason == "covariate_gram_singular_or_nonfinite"


def test_vertex_iv_fails_closed_for_nonfinite_covariate_gram() -> None:
    rng = np.random.default_rng(253)
    n = 200
    treatment = rng.binomial(1, 0.5, n).astype(float)
    covariates = np.column_stack((np.ones(n), treatment))
    covariates[0, 1] = np.nan
    positions = rng.normal(size=(n, 2))
    first_proxy = positions + rng.normal(scale=0.1, size=positions.shape)
    second_proxy = positions + rng.normal(scale=0.1, size=positions.shape)
    outcome = 0.3 * treatment + positions[:, 0] + rng.normal(size=n)

    fit = fit_vertex_split_iv(
        covariates, first_proxy, second_proxy, outcome
    )

    assert not fit.regular
    assert fit.failure_reason == "covariate_gram_singular_or_nonfinite"


def test_vertex_iv_final_solve_failure_is_fail_closed(monkeypatch) -> None:
    rng = np.random.default_rng(252)
    n = 800
    treatment = rng.binomial(1, 0.5, n)
    control = rng.normal(size=n)
    covariates = np.column_stack((np.ones(n), treatment, control))
    positions = rng.normal(size=(n, 2))
    first_proxy = positions + rng.normal(scale=0.1, size=positions.shape)
    second_proxy = positions + rng.normal(scale=0.1, size=positions.shape)
    outcome = 0.3 * treatment + positions[:, 0] + rng.normal(size=n)

    def fail_solve(*_args, **_kwargs):
        raise np.linalg.LinAlgError("injected final-solve failure")

    monkeypatch.setattr(np.linalg, "solve", fail_solve)
    fit = fit_vertex_split_iv(
        covariates, first_proxy, second_proxy, outcome
    )
    assert not fit.regular
    assert fit.failure_reason == (
        "balanced_iv_normal_matrix_singular_or_nonfinite"
    )


def test_rotating_aggregation_uses_all_folds_and_bounds_fold_dependence() -> None:
    rng = np.random.default_rng(303)
    n = 3_000
    treatment = rng.binomial(1, 0.5, n)
    control = rng.normal(size=n)
    covariates = np.column_stack((np.ones(n), treatment, control))
    theta = np.array([[0.3, 0.2], [0.08, -0.05], [0.03, 0.04]])
    positions = covariates @ theta + rng.normal(scale=0.3, size=(n, 2))
    mediator_slope = np.array([1.1, -0.6])
    outcome = (
        covariates @ np.array([0.0, 0.25, -0.1])
        + positions @ mediator_slope
        + rng.normal(scale=0.7, size=n)
    )
    fits = []
    fold_covariates = []
    fold_outcomes = []
    for indices in np.array_split(np.arange(n), 3):
        current_positions = positions[indices]
        first_proxy = current_positions + rng.normal(
            scale=0.15, size=current_positions.shape
        )
        second_proxy = current_positions + rng.normal(
            scale=0.15, size=current_positions.shape
        )
        current_covariates = covariates[indices]
        current_outcome = outcome[indices]
        fits.append(
            fit_vertex_split_iv(
                current_covariates,
                first_proxy,
                second_proxy,
                current_outcome,
            )
        )
        fold_covariates.append(current_covariates)
        fold_outcomes.append(current_outcome)

    rows = evaluate_rotating_vertex_iv(
        fits,
        fold_covariates,
        fold_outcomes,
        truths={"direct": 0.25, "indirect": float(theta[1] @ mediator_slope)},
        anchor_eigenvalues=[5.0, 5.0, 5.0],
        anchor_signal_ratios=[0.5, 0.5, 0.5],
    )
    assert all(fit.regular for fit in fits)
    for estimand in ("direct", "indirect"):
        joint_row = next(
            row
            for row in rows
            if row["estimand"] == estimand
            and row["interval"] == "joint_row"
        )
        dependence_bound = next(
            row
            for row in rows
            if row["estimand"] == estimand
            and row["interval"] == "fold_dependence_bound"
        )
        assert np.isclose(joint_row["estimate"], dependence_bound["estimate"])
        assert dependence_bound["se"] >= joint_row["se"]
        assert dependence_bound["total_identity_error"] < 1e-10


def test_matched_oracle_equals_manual_fold_weight_and_influence_construction() -> None:
    rng = np.random.default_rng(353)
    fold_sizes = (41, 53, 67)
    n = sum(fold_sizes)
    treatment = rng.binomial(1, 0.5, n)
    control = rng.normal(size=n)
    covariates = np.column_stack((np.ones(n), treatment, control))
    theta = np.array([[0.3, 0.2], [0.08, -0.05], [0.03, 0.04]])
    positions = covariates @ theta + rng.normal(scale=0.3, size=(n, 2))
    target_groups = []
    start = 0
    outcome = np.empty(n)
    for fold_index, fold_size in enumerate(fold_sizes):
        indices = np.arange(start, start + fold_size)
        target_groups.append(indices)
        outcome[indices] = (
            (0.1 + 0.35 * fold_index) * treatment[indices]
            + positions[indices] @ np.array([1.1, -0.6])
            + 0.2 * control[indices]
            + rng.normal(scale=0.7, size=fold_size)
        )
        start += fold_size

    truths = {"direct": 0.3, "indirect": float(theta[1] @ np.array([1.1, -0.6]))}
    rows = evaluate_matched_oracle_folds(
        covariates, positions, outcome, target_groups, truths
    )
    weights = np.asarray(fold_sizes, dtype=float) / n
    fold_fits = [
        fit_regression(
            covariates[indices], positions[indices], outcome[indices], omega=None
        )
        for indices in target_groups
    ]
    parameter_count = covariates.shape[1] + positions.shape[1]

    for estimand in ("direct", "indirect"):
        row = next(current for current in rows if current["estimand"] == estimand)
        fold_estimates = np.asarray(
            [
                point_estimates(fit, covariates.shape[1])[estimand]
                for fit in fold_fits
            ]
        )
        manual_estimate = float(weights @ fold_estimates)
        manual_variance = 0.0
        for weight, indices, fit in zip(weights, target_groups, fold_fits):
            influence, _ = _row_influence(
                fit,
                covariates[indices],
                positions[indices],
                outcome[indices],
                estimand,
            )
            hc_factor = len(indices) / (len(indices) - parameter_count)
            manual_variance += float(
                weight**2 * hc_factor * np.sum(influence**2)
            )

        assert row["method"] == "oracle_positions_matched_folds"
        assert row["interval"] == "combined_row_hc"
        assert np.isclose(row["estimate"], manual_estimate, atol=1e-12)
        assert np.isclose(row["row_variance"], manual_variance, atol=1e-12)
        assert np.isclose(row["se"], np.sqrt(manual_variance), atol=1e-12)

    direct_fold_estimates = np.asarray(
        [point_estimates(fit, covariates.shape[1])["direct"] for fit in fold_fits]
    )
    assert not np.isclose(
        weights @ direct_fold_estimates, np.mean(direct_fold_estimates), atol=1e-5
    )


def test_projection_interval_is_finite_and_contains_double_zero() -> None:
    rng = np.random.default_rng(404)
    n = 4_000
    treatment = rng.binomial(1, 0.5, n)
    control = rng.normal(size=n)
    covariates = np.column_stack((np.ones(n), treatment, control))
    positions = np.column_stack(
        (0.3 * control, -0.2 * control)
    ) + rng.normal(scale=0.4, size=(n, 2))
    first_proxy = positions + rng.normal(scale=0.12, size=positions.shape)
    second_proxy = positions + rng.normal(scale=0.12, size=positions.shape)
    # Neither treatment-to-mediator nor mediator-to-outcome path is active.
    outcome = 0.25 * treatment + 0.1 * control + rng.normal(scale=0.8, size=n)
    fit = fit_vertex_split_iv(
        covariates, first_proxy, second_proxy, outcome
    )
    lower, upper = bonferroni_ellipsoid_projection_interval(
        fit,
        covariates,
        outcome,
        family_vector_count=12,
    )
    assert fit.regular
    assert np.isfinite(lower) and np.isfinite(upper)
    assert lower <= 0.0 <= upper


def test_ellipsoid_projection_fails_to_full_line_for_singular_path_covariance() -> None:
    rng = np.random.default_rng(405)
    n = 1_000
    treatment = rng.binomial(1, 0.5, n)
    control = rng.normal(size=n)
    covariates = np.column_stack((np.ones(n), treatment, control))
    positions = rng.normal(size=(n, 2))
    first_proxy = positions + rng.normal(scale=0.1, size=positions.shape)
    second_proxy = positions + rng.normal(scale=0.1, size=positions.shape)
    outcome = 0.3 * treatment + positions[:, 0] + rng.normal(size=n)
    fit = fit_vertex_split_iv(covariates, first_proxy, second_proxy, outcome)
    assert fit.regular and fit.projection_state is not None
    singular_residuals = np.repeat(
        fit.projection_state.first_mediator_residuals[:, :1], 2, axis=1
    )
    singular_state = replace(
        fit.projection_state, first_mediator_residuals=singular_residuals
    )
    singular_fit = replace(fit, projection_state=singular_state)

    lower, upper = bonferroni_ellipsoid_projection_interval(
        singular_fit,
        covariates,
        outcome,
        family_vector_count=12,
    )
    assert np.isneginf(lower)
    assert np.isposinf(upper)

    single_rows = evaluate_vertex_split_iv(
        singular_fit,
        covariates,
        outcome,
        truths={"direct": 0.3, "indirect": 0.0},
    )
    assert all(
        not row["failed"]
        for row in single_rows
        if row["interval"] == "stacked_row"
    )
    single_projection = next(
        row for row in single_rows if row["interval"] == "bonferroni_ellipsoid"
    )
    assert single_projection["failed"]
    assert np.isnan(single_projection["estimate"])
    assert np.isinf(single_projection["interval_length"])

    rotating_rows = evaluate_rotating_vertex_iv(
        [singular_fit, fit, fit],
        [covariates, covariates, covariates],
        [outcome, outcome, outcome],
        truths={"direct": 0.3, "indirect": 0.0},
        anchor_eigenvalues=[1.0, 1.0, 1.0],
        anchor_signal_ratios=[0.5, 0.5, 0.5],
    )
    assert all(
        not row["failed"]
        for row in rotating_rows
        if row["interval"] in {"joint_row", "fold_dependence_bound"}
    )
    rotating_projection = next(
        row for row in rotating_rows if row["interval"] == "bonferroni_ellipsoid"
    )
    assert rotating_projection["failed"]
    assert np.isnan(rotating_projection["estimate"])
    assert np.isinf(rotating_projection["interval_length"])


def test_null_dgps_encode_four_distinct_path_structures() -> None:
    scenarios = {
        "null_treatment_mediator": (True, False),
        "null_outcome_mediator": (False, True),
        "double_zero": (True, True),
        "cancellation_null": (False, False),
    }
    for index, (scenario, expected_zero_paths) in enumerate(scenarios.items()):
        sample = generate_sample(
            n=220,
            degree_regime="2log",
            scenario=scenario,
            rng=np.random.default_rng(500 + index),
        )
        theta_zero, beta_zero = expected_zero_paths
        assert bool(np.allclose(sample.true_treatment_mediator_slope, 0.0)) == theta_zero
        assert bool(np.allclose(sample.true_mediator_outcome_slope, 0.0)) == beta_zero
        assert np.isclose(sample.true_indirect, 0.0)


def test_nonlinear_stress_uses_fixed_population_truth() -> None:
    truths = [
        generate_sample(
            n=220,
            degree_regime="2log",
            scenario="nonlinear_outcome",
            rng=np.random.default_rng(seed),
        ).true_indirect
        for seed in (701, 702)
    ]
    assert np.allclose(truths, 0.188)


def test_anchor_ase_fails_on_nonpositive_requested_dimension() -> None:
    with np.testing.assert_raises(NonPositiveSignalEigenvalueError):
        adjacency_spectral_embedding(
            np.zeros((20, 20)), rank=2, require_positive=True
        )


def test_analytic_eiv_fails_instead_of_flooring_negative_gram() -> None:
    rng = np.random.default_rng(606)
    n = 200
    treatment = rng.binomial(1, 0.5, n)
    covariates = np.column_stack((np.ones(n), treatment))
    positions = rng.normal(size=(n, 2))
    outcome = treatment + positions[:, 0] + rng.normal(size=n)
    deliberately_excessive_omega = np.repeat(
        (10.0 * np.eye(2))[None, :, :], n, axis=0
    )
    fit = fit_regression(
        covariates,
        positions,
        outcome,
        omega=deliberately_excessive_omega,
    )
    assert fit.failed
    assert fit.failure_reason == (
        "corrected_position_gram_nonpositive_or_ill_conditioned"
    )
    failed_rows = evaluate_fit(
        fit,
        covariates,
        positions,
        outcome,
        method="nath_eiv_plugin",
        truths={"direct": 1.0, "indirect": 0.0},
    )
    assert all(row["covered"] for row in failed_rows)
    assert all(np.isneginf(row["ci_lower"]) for row in failed_rows)
    assert all(np.isposinf(row["ci_upper"]) for row in failed_rows)


def test_nonfinite_vertex_standard_errors_propagate_to_rotating_failure() -> None:
    rng = np.random.default_rng(707)
    n = 800
    treatment = rng.binomial(1, 0.5, n)
    control = rng.normal(size=n)
    covariates = np.column_stack((np.ones(n), treatment, control))
    positions = rng.normal(size=(n, 2))
    first_proxy = positions + rng.normal(scale=0.1, size=positions.shape)
    second_proxy = positions + rng.normal(scale=0.1, size=positions.shape)
    outcome = 1e200 * rng.normal(size=n)
    fit = fit_vertex_split_iv(
        covariates, first_proxy, second_proxy, outcome
    )
    assert fit.regular

    single_rows = evaluate_vertex_split_iv(
        fit,
        covariates,
        outcome,
        truths={"direct": 0.0, "indirect": 0.0},
    )
    assert all(row["failed"] for row in single_rows)
    assert all(np.isinf(row["interval_length"]) for row in single_rows)

    rotating_rows = evaluate_rotating_vertex_iv(
        [fit, fit, fit],
        [covariates, covariates, covariates],
        [outcome, outcome, outcome],
        truths={"direct": 0.0, "indirect": 0.0},
        anchor_eigenvalues=[1.0, 1.0, 1.0],
        anchor_signal_ratios=[0.5, 0.5, 0.5],
    )
    assert all(row["failed"] for row in rotating_rows)
    assert all(np.isinf(row["interval_length"]) for row in rotating_rows)


def test_negative_dyad_variance_fails_instead_of_using_a_floor() -> None:
    rng = np.random.default_rng(808)
    n = 160
    treatment = rng.binomial(1, 0.5, n)
    covariates = np.column_stack((np.ones(n), treatment))
    positions = rng.normal(size=(n, 2))
    outcome = treatment + positions[:, 0] + rng.normal(size=n)
    fit = fit_regression(covariates, positions, outcome, omega=None)
    oversized_omega = np.repeat((1e6 * np.eye(2))[None, :, :], n, axis=0)
    rows = evaluate_fit(
        fit,
        covariates,
        positions,
        outcome,
        method="naive_ase",
        truths={"direct": 1.0, "indirect": 0.0},
        graph_variance=(np.zeros((n, n)), np.eye(2), oversized_omega),
    )
    dyad_rows = [row for row in rows if row["interval"] == "dyad"]
    assert all(row["failed"] for row in dyad_rows)
    assert all(row["failure_reason"] == "nonfinite_or_negative_variance" for row in dyad_rows)
    assert all(np.isinf(row["interval_length"]) for row in dyad_rows)
