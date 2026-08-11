#!/usr/bin/env python3
"""Run reproducible sparse-network mediation simulations from the command line."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy

from sparsemed.core import (
    NonPositiveSignalEigenvalueError,
    RegressionFit,
    SimulationSample,
    adjacency_spectral_embedding,
    align_embedding,
    estimate_rowwise_omega,
    evaluate_fit,
    evaluate_matched_oracle_folds,
    evaluate_rotating_vertex_iv,
    evaluate_vertex_split_iv,
    fit_regression,
    fit_vertex_split_iv,
    generate_sample,
    oracle_rowwise_omega,
    three_way_vertex_partition,
    vertex_split_proxy_folds,
)


@dataclass(frozen=True)
class Task:
    """A deterministic Monte Carlo task descriptor."""

    n: int
    degree_regime: str
    scenario: str
    replication: int
    seed: int
    fit_ranks: tuple[int, ...]
    oracle_omega: bool


def _sha256(path: Path) -> str:
    """Hash one source file for the production provenance record."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_file_hashes(project_root: Path) -> dict[str, str]:
    """Return hashes of files that fix simulation generation and result analysis."""

    relative_paths = (
        "pyproject.toml",
        "configs/design_manifest.md",
        "src/sparsemed/__init__.py",
        "src/sparsemed/core.py",
        "scripts/run_simulation.py",
        "scripts/analyze_results.py",
        "scripts/run_confirmatory.sh",
        "scripts/run_null_stress.sh",
        "scripts/run_boundary_stress.sh",
        "scripts/run_rank_stress.sh",
        "scripts/run_misspec_stress.sh",
    )
    return {
        relative_path: _sha256(project_root / relative_path)
        for relative_path in relative_paths
    }


def prepare_output_directory(output_directory: Path) -> None:
    """Create an output directory while refusing to overwrite an existing run."""

    if output_directory.exists() and any(output_directory.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite nonempty output directory: {output_directory}"
        )
    output_directory.mkdir(parents=True, exist_ok=True)


def full_graph_embeddings(
    adjacency: np.ndarray, fit_ranks: tuple[int, ...]
) -> dict[int, np.ndarray | None]:
    """Embed requested ranks without letting one over-rank failure poison lower ranks."""

    unique_ranks = tuple(sorted(set(fit_ranks)))
    maximum_rank = unique_ranks[-1]
    try:
        maximum_embedding = adjacency_spectral_embedding(adjacency, maximum_rank)
        return {
            fit_rank: maximum_embedding[:, :fit_rank]
            for fit_rank in unique_ranks
        }
    except NonPositiveSignalEigenvalueError:
        embeddings: dict[int, np.ndarray | None] = {}
        for fit_rank in unique_ranks:
            try:
                embeddings[fit_rank] = adjacency_spectral_embedding(
                    adjacency, fit_rank
                )
            except NonPositiveSignalEigenvalueError:
                embeddings[fit_rank] = None
        return embeddings


def failed_full_embedding_fit(
    node_count: int, covariate_count: int, rank: int
) -> RegressionFit:
    """Construct a fail-closed baseline fit when the requested ASE rank is absent."""

    parameter_count = covariate_count + rank
    return RegressionFit(
        theta=np.full((covariate_count, rank), np.nan),
        beta=np.full(parameter_count, np.nan),
        residuals=np.full(node_count, np.nan),
        mediator_residuals=np.full((node_count, rank), np.nan),
        normal_inverse=np.full((parameter_count, parameter_count), np.nan),
        omega=np.full((node_count, rank, rank), np.nan),
        treatment_index=1,
        failed=True,
        failure_reason="full_ase_nonpositive_signal_eigenvalue",
        raw_min_eigenvalue=np.nan,
        condition_number=np.inf,
    )


def stable_code(text: str) -> int:
    """Return a process-independent integer code for a configuration string."""

    return zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF


def task_seed(base_seed: int, task: Task) -> int:
    """Mix task fields without relying on Python's randomized string hash."""

    sequence = np.random.SeedSequence(
        [
            base_seed,
            task.n,
            stable_code(task.degree_regime),
            stable_code(task.scenario),
            task.replication,
        ]
    )
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def evaluate_full_graph_baselines(
    sample: SimulationSample,
    fit_rank: int,
    embedding: np.ndarray | None,
    truths: dict[str, float],
    include_oracle_omega: bool,
) -> list[tuple[dict[str, object], float, float]]:
    """Evaluate full-ASE baselines, retaining fail-closed rows for absent ranks."""

    if embedding is None:
        placeholder = np.full((len(sample.outcome), fit_rank), np.nan)
        failed_fit = failed_full_embedding_fit(
            len(sample.outcome), sample.fit_covariates.shape[1], fit_rank
        )
        # evaluate_fit checks only whether this tuple is present before returning a
        # failed fit, so zero-sized arrays avoid an unnecessary O(n^2) allocation.
        graph_variance_marker = (
            np.empty((0, 0)),
            np.empty((0, 0)),
            np.empty((0, 0, 0)),
        )
        evaluated: list[tuple[dict[str, object], float, float]] = []
        for method in ("naive_ase", "nath_eiv_plugin"):
            for row in evaluate_fit(
                failed_fit,
                sample.fit_covariates,
                placeholder,
                sample.outcome,
                method=method,
                truths=truths,
                graph_variance=graph_variance_marker,
            ):
                evaluated.append((row, np.nan, np.nan))
        if include_oracle_omega:
            for row in evaluate_fit(
                failed_fit,
                sample.fit_covariates,
                placeholder,
                sample.outcome,
                method="nath_eiv_oracle_omega",
                truths=truths,
                graph_variance=graph_variance_marker,
            ):
                evaluated.append((row, np.nan, np.nan))
        return evaluated

    omega_hat, probability_hat, gram_inverse_hat = estimate_rowwise_omega(embedding)
    spectral_rmse = np.nan
    omega_relative_error = np.nan
    omega_oracle = None
    oracle_graph_variance = None
    if fit_rank == sample.graph_positions.shape[1]:
        aligned_embedding, rotation = align_embedding(sample.graph_positions, embedding)
        spectral_rmse = float(
            np.linalg.norm(aligned_embedding - sample.graph_positions, ord="fro")
            / np.sqrt(len(sample.outcome))
        )
        if include_oracle_omega:
            omega_oracle, gram_inverse_oracle = oracle_rowwise_omega(
                sample.graph_positions,
                sample.probabilities,
                rotation,
            )
            oracle_graph_variance = (
                sample.probabilities,
                gram_inverse_oracle,
                omega_oracle,
            )
            omega_relative_error = float(
                np.linalg.norm(omega_hat - omega_oracle)
                / max(np.linalg.norm(omega_oracle), 1e-14)
            )

    graph_variance = (probability_hat, gram_inverse_hat, omega_hat)
    fits = (
        (
            "naive_ase",
            fit_regression(
                sample.fit_covariates, embedding, sample.outcome, omega=None
            ),
        ),
        (
            "nath_eiv_plugin",
            fit_regression(
                sample.fit_covariates, embedding, sample.outcome, omega=omega_hat
            ),
        ),
    )
    evaluated = []
    for method, fit in fits:
        for row in evaluate_fit(
            fit,
            sample.fit_covariates,
            embedding,
            sample.outcome,
            method=method,
            truths=truths,
            graph_variance=graph_variance,
        ):
            evaluated.append((row, spectral_rmse, omega_relative_error))

    if omega_oracle is not None:
        oracle_omega_fit = fit_regression(
            sample.fit_covariates,
            embedding,
            sample.outcome,
            omega=omega_oracle,
        )
        for row in evaluate_fit(
            oracle_omega_fit,
            sample.fit_covariates,
            embedding,
            sample.outcome,
            method="nath_eiv_oracle_omega",
            truths=truths,
            graph_variance=oracle_graph_variance,
        ):
            evaluated.append((row, spectral_rmse, omega_relative_error))
    return evaluated


def run_task(task: Task) -> list[dict[str, object]]:
    """Generate one dataset and evaluate every requested estimator on it."""

    started = time.perf_counter()
    rng = np.random.default_rng(task.seed)
    sample = generate_sample(task.n, task.degree_regime, task.scenario, rng)
    truths = {"direct": sample.true_direct, "indirect": sample.true_indirect}
    common = {
        "n": task.n,
        "degree_regime": task.degree_regime,
        "scenario": task.scenario,
        "replication": task.replication,
        "seed": task.seed,
        "target_degree": sample.target_degree,
        "expected_degree": sample.expected_degree,
        "realized_degree": sample.realized_degree,
        "sparsity": sample.sparsity,
    }

    rows: list[dict[str, object]] = []
    oracle_fit = fit_regression(
        sample.fit_covariates,
        sample.normalized_positions,
        sample.outcome,
        omega=None,
    )
    for row in evaluate_fit(
        oracle_fit,
        sample.fit_covariates,
        sample.normalized_positions,
        sample.outcome,
        method="oracle_positions",
        truths=truths,
    ):
        rows.append(
            {
                **common,
                "fit_rank": sample.normalized_positions.shape[1],
                "analysis_nodes": task.n,
                "spectral_rmse": 0.0,
                "omega_relative_error": 0.0,
                **row,
            }
        )

    embeddings_by_rank = full_graph_embeddings(sample.adjacency, task.fit_ranks)
    # Reuse one fixed vertex partition across fitted ranks, but embed each anchor at the
    # rank actually being evaluated.  Otherwise a failed over-embedding at the maximum
    # requested rank would incorrectly invalidate otherwise admissible lower-rank fits.
    vertex_partition_seed = int(rng.integers(0, np.iinfo(np.uint32).max))
    target_groups = three_way_vertex_partition(
        task.n, np.random.default_rng(vertex_partition_seed)
    )
    vertex_folds_by_rank = {
        fit_rank: vertex_split_proxy_folds(
            sample.adjacency,
            fit_rank,
            target_groups=target_groups,
        )
        for fit_rank in task.fit_ranks
    }
    # This oracle uses the exact three target groups supplied to rotating IV.  It fits
    # separate true-position regressions within each group and combines their scalar
    # effects and row influences with the same fold-size weights as the proposed method.
    for row in evaluate_matched_oracle_folds(
        sample.fit_covariates,
        sample.normalized_positions,
        sample.outcome,
        target_groups,
        truths,
    ):
        rows.append(
            {
                **common,
                "fit_rank": sample.normalized_positions.shape[1],
                "analysis_nodes": task.n,
                "spectral_rmse": 0.0,
                "omega_relative_error": 0.0,
                **row,
            }
        )

    target_indices = target_groups[0]
    target_covariates = sample.fit_covariates[target_indices]
    target_outcome = sample.outcome[target_indices]
    for fit_rank in task.fit_ranks:
        embedding = embeddings_by_rank[fit_rank]
        vertex_folds = vertex_folds_by_rank[fit_rank]
        for row, spectral_rmse, omega_relative_error in evaluate_full_graph_baselines(
            sample,
            fit_rank,
            embedding,
            truths,
            include_oracle_omega=task.oracle_omega,
        ):
            rows.append(
                {
                    **common,
                    "fit_rank": fit_rank,
                    "analysis_nodes": task.n,
                    "spectral_rmse": spectral_rmse,
                    "omega_relative_error": omega_relative_error,
                    **row,
                }
            )

        vertex_fits = []
        fold_covariates = []
        fold_outcomes = []
        for vertex_fold in vertex_folds:
            current_covariates = sample.fit_covariates[vertex_fold.target_indices]
            current_outcome = sample.outcome[vertex_fold.target_indices]
            current_fit = fit_vertex_split_iv(
                current_covariates,
                vertex_fold.first_proxy,
                vertex_fold.second_proxy,
                current_outcome,
                anchors_positive=(
                    vertex_fold.first_anchor_eigenvalue > 0.0
                    and vertex_fold.second_anchor_eigenvalue > 0.0
                ),
            )
            vertex_fits.append(current_fit)
            fold_covariates.append(current_covariates)
            fold_outcomes.append(current_outcome)

        vertex_first_proxy = vertex_folds[0].first_proxy
        vertex_second_proxy = vertex_folds[0].second_proxy
        vertex_fit = vertex_fits[0]
        vertex_proxy_rmse = np.nan
        if (
            fit_rank == sample.graph_positions.shape[1]
            and np.all(np.isfinite(vertex_first_proxy))
            and np.all(np.isfinite(vertex_second_proxy))
        ):
            aligned_first_proxy, _ = align_embedding(
                sample.graph_positions[target_indices],
                vertex_first_proxy,
            )
            aligned_second_proxy, _ = align_embedding(
                sample.graph_positions[target_indices],
                vertex_second_proxy,
            )
            vertex_proxy_rmse = float(
                np.sqrt(
                    0.5
                    * (
                        np.linalg.norm(
                            aligned_first_proxy
                            - sample.graph_positions[target_indices],
                            ord="fro",
                        )
                        ** 2
                        + np.linalg.norm(
                            aligned_second_proxy
                            - sample.graph_positions[target_indices],
                            ord="fro",
                        )
                        ** 2
                    )
                    / len(target_indices)
                )
            )
        for row in evaluate_vertex_split_iv(
            vertex_fit,
            target_covariates,
            target_outcome,
            truths,
        ):
            rows.append(
                {
                    **common,
                    "fit_rank": fit_rank,
                    "analysis_nodes": len(target_indices),
                    "spectral_rmse": vertex_proxy_rmse,
                    "omega_relative_error": np.nan,
                    **row,
                    "method": "vertex_split_iv_single",
                    "minimum_anchor_eigenvalue": min(
                        vertex_folds[0].first_anchor_eigenvalue,
                        vertex_folds[0].second_anchor_eigenvalue,
                    ),
                    "minimum_anchor_signal_ratio": min(
                        vertex_folds[0].first_anchor_signal_ratio,
                        vertex_folds[0].second_anchor_signal_ratio,
                    ),
                }
            )

        rotating_proxy_rmse = np.nan
        if (
            fit_rank == sample.graph_positions.shape[1]
            and all(
                np.all(np.isfinite(fold.first_proxy))
                and np.all(np.isfinite(fold.second_proxy))
                for fold in vertex_folds
            )
        ):
            fold_squared_errors = []
            for vertex_fold in vertex_folds:
                true_fold_positions = sample.graph_positions[
                    vertex_fold.target_indices
                ]
                aligned_first_proxy, _ = align_embedding(
                    true_fold_positions,
                    vertex_fold.first_proxy,
                )
                aligned_second_proxy, _ = align_embedding(
                    true_fold_positions,
                    vertex_fold.second_proxy,
                )
                fold_squared_errors.append(
                    0.5
                    * (
                        np.linalg.norm(
                            aligned_first_proxy - true_fold_positions,
                            ord="fro",
                        )
                        ** 2
                        + np.linalg.norm(
                            aligned_second_proxy - true_fold_positions,
                            ord="fro",
                        )
                        ** 2
                    )
                )
            rotating_proxy_rmse = float(
                np.sqrt(sum(fold_squared_errors) / task.n)
            )
        anchor_eigenvalues = [
            min(fold.first_anchor_eigenvalue, fold.second_anchor_eigenvalue)
            for fold in vertex_folds
        ]
        anchor_signal_ratios = [
            min(
                fold.first_anchor_signal_ratio,
                fold.second_anchor_signal_ratio,
            )
            for fold in vertex_folds
        ]
        for row in evaluate_rotating_vertex_iv(
            vertex_fits,
            fold_covariates,
            fold_outcomes,
            truths,
            anchor_eigenvalues,
            anchor_signal_ratios,
        ):
            rows.append(
                {
                    **common,
                    "fit_rank": fit_rank,
                    "analysis_nodes": task.n,
                    "spectral_rmse": rotating_proxy_rmse,
                    "omega_relative_error": np.nan,
                    **row,
                }
            )

    elapsed = time.perf_counter() - started
    for row in rows:
        row["task_seconds"] = elapsed
    return rows


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the diagnostics reviewers need to assess an estimator."""

    def absolute_error_quantile(values: pd.Series, probability: float) -> float:
        finite = np.abs(pd.to_numeric(values, errors="coerce").dropna().to_numpy())
        return float(np.quantile(finite, probability)) if len(finite) else np.nan

    def wilson_bounds(
        successes: np.ndarray, trials: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return 95% Wilson score bounds, with NaN for zero-trial cells."""

        successes = np.asarray(successes, dtype=float)
        trials = np.asarray(trials, dtype=float)
        lower = np.full_like(trials, np.nan)
        upper = np.full_like(trials, np.nan)
        valid = trials > 0.0
        probability = successes[valid] / trials[valid]
        critical_value = 1.959963984540054
        squared_critical = critical_value**2
        denominator = 1.0 + squared_critical / trials[valid]
        center = (
            probability + squared_critical / (2.0 * trials[valid])
        ) / denominator
        half_width = (
            critical_value
            * np.sqrt(
                probability * (1.0 - probability) / trials[valid]
                + squared_critical / (4.0 * trials[valid] ** 2)
            )
            / denominator
        )
        # The Wilson interval contains the observed rate analytically, but at
        # the endpoints floating-point cancellation can yield, for example,
        # an upper bound of 1 - 2e-16 when the observed rate is exactly one.
        # Enforce the mathematical range and containment contract explicitly.
        lower[valid] = np.maximum(
            0.0, np.minimum(probability, center - half_width)
        )
        upper[valid] = np.minimum(
            1.0, np.maximum(probability, center + half_width)
        )
        return lower, upper

    raw = raw.copy()
    failed = raw["failed"].astype(bool)
    raw["covered_success"] = pd.to_numeric(
        raw["covered"], errors="coerce"
    ).where(~failed)
    raw["interval_length_success"] = pd.to_numeric(
        raw["interval_length"], errors="coerce"
    ).where(~failed)

    keys = [
        "scenario",
        "n",
        "degree_regime",
        "fit_rank",
        "method",
        "interval",
        "estimand",
    ]
    grouped = raw.groupby(keys, dropna=False, sort=True)
    summary = grouped.agg(
        replications=("replication", "nunique"),
        successful_replications=("estimate", "count"),
        failed_replications=("failed", "sum"),
        mean_truth=("truth", "mean"),
        mean_estimate=("estimate", "mean"),
        bias=("error", "mean"),
        monte_carlo_sd=("estimate", "std"),
        mean_reported_se=("se", "mean"),
        rmse=("squared_error", lambda values: float(np.sqrt(np.mean(values)))),
        unconditional_covered=("covered", "sum"),
        unconditional_set_coverage=("covered", "mean"),
        unconditional_mean_set_length=("interval_length", "mean"),
        conditional_covered=("covered_success", "sum"),
        conditional_trials=("covered_success", "count"),
        conditional_coverage=("covered_success", "mean"),
        conditional_mean_interval_length=("interval_length_success", "mean"),
        variance_invalid_rate=("variance_invalid", "mean"),
        mean_realized_degree=("realized_degree", "mean"),
        mean_spectral_rmse=("spectral_rmse", "mean"),
        mean_omega_relative_error=("omega_relative_error", "mean"),
        median_condition_number=("condition_number", "median"),
        q10_minimum_moment=("raw_min_eigenvalue", lambda values: float(pd.to_numeric(values, errors="coerce").quantile(0.10))),
        mean_minimum_anchor_eigenvalue=("minimum_anchor_eigenvalue", "mean"),
        mean_minimum_anchor_signal_ratio=("minimum_anchor_signal_ratio", "mean"),
        maximum_total_identity_error=("total_identity_error", "max"),
        mean_task_seconds=("task_seconds", "mean"),
        failure_rate=("failed", "mean"),
        failure_reasons=(
            "failure_reason",
            lambda values: ";".join(
                sorted(
                    {
                        str(value)
                        for value in values
                        if pd.notna(value) and str(value)
                    }
                )
            ),
        ),
        median_absolute_error=("error", lambda values: absolute_error_quantile(values, 0.50)),
        q90_absolute_error=("error", lambda values: absolute_error_quantile(values, 0.90)),
        q99_absolute_error=("error", lambda values: absolute_error_quantile(values, 0.99)),
    )
    summary = summary.reset_index()
    replications = pd.to_numeric(
        summary["replications"], errors="coerce"
    ).astype(float)
    successful = pd.to_numeric(
        summary["conditional_trials"], errors="coerce"
    ).astype(float)
    unconditional_coverage = pd.to_numeric(
        summary["unconditional_set_coverage"], errors="coerce"
    ).astype(float)
    conditional_coverage = pd.to_numeric(
        summary["conditional_coverage"], errors="coerce"
    ).astype(float)
    failure_rate = pd.to_numeric(
        summary["failure_rate"], errors="coerce"
    ).astype(float)
    summary["unconditional_set_coverage_mcse"] = np.sqrt(
        unconditional_coverage.to_numpy()
        * (1.0 - unconditional_coverage.to_numpy())
        / replications.to_numpy()
    )
    summary["conditional_coverage_mcse"] = np.sqrt(
        conditional_coverage.to_numpy()
        * (1.0 - conditional_coverage.to_numpy())
        / successful.replace(0.0, np.nan).to_numpy()
    )
    summary["failure_rate_mcse"] = np.sqrt(
        failure_rate.to_numpy()
        * (1.0 - failure_rate.to_numpy())
        / replications.to_numpy()
    )
    (
        summary["unconditional_coverage_wilson_lower"],
        summary["unconditional_coverage_wilson_upper"],
    ) = wilson_bounds(
        summary["unconditional_covered"].to_numpy(), replications.to_numpy()
    )
    (
        summary["conditional_coverage_wilson_lower"],
        summary["conditional_coverage_wilson_upper"],
    ) = wilson_bounds(
        summary["conditional_covered"].to_numpy(), successful.to_numpy()
    )
    (
        summary["failure_rate_wilson_lower"],
        summary["failure_rate_wilson_upper"],
    ) = wilson_bounds(
        summary["failed_replications"].to_numpy(), replications.to_numpy()
    )
    monte_carlo_sd = pd.to_numeric(
        summary["monte_carlo_sd"], errors="coerce"
    ).astype(float)
    summary["bias_mcse"] = (
        monte_carlo_sd.to_numpy()
        / np.sqrt(successful.replace(0.0, np.nan).to_numpy())
    )
    return summary


DIAGNOSTIC_INTERVALS = {
    "oracle_positions": "hc",
    "oracle_positions_matched_folds": "combined_row_hc",
    "naive_ase": "dyad",
    "nath_eiv_plugin": "dyad",
    "nath_eiv_oracle_omega": "dyad",
    "vertex_rotate_iv": "joint_row",
}


def select_diagnostic_rows(summary: pd.DataFrame) -> pd.DataFrame:
    """Select exactly one registered interval row for each plotted method."""

    registered_interval = summary["method"].map(DIAGNOSTIC_INTERVALS)
    return summary[summary["interval"].eq(registered_interval)].copy()


def _asymmetric_rate_errors(
    center: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> np.ndarray:
    """Convert rate bounds to plotting errors without hiding material inversions."""

    center_values = np.asarray(center, dtype=float)
    errors = np.vstack(
        (
            center_values - np.asarray(lower, dtype=float),
            np.asarray(upper, dtype=float) - center_values,
        )
    )
    finite_negative = np.isfinite(errors) & (errors < -1e-12)
    if finite_negative.any():
        raise ValueError("rate interval bounds do not enclose the plotted center")
    return np.maximum(errors, 0.0)


def make_diagnostic_figure(summary: pd.DataFrame, output_path: Path) -> None:
    """Plot indirect-effect bias and interval coverage without hidden smoothing."""

    data = summary[
        (summary["estimand"] == "indirect")
        & (summary["fit_rank"] == 2)
        & (
            summary["method"].isin(
                [
                    "oracle_positions",
                    "oracle_positions_matched_folds",
                    "naive_ase",
                    "nath_eiv_plugin",
                    "nath_eiv_oracle_omega",
                    "vertex_rotate_iv",
                ]
            )
        )
    ].copy()
    data = select_diagnostic_rows(data)
    if data.empty:
        return

    labels = {
        "oracle_positions": "Oracle positions (HC)",
        "oracle_positions_matched_folds": "Matched 3-fold oracle (combined HC)",
        "naive_ase": "Naïve ASE (dyad)",
        "nath_eiv_plugin": "Analytic EIV ASE (dyad)",
        "nath_eiv_oracle_omega": "Oracle-covariance EIV (dyad)",
        "vertex_rotate_iv": "3-fold vertex IV (joint row)",
    }
    colors = {
        "oracle_positions": "#222222",
        "oracle_positions_matched_folds": "#7A5195",
        "naive_ase": "#D55E00",
        "nath_eiv_plugin": "#0072B2",
        "nath_eiv_oracle_omega": "#E69F00",
        "vertex_rotate_iv": "#009E73",
    }
    degree_order = ["2log", "sqrt", "log2", "dense"]
    present_degrees = [value for value in degree_order if value in set(data.degree_regime)]
    x_lookup = {value: index for index, value in enumerate(present_degrees)}

    scenarios = list(dict.fromkeys(data["scenario"]))
    figure, axes = plt.subplots(
        len(scenarios),
        2,
        figsize=(9.2, 3.4 * len(scenarios)),
        squeeze=False,
        constrained_layout=True,
    )
    for row_index, scenario in enumerate(scenarios):
        scenario_data = data[data["scenario"] == scenario]
        for method in labels:
            method_data = scenario_data[scenario_data["method"] == method]
            if method_data.empty:
                continue
            # Point estimates are repeated across interval rows in the raw output; the
            # registered interval selection above leaves one unambiguous plotting row.
            bias_data = method_data.sort_values(["n", "degree_regime"])
            for n_value, n_data in bias_data.groupby("n"):
                x = [x_lookup[value] for value in n_data.degree_regime]
                axes[row_index, 0].errorbar(
                    x,
                    n_data.bias,
                    yerr=1.959963984540054 * n_data.bias_mcse,
                    marker="o",
                    color=colors[method],
                    alpha=0.55 + 0.4 * (n_value == bias_data.n.max()),
                    label=f"{labels[method]}, n={n_value}",
                )

            coverage_data = method_data.sort_values(["n", "degree_regime"])
            for n_value, n_data in coverage_data.groupby("n"):
                x = [x_lookup[value] for value in n_data.degree_regime]
                axes[row_index, 1].errorbar(
                    x,
                    n_data.conditional_coverage,
                    yerr=_asymmetric_rate_errors(
                        n_data.conditional_coverage,
                        n_data.conditional_coverage_wilson_lower,
                        n_data.conditional_coverage_wilson_upper,
                    ),
                    marker="o",
                    color=colors[method],
                    alpha=0.55 + 0.4 * (n_value == coverage_data.n.max()),
                    label=f"{labels[method]}, n={n_value}",
                )

        axes[row_index, 0].axhline(0.0, color="#777777", linewidth=1)
        axes[row_index, 1].axhline(0.95, color="#777777", linewidth=1, linestyle="--")
        axes[row_index, 1].set_ylim(0.0, 1.02)
        axes[row_index, 0].set_ylabel(f"{scenario}\nBias | successful procedure")
        axes[row_index, 1].set_ylabel("95% coverage | successful fit")
        for axis in axes[row_index]:
            axis.set_xticks(range(len(present_degrees)), present_degrees)
            axis.set_xlabel("Expected average-degree regime")
            axis.grid(axis="y", color="#DDDDDD", linewidth=0.7)

    axes[0, 0].set_title("Indirect-effect bias | successful procedure")
    axes[0, 1].set_title("Conditional coverage with Wilson intervals")
    handles, legend_labels = axes[0, 1].get_legend_handles_labels()
    if handles:
        figure.legend(handles, legend_labels, loc="outside lower center", ncol=3)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def parse_csv(value: str, cast=str) -> tuple:
    """Parse a non-empty comma-separated command-line value."""

    parsed = tuple(cast(item.strip()) for item in value.split(",") if item.strip())
    if not parsed:
        raise argparse.ArgumentTypeError("expected at least one comma-separated value")
    return parsed


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", default="250", help="comma-separated node counts")
    parser.add_argument(
        "--degree-regimes",
        default="2log,sqrt,log2",
        help="comma-separated choices from 2log, log2, sqrt, dense",
    )
    parser.add_argument(
        "--scenarios",
        default="main",
        help=(
            "comma-separated choices from main, strong_spectrum, null_treatment_mediator, "
            "null_outcome_mediator, double_zero, cancellation_null, "
            "nonlinear_outcome, omitted_confounder"
        ),
    )
    parser.add_argument("--fit-ranks", default="2", help="comma-separated ASE ranks")
    parser.add_argument("--replications", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260810)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument(
        "--oracle-omega",
        action="store_true",
        help="include an infeasible true-ASE-covariance diagnostic",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "latest",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    n_values = parse_csv(args.n, int)
    degree_regimes = parse_csv(args.degree_regimes)
    scenarios = parse_csv(args.scenarios)
    fit_ranks = parse_csv(args.fit_ranks, int)
    if args.replications < 2:
        raise ValueError("at least two replications are required for Monte Carlo summaries")

    task_templates = [
        Task(
            n=n,
            degree_regime=degree_regime,
            scenario=scenario,
            replication=replication,
            seed=0,
            fit_ranks=fit_ranks,
            oracle_omega=args.oracle_omega,
        )
        for scenario in scenarios
        for n in n_values
        for degree_regime in degree_regimes
        for replication in range(args.replications)
    ]
    tasks = [
        Task(**{**asdict(task), "seed": task_seed(args.seed, task)})
        for task in task_templates
    ]

    project_root = Path(__file__).resolve().parents[1]
    source_hashes_at_start = source_file_hashes(project_root)
    prepare_output_directory(args.output_dir)
    started = time.perf_counter()
    if args.jobs == 1:
        nested_rows = [run_task(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            nested_rows = list(executor.map(run_task, tasks, chunksize=1))
    elapsed = time.perf_counter() - started
    if source_file_hashes(project_root) != source_hashes_at_start:
        raise RuntimeError(
            "production source changed during the run; refusing to write mixed-code output"
        )

    raw = pd.DataFrame(row for task_rows in nested_rows for row in task_rows)
    summary = summarize(raw)
    raw_path = args.output_dir / "raw.csv"
    summary_path = args.output_dir / "summary.csv"
    figure_path = args.output_dir / "diagnostics.png"
    metadata_path = args.output_dir / "metadata.json"
    raw.to_csv(raw_path, index=False)
    summary.to_csv(summary_path, index=False)
    make_diagnostic_figure(summary, figure_path)
    metadata = {
        "arguments": {
            **vars(args),
            "output_dir": str(args.output_dir),
        },
        "task_count": len(tasks),
        "row_count": len(raw),
        "wall_seconds": elapsed,
        "seconds_per_task": elapsed / len(tasks),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scipy_version": scipy.__version__,
        "matplotlib_version": plt.matplotlib.__version__,
        "python_version": sys.version,
        "platform": platform.platform(),
        "source_sha256": source_hashes_at_start,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"Completed {len(tasks)} Monte Carlo tasks in {elapsed:.2f} seconds")
    print(f"Raw results: {raw_path}")
    print(f"Summary: {summary_path}")
    print(f"Figure: {figure_path}")


if __name__ == "__main__":
    main()
