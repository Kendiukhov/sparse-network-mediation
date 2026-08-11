#!/usr/bin/env python3
"""Validate production simulations and build reviewer-facing tables and figures.

The script is intentionally strict: it accepts only the grids frozen in
``configs/design_manifest.md`` and exits before writing analysis artifacts when a task,
replication, estimator row, or fail-closed confidence set is malformed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import scipy


Z_975 = 1.959963984540054
SUMMARY_KEYS = [
    "scenario",
    "n",
    "degree_regime",
    "fit_rank",
    "method",
    "interval",
    "estimand",
]
TASK_KEYS = ["scenario", "n", "degree_regime", "replication"]
ROW_KEYS = TASK_KEYS + ["fit_rank", "method", "interval", "estimand"]

PRIMARY_INTERVALS = {
    "oracle_positions": "hc",
    "oracle_positions_matched_folds": "combined_row_hc",
    "naive_ase": "dyad",
    "nath_eiv_plugin": "dyad",
    "vertex_rotate_iv": "joint_row",
}
PRIMARY_INTERVAL_LABELS = {
    "oracle_positions": "row-HC interval",
    "oracle_positions_matched_folds": "combined row-HC interval",
    "naive_ase": "dyad-adjusted interval",
    "nath_eiv_plugin": "dyad-adjusted interval",
    "vertex_rotate_iv": "joint-row Wald interval",
}
DISPLAY_DEGREE_ORDER = ("2log", "sqrt", "log2")
METHOD_LABELS = {
    "oracle_positions": "Oracle positions",
    "oracle_positions_matched_folds": "Matched 3-fold oracle",
    "nath_eiv_oracle_omega": "Infeasible oracle-covariance EIV",
    "naive_ase": "Naive ASE",
    "nath_eiv_plugin": "Analytic EIV ASE",
    "vertex_rotate_iv": "Anchored repeated-proxy IV",
}
METHOD_COLORS = {
    "oracle_positions": "#333333",
    "oracle_positions_matched_folds": "#7A5195",
    "nath_eiv_oracle_omega": "#E69F00",
    "naive_ase": "#D55E00",
    "nath_eiv_plugin": "#0072B2",
    "vertex_rotate_iv": "#009E73",
}
METHOD_MARKERS = {
    "oracle_positions": "o",
    "oracle_positions_matched_folds": "P",
    "nath_eiv_oracle_omega": "X",
    "naive_ase": "s",
    "nath_eiv_plugin": "^",
    "vertex_rotate_iv": "D",
}
DEGREE_LABELS = {
    "2log": r"$2\log n$ (boundary)",
    "log2": r"$(\log n)^2$",
    "sqrt": r"$\sqrt{n}$",
    "dense": "Dense",
}
SCENARIO_LABELS = {
    "null_treatment_mediator": r"$\theta=0$",
    "null_outcome_mediator": r"$\beta_Z=0$",
    "double_zero": "Both paths zero",
    "cancellation_null": "Nonzero paths cancel",
    "nonlinear_outcome": "Nonlinear outcome",
    "omitted_confounder": "Omitted confounder",
}
METRIC_CONVENTIONS = {
    "point_metrics": "conditional on successful finite point estimate",
    "conditional_coverage": "coverage among successful finite intervals",
    "unconditional_set_coverage": "includes full-line fail-closed sets",
    "failure_rate": "unconditional fraction of prespecified replications",
    "binomial_uncertainty": "two-sided 95% Wilson score interval",
    "paired_common_success": (
        "paired point, coverage, length, win-rate, and null-discordance metrics "
        "use only replications where both compared procedures succeed; their "
        "denominator is common_success_replications"
    ),
    "paired_failure_difference": "unconditional over all matched replications",
}

REQUIRED_RAW_COLUMNS = {
    "n",
    "degree_regime",
    "scenario",
    "replication",
    "seed",
    "target_degree",
    "expected_degree",
    "realized_degree",
    "sparsity",
    "fit_rank",
    "analysis_nodes",
    "spectral_rmse",
    "omega_relative_error",
    "method",
    "interval",
    "estimand",
    "estimate",
    "truth",
    "error",
    "squared_error",
    "se",
    "ci_lower",
    "ci_upper",
    "covered",
    "interval_length",
    "failed",
    "failure_reason",
    "condition_number",
    "raw_min_eigenvalue",
    "raw_max_eigenvalue",
    "row_variance",
    "independent_edge_variance",
    "dyad_edge_variance",
    "variance_invalid",
    "task_seconds",
    "minimum_anchor_eigenvalue",
    "minimum_anchor_signal_ratio",
    "total_identity_error",
}
REQUIRED_RUNNER_SUMMARY_COLUMNS = set(SUMMARY_KEYS) | {
    "replications",
    "successful_replications",
    "failed_replications",
    "conditional_trials",
    "unconditional_set_coverage",
    "conditional_coverage",
    "failure_rate",
    "variance_invalid_rate",
}


@dataclass(frozen=True)
class ExperimentSpec:
    """One immutable production grid from the prespecified design manifest."""

    name: str
    directory: str
    scenarios: tuple[str, ...]
    n_values: tuple[int, ...]
    degree_regimes: tuple[str, ...]
    fit_ranks: tuple[int, ...]
    repetitions: int
    oracle_omega: bool = False

    @property
    def expected_tasks(self) -> int:
        return (
            len(self.scenarios)
            * len(self.n_values)
            * len(self.degree_regimes)
            * self.repetitions
        )


EXPERIMENT_SPECS = (
    ExperimentSpec(
        name="confirmatory",
        directory="confirmatory_20260810",
        scenarios=("strong_spectrum",),
        n_values=(400, 800, 1600),
        degree_regimes=("2log", "log2", "sqrt"),
        fit_ranks=(2,),
        repetitions=300,
        oracle_omega=True,
    ),
    ExperimentSpec(
        name="null_stress",
        directory="null_stress_20260810",
        scenarios=(
            "null_treatment_mediator",
            "null_outcome_mediator",
            "double_zero",
            "cancellation_null",
        ),
        n_values=(800, 1600),
        degree_regimes=("log2",),
        fit_ranks=(2,),
        repetitions=300,
    ),
    ExperimentSpec(
        name="boundary_stress",
        directory="boundary_stress_20260810",
        scenarios=("main",),
        n_values=(400, 800, 1600),
        degree_regimes=("2log", "log2", "sqrt"),
        fit_ranks=(2,),
        repetitions=200,
        oracle_omega=True,
    ),
    ExperimentSpec(
        name="rank_stress",
        directory="rank_stress_20260810",
        scenarios=("strong_spectrum",),
        n_values=(800, 1600),
        degree_regimes=("log2",),
        fit_ranks=(1, 2, 3),
        repetitions=300,
    ),
    ExperimentSpec(
        name="misspec_stress",
        directory="misspec_stress_20260810",
        scenarios=("nonlinear_outcome", "omitted_confounder"),
        n_values=(800, 1600),
        degree_regimes=("log2",),
        fit_ranks=(2,),
        repetitions=300,
    ),
)

REQUIRED_PROVENANCE_PATHS = {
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
}
GENERATION_PROVENANCE_PATHS = {
    "pyproject.toml",
    "configs/design_manifest.md",
    "src/sparsemed/__init__.py",
    "src/sparsemed/core.py",
    "scripts/run_simulation.py",
}
RECORDED_SOURCE_SNAPSHOT_PATHS = {
    "src/sparsemed/core.py": "references/provenance/core_generation.py",
    "scripts/analyze_results.py": (
        "references/provenance/analyze_results_generation.py"
    ),
}


PLOT_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 9.5,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.0,
    "axes.linewidth": 0.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 8.0,
    "lines.linewidth": 1.35,
    "lines.markersize": 4.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
}


def _coerce_boolean(series: pd.Series, column: str) -> pd.Series:
    """Parse a CSV boolean column without treating nonempty strings as true."""

    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    normalized = series.astype(str).str.strip().str.lower()
    mapping = {"true": True, "false": False, "1": True, "0": False}
    invalid = ~normalized.isin(mapping)
    if invalid.any():
        examples = sorted(normalized[invalid].unique())[:5]
        raise ValueError(f"column {column!r} contains invalid booleans: {examples}")
    return normalized.map(mapping).astype(bool)


def wilson_interval(successes: int, trials: int) -> tuple[float, float]:
    """Return a two-sided 95% Wilson score interval for a binomial rate."""

    if trials < 0 or successes < 0 or successes > trials:
        raise ValueError("Wilson counts must satisfy 0 <= successes <= trials")
    if trials == 0:
        return np.nan, np.nan
    probability = successes / trials
    squared_critical = Z_975**2
    denominator = 1.0 + squared_critical / trials
    center = (probability + squared_critical / (2.0 * trials)) / denominator
    half_width = (
        Z_975
        * math.sqrt(
            probability * (1.0 - probability) / trials
            + squared_critical / (4.0 * trials**2)
        )
        / denominator
    )
    lower = max(0.0, min(probability, center - half_width))
    upper = min(1.0, max(probability, center + half_width))
    return lower, upper


def _mean_se_interval(values: Iterable[float]) -> tuple[float, float, float, float]:
    finite = np.asarray(list(values), dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0:
        return np.nan, np.nan, np.nan, np.nan
    mean = float(np.mean(finite))
    if len(finite) == 1:
        return mean, np.nan, np.nan, np.nan
    standard_error = float(np.std(finite, ddof=1) / np.sqrt(len(finite)))
    return (
        mean,
        standard_error,
        mean - Z_975 * standard_error,
        mean + Z_975 * standard_error,
    )


def _expected_output_keys(
    fit_ranks: Sequence[int], include_oracle_omega: bool = False
) -> set[tuple[object, ...]]:
    """Return the exact estimator/interval rows emitted for one Monte Carlo task."""

    outputs: set[tuple[object, ...]] = {
        (2, "oracle_positions", "hc", "direct"),
        (2, "oracle_positions", "hc", "indirect"),
        (2, "oracle_positions_matched_folds", "combined_row_hc", "direct"),
        (2, "oracle_positions_matched_folds", "combined_row_hc", "indirect"),
    }
    if include_oracle_omega:
        for interval in ("hc", "dyad"):
            for estimand in ("direct", "indirect"):
                outputs.add((2, "nath_eiv_oracle_omega", interval, estimand))
    for fit_rank in fit_ranks:
        for method in ("naive_ase", "nath_eiv_plugin"):
            for interval in ("hc", "dyad"):
                for estimand in ("direct", "indirect"):
                    outputs.add((fit_rank, method, interval, estimand))
        for estimand in ("direct", "indirect"):
            outputs.add((fit_rank, "vertex_split_iv_single", "stacked_row", estimand))
            outputs.add((fit_rank, "vertex_rotate_iv", "joint_row", estimand))
            outputs.add(
                (fit_rank, "vertex_rotate_iv", "fold_dependence_bound", estimand)
            )
        outputs.add(
            (fit_rank, "vertex_split_iv_single", "bonferroni_ellipsoid", "indirect")
        )
        outputs.add((fit_rank, "vertex_rotate_iv", "bonferroni_ellipsoid", "indirect"))
    return outputs


def _expected_task_keys(spec: ExperimentSpec) -> set[tuple[object, ...]]:
    return {
        (scenario, n_value, degree_regime, replication)
        for scenario in spec.scenarios
        for n_value in spec.n_values
        for degree_regime in spec.degree_regimes
        for replication in range(spec.repetitions)
    }


def expected_task_seed(
    base_seed: int,
    n_value: int,
    degree_regime: str,
    scenario: str,
    replication: int,
) -> int:
    """Independently reproduce the runner's deterministic task seed."""

    sequence = np.random.SeedSequence(
        [
            base_seed,
            n_value,
            zlib.crc32(degree_regime.encode("utf-8")) & 0xFFFFFFFF,
            zlib.crc32(scenario.encode("utf-8")) & 0xFFFFFFFF,
            replication,
        ]
    )
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def validate_task_seeds(
    raw: pd.DataFrame, spec: ExperimentSpec, base_seed: int = 20260810
) -> None:
    """Verify every stored task seed against its defining configuration tuple."""

    tasks = raw[TASK_KEYS + ["seed"]].drop_duplicates()
    expected = tasks.apply(
        lambda row: expected_task_seed(
            base_seed,
            int(row["n"]),
            str(row["degree_regime"]),
            str(row["scenario"]),
            int(row["replication"]),
        ),
        axis=1,
    ).to_numpy(dtype=np.uint32)
    observed = pd.to_numeric(tasks["seed"], errors="raise").to_numpy(dtype=np.uint32)
    if not np.array_equal(observed, expected):
        mismatch = tasks.loc[observed != expected].head(3).to_dict("records")
        raise ValueError(f"{spec.name}: task seed mismatch, e.g. {mismatch}")


def validate_cross_experiment_seed_reuse(raw: pd.DataFrame) -> None:
    """Allow only the prespecified confirmatory/rank duplicate graph draws."""

    tasks = raw[["experiment"] + TASK_KEYS + ["seed"]].drop_duplicates()
    duplicated = tasks[tasks.duplicated("seed", keep=False)]
    for seed, group in duplicated.groupby("seed", sort=False):
        experiments = set(group["experiment"])
        configurations = set(
            group[["scenario", "n", "degree_regime", "replication"]].itertuples(
                index=False, name=None
            )
        )
        if experiments != {"confirmatory", "rank_stress"} or len(configurations) != 1:
            raise ValueError(
                f"unintended task-seed collision for seed {int(seed)}: "
                f"{group.to_dict('records')}"
            )

    rank_tasks = tasks[tasks["experiment"] == "rank_stress"]
    confirmatory_keys = set(
        tasks[tasks["experiment"] == "confirmatory"][TASK_KEYS].itertuples(
            index=False, name=None
        )
    )
    rank_keys = set(rank_tasks[TASK_KEYS].itertuples(index=False, name=None))
    if not rank_keys or not rank_keys.issubset(confirmatory_keys):
        raise ValueError(
            "rank-stress tasks do not exactly reuse matching confirmatory draws"
        )
    if len(duplicated) != 2 * len(rank_tasks):
        raise ValueError(
            "the observed cross-experiment seed overlap is not the frozen rank reuse"
        )


def validate_raw(raw: pd.DataFrame, spec: ExperimentSpec) -> pd.DataFrame:
    """Validate the frozen grid, output signature, and confidence-set contract."""

    missing_columns = sorted(REQUIRED_RAW_COLUMNS - set(raw.columns))
    if missing_columns:
        raise ValueError(f"{spec.name}: raw.csv is missing columns {missing_columns}")

    validated = raw.copy()
    validated["failed"] = _coerce_boolean(validated["failed"], "failed")
    validated["covered"] = _coerce_boolean(validated["covered"], "covered")
    for column in ("n", "replication", "fit_rank", "seed", "analysis_nodes"):
        numeric = pd.to_numeric(validated[column], errors="raise")
        if not np.allclose(numeric, np.round(numeric)):
            raise ValueError(f"{spec.name}: {column} must be integer-valued")
        validated[column] = numeric.astype(int)
    if (validated["n"] <= 0).any():
        raise ValueError(f"{spec.name}: n must be positive")
    if (
        (validated["analysis_nodes"] <= 0)
        | (validated["analysis_nodes"] > validated["n"])
    ).any():
        raise ValueError(f"{spec.name}: analysis_nodes must lie in 1,...,n")

    duplicates = validated.duplicated(ROW_KEYS, keep=False)
    if duplicates.any():
        example = validated.loc[duplicates, ROW_KEYS].head(3).to_dict("records")
        raise ValueError(f"{spec.name}: duplicate estimator rows, e.g. {example}")

    expected_tasks = _expected_task_keys(spec)
    actual_tasks = set(
        validated[TASK_KEYS].drop_duplicates().itertuples(index=False, name=None)
    )
    missing_tasks = expected_tasks - actual_tasks
    unexpected_tasks = actual_tasks - expected_tasks
    if missing_tasks or unexpected_tasks:
        raise ValueError(
            f"{spec.name}: task grid mismatch; missing={len(missing_tasks)}, "
            f"unexpected={len(unexpected_tasks)}"
        )

    expected_outputs = _expected_output_keys(
        spec.fit_ranks, include_oracle_omega=spec.oracle_omega
    )
    expected_rows = spec.expected_tasks * len(expected_outputs)
    if len(validated) != expected_rows:
        raise ValueError(
            f"{spec.name}: expected {expected_rows} raw rows, found {len(validated)}"
        )
    for task, task_rows in validated.groupby(TASK_KEYS, sort=False):
        output_keys = set(
            task_rows[["fit_rank", "method", "interval", "estimand"]].itertuples(
                index=False, name=None
            )
        )
        if output_keys != expected_outputs:
            missing = expected_outputs - output_keys
            unexpected = output_keys - expected_outputs
            raise ValueError(
                f"{spec.name}: estimator signature mismatch for task {task}; "
                f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
            )
        if task_rows["seed"].nunique(dropna=False) != 1:
            raise ValueError(f"{spec.name}: task {task} contains multiple seeds")
        for common_column in (
            "target_degree",
            "expected_degree",
            "realized_degree",
            "sparsity",
            "task_seconds",
        ):
            if task_rows[common_column].nunique(dropna=False) != 1:
                raise ValueError(
                    f"{spec.name}: task {task} varies within {common_column}"
                )

    numeric_columns = [
        "estimate",
        "truth",
        "error",
        "squared_error",
        "se",
        "ci_lower",
        "ci_upper",
        "interval_length",
    ]
    for column in numeric_columns:
        validated[column] = pd.to_numeric(validated[column], errors="coerce")
    for column in (
        "target_degree",
        "expected_degree",
        "realized_degree",
        "sparsity",
        "task_seconds",
        "variance_invalid",
    ):
        validated[column] = pd.to_numeric(validated[column], errors="coerce")
    finite_common = np.isfinite(
        validated[
            [
                "target_degree",
                "expected_degree",
                "realized_degree",
                "sparsity",
                "task_seconds",
                "variance_invalid",
                "truth",
            ]
        ]
    ).all(axis=1)
    if not finite_common.all():
        raise ValueError(
            f"{spec.name}: truth and task-level diagnostics must be finite"
        )
    if (
        (validated["target_degree"] <= 0.0)
        | (validated["expected_degree"] <= 0.0)
        | (validated["realized_degree"] < 0.0)
        | (validated["sparsity"] < 0.0)
        | (validated["sparsity"] > 1.0)
        | (validated["task_seconds"] < 0.0)
    ).any():
        raise ValueError(
            f"{spec.name}: task-level diagnostics are outside their domains"
        )
    if not validated["variance_invalid"].isin([0.0, 1.0]).all():
        raise ValueError(f"{spec.name}: variance_invalid must be a binary diagnostic")
    truth_counts = validated.groupby(TASK_KEYS + ["estimand"])["truth"].nunique()
    if not (truth_counts == 1).all():
        raise ValueError(f"{spec.name}: methods disagree on the estimand truth")

    failed = validated["failed"]
    failed_rows = validated.loc[failed]
    failure_reason = failed_rows["failure_reason"].fillna("").astype(str).str.strip()
    failure_contract = (
        failed_rows["estimate"].isna()
        & np.isneginf(failed_rows["ci_lower"])
        & np.isposinf(failed_rows["ci_upper"])
        & np.isposinf(failed_rows["interval_length"])
        & failed_rows["covered"]
        & failure_reason.ne("")
    )
    if not failure_contract.all():
        example = (
            failed_rows.loc[~failure_contract, ROW_KEYS].head(3).to_dict("records")
        )
        raise ValueError(
            f"{spec.name}: failed fits must return no point and the full line; e.g. {example}"
        )

    successful = validated.loc[~failed]
    finite_success_columns = [
        "estimate",
        "truth",
        "error",
        "squared_error",
        "ci_lower",
        "ci_upper",
        "interval_length",
    ]
    finite_success = np.isfinite(successful[finite_success_columns]).all(axis=1)
    ordered_intervals = successful["ci_lower"] <= successful["ci_upper"]
    nonnegative_lengths = successful["interval_length"] >= 0.0
    if not (finite_success & ordered_intervals & nonnegative_lengths).all():
        invalid = ~(finite_success & ordered_intervals & nonnegative_lengths)
        example = successful.loc[invalid, ROW_KEYS].head(3).to_dict("records")
        raise ValueError(f"{spec.name}: malformed successful rows, e.g. {example}")

    nonprojection = successful["interval"] != "bonferroni_ellipsoid"
    valid_standard_error = np.isfinite(successful.loc[nonprojection, "se"]) & (
        successful.loc[nonprojection, "se"] >= 0.0
    )
    if not valid_standard_error.all():
        raise ValueError(
            f"{spec.name}: successful Wald rows require finite nonnegative SEs"
        )

    if not np.allclose(
        successful["error"],
        successful["estimate"] - successful["truth"],
        rtol=1e-8,
        atol=1e-10,
    ):
        raise ValueError(
            f"{spec.name}: error is inconsistent with estimate minus truth"
        )
    if not np.allclose(
        successful["squared_error"],
        successful["error"] ** 2,
        rtol=1e-8,
        atol=1e-10,
    ):
        raise ValueError(f"{spec.name}: squared_error is inconsistent with error")
    if not np.allclose(
        successful["interval_length"],
        successful["ci_upper"] - successful["ci_lower"],
        rtol=1e-8,
        atol=1e-10,
    ):
        raise ValueError(
            f"{spec.name}: interval lengths are inconsistent with endpoints"
        )
    recomputed_coverage = (successful["ci_lower"] <= successful["truth"]) & (
        successful["truth"] <= successful["ci_upper"]
    )
    if not recomputed_coverage.equals(successful["covered"]):
        raise ValueError(f"{spec.name}: covered flags are inconsistent with endpoints")

    proposed_success = successful[
        successful["method"].isin(["vertex_split_iv_single", "vertex_rotate_iv"])
    ]
    if not proposed_success.empty:
        proposed_diagnostics = proposed_success[
            [
                "raw_min_eigenvalue",
                "minimum_anchor_eigenvalue",
                "minimum_anchor_signal_ratio",
                "total_identity_error",
            ]
        ].apply(pd.to_numeric, errors="coerce")
        valid_proposed = (
            np.isfinite(proposed_diagnostics).all(axis=1)
            & (proposed_diagnostics["raw_min_eigenvalue"] >= 0.2 - 1e-10)
            & (proposed_diagnostics["minimum_anchor_eigenvalue"] > 0.0)
            & (proposed_diagnostics["minimum_anchor_signal_ratio"] > 0.0)
            & (proposed_diagnostics["total_identity_error"] <= 1e-8)
        )
        if not valid_proposed.all():
            raise ValueError(
                f"{spec.name}: a successful proposed fit violates its diagnostic contract"
            )

    return validated


def summarize_estimators(raw: pd.DataFrame) -> pd.DataFrame:
    """Compute point, interval, and failure metrics without conflating their samples."""

    summary_keys = (
        ["experiment"] if "experiment" in raw.columns else []
    ) + SUMMARY_KEYS
    records: list[dict[str, object]] = []
    for keys, group in raw.groupby(summary_keys, dropna=False, sort=True):
        failed = group["failed"].astype(bool).to_numpy()
        success = ~failed
        covered = group["covered"].astype(bool).to_numpy()
        errors = pd.to_numeric(group["error"], errors="coerce").to_numpy(dtype=float)
        estimates = pd.to_numeric(group["estimate"], errors="coerce").to_numpy(
            dtype=float
        )
        lengths = pd.to_numeric(group["interval_length"], errors="coerce").to_numpy(
            dtype=float
        )
        successful_errors = errors[success]
        successful_estimates = estimates[success]
        successful_lengths = lengths[success]
        replications = int(group["replication"].nunique())
        successful_replications = int(np.sum(success))
        failed_replications = int(np.sum(failed))
        unconditional_covered = int(np.sum(covered))
        conditional_covered = int(np.sum(covered[success]))

        unconditional_coverage = unconditional_covered / replications
        conditional_coverage = (
            conditional_covered / successful_replications
            if successful_replications
            else np.nan
        )
        failure_rate = failed_replications / replications
        unconditional_bounds = wilson_interval(unconditional_covered, replications)
        conditional_bounds = wilson_interval(
            conditional_covered, successful_replications
        )
        failure_bounds = wilson_interval(failed_replications, replications)

        bias, bias_mcse, _, _ = _mean_se_interval(successful_errors)
        monte_carlo_sd = (
            float(np.std(successful_estimates, ddof=1))
            if successful_replications > 1
            else np.nan
        )
        rmse = (
            float(np.sqrt(np.mean(successful_errors**2)))
            if successful_replications
            else np.nan
        )
        if successful_replications > 1 and np.isfinite(rmse) and rmse > 0.0:
            squared_error_sd = float(np.std(successful_errors**2, ddof=1))
            rmse_mcse = squared_error_sd / (
                2.0 * rmse * np.sqrt(successful_replications)
            )
        else:
            rmse_mcse = np.nan
        method_failure_reasons = sorted(
            {
                str(value)
                for value in group.loc[group["failed"], "failure_reason"]
                if pd.notna(value) and str(value)
            }
        )
        record = dict(zip(summary_keys, keys))
        record.update(
            {
                "replications": replications,
                "successful_replications": successful_replications,
                "failed_replications": failed_replications,
                "conditional_trials": successful_replications,
                "mean_truth": float(pd.to_numeric(group["truth"]).mean()),
                "mean_estimate": (
                    float(np.mean(successful_estimates))
                    if successful_replications
                    else np.nan
                ),
                "bias": bias,
                "bias_mcse": bias_mcse,
                "monte_carlo_sd": monte_carlo_sd,
                "rmse": rmse,
                "rmse_mcse": rmse_mcse,
                "mean_absolute_error": (
                    float(np.mean(np.abs(successful_errors)))
                    if successful_replications
                    else np.nan
                ),
                "unconditional_set_coverage": unconditional_coverage,
                "unconditional_coverage_mcse": math.sqrt(
                    unconditional_coverage
                    * (1.0 - unconditional_coverage)
                    / replications
                ),
                "unconditional_coverage_wilson_lower": unconditional_bounds[0],
                "unconditional_coverage_wilson_upper": unconditional_bounds[1],
                "conditional_coverage": conditional_coverage,
                "conditional_coverage_mcse": (
                    math.sqrt(
                        conditional_coverage
                        * (1.0 - conditional_coverage)
                        / successful_replications
                    )
                    if successful_replications
                    else np.nan
                ),
                "conditional_coverage_wilson_lower": conditional_bounds[0],
                "conditional_coverage_wilson_upper": conditional_bounds[1],
                "failure_rate": failure_rate,
                "failure_rate_mcse": math.sqrt(
                    failure_rate * (1.0 - failure_rate) / replications
                ),
                "failure_rate_wilson_lower": failure_bounds[0],
                "failure_rate_wilson_upper": failure_bounds[1],
                "variance_invalid_rate": float(
                    pd.to_numeric(group["variance_invalid"], errors="coerce").mean()
                ),
                "conditional_mean_interval_length": (
                    float(np.mean(successful_lengths))
                    if successful_replications
                    else np.nan
                ),
                "conditional_median_interval_length": (
                    float(np.median(successful_lengths))
                    if successful_replications
                    else np.nan
                ),
                "unconditional_mean_set_length": float(np.mean(lengths)),
                "mean_realized_degree": float(
                    pd.to_numeric(group["realized_degree"], errors="coerce").mean()
                ),
                "mean_spectral_rmse": float(
                    pd.to_numeric(group["spectral_rmse"], errors="coerce").mean()
                ),
                "median_condition_number": float(
                    pd.to_numeric(group["condition_number"], errors="coerce").median()
                ),
                # The raw diagnostic is method-specific: for ARP it is the
                # minimum cross-proxy canonical correlation used by the
                # fail-closed rule.  Keep a neutral column name in the common
                # estimator schema and give it its ARP meaning only in plots.
                "q10_minimum_moment": float(
                    pd.to_numeric(
                        group["raw_min_eigenvalue"], errors="coerce"
                    ).quantile(0.10)
                ),
                "mean_minimum_anchor_signal_ratio": float(
                    pd.to_numeric(
                        group["minimum_anchor_signal_ratio"], errors="coerce"
                    ).mean()
                ),
                "maximum_total_identity_error": float(
                    pd.to_numeric(group["total_identity_error"], errors="coerce").max()
                ),
                "failure_reasons": ";".join(method_failure_reasons),
            }
        )
        records.append(record)
    return (
        pd.DataFrame.from_records(records)
        .sort_values(summary_keys)
        .reset_index(drop=True)
    )


def _parse_metadata_csv(value: object, cast) -> tuple[object, ...]:
    return tuple(cast(item.strip()) for item in str(value).split(",") if item.strip())


def validate_metadata(
    metadata: Mapping[str, object], raw: pd.DataFrame, spec: ExperimentSpec
) -> None:
    """Cross-check the runner metadata against the frozen manifest and raw file."""

    arguments = metadata.get("arguments")
    if not isinstance(arguments, Mapping):
        raise ValueError(f"{spec.name}: metadata.json has no arguments mapping")
    expected_arguments = {
        "n": set(spec.n_values),
        "degree_regimes": set(spec.degree_regimes),
        "scenarios": set(spec.scenarios),
        "fit_ranks": set(spec.fit_ranks),
    }
    parsed_arguments = {
        "n": set(_parse_metadata_csv(arguments.get("n"), int)),
        "degree_regimes": set(
            _parse_metadata_csv(arguments.get("degree_regimes"), str)
        ),
        "scenarios": set(_parse_metadata_csv(arguments.get("scenarios"), str)),
        "fit_ranks": set(_parse_metadata_csv(arguments.get("fit_ranks"), int)),
    }
    for key, expected in expected_arguments.items():
        if parsed_arguments[key] != expected:
            raise ValueError(
                f"{spec.name}: metadata {key}={parsed_arguments[key]} does not match {expected}"
            )
    if int(arguments.get("replications", -1)) != spec.repetitions:
        raise ValueError(
            f"{spec.name}: metadata replication count does not match manifest"
        )
    if int(arguments.get("seed", -1)) != 20260810:
        raise ValueError(f"{spec.name}: metadata seed root is not 20260810")
    if bool(arguments.get("oracle_omega", False)) != spec.oracle_omega:
        raise ValueError(
            f"{spec.name}: metadata oracle_omega does not match the frozen manifest"
        )
    if int(metadata.get("task_count", -1)) != spec.expected_tasks:
        raise ValueError(f"{spec.name}: metadata task_count does not match manifest")
    if int(metadata.get("row_count", -1)) != len(raw):
        raise ValueError(f"{spec.name}: metadata row_count does not match raw.csv")
    for version_field in (
        "numpy_version",
        "pandas_version",
        "scipy_version",
        "matplotlib_version",
        "python_version",
        "platform",
    ):
        if (
            not isinstance(metadata.get(version_field), str)
            or not metadata[version_field]
        ):
            raise ValueError(f"{spec.name}: metadata is missing {version_field}")

    recorded_hashes = metadata.get("source_sha256")
    if not isinstance(recorded_hashes, Mapping):
        raise ValueError(f"{spec.name}: metadata has no source_sha256 mapping")
    missing_hashes = REQUIRED_PROVENANCE_PATHS - set(recorded_hashes)
    if missing_hashes:
        raise ValueError(
            f"{spec.name}: source provenance is missing {sorted(missing_hashes)}"
        )
    project_root = Path(__file__).resolve().parents[1]
    for relative_path in sorted(GENERATION_PROVENANCE_PATHS):
        archived_hash = str(recorded_hashes[relative_path])
        validation_path = RECORDED_SOURCE_SNAPSHOT_PATHS.get(
            relative_path, relative_path
        )
        preserved_hash = _sha256(project_root / validation_path)
        if archived_hash != preserved_hash:
            raise ValueError(
                f"{spec.name}: preserved production source hash differs for "
                f"{relative_path}"
            )


def validate_runner_summary(
    runner_summary: pd.DataFrame, recomputed: pd.DataFrame, spec: ExperimentSpec
) -> None:
    """Check the runner summary's key counts/rates against an independent aggregation."""

    missing_columns = sorted(
        REQUIRED_RUNNER_SUMMARY_COLUMNS - set(runner_summary.columns)
    )
    if missing_columns:
        raise ValueError(
            f"{spec.name}: summary.csv is missing columns {missing_columns}"
        )
    if runner_summary.duplicated(SUMMARY_KEYS).any():
        raise ValueError(f"{spec.name}: summary.csv contains duplicate keys")
    comparison_columns = [
        "replications",
        "successful_replications",
        "failed_replications",
        "conditional_trials",
        "unconditional_set_coverage",
        "conditional_coverage",
        "failure_rate",
        "variance_invalid_rate",
    ]
    merged = recomputed[SUMMARY_KEYS + comparison_columns].merge(
        runner_summary[SUMMARY_KEYS + comparison_columns],
        on=SUMMARY_KEYS,
        how="outer",
        suffixes=("_recomputed", "_runner"),
        indicator=True,
    )
    if not (merged["_merge"] == "both").all():
        raise ValueError(f"{spec.name}: summary.csv keys do not match raw.csv")
    for column in comparison_columns:
        left = pd.to_numeric(merged[f"{column}_recomputed"], errors="coerce")
        right = pd.to_numeric(merged[f"{column}_runner"], errors="coerce")
        if not np.allclose(left, right, rtol=1e-10, atol=1e-12, equal_nan=True):
            raise ValueError(f"{spec.name}: summary.csv disagrees on {column}")


def load_experiment(
    results_root: Path, spec: ExperimentSpec
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and validate one completed production directory."""

    directory = results_root / spec.directory
    required_paths = {
        "raw": directory / "raw.csv",
        "summary": directory / "summary.csv",
        "metadata": directory / "metadata.json",
    }
    missing = [str(path) for path in required_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{spec.name}: production output is incomplete; missing {', '.join(missing)}"
        )
    raw = validate_raw(pd.read_csv(required_paths["raw"]), spec)
    validate_task_seeds(raw, spec)
    with required_paths["metadata"].open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    validate_metadata(metadata, raw, spec)
    recomputed = summarize_estimators(raw)
    runner_summary = pd.read_csv(required_paths["summary"])
    validate_runner_summary(runner_summary, recomputed, spec)
    raw.insert(0, "experiment", spec.name)
    recomputed.insert(0, "experiment", spec.name)
    return raw, recomputed


def select_primary(raw: pd.DataFrame) -> pd.DataFrame:
    """Select exactly one prespecified inferential row per primary method and estimand."""

    mask = pd.Series(False, index=raw.index)
    for method, interval in PRIMARY_INTERVALS.items():
        mask |= (raw["method"] == method) & (raw["interval"] == interval)
    selected = raw.loc[mask].copy()
    duplicates = selected.duplicated(
        ["experiment"] + TASK_KEYS + ["fit_rank", "method", "estimand"], keep=False
    )
    if duplicates.any():
        raise ValueError(
            "primary-interval selection produced duplicate point-estimator rows"
        )
    return selected


def paired_method_comparisons(primary: pd.DataFrame) -> pd.DataFrame:
    """Compare primary estimators, separating common-success and all-pair metrics."""

    reference_method = "vertex_rotate_iv"
    comparators = (
        "oracle_positions_matched_folds",
        "oracle_positions",
        "naive_ase",
        "nath_eiv_plugin",
    )
    group_keys = [
        "experiment",
        "scenario",
        "n",
        "degree_regime",
        "fit_rank",
        "estimand",
    ]
    records: list[dict[str, object]] = []
    reference = primary[primary["method"] == reference_method]
    for comparator in comparators:
        candidate = primary[primary["method"] == comparator]
        merged = reference.merge(
            candidate,
            on=group_keys + ["replication", "seed"],
            suffixes=("_reference", "_comparator"),
            how="inner",
            validate="one_to_one",
        )
        if not np.allclose(
            pd.to_numeric(merged["truth_reference"], errors="coerce"),
            pd.to_numeric(merged["truth_comparator"], errors="coerce"),
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError(f"paired truths disagree for comparator {comparator}")
        for keys, group in merged.groupby(group_keys, sort=True):
            reference_success = ~group["failed_reference"].astype(bool).to_numpy()
            comparator_success = ~group["failed_comparator"].astype(bool).to_numpy()
            paired_success = reference_success & comparator_success
            reference_error = pd.to_numeric(
                group["error_reference"], errors="coerce"
            ).to_numpy(dtype=float)
            comparator_error = pd.to_numeric(
                group["error_comparator"], errors="coerce"
            ).to_numpy(dtype=float)
            absolute_difference = np.abs(reference_error[paired_success]) - np.abs(
                comparator_error[paired_success]
            )
            squared_difference = (
                reference_error[paired_success] ** 2
                - comparator_error[paired_success] ** 2
            )
            coverage_difference = (
                group.loc[paired_success, "covered_reference"].astype(int).to_numpy()
                - group.loc[paired_success, "covered_comparator"].astype(int).to_numpy()
            )
            failure_difference = (
                group["failed_reference"].astype(int).to_numpy()
                - group["failed_comparator"].astype(int).to_numpy()
            )
            absolute_stats = _mean_se_interval(absolute_difference)
            squared_stats = _mean_se_interval(squared_difference)
            coverage_stats = _mean_se_interval(coverage_difference)
            failure_stats = _mean_se_interval(failure_difference)
            reference_wins = int(np.sum(absolute_difference < 0.0))
            paired_trials = int(np.sum(paired_success))
            win_bounds = wilson_interval(reference_wins, paired_trials)
            record = dict(zip(group_keys, keys))
            record.update(
                {
                    "reference_method": reference_method,
                    "reference_interval": PRIMARY_INTERVALS[reference_method],
                    "comparator_method": comparator,
                    "comparator_interval": PRIMARY_INTERVALS[comparator],
                    "paired_replications": len(group),
                    "common_success_replications": paired_trials,
                    "common_success_mean_absolute_error_difference": (
                        absolute_stats[0]
                    ),
                    "common_success_absolute_error_difference_mcse": (
                        absolute_stats[1]
                    ),
                    "common_success_absolute_error_difference_lower": (
                        absolute_stats[2]
                    ),
                    "common_success_absolute_error_difference_upper": (
                        absolute_stats[3]
                    ),
                    "common_success_mean_squared_error_difference": (
                        squared_stats[0]
                    ),
                    "common_success_squared_error_difference_mcse": (
                        squared_stats[1]
                    ),
                    "common_success_squared_error_difference_lower": (
                        squared_stats[2]
                    ),
                    "common_success_squared_error_difference_upper": (
                        squared_stats[3]
                    ),
                    "common_success_reference_minus_comparator_coverage": (
                        coverage_stats[0]
                    ),
                    "common_success_reference_minus_comparator_coverage_mcse": (
                        coverage_stats[1]
                    ),
                    "failure_rate_difference": failure_stats[0],
                    "failure_rate_difference_mcse": failure_stats[1],
                    "common_success_reference_lower_absolute_error_rate": (
                        reference_wins / paired_trials if paired_trials else np.nan
                    ),
                    "common_success_reference_lower_absolute_error_wilson_lower": (
                        win_bounds[0]
                    ),
                    "common_success_reference_lower_absolute_error_wilson_upper": (
                        win_bounds[1]
                    ),
                }
            )
            records.append(record)
    if not records:
        return pd.DataFrame()
    return (
        pd.DataFrame.from_records(records)
        .sort_values(group_keys + ["comparator_method"])
        .reset_index(drop=True)
    )


def paired_null_intervals(raw: pd.DataFrame) -> pd.DataFrame:
    """Compare null intervals on draws where both procedures return finite sets."""

    keys = [
        "experiment",
        "scenario",
        "n",
        "degree_regime",
        "fit_rank",
        "estimand",
        "replication",
        "seed",
    ]
    null_rows = raw[
        (raw["experiment"] == "null_stress")
        & (raw["method"] == "vertex_rotate_iv")
        & (raw["estimand"] == "indirect")
    ]
    wald = null_rows[null_rows["interval"] == "joint_row"]
    projection = null_rows[null_rows["interval"] == "bonferroni_ellipsoid"]
    merged = wald.merge(
        projection,
        on=keys,
        suffixes=("_wald", "_projection"),
        validate="one_to_one",
    )
    if not np.allclose(
        pd.to_numeric(merged["truth_wald"], errors="coerce"),
        pd.to_numeric(merged["truth_projection"], errors="coerce"),
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError(
            "Wald and projection rows disagree on the true indirect effect"
        )
    group_keys = keys[:-2]
    records: list[dict[str, object]] = []
    for group_values, group in merged.groupby(group_keys, sort=True):
        wald_success = ~group["failed_wald"].astype(bool).to_numpy()
        projection_success = ~group["failed_projection"].astype(bool).to_numpy()
        paired_success = wald_success & projection_success
        coverage_difference = (
            group.loc[paired_success, "covered_projection"].astype(int).to_numpy()
            - group.loc[paired_success, "covered_wald"].astype(int).to_numpy()
        )
        length_difference = pd.to_numeric(
            group.loc[paired_success, "interval_length_projection"],
            errors="coerce",
        ).to_numpy(dtype=float) - pd.to_numeric(
            group.loc[paired_success, "interval_length_wald"], errors="coerce"
        ).to_numpy(
            dtype=float
        )
        coverage_stats = _mean_se_interval(coverage_difference)
        length_stats = _mean_se_interval(length_difference)
        projection_covered = (
            group.loc[paired_success, "covered_projection"].astype(bool).to_numpy()
        )
        wald_covered = group.loc[paired_success, "covered_wald"].astype(bool).to_numpy()
        projection_covers_wald_misses = int(np.sum(projection_covered & ~wald_covered))
        wald_covers_projection_misses = int(np.sum(wald_covered & ~projection_covered))
        paired_trials = int(np.sum(paired_success))
        projection_discordance_bounds = wilson_interval(
            projection_covers_wald_misses, paired_trials
        )
        wald_discordance_bounds = wilson_interval(
            wald_covers_projection_misses, paired_trials
        )
        record = dict(zip(group_keys, group_values))
        record.update(
            {
                "paired_replications": len(group),
                "common_success_replications": paired_trials,
                "wald_interval": "joint_row",
                "projection_interval": "bonferroni_ellipsoid",
                "common_success_projection_minus_wald_coverage": coverage_stats[0],
                "common_success_projection_minus_wald_coverage_mcse": (
                    coverage_stats[1]
                ),
                "common_success_projection_minus_wald_mean_interval_length": (
                    length_stats[0]
                ),
                "common_success_projection_minus_wald_mean_interval_length_mcse": (
                    length_stats[1]
                ),
                "common_success_projection_covers_wald_misses_count": (
                    projection_covers_wald_misses
                ),
                "common_success_projection_covers_wald_misses_rate": (
                    projection_covers_wald_misses / paired_trials
                    if paired_trials
                    else np.nan
                ),
                "common_success_projection_covers_wald_misses_wilson_lower": (
                    projection_discordance_bounds[0]
                ),
                "common_success_projection_covers_wald_misses_wilson_upper": (
                    projection_discordance_bounds[1]
                ),
                "common_success_wald_covers_projection_misses_count": (
                    wald_covers_projection_misses
                ),
                "common_success_wald_covers_projection_misses_rate": (
                    wald_covers_projection_misses / paired_trials
                    if paired_trials
                    else np.nan
                ),
                "common_success_wald_covers_projection_misses_wilson_lower": (
                    wald_discordance_bounds[0]
                ),
                "common_success_wald_covers_projection_misses_wilson_upper": (
                    wald_discordance_bounds[1]
                ),
            }
        )
        records.append(record)
    return (
        pd.DataFrame.from_records(records)
        .sort_values(group_keys)
        .reset_index(drop=True)
    )


def _style_axis(axis: plt.Axes) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(axis="y", color="#D9D9D9", linewidth=0.6, zorder=0)
    axis.set_axisbelow(True)


def _asymmetric_errors(
    frame: pd.DataFrame, value: str, lower: str, upper: str
) -> np.ndarray:
    center = frame[value].to_numpy(dtype=float)
    errors = np.vstack(
        (
            center - frame[lower].to_numpy(dtype=float),
            frame[upper].to_numpy(dtype=float) - center,
        )
    )
    finite_negative = np.isfinite(errors) & (errors < -1e-12)
    if finite_negative.any():
        raise ValueError("interval bounds do not enclose the plotted center")
    return np.maximum(errors, 0.0)


def _realized_degree_tick_labels(
    frame: pd.DataFrame, n_values: Sequence[int]
) -> list[str]:
    """Label finite-sample graph sizes with their realized mean degrees.

    Summary diagnostics are repeated for every estimator in a simulation cell.  The
    agreement check prevents a plot from reporting an arbitrary estimator's value if
    those duplicated diagnostics ever diverge.
    """

    required_columns = {"n", "mean_realized_degree"}
    missing_columns = sorted(required_columns - set(frame.columns))
    if missing_columns:
        raise ValueError(
            "degree tick labels require columns: " + ", ".join(missing_columns)
        )

    labels = []
    for n_value in n_values:
        cell_values = pd.to_numeric(
            frame.loc[frame["n"] == n_value, "mean_realized_degree"],
            errors="coerce",
        ).to_numpy(dtype=float)
        if cell_values.size == 0:
            raise ValueError(f"missing realized mean degree for n={n_value}")
        if not np.all(np.isfinite(cell_values)):
            raise ValueError(f"nonfinite realized mean degree for n={n_value}")
        if not np.allclose(cell_values, cell_values[0], rtol=0.0, atol=1e-10):
            raise ValueError(
                f"realized mean degree disagrees across plotted series for n={n_value}"
            )
        labels.append(f"n={int(n_value)}\nmean={cell_values[0]:.1f}")
    return labels


def _save_figure(figure: plt.Figure, figure_dir: Path, stem: str) -> None:
    figure.savefig(
        figure_dir / f"{stem}.pdf",
        bbox_inches="tight",
        metadata={"Creator": "scripts/analyze_results.py"},
    )
    figure.savefig(figure_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(figure)


def _registered_method_label(method: str) -> str:
    """Name a primary method together with its prespecified interval procedure."""

    return f"{METHOD_LABELS[method]} ({PRIMARY_INTERVAL_LABELS[method]})"


def _method_legend_handles(methods: Sequence[str]) -> list[Line2D]:
    return [
        Line2D(
            [0],
            [0],
            color=METHOD_COLORS[method],
            marker=METHOD_MARKERS[method],
            label=_registered_method_label(method),
        )
        for method in methods
    ]


FIGURE_METHOD_LABELS = {
    "oracle_positions": "Oracle (row-HC)",
    "oracle_positions_matched_folds": "Matched oracle (combined row-HC)",
    "naive_ase": "Naive ASE (dyad)",
    "nath_eiv_plugin": "Analytic EIV (dyad)",
    "vertex_rotate_iv": "ARP--IV (joint row)",
}


def _figure_method_legend_handles(methods: Sequence[str]) -> list[Line2D]:
    """Use compact labels so multi-panel figures retain readable type at text width."""

    return [
        Line2D(
            [0],
            [0],
            color=METHOD_COLORS[method],
            marker=METHOD_MARKERS[method],
            label=FIGURE_METHOD_LABELS[method],
        )
        for method in methods
    ]


def make_confirmatory_figures(summary: pd.DataFrame, figure_dir: Path) -> None:
    """Plot accuracy and inference separately so failure is never hidden by coverage."""

    methods = list(PRIMARY_INTERVALS)
    data = summary[
        (summary["experiment"] == "confirmatory")
        & (summary["estimand"] == "indirect")
        & summary["method"].isin(methods)
    ]
    degree_order = DISPLAY_DEGREE_ORDER
    n_values = (400, 800, 1600)

    with plt.rc_context(PLOT_STYLE):
        figure, axes = plt.subplots(
            2,
            3,
            figsize=(8.4, 5.2),
            sharex="col",
            sharey="row",
            constrained_layout=True,
        )
        for column, degree in enumerate(degree_order):
            degree_data = data[data["degree_regime"] == degree]
            tick_labels = _realized_degree_tick_labels(degree_data, n_values)
            for method in methods:
                method_data = degree_data[degree_data["method"] == method].sort_values(
                    "n"
                )
                # Accuracy conditional on a tiny selected set is not an
                # interpretable operating characteristic.  The registered
                # summary CSV retains every value; the figure shows an ARP
                # accuracy point only when at least half the replications
                # returned a finite estimate.  The companion inference panel
                # reports every unconditional failure rate.
                if method == "vertex_rotate_iv":
                    method_data = method_data[
                        2 * method_data["successful_replications"]
                        >= method_data["replications"]
                    ]
                color = METHOD_COLORS[method]
                marker = METHOD_MARKERS[method]
                axes[0, column].errorbar(
                    method_data["n"],
                    method_data["bias"],
                    yerr=Z_975 * method_data["bias_mcse"],
                    color=color,
                    marker=marker,
                    capsize=2,
                )
                axes[1, column].errorbar(
                    method_data["n"],
                    method_data["rmse"],
                    yerr=Z_975 * method_data["rmse_mcse"],
                    color=color,
                    marker=marker,
                    capsize=2,
                )
            axes[0, column].axhline(0.0, color="#777777", linewidth=0.8)
            axes[0, column].set_title(DEGREE_LABELS[degree])
            axes[1, column].set_xlabel(r"$n$; mean realized degree")
            axes[1, column].set_xscale("log", base=2)
            axes[1, column].set_xticks(n_values, labels=tick_labels)
            axes[1, column].tick_params(axis="x", labelsize=6.5)
            for axis in axes[:, column]:
                _style_axis(axis)
        axes[0, 0].set_ylabel("Bias | successful fit\n(95% MC error bar)")
        axes[1, 0].set_ylabel("RMSE | successful fit\n(95% MC error bar)")
        figure.legend(
            handles=_figure_method_legend_handles(methods),
            loc="outside lower center",
            ncol=5,
            frameon=False,
        )
        figure.suptitle("Well-conditioned sparse-graph accuracy")
        _save_figure(figure, figure_dir, "confirmatory_accuracy")

        figure, axes = plt.subplots(
            2,
            3,
            figsize=(8.4, 5.2),
            sharex="col",
            sharey="row",
            constrained_layout=True,
        )
        for column, degree in enumerate(degree_order):
            degree_data = data[data["degree_regime"] == degree]
            tick_labels = _realized_degree_tick_labels(degree_data, n_values)
            for method in methods:
                method_data = degree_data[degree_data["method"] == method].sort_values(
                    "n"
                )
                color = METHOD_COLORS[method]
                marker = METHOD_MARKERS[method]
                axes[0, column].errorbar(
                    method_data["n"],
                    method_data["conditional_coverage"],
                    yerr=_asymmetric_errors(
                        method_data,
                        "conditional_coverage",
                        "conditional_coverage_wilson_lower",
                        "conditional_coverage_wilson_upper",
                    ),
                    color=color,
                    marker=marker,
                    capsize=2,
                )
                axes[1, column].errorbar(
                    method_data["n"],
                    method_data["failure_rate"],
                    yerr=_asymmetric_errors(
                        method_data,
                        "failure_rate",
                        "failure_rate_wilson_lower",
                        "failure_rate_wilson_upper",
                    ),
                    color=color,
                    marker=marker,
                    capsize=2,
                )
            axes[0, column].axhline(
                0.95, color="#777777", linewidth=0.8, linestyle="--"
            )
            axes[0, column].set_title(DEGREE_LABELS[degree])
            axes[1, column].set_xlabel(r"$n$; mean realized degree")
            axes[1, column].set_xscale("log", base=2)
            axes[1, column].set_xticks(n_values, labels=tick_labels)
            axes[1, column].tick_params(axis="x", labelsize=6.5)
            for axis in axes[:, column]:
                axis.set_ylim(-0.03, 1.03)
                _style_axis(axis)
        axes[0, 0].set_ylabel("95% coverage | successful fit\n(Wilson interval)")
        axes[1, 0].set_ylabel("Unconditional failure rate\n(Wilson interval)")
        figure.legend(
            handles=_figure_method_legend_handles(methods),
            loc="outside lower center",
            ncol=5,
            frameon=False,
        )
        figure.suptitle("Well-conditioned sparse-graph inference")
        _save_figure(figure, figure_dir, "confirmatory_inference")


def make_null_figure(summary: pd.DataFrame, figure_dir: Path) -> None:
    data = summary[
        (summary["experiment"] == "null_stress")
        & (summary["method"] == "vertex_rotate_iv")
        & (summary["estimand"] == "indirect")
        & summary["interval"].isin(["joint_row", "bonferroni_ellipsoid"])
    ]
    scenarios = [
        "null_treatment_mediator",
        "null_outcome_mediator",
        "double_zero",
        "cancellation_null",
    ]
    intervals = ["joint_row", "bonferroni_ellipsoid"]
    interval_labels = {
        "joint_row": "Joint-row Wald",
        "bonferroni_ellipsoid": "Invariant ellipsoid projection",
    }
    interval_colors = {"joint_row": "#0072B2", "bonferroni_ellipsoid": "#CC79A7"}
    offsets = {"joint_row": -0.10, "bonferroni_ellipsoid": 0.10}

    with plt.rc_context(PLOT_STYLE):
        figure, axes = plt.subplots(
            3,
            2,
            figsize=(8.4, 7.0),
            sharex="col",
            sharey="row",
            constrained_layout=True,
        )
        for column, n_value in enumerate((800, 1600)):
            n_data = data[data["n"] == n_value]
            for interval in intervals:
                interval_data = (
                    n_data[n_data["interval"] == interval]
                    .set_index("scenario")
                    .reindex(scenarios)
                )
                x = np.arange(len(scenarios), dtype=float) + offsets[interval]
                axes[0, column].errorbar(
                    x,
                    interval_data["conditional_coverage"],
                    yerr=_asymmetric_errors(
                        interval_data,
                        "conditional_coverage",
                        "conditional_coverage_wilson_lower",
                        "conditional_coverage_wilson_upper",
                    ),
                    color=interval_colors[interval],
                    marker="o" if interval == "joint_row" else "s",
                    linestyle="none",
                    capsize=2,
                    label=interval_labels[interval],
                )
                axes[1, column].scatter(
                    x,
                    interval_data["conditional_mean_interval_length"],
                    color=interval_colors[interval],
                    marker="o" if interval == "joint_row" else "s",
                )
                axes[2, column].errorbar(
                    x,
                    interval_data["failure_rate"],
                    yerr=_asymmetric_errors(
                        interval_data,
                        "failure_rate",
                        "failure_rate_wilson_lower",
                        "failure_rate_wilson_upper",
                    ),
                    color=interval_colors[interval],
                    marker="o" if interval == "joint_row" else "s",
                    linestyle="none",
                    capsize=2,
                )
            axes[0, column].axhline(
                0.95, color="#777777", linewidth=0.8, linestyle="--"
            )
            axes[0, column].set_ylim(-0.03, 1.03)
            axes[2, column].set_ylim(-0.03, 1.03)
            axes[1, column].set_yscale("log")
            axes[0, column].set_title(f"n = {n_value}")
            axes[2, column].set_xticks(
                np.arange(len(scenarios)),
                [SCENARIO_LABELS[value] for value in scenarios],
                rotation=18,
                ha="right",
            )
            for axis in axes[:, column]:
                _style_axis(axis)
        axes[0, 0].set_ylabel("95% coverage | successful fit\n(Wilson interval)")
        axes[1, 0].set_ylabel("Mean finite interval length\n(log scale)")
        axes[2, 0].set_ylabel("Unconditional failure rate\n(Wilson interval)")
        handles = [
            Line2D(
                [0],
                [0],
                color=interval_colors[interval],
                marker="o" if interval == "joint_row" else "s",
                linestyle="none",
                label=interval_labels[interval],
            )
            for interval in intervals
        ]
        figure.legend(
            handles=handles, loc="outside lower center", ncol=2, frameon=False
        )
        figure.suptitle("Indirect-effect inference under product nulls")
        _save_figure(figure, figure_dir, "null_inference")


def make_boundary_figure(summary: pd.DataFrame, figure_dir: Path) -> None:
    """Compare every primary procedure in the prespecified weak-spectrum stress test."""

    methods = list(PRIMARY_INTERVALS)
    data = summary[
        (summary["experiment"] == "boundary_stress")
        & (summary["estimand"] == "indirect")
        & summary["method"].isin(methods)
    ]
    degree_order = DISPLAY_DEGREE_ORDER
    n_values = (400, 800, 1600)

    with plt.rc_context(PLOT_STYLE):
        figure, axes = plt.subplots(
            4,
            3,
            figsize=(8.4, 7.6),
            sharex="col",
            sharey="row",
            constrained_layout=True,
        )
        metric_specs = [
            (
                "bias",
                "bias_mcse",
                "Bias | successful fit\n(95% MC error bar)",
                False,
            ),
            (
                "rmse",
                "rmse_mcse",
                "RMSE | successful fit\n(95% MC error bar)",
                False,
            ),
            (
                "conditional_coverage",
                None,
                "95% coverage | successful fit\n(Wilson interval)",
                True,
            ),
            (
                "failure_rate",
                None,
                "Failure rate\n(unconditional; Wilson)",
                True,
            ),
        ]
        for column, degree in enumerate(degree_order):
            degree_data = data[data["degree_regime"] == degree]
            tick_labels = _realized_degree_tick_labels(degree_data, n_values)
            axes[0, column].set_title(DEGREE_LABELS[degree])
            for row_index, (metric, symmetric_error, label, is_rate) in enumerate(
                metric_specs
            ):
                axis = axes[row_index, column]
                for method in methods:
                    method_data = degree_data[
                        degree_data["method"] == method
                    ].sort_values("n")
                    if is_rate:
                        lower = f"{metric}_wilson_lower"
                        upper = f"{metric}_wilson_upper"
                        yerr = _asymmetric_errors(method_data, metric, lower, upper)
                    else:
                        yerr = Z_975 * method_data[symmetric_error]
                    axis.errorbar(
                        method_data["n"],
                        method_data[metric],
                        yerr=yerr,
                        color=METHOD_COLORS[method],
                        marker=METHOD_MARKERS[method],
                        capsize=2,
                    )
                if column == 0:
                    axis.set_ylabel(label)
                if metric == "bias":
                    axis.axhline(0.0, color="#777777", linewidth=0.8)
                if metric == "conditional_coverage":
                    axis.axhline(0.95, color="#777777", linewidth=0.8, linestyle="--")
                if is_rate:
                    axis.set_ylim(-0.03, 1.03)
                _style_axis(axis)

            axes[-1, column].set_xscale("log", base=2)
            axes[-1, column].set_xlim(360, 1780)
            axes[-1, column].set_xticks(n_values, labels=tick_labels)
            axes[-1, column].tick_params(axis="x", labelsize=6.5)
            axes[-1, column].set_xlabel(r"$n$; mean realized degree")
        figure.legend(
            handles=_figure_method_legend_handles(methods),
            loc="outside lower center",
            ncol=3,
            frameon=False,
            fontsize=7.0,
        )
        figure.suptitle("Weak-spectrum indirect-effect stress")
        _save_figure(figure, figure_dir, "weak_spectrum_stress")


def make_relevance_figure(primary_raw: pd.DataFrame, figure_dir: Path) -> None:
    """Plot the task-level ARP relevance distribution behind fail-closed output."""

    data = primary_raw[
        primary_raw["experiment"].isin(["confirmatory", "boundary_stress"])
        & (primary_raw["method"] == "vertex_rotate_iv")
        & (primary_raw["interval"] == "joint_row")
        & (primary_raw["estimand"] == "indirect")
        & (primary_raw["fit_rank"] == 2)
    ].copy()
    duplicate_keys = [
        "experiment",
        "scenario",
        "n",
        "degree_regime",
        "replication",
        "seed",
    ]
    if data.duplicated(duplicate_keys).any():
        raise ValueError("relevance ECDF requires one ARP row per simulation task")

    experiment_labels = {
        "confirmatory": "Well-conditioned spectrum",
        "boundary_stress": "Weak spectrum",
    }
    degree_colors = {
        "2log": "#7A5195",
        "sqrt": "#D55E00",
        "log2": "#0072B2",
    }
    with plt.rc_context(PLOT_STYLE):
        figure, axes = plt.subplots(
            3, 2, figsize=(7.4, 6.8), sharex=True, sharey=True, constrained_layout=True
        )
        for row_index, n_value in enumerate((400, 800, 1600)):
            for column, experiment in enumerate(("confirmatory", "boundary_stress")):
                axis = axes[row_index, column]
                panel = data[
                    (data["experiment"] == experiment) & (data["n"] == n_value)
                ]
                for degree in DISPLAY_DEGREE_ORDER:
                    values = np.sort(
                        pd.to_numeric(
                            panel.loc[
                                panel["degree_regime"] == degree,
                                "raw_min_eigenvalue",
                            ],
                            errors="coerce",
                        ).to_numpy(dtype=float)
                    )
                    if values.size == 0 or not np.all(np.isfinite(values)):
                        raise ValueError(
                            f"missing finite ARP relevance values for {experiment}, "
                            f"n={n_value}, degree={degree}"
                        )
                    probabilities = np.arange(1, values.size + 1) / values.size
                    axis.step(
                        values,
                        probabilities,
                        where="post",
                        color=degree_colors[degree],
                        label=DEGREE_LABELS[degree],
                    )
                axis.axvline(0.20, color="#555555", linestyle="--", linewidth=1.0)
                axis.set_xlim(0.0, 1.0)
                axis.set_ylim(0.0, 1.02)
                if row_index == 0:
                    axis.set_title(experiment_labels[experiment])
                if column == 0:
                    axis.set_ylabel(f"n = {n_value}\nEmpirical CDF")
                if row_index == 2:
                    axis.set_xlabel("Minimum canonical correlation across folds")
                _style_axis(axis)
        handles = [
            Line2D([0], [0], color=degree_colors[degree], label=DEGREE_LABELS[degree])
            for degree in DISPLAY_DEGREE_ORDER
        ] + [
            Line2D(
                [0],
                [0],
                color="#555555",
                linestyle="--",
                label="Fail-closed cutoff = 0.20",
            )
        ]
        figure.legend(
            handles=handles, loc="outside lower center", ncol=4, frameon=False
        )
        figure.suptitle("ARP cross-proxy relevance (descriptive, post hoc)")
        _save_figure(figure, figure_dir, "relevance_ecdf")


def make_rank_figure(summary: pd.DataFrame, figure_dir: Path) -> None:
    methods = ["naive_ase", "nath_eiv_plugin", "vertex_rotate_iv"]
    data = summary[
        (summary["experiment"] == "rank_stress")
        & (summary["estimand"] == "indirect")
        & summary["method"].isin(methods)
    ]
    line_styles = {800: "--", 1600: "-"}
    with plt.rc_context(PLOT_STYLE):
        figure, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), constrained_layout=True)
        metric_specs = [
            (
                "bias",
                "bias_mcse",
                "Bias | successful fit",
                False,
            ),
            (
                "rmse",
                "rmse_mcse",
                "RMSE | successful fit",
                False,
            ),
            ("conditional_coverage", None, "95% coverage | successful fit", True),
            ("failure_rate", None, "Unconditional failure rate", True),
        ]
        for axis, (metric, symmetric_error, label, is_rate) in zip(
            axes.flat, metric_specs
        ):
            for method in methods:
                for n_value in (800, 1600):
                    line_data = data[
                        (data["method"] == method) & (data["n"] == n_value)
                    ].sort_values("fit_rank")
                    if is_rate:
                        yerr = _asymmetric_errors(
                            line_data,
                            metric,
                            f"{metric}_wilson_lower",
                            f"{metric}_wilson_upper",
                        )
                    else:
                        yerr = Z_975 * line_data[symmetric_error]
                    axis.errorbar(
                        line_data["fit_rank"],
                        line_data[metric],
                        yerr=yerr,
                        color=METHOD_COLORS[method],
                        marker=METHOD_MARKERS[method],
                        linestyle=line_styles[n_value],
                        capsize=2,
                    )
            axis.set_xticks([1, 2, 3])
            axis.set_xlabel("Fitted spectral rank")
            axis.set_ylabel(label)
            if metric == "bias":
                axis.axhline(0.0, color="#777777", linewidth=0.8)
            if metric == "conditional_coverage":
                axis.axhline(0.95, color="#777777", linewidth=0.8, linestyle="--")
            if is_rate:
                axis.set_ylim(-0.03, 1.03)
            _style_axis(axis)
        method_handles = _figure_method_legend_handles(methods)
        n_handles = [
            Line2D(
                [0], [0], color="#555555", linestyle=line_styles[n], label=f"n = {n}"
            )
            for n in (800, 1600)
        ]
        figure.legend(
            handles=method_handles + n_handles,
            loc="outside lower center",
            ncol=5,
            frameon=False,
        )
        figure.suptitle(
            "Spectral-rank sensitivity\n"
            "(rank-2 points reuse confirmatory draws)"
        )
        _save_figure(figure, figure_dir, "rank_stress")


def make_misspecification_figure(summary: pd.DataFrame, figure_dir: Path) -> None:
    """Show both effects; direct-effect failure is central under confounding."""

    methods = list(PRIMARY_INTERVALS)
    scenarios = ["nonlinear_outcome", "omitted_confounder"]
    data = summary[
        (summary["experiment"] == "misspec_stress")
        & summary["estimand"].isin(["direct", "indirect"])
        & summary["method"].isin(methods)
    ]
    method_size_pairs = [(method, n) for method in methods for n in (800, 1600)]
    offsets = {
        pair: -0.30 + index * (0.60 / (len(method_size_pairs) - 1))
        for index, pair in enumerate(method_size_pairs)
    }
    with plt.rc_context(PLOT_STYLE):
        figure, axes = plt.subplots(
            2, 2, figsize=(7.4, 5.5), sharex="col", constrained_layout=True
        )
        for row_index, estimand in enumerate(("direct", "indirect")):
            estimand_data = data[data["estimand"] == estimand]
            for column, metric in enumerate(("bias", "conditional_coverage")):
                axis = axes[row_index, column]
                for method in methods:
                    for n_value in (800, 1600):
                        line_data = (
                            estimand_data[
                                (estimand_data["method"] == method)
                                & (estimand_data["n"] == n_value)
                            ]
                            .set_index("scenario")
                            .reindex(scenarios)
                        )
                        x = np.arange(len(scenarios)) + offsets[(method, n_value)]
                        if metric == "conditional_coverage":
                            yerr = _asymmetric_errors(
                                line_data,
                                metric,
                                f"{metric}_wilson_lower",
                                f"{metric}_wilson_upper",
                            )
                        else:
                            yerr = Z_975 * line_data["bias_mcse"]
                        axis.errorbar(
                            x,
                            line_data[metric],
                            yerr=yerr,
                            color=METHOD_COLORS[method],
                            marker="o" if n_value == 800 else "s",
                            linestyle="none",
                            capsize=2,
                        )
                if metric == "bias":
                    axis.axhline(0.0, color="#777777", linewidth=0.8)
                    axis.set_ylabel(
                        f"{estimand.title()} bias | successful fit\n"
                        "(95% MC error bar)"
                    )
                else:
                    axis.axhline(
                        0.95, color="#777777", linewidth=0.8, linestyle="--"
                    )
                    axis.set_ylim(-0.03, 1.03)
                    axis.set_ylabel(
                        f"{estimand.title()} coverage | success\n"
                        "(Wilson interval)"
                    )
                axis.set_xticks(
                    np.arange(len(scenarios)),
                    [SCENARIO_LABELS[value] for value in scenarios],
                    rotation=12,
                    ha="right",
                )
                _style_axis(axis)
        n_handles = [
            Line2D(
                [0],
                [0],
                color="#555555",
                marker="o" if n == 800 else "s",
                linestyle="none",
                label=f"n = {n}",
            )
            for n in (800, 1600)
        ]
        method_handles = [
            Line2D(
                [0],
                [0],
                color=METHOD_COLORS[method],
                label=FIGURE_METHOD_LABELS[method],
            )
            for method in methods
        ]
        figure.legend(
            handles=method_handles + n_handles,
            loc="outside lower center",
            ncol=4,
            frameon=False,
        )
        figure.suptitle(
            "Negative controls: model misspecification\n"
            "(no procedure failures in any cell)"
        )
        _save_figure(figure, figure_dir, "misspecification_stress")


def _format_number(value: object, digits: int = 3) -> str:
    if pd.isna(value):
        return "--"
    numeric = float(value)
    if np.isposinf(numeric):
        return r"$\infty$"
    if np.isneginf(numeric):
        return r"$-\infty$"
    return f"{numeric:.{digits}f}"


def _format_rate_interval(row: pd.Series, prefix: str) -> str:
    if prefix == "failure_rate":
        lower = "failure_rate_wilson_lower"
        upper = "failure_rate_wilson_upper"
    elif prefix == "conditional_coverage":
        lower = "conditional_coverage_wilson_lower"
        upper = "conditional_coverage_wilson_upper"
    elif prefix == "unconditional_set_coverage":
        lower = "unconditional_coverage_wilson_lower"
        upper = "unconditional_coverage_wilson_upper"
    else:
        raise ValueError(f"unknown rate {prefix}")
    return (
        f"{_format_number(row[prefix])} "
        f"[{_format_number(row[lower])}, {_format_number(row[upper])}]"
    )


def _write_latex_tabular(
    path: Path, headers: Sequence[str], alignments: str, rows: Iterable[Sequence[str]]
) -> None:
    lines = [
        rf"\begin{{tabular}}{{{alignments}}}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
    ]
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_fold_dependence_table(summary: pd.DataFrame, table_dir: Path) -> None:
    """Compare the two anchored-IV dependence corrections at n=1600."""

    estimands = ("direct", "indirect")
    degree_regimes = DISPLAY_DEGREE_ORDER
    intervals = ("joint_row", "fold_dependence_bound")
    data = summary[
        (summary["experiment"] == "confirmatory")
        & (summary["scenario"] == "strong_spectrum")
        & (summary["n"] == 1600)
        & (summary["fit_rank"] == 2)
        & (summary["method"] == "vertex_rotate_iv")
        & summary["estimand"].isin(estimands)
        & summary["degree_regime"].isin(degree_regimes)
        & summary["interval"].isin(intervals)
    ].copy()

    cell_columns = ["estimand", "degree_regime", "interval"]
    cell_counts = data.groupby(cell_columns, dropna=False).size()
    actual_cells = {tuple(cell) for cell in cell_counts.index.tolist()}
    expected_cells = {
        (estimand, degree_regime, interval)
        for estimand in estimands
        for degree_regime in degree_regimes
        for interval in intervals
    }
    duplicate_cells = [
        tuple(cell) for cell, count in cell_counts.items() if int(count) != 1
    ]
    if actual_cells != expected_cells or duplicate_cells:
        missing_cells = sorted(expected_cells - actual_cells)
        unexpected_cells = sorted(actual_cells - expected_cells)
        raise ValueError(
            "fold-dependence table requires exactly one row per prespecified cell; "
            f"missing={missing_cells}, unexpected={unexpected_cells}, "
            f"duplicates={duplicate_cells}"
        )

    data["_estimand_order"] = data["estimand"].map(
        {estimand: index for index, estimand in enumerate(estimands)}
    )
    data["_degree_order"] = data["degree_regime"].map(
        {degree: index for index, degree in enumerate(degree_regimes)}
    )
    data["_interval_order"] = data["interval"].map(
        {interval: index for index, interval in enumerate(intervals)}
    )
    data = data.sort_values(["_estimand_order", "_degree_order", "_interval_order"])
    interval_labels = {
        "joint_row": "Joint-row Wald",
        "fold_dependence_bound": "Fold-dependence bound",
    }
    rows = [
        [
            row["estimand"].title(),
            DEGREE_LABELS[row["degree_regime"]],
            interval_labels[row["interval"]],
            _format_rate_interval(row, "conditional_coverage"),
            _format_rate_interval(row, "failure_rate"),
            _format_number(row["conditional_mean_interval_length"]),
        ]
        for _, row in data.iterrows()
    ]
    _write_latex_tabular(
        table_dir / "fold_dependence_n1600.tex",
        [
            "Estimand",
            "Degree",
            "Interval",
            r"Coverage $\mid$ success",
            "Failure rate",
            r"Mean length $\mid$ success",
        ],
        "lllrrr",
        rows,
    )


def write_oracle_omega_table(summary: pd.DataFrame, table_dir: Path) -> None:
    """Contrast estimated and infeasible true ASE-error covariance at n=1600."""

    experiments = ("confirmatory", "boundary_stress")
    degree_regimes = DISPLAY_DEGREE_ORDER
    method_intervals = {
        "nath_eiv_plugin": "dyad",
        "nath_eiv_oracle_omega": "dyad",
    }
    data = summary[
        summary["experiment"].isin(experiments)
        & (summary["n"] == 1600)
        & (summary["fit_rank"] == 2)
        & (summary["estimand"] == "indirect")
        & summary["degree_regime"].isin(degree_regimes)
        & summary["method"].isin(method_intervals)
    ].copy()
    data = data[
        data.apply(
            lambda row: row["interval"] == method_intervals[row["method"]], axis=1
        )
    ]

    cell_columns = ["experiment", "degree_regime", "method"]
    cell_counts = data.groupby(cell_columns, dropna=False).size()
    actual_cells = {tuple(cell) for cell in cell_counts.index.tolist()}
    expected_cells = {
        (experiment, degree_regime, method)
        for experiment in experiments
        for degree_regime in degree_regimes
        for method in method_intervals
    }
    duplicate_cells = [
        tuple(cell) for cell, count in cell_counts.items() if int(count) != 1
    ]
    if actual_cells != expected_cells or duplicate_cells:
        raise ValueError(
            "oracle-omega table requires exactly one row per prespecified cell; "
            f"missing={sorted(expected_cells - actual_cells)}, "
            f"unexpected={sorted(actual_cells - expected_cells)}, "
            f"duplicates={duplicate_cells}"
        )

    data["_experiment_order"] = data["experiment"].map(
        {experiment: index for index, experiment in enumerate(experiments)}
    )
    data["_degree_order"] = data["degree_regime"].map(
        {degree: index for index, degree in enumerate(degree_regimes)}
    )
    data["_method_order"] = data["method"].map(
        {method: index for index, method in enumerate(method_intervals)}
    )
    data = data.sort_values(["_experiment_order", "_degree_order", "_method_order"])
    setting_labels = {
        "confirmatory": "Well-conditioned",
        "boundary_stress": "Weak spectrum",
    }
    rows = [
        [
            setting_labels[row["experiment"]],
            DEGREE_LABELS[row["degree_regime"]],
            METHOD_LABELS[row["method"]],
            _format_number(row["bias"]),
            _format_number(row["rmse"]),
            _format_rate_interval(row, "conditional_coverage"),
            _format_rate_interval(row, "failure_rate"),
            _format_number(row["conditional_mean_interval_length"]),
        ]
        for _, row in data.iterrows()
    ]
    _write_latex_tabular(
        table_dir / "oracle_omega_ablation_n1600.tex",
        [
            "Graph spectrum",
            "Degree",
            "EIV method (dyad-adjusted interval)",
            r"Bias $\mid$ procedure success",
            r"RMSE $\mid$ procedure success",
            r"Coverage $\mid$ success",
            "Failure rate",
            r"Mean length $\mid$ success",
        ],
        "lllrrrrr",
        rows,
    )


def write_latex_tables(
    summary: pd.DataFrame, primary_summary: pd.DataFrame, table_dir: Path
) -> None:
    """Write compact, manuscript-ready tabular fragments without hidden rounding."""

    confirmatory = primary_summary[
        (primary_summary["experiment"] == "confirmatory")
        & (primary_summary["n"] == 1600)
    ].copy()
    confirmatory["_estimand_order"] = confirmatory["estimand"].map(
        {"direct": 0, "indirect": 1}
    )
    confirmatory["_degree_order"] = confirmatory["degree_regime"].map(
        {degree: index for index, degree in enumerate(DISPLAY_DEGREE_ORDER)}
    )
    confirmatory["_method_order"] = confirmatory["method"].map(
        {method: index for index, method in enumerate(PRIMARY_INTERVALS)}
    )
    confirmatory = confirmatory.sort_values(
        ["_estimand_order", "_degree_order", "_method_order"]
    )
    confirmatory_rows = []
    for _, row in confirmatory.iterrows():
        confirmatory_rows.append(
            [
                row["estimand"].title(),
                DEGREE_LABELS[row["degree_regime"]],
                _registered_method_label(row["method"]),
                _format_number(row["bias"]),
                _format_number(row["rmse"]),
                _format_rate_interval(row, "conditional_coverage"),
                _format_rate_interval(row, "failure_rate"),
                _format_rate_interval(row, "unconditional_set_coverage"),
                _format_number(row["conditional_mean_interval_length"]),
                f"{int(row['successful_replications'])}/{int(row['replications'])}",
            ]
        )
    _write_latex_tabular(
        table_dir / "confirmatory_n1600.tex",
        [
            "Estimand",
            "Degree",
            "Method and registered interval",
            r"Bias $\mid$ procedure success",
            r"RMSE $\mid$ procedure success",
            r"Coverage $\mid$ success",
            "Failure rate",
            r"Set coverage (failure $=\mathbb R$)",
            r"Mean length $\mid$ success",
            "Success",
        ],
        "lllrrrrrrr",
        confirmatory_rows,
    )

    null_data = summary[
        (summary["experiment"] == "null_stress")
        & (summary["method"] == "vertex_rotate_iv")
        & (summary["estimand"] == "indirect")
        & summary["interval"].isin(["joint_row", "bonferroni_ellipsoid"])
    ].copy()
    null_scenarios = [
        "null_treatment_mediator",
        "null_outcome_mediator",
        "double_zero",
        "cancellation_null",
    ]
    null_data["_scenario_order"] = null_data["scenario"].map(
        {scenario: index for index, scenario in enumerate(null_scenarios)}
    )
    null_data["_interval_order"] = null_data["interval"].map(
        {"joint_row": 0, "bonferroni_ellipsoid": 1}
    )
    null_data = null_data.sort_values(["_scenario_order", "n", "_interval_order"])
    interval_labels = {
        "joint_row": "Joint-row Wald",
        "bonferroni_ellipsoid": "Invariant ellipsoid projection",
    }
    null_rows = []
    for _, row in null_data.iterrows():
        null_rows.append(
            [
                SCENARIO_LABELS[row["scenario"]],
                str(int(row["n"])),
                interval_labels[row["interval"]],
                _format_rate_interval(row, "conditional_coverage"),
                _format_rate_interval(row, "failure_rate"),
                _format_rate_interval(row, "unconditional_set_coverage"),
                _format_number(row["conditional_mean_interval_length"]),
                f"{int(row['successful_replications'])}/{int(row['replications'])}",
            ]
        )
    _write_latex_tabular(
        table_dir / "null_inference.tex",
        [
            "Null",
            "$n$",
            "Interval",
            r"Coverage $\mid$ success",
            "Failure rate",
            r"Set coverage (failure $=\mathbb R$)",
            r"Mean length $\mid$ success",
            "Success",
        ],
        "lllrrrrr",
        null_rows,
    )
    write_fold_dependence_table(summary, table_dir)
    write_oracle_omega_table(summary, table_dir)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_arguments() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=project_root / "results")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "results" / "analysis_20260810",
    )
    parser.add_argument("--figure-dir", type=Path, default=project_root / "figures")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    loaded = [load_experiment(args.results_root, spec) for spec in EXPERIMENT_SPECS]
    raw = pd.concat([item[0] for item in loaded], ignore_index=True)
    summary = pd.concat([item[1] for item in loaded], ignore_index=True)
    validate_cross_experiment_seed_reuse(raw)
    primary_raw = select_primary(raw)
    primary_summary = summarize_estimators(primary_raw)
    paired_methods = paired_method_comparisons(primary_raw)
    paired_null = paired_null_intervals(raw)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    table_dir = args.output_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    args.figure_dir.mkdir(parents=True, exist_ok=True)

    summary.to_csv(
        args.output_dir / "all_metrics.csv", index=False, float_format="%.10g"
    )
    summary[summary["experiment"] == "confirmatory"].to_csv(
        args.output_dir / "confirmatory_metrics.csv", index=False, float_format="%.10g"
    )
    summary[summary["experiment"] == "null_stress"].to_csv(
        args.output_dir / "null_metrics.csv", index=False, float_format="%.10g"
    )
    summary[summary["experiment"].str.endswith("stress")].to_csv(
        args.output_dir / "stress_metrics.csv", index=False, float_format="%.10g"
    )
    primary_summary.to_csv(
        args.output_dir / "primary_metrics.csv", index=False, float_format="%.10g"
    )
    paired_methods.to_csv(
        args.output_dir / "paired_method_comparisons.csv",
        index=False,
        float_format="%.10g",
    )
    paired_null.to_csv(
        args.output_dir / "paired_null_interval_comparisons.csv",
        index=False,
        float_format="%.10g",
    )
    write_latex_tables(summary, primary_summary, table_dir)

    make_confirmatory_figures(primary_summary, args.figure_dir)
    make_null_figure(summary, args.figure_dir)
    make_boundary_figure(primary_summary, args.figure_dir)
    make_relevance_figure(primary_raw, args.figure_dir)
    make_rank_figure(primary_summary, args.figure_dir)
    make_misspecification_figure(primary_summary, args.figure_dir)

    manifest = {
        "design_manifest": "configs/design_manifest.md",
        "design_manifest_sha256": _sha256(
            Path(__file__).resolve().parents[1] / "configs" / "design_manifest.md"
        ),
        "analysis_script_sha256": _sha256(Path(__file__).resolve()),
        "source_sha256": {
            relative_path: _sha256(Path(__file__).resolve().parents[1] / relative_path)
            for relative_path in sorted(REQUIRED_PROVENANCE_PATHS)
        },
        "recorded_source_snapshot_sha256": {
            recorded_path: _sha256(
                Path(__file__).resolve().parents[1] / snapshot_path
            )
            for recorded_path, snapshot_path in sorted(
                RECORDED_SOURCE_SNAPSHOT_PATHS.items()
            )
        },
        "input_sha256": {
            spec.name: {
                filename: _sha256(args.results_root / spec.directory / filename)
                for filename in ("raw.csv", "summary.csv", "metadata.json")
            }
            for spec in EXPERIMENT_SPECS
        },
        "validated_task_counts": {
            spec.name: spec.expected_tasks for spec in EXPERIMENT_SPECS
        },
        "validated_raw_row_counts": {
            spec.name: len(loaded[index][0])
            for index, spec in enumerate(EXPERIMENT_SPECS)
        },
        "primary_intervals": PRIMARY_INTERVALS,
        "software_versions": {
            "python": sys.version,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "matplotlib": plt.matplotlib.__version__,
        },
        "metric_conventions": METRIC_CONVENTIONS,
    }
    (args.output_dir / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Validated {sum(spec.expected_tasks for spec in EXPERIMENT_SPECS)} tasks; "
        f"wrote metrics to {args.output_dir} and figures to {args.figure_dir}"
    )


if __name__ == "__main__":
    main()
