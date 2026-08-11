"""Tests for strict production-result analysis and paired comparisons."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import scripts.analyze_results as analysis
from scripts.analyze_results import (
    ExperimentSpec,
    _asymmetric_errors,
    _expected_output_keys,
    _method_legend_handles,
    _realized_degree_tick_labels,
    expected_task_seed,
    paired_method_comparisons,
    paired_null_intervals,
    select_primary,
    summarize_estimators,
    validate_cross_experiment_seed_reuse,
    validate_raw,
    validate_task_seeds,
    wilson_interval,
    write_fold_dependence_table,
    write_oracle_omega_table,
)


def test_wilson_interval_handles_boundaries_and_zero_trials() -> None:
    zero_lower, zero_upper = wilson_interval(0, 10)
    full_lower, full_upper = wilson_interval(10, 10)
    assert np.isclose(zero_lower, 0.0, atol=1e-15)
    assert np.isclose(zero_upper, 0.2775327998628892)
    assert np.isclose(full_lower, 0.7224672001371107)
    assert full_upper == 1.0
    assert all(np.isnan(value) for value in wilson_interval(0, 0))
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_publication_error_bars_clip_only_floating_point_endpoint_noise() -> None:
    frame = pd.DataFrame(
        {
            "rate": [1.0, 0.0],
            "lower": [0.9, np.nextafter(0.0, 1.0)],
            "upper": [np.nextafter(1.0, 0.0), 0.1],
        }
    )
    errors = _asymmetric_errors(frame, "rate", "lower", "upper")
    assert np.allclose(errors, np.array([[0.1, 0.0], [0.0, 0.1]]))

    frame.loc[0, "lower"] = 1.01
    with pytest.raises(ValueError, match="do not enclose"):
        _asymmetric_errors(frame, "rate", "lower", "upper")


def test_realized_degree_tick_labels_report_n_and_agreed_cell_mean() -> None:
    frame = pd.DataFrame(
        {
            "n": [400, 400, 800, 800],
            "mean_realized_degree": [18.24, 18.24, 27.94, 27.94],
        }
    )

    assert _realized_degree_tick_labels(frame, (400, 800)) == [
        "n=400\nmean=18.2",
        "n=800\nmean=27.9",
    ]


def test_realized_degree_tick_labels_reject_disagreeing_method_summaries() -> None:
    frame = pd.DataFrame({"n": [400, 400], "mean_realized_degree": [18.2, 18.3]})

    with pytest.raises(ValueError, match="disagrees across plotted series"):
        _realized_degree_tick_labels(frame, (400,))


def _publication_plot_summary() -> pd.DataFrame:
    rows = []

    def append_row(
        experiment: str,
        scenario: str,
        n_value: int,
        degree_regime: str,
        fit_rank: int,
        method: str,
    ) -> None:
        rows.append(
            {
                "experiment": experiment,
                "scenario": scenario,
                "n": n_value,
                "degree_regime": degree_regime,
                "fit_rank": fit_rank,
                "method": method,
                "interval": analysis.PRIMARY_INTERVALS[method],
                "estimand": "indirect",
                "bias": 0.01,
                "bias_mcse": 0.002,
                "rmse": 0.10,
                "rmse_mcse": 0.003,
                "conditional_coverage": 0.95,
                "conditional_coverage_wilson_lower": 0.91,
                "conditional_coverage_wilson_upper": 0.98,
                "failure_rate": 0.02,
                "failure_rate_wilson_lower": 0.01,
                "failure_rate_wilson_upper": 0.05,
                "replications": 300,
                "successful_replications": 300,
                "mean_realized_degree": float(n_value) / 20.0,
                "mean_minimum_anchor_signal_ratio": 0.4,
                "q10_minimum_moment": 0.1,
            }
        )

    primary_methods = tuple(analysis.PRIMARY_INTERVALS)
    for degree_regime in ("2log", "sqrt", "log2"):
        for n_value in (400, 800, 1600):
            for method in primary_methods:
                append_row(
                    "confirmatory",
                    "strong_spectrum",
                    n_value,
                    degree_regime,
                    2,
                    method,
                )
            for method in primary_methods:
                append_row(
                    "boundary_stress",
                    "main",
                    n_value,
                    degree_regime,
                    2,
                    method,
                )
    for fit_rank in (1, 2, 3):
        for n_value in (800, 1600):
            for method in ("naive_ase", "nath_eiv_plugin", "vertex_rotate_iv"):
                append_row(
                    "rank_stress",
                    "strong_spectrum",
                    n_value,
                    "log2",
                    fit_rank,
                    method,
                )
    for scenario in ("nonlinear_outcome", "omitted_confounder"):
        for n_value in (800, 1600):
            for method in primary_methods:
                append_row(
                    "misspec_stress",
                    scenario,
                    n_value,
                    "log2",
                    2,
                    method,
                )
    return pd.DataFrame(rows)


def test_publication_figures_disclose_success_conditioning_intervals_and_order(
    monkeypatch, tmp_path
) -> None:
    captured = {}

    def capture_figure(figure, _figure_dir, stem: str) -> None:
        captured[stem] = figure

    monkeypatch.setattr(analysis, "_save_figure", capture_figure)
    summary = _publication_plot_summary()
    analysis.make_confirmatory_figures(summary, tmp_path)
    analysis.make_boundary_figure(summary, tmp_path)
    analysis.make_rank_figure(summary, tmp_path)
    analysis.make_misspecification_figure(summary, tmp_path)

    for stem in (
        "confirmatory_accuracy",
        "weak_spectrum_stress",
        "rank_stress",
        "misspecification_stress",
    ):
        point_labels = [
            axis.get_ylabel()
            for axis in captured[stem].axes
            if "bias" in axis.get_ylabel().lower()
            or "rmse" in axis.get_ylabel().lower()
        ]
        assert point_labels
        assert all("successful" in label.lower() for label in point_labels)

    expected_degree_titles = [
        analysis.DEGREE_LABELS[degree] for degree in ("2log", "sqrt", "log2")
    ]
    assert [
        axis.get_title() for axis in captured["confirmatory_accuracy"].axes[:3]
    ] == expected_degree_titles
    assert [
        axis.get_title() for axis in captured["weak_spectrum_stress"].axes[:3]
    ] == expected_degree_titles

    expected_methods_by_stem = {
        "confirmatory_inference": tuple(analysis.PRIMARY_INTERVALS),
        "weak_spectrum_stress": tuple(analysis.PRIMARY_INTERVALS),
        "rank_stress": ("naive_ase", "nath_eiv_plugin", "vertex_rotate_iv"),
        "misspecification_stress": tuple(analysis.PRIMARY_INTERVALS),
    }
    for stem, expected_methods in expected_methods_by_stem.items():
        legend_text = " ".join(
            text.get_text()
            for legend in captured[stem].legends
            for text in legend.get_texts()
        )
        for method in expected_methods:
            assert analysis.FIGURE_METHOD_LABELS[method] in legend_text

    boundary_bias_axis = captured["weak_spectrum_stress"].axes[0]
    plotted_method_colors = {
        line.get_color()
        for line in boundary_bias_axis.lines
        if len(line.get_xdata()) == 3
    }
    assert plotted_method_colors == {
        analysis.METHOD_COLORS[method] for method in analysis.PRIMARY_INTERVALS
    }
    rank_title = captured["rank_stress"]._suptitle.get_text()
    assert "rank-2 points reuse confirmatory draws" in rank_title
    for figure in captured.values():
        analysis.plt.close(figure)


def test_seed_validation_allows_only_registered_rank_reuse() -> None:
    shared_seed = expected_task_seed(20260810, 800, "log2", "strong_spectrum", 0)
    distinct_seed = expected_task_seed(
        20260810, 800, "log2", "null_treatment_mediator", 0
    )
    tasks = pd.DataFrame(
        [
            {
                "experiment": "confirmatory",
                "scenario": "strong_spectrum",
                "n": 800,
                "degree_regime": "log2",
                "replication": 0,
                "seed": shared_seed,
            },
            {
                "experiment": "rank_stress",
                "scenario": "strong_spectrum",
                "n": 800,
                "degree_regime": "log2",
                "replication": 0,
                "seed": shared_seed,
            },
            {
                "experiment": "null_stress",
                "scenario": "null_treatment_mediator",
                "n": 800,
                "degree_regime": "log2",
                "replication": 0,
                "seed": distinct_seed,
            },
        ]
    )
    validate_cross_experiment_seed_reuse(tasks)

    tasks.loc[tasks["experiment"] == "null_stress", "seed"] = shared_seed
    with pytest.raises(ValueError, match="unintended task-seed collision"):
        validate_cross_experiment_seed_reuse(tasks)


def test_each_experiment_seed_is_recomputed_from_its_task_tuple() -> None:
    spec = ExperimentSpec(
        name="seed_test",
        directory="unused",
        scenarios=("main",),
        n_values=(40,),
        degree_regimes=("log2",),
        fit_ranks=(2,),
        repetitions=2,
    )
    tasks = pd.DataFrame(
        [
            {
                "scenario": "main",
                "n": 40,
                "degree_regime": "log2",
                "replication": replication,
                "seed": expected_task_seed(20260810, 40, "log2", "main", replication),
            }
            for replication in range(2)
        ]
    )
    validate_task_seeds(tasks, spec)
    tasks.loc[0, "seed"] += 1
    with pytest.raises(ValueError, match="task seed mismatch"):
        validate_task_seeds(tasks, spec)


def test_summary_keeps_failures_out_of_conditional_metrics() -> None:
    rows = []
    for replication, failed, covered, estimate in (
        (0, False, True, 0.1),
        (1, False, False, 0.3),
        (2, True, True, np.nan),
        (3, True, True, np.nan),
    ):
        rows.append(
            {
                "scenario": "main",
                "n": 400,
                "degree_regime": "log2",
                "fit_rank": 2,
                "method": "vertex_rotate_iv",
                "interval": "joint_row",
                "estimand": "indirect",
                "replication": replication,
                "failed": failed,
                "covered": covered,
                "truth": 0.0,
                "estimate": estimate,
                "error": estimate,
                "interval_length": np.inf if failed else 2.0,
                "realized_degree": 20.0,
                    "spectral_rmse": 0.2,
                    "condition_number": np.inf if failed else 2.0,
                    "raw_min_eigenvalue": 0.1 if failed else 0.3,
                    "minimum_anchor_signal_ratio": 0.3,
                "total_identity_error": np.nan if failed else 1e-15,
                "variance_invalid": 0.0,
                "failure_reason": "weak_proxy" if failed else "",
            }
        )

    summary = summarize_estimators(pd.DataFrame(rows)).iloc[0]
    assert summary["replications"] == 4
    assert summary["successful_replications"] == 2
    assert np.isclose(summary["bias"], 0.2)
    assert np.isclose(summary["rmse"], np.sqrt(0.05))
    assert np.isclose(summary["conditional_coverage"], 0.5)
    assert np.isclose(summary["failure_rate"], 0.5)
    assert np.isclose(summary["variance_invalid_rate"], 0.0)
    assert np.isclose(summary["unconditional_set_coverage"], 0.75)
    assert np.isclose(summary["conditional_mean_interval_length"], 2.0)
    assert np.isinf(summary["unconditional_mean_set_length"])


def test_summary_never_pools_separate_experiments() -> None:
    rows = []
    for experiment, estimate in (("confirmatory", 0.1), ("rank_stress", 0.4)):
        rows.append(
            {
                "experiment": experiment,
                "scenario": "strong_spectrum",
                "n": 800,
                "degree_regime": "log2",
                "fit_rank": 2,
                "method": "vertex_rotate_iv",
                "interval": "joint_row",
                "estimand": "indirect",
                "replication": 0,
                "failed": False,
                "covered": True,
                "truth": 0.0,
                "estimate": estimate,
                "error": estimate,
                "interval_length": 1.0,
                "realized_degree": 30.0,
                    "spectral_rmse": 0.1,
                    "condition_number": 2.0,
                    "raw_min_eigenvalue": 0.3,
                    "minimum_anchor_signal_ratio": 0.4,
                "total_identity_error": 0.0,
                "variance_invalid": 0.0,
                "failure_reason": "",
            }
        )
    summary = summarize_estimators(pd.DataFrame(rows))
    assert list(summary["experiment"]) == ["confirmatory", "rank_stress"]
    assert list(summary["mean_estimate"]) == [0.1, 0.4]


def _valid_raw(spec: ExperimentSpec) -> pd.DataFrame:
    rows = []
    for replication in range(spec.repetitions):
        for fit_rank, method, interval, estimand in _expected_output_keys(
            spec.fit_ranks
        ):
            rows.append(
                {
                    "n": spec.n_values[0],
                    "degree_regime": spec.degree_regimes[0],
                    "scenario": spec.scenarios[0],
                    "replication": replication,
                    "seed": 100 + replication,
                    "target_degree": 20.0,
                    "expected_degree": 19.5,
                    "realized_degree": 20.0,
                    "sparsity": 0.5,
                    "fit_rank": fit_rank,
                    "analysis_nodes": 40,
                    "spectral_rmse": 0.1,
                    "omega_relative_error": np.nan,
                    "method": method,
                    "interval": interval,
                    "estimand": estimand,
                    "estimate": 0.0,
                    "truth": 0.0,
                    "error": 0.0,
                    "squared_error": 0.0,
                    "se": np.nan if interval == "bonferroni_ellipsoid" else 0.5,
                    "ci_lower": -1.0,
                    "ci_upper": 1.0,
                    "covered": True,
                    "interval_length": 2.0,
                    "failed": False,
                    "failure_reason": "",
                    "condition_number": 2.0,
                    "raw_min_eigenvalue": 0.3,
                    "raw_max_eigenvalue": 1.0,
                    "row_variance": 0.2,
                    "independent_edge_variance": np.nan,
                    "dyad_edge_variance": np.nan,
                    "variance_invalid": 0.0,
                    "task_seconds": 0.1,
                    "minimum_anchor_eigenvalue": 4.0,
                    "minimum_anchor_signal_ratio": 0.5,
                    "total_identity_error": 0.0,
                }
            )
    return pd.DataFrame(rows)


def test_raw_validator_enforces_grid_and_fail_closed_contract() -> None:
    spec = ExperimentSpec(
        name="test",
        directory="unused",
        scenarios=("main",),
        n_values=(40,),
        degree_regimes=("log2",),
        fit_ranks=(2,),
        repetitions=2,
    )
    raw = _valid_raw(spec)
    validated = validate_raw(raw, spec)
    assert len(validated) == 40

    malformed_failure = raw.copy()
    malformed_failure.loc[0, "failed"] = True
    malformed_failure.loc[0, "failure_reason"] = "weak_proxy"
    with pytest.raises(ValueError, match="full line"):
        validate_raw(malformed_failure, spec)

    with pytest.raises(ValueError, match="expected 40 raw rows"):
        validate_raw(raw.iloc[:-1], spec)


def test_primary_selection_uses_prespecified_intervals() -> None:
    rows = []
    intervals = {
        "oracle_positions": ("hc",),
        "oracle_positions_matched_folds": ("combined_row_hc",),
        "naive_ase": ("hc", "dyad"),
        "nath_eiv_plugin": ("hc", "dyad"),
        "vertex_rotate_iv": (
            "joint_row",
            "fold_dependence_bound",
            "bonferroni_ellipsoid",
        ),
    }
    for method, method_intervals in intervals.items():
        for interval in method_intervals:
            rows.append(
                {
                    "experiment": "confirmatory",
                    "scenario": "strong_spectrum",
                    "n": 400,
                    "degree_regime": "log2",
                    "replication": 0,
                    "seed": 1,
                    "fit_rank": 2,
                    "method": method,
                    "interval": interval,
                    "estimand": "indirect",
                }
            )
    selected = select_primary(pd.DataFrame(rows))
    assert set(zip(selected["method"], selected["interval"])) == {
        ("oracle_positions", "hc"),
        ("oracle_positions_matched_folds", "combined_row_hc"),
        ("naive_ase", "dyad"),
        ("nath_eiv_plugin", "dyad"),
        ("vertex_rotate_iv", "joint_row"),
    }


def test_expected_signature_prespecifies_matched_and_oracle_covariance_ablations() -> (
    None
):
    ordinary = _expected_output_keys((2,))
    oracle_covariance = _expected_output_keys((2,), include_oracle_omega=True)

    assert (
        2,
        "oracle_positions_matched_folds",
        "combined_row_hc",
        "direct",
    ) in ordinary
    assert (
        2,
        "oracle_positions_matched_folds",
        "combined_row_hc",
        "indirect",
    ) in ordinary
    assert not any(key[1] == "oracle_positions_target_split" for key in ordinary)
    assert (2, "vertex_rotate_iv", "bonferroni_ellipsoid", "indirect") in ordinary
    assert (2, "nath_eiv_oracle_omega", "hc", "direct") in oracle_covariance
    assert (2, "nath_eiv_oracle_omega", "hc", "indirect") in oracle_covariance
    assert (2, "nath_eiv_oracle_omega", "dyad", "direct") in oracle_covariance
    assert (2, "nath_eiv_oracle_omega", "dyad", "indirect") in oracle_covariance
    assert len(oracle_covariance) == len(ordinary) + 4


def test_paired_comparison_uses_only_common_successful_draws() -> None:
    rows = []
    for replication, reference_error, comparator_error, reference_failed in (
        (0, 0.1, 0.2, False),
        (1, 0.4, 0.3, False),
        (2, np.nan, 0.1, True),
    ):
        for method, error, failed in (
            ("vertex_rotate_iv", reference_error, reference_failed),
            ("naive_ase", comparator_error, False),
        ):
            rows.append(
                {
                    "experiment": "confirmatory",
                    "scenario": "strong_spectrum",
                    "n": 400,
                    "degree_regime": "log2",
                    "fit_rank": 2,
                    "estimand": "indirect",
                    "replication": replication,
                    "seed": 10 + replication,
                    "method": method,
                    "failed": failed,
                    "error": error,
                    "truth": 0.0,
                    "covered": not (replication == 1 and method == "naive_ase"),
                }
            )
    comparison = paired_method_comparisons(pd.DataFrame(rows)).iloc[0]
    assert comparison["paired_replications"] == 3
    assert comparison["common_success_replications"] == 2
    assert np.isclose(
        comparison["common_success_mean_absolute_error_difference"], 0.0
    )
    assert np.isclose(
        comparison["common_success_reference_lower_absolute_error_rate"], 0.5
    )
    assert np.isclose(comparison["failure_rate_difference"], 1.0 / 3.0)
    assert "common_success_reference_minus_comparator_coverage" in comparison.index
    assert "conditional_coverage_difference" not in comparison.index


def test_paired_null_metrics_name_common_success_and_report_both_discordances() -> None:
    rows = []
    outcomes = (
        # wald covered, projection covered, wald failed, projection failed
        (False, True, False, False),
        (False, True, False, False),
        (True, False, False, False),
        (True, True, False, False),
        (True, True, True, False),
        (True, True, False, True),
    )
    for replication, (
        wald_covered,
        projection_covered,
        wald_failed,
        projection_failed,
    ) in enumerate(outcomes):
        for interval, covered, failed, length in (
            ("joint_row", wald_covered, wald_failed, 1.0),
            (
                "bonferroni_ellipsoid",
                projection_covered,
                projection_failed,
                1.5,
            ),
        ):
            rows.append(
                {
                    "experiment": "null_stress",
                    "scenario": "double_zero",
                    "n": 800,
                    "degree_regime": "log2",
                    "fit_rank": 2,
                    "estimand": "indirect",
                    "replication": replication,
                    "seed": 100 + replication,
                    "method": "vertex_rotate_iv",
                    "interval": interval,
                    "truth": 0.0,
                    "failed": failed,
                    "covered": covered,
                    "interval_length": np.inf if failed else length,
                }
            )

    comparison = paired_null_intervals(pd.DataFrame(rows)).iloc[0]
    assert comparison["paired_replications"] == 6
    assert comparison["common_success_replications"] == 4
    assert np.isclose(comparison["common_success_projection_minus_wald_coverage"], 0.25)
    assert np.isclose(
        comparison["common_success_projection_minus_wald_mean_interval_length"],
        0.5,
    )
    for direction, count in (
        ("projection_covers_wald_misses", 2),
        ("wald_covers_projection_misses", 1),
    ):
        prefix = f"common_success_{direction}"
        expected_lower, expected_upper = wilson_interval(count, 4)
        assert comparison[f"{prefix}_count"] == count
        assert np.isclose(comparison[f"{prefix}_rate"], count / 4)
        assert np.isclose(comparison[f"{prefix}_wilson_lower"], expected_lower)
        assert np.isclose(comparison[f"{prefix}_wilson_upper"], expected_upper)
    assert np.isclose(
        comparison["common_success_projection_minus_wald_coverage"],
        (
            comparison["common_success_projection_covers_wald_misses_count"]
            - comparison["common_success_wald_covers_projection_misses_count"]
        )
        / comparison["common_success_replications"],
    )
    assert "projection_minus_wald_coverage" not in comparison.index
    assert "projection_minus_wald_mean_length" not in comparison.index


def _fold_dependence_summary() -> pd.DataFrame:
    rows = []
    for estimand in ("direct", "indirect"):
        for degree_regime in ("2log", "log2", "sqrt"):
            for interval in ("joint_row", "fold_dependence_bound"):
                conservative = interval == "fold_dependence_bound"
                rows.append(
                    {
                        "experiment": "confirmatory",
                        "scenario": "strong_spectrum",
                        "n": 1600,
                        "fit_rank": 2,
                        "method": "vertex_rotate_iv",
                        "estimand": estimand,
                        "degree_regime": degree_regime,
                        "interval": interval,
                        "conditional_coverage": 0.97 if conservative else 0.95,
                        "conditional_coverage_wilson_lower": (
                            0.93 if conservative else 0.90
                        ),
                        "conditional_coverage_wilson_upper": (
                            0.99 if conservative else 0.98
                        ),
                        "failure_rate": 0.05,
                        "failure_rate_wilson_lower": 0.03,
                        "failure_rate_wilson_upper": 0.08,
                        "conditional_mean_interval_length": (
                            0.62 if conservative else 0.50
                        ),
                    }
                )
    return pd.DataFrame(rows)


def test_fold_dependence_table_writes_all_prespecified_comparisons(tmp_path) -> None:
    write_fold_dependence_table(_fold_dependence_summary(), tmp_path)

    table = (tmp_path / "fold_dependence_n1600.tex").read_text(encoding="utf-8")
    assert table.count("Joint-row Wald") == 6
    assert table.count("Fold-dependence bound") == 6
    assert table.count("Direct") == 6
    assert table.count("Indirect") == 6
    assert "0.950 [0.900, 0.980]" in table
    assert "0.050 [0.030, 0.080]" in table
    assert "0.500" in table
    assert (
        table.index(analysis.DEGREE_LABELS["2log"])
        < table.index(analysis.DEGREE_LABELS["sqrt"])
        < table.index(analysis.DEGREE_LABELS["log2"])
    )
    data_rows = [line for line in table.splitlines() if line.endswith(r" \\")][1:]
    assert len(data_rows) == 12


def test_fold_dependence_table_rejects_missing_prespecified_cell(tmp_path) -> None:
    incomplete = _fold_dependence_summary().iloc[:-1]

    with pytest.raises(ValueError, match="requires exactly one row"):
        write_fold_dependence_table(incomplete, tmp_path)
    assert not (tmp_path / "fold_dependence_n1600.tex").exists()


def test_oracle_omega_table_writes_both_prespecified_graph_spectra(tmp_path) -> None:
    rows = []
    for experiment in ("confirmatory", "boundary_stress"):
        for degree_regime in ("2log", "log2", "sqrt"):
            for method, interval in (
                ("nath_eiv_plugin", "dyad"),
                ("nath_eiv_oracle_omega", "dyad"),
            ):
                rows.append(
                    {
                        "experiment": experiment,
                        "n": 1600,
                        "fit_rank": 2,
                        "estimand": "indirect",
                        "degree_regime": degree_regime,
                        "method": method,
                        "interval": interval,
                        "bias": 0.01,
                        "rmse": 0.10,
                        "conditional_coverage": 0.95,
                        "conditional_coverage_wilson_lower": 0.91,
                        "conditional_coverage_wilson_upper": 0.98,
                        "failure_rate": 0.02,
                        "failure_rate_wilson_lower": 0.01,
                        "failure_rate_wilson_upper": 0.05,
                        "conditional_mean_interval_length": 0.40,
                    }
                )

    write_oracle_omega_table(pd.DataFrame(rows), tmp_path)
    table = (tmp_path / "oracle_omega_ablation_n1600.tex").read_text(encoding="utf-8")
    assert table.count("Analytic EIV ASE") == 6
    assert table.count("Infeasible oracle-covariance EIV") == 6
    assert table.count("Well-conditioned") == 6
    assert table.count("Weak spectrum") == 6
    assert r"Bias $\mid$ procedure success" in table
    assert r"RMSE $\mid$ procedure success" in table
    assert "EIV method (dyad-adjusted interval)" in table
    assert (
        table.index(analysis.DEGREE_LABELS["2log"])
        < table.index(analysis.DEGREE_LABELS["sqrt"])
        < table.index(analysis.DEGREE_LABELS["log2"])
    )


def test_confirmatory_table_discloses_conditioning_registered_intervals_and_order(
    monkeypatch, tmp_path
) -> None:
    primary_rows = []
    for estimand in ("direct", "indirect"):
        for degree_regime in ("log2", "2log", "sqrt"):
            for method, interval in analysis.PRIMARY_INTERVALS.items():
                primary_rows.append(
                    {
                        "experiment": "confirmatory",
                        "scenario": "strong_spectrum",
                        "n": 1600,
                        "degree_regime": degree_regime,
                        "fit_rank": 2,
                        "method": method,
                        "interval": interval,
                        "estimand": estimand,
                        "bias": 0.01,
                        "rmse": 0.10,
                        "conditional_coverage": 0.95,
                        "conditional_coverage_wilson_lower": 0.91,
                        "conditional_coverage_wilson_upper": 0.98,
                        "failure_rate": 0.02,
                        "failure_rate_wilson_lower": 0.01,
                        "failure_rate_wilson_upper": 0.05,
                        "unconditional_set_coverage": 0.96,
                        "unconditional_coverage_wilson_lower": 0.92,
                        "unconditional_coverage_wilson_upper": 0.98,
                        "conditional_mean_interval_length": 0.40,
                        "successful_replications": 294,
                        "replications": 300,
                    }
                )
    empty_summary = pd.DataFrame(
        columns=(
            "experiment",
            "scenario",
            "n",
            "method",
            "interval",
            "estimand",
        )
    )
    monkeypatch.setattr(analysis, "write_fold_dependence_table", lambda *_: None)
    monkeypatch.setattr(analysis, "write_oracle_omega_table", lambda *_: None)

    analysis.write_latex_tables(empty_summary, pd.DataFrame(primary_rows), tmp_path)
    table = (tmp_path / "confirmatory_n1600.tex").read_text(encoding="utf-8")
    assert r"Bias $\mid$ procedure success" in table
    assert r"RMSE $\mid$ procedure success" in table
    assert "Method and registered interval" in table
    for interval_label in (
        "row-HC interval",
        "combined row-HC interval",
        "dyad-adjusted interval",
        "joint-row Wald interval",
    ):
        assert interval_label in table
    assert (
        table.index(analysis.DEGREE_LABELS["2log"])
        < table.index(analysis.DEGREE_LABELS["sqrt"])
        < table.index(analysis.DEGREE_LABELS["log2"])
    )


def test_analysis_manifest_documents_common_success_semantics() -> None:
    convention = analysis.METRIC_CONVENTIONS["paired_common_success"]
    assert "both compared procedures succeed" in convention
    assert "common_success_replications" in convention


def test_postproduction_source_snapshots_match_recorded_metadata() -> None:
    project_root = Path(__file__).resolve().parents[1]
    metadata = json.loads(
        (project_root / "results/confirmatory_20260810/metadata.json").read_text(
            encoding="utf-8"
        )
    )
    snapshots = {
        "src/sparsemed/core.py": "references/provenance/core_generation.py",
        "scripts/analyze_results.py": (
            "references/provenance/analyze_results_generation.py"
        ),
    }

    for recorded_path, snapshot_path in snapshots.items():
        snapshot_hash = hashlib.sha256(
            (project_root / snapshot_path).read_bytes()
        ).hexdigest()
        current_hash = hashlib.sha256(
            (project_root / recorded_path).read_bytes()
        ).hexdigest()
        assert snapshot_hash == metadata["source_sha256"][recorded_path]
        assert current_hash != snapshot_hash

    reporting_analyzer_hash = hashlib.sha256(
        (
            project_root
            / "references/provenance/analyze_results_reporting.py"
        ).read_bytes()
    ).hexdigest()
    assert reporting_analyzer_hash == (
        "702ae0986a42fb7332890bddd2d2bf74af997b4caae60cc18af089fcd5d6e3c3"
    )

    analysis_manifest = json.loads(
        (
            project_root / "results/analysis_20260810/analysis_manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert analysis_manifest["analysis_script_sha256"] == hashlib.sha256(
        (project_root / "scripts/analyze_results.py").read_bytes()
    ).hexdigest()
