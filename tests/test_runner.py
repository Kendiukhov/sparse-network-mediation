"""Tests for reviewer-facing Monte Carlo summaries."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.run_simulation import (
    _asymmetric_rate_errors,
    full_graph_embeddings,
    prepare_output_directory,
    select_diagnostic_rows,
    source_file_hashes,
    summarize,
)


def test_rate_error_bars_clip_only_floating_point_endpoint_noise() -> None:
    errors = _asymmetric_rate_errors(
        center=np.array([1.0, 0.0]),
        lower=np.array([0.9, np.nextafter(0.0, 1.0)]),
        upper=np.array([np.nextafter(1.0, 0.0), 0.1]),
    )
    assert np.allclose(errors, np.array([[0.1, 0.0], [0.0, 0.1]]))

    with pytest.raises(ValueError, match="do not enclose"):
        _asymmetric_rate_errors(
            center=np.array([0.5]),
            lower=np.array([0.6]),
            upper=np.array([0.9]),
        )


def test_output_directory_guard_prevents_silent_overwrite(tmp_path: Path) -> None:
    output_directory = tmp_path / "production"
    prepare_output_directory(output_directory)
    assert output_directory.is_dir()

    (output_directory / "raw.csv").write_text("frozen\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        prepare_output_directory(output_directory)


def test_source_hash_manifest_binds_the_production_implementation() -> None:
    project_root = Path(__file__).resolve().parents[1]
    hashes = source_file_hashes(project_root)
    assert {
        "pyproject.toml",
        "configs/design_manifest.md",
        "src/sparsemed/__init__.py",
        "src/sparsemed/core.py",
        "scripts/run_simulation.py",
        "scripts/analyze_results.py",
        "scripts/run_confirmatory.sh",
    }.issubset(hashes)
    assert all(len(digest) == 64 for digest in hashes.values())


def test_over_rank_failure_does_not_invalidate_lower_rank_embedding() -> None:
    # This deterministic symmetric spectrum has one positive eigenvalue.  Rank two
    # must fail without poisoning the admissible rank-one result.
    symmetric_matrix = np.diag([3.0, -1.0, -2.0, -3.0, -4.0, -5.0])
    embeddings = full_graph_embeddings(symmetric_matrix, (1, 2))
    assert embeddings[1] is not None
    assert embeddings[1].shape == (6, 1)
    assert embeddings[2] is None


def test_diagnostic_rows_use_one_registered_interval_per_method() -> None:
    rows = pd.DataFrame(
        [
            {
                "method": "vertex_rotate_iv",
                "interval": "bonferroni_ellipsoid",
                "estimate": np.nan,
            },
            {
                "method": "vertex_rotate_iv",
                "interval": "joint_row",
                "estimate": 0.24,
            },
            {
                "method": "nath_eiv_oracle_omega",
                "interval": "hc",
                "estimate": 0.22,
            },
            {
                "method": "nath_eiv_oracle_omega",
                "interval": "dyad",
                "estimate": 0.22,
            },
        ]
    )

    selected = select_diagnostic_rows(rows)
    assert list(zip(selected["method"], selected["interval"])) == [
        ("vertex_rotate_iv", "joint_row"),
        ("nath_eiv_oracle_omega", "dyad"),
    ]


def test_summary_separates_unconditional_sets_from_success_coverage() -> None:
    rows = []
    for replication, failed, covered in (
        (0, False, True),
        (1, False, False),
        (2, True, True),
        (3, True, True),
    ):
        estimate = np.nan if failed else 0.1 * (replication + 1)
        error = np.nan if failed else estimate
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
                "estimate": estimate,
                "truth": 0.0,
                "error": error,
                "squared_error": np.nan if failed else error**2,
                "se": np.nan if failed else 0.5,
                "covered": covered,
                "interval_length": np.inf if failed else 2.0,
                "variance_invalid": 0.0,
                "realized_degree": 20.0,
                "spectral_rmse": 0.2,
                "omega_relative_error": np.nan,
                "condition_number": np.inf if failed else 2.0,
                "raw_min_eigenvalue": 0.1,
                "minimum_anchor_eigenvalue": 3.0,
                "minimum_anchor_signal_ratio": 0.4,
                "total_identity_error": np.nan if failed else 1e-15,
                "task_seconds": 1.0,
                "failed": failed,
                "failure_reason": "weak_proxy" if failed else "",
            }
        )

    summary = summarize(pd.DataFrame(rows)).iloc[0]
    assert summary["replications"] == 4
    assert summary["successful_replications"] == 2
    assert np.isclose(summary["unconditional_set_coverage"], 0.75)
    assert np.isclose(summary["conditional_coverage"], 0.50)
    assert np.isinf(summary["unconditional_mean_set_length"])
    assert np.isclose(summary["conditional_mean_interval_length"], 2.0)
    assert np.isclose(summary["failure_rate"], 0.50)
    assert summary["failure_reasons"] == "weak_proxy"
    assert (
        summary["conditional_coverage_wilson_lower"]
        < summary["conditional_coverage"]
        < summary["conditional_coverage_wilson_upper"]
    )
    assert (
        summary["failure_rate_wilson_lower"]
        < summary["failure_rate"]
        < summary["failure_rate_wilson_upper"]
    )
