"""Offline unit tests for the MISSION.md evaluation pipeline and metric aggregation."""

from __future__ import annotations

import csv
import json
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from nanotabpfn.evaluate import (
    SplitEvalRecord,
    aggregate_results,
    compute_metrics,
    make_context_query_split,
    save_evaluation_outputs,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_stratified_split_and_256_cap() -> None:
    """50/50 split caps context and query at 256 rows while preserving class balance."""
    rng = np.random.default_rng(0)
    n_rows = 800
    features = pd.DataFrame(rng.normal(size=(n_rows, 4)), columns=["a", "b", "c", "d"])
    targets = np.array([0] * 600 + [1] * 200, dtype=np.int64)

    split = make_context_query_split(
        features=features,
        targets=targets,
        split_seed=3,
        max_rows_per_side=256,
    )

    assert split.x_context.shape == (256, 4)
    assert split.x_query.shape == (256, 4)
    assert split.x_context.dtype == np.float32
    assert split.x_query.dtype == np.float32
    # Stratified 75% / 25% balance preserved within +/- 1 row.
    assert abs(int((split.y_context == 1).sum()) - 64) <= 1
    assert abs(int((split.y_query == 1).sum()) - 64) <= 1


def test_zero_data_leakage_from_query_rows_into_preprocessing() -> None:
    """Mutating query rows must leave context preprocessing identical."""
    rng = np.random.default_rng(1)
    n_rows = 120
    features_a = pd.DataFrame(
        {
            "num1": rng.normal(loc=10.0, scale=3.0, size=n_rows),
            "num2": rng.normal(loc=-5.0, scale=2.0, size=n_rows),
        }
    )
    targets = np.array([0, 1] * (n_rows // 2), dtype=np.int64)

    split_a = make_context_query_split(features_a, targets, split_seed=0)
    assert np.allclose(split_a.x_context.mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(split_a.x_context.std(axis=0), 1.0, atol=1e-5)

    features_b = features_a.copy()
    _, qry_idx = train_test_split(
        np.arange(n_rows),
        test_size=0.5,
        random_state=0,
        stratify=targets,
    )
    features_b.iloc[qry_idx, 0] = 1e6
    features_b.iloc[qry_idx, 1] = -1e6

    split_b = make_context_query_split(features_b, targets, split_seed=0)
    assert np.array_equal(split_a.x_context, split_b.x_context)
    assert not np.array_equal(split_a.x_query, split_b.x_query)


def test_categorical_onehot_and_missing_value_imputation() -> None:
    """Numeric median, categorical mode imputation, and unseen levels work."""
    features = pd.DataFrame(
        {
            "num": [
                1.0,
                np.nan,
                3.0,
                4.0,
                5.0,
                6.0,
                np.nan,
                8.0,
                9.0,
                10.0,
                11.0,
                12.0,
            ],
            "cat_str": [
                "red",
                "blue",
                None,
                "red",
                "blue",
                "red",
                "green",
                "blue",
                None,
                "red",
                "blue",
                "green",
            ],
            "cat_dtype": pd.Categorical(
                ["a", "b", "a", None, "b", "a", "a", "b", "a", "b", "a", "b"]
            ),
        }
    )
    targets = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)

    split = make_context_query_split(features, targets, split_seed=2)
    assert split.x_context.shape[0] == 6
    assert split.x_query.shape[0] == 6
    assert split.x_context.shape[1] == split.x_query.shape[1]
    assert np.isfinite(split.x_context).all()
    assert np.isfinite(split.x_query).all()


def test_compute_metrics_binary_and_multiclass() -> None:
    """compute_metrics handles binary and 10-class inputs with extreme probs."""
    y_bin = np.array([0, 0, 1, 1], dtype=np.int64)
    proba_bin = np.array(
        [[1.0, 0.0], [0.9, 0.1], [0.2, 0.8], [0.0, 1.0]],
        dtype=np.float64,
    )
    m_bin = compute_metrics(y_bin, proba_bin, num_classes=2)
    assert m_bin.balanced_accuracy == pytest.approx(1.0)
    assert m_bin.roc_auc == pytest.approx(1.0)
    assert np.isfinite(m_bin.log_loss)
    assert m_bin.log_loss < 0.2

    y_multi = np.arange(10, dtype=np.int64)
    proba_multi = np.full((10, 10), 0.01, dtype=np.float64)
    np.fill_diagonal(proba_multi, 0.91)
    m_multi = compute_metrics(y_multi, proba_multi, num_classes=10)
    assert m_multi.balanced_accuracy == pytest.approx(1.0)
    assert m_multi.roc_auc == pytest.approx(1.0)
    assert np.isfinite(m_multi.log_loss)


def test_aggregate_results_primary_score_and_export(tmp_path: Path) -> None:
    """Primary score averages dataset means unweighted and checks the +0.02 bar."""
    records = [
        SplitEvalRecord(
            "baseline", 0, "breast_cancer", 0, 100, 100, 30, 0.80, 0.90, 0.40
        ),
        SplitEvalRecord(
            "baseline", 0, "breast_cancer", 1, 100, 100, 30, 0.84, 0.92, 0.36
        ),
        SplitEvalRecord("baseline", 0, "wine", 0, 80, 80, 13, 0.70, 0.85, 0.55),
        SplitEvalRecord(
            "changed", 0, "breast_cancer", 0, 100, 100, 30, 0.82, 0.91, 0.38
        ),
        SplitEvalRecord(
            "changed", 0, "breast_cancer", 1, 100, 100, 30, 0.86, 0.93, 0.34
        ),
        SplitEvalRecord("changed", 0, "wine", 0, 80, 80, 13, 0.76, 0.88, 0.50),
    ]
    summary = aggregate_results(records)

    # Baseline dataset means: breast_cancer=0.82, wine=0.70 -> unweighted primary = 0.76
    # Changed dataset means:  breast_cancer=0.84, wine=0.76 -> unweighted primary = 0.80
    comp = summary["comparison"]
    assert comp["baseline_primary_balanced_accuracy"] == pytest.approx(0.76)
    assert comp["changed_primary_balanced_accuracy"] == pytest.approx(0.80)
    assert comp["delta_primary_balanced_accuracy"] == pytest.approx(0.04)
    assert comp["clears_decent_bar"] is True

    json_path, csv_path = save_evaluation_outputs(summary, records, tmp_path)
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["comparison"]["delta_primary_balanced_accuracy"] == pytest.approx(
        0.04
    )

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(records)


def test_aggregate_results_rejects_duplicates_and_unpaired_grids() -> None:
    """Duplicate records or mismatched baseline/changed grids raise ValueError."""
    dup_records = [
        SplitEvalRecord("baseline", 0, "wine", 0, 80, 80, 13, 0.70, 0.85, 0.55),
        SplitEvalRecord("baseline", 0, "wine", 0, 80, 80, 13, 0.75, 0.88, 0.50),
    ]
    with pytest.raises(ValueError, match="Duplicate evaluation record"):
        aggregate_results(dup_records)

    unpaired_records = [
        SplitEvalRecord("baseline", 0, "wine", 0, 80, 80, 13, 0.70, 0.85, 0.55),
        SplitEvalRecord("baseline", 0, "wine", 1, 80, 80, 13, 0.72, 0.86, 0.53),
        SplitEvalRecord("changed", 0, "wine", 0, 80, 80, 13, 0.76, 0.88, 0.50),
    ]
    with pytest.raises(ValueError, match="identical"):
        aggregate_results(unpaired_records)


def test_aggregate_results_multi_seed_multi_split_equal_weighting() -> None:
    """Aggregation averages splits per seed, then seeds per dataset, then datasets."""
    records: list[SplitEvalRecord] = []
    # Seeds 0, 1, 2 across splits 0..4 for two datasets.
    # For baseline: wine seed means = 0.60, 0.70, 0.80 -> mean 0.70;
    #               digits seed means = 0.40, 0.50, 0.60 -> mean 0.50;
    #               primary = 0.60.
    # For changed:  +0.05 on every split -> primary = 0.65, delta = +0.05.
    for seed in (0, 1, 2):
        for split_seed in range(5):
            jitter = (split_seed - 2) * 0.01
            wine_base = 0.60 + 0.10 * seed + jitter
            digits_base = 0.40 + 0.10 * seed + jitter
            records.append(
                SplitEvalRecord(
                    "baseline",
                    seed,
                    "wine",
                    split_seed,
                    80,
                    80,
                    13,
                    wine_base,
                    0.8,
                    0.5,
                )
            )
            records.append(
                SplitEvalRecord(
                    "baseline",
                    seed,
                    "digits",
                    split_seed,
                    256,
                    256,
                    64,
                    digits_base,
                    0.7,
                    0.8,
                )
            )
            records.append(
                SplitEvalRecord(
                    "changed",
                    seed,
                    "wine",
                    split_seed,
                    80,
                    80,
                    13,
                    wine_base + 0.05,
                    0.85,
                    0.45,
                )
            )
            records.append(
                SplitEvalRecord(
                    "changed",
                    seed,
                    "digits",
                    split_seed,
                    256,
                    256,
                    64,
                    digits_base + 0.05,
                    0.75,
                    0.75,
                )
            )

    summary = aggregate_results(records)
    comp = summary["comparison"]
    assert comp["baseline_primary_balanced_accuracy"] == pytest.approx(0.60)
    assert comp["changed_primary_balanced_accuracy"] == pytest.approx(0.65)
    assert comp["delta_primary_balanced_accuracy"] == pytest.approx(0.05)
    assert comp["clears_decent_bar"] is True
    for seed in ("0", "1", "2"):
        assert comp["per_seed_delta_primary_balanced_accuracy"][seed] == pytest.approx(
            0.05
        )


def test_preprocessing_pandas_extension_dtypes_and_edge_schemas() -> None:
    """StringDtype, nullable boolean, unused categories, and edge schemas work."""
    targets = np.array([0, 1] * 8, dtype=np.int64)

    # Mixed extension dtypes: StringDtype, nullable boolean, nullable Int64,
    # and Categorical with unused and rare/unseen query levels.
    mixed = pd.DataFrame(
        {
            "int_nullable": pd.array(
                [1, 2, pd.NA, 4, 5, 6, 7, 8, 9, 10, 11, pd.NA, 13, 14, 15, 16],
                dtype="Int64",
            ),
            "str_ext": pd.array(
                [
                    "x",
                    "y",
                    pd.NA,
                    "x",
                    "y",
                    "z",
                    "x",
                    "y",
                    "x",
                    "y",
                    "w_rare",
                    pd.NA,
                    "x",
                    "y",
                    "x",
                    "y",
                ],
                dtype=pd.StringDtype(),
            ),
            "bool_nullable": pd.array(
                [
                    True,
                    False,
                    pd.NA,
                    True,
                    False,
                    True,
                    False,
                    True,
                    False,
                    True,
                    False,
                    pd.NA,
                    True,
                    False,
                    True,
                    False,
                ],
                dtype="boolean",
            ),
            "cat_unused": pd.Categorical(
                [
                    "low",
                    "mid",
                    "low",
                    "mid",
                    "low",
                    "mid",
                    "low",
                    "mid",
                    "low",
                    "mid",
                    "high_only_once",
                    None,
                    "low",
                    "mid",
                    "low",
                    "mid",
                ],
                categories=["low", "mid", "high_only_once", "unused_level"],
            ),
        }
    )
    split_mixed = make_context_query_split(mixed, targets, split_seed=1)
    assert split_mixed.x_context.dtype == np.float32
    assert split_mixed.x_query.dtype == np.float32
    assert split_mixed.x_context.shape[1] == split_mixed.x_query.shape[1]
    assert np.isfinite(split_mixed.x_context).all()
    assert np.isfinite(split_mixed.x_query).all()

    # All-numeric schema.
    all_num = pd.DataFrame({"f1": np.arange(16, dtype=np.float64), "f2": np.ones(16)})
    split_num = make_context_query_split(all_num, targets, split_seed=0)
    assert split_num.x_context.shape == (8, 2)
    assert np.isfinite(split_num.x_context).all()

    # All-categorical schema.
    all_cat = mixed[["str_ext", "bool_nullable", "cat_unused"]].copy()
    split_cat = make_context_query_split(all_cat, targets, split_seed=0)
    assert split_cat.x_context.shape[0] == 8
    assert split_cat.x_context.shape[1] == split_cat.x_query.shape[1]
    assert np.isfinite(split_cat.x_context).all()
    assert np.isfinite(split_cat.x_query).all()


def test_compute_metrics_validates_proba_shape_and_finiteness() -> None:
    """compute_metrics raises ValueError on wrong proba shape or NaN values."""
    y_true = np.array([0, 1, 0, 1], dtype=np.int64)
    with pytest.raises(ValueError, match="Expected proba shape"):
        compute_metrics(y_true, np.ones((4, 3), dtype=np.float64) / 3.0, num_classes=2)

    bad_proba = np.array([[0.5, 0.5], [np.nan, 0.5], [0.2, 0.8], [0.8, 0.2]])
    with pytest.raises(ValueError, match="must be finite"):
        compute_metrics(y_true, bad_proba, num_classes=2)
