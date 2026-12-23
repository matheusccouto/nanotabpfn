"""Common evaluation protocol, preprocessing, metrics, and aggregation for nanoTabPFN.

Implements the 5-dataset classification evaluation protocol specified in MISSION.md:
Breast Cancer, Wine, Digits, Diabetes (OpenML 37), and Credit-G (OpenML 31), with
5 stratified 50/50 context/query splits (seeds 0..4), stratified 256-row caps per side,
and leak-free context-only preprocessing.
"""

from __future__ import annotations

import csv
import json
import logging
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import (
    fetch_openml,
    load_breast_cancer,
    load_digits,
    load_wine,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from nanotabpfn.model import NanoTabPFNClassifier
from nanotabpfn.train import compute_file_sha256, load_checkpoint, variant_name

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    import torch
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)

_BINARY_NUM_CLASSES = 2
_PROB_EPS = 1e-15
DECENT_BAR_DELTA = 0.02
DEFAULT_SPLIT_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
DEFAULT_MAX_ROWS_PER_SIDE = 256


@dataclass(frozen=True)
class DatasetSpec:
    """Identifier and official source metadata for one benchmark dataset."""

    name: str
    source: str
    openml_id: int | None = None


DATASET_SPECS: tuple[DatasetSpec, ...] = (
    DatasetSpec(name="breast_cancer", source="sklearn.datasets.load_breast_cancer"),
    DatasetSpec(name="wine", source="sklearn.datasets.load_wine"),
    DatasetSpec(name="digits", source="sklearn.datasets.load_digits"),
    DatasetSpec(name="diabetes", source="openml:37", openml_id=37),
    DatasetSpec(name="credit_g", source="openml:31", openml_id=31),
)


@dataclass(frozen=True)
class DatasetBundle:
    """Loaded benchmark dataset with DataFrame features and 0..C-1 integer labels."""

    name: str
    features: pd.DataFrame
    targets: NDArray[np.int64]
    num_classes: int
    source: str


@dataclass(frozen=True)
class SplitData:
    """Preprocessed context and query arrays for one dataset split."""

    x_context: NDArray[np.float32]
    y_context: NDArray[np.int64]
    x_query: NDArray[np.float32]
    y_query: NDArray[np.int64]


@dataclass(frozen=True)
class SplitMetrics:
    """Classification metrics computed on one query split."""

    balanced_accuracy: float
    roc_auc: float
    log_loss: float


@dataclass(frozen=True)
class SplitEvalRecord:
    """Complete per-split evaluation result row."""

    variant: str
    pretrain_seed: int
    dataset: str
    split_seed: int
    context_rows: int
    query_rows: int
    num_features_processed: int
    balanced_accuracy: float
    roc_auc: float
    log_loss: float


def _encode_targets(raw_targets: object) -> NDArray[np.int64]:
    encoder = LabelEncoder()
    encoded = encoder.fit_transform(np.asarray(raw_targets))
    return np.asarray(encoded, dtype=np.int64)


def _load_single_dataset(spec: DatasetSpec, data_home: Path | None) -> DatasetBundle:
    if spec.openml_id is not None:
        cache_dir = str(data_home) if data_home is not None else None
        bunch = fetch_openml(
            data_id=spec.openml_id,
            as_frame=True,
            data_home=cache_dir,
        )
        features = pd.DataFrame(bunch.data).reset_index(drop=True)
        targets = _encode_targets(bunch.target)
    else:
        loaders = {
            "breast_cancer": load_breast_cancer,
            "wine": load_wine,
            "digits": load_digits,
        }
        bunch = loaders[spec.name](as_frame=True)
        features = pd.DataFrame(bunch.data).reset_index(drop=True)
        targets = _encode_targets(bunch.target)

    num_classes = int(targets.max()) + 1
    return DatasetBundle(
        name=spec.name,
        features=features,
        targets=targets,
        num_classes=num_classes,
        source=spec.source,
    )


def load_benchmark_datasets(data_home: Path | None = None) -> dict[str, DatasetBundle]:
    """Load the five official MISSION.md classification benchmark datasets."""
    datasets: dict[str, DatasetBundle] = {}
    for spec in DATASET_SPECS:
        bundle = _load_single_dataset(spec, data_home=data_home)
        datasets[spec.name] = bundle
        logger.info(
            "Loaded dataset %-14s | rows=%d | raw_features=%d | classes=%d | source=%s",
            bundle.name,
            len(bundle.features),
            bundle.features.shape[1],
            bundle.num_classes,
            bundle.source,
        )
    return datasets


def _stratified_cap(
    features: pd.DataFrame,
    targets: NDArray[np.int64],
    max_rows: int,
    seed: int,
) -> tuple[pd.DataFrame, NDArray[np.int64]]:
    if len(features) <= max_rows:
        return features, targets
    x_sub, _, y_sub, _ = train_test_split(
        features,
        targets,
        train_size=max_rows,
        random_state=seed,
        stratify=targets,
    )
    return pd.DataFrame(x_sub), np.asarray(y_sub, dtype=np.int64)


def _split_column_types(x_context: pd.DataFrame) -> tuple[list[object], list[object]]:
    numeric_cols: list[object] = list(
        x_context.select_dtypes(include=[np.number]).columns
    )
    categorical_cols: list[object] = [
        col for col in x_context.columns if col not in numeric_cols
    ]
    return numeric_cols, categorical_cols


def _normalize_feature_frame(
    frame: pd.DataFrame,
    numeric_cols: Sequence[object],
    categorical_cols: Sequence[object],
) -> pd.DataFrame:
    normalized = frame.copy()
    for col in numeric_cols:
        normalized[col] = pd.to_numeric(normalized[col], errors="coerce").astype(
            np.float64
        )
    for col in categorical_cols:
        series = normalized[col]
        as_obj = series.astype(object)
        normalized[col] = as_obj.where(pd.notna(series), np.nan)
    return normalized


def _build_preprocessor(
    numeric_cols: list[object],
    categorical_cols: list[object],
) -> ColumnTransformer:
    transformers: list[tuple[str, Pipeline, list[object]]] = []
    if numeric_cols:
        num_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", num_pipeline, numeric_cols))
    if categorical_cols:
        cat_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("categorical", cat_pipeline, categorical_cols))

    if not transformers:
        msg = "Dataset must contain at least one numeric or categorical feature column"
        raise ValueError(msg)
    return ColumnTransformer(
        transformers=transformers, remainder="drop", sparse_threshold=0.0
    )


def make_context_query_split(
    features: pd.DataFrame,
    targets: NDArray[np.int64],
    split_seed: int,
    max_rows_per_side: int = DEFAULT_MAX_ROWS_PER_SIDE,
) -> SplitData:
    """Create a stratified 50/50 split, cap sides, and preprocess from context only."""
    x_ctx_raw, x_qry_raw, y_ctx_raw, y_qry_raw = train_test_split(
        features,
        targets,
        test_size=0.5,
        random_state=split_seed,
        stratify=targets,
    )
    x_ctx_df, y_ctx = _stratified_cap(
        pd.DataFrame(x_ctx_raw),
        np.asarray(y_ctx_raw, dtype=np.int64),
        max_rows=max_rows_per_side,
        seed=split_seed,
    )
    x_qry_df, y_qry = _stratified_cap(
        pd.DataFrame(x_qry_raw),
        np.asarray(y_qry_raw, dtype=np.int64),
        max_rows=max_rows_per_side,
        seed=split_seed,
    )

    numeric_cols, categorical_cols = _split_column_types(x_ctx_df)
    x_ctx_norm = _normalize_feature_frame(x_ctx_df, numeric_cols, categorical_cols)
    x_qry_norm = _normalize_feature_frame(x_qry_df, numeric_cols, categorical_cols)
    preprocessor = _build_preprocessor(numeric_cols, categorical_cols)
    x_ctx = np.asarray(preprocessor.fit_transform(x_ctx_norm), dtype=np.float32)
    x_qry = np.asarray(preprocessor.transform(x_qry_norm), dtype=np.float32)
    return SplitData(x_context=x_ctx, y_context=y_ctx, x_query=x_qry, y_query=y_qry)


def compute_metrics(
    y_true: NDArray[np.int64],
    proba: NDArray[np.float64],
    num_classes: int,
) -> SplitMetrics:
    """Compute balanced accuracy, ROC AUC (binary/macro OvR), and float64 log loss."""
    proba_arr = np.asarray(proba, dtype=np.float64)
    expected_shape = (len(y_true), num_classes)
    if proba_arr.shape != expected_shape:
        msg = f"Expected proba shape {expected_shape}, got {proba_arr.shape}"
        raise ValueError(msg)
    if not np.isfinite(proba_arr).all():
        msg = "Predicted probabilities must be finite"
        raise ValueError(msg)

    proba_safe = np.clip(proba_arr, _PROB_EPS, 1.0 - _PROB_EPS)
    proba_safe = proba_safe / proba_safe.sum(axis=1, keepdims=True)
    preds = proba_safe.argmax(axis=1)
    bal_acc = float(balanced_accuracy_score(y_true, preds))

    labels = np.arange(num_classes)
    if num_classes == _BINARY_NUM_CLASSES:
        auc = float(roc_auc_score(y_true, proba_safe[:, 1]))
    else:
        auc = float(
            roc_auc_score(
                y_true,
                proba_safe,
                multi_class="ovr",
                average="macro",
                labels=labels,
            )
        )

    ll = float(log_loss(y_true, proba_safe, labels=labels))
    return SplitMetrics(balanced_accuracy=bal_acc, roc_auc=auc, log_loss=ll)


def evaluate_checkpoint(
    checkpoint_path: Path,
    datasets: Mapping[str, DatasetBundle],
    device: torch.device,
    split_seeds: Sequence[int] = DEFAULT_SPLIT_SEEDS,
    max_rows_per_side: int = DEFAULT_MAX_ROWS_PER_SIDE,
) -> tuple[list[SplitEvalRecord], dict[str, Any]]:
    """Evaluate one saved checkpoint across all benchmark datasets and split seeds."""
    model, payload = load_checkpoint(checkpoint_path, device=device)
    classifier = NanoTabPFNClassifier(model=model, device=device)

    run_record = dict(payload.get("record", {}))
    run_record["checkpoint_path"] = str(checkpoint_path)
    run_record["checkpoint_sha256"] = compute_file_sha256(checkpoint_path)
    variant = str(
        run_record.get("variant") or variant_name(model.config.target_encoding)
    )
    pretrain_seed = int(payload.get("seed", run_record.get("seed", 0)))

    records: list[SplitEvalRecord] = []
    for dataset_name, bundle in datasets.items():
        for split_seed in split_seeds:
            split = make_context_query_split(
                features=bundle.features,
                targets=bundle.targets,
                split_seed=split_seed,
                max_rows_per_side=max_rows_per_side,
            )
            classifier.fit(split.x_context, split.y_context)
            proba = classifier.predict_proba(split.x_query)
            metrics = compute_metrics(
                y_true=split.y_query,
                proba=proba,
                num_classes=bundle.num_classes,
            )
            records.append(
                SplitEvalRecord(
                    variant=variant,
                    pretrain_seed=pretrain_seed,
                    dataset=dataset_name,
                    split_seed=split_seed,
                    context_rows=int(split.x_context.shape[0]),
                    query_rows=int(split.x_query.shape[0]),
                    num_features_processed=int(split.x_context.shape[1]),
                    balanced_accuracy=metrics.balanced_accuracy,
                    roc_auc=metrics.roc_auc,
                    log_loss=metrics.log_loss,
                )
            )
    return records, run_record


def _summarize_variant(
    variant_records: Sequence[SplitEvalRecord],
    dataset_order: Sequence[str],
) -> dict[str, Any]:
    seeds = sorted({row.pretrain_seed for row in variant_records})
    per_seed: dict[str, dict[str, Any]] = {}
    for seed in seeds:
        seed_ds: dict[str, dict[str, float]] = {}
        for dataset in dataset_order:
            ds_seed_rows = [
                row
                for row in variant_records
                if row.pretrain_seed == seed and row.dataset == dataset
            ]
            if not ds_seed_rows:
                continue
            seed_ds[dataset] = {
                "balanced_accuracy": float(
                    np.mean([row.balanced_accuracy for row in ds_seed_rows])
                ),
                "roc_auc": float(np.mean([row.roc_auc for row in ds_seed_rows])),
                "log_loss": float(np.mean([row.log_loss for row in ds_seed_rows])),
            }
        per_seed[str(seed)] = {
            "primary_balanced_accuracy": float(
                np.mean([metrics["balanced_accuracy"] for metrics in seed_ds.values()])
            ),
            "per_dataset": seed_ds,
        }

    per_dataset: dict[str, dict[str, float | int]] = {}
    for dataset in dataset_order:
        ds_rows = [row for row in variant_records if row.dataset == dataset]
        if not ds_rows:
            continue
        seed_bal_means = [
            per_seed[str(seed)]["per_dataset"][dataset]["balanced_accuracy"]
            for seed in seeds
            if dataset in per_seed[str(seed)]["per_dataset"]
        ]
        seed_auc_means = [
            per_seed[str(seed)]["per_dataset"][dataset]["roc_auc"]
            for seed in seeds
            if dataset in per_seed[str(seed)]["per_dataset"]
        ]
        seed_ll_means = [
            per_seed[str(seed)]["per_dataset"][dataset]["log_loss"]
            for seed in seeds
            if dataset in per_seed[str(seed)]["per_dataset"]
        ]
        per_dataset[dataset] = {
            "balanced_accuracy_mean": float(np.mean(seed_bal_means)),
            "balanced_accuracy_std": float(
                np.std([row.balanced_accuracy for row in ds_rows], ddof=0)
            ),
            "roc_auc_mean": float(np.mean(seed_auc_means)),
            "roc_auc_std": float(np.std([row.roc_auc for row in ds_rows], ddof=0)),
            "log_loss_mean": float(np.mean(seed_ll_means)),
            "log_loss_std": float(np.std([row.log_loss for row in ds_rows], ddof=0)),
            "num_evaluations": len(ds_rows),
        }

    primary_bal_acc = float(
        np.mean([metrics["balanced_accuracy_mean"] for metrics in per_dataset.values()])
    )
    mean_roc_auc = float(
        np.mean([metrics["roc_auc_mean"] for metrics in per_dataset.values()])
    )
    mean_log_loss = float(
        np.mean([metrics["log_loss_mean"] for metrics in per_dataset.values()])
    )
    return {
        "primary_balanced_accuracy": primary_bal_acc,
        "mean_roc_auc": mean_roc_auc,
        "mean_log_loss": mean_log_loss,
        "per_dataset": per_dataset,
        "per_seed": per_seed,
    }


def _validate_records_and_pairing(records: Sequence[SplitEvalRecord]) -> None:
    seen_keys: set[tuple[str, int, str, int]] = set()
    variant_grids: dict[str, set[tuple[int, str, int]]] = {}
    for row in records:
        key = (row.variant, row.pretrain_seed, row.dataset, row.split_seed)
        if key in seen_keys:
            msg = f"Duplicate evaluation record for {key}"
            raise ValueError(msg)
        seen_keys.add(key)
        variant_grids.setdefault(row.variant, set()).add(
            (row.pretrain_seed, row.dataset, row.split_seed)
        )

    if "baseline" in variant_grids and "changed" in variant_grids:
        base_grid = variant_grids["baseline"]
        changed_grid = variant_grids["changed"]
        if base_grid != changed_grid:
            msg = (
                "Baseline and changed variants must cover identical "
                "(pretrain_seed, dataset, split_seed) grids"
            )
            raise ValueError(msg)


def _build_comparison(
    variants_summary: Mapping[str, dict[str, Any]],
    dataset_order: Sequence[str],
) -> dict[str, Any] | None:
    if "baseline" not in variants_summary or "changed" not in variants_summary:
        return None
    base = variants_summary["baseline"]
    changed = variants_summary["changed"]
    delta_primary = float(
        changed["primary_balanced_accuracy"] - base["primary_balanced_accuracy"]
    )

    per_dataset_delta = {
        dataset: float(
            changed["per_dataset"][dataset]["balanced_accuracy_mean"]
            - base["per_dataset"][dataset]["balanced_accuracy_mean"]
        )
        for dataset in dataset_order
    }

    shared_seeds = sorted(set(base["per_seed"]) & set(changed["per_seed"]), key=int)
    per_seed_delta = {
        seed: float(
            changed["per_seed"][seed]["primary_balanced_accuracy"]
            - base["per_seed"][seed]["primary_balanced_accuracy"]
        )
        for seed in shared_seeds
    }

    return {
        "baseline_primary_balanced_accuracy": float(base["primary_balanced_accuracy"]),
        "changed_primary_balanced_accuracy": float(
            changed["primary_balanced_accuracy"]
        ),
        "delta_primary_balanced_accuracy": delta_primary,
        "clears_decent_bar": delta_primary >= DECENT_BAR_DELTA,
        "delta_mean_roc_auc": float(changed["mean_roc_auc"] - base["mean_roc_auc"]),
        "delta_mean_log_loss": float(changed["mean_log_loss"] - base["mean_log_loss"]),
        "per_dataset_delta_balanced_accuracy": per_dataset_delta,
        "per_seed_delta_primary_balanced_accuracy": per_seed_delta,
    }


def aggregate_results(
    records: Sequence[SplitEvalRecord],
    run_records: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Aggregate per-split records into MISSION.md primary score and comparison."""
    if not records:
        msg = "Cannot aggregate an empty list of evaluation records"
        raise ValueError(msg)
    _validate_records_and_pairing(records)

    seen_datasets = {row.dataset for row in records}
    canonical_order = [
        spec.name for spec in DATASET_SPECS if spec.name in seen_datasets
    ]
    extra_datasets = sorted(seen_datasets - set(canonical_order))
    dataset_order = [*canonical_order, *extra_datasets]

    variant_names = sorted({row.variant for row in records})
    variants_summary = {
        name: _summarize_variant(
            [row for row in records if row.variant == name],
            dataset_order=dataset_order,
        )
        for name in variant_names
    }
    comparison = _build_comparison(variants_summary, dataset_order=dataset_order)

    return {
        "protocol": {
            "datasets": dataset_order,
            "pretrain_seeds": sorted({row.pretrain_seed for row in records}),
            "split_seeds": sorted({row.split_seed for row in records}),
            "decent_bar_delta": DECENT_BAR_DELTA,
        },
        "variants": variants_summary,
        "comparison": comparison,
        "training_runs": list(run_records) if run_records is not None else [],
        "records": [asdict(row) for row in records],
    }


def save_evaluation_outputs(
    summary: Mapping[str, Any],
    records: Sequence[SplitEvalRecord],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Write ``results.json`` and tidy ``results.csv`` to ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "results.json"
    csv_path = output_dir / "results.csv"

    json_path.write_text(f"{json.dumps(summary, indent=2)}\n", encoding="utf-8")

    fieldnames = [
        "variant",
        "pretrain_seed",
        "dataset",
        "split_seed",
        "context_rows",
        "query_rows",
        "num_features_processed",
        "balanced_accuracy",
        "roc_auc",
        "log_loss",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))

    return json_path, csv_path
