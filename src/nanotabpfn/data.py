"""Common evaluation suite: datasets, splits, and preprocessing.

Implements the exact protocol in MISSION.md: five datasets, five stratified
50/50 context/query splits (seeds 0-4), context and query capped at 256 rows
by stratified sampling after the split, and preprocessing fitted on the
context rows only.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml, load_breast_cancer, load_digits, load_wine
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MAX_ROWS = 256
SPLIT_SEEDS = (0, 1, 2, 3, 4)
DATASET_NAMES = ("breast_cancer", "wine", "digits", "diabetes", "credit_g")


@dataclass(frozen=True)
class Split:
    """One preprocessed context/query split."""

    dataset: str
    split_seed: int
    x_context: NDArray[np.float32]
    y_context: NDArray[np.int64]
    x_query: NDArray[np.float32]
    y_query: NDArray[np.int64]
    num_classes: int


def _load_raw(
    name: str, cache_dir: Path
) -> tuple[pd.DataFrame | NDArray[np.float64], NDArray[np.int64]]:
    """Load one dataset as a feature frame/array plus integer labels."""
    if name == "breast_cancer":
        bunch = load_breast_cancer()
        return np.asarray(bunch.data, dtype=np.float64), np.asarray(
            bunch.target, dtype=np.int64
        )
    if name == "wine":
        bunch = load_wine()
        return np.asarray(bunch.data, dtype=np.float64), np.asarray(
            bunch.target, dtype=np.int64
        )
    if name == "digits":
        bunch = load_digits()
        return np.asarray(bunch.data, dtype=np.float64), np.asarray(
            bunch.target, dtype=np.int64
        )
    openml_id = {"diabetes": 37, "credit_g": 31}[name]
    bunch = fetch_openml(
        data_id=openml_id,
        as_frame=True,
        data_home=str(cache_dir),
        parser="auto",
    )
    labels = np.asarray(bunch.target.astype("category").cat.codes, dtype=np.int64)
    return bunch.data, labels


def _cap_stratified(
    indices: NDArray[np.int64],
    labels: NDArray[np.int64],
    seed: int,
) -> NDArray[np.int64]:
    """Cap indices at MAX_ROWS by stratified sampling (no-op if smaller)."""
    if len(indices) <= MAX_ROWS:
        return indices
    splitter = StratifiedShuffleSplit(
        n_splits=1, train_size=MAX_ROWS, random_state=seed
    )
    keep, _ = next(splitter.split(indices, labels[indices]))
    return indices[np.sort(keep)]


def _preprocessor(
    features: pd.DataFrame | NDArray[np.float64],
) -> ColumnTransformer:
    """Median+standardize numeric, most-frequent+one-hot categorical."""
    if isinstance(features, pd.DataFrame):
        numeric: list[str] | list[int] = [
            str(c) for c in features.select_dtypes(include=["number"]).columns
        ]
        categorical: list[str] | list[int] = [
            str(c) for c in features.columns if str(c) not in numeric
        ]
    else:
        numeric = list(range(features.shape[1]))
        categorical = []
    transformers: list[tuple[str, Pipeline, list[str] | list[int]]] = [
        (
            "numeric",
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                ]
            ),
            numeric,
        )
    ]
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical,
            )
        )
    return ColumnTransformer(transformers)


def load_splits(name: str, cache_dir: Path) -> list[Split]:
    """Build the five protocol splits for one dataset."""
    features, labels = _load_raw(name, cache_dir)
    num_classes = int(labels.max()) + 1
    indices = np.arange(len(labels), dtype=np.int64)
    splits: list[Split] = []
    for seed in SPLIT_SEEDS:
        context_idx, query_idx = train_test_split(
            indices,
            test_size=0.5,
            stratify=labels,
            random_state=seed,
        )
        context_idx = _cap_stratified(np.asarray(context_idx), labels, seed)
        query_idx = _cap_stratified(np.asarray(query_idx), labels, seed + 1000)
        if isinstance(features, pd.DataFrame):
            x_context_raw = features.iloc[context_idx]
            x_query_raw = features.iloc[query_idx]
        else:
            x_context_raw = features[context_idx]
            x_query_raw = features[query_idx]
        preprocessor = _preprocessor(features)
        x_context = np.asarray(
            preprocessor.fit_transform(x_context_raw), dtype=np.float32
        )
        x_query = np.asarray(preprocessor.transform(x_query_raw), dtype=np.float32)
        splits.append(
            Split(
                dataset=name,
                split_seed=seed,
                x_context=x_context,
                y_context=labels[context_idx],
                x_query=x_query,
                y_query=labels[query_idx],
                num_classes=num_classes,
            )
        )
    return splits
