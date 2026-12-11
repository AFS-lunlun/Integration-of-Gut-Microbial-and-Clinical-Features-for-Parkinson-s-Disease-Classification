"""Load feature tables and configuration files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def load_json(path: Path | str) -> dict[str, Any]:
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def load_feature_table(
    path: Path | str,
    feature_columns: list[str],
    label_column: str = "y",
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Load a CSV/TSV/Excel feature table.

    Returns
    -------
    frame :
        Filtered dataframe containing features + label.
    X :
        Feature matrix (float64), shape (n_samples, n_features).
    y :
        Binary labels (int), shape (n_samples,).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Feature table not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix in {".tsv", ".txt"}:
        df = pd.read_csv(path, sep="\t")
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        raise ValueError(f"Unsupported table format: {suffix}")

    missing = [c for c in feature_columns + [label_column] if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns in {path.name}: {missing}")

    frame = df.loc[:, feature_columns + [label_column]].copy()
    if frame.isna().any().any():
        bad = frame.columns[frame.isna().any()].tolist()
        raise ValueError(f"Missing values present in columns: {bad}")

    X = frame.loc[:, feature_columns].to_numpy(dtype=np.float64)
    y = frame[label_column].to_numpy(dtype=int)
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("Label column must be binary (0/1).")
    return frame, X, y


def mean_center(
    X_train: np.ndarray,
    X_other: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Mean-centre features using training-set means only."""
    means = X_train.mean(axis=0)
    X_train_c = X_train - means
    X_other_c = None if X_other is None else X_other - means
    return X_train_c, X_other_c, means
