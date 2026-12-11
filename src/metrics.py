"""Discrimination and calibration metrics used in the manuscript."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass(frozen=True)
class BootstrapCI:
    estimate: float
    ci_low: float
    ci_high: float
    n_valid_resamples: int


def auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    return float(roc_auc_score(y_true, y_score))


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    return float(average_precision_score(y_true, y_score))


def bootstrap_auroc_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> BootstrapCI:
    """Percentile bootstrap AUROC CI.

    Resamples that contain only one class are skipped, matching the manuscript
    Methods description.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    if y_true.shape[0] != y_score.shape[0]:
        raise ValueError("y_true and y_score must have the same length.")

    point = auroc(y_true, y_score)
    rng = np.random.default_rng(seed)
    n = y_true.shape[0]
    values: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        y_b = y_true[idx]
        if np.unique(y_b).size < 2:
            continue
        values.append(auroc(y_b, y_score[idx]))

    if len(values) < 10:
        raise RuntimeError("Too few valid bootstrap resamples to form a CI.")

    lo, hi = np.quantile(values, [alpha / 2.0, 1.0 - alpha / 2.0])
    return BootstrapCI(
        estimate=point,
        ci_low=float(lo),
        ci_high=float(hi),
        n_valid_resamples=len(values),
    )


def paired_auroc_delta_ci(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> BootstrapCI:
    """Paired AUROC difference (score_a - score_b) with shared bootstrap indices."""
    y_true = np.asarray(y_true).astype(int)
    score_a = np.asarray(score_a, dtype=float)
    score_b = np.asarray(score_b, dtype=float)
    if not (y_true.shape == score_a.shape == score_b.shape):
        raise ValueError("Inputs must share the same shape.")

    point = auroc(y_true, score_a) - auroc(y_true, score_b)
    rng = np.random.default_rng(seed)
    n = y_true.shape[0]
    values: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        y_b = y_true[idx]
        if np.unique(y_b).size < 2:
            continue
        values.append(auroc(y_b, score_a[idx]) - auroc(y_b, score_b[idx]))

    lo, hi = np.quantile(values, [alpha / 2.0, 1.0 - alpha / 2.0])
    return BootstrapCI(
        estimate=point,
        ci_low=float(lo),
        ci_high=float(hi),
        n_valid_resamples=len(values),
    )


def equal_width_calibration(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_bins: int = 10,
    min_count: int = 10,
) -> list[dict[str, float | int]]:
    """Equal-width probability bins on [0, 1].

    Bins with fewer than ``min_count`` participants are retained in the table
    but can be filtered by callers for display (as in the manuscript figure).
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, float | int]] = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (y_score >= lo) & (y_score <= hi)
        else:
            mask = (y_score >= lo) & (y_score < hi)
        n = int(mask.sum())
        if n == 0:
            mean_pred = float("nan")
            obs = float("nan")
        else:
            mean_pred = float(y_score[mask].mean())
            obs = float(y_true[mask].mean())
        rows.append(
            {
                "bin_index": i,
                "bin_low": float(lo),
                "bin_high": float(hi),
                "n": n,
                "mean_predicted": mean_pred,
                "observed_pd_fraction": obs,
                "display": int(n >= min_count),
            }
        )
    return rows
