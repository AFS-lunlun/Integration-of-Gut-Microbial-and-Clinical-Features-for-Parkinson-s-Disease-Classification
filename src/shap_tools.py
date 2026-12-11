"""SHAP attribution helpers for tabular DNN probability outputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _require_shap():
    try:
        import shap
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "The shap package is required. Install with: pip install shap"
        ) from exc
    return shap


def compute_shap_values(
    model,
    X_explain: np.ndarray,
    X_background: np.ndarray,
    max_background: int = 50,
    max_evals: int | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Compute SHAP values on the model probability scale.

    Uses a permutation explainer with an independent background masker.
    """
    shap = _require_shap()
    rng = np.random.default_rng(seed)
    n_bg = min(max_background, X_background.shape[0])
    bg_idx = rng.choice(X_background.shape[0], size=n_bg, replace=False)
    background = np.asarray(X_background[bg_idx], dtype=np.float64)
    X_explain = np.asarray(X_explain, dtype=np.float64)

    def _predict(data: np.ndarray) -> np.ndarray:
        pred = model.predict(np.asarray(data, dtype=np.float64), verbose=0)
        return np.asarray(pred).reshape(-1)

    n_features = X_explain.shape[1]
    if max_evals is None:
        # Exact permutation budget for n_features <= ~15; still tractable.
        max_evals = 2 * n_features + 1

    masker = shap.maskers.Independent(background)
    explainer = shap.Explainer(_predict, masker, algorithm="permutation")
    explanation = explainer(X_explain, max_evals=max_evals)
    values = np.asarray(explanation.values, dtype=float)
    if values.ndim == 3:
        values = values[:, :, 0]
    return values


def summarise_mean_abs_shap(
    shap_values: np.ndarray,
    feature_names: list[str],
) -> pd.DataFrame:
    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(-mean_abs)
    return pd.DataFrame(
        {
            "feature": [feature_names[i] for i in order],
            "mean_abs_shap": mean_abs[order],
            "mean_shap": shap_values.mean(axis=0)[order],
        }
    )


def save_shap_tables(
    out_dir: Path | str,
    shap_values: np.ndarray,
    feature_names: list[str],
    prefix: str = "validation",
) -> dict[str, Path]:
    """Write SHAP matrix and mean-|SHAP| summary tables."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mat = pd.DataFrame(shap_values, columns=feature_names)
    summary = summarise_mean_abs_shap(shap_values, feature_names)

    paths = {
        "matrix": out_dir / f"{prefix}_shap_matrix.csv",
        "summary": out_dir / f"{prefix}_mean_abs_shap.csv",
    }
    mat.to_csv(paths["matrix"], index=False)
    summary.to_csv(paths["summary"], index=False)
    return paths
