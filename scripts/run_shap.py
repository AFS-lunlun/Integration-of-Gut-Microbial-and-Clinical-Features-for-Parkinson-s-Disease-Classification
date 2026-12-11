#!/usr/bin/env python3
"""Compute SHAP values for a trained 15-feature DNN."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_io import load_feature_table, load_json, mean_center  # noqa: E402
from src.dnn import load_model  # noqa: E402
from src.paths import CONFIG_DIR, DEMO_DATA_DIR, REPO_ROOT, ensure_output_dir  # noqa: E402
from src.shap_tools import compute_shap_values, save_shap_tables  # noqa: E402


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, default=DEMO_DATA_DIR / "train_15feature.csv")
    p.add_argument(
        "--validation",
        type=Path,
        default=DEMO_DATA_DIR / "validation_15feature.csv",
    )
    p.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Path to a saved Keras model (default: outputs/dnn/dnn_15feature.keras).",
    )
    p.add_argument("--max-background", type=int, default=50)
    p.add_argument(
        "--n-explain",
        type=int,
        default=None,
        help="Optional cap on explained rows (useful for quick smoke tests).",
    )
    p.add_argument(
        "--skip-train-shap",
        action="store_true",
        help="Only compute validation-set SHAP values.",
    )
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    feat_cfg = load_json(CONFIG_DIR / "features_15.json")
    features = feat_cfg["feature_columns"]
    label = feat_cfg["label_column"]

    dnn_out = ensure_output_dir("dnn")
    model_path = args.model or (dnn_out / "dnn_15feature.keras")
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}. Run scripts/train_dnn.py first."
        )

    _, X_train, _ = load_feature_table(args.train, features, label)
    _, X_val, _ = load_feature_table(args.validation, features, label)
    X_train_c, X_val_c, _ = mean_center(X_train, X_val)

    if args.n_explain is not None:
        X_val_c = X_val_c[: args.n_explain]
        X_train_explain = X_train_c[: args.n_explain]
    else:
        X_train_explain = X_train_c

    model = load_model(model_path)
    shap_val = compute_shap_values(
        model,
        X_explain=X_val_c,
        X_background=X_train_c,
        max_background=args.max_background,
        seed=args.seed,
    )

    out = ensure_output_dir("shap")
    paths_val = save_shap_tables(out, shap_val, features, prefix="validation")
    outputs = {
        "validation_matrix": _rel(paths_val["matrix"]),
        "validation_summary": _rel(paths_val["summary"]),
    }

    if not args.skip_train_shap:
        shap_train = compute_shap_values(
            model,
            X_explain=X_train_explain,
            X_background=X_train_c,
            max_background=args.max_background,
            seed=args.seed,
        )
        paths_train = save_shap_tables(out, shap_train, features, prefix="train")
        outputs["train_matrix"] = _rel(paths_train["matrix"])
        outputs["train_summary"] = _rel(paths_train["summary"])

    meta = {
        "model": _rel(model_path),
        "n_validation_explained": int(X_val_c.shape[0]),
        "n_train": int(X_train.shape[0]),
        "max_background": args.max_background,
        "feature_columns": features,
        "outputs": outputs,
    }
    (out / "shap_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
