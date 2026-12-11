#!/usr/bin/env python3
"""Train the 15-feature DNN (architecture matched to the manuscript Methods)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_io import load_feature_table, load_json, mean_center  # noqa: E402
from src.dnn import build_dnn_15, dump_training_meta, predict_proba, save_model, train_dnn  # noqa: E402
from src.metrics import auroc, average_precision, bootstrap_auroc_ci  # noqa: E402
from src.paths import CONFIG_DIR, DEMO_DATA_DIR, REPO_ROOT, ensure_output_dir  # noqa: E402


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--train",
        type=Path,
        default=DEMO_DATA_DIR / "train_15feature.csv",
        help="Training table (CSV/TSV/XLSX).",
    )
    p.add_argument(
        "--validation",
        type=Path,
        default=DEMO_DATA_DIR / "validation_15feature.csv",
        help="Validation table (CSV/TSV/XLSX).",
    )
    p.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override epochs (manuscript setting = 1000).",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--verbose", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    feat_cfg = load_json(CONFIG_DIR / "features_15.json")
    dnn_cfg = load_json(CONFIG_DIR / "dnn_15feature.json")
    features = feat_cfg["feature_columns"]
    label = feat_cfg["label_column"]

    _, X_train, y_train = load_feature_table(args.train, features, label)
    _, X_val, y_val = load_feature_table(args.validation, features, label)
    X_train_c, X_val_c, means = mean_center(X_train, X_val)

    epochs = args.epochs if args.epochs is not None else int(dnn_cfg["epochs"])
    model = build_dnn_15(
        n_features=len(features),
        hidden_units=list(dnn_cfg["hidden_units"]),
        l2=float(dnn_cfg["l2"]),
        learning_rate=float(dnn_cfg["learning_rate"]),
        seed=args.seed,
    )
    train_dnn(
        model,
        X_train_c,
        y_train,
        epochs=epochs,
        batch_size=int(dnn_cfg["batch_size"]),
        verbose=args.verbose,
    )

    train_score = predict_proba(model, X_train_c)
    val_score = predict_proba(model, X_val_c)
    val_ci = bootstrap_auroc_ci(y_val, val_score, n_boot=2000, seed=args.seed)

    out = ensure_output_dir("dnn")
    model_path = save_model(model, out / "dnn_15feature.keras")
    np.save(out / "train_means.npy", means)

    pred = pd.DataFrame({"y_true": y_val, "y_pred": val_score})
    pred.to_csv(out / "validation_predictions.csv", index=False)

    metrics = {
        "train_auroc": auroc(y_train, train_score),
        "validation_auroc": val_ci.estimate,
        "validation_auroc_ci_low": val_ci.ci_low,
        "validation_auroc_ci_high": val_ci.ci_high,
        "validation_average_precision": average_precision(y_val, val_score),
        "n_train": int(len(y_train)),
        "n_validation": int(len(y_val)),
        "epochs_run": epochs,
    }
    dump_training_meta(
        out / "dnn_15feature_meta.json",
        feature_columns=features,
        train_means=means,
        config={**dnn_cfg, "seed": args.seed},
        metrics=metrics,
    )
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(json.dumps(metrics, indent=2))
    print(f"Saved model to {_rel(model_path)}")


if __name__ == "__main__":
    main()
