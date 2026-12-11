#!/usr/bin/env python3
"""Train a 15-input MultKAN for symbolic interpretability (Methods-matched settings)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Threading / OpenMP guards must be set before importing torch / pykan.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_io import load_feature_table, load_json  # noqa: E402
from src.kan_tools import save_kan_checkpoint, score_multikan, train_multikan_15  # noqa: E402
from src.metrics import auroc, bootstrap_auroc_ci  # noqa: E402
from src.paths import CONFIG_DIR, DEMO_DATA_DIR, REPO_ROOT, ensure_output_dir  # noqa: E402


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
        "--steps",
        type=int,
        default=None,
        help="Override optimiser steps (manuscript LBFGS steps = 100).",
    )
    p.add_argument(
        "--opt",
        choices=["LBFGS", "Adam"],
        default="LBFGS",
        help="Optimiser. Manuscript setting is LBFGS; Adam is a fallback for unstable OpenMP hosts.",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-boot", type=int, default=500, help="Bootstrap draws for AUROC CI.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    feat_cfg = load_json(CONFIG_DIR / "features_15.json")
    kan_cfg = load_json(CONFIG_DIR / "kan_15feature.json")
    features = feat_cfg["feature_columns"]
    label = feat_cfg["label_column"]

    _, X_train, y_train = load_feature_table(args.train, features, label)
    _, X_val, y_val = load_feature_table(args.validation, features, label)

    steps = args.steps if args.steps is not None else int(kan_cfg["steps"])
    out = ensure_output_dir("kan")
    model = train_multikan_15(
        X_train,
        y_train,
        steps=steps,
        grid=int(kan_cfg["grid"]),
        k=int(kan_cfg["k"]),
        lamb=float(kan_cfg["lamb"]),
        seed=args.seed,
        work_dir=out,
        opt=args.opt,
    )

    val_prob, val_logit = score_multikan(model, X_val)
    ci = bootstrap_auroc_ci(y_val, val_prob, n_boot=args.n_boot, seed=args.seed)
    ckpt = save_kan_checkpoint(model, out, tag="kan15")
    pred = pd.DataFrame(
        {
            "y_true": y_val,
            "kan_pred": val_prob,
            "kan_logit": val_logit,
        }
    )
    pred.to_csv(out / "validation_predictions.csv", index=False)

    metrics = {
        "validation_auroc": ci.estimate,
        "validation_auroc_ci_low": ci.ci_low,
        "validation_auroc_ci_high": ci.ci_high,
        "n_validation": int(len(y_val)),
        "steps_run": steps,
        "optimizer": args.opt,
        "train_auroc": auroc(y_train, score_multikan(model, X_train)[0]),
    }
    meta = {"config": kan_cfg, "metrics": metrics, "checkpoint": _rel(ckpt)}
    (out / "kan_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Saved checkpoint to {_rel(ckpt)}")


if __name__ == "__main__":
    main()
