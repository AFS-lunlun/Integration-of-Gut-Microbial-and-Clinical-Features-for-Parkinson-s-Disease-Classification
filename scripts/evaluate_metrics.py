#!/usr/bin/env python3
"""Evaluate AUROC / AP / bootstrap CI / equal-width calibration from prediction CSVs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import (  # noqa: E402
    average_precision,
    bootstrap_auroc_ci,
    equal_width_calibration,
    paired_auroc_delta_ci,
)
from src.paths import REPO_ROOT, ensure_output_dir  # noqa: E402


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="CSV with columns y_true and y_pred (optional second score column).",
    )
    p.add_argument("--score-col", default="y_pred")
    p.add_argument(
        "--compare-col",
        default=None,
        help="Optional second score column for paired AUROC difference.",
    )
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-name", default="evaluate")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.predictions)
    if "y_true" not in df.columns or args.score_col not in df.columns:
        raise KeyError(
            f"Expected columns 'y_true' and '{args.score_col}' in {args.predictions}"
        )

    y = df["y_true"].to_numpy(dtype=int)
    score = df[args.score_col].to_numpy(dtype=float)
    ci = bootstrap_auroc_ci(y, score, n_boot=args.n_boot, seed=args.seed)
    cal = equal_width_calibration(y, score, n_bins=10, min_count=10)

    result = {
        "n": int(len(y)),
        "auroc": ci.estimate,
        "auroc_ci_low": ci.ci_low,
        "auroc_ci_high": ci.ci_high,
        "average_precision": average_precision(y, score),
        "n_valid_bootstrap": ci.n_valid_resamples,
        "calibration_equal_width": cal,
    }

    if args.compare_col is not None:
        if args.compare_col not in df.columns:
            raise KeyError(f"Missing compare column: {args.compare_col}")
        delta = paired_auroc_delta_ci(
            y,
            score,
            df[args.compare_col].to_numpy(dtype=float),
            n_boot=args.n_boot,
            seed=args.seed,
        )
        result["paired_delta_auroc"] = {
            "estimate": delta.estimate,
            "ci_low": delta.ci_low,
            "ci_high": delta.ci_high,
            "definition": f"AUROC({args.score_col}) - AUROC({args.compare_col})",
        }

    out = ensure_output_dir(args.out_name)
    out_path = out / "metrics.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    pd.DataFrame(cal).to_csv(out / "calibration_bins.csv", index=False)
    print(json.dumps({k: result[k] for k in result if k != "calibration_equal_width"}, indent=2))
    print(f"Saved {_rel(out_path)}")


if __name__ == "__main__":
    main()
