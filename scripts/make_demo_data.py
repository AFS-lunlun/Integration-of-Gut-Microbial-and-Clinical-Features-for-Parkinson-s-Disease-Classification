#!/usr/bin/env python3
"""Create synthetic demo tables for local smoke tests.

Tables use the manuscript 15-feature column names and a ~70:30
train/validation split. They are synthetic, not the NGRC cohort.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_io import load_json  # noqa: E402
from src.paths import CONFIG_DIR, DEMO_DATA_DIR  # noqa: E402


def simulate_table(n: int, feature_columns: list[str], seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.normal(68.0, 8.0, size=n).clip(40, 90)
    bmi = rng.normal(26.0, 4.0, size=n).clip(16, 45)

    genus_cols = [c for c in feature_columns if c.startswith("g__")]
    genus = np.log2(rng.lognormal(mean=1.2, sigma=0.9, size=(n, len(genus_cols))) + 1.0)
    gmap = {name: genus[:, i] for i, name in enumerate(genus_cols)}

    latent = (
        0.35 * gmap["g__Akkermansia"]
        - 0.30 * gmap["g__Roseburia"]
        + 0.20 * gmap["g__Lactobacillus"]
        + 0.03 * (age - 68.0)
        - 0.04 * (bmi - 26.0)
        + rng.normal(0.0, 0.8, size=n)
    )
    y = (latent > np.quantile(latent, 0.36)).astype(int)

    data = {col: gmap[col] for col in genus_cols}
    data["age"] = age
    data["bmi"] = bmi
    data["y"] = y
    return pd.DataFrame({c: data[c] for c in feature_columns + ["y"]})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-train", type=int, default=227)
    parser.add_argument("--n-val", type=int, default=98)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    feats = load_json(CONFIG_DIR / "features_15.json")["feature_columns"]
    train = simulate_table(args.n_train, feats, seed=args.seed)
    val = simulate_table(args.n_val, feats, seed=args.seed + 1)

    DEMO_DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_path = DEMO_DATA_DIR / "train_15feature.csv"
    val_path = DEMO_DATA_DIR / "validation_15feature.csv"
    train.to_csv(train_path, index=False)
    val.to_csv(val_path, index=False)

    print(f"Wrote {train_path}  n={len(train)}  PD={int(train.y.sum())}")
    print(f"Wrote {val_path}  n={len(val)}  PD={int(val.y.sum())}")
    print("Wrote synthetic demo tables.")


if __name__ == "__main__":
    main()
