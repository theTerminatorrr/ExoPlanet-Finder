"""Phase 1 dataset inspection for the Exoplanet Finder project.

Purpose
-------
Read the two raw Kaggle Kepler CSV files (READ-ONLY), measure their structure
and quality, and write every number to a JSON report. This script is the
reproducible source of all statistics quoted in the Phase 1 report.

It never modifies the raw data. It records SHA-256 hashes of the raw files so
that later phases can prove the raw data was not changed.

Usage
-----
    python scripts/inspect_dataset.py
    python scripts/inspect_dataset.py --data-dir /path/to/raw --out report.json

Nothing here is trained or fitted: all quantities are descriptive.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from scipy.stats import rankdata, skew

LABEL_COL = "LABEL"
EXPECTED_LABELS = {1, 2}
SEED = 42  # fixed so the random negative-subsample check is reproducible
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def sha256_of(path: Path) -> str:
    """Return the SHA-256 hash of a file (streamed, so memory-safe)."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_split(path: Path) -> pd.DataFrame:
    """Load one CSV and validate its basic schema. Raises on any violation."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the Kaggle dataset "
            "'keplersmachines/kepler-labelled-time-series-data' and place "
            "exoTrain.csv / exoTest.csv in Data/Raw/. See README.md."
        )
    with path.open("rb") as handle:
        header = handle.read(200)
    if header.startswith(b"version https://git-lfs.github.com/spec/v1"):
        raise RuntimeError(
            f"{path} is a Git LFS pointer, not the dataset. Run git lfs install "
            "and git lfs pull, then verify the expected file size and SHA-256."
        )
    df = pd.read_csv(path)
    if df.columns[0] != LABEL_COL:
        raise ValueError(f"{path.name}: first column is {df.columns[0]!r}, expected {LABEL_COL!r}")
    found = set(df[LABEL_COL].unique())
    if not found <= EXPECTED_LABELS:
        raise ValueError(f"{path.name}: unexpected label values {sorted(found - EXPECTED_LABELS)}")
    return df


def robust_z(x: np.ndarray) -> np.ndarray:
    """Per-curve robust z-score: (x - median) / (1.4826 * MAD).

    1.4826 makes the MAD comparable to a standard deviation for Gaussian noise.
    Rows with MAD == 0 would divide by zero, so they become NaN (none observed).
    """
    med = np.median(x, axis=1, keepdims=True)
    mad = np.median(np.abs(x - med), axis=1, keepdims=True)
    mad = np.where(mad == 0, np.nan, mad)
    return (x - med) / (1.4826 * mad)


def max_abs_pairwise_corr(rows: np.ndarray, method: str = "pearson") -> float:
    """Largest absolute off-diagonal correlation between rows.

    'spearman' ranks each row first, which makes the result insensitive to
    a few huge spikes (Pearson is not).
    """
    if method == "spearman":
        rows = np.apply_along_axis(rankdata, 1, rows)
    corr = np.corrcoef(rows)
    np.fill_diagonal(corr, 0.0)
    return float(np.nanmax(np.abs(corr)))


def describe_split(name: str, df: pd.DataFrame) -> Dict:
    """Descriptive statistics for one split (no fitting, no modelling)."""
    y = df[LABEL_COL].to_numpy()
    x = df.drop(columns=LABEL_COL).to_numpy(dtype=float)
    med = np.median(x, axis=1)
    std = x.std(axis=1)
    mad = np.median(np.abs(x - med[:, None]), axis=1)
    max_dev = np.abs(x - med[:, None]).max(axis=1) / np.where(mad == 0, np.nan, mad)
    counts = {int(k): int(v) for k, v in df[LABEL_COL].value_counts().sort_index().items()}
    n_pos, n_neg = counts.get(2, 0), counts.get(1, 0)
    rz = robust_z(x)
    qs = [1, 5, 25, 50, 75, 95, 99]
    return {
        "shape": list(df.shape),
        "n_flux_columns": int(x.shape[1]),
        "dtypes": {str(k): int(v) for k, v in df.dtypes.astype(str).value_counts().items()},
        "label_counts": counts,
        "positive_fraction": n_pos / len(df),
        "imbalance_ratio_neg_to_pos": n_neg / n_pos if n_pos else None,
        "majority_class_accuracy": n_neg / len(df),
        "n_nan": int(np.isnan(x).sum()),
        "n_inf": int(np.isinf(x).sum()),
        "n_duplicate_rows": int(df.duplicated().sum()),
        "n_constant_rows": int((std == 0).sum()),
        "flux_min": float(x.min()),
        "flux_max": float(x.max()),
        "row_median_range": [float(med.min()), float(med.max())],
        "row_std_range": [float(std.min()), float(std.max())],
        "rows_std_gt_1000": int((std > 1000).sum()),
        "rows_maxdev_gt_50_mad": int((max_dev > 50).sum()),
        "rows_maxdev_gt_200_mad": int((max_dev > 200).sum()),
        "positives_are_first_rows": bool((y[:n_pos] == 2).all()),
        "per_class": {
            str(c): {
                "n": int((y == c).sum()),
                "row_std_median": float(np.median(std[y == c])),
                "row_mad_median": float(np.median(mad[y == c])),
                "robust_z_skew_median": float(np.median(skew(rz[y == c], axis=1))),
                "robust_z_row_min_quantiles": dict(
                    zip(map(str, qs), map(float, np.percentile(rz[y == c].min(axis=1), qs)))
                ),
                "robust_z_row_max_quantiles": dict(
                    zip(map(str, qs), map(float, np.percentile(rz[y == c].max(axis=1), qs)))
                ),
            }
            for c in (1, 2)
        },
    }


def near_duplicate_check(df: pd.DataFrame, n_draws: int = 20) -> Dict:
    """Compare max pairwise similarity among positives vs equal-size random
    negative subsets (fair comparison: same number of pairs)."""
    rng = np.random.default_rng(SEED)
    y = df[LABEL_COL].to_numpy()
    z = robust_z(df.drop(columns=LABEL_COL).to_numpy(dtype=float))
    pos = z[y == 2]
    neg = z[y == 1]
    out = {"n_positives": int(len(pos)), "n_draws": n_draws}
    for method in ("pearson", "spearman"):
        pos_val = max_abs_pairwise_corr(pos, method)
        draws = [
            max_abs_pairwise_corr(neg[rng.choice(len(neg), len(pos), replace=False)], method)
            for _ in range(n_draws)
        ]
        out[method] = {
            "max_corr_among_positives": pos_val,
            "max_corr_equal_size_negative_subsets": {
                "min": float(np.min(draws)),
                "median": float(np.median(draws)),
                "max": float(np.max(draws)),
            },
        }
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "Data" / "Raw")
    parser.add_argument(
        "--out", type=Path, default=PROJECT_ROOT / "Reports" / "Evaluation" / "phase1_inspection.json"
    )
    args = parser.parse_args(argv)

    report: Dict = {"seed": SEED, "files": {}, "splits": {}}
    frames = {}
    for fname in ("exoTrain.csv", "exoTest.csv"):
        path = args.data_dir / fname
        frames[fname] = load_split(path)
        report["files"][fname] = {"bytes": path.stat().st_size, "sha256": sha256_of(path)}
        report["splits"][fname] = describe_split(fname, frames[fname])

    train, test = frames["exoTrain.csv"], frames["exoTest.csv"]
    report["columns_identical"] = list(train.columns) == list(test.columns)
    h_tr = set(pd.util.hash_pandas_object(train.drop(columns=LABEL_COL), index=False))
    h_te = pd.util.hash_pandas_object(test.drop(columns=LABEL_COL), index=False)
    report["train_test_exact_duplicate_curves"] = int(h_te.isin(h_tr).sum())
    report["near_duplicate_check_train"] = near_duplicate_check(train)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"\nReport written to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
