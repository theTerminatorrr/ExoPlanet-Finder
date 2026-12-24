"""WP3.1 data quality measures. Describes the data; never alters it."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd


def longest_equal_run(row: np.ndarray) -> int:
    """Length of the longest stretch of identical consecutive values."""
    breaks = np.flatnonzero(row[1:] != row[:-1])
    edges = np.concatenate(([-1], breaks, [len(row) - 1]))
    return int(np.diff(edges).max())


def sample_table(flux: np.ndarray, labels: np.ndarray, extreme_z: float) -> pd.DataFrame:
    """One row of quality indicators per curve. sample_id is the 0-based data row."""
    records = []
    for i, row in enumerate(flux):
        finite = row[np.isfinite(row)]
        med = np.median(finite) if finite.size else np.nan
        mad = np.median(np.abs(finite - med)) if finite.size else np.nan
        z = (finite - med) / (1.4826 * mad) if mad > 0 else np.zeros(0)
        records.append({
            "sample_id": i,
            "label": int(labels[i]),
            "n_nan": int(np.isnan(row).sum()),
            "n_inf": int(np.isinf(row).sum()),
            "n_zero": int((row == 0).sum()),
            "n_negative": int((row < 0).sum()),
            "median": med,
            "mad": mad,
            "std": finite.std() if finite.size else np.nan,
            "min": finite.min() if finite.size else np.nan,
            "max": finite.max() if finite.size else np.nan,
            "n_extreme_up": int((z > extreme_z).sum()),
            "n_extreme_down": int((z < -extreme_z).sum()),
            "longest_flat_run": longest_equal_run(row),
        })
    return pd.DataFrame(records)


def duplicate_groups(flux: np.ndarray) -> list[list[int]]:
    """Groups of rows with identical flux, whatever their labels."""
    groups: dict[bytes, list[int]] = {}
    for i, row in enumerate(flux):
        groups.setdefault(hashlib.sha256(row.tobytes()).digest(), []).append(i)
    return [g for g in groups.values() if len(g) > 1]


def summarise(flux, labels, table: pd.DataFrame, long_run: int) -> dict:
    dups = duplicate_groups(flux)
    finite = np.where(np.isfinite(flux), flux, np.nan)
    lo, hi = np.nanmin(finite, axis=0), np.nanmax(finite, axis=0)
    return {
        "n_samples": int(len(flux)),
        "n_flux_columns": int(flux.shape[1]),
        "label_counts": {str(k): int((labels == k).sum()) for k in (1, 2)},
        "nan_values": int(table.n_nan.sum()),
        "infinite_values": int(table.n_inf.sum()),
        "zero_values": int(table.n_zero.sum()),
        "negative_values": int(table.n_negative.sum()),
        "duplicate_flux_groups": len(dups),
        "duplicate_groups_with_conflicting_labels": sum(len(set(labels[g])) > 1 for g in dups),
        "constant_feature_columns": int((lo == hi).sum()),
        "constant_curves": int((table["min"] == table["max"]).sum()),
        "curves_with_zero_mad": int((table.mad == 0).sum()),
        "curves_with_median_le_zero": int((table["median"] <= 0).sum()),
        "curves_with_long_flat_run": int((table.longest_flat_run >= long_run).sum()),
        "curves_with_extreme_up": int((table.n_extreme_up > 0).sum()),
        "curves_with_extreme_down": int((table.n_extreme_down > 0).sum()),
    }


def decision_table(s: dict) -> pd.DataFrame:
    """Proposed handling, based on the measured counts. Needs researcher approval."""
    rows = [
        ("NaN or infinite values", s["nan_values"] + s["infinite_values"], "Stop and investigate", "No imputation needed"),
        ("Duplicate flux groups", s["duplicate_flux_groups"], "Review; keep together in one fold", "No action"),
        ("Conflicting-label duplicates", s["duplicate_groups_with_conflicting_labels"], "Stop and investigate", "No action"),
        ("Constant feature columns", s["constant_feature_columns"], "Review; do not drop time points from sequences", "No action"),
        ("Constant curves", s["constant_curves"], "Flag and review", "No action"),
        ("Zero-MAD curves", s["curves_with_zero_mad"], "Guard divisor and log", "Keep guard anyway"),
        ("Median <= 0", s["curves_with_median_le_zero"], "Do not divide flux by the median", "Check near-zero medians in WP3.3"),
        ("Long flat runs", s["curves_with_long_flat_run"], "Flag; possible gap filling (hypothesis)", "No action"),
        ("Upward extremes", s["curves_with_extreme_up"], "Flag; compare treatments in WP3.3", "No action"),
        ("Downward extremes", s["curves_with_extreme_down"], "Keep: may be transits", "No action"),
    ]
    return pd.DataFrame([(a, n, found if n else none) for a, n, found, none in rows],
                        columns=["issue", "count", "proposed_decision"])
