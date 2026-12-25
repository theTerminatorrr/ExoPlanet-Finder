"""Dip-preservation test and preparation-clue probe."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import normalization as nz
from .quality import longest_equal_run


def point_noise(flux: np.ndarray) -> np.ndarray:
    """Point-to-point noise, insensitive to slow trends."""
    return 1.4826 * np.median(np.abs(np.diff(flux, axis=1)), axis=1) / np.sqrt(2)


def dip_mask(n_rows: int, n_points: int, width: int, events: int, rng) -> np.ndarray:
    period = n_points // events
    start = rng.integers(0, period - width + 1, size=n_rows)
    position = np.arange(n_points)[None, :] - start[:, None]
    return (position >= 0) & (position % period < width) & (position // period < events)


def preservation(flux: np.ndarray, cfg: dict) -> pd.DataFrame:
    """Retention = scale(clean) / scale(altered): 1 means the dip keeps its normalized depth.

    Offset shift is how far the offset moves, in units of point noise.
    """
    noise = point_noise(flux)
    flux, noise = flux[noise > 0], noise[noise > 0]
    clean = {m: nz.parameters(flux, m) for m in nz.METHODS}
    scenarios = [(f"single_w{w}", w, 1) for w in cfg["single_widths"]]
    scenarios += [(f"periodic_w{w}", w, 8) for w in cfg["periodic_widths"]]
    rng = np.random.default_rng(cfg["seed"])
    rows = []

    def measure(name, depth, altered):
        for m in nz.METHODS:
            offset, scale = nz.parameters(altered, m)
            keep = clean[m][1] / scale
            shift = np.abs(offset - clean[m][0]) / noise
            rows.append({"method": m, "scenario": name, "depth_in_noise": depth,
                         "n_curves": len(flux), "median_retention": float(np.median(keep)),
                         "p05_retention": float(np.percentile(keep, 5)),
                         "median_offset_shift": float(np.median(shift))})

    for name, width, events in scenarios:
        mask = dip_mask(len(flux), flux.shape[1], width, events, rng)
        for depth in cfg["depths_in_noise"]:
            measure(name, depth, flux - mask * (depth * noise)[:, None])
    # Outlier test: how much does one upward spike shrink every other feature?
    spiked = flux.copy()
    at = rng.integers(0, flux.shape[1], size=len(flux))
    spiked[np.arange(len(flux)), at] += cfg["spike_in_noise"] * noise
    measure("one_upward_spike", cfg["spike_in_noise"], spiked)
    return pd.DataFrame(rows)


def shortlist(results: pd.DataFrame, minimum: float) -> dict:
    worst = results.groupby("method")["median_retention"].min()
    return {m: {"worst_median_retention": round(float(v), 4), "passes": bool(v >= minimum)}
            for m, v in worst.items()}


def auc(values: np.ndarray, positive: np.ndarray) -> float:
    """Probability a random positive exceeds a random negative (ties count half)."""
    ranks = pd.Series(values).rank().to_numpy()
    n1 = int(positive.sum())
    n0 = len(positive) - n1
    return float((ranks[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def markers(flux: np.ndarray) -> dict:
    """Properties that reflect data preparation more than transits."""
    med = np.median(flux, axis=1)
    return {
        "median_is_exactly_zero": (med == 0).astype(float),
        "exact_zero_count": (flux == 0).sum(axis=1).astype(float),
        "unique_value_fraction": np.array([len(np.unique(r)) for r in flux]) / flux.shape[1],
        "longest_flat_run": np.array([longest_equal_run(r) for r in flux], dtype=float),
        "abs_median": np.abs(med),
        "spread_std": flux.std(axis=1),
    }


def probe(flux: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    """AUC of each marker, before and after normalization. 0.5 means no information."""
    positive = labels == 2
    rows = []
    for stage in ("raw", "median_center", "robust", "zscore"):
        data = flux if stage == "raw" else nz.normalize(flux, stage)
        for name, values in markers(data).items():
            rows.append({"representation": stage, "marker": name, "auc": auc(values, positive),
                         "median_non_planet": float(np.median(values[~positive])),
                         "median_planet": float(np.median(values[positive]))})
    return pd.DataFrame(rows)
