"""WP3.3 per-curve normalization.

Each method is x' = (x - offset) / scale, computed from that curve alone,
so nothing is fitted across stars and nothing can leak between folds.
"""
from __future__ import annotations

import numpy as np

METHODS = ("median_center", "mean_center", "zscore", "robust", "minmax")


def parameters(flux: np.ndarray, method: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (offset, scale), one value per row."""
    flux = np.atleast_2d(flux)
    ones = np.ones(len(flux))
    if method == "median_center":
        return np.median(flux, axis=1), ones
    if method == "mean_center":
        return flux.mean(axis=1), ones
    if method == "zscore":
        return flux.mean(axis=1), flux.std(axis=1)
    if method == "robust":
        med = np.median(flux, axis=1)
        return med, 1.4826 * np.median(np.abs(flux - med[:, None]), axis=1)
    if method == "minmax":
        low = flux.min(axis=1)
        return low, flux.max(axis=1) - low
    raise ValueError(f"Unknown method: {method}")


def normalize(flux: np.ndarray, method: str) -> np.ndarray:
    offset, scale = parameters(flux, method)
    if np.any(~np.isfinite(scale) | (scale <= 0)):
        raise ValueError(f"{method}: zero or non-finite scale in at least one curve.")
    return (np.atleast_2d(flux) - offset[:, None]) / scale[:, None]
