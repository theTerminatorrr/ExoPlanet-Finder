"""Read-only loading and integrity checks."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

LFS_PREFIX = b"version https://git-lfs.github.com/spec/v1"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path: Path, expected_sha256: str) -> str:
    """Stop unless the file is byte-identical to the recorded original."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found (see Data/Raw/README.md).")
    with path.open("rb") as handle:
        if handle.read(len(LFS_PREFIX)) == LFS_PREFIX:
            raise RuntimeError(f"{path} is a Git LFS pointer. Run 'git lfs pull' or download from Kaggle.")
    actual = sha256_of(path)
    if actual != expected_sha256:
        raise RuntimeError(f"{path.name}: SHA-256 mismatch.\n expected {expected_sha256}\n actual   {actual}")
    return actual


def load_training(path: Path, n_flux: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (flux, labels) after schema checks. Row order is preserved."""
    frame = pd.read_csv(path)
    expected = ["LABEL"] + [f"FLUX.{i}" for i in range(1, n_flux + 1)]
    if list(frame.columns) != expected:
        raise ValueError(f"Unexpected columns: need LABEL, FLUX.1 ... FLUX.{n_flux} in order.")
    if not frame["LABEL"].isin([1, 2]).all():
        raise ValueError("LABEL must contain only 1 and 2.")
    flux = frame.iloc[:, 1:].to_numpy(dtype=np.float64)
    return flux, frame["LABEL"].to_numpy(dtype=np.int8)
