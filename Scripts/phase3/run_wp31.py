"""WP3.1: verify raw files and assess TRAINING data quality. Read-only on raw data.

Run from the repository root:  python Scripts/phase3/run_wp31.py
The test file is only hashed, never parsed.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.preprocessing import io, quality  # noqa: E402


def git(*args: str, root: Path) -> str:
    try:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def environment() -> dict:
    env = {"python": platform.python_version(), "os": platform.platform()}
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "PyYAML"):
        try:
            env[name] = version(name)
        except PackageNotFoundError:
            env[name] = None
    return env


def figure(table, path: Path, extreme_z: float) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    panels = [("median", "Curve median"), ("std", "Curve standard deviation"),
              ("n_extreme_up", f"Points above +{extreme_z:g} robust z"),
              ("n_extreme_down", f"Points below -{extreme_z:g} robust z")]
    for ax, (col, title) in zip(axes.ravel(), panels):
        values = table[col].to_numpy(dtype=float)
        if col in ("median", "std"):
            values = np.sign(values) * np.log10(1 + np.abs(values))
            title += " (signed log10)"
        ax.hist(values[np.isfinite(values)], bins=60)
        ax.set_title(title, fontsize=10)
        ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=ROOT)
    root = ap.parse_args(argv).root
    start = time.time()
    base = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    cfg = yaml.safe_load((root / "configs" / "preprocessing.yaml").read_text(encoding="utf-8"))
    data, raw = base["data"], root / base["paths"]["raw_data"]

    hashes = {name: io.verify_file(raw / data[f"{split}_file"], data[f"expected_{split}_sha256"])
              for split, name in (("train", "train"), ("test", "test"))}
    train_path = raw / data["train_file"]
    flux, labels = io.load_training(train_path, data["expected_flux_columns"])
    q = cfg["quality"]
    table = quality.sample_table(flux, labels, q["extreme_robust_z"])
    summary = quality.summarise(flux, labels, table, q["long_flat_run"])
    if io.sha256_of(train_path) != hashes["train"]:
        raise RuntimeError("Training file changed during the run.")

    now = datetime.now(timezone.utc)
    run_id = now.strftime("WP31-%Y%m%dT%H%M%S%fZ")
    out = root / cfg["experiment"]["output_root"] / run_id
    out.mkdir(parents=True, exist_ok=False)  # never overwrite an earlier run
    table.to_csv(out / "sample_quality.csv", index=False)
    quality.decision_table(summary).to_csv(out / "cleaning_decisions_draft.csv", index=False)
    figure(table, out / "quality_overview.png", q["extreme_robust_z"])
    record = {
        "experiment_id": run_id, "utc_time": now.isoformat(),
        "git_commit": git("rev-parse", "HEAD", root=root),
        "uncommitted_changes": git("status", "--porcelain", root=root) not in ("", "unknown"),
        "random_seed": "not used (deterministic computation)",
        "sha256": hashes, "config": cfg, "environment": environment(),
        "runtime_seconds": round(time.time() - start, 1), "summary": summary,
    }
    (out / "run_record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    with (root / "Reports" / "Phase3" / "experiment_log.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps({k: record[k] for k in ("experiment_id", "utc_time", "git_commit", "sha256")}) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"\nHashes verified. Results written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
