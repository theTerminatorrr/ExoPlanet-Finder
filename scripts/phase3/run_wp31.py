"""WP3.1: verify raw files and assess TRAINING data quality. Read-only on raw data.

Run from the repository root:  python Scripts/phase3/run_wp31.py
The test file is only hashed, never parsed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.preprocessing import io, provenance, quality  # noqa: E402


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
    state = provenance.git_state(root)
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

    run_id, utc, out = provenance.new_run(root / cfg["experiment"]["output_root"], "WP31")
    table.to_csv(out / "sample_quality.csv", index=False)
    quality.decision_table(summary).to_csv(out / "cleaning_decisions_draft.csv", index=False)
    figure(table, out / "quality_overview.png", q["extreme_robust_z"])
    record = {
        "experiment_id": run_id, "utc_time": utc, **state,
        "random_seed": "not used (deterministic computation)",
        "sha256": hashes, "config": cfg, "environment": provenance.environment(),
        "runtime_seconds": round(time.time() - start, 1), "summary": summary,
    }
    provenance.save_record(root, out, record)
    print(json.dumps(summary, indent=2))
    print(f"\nHashes verified. Results written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
