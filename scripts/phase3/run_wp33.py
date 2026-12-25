"""WP3.3: compare normalization methods on TRAINING data only.

Run from the repository root:  python Scripts/phase3/run_wp33.py
"""
from __future__ import annotations

import argparse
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
from src.preprocessing import experiments, io, normalization, provenance  # noqa: E402


def example_figure(flux, labels, cfg, path: Path) -> None:
    """One non-planet curve with an added dip, and one planet curve."""
    curve = flux[np.flatnonzero(labels == 1)[0]].copy()
    noise = experiments.point_noise(curve[None])[0]
    start = len(curve) // 2
    curve[start:start + 20] -= 12 * noise
    examples = [("non-planet + added dip", curve), ("planet-labelled", flux[np.flatnonzero(labels == 2)[0]])]
    methods = ("median_center", "robust", "zscore", "minmax")
    fig, axes = plt.subplots(len(methods), 2, figsize=(12, 9), sharex=True)
    for col, (title, x) in enumerate(examples):
        for row, method in enumerate(methods):
            axes[row, col].plot(normalization.normalize(x, method)[0], lw=0.5)
            axes[row, col].set_title(f"{title}: {method}", fontsize=9)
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
    cfg = yaml.safe_load((root / "configs" / "preprocessing.yaml").read_text(encoding="utf-8"))["normalization"]
    data = base["data"]
    path = root / base["paths"]["raw_data"] / data["train_file"]
    sha = io.verify_file(path, data["expected_train_sha256"])
    flux, labels = io.load_training(path, data["expected_flux_columns"])

    print("Dip-preservation test...", flush=True)
    results = experiments.preservation(flux[labels == 1], cfg)
    print("Preparation-clue probe...", flush=True)
    clues = experiments.probe(flux, labels)
    verdict = experiments.shortlist(results, cfg["min_median_retention"])

    run_id, utc, out = provenance.new_run(root / cfg["output_root"], "WP33")
    results.to_csv(out / "preservation.csv", index=False)
    clues.to_csv(out / "preparation_clues.csv", index=False)
    example_figure(flux, labels, cfg, out / "examples.png")
    provenance.save_record(root, out, {
        "experiment_id": run_id, "utc_time": utc, **state, "random_seed": cfg["seed"],
        "sha256": {"train": sha}, "config": cfg, "environment": provenance.environment(),
        "runtime_seconds": round(time.time() - start, 1), "shortlist": verdict,
        "relative_flux": {"status": "not applicable",
                          "curves_with_median_le_zero": int((np.median(flux, axis=1) <= 0).sum())},
    })
    print("\nWorst-case dip retention per method:")
    for method, v in verdict.items():
        print(f"  {method:14s} {v['worst_median_retention']:.3f}  {'PASS' if v['passes'] else 'FAIL'}")
    print("\nPreparation clues (AUC; 0.5 = no information):")
    print(clues.pivot(index="marker", columns="representation", values="auc").round(3).to_string())
    print(f"\nResults written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
