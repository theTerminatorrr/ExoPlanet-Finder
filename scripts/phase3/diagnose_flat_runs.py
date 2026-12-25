"""Where are the repeated values? TRAINING data only; nothing is changed."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
sys.path.insert(0, str(ROOT))
from src.preprocessing import io, provenance  # noqa: E402

cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
path = ROOT / cfg["paths"]["raw_data"] / cfg["data"]["train_file"]
state = provenance.git_state(ROOT)
sha = io.verify_file(path, cfg["data"]["expected_train_sha256"])
flux, labels = io.load_training(path, cfg["data"]["expected_flux_columns"])

runs = []
for i, x in enumerate(flux):
    edges = np.r_[0, np.flatnonzero(x[1:] != x[:-1]) + 1, len(x)]
    for start, length in zip(edges[:-1], np.diff(edges)):
        if length >= 4:
            runs.append((i, int(labels[i]), int(start), int(length), float(x[start])))
runs = pd.DataFrame(runs, columns=["sample_id", "label", "start", "length", "value"])

run_id, utc, out = provenance.new_run(ROOT / "Reports/Phase3/WP3.3b", "WP33B")
runs.to_csv(out / "flat_runs.csv", index=False)
provenance.save_record(ROOT, out, {"experiment_id": run_id, "utc_time": utc, **state,
                                   "sha256": {"train": sha}, "min_run_length": 4})

total = pd.Series(labels).value_counts()
for label, name in ((1, "NON-PLANET"), (2, "PLANET")):
    r = runs[runs.label == label]
    print(f"\n{name}: runs of 4+ per curve = {len(r) / total[label]:.2f}")
    print("  run lengths:", r.length.value_counts().sort_index().to_dict())
    print("  most common start positions {position: runs}:", r.start.value_counts().head(8).to_dict())
    same = (np.diff(flux[labels == label], axis=1) == 0).mean()
    print(f"  points equal to the one before: {100 * same:.2f}%")
print(f"\nSaved to {out}")
