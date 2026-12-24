import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Scripts" / "phase3"))
from src.preprocessing import io, quality  # noqa: E402
import run_wp31  # noqa: E402


def write(path, flux, labels):
    frame = pd.DataFrame(flux, columns=[f"FLUX.{i + 1}" for i in range(flux.shape[1])])
    frame.insert(0, "LABEL", labels)
    frame.to_csv(path, index=False)


def test_longest_equal_run():
    assert quality.longest_equal_run(np.array([1.0, 2, 2, 2, 3, 3])) == 3
    assert quality.longest_equal_run(np.array([1.0, 2, 3])) == 1


def test_known_defects_are_counted_and_input_is_unchanged():
    flux = np.array([[1.0, 2, 3, 4, 100], [1, 2, 3, 4, 100], [5, 5, 5, 5, 5],
                     [np.nan, np.inf, -1, 0, 1]])
    before = flux.copy()
    labels = np.array([1, 2, 1, 1])
    table = quality.sample_table(flux, labels, 5.0)
    s = quality.summarise(flux, labels, table, long_run=4)
    np.testing.assert_array_equal(flux, before)
    assert (s["nan_values"], s["infinite_values"]) == (1, 1)
    assert s["duplicate_flux_groups"] == 1
    assert s["duplicate_groups_with_conflicting_labels"] == 1
    assert s["constant_curves"] == 1 and s["curves_with_zero_mad"] == 1
    assert s["curves_with_extreme_up"] == 2 and s["curves_with_long_flat_run"] == 1


def test_schema_and_integrity_failures(tmp_path):
    path = tmp_path / "x.csv"
    write(path, np.ones((2, 3)), [1, 2])
    with pytest.raises(ValueError):
        io.load_training(path, 4)
    with pytest.raises(RuntimeError, match="mismatch"):
        io.verify_file(path, "0" * 64)
    path.write_bytes(io.LFS_PREFIX + b"\n")
    with pytest.raises(RuntimeError, match="pointer"):
        io.verify_file(path, "0" * 64)


def test_end_to_end_is_repeatable_and_never_parses_test(tmp_path):
    raw = tmp_path / "Data" / "Raw"
    raw.mkdir(parents=True)
    (tmp_path / "configs").mkdir()
    (tmp_path / "Reports" / "Phase3").mkdir(parents=True)
    write(raw / "exoTrain.csv", np.random.default_rng(0).normal(size=(6, 20)), [2, 1, 1, 1, 1, 1])
    (raw / "exoTest.csv").write_text("not,a,valid,table\n1\n")  # parsing this would be wrong
    base = yaml.safe_load((ROOT / "config.yaml").read_text())
    base["data"].update(expected_flux_columns=20,
                        expected_train_sha256=io.sha256_of(raw / "exoTrain.csv"),
                        expected_test_sha256=io.sha256_of(raw / "exoTest.csv"))
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(base))
    shutil.copy(ROOT / "configs" / "preprocessing.yaml", tmp_path / "configs")
    run_wp31.main(["--root", str(tmp_path)])
    run_wp31.main(["--root", str(tmp_path)])
    runs = sorted((tmp_path / "Reports" / "Phase3" / "WP3.1").iterdir())
    assert len(runs) == 2
    assert (runs[0] / "sample_quality.csv").read_bytes() == (runs[1] / "sample_quality.csv").read_bytes()
    a, b = (json.loads((r / "run_record.json").read_text())["summary"] for r in runs)
    assert a == b
