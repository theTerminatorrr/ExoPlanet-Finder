import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocessing import experiments, normalization as nz, provenance  # noqa: E402

CFG = {"seed": 1, "depths_in_noise": [6], "single_widths": [20], "periodic_widths": [5],
       "spike_in_noise": 50, "min_median_retention": 0.9}


def curves():
    return np.random.default_rng(0).normal(5, 3, size=(30, 801))


@pytest.mark.parametrize("method", nz.METHODS)
def test_each_curve_is_independent_and_input_unchanged(method):
    x = curves()
    before = x.copy()
    together = nz.normalize(x, method)
    np.testing.assert_allclose(together[3], nz.normalize(x[3], method)[0])
    np.testing.assert_array_equal(x, before)


def test_definitions():
    x = curves()
    np.testing.assert_allclose(np.median(nz.normalize(x, "robust"), axis=1), 0, atol=1e-12)
    np.testing.assert_allclose(nz.normalize(x, "zscore").std(axis=1), 1)
    y = nz.normalize(x, "minmax")
    assert y.min() == 0 and y.max() == pytest.approx(1)


def test_zero_scale_is_an_error():
    with pytest.raises(ValueError):
        nz.normalize(np.ones((1, 10)), "robust")


def test_dip_mask_size_and_count():
    mask = experiments.dip_mask(10, 800, 5, 8, np.random.default_rng(0))
    assert (mask.sum(axis=1) == 40).all()


def test_spike_hurts_minmax_far_more_than_robust():
    r = experiments.preservation(curves(), CFG)
    spike = r[r.scenario == "one_upward_spike"].set_index("method").median_retention
    assert spike["minmax"] < 0.5 and spike["robust"] > 0.99
    assert spike["median_center"] == 1


def test_auc_and_clue_removal():
    positive = np.array([False, False, True, True])
    assert experiments.auc(np.array([1, 2, 3, 4]), positive) == 1
    assert experiments.auc(np.zeros(4), positive) == 0.5
    x = curves()
    labels = np.r_[np.full(25, 1), np.full(5, 2)]
    x[labels == 1] -= np.median(x[labels == 1], axis=1)[:, None]
    t = experiments.probe(x, labels).set_index(["representation", "marker"]).auc
    assert t["raw", "median_is_exactly_zero"] == 0
    assert t["median_center", "median_is_exactly_zero"] == 0.5


def test_git_state_is_clean_until_something_changes(tmp_path):
    def git(*a):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=tmp_path, check=True)
    git("init", "-q")
    (tmp_path / "a").write_text("1")
    git("add", "a")
    git("commit", "-qm", "a")
    assert provenance.git_state(tmp_path)["uncommitted_changes"] is False
    (tmp_path / "b").write_text("2")
    assert provenance.git_state(tmp_path)["uncommitted_changes"] is True
