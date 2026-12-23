"""Phase 1 deep scientific/methodological review (descriptive only).

Reads the raw Kaggle Kepler CSVs READ-ONLY, trains NOTHING, and writes:
  - reports/evaluation/phase1_deep_review.json
  - reports/figures/p1_outlier_gallery.png, p1_similarity.png, p1_injection.png

Sections
  A. Exact-binomial uncertainty tables (why 5 test positives is not enough)
  B. Outlier profile (isolated spikes vs slow trends vs variance concentration)
  C. Similarity / near-duplicate analysis (within train and train-vs-test)
  D. Label-order leakage demonstration
  E. Injection-recovery diagnostic for preprocessing choices. A SYNTHETIC box
     dip is added to real NEGATIVE curves purely to see which preprocessing
     steps preserve a dip. It is a tool diagnostic, NOT a dataset property
     and NOT training data.

Usage: python scripts/phase1_deep_review.py [--data-dir DIR]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.signal import savgol_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import beta, rankdata, skew

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
SCALE_K = 1.4826  # MAD -> sigma-equivalent for Gaussian noise


def load(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Place the Kaggle CSV in Data/Raw/; see README.md.")
    with path.open("rb") as handle:
        header = handle.read(200)
    if header.startswith(b"version https://git-lfs.github.com/spec/v1"):
        raise RuntimeError(f"{path} is a Git LFS pointer, not the dataset. Run git lfs install and git lfs pull.")
    df = pd.read_csv(path)
    if "LABEL" not in df.columns:
        raise ValueError(f"{path.name}: missing LABEL column")
    if not set(df["LABEL"].unique()) <= {1, 2}:
        raise ValueError(f"{path.name}: unexpected label values")
    return df["LABEL"].to_numpy(), df.drop(columns="LABEL").to_numpy(float)


def robust_scale(X):
    med = np.median(X, axis=1, keepdims=True)
    scale = SCALE_K * np.median(np.abs(X - med), axis=1, keepdims=True)
    return (X - med) / scale, med, scale


def q(a, qs=(5, 25, 50, 75, 95)):
    a = np.asarray(a, float)
    a = a[~np.isnan(a)]
    return {str(k): round(float(v), 3) for k, v in zip(qs, np.percentile(a, qs))} if a.size else {}


# ---------------- A. uncertainty ----------------
def clopper_pearson(k, n, alpha=0.05):
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return round(lo, 3), round(hi, 3)


def uncertainty_tables():
    return {
        "recall_on_5_test_positives": {f"{k}/5": clopper_pearson(k, 5) for k in range(6)},
        "recall_on_37_pooled_cv_positives": {f"{k}/37": clopper_pearson(k, 37) for k in (15, 22, 30, 34, 37)},
        "false_positive_rate_on_565_test_negatives": {f"{k}/565": clopper_pearson(k, 565) for k in (0, 3, 10, 30)},
        "precision_if_TP_4_of_5": {f"TP4_FP{fp}": clopper_pearson(4, 4 + fp) for fp in (0, 2, 10, 30)},
        "distinct_recall_values_possible_on_test": 6,
    }


# ---------------- B. outliers ----------------
def longest_run(mask):
    out = np.zeros(mask.shape[0], int)
    cur = np.zeros(mask.shape[0], int)
    for j in range(mask.shape[1]):
        cur = np.where(mask[:, j], cur + 1, 0)
        out = np.maximum(out, cur)
    return out


def outlier_profile(X, rz):
    n, m = X.shape
    dev = X - np.median(X, axis=1, keepdims=True)
    ext = np.abs(rz) > 5
    calm = np.abs(rz) <= 3
    left = np.concatenate([np.ones((n, 1), bool), calm[:, :-1]], 1)
    right = np.concatenate([calm[:, 1:], np.ones((n, 1), bool)], 1)
    n_ext = ext.sum(1)
    iso_frac = np.where(n_ext > 0, (ext & left & right).sum(1) / np.maximum(n_ext, 1), np.nan)
    d2 = dev ** 2
    k = int(math.ceil(0.01 * m))
    top_share = np.sort(d2, axis=1)[:, -k:].sum(1) / d2.sum(1)
    lf_frac = uniform_filter1d(dev, size=301, axis=1, mode="nearest").var(1) / dev.var(1)
    return {
        "n_up5": (rz > 5).sum(1), "n_dn5": (rz < -5).sum(1),
        "iso_frac": iso_frac, "top1pct_var_share": top_share, "lowfreq_var_frac": lf_frac,
        "run_dn3": longest_run(rz < -3), "run_up3": longest_run(rz > 3),
    }


def summarize_outliers(y, X, prof):
    std = X.std(1)
    heavy = std > 1000
    out = {"n_heavy_std_gt_1000": int(heavy.sum()), "heavy_by_class": {c: int((heavy & (y == c)).sum()) for c in (1, 2)}}
    for name, mask in {"heavy": heavy, "normal": ~heavy}.items():
        out[name] = {k: q(v[mask]) for k, v in prof.items()}
    lf, ts = prof["lowfreq_var_frac"], prof["top1pct_var_share"]
    cat = np.where(lf > 0.5, "slow_trend_dominated", np.where(ts > 0.5, "few_points_dominated", "mixed"))
    out["heavy_heuristic_categories"] = {k: int(((cat == k) & heavy).sum()) for k in np.unique(cat)}
    for c in (1, 2):
        m = y == c
        out[f"class{c}_sustained_dip_run_below_-3sigma"] = q(prof["run_dn3"][m])
        out[f"class{c}_sustained_bump_run_above_+3sigma"] = q(prof["run_up3"][m])
        out[f"class{c}_frac_curves_with_dip_run>=10"] = round(float((prof["run_dn3"][m] >= 10).mean()), 3)
        out[f"class{c}_frac_curves_with_bump_run>=10"] = round(float((prof["run_up3"][m] >= 10).mean()), 3)
    return out, heavy, cat


def outlier_figure(X, rz, y, prof, heavy, cat, path):
    idx = {}
    hv = np.where(heavy & (y == 1))[0]
    idx["heaviest negative"] = int(hv[np.argmax(X[hv].std(1))])
    tr = hv[cat[hv] == "slow_trend_dominated"]
    if tr.size: idx["trend-dominated negative"] = int(tr[np.argmax(prof["lowfreq_var_frac"][tr])])
    fp = hv[cat[hv] == "few_points_dominated"]
    if fp.size: idx["few-points-dominated negative"] = int(fp[np.argmax(prof["top1pct_var_share"][fp])])
    hp = np.where(heavy & (y == 2))[0]
    if hp.size: idx["heavy positive"] = int(hp[0])
    fig, ax = plt.subplots(2, len(idx), figsize=(4.2 * len(idx), 6), squeeze=False)
    for j, (title, i) in enumerate(idx.items()):
        ax[0, j].plot(X[i], lw=0.6); ax[0, j].set_title(f"{title}\n(row {i}, label {y[i]})", fontsize=9)
        ax[0, j].set_ylabel("raw flux (unit not documented)"); ax[1, j].plot(np.clip(rz[i], -15, 15), lw=0.6, c="C1")
        ax[1, j].axhline(-3, ls="--", c="gray", lw=0.6); ax[1, j].set_ylabel("robust z (clipped ±15)")
        ax[1, j].set_xlabel("observation index (no timestamps in data)")
    fig.suptitle("Extreme-scale curves: raw vs robust-scaled (descriptive; not a physical classification)")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    return idx


# ---------------- C. similarity ----------------
def standardize(A):
    A = A.astype(np.float32); A = A - A.mean(1, keepdims=True)
    n = np.linalg.norm(A, axis=1, keepdims=True)
    return A / np.where(n == 0, 1, n)


def representations(rz):
    clipped = np.clip(rz, -10, 10)
    hp = clipped - uniform_filter1d(clipped, size=101, axis=1, mode="nearest")
    return {"clipped10": standardize(clipped), "highpass": standardize(hp)}


def lag_corr(a, b, max_lag=100):
    m = len(a); f = np.fft.rfft(a, 2 * m) * np.conj(np.fft.rfft(b, 2 * m)); cc = np.fft.irfft(f, 2 * m)
    lags = list(range(-max_lag, max_lag + 1)); vals = [cc[l % (2 * m)] for l in lags]
    i = int(np.argmax(np.abs(vals))); return float(vals[max_lag]), float(vals[i]), lags[i]  # vals[max_lag] is lag 0


def similarity(ytr, yte, rtr, rte):
    out = {}
    pos = np.where(ytr == 2)[0]
    for name in rtr:
        A, B = rtr[name], rte[name]
        C = A @ A.T; np.fill_diagonal(C, -np.inf)
        nn = C.max(1); nn_idx = C.argmax(1)
        P = C[np.ix_(pos, pos)]
        iu = np.triu_indices(len(pos), 1); order = np.argsort(-P[iu])[:5]
        top = [{"rows": [int(pos[iu[0][o]]), int(pos[iu[1][o]])], "corr": round(float(P[iu][o]), 3)} for o in order]
        z0, zmax, lag = lag_corr(A[top[0]["rows"][0]], A[top[0]["rows"][1]])
        Cc = C.copy(); np.fill_diagonal(Cc, 1.0)
        comps = {}
        for tau in (0.8, 0.9, 0.95):
            nc, lab = connected_components(csr_matrix(Cc > tau), directed=False)
            sizes = np.bincount(lab); multi = np.where(sizes > 1)[0]
            comps[str(tau)] = {
                "n_multi_member_groups": int(len(multi)),
                "largest_group": int(sizes.max()),
                "curves_in_multi_groups": int(sizes[multi].sum()),
                "groups_with_positive": int(len({lab[p] for p in pos if sizes[lab[p]] > 1})),
                "groups_mixing_classes": int(sum(len(set(ytr[lab == g])) > 1 for g in multi)),
            }
        Ct = B @ A.T; tmax = Ct.max(1); targ = Ct.argmax(1)
        out[name] = {
            "train_nn_corr_by_class": {str(c): q(nn[ytr == c]) for c in (1, 2)},
            "positives_whose_nearest_train_neighbour_is_positive": int((ytr[nn_idx[pos]] == 2).sum()),
            "positives_total": int(len(pos)), "chance_expected_fraction_positive_neighbour": round(len(pos) / (len(ytr) - 1), 4),
            "top5_positive_pairs": top,
            "top_pair_corr_zero_lag_vs_best_lag_within_100": {"zero_lag": round(z0, 3), "best": round(zmax, 3), "lag": lag},
            "connected_groups_by_threshold": comps,
            "test_vs_train_max_corr": q(tmax),
            "test_curves_with_train_neighbour_gt_0.9": int((tmax > 0.9).sum()),
            "test_positives_nearest_train": [
                {"test_row": int(i), "corr": round(float(tmax[i]), 3), "neighbour_label": int(ytr[targ[i]])} for i in np.where(yte == 2)[0]],
        }
    return out


def similarity_figure(rz, y, reps, sim, path):
    r = sim["clipped10"]["top5_positive_pairs"][0]["rows"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(np.clip(rz[r[0]], -10, 10), lw=0.6, label=f"row {r[0]}"); ax[0].plot(np.clip(rz[r[1]], -10, 10), lw=0.6, label=f"row {r[1]}", alpha=0.7)
    ax[0].set_title(f"Most correlated positive pair (corr={sim['clipped10']['top5_positive_pairs'][0]['corr']})"); ax[0].legend()
    ax[0].set_xlabel("observation index"); ax[0].set_ylabel("robust z (clipped ±10)")
    A = reps["highpass"]; C = A @ A.T; np.fill_diagonal(C, -np.inf); nn = C.max(1)
    for c, col in ((1, "C0"), (2, "C3")):
        ax[1].hist(nn[y == c], bins=40, alpha=0.6, density=True, color=col, label=f"label {c}")
    ax[1].set_title("Nearest-neighbour correlation within train\n(high-passed curves)"); ax[1].set_xlabel("max correlation with any other train curve"); ax[1].set_ylabel("density"); ax[1].legend()
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


# ---------------- F. single-feature separability (descriptive, no fitting) ----------------
def auc_pos(is_pos, v):
    r = rankdata(v); n1 = is_pos.sum(); n0 = len(v) - n1
    return (r[is_pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def single_feature_aucs(y, X, rz, prof):
    mad = np.median(np.abs(X - np.median(X, 1, keepdims=True)), 1)
    return y, {
        "p2p_ratio (median|diff| / MAD)": np.median(np.abs(np.diff(X, axis=1)), 1) / mad,
        "log10 robust scale": np.log10(SCALE_K * mad),
        "std / robust scale": X.std(1) / (SCALE_K * mad),
        "skew of clipped robust z": skew(np.clip(rz, -10, 10), axis=1),
        "low-frequency variance fraction": prof["lowfreq_var_frac"],
        "top-1% variance share": prof["top1pct_var_share"],
        "longest run below -3 sigma": prof["run_dn3"],
        "longest run above +3 sigma": prof["run_up3"],
        "points above +5 sigma": prof["n_up5"], "points below -5 sigma": prof["n_dn5"],
    }


# ---------------- D. ordering ----------------
def ordering_demo(y):
    n_pos = int((y == 2).sum()); n = len(y)
    ranks = rankdata(-np.arange(n)); pos = y == 2
    auc = (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * (n - n_pos))
    cut = int(0.8 * n)
    rng = np.random.default_rng(SEED); p = rng.permutation(np.where(pos)[0])
    return {
        "AUC_of_rule_score=-row_index_(no_model_no_flux)": round(float(auc), 4),
        "positives_in_unshuffled_last_20pct_holdout": int((y[cut:] == 2).sum()),
        "positives_in_unshuffled_first_80pct_train": int((y[:cut] == 2).sum()),
        "positives_per_fold_if_stratified_5fold": [len(a) for a in np.array_split(p, 5)],
    }


# ---------------- E. injection-recovery ----------------
def process(method, y):
    if method == "zscore": return (y - y.mean()) / y.std()
    med = np.median(y); z = (y - med) / (SCALE_K * np.median(np.abs(y - med)))
    if method == "robust": return z
    if method == "robust_clip_sym5": return np.clip(z, -5, 5)
    if method == "robust_clip_sym10": return np.clip(z, -10, 10)
    if method == "robust_clip_upper5_only": return np.minimum(z, 5)
    if method.startswith("robust_sg"): return savgol_filter(z, int(method.split("sg")[1]), 3, mode="interp")
    raise ValueError(method)


METHODS = ["zscore", "robust", "robust_clip_sym5", "robust_clip_sym10", "robust_clip_upper5_only", "robust_sg11", "robust_sg31", "robust_sg101"]


def injection_test(X, y):
    rng = np.random.default_rng(SEED)
    neg = np.where(y == 1)[0]; heavy = neg[X[neg].std(1) > 1000]; normal = neg[X[neg].std(1) <= 1000]
    chosen = {"normal": rng.choice(normal, 150, replace=False), "heavy": rng.choice(heavy, 150, replace=False)}
    rows = []
    for grp, idxs in chosen.items():
        for i in idxs:
            x = X[i]; scale = SCALE_K * np.median(np.abs(x - np.median(x)))
            for width in (5, 15, 40):
                start = int(rng.integers(300, 2800 - width))
                for depth in (3, 6, 12):
                    yv = x.copy(); yv[start:start + width] -= depth * scale
                    inm = np.zeros(len(x), bool); inm[start:start + width] = True
                    far = np.ones(len(x), bool); far[max(0, start - width):start + 2 * width] = False
                    for m in METHODS:
                        p = process(m, yv)
                        d = np.median(p[far]) - np.median(p[inm])
                        noise = SCALE_K * np.median(np.abs(p[far] - np.median(p[far])))
                        rows.append((grp, m, width, depth, d, d / noise if noise > 0 else np.nan))
    df = pd.DataFrame(rows, columns=["group", "method", "width", "depth", "proc_depth", "snr"])
    agg = df.groupby(["group", "method", "width", "depth"]).agg(proc_depth=("proc_depth", "median"), snr=("snr", "median")).reset_index()
    agg["retention_vs_injected"] = agg["proc_depth"] / agg["depth"]
    return agg


def injection_figure(agg, path):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    sub = agg[(agg.group == "normal") & (agg.depth == 6) & (agg.method != "zscore")]
    for m, g in sub.groupby("method"): ax[0].plot(g.width, g.retention_vs_injected, marker="o", label=m)
    ax[0].set_xscale("log"); ax[0].set_xlabel("injected dip duration (points)"); ax[0].set_ylabel("processed depth / injected depth (1 = preserved)")
    ax[0].set_title("Synthetic 6-sigma dip, normal-scale curves"); ax[0].legend(fontsize=7)
    sub = agg[(agg.method.isin(["zscore", "robust"])) & (agg.depth == 6) & (agg.width == 15)]
    piv = sub.pivot(index="method", columns="group", values="proc_depth")
    piv.plot.bar(ax=ax[1]); ax[1].set_ylabel("dip depth in normalised input units"); ax[1].set_title("Same injected dip (6 robust-sigma, 15 pts):\nz-score vs robust scaling"); ax[1].set_yscale("log"); ax[1].tick_params(axis="x", rotation=0)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", type=Path, default=ROOT / "Data" / "Raw")
    ap.add_argument("--report-dir", type=Path, default=ROOT / "Reports"); a = ap.parse_args()
    (a.report_dir / "Evaluation").mkdir(parents=True, exist_ok=True); (a.report_dir / "Figures").mkdir(parents=True, exist_ok=True)
    ytr, Xtr = load(a.data_dir / "exoTrain.csv"); yte, Xte = load(a.data_dir / "exoTest.csv")
    rztr, _, _ = robust_scale(Xtr); rzte, _, _ = robust_scale(Xte)
    rep = {"A_uncertainty": uncertainty_tables()}
    prof = outlier_profile(Xtr, rztr)
    rep["B_outliers_train"], heavy, cat = summarize_outliers(ytr, Xtr, prof)
    rep["B_gallery_rows"] = outlier_figure(Xtr, rztr, ytr, prof, heavy, cat, a.report_dir / "Figures" / "p1_outlier_gallery.png")
    rtr, rte = representations(rztr), representations(rzte)
    rep["C_similarity"] = similarity(ytr, yte, rtr, rte)
    similarity_figure(rztr, ytr, rtr, rep["C_similarity"], a.report_dir / "Figures" / "p1_similarity.png")
    rep["D_ordering"] = {"train": ordering_demo(ytr), "test": ordering_demo(yte)}
    _, ftr = single_feature_aucs(ytr, Xtr, rztr, prof)
    _, fte = single_feature_aucs(yte, Xte, rzte, outlier_profile(Xte, rzte))
    rep["F_single_feature_AUC_(0.5=none; direction NOT flipped)"] = {
        k: {"train": round(float(auc_pos(ytr == 2, ftr[k])), 3), "test": round(float(auc_pos(yte == 2, fte[k])), 3)} for k in ftr}
    ratio = Xtr.std(1) / (SCALE_K * np.median(np.abs(Xtr - np.median(Xtr, 1, keepdims=True)), 1))
    rep["G_std_over_robust_scale_train"] = {"all": q(ratio, (1, 5, 25, 50, 75, 95, 99)), "class2": q(ratio[ytr == 2], (5, 25, 50, 75, 95))}
    agg = injection_test(Xtr, ytr)
    rep["E_injection"] = agg.round(3).to_dict(orient="records")
    injection_figure(agg, a.report_dir / "Figures" / "p1_injection.png")
    (a.report_dir / "Evaluation" / "phase1_deep_review.json").write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps({k: v for k, v in rep.items() if k != "E_injection"}, indent=1, default=str))
    piv = agg[agg.depth.isin([3, 6])].pivot_table(index=["group", "depth", "width"], columns="method", values="retention_vs_injected")
    print("\nE. retention (processed depth / injected depth), medians:\n", piv.round(2).to_string())
    print("\nE. zscore processed depth (depth=6,w=15) vs robust:\n", agg[(agg.method.isin(["zscore", "robust"])) & (agg.depth == 6) & (agg.width == 15)].round(3).to_string())
    print("\nE. SNR medians (depth=6):\n", agg[agg.depth == 6].pivot_table(index=["group", "width"], columns="method", values="snr").round(1).to_string())


if __name__ == "__main__":
    main()
