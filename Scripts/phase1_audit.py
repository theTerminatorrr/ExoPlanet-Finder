"""Phase 1 audit: independent checks of phase1_deep_review.py + preprocessing comparison.

Read-only on raw data. Trains NO model. Writes reports/evaluation/phase1_audit.json.

Sections
  A  integrity: raw-file hashes must match the Phase 1 inspection
  B  cross-check: re-compute key numbers with independent implementations
  C  nearest-neighbour clustering of positives: permutation null, matched-control
     null (matched on scale / smoothness / low-frequency share), window sensitivity
  D  single-feature AUC inference: bootstrap CI + permutation p-values
  E  run-length statistics: dependence on temporal structure (shuffle control)
  F  injection-recovery comparison of preprocessing pipelines (SYNTHETIC dips added
     to real negatives; a diagnostic of the preprocessing, not a dataset property)
  G  CV design verification (fold composition, group splitting)

Seeds: one SeedSequence(SEED) is spawned into one independent generator per
section, so changing or reordering one section never changes another's draws.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import savgol_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import mannwhitneyu, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase1_deep_review as dr  # noqa: E402  (reused loaders; cross-checked in section B)

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
K = 1.4826
EXPECTED_SHA256 = {
    "exoTrain.csv": "6f04167636d2fcdce44af6fd5cbef359d8af033ce8457d8c8e917fdb822e044c",
    "exoTest.csv": "0b9f9aabcaf4058fd38d99431e61e29eeb031d5073c3b74f6139a917356bd163",
}
SECTIONS = ["B", "C_null", "C_matched", "D_boot", "D_perm", "E_shuffle", "F_inject", "G_cv"]
RNG = {n: np.random.default_rng(s) for n, s in zip(SECTIONS, np.random.SeedSequence(SEED).spawn(len(SECTIONS)))}


def r3(x):
    return round(float(x), 3)


# ---------------------------------------------------------------- A
def integrity(data_dir: Path):
    out = {}
    for name, want in EXPECTED_SHA256.items():
        h = hashlib.sha256()
        with (data_dir / name).open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        out[name] = h.hexdigest() == want
    if not all(out.values()):
        raise RuntimeError(f"Raw data differs from the files inspected in Phase 1: {out}")
    return out


# ---------------------------------------------------------------- helpers
def standardize(A):
    A = A.astype(np.float32)
    A = A - A.mean(1, keepdims=True)
    n = np.linalg.norm(A, axis=1, keepdims=True)
    return A / np.where(n == 0, 1, n)


def hp_rep(rz, window):
    c = np.clip(rz, -10, 10)
    return c if window == 0 else c - uniform_filter1d(c, size=window, axis=1, mode="nearest")


def nn_index(A):
    C = A @ A.T
    np.fill_diagonal(C, -np.inf)
    return C.argmax(1), C


def auc_fast(p, n):
    ns = np.sort(n)
    lo, hi = np.searchsorted(ns, p, "left"), np.searchsorted(ns, p, "right")
    return float(((lo + hi) / 2 / len(ns)).mean())


# ---------------------------------------------------------------- B
def crosscheck(X, y, rz, prof_p2p):
    rng = RNG["B"]
    out = {}
    # (1) MAD: numpy vs pandas on 50 random rows
    rows = rng.choice(len(X), 50, replace=False)
    df = pd.DataFrame(X[rows])
    mad_pd = df.sub(df.median(axis=1), axis=0).abs().median(axis=1).to_numpy()
    mad_np = np.median(np.abs(X[rows] - np.median(X[rows], 1, keepdims=True)), 1)
    out["mad_numpy_vs_pandas_max_abs_diff"] = float(np.abs(mad_pd - mad_np).max())
    out["all_train_mad_positive"] = bool((np.median(np.abs(X - np.median(X, 1, keepdims=True)), 1) > 0).all())
    # (2) AUC: rank formula vs Mann-Whitney U vs searchsorted
    pos = y == 2
    a_rank = dr.auc_pos(pos, prof_p2p)
    a_u = mannwhitneyu(prof_p2p[pos], prof_p2p[~pos]).statistic / (pos.sum() * (~pos).sum())
    a_fast = auc_fast(prof_p2p[pos], prof_p2p[~pos])
    out["auc_p2p_rank_vs_mannwhitney_vs_searchsorted"] = [r3(a_rank), r3(a_u), r3(a_fast)]
    # (3) pair correlation: float32 matmul vs float64 np.corrcoef
    c = np.clip(rz, -10, 10)
    out["pair_14_30_corr_float64"] = r3(np.corrcoef(c[14], c[30])[0, 1])
    # (4) nearest-neighbour count (window 101): float32 matmul vs float64 corrcoef
    H = hp_rep(rz, 101)
    nn32, _ = nn_index(standardize(H))
    C64 = np.corrcoef(H.astype(np.float64))
    np.fill_diagonal(C64, -np.inf)
    nn64 = C64.argmax(1)
    p = np.where(pos)[0]
    out["pos_to_pos_nn_count_float32_vs_float64"] = [int((y[nn32[p]] == 2).sum()), int((y[nn64[p]] == 2).sum())]
    out["nn_index_agreement_float32_vs_float64"] = r3((nn32 == nn64).mean())
    return out


# ---------------------------------------------------------------- C
def clustering_tests(X, y, rz, prof):
    n, pos = len(y), np.where(y == 2)[0]
    inS_pos = np.zeros(n, bool)
    inS_pos[pos] = True
    out = {"window_sensitivity": {}}
    nn101 = None
    for w in (0, 51, 101, 201, 401):
        nn, _ = nn_index(standardize(hp_rep(rz, w)))
        out["window_sensitivity"][str(w) if w else "no_highpass"] = int(inS_pos[nn[pos]].sum())
        if w == 101:
            nn101 = nn
    obs = int(inS_pos[nn101[pos]].sum())
    rng = RNG["C_null"]
    null = np.array([np.isin(nn101[s], s).sum() for s in (rng.choice(n, len(pos), replace=False) for _ in range(2000))])
    out["observed_pos_to_pos_nn_window101"] = obs
    out["null_random_37_sets"] = {"mean": r3(null.mean()), "p95": float(np.percentile(null, 95)), "max": int(null.max()),
                                  "p_value": r3((1 + (null >= obs).sum()) / (1 + len(null)))}
    # matched control on scale, smoothness, low-frequency share
    mad = np.median(np.abs(X - np.median(X, 1, keepdims=True)), 1)
    feats = np.column_stack([np.log10(K * mad),
                             np.median(np.abs(np.diff(X, axis=1)), 1) / mad,
                             prof["lowfreq_var_frac"]])
    F = (feats - feats.mean(0)) / feats.std(0)
    neg = np.where(y == 1)[0]
    rng = RNG["C_matched"]
    counts, first = [], None
    for _ in range(300):
        used = np.zeros(n, bool)
        chosen = []
        for p in rng.permutation(pos):
            cand = neg[~used[neg]]
            d = np.linalg.norm(F[cand] - F[p], axis=1)
            j = cand[rng.choice(np.argsort(d)[:5])]
            used[j] = True
            chosen.append(j)
        chosen = np.array(chosen)
        counts.append(int(np.isin(nn101[chosen], chosen).sum()))
        first = chosen if first is None else first
    counts = np.array(counts)
    out["matched_control_on_scale_smoothness_lowfreq"] = {
        "draws": 300, "mean": r3(counts.mean()), "p95": float(np.percentile(counts, 95)), "max": int(counts.max()),
        "frac_draws_ge_observed": r3((counts >= obs).mean()),
        "matching_check_AUC_pos_vs_first_matched_set(0.5=balanced)": [
            r3(dr.auc_pos(np.r_[np.ones(len(pos), bool), np.zeros(len(first), bool)], np.r_[feats[pos, j], feats[first, j]]))
            for j in range(3)]}
    return out


# ---------------------------------------------------------------- D
def auc_inference(ytr, ftr, yte, fte):
    pos_tr, pos_te = ytr == 2, yte == 2
    out = {}
    rb, rp = RNG["D_boot"], RNG["D_perm"]
    names = list(ftr)
    Rtr = np.column_stack([dr.rankdata(ftr[k]) for k in names])
    Rte = np.column_stack([dr.rankdata(fte[k]) for k in names])
    n1, n0 = pos_tr.sum(), (~pos_tr).sum()
    m1, m0 = pos_te.sum(), (~pos_te).sum()
    obs_tr = np.array([(Rtr[pos_tr, j].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) for j in range(len(names))])
    obs_te = np.array([(Rte[pos_te, j].sum() - m1 * (m1 + 1) / 2) / (m1 * m0) for j in range(len(names))])

    def perm_p(R, n1_, n0_, obs, draws):
        N = R.shape[0]
        cnt = np.zeros(R.shape[1])
        for _ in range(draws):
            s = rp.choice(N, n1_, replace=False)
            a = (R[s].sum(0) - n1_ * (n1_ + 1) / 2) / (n1_ * n0_)
            cnt += np.abs(a - 0.5) >= np.abs(obs - 0.5) - 1e-12
        return (1 + cnt) / (1 + draws)

    p_tr = perm_p(Rtr, n1, n0, obs_tr, 5000)
    p_te = perm_p(Rte, m1, m0, obs_te, 20000)
    for j, k in enumerate(names):
        pos_v, neg_v = ftr[k][pos_tr], ftr[k][~pos_tr]
        boots = [auc_fast(rb.choice(pos_v, n1), rb.choice(neg_v, n0)) for _ in range(1000)]
        out[k] = {"train_auc": r3(obs_tr[j]), "train_ci95": [r3(np.percentile(boots, 2.5)), r3(np.percentile(boots, 97.5))],
                  "train_perm_p": r3(p_tr[j]), "test_auc": r3(obs_te[j]), "test_perm_p": r3(p_te[j]),
                  "same_direction": bool((obs_tr[j] - 0.5) * (obs_te[j] - 0.5) > 0)}
    out["_note"] = "5000 (train) / 20000 (test) label permutations; 1000 bootstrap resamples; 10 features -> Bonferroni 0.005"
    return out


# ---------------------------------------------------------------- E
def run_length_confound(y, rz, prof):
    c = np.clip(rz, -10, 10)
    h = c - uniform_filter1d(c, size=101, axis=1, mode="nearest")
    h = h - h.mean(1, keepdims=True)
    ac1 = (h[:, 1:] * h[:, :-1]).sum(1) / (h ** 2).sum(1)
    sh = RNG["E_shuffle"].permuted(rz, axis=1)
    run_sh = dr.longest_run(sh < -3)
    up_sh = dr.longest_run(sh > 3)
    res = {"spearman_run_dn3_vs_lag1_autocorr_all_train": r3(spearmanr(prof["run_dn3"], ac1).statistic),
           "lag1_autocorr_AUC_pos_vs_neg": r3(dr.auc_pos(y == 2, ac1)),
           "lag1_autocorr_median": {str(cl): r3(np.median(ac1[y == cl])) for cl in (1, 2)}}
    for cl in (1, 2):
        m = y == cl
        res[f"class{cl}_frac_dip_run>=10"] = {"original": r3((prof["run_dn3"][m] >= 10).mean()), "points_shuffled": r3((run_sh[m] >= 10).mean())}
        res[f"class{cl}_frac_bump_run>=10"] = {"original": r3((prof["run_up3"][m] >= 10).mean()), "points_shuffled": r3((up_sh[m] >= 10).mean())}
    return res


# ---------------------------------------------------------------- F
_STATE = {"method": None}
DEGENERATE = {}  # method -> number of times MAD was 0 and std was used instead


def rescale(z):
    """Re-scale by MAD. If MAD is exactly 0 (e.g. a noise-free monotone curve whose running
    median equals the data), fall back to std and COUNT the event so it is never hidden."""
    m = np.median(z)
    s = K * np.median(np.abs(z - m))
    if s == 0:
        DEGENERATE[_STATE["method"]] = DEGENERATE.get(_STATE["method"], 0) + 1
        s = z.std()
        if s == 0:
            return z - m
    return (z - m) / s


def polytrend(z, order, n_iter=3):
    x = np.linspace(-1, 1, len(z))
    mask = np.ones(len(z), bool)
    tr = np.zeros_like(z)
    for _ in range(n_iter):
        tr = np.polyval(np.polyfit(x[mask], z[mask], order), x)
        r = z - tr
        s = K * np.median(np.abs(r[mask] - np.median(r[mask])))
        new = np.abs(r) < 3 * s
        if new.sum() < order + 2:
            break
        mask = new
    return tr


def proc(method, y):
    """Return (p_orig, p_final). p_orig is in ORIGINAL robust-sigma units (before any
    re-scaling) so that dip retention is comparable; p_final is the network input."""
    _STATE["method"] = method
    if method == "zscore":
        p = (y - y.mean()) / y.std()
        return None, p
    med = np.median(y)
    z = (y - med) / (K * np.median(np.abs(y - med)))
    if method == "robust":
        return z, z
    if method.startswith("robust_clip_sym"):
        p = np.clip(z, -float(method[15:]), float(method[15:]))
        return p, p
    if method == "robust_clip_up5":
        p = np.minimum(z, 5)
        return p, p
    if method.startswith("robust_sg"):
        p = savgol_filter(z, int(method[9:]), 3)
        return p, p
    if method.startswith("robust_med"):
        d = z - median_filter(z, size=int(method[10:]), mode="reflect")
        return d, rescale(d)
    if method.startswith("robust_poly"):
        d = z - polytrend(z, int(method[11:]))
        return d, rescale(d)
    if method == "candB_med301_clipup5":
        d = z - median_filter(z, size=301, mode="reflect")
        return d, np.minimum(rescale(d), 5)
    if method == "candC_poly3_clipup5":
        d = z - polytrend(z, 3)
        return d, np.minimum(rescale(d), 5)
    if method == "candB_med301_sg11_clipup5":
        d = savgol_filter(z - median_filter(z, size=301, mode="reflect"), 11, 3)
        return d, np.minimum(rescale(d), 5)
    raise ValueError(method)


METHODS = ["zscore", "robust", "robust_clip_sym5", "robust_clip_sym10", "robust_clip_up5", "robust_sg11", "robust_sg31",
           "robust_med101", "robust_med301", "robust_poly3", "robust_poly5",
           "candB_med301_clipup5", "candC_poly3_clipup5", "candB_med301_sg11_clipup5"]
WIDTHS, DEPTHS = (5, 15, 40, 100), (3, 6, 12)


def injection(X, y):
    rng = RNG["F_inject"]
    neg = np.where(y == 1)[0]
    heavy_m = X[neg].std(1) > 1000
    groups = {"normal": rng.choice(neg[~heavy_m], 100, replace=False), "heavy": rng.choice(neg[heavy_m], 100, replace=False)}
    rows, trend = [], []
    for g, idxs in groups.items():
        for i in idxs:
            x = X[i]
            s0 = K * np.median(np.abs(x - np.median(x)))
            for m in METHODS:  # trend burden on the un-injected curve
                p = proc(m, x)[1]
                trend.append((g, m, float(uniform_filter1d(p - np.median(p), 301, mode="nearest").var() / p.var())))
            for w in WIDTHS:
                st = int(rng.integers(350, 2750 - w))
                inm = np.zeros(len(x), bool)
                inm[st:st + w] = True
                far = np.ones(len(x), bool)
                far[max(0, st - w):st + 2 * w] = False
                ring = np.zeros(len(x), bool)
                ring[st - w:st] = True
                ring[st + w:st + 2 * w] = True
                for d in DEPTHS:
                    yv = x.copy()
                    yv[st:st + w] -= d * s0
                    for m in METHODS:
                        po, pf = proc(m, yv)
                        noise = K * np.median(np.abs(pf[far] - np.median(pf[far])))
                        dep_f = np.median(pf[ring]) - np.median(pf[inm])
                        ret = (np.median(po[ring]) - np.median(po[inm])) / d if po is not None else np.nan
                        rows.append((g, m, w, d, ret, dep_f, dep_f / noise if noise > 0 else np.nan))
    df = pd.DataFrame(rows, columns=["group", "method", "width", "depth", "retention", "depth_input_units", "snr"])
    agg = df.groupby(["group", "method", "width", "depth"]).agg(
        ret_med=("retention", "median"), ret_q25=("retention", lambda s: s.quantile(.25)), ret_q75=("retention", lambda s: s.quantile(.75)),
        dep_med=("depth_input_units", "median"), dep_q25=("depth_input_units", lambda s: s.quantile(.25)), dep_q75=("depth_input_units", lambda s: s.quantile(.75)),
        snr_med=("snr", "median"), snr_q25=("snr", lambda s: s.quantile(.25)), snr_q75=("snr", lambda s: s.quantile(.75))).reset_index()
    tb = pd.DataFrame(trend, columns=["group", "method", "lowfreq_frac"]).groupby(["group", "method"]).lowfreq_frac.median().reset_index()
    return agg, tb, dict(DEGENERATE)


# ---------------------------------------------------------------- G
def cv_design(X, y, rz):
    from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold
    out = {}
    Xd = np.zeros((len(y), 1))
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    per_fold, once = [], True
    seen = np.zeros((5, len(y)), int)
    for k, (tr, va) in enumerate(rskf.split(Xd, y)):
        per_fold.append(int((y[va] == 2).sum()))
        seen[k // 5, va] += 1
        assert not set(tr) & set(va)
    out["positives_per_validation_fold_5x5"] = per_fold
    out["each_curve_validated_exactly_once_per_repeat"] = bool((seen == 1).all())
    out["training_set_overlap_between_two_5fold_trainings"] = 0.75  # (3/5)/(4/5)
    # group structure
    pos = y == 2
    group_info = {}
    for name, w in (("highpass101", 101), ("clipped10", 0)):
        A = standardize(hp_rep(rz, w))
        C = A @ A.T
        for tau in (0.9,):
            nc, lab = connected_components(csr_matrix(C > tau), directed=False)
            sizes = np.bincount(lab)
            multi = np.where(sizes > 1)[0]
            split = []
            for k, (tr, va) in enumerate(rskf.split(Xd, y)):
                if k % 5 == 0:
                    fold_of = np.empty(len(y), int)
                    f = 0
                fold_of[va] = f
                f += 1
                if k % 5 == 4:
                    split.append(int(sum(len(set(fold_of[lab == g])) > 1 for g in multi)))
            group_info[f"{name}_tau{tau}"] = {"multi_member_groups": int(len(multi)), "curves_in_groups": int(sizes[multi].sum()),
                                              "groups_containing_a_positive": int(len({lab[p] for p in np.where(pos)[0] if sizes[lab[p]] > 1})),
                                              "groups_split_across_folds_per_repeat_plain_stratified": split}
            if name == "highpass101" or name == "clipped10":
                groups = lab
                sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
                pf, split_g = [], 0
                for tr, va in sgk.split(Xd, y, groups):
                    pf.append(int((y[va] == 2).sum()))
                    split_g += int(sum(len(set(lab[va]) & set(lab[tr])) for _ in [0]))
                group_info[f"{name}_tau{tau}"]["StratifiedGroupKFold_positives_per_fold"] = pf
                group_info[f"{name}_tau{tau}"]["StratifiedGroupKFold_groups_shared_between_train_and_val"] = split_g
    out["groups"] = group_info
    return out


# ---------------------------------------------------------------- H
def extras(Xte, ytr, rztr):
    """Gap-closing checks: zero-MAD in test, hub structure of positive neighbours, versions."""
    import platform
    import scipy, sklearn, matplotlib  # noqa: E401
    from collections import Counter
    nn, _ = nn_index(standardize(hp_rep(rztr, 101)))
    pos = np.where(ytr == 2)[0]
    tgt = nn[pos]
    tp = tgt[ytr[tgt] == 2]
    cnt = Counter(tp.tolist())
    mutual = sum(1 for q in pos if ytr[nn[q]] == 2 and nn[nn[q]] == q) // 2
    mad_te = np.median(np.abs(Xte - np.median(Xte, 1, keepdims=True)), 1)
    return {"test_all_mad_positive": bool((mad_te > 0).all()), "pos_to_pos_nn_links": int(len(tp)),
            "distinct_positive_targets": len(cnt), "max_in_degree": max(cnt.values()), "mutual_positive_pairs": int(mutual),
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                         "pandas": pd.__version__, "sklearn": sklearn.__version__, "matplotlib": matplotlib.__version__}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT / "Data" / "Raw")
    ap.add_argument("--report-dir", type=Path, default=ROOT / "Reports")
    a = ap.parse_args()
    (a.report_dir / "Evaluation").mkdir(parents=True, exist_ok=True)
    rep = {"A_integrity_hashes_match_phase1": integrity(a.data_dir)}
    ytr, Xtr = dr.load(a.data_dir / "exoTrain.csv")
    yte, Xte = dr.load(a.data_dir / "exoTest.csv")
    rztr, _, _ = dr.robust_scale(Xtr)
    rzte, _, _ = dr.robust_scale(Xte)
    prof = dr.outlier_profile(Xtr, rztr)
    proft = dr.outlier_profile(Xte, rzte)
    _, ftr = dr.single_feature_aucs(ytr, Xtr, rztr, prof)
    _, fte = dr.single_feature_aucs(yte, Xte, rzte, proft)
    print("B"); rep["B_crosscheck"] = crosscheck(Xtr, ytr, rztr, ftr["p2p_ratio (median|diff| / MAD)"])
    print("C"); rep["C_clustering"] = clustering_tests(Xtr, ytr, rztr, prof)
    print("D"); rep["D_auc_inference"] = auc_inference(ytr, ftr, yte, fte)
    print("E"); rep["E_run_length"] = run_length_confound(ytr, rztr, prof)
    print("G"); rep["G_cv_design"] = cv_design(Xtr, ytr, rztr)
    print("H"); rep["H_extras"] = extras(Xte, ytr, rztr)
    print("F"); agg, tb, degen = injection(Xtr, ytr)
    rep["F_degenerate_MAD_fallback_events_by_method"] = degen
    rep["F_injection"] = agg.round(3).to_dict(orient="records")
    rep["F_trend_burden_median_lowfreq_frac"] = tb.round(3).to_dict(orient="records")
    (a.report_dir / "Evaluation" / "phase1_audit.json").write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps({k: v for k, v in rep.items() if not k.startswith("F_")}, indent=1, default=str))


if __name__ == "__main__":
    main()
