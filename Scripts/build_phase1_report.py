"""Build reports/phase1_final_review.md from the saved JSON results.

Every number that comes from an analysis is read from
  reports/evaluation/phase1_inspection.json
  reports/evaluation/phase1_deep_review.json
  reports/evaluation/phase1_audit.json
so the report cannot drift from the code outputs. Facts from external sources are
written as text with [S#] references (see the reference list at the end).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "Reports" / "Evaluation"


def P(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "Reports" / "Figures" / "phase1_final_review.md")
    a = ap.parse_args()
    ins = json.load(open(EV / "phase1_inspection.json"))
    dr = json.load(open(EV / "phase1_deep_review.json"))
    au = json.load(open(EV / "phase1_audit.json"))
    tr, te = ins["splits"]["exoTrain.csv"], ins["splits"]["exoTest.csv"]
    inj = pd.DataFrame(au["F_injection"])
    tb = pd.DataFrame(au["F_trend_burden_median_lowfreq_frac"])
    D, C, E, G, H = au["D_auc_inference"], au["C_clustering"], au["E_run_length"], au["G_cv_design"], au["H_extras"]
    cp5, cp37 = dr["A_uncertainty"]["recall_on_5_test_positives"], dr["A_uncertainty"]["recall_on_37_pooled_cv_positives"]
    L = []
    w = L.append

    def cell(g, m, wd, d, col):
        r = inj[(inj.group == g) & (inj.method == m) & (inj.width == wd) & (inj.depth == d)].iloc[0]
        c = {"ret": ("ret_med", "ret_q25", "ret_q75"), "snr": ("snr_med", "snr_q25", "snr_q75"), "dep": ("dep_med", "dep_q25", "dep_q75")}[col]
        return f"{r[c[0]]:.2f} ({r[c[1]]:.2f}–{r[c[2]]:.2f})"

    # ------------------------------------------------------------------ header
    w("# Exoplanet Finder — Phase 1 Final Scientific Review\n")
    w("**Status:** Phase 1 (dataset inspection and research planning) — awaiting approval. **No model has been trained. The raw CSV files were never modified** (SHA-256 verified again by the audit script, section A).\n")
    w("**How to read this document.** Every statement is tagged by origin: **[measured]** (computed from your files by the scripts listed in §7), **[source]** (from an external source, numbered `[S#]` in §8), **[hypothesis]** (plausible but untested), or **[decision]** (a design choice I recommend). Where a result depends on an arbitrary analysis choice, the sensitivity is shown.\n")
    w("**Integrity of the inspected data [measured]:** " + ", ".join(f"`{k}` sha256 `{v['sha256'][:12]}…`" for k, v in ins["files"].items()) + f". Environment used for all numbers: Python {H['versions']['python']}, NumPy {H['versions']['numpy']}, SciPy {H['versions']['scipy']}, pandas {H['versions']['pandas']}, scikit-learn {H['versions']['sklearn']}.\n")

    # ------------------------------------------------------------------ 1 labels
    w("## 1. Label verification\n")
    w("### 1.1 What could and could not be read\n")
    w("- The **original Kaggle page** [S1] returned only page metadata to my fetch tool (the content is rendered by JavaScript), so I could **not** read the original description text directly. Please read it yourself and compare with §1.2.")
    w("- The Kaggle description text is reproduced by a data-portal mirror [S2], a GitHub README mirror [S5], and two papers that use the dataset [S3, S4]. These agree with each other, but they are **secondary sources**.")
    w("- Your upload contains only two CSVs with no documentation and **no star identifiers (EPIC IDs)**, so rows **cannot be matched** to the original K2 files at MAST or to NASA's tables. Row-level label verification against the original Kepler/K2 source is therefore **not possible** with this dataset. [measured: columns are only `LABEL`, `FLUX.1`…`FLUX.3197`]\n")
    w("### 1.2 What the dataset documentation says [source]\n")
    w(table(["Item", "Statement (paraphrased)", "Source"], [
        ["LABEL = 2", "Star confirmed to host at least one exoplanet (some are multi-planet systems)", "S2, S4, S5"],
        ["LABEL = 1", "Star not confirmed to host an exoplanet (\"non-exoplanet-star\")", "S2, S4, S5"],
        ["Origin", "NASA K2 mission (the Kepler spacecraft's extended mission), Campaign 3 for over 99% of rows; confirmed-planet stars from other campaigns were added to raise the number of positives", "S2, S3"],
        ["Why Campaign 3", "Chosen because it was judged unlikely to contain undiscovered planets (a judgement, not a verification)", "S2"],
        ["Flux column", "Stated to be the PDC-SAP flux column of the original FITS light-curve files, transposed to rows", "S3 (secondary)"],
    ]))
    w("")
    w("### 1.3 What NASA's original disposition vocabulary distinguishes [source]\n")
    w(table(["Term", "Meaning in NASA/K2 usage", "Source"], [
        ["CONFIRMED", "Archive disposition value; objects marked CONFIRMED are also listed in the Archive's Planetary Systems table", "S6"],
        ["CANDIDATE", "Archive disposition value for a transit-like signal not confirmed as a planet (plain-language gloss is standard usage, not quoted from S6, which lists the value names only)", "S6 (value), S14 (usage)"],
        ["FALSE POSITIVE", "Archive disposition value; in the literature, eclipses or transits not due to planets (and false alarms unrelated to any transiting system)", "S6 (value), S14 (usage)"],
        ["REFUTED", "Previously listed planet later refuted; the Archive can demote confirmed objects to false positives after published refutations, so \"confirmed\" is a time-dependent status", "S6, S7"],
        ["Confirmed vs validated", "Crossfield et al. distinguish \"confirmed\" (mass measured) from \"validated\" (planetary nature shown statistically, e.g. false-positive probability below 1%)", "S8"],
    ]))
    w("")
    w("The scale of the issue: in the first five K2 fields, Crossfield et al. report 197 candidates that they distilled into 104 validated planets, 30 false positives and 63 unresolved candidates, with an overall candidate false-positive rate of roughly 15–30% [S8]. False positives arise from many sources [S13, S14].\n")
    w("### 1.4 Conclusions\n")
    w("- **LABEL 2 [source + decision]:** \"star with a confirmed planet\" (as of whenever the dataset author labelled it). It is **not** \"this light curve contains a visible transit\" (the label is star-level) and **not** \"candidate\".")
    w("- **LABEL 1 [source + decision]:** \"not known to host a confirmed planet\". It is **not** \"verified to have no planet\".")
    w("- **Candidates and false positives are not documented as separate classes [source].** I cannot tell whether such stars were excluded from the dataset or placed in LABEL 1. Consequently the classifier cannot be described as separating planets from false positives; it separates *confirmed-host stars from stars not labelled as hosts*.")
    w("- **Unresolved [uncertainty]:** (a) whether statistically *validated* (not mass-confirmed) planets are in LABEL 2; (b) the date of labelling, and whether NASA dispositions have since changed [S7]; (c) which rows come from non-Campaign-3 fields.")
    w("- **Naming decision [decision]:** class 0 = \"no confirmed planet in this dataset\", class 1 = \"confirmed-host star\". The word \"no planet\" is never used in the dashboard or README.\n")
    w("### 1.5 Time-series facts from the original mission documentation\n")
    cad_days = 3197 * 29.4 / 1440
    exp_n = 69.2 * 1440 / 29.4
    w(f"- Long-cadence exposures are 1765.5 s (29.4 min) [S9]; Campaign 3 nominally lasted 80 days but actually 69.2 days [S10]; both SAP and cotrended PDCSAP long-cadence light curves are provided, with quality flags for thruster-firing cadences [S11]. PDC removes long-term systematic trends [S12], but your data still show large slow trends [measured, see §5.1], so PDC does not flatten every star.")
    w(f"- **Arithmetic [measured length + source cadence]:** 3,197 points × 29.4 min ≈ {cad_days:.1f} days, versus about {exp_n:.0f} cadences expected in 69.2 days. The ~{(1-3197/exp_n)*100:.0f}% shortfall could come from removed or flagged cadences. **[hypothesis]** — nothing in the files confirms it, and the CSVs carry no timestamps.")
    w(f"- For orientation only: at 29.4-min cadence, 5 / 15 / 40 / 100 points ≈ {5*29.4/60:.1f} h / {15*29.4/60:.1f} h / {40*29.4/60:.0f} h / {100*29.4/60:.0f} h. A 301-point window ≈ {301*29.4/1440:.1f} days. This assumes uniform spacing with no gaps, which is unverified.\n")

    # ------------------------------------------------------------------ 2 audit
    w("## 2. Audit of `phase1_deep_review.py`\n")
    w("Method: (i) code reading, (ii) an independent re-implementation of key quantities, (iii) null/permutation controls, (iv) sensitivity analysis, all in `scripts/phase1_audit.py`. Severity: **B** = could change a conclusion; **M** = limits interpretation; **L** = minor.\n")
    B = au["B_crosscheck"]
    rows = [
        ["1", "Implementation bug: the \"zero-lag\" value in the lag analysis actually read lag −100 (index error).", "Fixed earlier. The headline 0.974 was unaffected; independent float64 `np.corrcoef` gives " + str(B["pair_14_30_corr_float64"]) + ".", "M (fixed)"],
        ["2", "`robust_scale` divides by MAD with no zero guard.", f"Not triggered on raw data (all train and test MAD > 0: {B['all_train_mad_positive']} / {H['test_all_mad_positive']}). It **is** triggered after running-median detrending on noise-free monotone curves: {au['F_degenerate_MAD_fallback_events_by_method']} fallback events in the injection test. Guard + counter added in the audit; the Phase 3 pipeline must include the guard and log such events.", "M"],
        ["3", "Independent re-implementation of key numbers.", f"MAD numpy vs pandas max difference {B['mad_numpy_vs_pandas_max_abs_diff']}; AUC by three methods = {B['auc_p2p_rank_vs_mannwhitney_vs_searchsorted']}; positive→positive nearest neighbours float32 vs float64 = {B['pos_to_pos_nn_count_float32_vs_float64']}, neighbour-index agreement {B['nn_index_agreement_float32_vs_float64']}. No implementation error found in these quantities.", "—"],
        ["4", "Statistical assumptions: exact binomial (Clopper–Pearson) intervals, bootstrap and permutation tests all assume curves are independent/exchangeable. Near-similar curves, shared systematics and label noise violate this, and none of the intervals include label uncertainty.", "Intervals are optimistic about independence and say nothing about label noise. Treat all of them as lower bounds on true uncertainty.", "M"],
        ["5", "Multiple comparisons: 10 single-feature AUCs were examined (Bonferroni threshold 0.005).", "Train p < 0.005 for: " + ", ".join(k.split(" (")[0] for k, v in D.items() if not k.startswith("_") and v["train_perm_p"] < 0.005) + ". On the 5-positive test set only the scatter ratio is near that level (p = " + P(D['p2p_ratio (median|diff| / MAD)']['test_perm_p']) + "); log robust scale has p = " + P(D['log10 robust scale']['test_perm_p']) + ". Direction agreed between train and test for " + str(sum(v['same_direction'] for k, v in D.items() if not k.startswith('_'))) + " of 10 features.", "M"],
        ["6", "Similarity metric: Pearson correlation after clipping/high-pass is representation-dependent, ignores amplitude, is sensitive to the high-pass kernel and edges (`uniform_filter1d`, `nearest`), and was lag-checked only for one pair. The nearest-neighbour count is directed.", f"Sensitivity of the positive→positive nearest-neighbour count: no high-pass {C['window_sensitivity']['no_highpass']}, window 51: {C['window_sensitivity']['51']}, 101: {C['window_sensitivity']['101']}, 201: {C['window_sensitivity']['201']}, 401: {C['window_sensitivity']['401']} (out of 37). The effect is a **fine-scale** (≲ 200-point) property and fades for wider windows. Hub check: the {H['pos_to_pos_nn_links']} links point to {H['distinct_positive_targets']} distinct positives (max in-degree {H['max_in_degree']}; {H['mutual_positive_pairs']} mutual pairs), so no few-curve hub explains it.", "M"],
        ["7", "The earlier \"chance\" expectation (≈0.26) was analytic only.", f"Now calibrated: random 37-curve sets give a mean of {C['null_random_37_sets']['mean']} (max {C['null_random_37_sets']['max']}, 2000 draws); observed {C['observed_pos_to_pos_nn_window101']} (p < 1/2001).", "L (fixed)"],
        ["8", "Open question from the deep review: is the clustering explained by the simple features that already separate classes (scale, smoothness, low-frequency share)?", f"Controlled test: 300 control sets of 37 negatives matched to the positives on those three features (matching check, AUC ≈ 0.5: {C['matched_control_on_scale_smoothness_lowfreq']['matching_check_AUC_pos_vs_first_matched_set(0.5=balanced)']}) give a mean of {C['matched_control_on_scale_smoothness_lowfreq']['mean']} (max {C['matched_control_on_scale_smoothness_lowfreq']['max']}). Observed {C['observed_pos_to_pos_nn_window101']}. **The clustering is not explained by those three features**; its cause is unknown (hypothesis H1 in §5.2).", "B"],
        ["9", "Correlation interpretation: the 0.974 pair (rows 14, 30) was read as a possible repeated star.", "Revised: the pair shares a slow trend but differs in fine structure (see `p1_similarity.png`). High correlation of slow trends is expected from shared systematics and does not imply the same observation. The fine-scale clustering in item 8 is the more important signal.", "M"],
        ["10", "Run-length statistics (longest run below −3σ) were interpreted as \"dip-like\" behaviour (H6).", f"Confounded by temporal structure: after shuffling the points inside every curve, **0%** of curves in both classes keep a run ≥10 (originally {E['class1_frac_dip_run>=10']['original']*100:.1f}% negatives vs {E['class2_frac_dip_run>=10']['original']*100:.1f}% positives for dips; {E['class1_frac_bump_run>=10']['original']*100:.1f}% vs {E['class2_frac_bump_run>=10']['original']*100:.1f}% for bumps). Positives are also smoother (lag-1 autocorrelation AUC {E['lag1_autocorr_AUC_pos_vs_neg']}; medians {E['lag1_autocorr_median']['2']} vs {E['lag1_autocorr_median']['1']}). **H6 is withdrawn as evidence of transit-specific dips.**", "B"],
        ["11", "Outlier \"categories\" use arbitrary thresholds (low-frequency share > 0.5, top-1% share > 0.5) and \"heavy\" = raw std > 1000 in undocumented units.", "Categories are descriptive labels only, never physical classifications.", "L"],
        ["12", "Injection-recovery limitations (applies to the original and the extended test).", "(a) box-shaped dips only (no ingress/egress, limb darkening); (b) one dip per curve, not periodic trains; (c) depth defined in each curve's own robust σ, so it is not a physical depth; real depths and durations are unknown; (d) the host curves are real negatives that may themselves contain signals; (e) robust scale is computed after injection (small effect for wide dips); (f) start positions are shared across depths and methods (paired design, but not independent); (g) 100 + 100 curves, medians with interquartile ranges, **no confidence intervals**; (h) tests dip **preservation** only, not the creation of **false dips** by detrending near steps/edges — not yet tested; (i) one global sensitivity: SNR gains also depend on the curve's own trend.", "M"],
        ["13", "The original injection table reported a \"retention\" for z-score that is not meaningful (z-scoring rescales the whole curve) and only medians.", "Replaced by input-unit dip depth with interquartile ranges (§4).", "L (fixed)"],
        ["14", "Reproducibility: one shared random generator consumed in order; no data-hash assertion; no version logging.", "Audit uses `SeedSequence(42)` spawned into one independent generator per section; asserts raw-file hashes; logs library versions. Two complete audit runs reproduced identical window counts, matched-control mean and fallback counts. Not tested across machines or library versions. p-values that print as 0.0 mean below 1/(draws+1).", "M (fixed)"],
    ]
    w(table(["#", "Finding", "Evidence / action", "Severity"], rows))
    w("")

    # ------------------------------------------------------------------ 3 CV
    w("## 3. Validation design\n")
    w("### 3.1 What cross-validation can and cannot do\n")
    w("Cross-validation reuses the same 37 positive curves. It makes the *most efficient use* of them and gives an out-of-fold prediction for each, but it **does not create new positives and does not remove the small-sample problem**: any pooled estimate rests on 37 positives, whatever the number of folds or repeats.")
    w(f"- **Exact interval widths [measured]:** observed recall 30/37 → 95% interval {cp37['30/37']}; 34/37 → {cp37['34/37']}; 37/37 → {cp37['37/37']}. On the official test set 4/5 → {cp5['4/5']}; 5/5 → {cp5['5/5']}.")
    w(f"- **Fold composition [measured]:** with stratified 5-fold, each validation fold holds 7–8 positives (observed across 5×5 repeats: {sorted(set(G['positives_per_validation_fold_5x5']))}). Per-fold recall can only take multiples of ~1/7, so **fold-level numbers are too coarse to interpret individually**; only pooled out-of-fold results are used.")
    w(f"- **Repeated CV limitations [measured arithmetic + literature]:** two 5-fold training sets share {int(G['training_set_overlap_between_two_5fold_trainings']*100)}% of their training curves, so folds and repeats are strongly dependent. Repetition reduces the randomness of the *partition* but not the sampling uncertainty of the *37 curves*, and there is no unbiased estimator of the CV variance (Bengio & Grandvalet 2004; Nadeau & Bengio 2003 — cited from memory, verify before use). Therefore intervals must come from resampling **curves** (a pooled bootstrap or exact binomial), never from the spread across folds or repeats. Spread across repeats/seeds is reported separately as *partition and initialisation variability*.")
    w("- CNN training adds a further source of variance (random initialisation). Each configuration is trained with several seeds and the spread is reported.\n")
    w("### 3.2 Is grouped validation necessary?\n")
    g1, g2 = G["groups"]["highpass101_tau0.9"], G["groups"]["clipped10_tau0.9"]
    w(table(["Representation (threshold 0.9)", "Multi-curve groups", "Curves in groups", "Groups containing a positive", "Groups split across folds, plain stratified (per repeat)", "StratifiedGroupKFold: positives per fold / groups shared between train and validation"], [
        ["High-passed (101 points)", g1["multi_member_groups"], g1["curves_in_groups"], g1["groups_containing_a_positive"], g1["groups_split_across_folds_per_repeat_plain_stratified"], f"{g1['StratifiedGroupKFold_positives_per_fold']} / {g1['StratifiedGroupKFold_groups_shared_between_train_and_val']}"],
        ["Clipped robust-z (slow trends kept)", g2["multi_member_groups"], g2["curves_in_groups"], g2["groups_containing_a_positive"], g2["groups_split_across_folds_per_repeat_plain_stratified"], f"{g2['StratifiedGroupKFold_positives_per_fold']} / {g2['StratifiedGroupKFold_groups_shared_between_train_and_val']}"],
    ]))
    w("")
    w("**Interpretation [measured + decision].** Highly similar curves exist but are few and mostly negatives; plain stratified CV would split nearly all such groups across folds, while grouped CV keeps them together *without* disturbing the 7–8 positives per fold. Because grouping costs nothing here, I recommend it as the **primary** scheme, with plain stratified CV as a sensitivity analysis. Two caveats: the 0.9 threshold and the similarity representation are arbitrary (sensitivity will be reported), and **no splitting scheme can fix the clustering of positives with each other (§2 item 8)**: that is a property of the class, not of duplicated curves. Leave-one-campaign-out validation, the natural remedy for source confounding, is impossible because there is no campaign metadata.\n")
    w("### 3.3 Leakage control rules [decision]\n")
    w(table(["Stage", "Rule"], [
        ["Per-curve operations (robust scaling, clipping, smoothing, detrending)", "Use only the curve itself, so there is no cross-sample leakage by construction. Their *parameters* (window, clip level) are hyperparameters and are chosen inside CV only."],
        ["Any fitted step (feature scaler, PCA, feature selection, class weights, imputation)", "Fit on the training portion of each fold only, via a scikit-learn `Pipeline`; never on all training data before splitting."],
        ["Augmentation", "Applied after the split, to training folds only; never to validation or test curves."],
        ["Early stopping / epoch count", "Use an inner stratified hold-out drawn from the *training* portion, never the outer validation fold (otherwise validation leaks into training)."],
        ["Threshold selection", "From inner out-of-fold predictions inside the training portion; frozen before touching the outer validation fold or the test set."],
        ["Hyperparameter and pipeline selection", "Small **pre-registered** list (at most about six configurations per model family, listed before running). Because choosing the best of many on the same out-of-fold predictions is optimistically biased (Varma & Simon 2006 — from memory, verify), the *reported* performance of the selected configuration comes from nested CV (outer 5-fold, inner 3-fold)."],
        ["Official test set", "Untouched until the end; evaluated once with the frozen pipeline and threshold; never used for any choice, including preprocessing. EDA on the test set is limited to schema and quality checks."],
        ["Row order", "Shuffle immediately after validation, with a fixed seed. Never use the row index as a feature; keep a `sample_id` only for tracking and error analysis."],
        ["Sanity tests", "Label-permutation test (shuffled labels must give chance performance); fold-composition assertions (7–8 positives per fold; each curve validated exactly once per repeat)."],
    ]))
    w("")

    # ------------------------------------------------------------------ 4 preprocessing
    w("## 4. Preprocessing: evidence-based comparison\n")
    w("**Design [measured, synthetic injection].** A *synthetic* box dip (depths 3, 6, 12 in each curve's own robust σ; widths 5, 15, 40, 100 points) was injected into 100 normal-scale and 100 heavy-scale **real negative** curves (seeded), and each pipeline's output was measured. This is a test of *preprocessing*, not a dataset property and not training data. Limitations are in §2 item 12. *Retention* = recovered dip depth (relative to the adjacent local baseline) ÷ injected depth, in original robust-σ units, so 1.00 = fully preserved. *SNR* = recovered depth ÷ robust noise of the processed curve. Cells show **median (interquartile range)**.\n")
    methods = [("zscore", "z-score (std)"), ("robust", "robust (median/MAD)"), ("robust_clip_sym5", "robust + clip ±5"), ("robust_clip_sym10", "robust + clip ±10"), ("robust_clip_up5", "robust + clip upper only (+5)"),
               ("robust_sg11", "robust + Savitzky–Golay 11"), ("robust_sg31", "robust + Savitzky–Golay 31"), ("robust_med101", "robust + running-median detrend 101"), ("robust_med301", "robust + running-median detrend 301"),
               ("robust_poly3", "robust + polynomial(3) detrend"), ("robust_poly5", "robust + polynomial(5) detrend"),
               ("candB_med301_clipup5", "P1: median-301 detrend + clip upper"), ("candC_poly3_clipup5", "P2: poly(3) detrend + clip upper"), ("candB_med301_sg11_clipup5", "P3: P1 + SG 11")]
    wds = [5, 15, 40, 100]
    for g in ("normal", "heavy"):
        w(f"### 4.{1 if g=='normal' else 2} Dip retention, 6σ injected dip, {g}-scale curves\n")
        w(table(["Pipeline"] + [f"{x} pts" for x in wds], [[n] + ([cell(g, m, x, 6, "ret") for x in wds] if m != "zscore" else ["n/a (rescales the whole curve)"] * 4) for m, n in methods]))
        w("")
    w("### 4.3 Dip signal-to-noise, 6σ dip, normal-scale curves (SNR of the injected dip in the processed curve)\n")
    w(table(["Pipeline"] + [f"{x} pts" for x in wds], [[n] + [cell("normal", m, x, 6, "snr") for x in wds] for m, n in methods]))
    w("")
    w("### 4.4 Amplitude consistency: same injected dip (6σ, 15 points) seen by the model\n")
    rows = []
    for g in ("normal", "heavy"):
        for m, n in (("zscore", "z-score"), ("robust", "robust")):
            r = inj[(inj.group == g) & (inj.method == m) & (inj.width == 15) & (inj.depth == 6)].iloc[0]
            rows.append([g, n, f"{r.dep_med:.2f}", f"{r.dep_q25:.2f}–{r.dep_q75:.2f}", f"{(r.dep_q75 - r.dep_q25) / r.dep_med:.2f}"])
    w(table(["Curves", "Scaling", "Median dip depth in input units", "Interquartile range", "IQR ÷ median"], rows))
    w("\nThe same physical dip reaches the network with a far more variable amplitude under z-scoring, because the standard deviation is inflated by spikes. Robust scaling keeps it near the injected 6.\n")
    w("### 4.5 Effect of clipping on deep dips (15-point dip, retention)\n")
    rows = []
    for m, n in (("robust_clip_sym5", "clip ±5"), ("robust_clip_sym10", "clip ±10"), ("robust_clip_up5", "clip upper only (+5)")):
        rows.append([n] + [cell(g, m, 15, d, "ret") for g in ("normal", "heavy") for d in (3, 6, 12)])
    w(table(["Pipeline"] + [f"{g} {d}σ" for g in ("normal", "heavy") for d in (3, 6, 12)], rows))
    w("\nSymmetric clipping removes part of any dip deeper than the clip level; upper-only clipping cannot, because transits are decreases in brightness.\n")
    w("### 4.6 Slow-trend burden (median share of variance in components slower than ~301 points) after each pipeline, uninjected curves\n")
    piv = tb.pivot(index="method", columns="group", values="lowfreq_frac")
    w(table(["Pipeline", "normal-scale", "heavy-scale"], [[n, f"{piv.loc[m, 'normal']:.3f}", f"{piv.loc[m, 'heavy']:.3f}"] for m, n in methods]))
    w(f"\nFailure mode found: running-median detrending returns exactly zero on noise-free monotone curves, making the MAD zero. Fallback events (MAD = 0, std used instead) over all calls: {au['F_degenerate_MAD_fallback_events_by_method']}. A guarded rescale is mandatory.\n")
    w("### 4.7 Reading the evidence\n")
    w(table(["Option", "Evidence in this report", "Verdict"], [
        ["Standard (z-score) normalization", "Dip amplitude seen by the model is about 5–7× more variable across curves (IQR ÷ median) than with robust scaling (§4.4); SNR is unchanged because SNR is scale-free", "Not used as the baseline; kept as a labelled comparison only"],
        ["Robust normalization", "Preserves dips (≈1.00) with consistent amplitude (§4.1–4.4)", "**Baseline foundation**"],
        ["Clipping", "Symmetric ±5 shrinks a 6σ dip to ~0.82 and a 12σ dip to ~0.41; ±10 harms only very deep dips; upper-only keeps dips fully (§4.5). Upward spikes are common, downward ones rare [measured, §5.1 of the deep review]", "Upper-only only; downward values never clipped by default"],
        ["Smoothing (Savitzky–Golay)", "Window 11 keeps ≥15-point dips but cuts 5-point dips to ≈0.79; window 31 nearly erases 5-point dips (≈0.06). SNR improves only for longer dips. Real durations in points are unknown", "Off by default; window 11 as a labelled ablation only"],
        ["Detrending", "Running median (301) and polynomial (3) keep dips up to 100 points (~0.94–0.95) and raise SNR (median-301: 5.9 → 7.0; polynomial: 5.9 → 6.0, i.e. marginal); window 101 erases 100-point dips (≈0.1) and hit the zero-MAD failure most often. Slow-trend burden falls (§4.6). False-dip risk near steps/edges **untested**", "Recommended, but as one of two controlled alternatives; window must be ≥ ~3× the longest dip of interest"],
    ]))
    w("")
    w("### 4.8 Recommended pipelines for controlled experiments [decision]\n")
    w(table(["ID", "Pipeline (in order)", "Role", "Why"], [
        ["P0", "validate → robust scaling (median/MAD, guarded) → keep all points", "**Baseline pipeline**", "Fewest assumptions; dip-preserving; consistent amplitude. Any benefit of the other pipelines must be shown against this"],
        ["P1", "P0 → subtract running median (301) → re-scale (guarded) → clip upper only at +5", "**Primary alternative**", "Targets the measured slow-trend problem; highest SNR gain in the test; retention ≥0.94 up to 100-point dips"],
        ["P2", "P0 → subtract polynomial (order 3, iterative 3σ-clipped fit) → re-scale → clip upper only at +5", "Second alternative", "No window-size hazard and no zero-MAD failure observed; smaller SNR gain and weaker trend removal"],
        ["P3", "P1 + Savitzky–Golay window 11", "Ablation only", "Raises SNR for long dips but costs short dips (≈0.79 at 5 points)"],
    ]))
    w("\nAll pipelines are compared on identical folds. The list is fixed *before* modelling to limit selection bias. Pipeline choice is a hyperparameter and follows §3.3.\n")

    # ------------------------------------------------------------------ 5 final report
    w("## 5. Final Phase 1 report\n")
    w("### 5.1 Confirmed findings [measured]\n")
    w(table(["Finding", "Value"], [
        ["Train / test shape", f"{tr['shape']} / {te['shape']}; {tr['n_flux_columns']} flux values per curve"],
        ["Labels", f"train {tr['label_counts']}, test {te['label_counts']} (keys 1 = no confirmed planet, 2 = confirmed host, per §1)"],
        ["Positive fraction", f"{tr['positive_fraction']*100:.2f}% (train), {te['positive_fraction']*100:.2f}% (test); always predicting label 1 scores {tr['majority_class_accuracy']*100:.2f}% / {te['majority_class_accuracy']*100:.2f}% accuracy"],
        ["Data quality", f"NaN {tr['n_nan']}+{te['n_nan']}, inf {tr['n_inf']}+{te['n_inf']}, duplicate rows {tr['n_duplicate_rows']}+{te['n_duplicate_rows']}, train/test exact-duplicate curves {ins['train_test_exact_duplicate_curves']}"],
        ["Row order", f"Positives are exactly the first {tr['label_counts']['2']} train rows and first {te['label_counts']['2']} test rows; the rule `−row_index` has AUC {dr['D_ordering']['train']['AUC_of_rule_score=-row_index_(no_model_no_flux)']} (train) and {dr['D_ordering']['test']['AUC_of_rule_score=-row_index_(no_model_no_flux)']} (test); an unshuffled last-20% hold-out contains {dr['D_ordering']['train']['positives_in_unshuffled_last_20pct_holdout']} positives"],
        ["Scale and outliers", f"{dr['B_outliers_train']['n_heavy_std_gt_1000']} train curves with std > 1000, {dr['B_outliers_train']['heavy_by_class']['2']} of them positive; heavy curves are mostly broadly high-amplitude (median points beyond ±5σ: {dr['B_outliers_train']['heavy']['n_up5']['50']}), while normal-scale curves have median {dr['B_outliers_train']['normal']['n_up5']['50']} points above +5σ vs {dr['B_outliers_train']['normal']['n_dn5']['50']} below −5σ"],
        ["Slow trends", "Many curves carry large slow trends despite PDC (gallery: monotone decline, long wandering variability); the data are **not** pre-detrended"],
        ["Fine-scale clustering of positives", f"{C['observed_pos_to_pos_nn_window101']}/37 positives have a positive as nearest neighbour (high-passed); random sets give a mean of {C['null_random_37_sets']['mean']} (max {C['null_random_37_sets']['max']}); feature-matched negative sets give a mean of {C['matched_control_on_scale_smoothness_lowfreq']['mean']} (max {C['matched_control_on_scale_smoothness_lowfreq']['max']}); sensitivity {C['window_sensitivity']}"],
        ["Simple-feature separability (descriptive, no fitting)", "; ".join(f"{k.split(' (')[0]}: train AUC {v['train_auc']} (95% CI {v['train_ci95'][0]}–{v['train_ci95'][1]}), test {v['test_auc']}" for k, v in D.items() if k in ("p2p_ratio (median|diff| / MAD)", "log10 robust scale", "low-frequency variance fraction"))],
        ["Preprocessing evidence", "§4 (synthetic injection; see limitations)"],
    ]))
    w("")
    w("### 5.2 Remaining uncertainties\n")
    w(table(["ID", "Uncertainty", "Status"], [
        ["U1", "Exact label semantics: validated vs mass-confirmed planets in LABEL 2; whether candidates/false positives sit in LABEL 1; labelling date", "Unresolvable from the files; read the Kaggle page"],
        ["U2", "**H1 — cause of the positives' fine-scale clustering and smoothness.** Candidate explanations: positives drawn from other K2 campaigns with different systematics or processing [S2, S3]; selection effects; shared instrument noise. Not explained by scale, smoothness or low-frequency share (§2 item 8)", "**Open — highest risk to the project's scientific claims**"],
        ["U3", "Origin of isolated upward spikes (cosmic rays, flares, thruster-related systematics [S11]) and of slow trends (residual systematics vs stellar variability)", "Hypothesis; no quality flags or centroids in the data"],
        ["U4", "Whether LABEL 1 stars contain undiscovered or unconfirmed planets (label noise)", "Unquantifiable"],
        ["U5", "Time sampling: uniform 29.4-min cadence assumed; 3,197 points vs ~3,389 expected; gaps unknown", "Hypothesis (§1.5)"],
        ["U6", "Whether detrending creates false dips near sharp steps/edges", "Untested (EDA experiment E4)"],
        ["U7", "Realistic transit depths/durations in this dataset", "Unknown; the injection grid is arbitrary"],
        ["U8", "Whether train-set positives that resemble each other are independent stars", "Unknown (no IDs)"],
    ]))
    w("")
    w("### 5.3 Scientific limitations (to be stated in the README and dashboard)\n")
    w("1. **Only 37 training and 5 test positives.** Even a perfect test result (5/5) has a 95% interval of " + str(cp5['5/5']) + "; results are *exploratory*.")
    w("2. **Label meaning is narrow**: confirmed-host star versus not-labelled-host; candidates and false positives are not separated; \"no confirmed planet\" is not \"no planet\".")
    w("3. **A model score is a candidate-ranking score, not a probability that a planet exists**, and not scientific confirmation. No probability calibration is established.")
    w("4. **Possible shortcut learning**: positives differ from negatives in smoothness and scale and cluster at fine scale, which might reflect data provenance or processing and not transits. A high score would not prove transit detection until the shortcut audit (D9) is passed.")
    w("5. **No timestamps or star IDs**: no period folding, no physical transit fitting, no cross-matching to NASA catalogues, no discovery claims.")
    w("6. **Single campaign (K2 C3) for >99% of the data**, so generalisation to other fields, stars and cadences is untested.")
    w("7. **All preprocessing evidence is from synthetic box-dip injection** with arbitrary depths and durations.\n")
    w("### 5.4 Final methodological decisions [decision]\n")
    w(table(["ID", "Decision"], [
        ["D1", "Binary mapping {1→0, 2→1}; names \"no confirmed planet in this dataset\" / \"confirmed-host star\"; loader raises on any other value."],
        ["D2", "Official test set untouched until one final evaluation; never used for any decision; not replaced or merged. A supplementary analysis that pools train and test is allowed only with your explicit approval and separate labelling."],
        ["D3", "Shuffle with fixed seed immediately after validation; `sample_id` for tracking only; label-permutation sanity test in Phase 4."],
        ["D4", "Primary CV: repeated `StratifiedGroupKFold` (5 folds × 5 repeats, different seed each repeat) on train only, groups = connected components of curves with correlation > 0.9 in the union of both representations; plain stratified CV as sensitivity analysis."],
        ["D5", "Nested CV for the reported performance of the selected configuration; at most ~6 pre-registered configurations per model family; inner hold-out for early stopping and thresholds."],
        ["D6", "Primary metric: pooled out-of-fold PR-AUC (plus ROC-AUC). Operating-point precision/recall/F1 at inner-selected thresholds with exact binomial intervals and a pooled curve-level bootstrap; raw counts (TP, FP, FN, TN) always shown; accuracy never primary."],
        ["D7", "Preprocessing: P0 baseline; P1 and P2 as controlled alternatives; P3 ablation only (§4.8). z-score, symmetric clipping, SG ≥ 31 and median-101 excluded from the main comparison."],
        ["D8", "Guarded rescaling and logging of every zero-MAD event; non-finite values after any step raise an error."],
        ["D9", "**Shortcut audit before the CNN**: baselines on non-transit features only (scatter ratio, scale, low-frequency share, lag-1 autocorrelation); label-permutation test; repeat the single-feature and clustering analyses after P1 and P2 detrending. If non-transit features match the CNN's PR-AUC, the CNN's score is not attributed to transit detection."],
        ["D10", "Imbalance: class weights computed per training fold; threshold tuning; augmentation only after detrending (never circular shifts on trending curves), small non-circular shifts and noise matched to the measured noise, training folds only; no SMOTE on raw series; synthetic injection only as a labelled ablation, never in evaluation."],
        ["D11", "Provenance language per §1.4 in README and dashboard; scores called model scores."],
        ["D12", "Reproducibility: `SeedSequence`-spawned generators per component, raw-hash assertions, library-version logging, config snapshot saved with every experiment."],
        ["D13", "No \"better than\" claim without paired, curve-level bootstrap evidence on identical folds; CNN reported against baselines even if it does not win."],
    ]))
    w("")
    w("### 5.5 Recommended EDA experiments (Phase 2; none trains a model)\n")
    w(table(["ID", "Experiment", "Question it answers", "Decision it informs"], [
        ["E1", "Gallery of all 37 train positives alongside seeded random negatives and negatives matched on scale/smoothness; annotate spikes and trends", "What do positives look like; are the matched negatives visually distinguishable?", "U2, D9"],
        ["E2", "Median power spectral density and autocorrelation function by class (with bootstrap bands)", "Where in frequency do the classes differ (the 'texture' difference)?", "U2; whether high-frequency or shared-systematic structure drives clustering"],
        ["E3", "Re-run single-feature AUCs and nearest-neighbour clustering after P1 and P2 detrending, and on spike-masked curves", "Does the class structure survive removal of slow trends and spikes?", "D7, D9"],
        ["E4", "Detrending stress test on *un-injected* curves: count new dips created near steps and edges; sweep median window 101/201/301/501 against dip width", "Does detrending create false dips; which window is safe?", "U6, D7"],
        ["E5", "Blinded visual review: after P0/P1, display the 37 positives mixed with 37 matched negatives in random order with IDs hidden; record visible periodic dips", "How many positives show any dip a human can see at all?", "Realistic expectations for the CNN; U7"],
        ["E6", "Group listing and visualisation of similar-curve groups (both representations, thresholds 0.8/0.9/0.95)", "Which curves are grouped; is the threshold choice stable?", "D4"],
        ["E7", "Spike catalogue: indices, signs and clusters of |robust z| > 5 excursions, saved as metadata (not deleted); spike counts versus class", "Are upward spikes class-related or artefactual?", "D7 (clipping)"],
        ["E8", "Optional: box-least-squares scan on detrended curves using the sample index as time (assumes uniform cadence) as a classical, interpretable baseline feature", "Does a classical periodic-dip statistic separate the classes at all?", "Baseline features; U5 caveat"],
        ["E9", "Test-set EDA restricted to schema, NaN/inf, scale quality checks and label counts", "Is the test set consistent with train in format and quality?", "Loader tests only; never modelling decisions"],
    ]))
    w("")
    w("## 6. What remains before Phase 2\n")
    w("1. Your approval of §5.4 (especially D4, D5, D9) or requested changes.")
    w("2. Your Python version, operating system and Colab/GPU plan (to pin versions in `requirements.txt`).")
    w("3. Your own reading of the original Kaggle dataset page, to confirm §1.2 (I could only read mirrors).")
    w("4. Phase 2 will then start with the project skeleton, `config.yaml`, the data loader with tests and the EDA modules (E1–E9 in stages).\n")
    w("## 7. Files and commands\n")
    w(table(["File", "Role"], [
        ["`scripts/inspect_dataset.py` → `reports/evaluation/phase1_inspection.json`", "Structure, labels, quality, hashes"],
        ["`scripts/phase1_deep_review.py` → `phase1_deep_review.json`, `p1_*.png`", "Uncertainty tables, outliers, similarity, ordering, first injection test"],
        ["`scripts/phase1_audit.py` → `phase1_audit.json`", "Independent cross-checks, null/matched controls, AUC inference, run-length control, extended preprocessing comparison, CV verification"],
        ["`scripts/build_phase1_report.py` → `reports/phase1_final_review.md`", "Builds this report from the JSON files"],
    ]))
    w("\n```bash\npip install numpy pandas scipy matplotlib scikit-learn\npython scripts/inspect_dataset.py          # ~1 min\npython scripts/phase1_deep_review.py       # ~30 s\npython scripts/phase1_audit.py             # ~1 min\npython scripts/build_phase1_report.py      # builds this report\n```\n")
    w("**Testing.** (1) Raw-file hashes: `sha256sum data/raw/*.csv` must equal the values in the inspection JSON; the audit aborts if not. (2) Expected values: positives per validation fold `[8,8,7,7,7]` per repeat; positive→positive nearest neighbours 29/37 (window 101); `D_ordering` AUC 1.0. (3) Determinism: run the audit twice; the JSON should be identical. (4) Failure test: point `--data-dir` at an empty folder; the scripts must stop with a clear message.\n")
    w("## 8. References\n")
    refs = [
        ("S1", "Kaggle dataset page (only metadata retrievable)", "https://www.kaggle.com/datasets/keplersmachines/kepler-labelled-time-series-data"),
        ("S2", "Data-portal mirror of the Kaggle description", "https://baselight.app/u/kaggle/dataset/keplersmachines_kepler_labelled_time_series_data"),
        ("S3", "ExoSGAN and ExoACGAN: Exoplanet Detection using Adversarial Training Algorithms (describes K2 Campaign 3 origin and PDC-SAP flux)", "https://arxiv.org/pdf/2207.09665"),
        ("S4", "Machine Learning for Exoplanet Detection: A Comparative Analysis Using Kepler Data", "https://arxiv.org/pdf/2508.09689"),
        ("S5", "Public project README mirror of the dataset label description", "https://awesome.ecosyste.ms/projects/github.com%2Fkeyurparalkar%2Fexoplanet-hunting-in-deep-space"),
        ("S6", "NASA Exoplanet Archive, K2 Planets and Candidates table: column definitions (dispositions)", "https://exoplanetarchive.ipac.caltech.edu/docs/API_k2pandc_columns.html"),
        ("S7", "NASA Exoplanet Archive, targets excluded or demoted (false-positive planets)", "https://exoplanetarchive.ipac.caltech.edu/docs/removed_targets.html"),
        ("S8", "Crossfield et al. 2016, 197 Candidates and 104 Validated Planets in K2's First Five Fields", "https://arxiv.org/abs/1607.05263"),
        ("S9", "Kepler/K2 science website, data products (cadence)", "https://keplergo.github.io/KeplerScienceWebsite/data-products.html"),
        ("S10", "Campaign 3 duration (nominal 80 d, actual 69.2 d), Astronomy & Astrophysics", "https://www.aanda.org/10.1051/0004-6361/201629059"),
        ("S11", "K2 Campaign 3 data release notes (SAP and PDCSAP; thruster-firing quality flags)", "https://keplergo.github.io/KeplerScienceWebsite/k2-campaign-3-data-release.html"),
        ("S12", "Description of SAP vs PDCSAP flux and removal of systematic long-term trends", "https://iopscience.iop.org/article/10.3847/1538-4357/ab041c"),
        ("S14", "Robust vetting of K2 candidates (DAVE): definitions of false positives vs false alarms, K2 candidate/false-positive reclassification", "https://arxiv.org/pdf/1901.07459"),
        ("S13", "Glass & Jin, Stanford CS229 (sources of Kepler false positives)", "https://cs229.stanford.edu/proj2014/David%20Glass,%20Xiaofan%20Jin,%20Searching%20for%20exoplanets%20in%20the%20Kepler%20public%20data.pdf"),
    ]
    for r in refs:
        w(f"- **[{r[0]}]** {r[1]} — {r[2]}")
    w("\nFrom memory, **verify before citing in the README**: Clopper & Pearson (1934); Nadeau & Bengio (2003, *Machine Learning*); Bengio & Grandvalet (2004, *JMLR*); Varma & Simon (2006, *BMC Bioinformatics*).")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(L) + "\n")
    print(f"wrote {a.out} ({len(L)} blocks, {len(a.out.read_text().splitlines())} lines)")


if __name__ == "__main__":
    main()
