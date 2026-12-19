# Exoplanet Finder — Phase 1 Final Scientific Review

**Status:** Phase 1 (dataset inspection and research planning) — awaiting approval. **No model has been trained. The raw CSV files were never modified** (SHA-256 verified again by the audit script, section A).

**How to read this document.** Every statement is tagged by origin: **[measured]** (computed from your files by the scripts listed in §7), **[source]** (from an external source, numbered `[S#]` in §8), **[hypothesis]** (plausible but untested), or **[decision]** (a design choice I recommend). Where a result depends on an arbitrary analysis choice, the sensitivity is shown.

**Integrity of the inspected data [measured]:** `exoTrain.csv` sha256 `6f04167636d2…`, `exoTest.csv` sha256 `0b9f9aabcaf4…`. Environment used for all numbers: Python 3.12.3, NumPy 2.5.4, SciPy 1.18.1, pandas 3.0.6, scikit-learn 1.9.1.

## 1. Label verification

### 1.1 What could and could not be read

- The **original Kaggle page** [S1] returned only page metadata to my fetch tool (the content is rendered by JavaScript), so I could **not** read the original description text directly. Please read it yourself and compare with §1.2.
- The Kaggle description text is reproduced by a data-portal mirror [S2], a GitHub README mirror [S5], and two papers that use the dataset [S3, S4]. These agree with each other, but they are **secondary sources**.
- Your upload contains only two CSVs with no documentation and **no star identifiers (EPIC IDs)**, so rows **cannot be matched** to the original K2 files at MAST or to NASA's tables. Row-level label verification against the original Kepler/K2 source is therefore **not possible** with this dataset. [measured: columns are only `LABEL`, `FLUX.1`…`FLUX.3197`]

### 1.2 What the dataset documentation says [source]

| Item | Statement (paraphrased) | Source |
|---|---|---|
| LABEL = 2 | Star confirmed to host at least one exoplanet (some are multi-planet systems) | S2, S4, S5 |
| LABEL = 1 | Star not confirmed to host an exoplanet ("non-exoplanet-star") | S2, S4, S5 |
| Origin | NASA K2 mission (the Kepler spacecraft's extended mission), Campaign 3 for over 99% of rows; confirmed-planet stars from other campaigns were added to raise the number of positives | S2, S3 |
| Why Campaign 3 | Chosen because it was judged unlikely to contain undiscovered planets (a judgement, not a verification) | S2 |
| Flux column | Stated to be the PDC-SAP flux column of the original FITS light-curve files, transposed to rows | S3 (secondary) |

### 1.3 What NASA's original disposition vocabulary distinguishes [source]

| Term | Meaning in NASA/K2 usage | Source |
|---|---|---|
| CONFIRMED | Archive disposition value; objects marked CONFIRMED are also listed in the Archive's Planetary Systems table | S6 |
| CANDIDATE | Archive disposition value for a transit-like signal not confirmed as a planet (plain-language gloss is standard usage, not quoted from S6, which lists the value names only) | S6 (value), S14 (usage) |
| FALSE POSITIVE | Archive disposition value; in the literature, eclipses or transits not due to planets (and false alarms unrelated to any transiting system) | S6 (value), S14 (usage) |
| REFUTED | Previously listed planet later refuted; the Archive can demote confirmed objects to false positives after published refutations, so "confirmed" is a time-dependent status | S6, S7 |
| Confirmed vs validated | Crossfield et al. distinguish "confirmed" (mass measured) from "validated" (planetary nature shown statistically, e.g. false-positive probability below 1%) | S8 |

The scale of the issue: in the first five K2 fields, Crossfield et al. report 197 candidates that they distilled into 104 validated planets, 30 false positives and 63 unresolved candidates, with an overall candidate false-positive rate of roughly 15–30% [S8]. False positives arise from many sources [S13, S14].

### 1.4 Conclusions

- **LABEL 2 [source + decision]:** "star with a confirmed planet" (as of whenever the dataset author labelled it). It is **not** "this light curve contains a visible transit" (the label is star-level) and **not** "candidate".
- **LABEL 1 [source + decision]:** "not known to host a confirmed planet". It is **not** "verified to have no planet".
- **Candidates and false positives are not documented as separate classes [source].** I cannot tell whether such stars were excluded from the dataset or placed in LABEL 1. Consequently the classifier cannot be described as separating planets from false positives; it separates *confirmed-host stars from stars not labelled as hosts*.
- **Unresolved [uncertainty]:** (a) whether statistically *validated* (not mass-confirmed) planets are in LABEL 2; (b) the date of labelling, and whether NASA dispositions have since changed [S7]; (c) which rows come from non-Campaign-3 fields.
- **Naming decision [decision]:** class 0 = "no confirmed planet in this dataset", class 1 = "confirmed-host star". The word "no planet" is never used in the dashboard or README.

### 1.5 Time-series facts from the original mission documentation

- Long-cadence exposures are 1765.5 s (29.4 min) [S9]; Campaign 3 nominally lasted 80 days but actually 69.2 days [S10]; both SAP and cotrended PDCSAP long-cadence light curves are provided, with quality flags for thruster-firing cadences [S11]. PDC removes long-term systematic trends [S12], but your data still show large slow trends [measured, see §5.1], so PDC does not flatten every star.
- **Arithmetic [measured length + source cadence]:** 3,197 points × 29.4 min ≈ 65.3 days, versus about 3389 cadences expected in 69.2 days. The ~6% shortfall could come from removed or flagged cadences. **[hypothesis]** — nothing in the files confirms it, and the CSVs carry no timestamps.
- For orientation only: at 29.4-min cadence, 5 / 15 / 40 / 100 points ≈ 2.5 h / 7.3 h / 20 h / 49 h. A 301-point window ≈ 6.1 days. This assumes uniform spacing with no gaps, which is unverified.

## 2. Audit of `phase1_deep_review.py`

Method: (i) code reading, (ii) an independent re-implementation of key quantities, (iii) null/permutation controls, (iv) sensitivity analysis, all in `scripts/phase1_audit.py`. Severity: **B** = could change a conclusion; **M** = limits interpretation; **L** = minor.

| # | Finding | Evidence / action | Severity |
|---|---|---|---|
| 1 | Implementation bug: the "zero-lag" value in the lag analysis actually read lag −100 (index error). | Fixed earlier. The headline 0.974 was unaffected; independent float64 `np.corrcoef` gives 0.974. | M (fixed) |
| 2 | `robust_scale` divides by MAD with no zero guard. | Not triggered on raw data (all train and test MAD > 0: True / True). It **is** triggered after running-median detrending on noise-free monotone curves: {'robust_med101': 26, 'robust_med301': 1, 'candB_med301_clipup5': 1} fallback events in the injection test. Guard + counter added in the audit; the Phase 3 pipeline must include the guard and log such events. | M |
| 3 | Independent re-implementation of key numbers. | MAD numpy vs pandas max difference 0.0; AUC by three methods = [0.256, 0.256, 0.256]; positive→positive nearest neighbours float32 vs float64 = [29, 29], neighbour-index agreement 1.0. No implementation error found in these quantities. | — |
| 4 | Statistical assumptions: exact binomial (Clopper–Pearson) intervals, bootstrap and permutation tests all assume curves are independent/exchangeable. Near-similar curves, shared systematics and label noise violate this, and none of the intervals include label uncertainty. | Intervals are optimistic about independence and say nothing about label noise. Treat all of them as lower bounds on true uncertainty. | M |
| 5 | Multiple comparisons: 10 single-feature AUCs were examined (Bonferroni threshold 0.005). | Train p < 0.005 for: p2p_ratio, log10 robust scale, skew of clipped robust z, low-frequency variance fraction, top-1% variance share. On the 5-positive test set only the scatter ratio is near that level (p = 0.007); log robust scale has p = 0.046. Direction agreed between train and test for 8 of 10 features. | M |
| 6 | Similarity metric: Pearson correlation after clipping/high-pass is representation-dependent, ignores amplitude, is sensitive to the high-pass kernel and edges (`uniform_filter1d`, `nearest`), and was lag-checked only for one pair. The nearest-neighbour count is directed. | Sensitivity of the positive→positive nearest-neighbour count: no high-pass 8, window 51: 29, 101: 29, 201: 28, 401: 17 (out of 37). The effect is a **fine-scale** (≲ 200-point) property and fades for wider windows. Hub check: the 29 links point to 21 distinct positives (max in-degree 3; 9 mutual pairs), so no few-curve hub explains it. | M |
| 7 | The earlier "chance" expectation (≈0.26) was analytic only. | Now calibrated: random 37-curve sets give a mean of 0.234 (max 3, 2000 draws); observed 29 (p < 1/2001). | L (fixed) |
| 8 | Open question from the deep review: is the clustering explained by the simple features that already separate classes (scale, smoothness, low-frequency share)? | Controlled test: 300 control sets of 37 negatives matched to the positives on those three features (matching check, AUC ≈ 0.5: [0.503, 0.497, 0.507]) give a mean of 0.667 (max 5). Observed 29. **The clustering is not explained by those three features**; its cause is unknown (hypothesis H1 in §5.2). | B |
| 9 | Correlation interpretation: the 0.974 pair (rows 14, 30) was read as a possible repeated star. | Revised: the pair shares a slow trend but differs in fine structure (see `p1_similarity.png`). High correlation of slow trends is expected from shared systematics and does not imply the same observation. The fine-scale clustering in item 8 is the more important signal. | M |
| 10 | Run-length statistics (longest run below −3σ) were interpreted as "dip-like" behaviour (H6). | Confounded by temporal structure: after shuffling the points inside every curve, **0%** of curves in both classes keep a run ≥10 (originally 18.9% negatives vs 29.7% positives for dips; 20.8% vs 29.7% for bumps). Positives are also smoother (lag-1 autocorrelation AUC 0.746; medians 0.699 vs 0.567). **H6 is withdrawn as evidence of transit-specific dips.** | B |
| 11 | Outlier "categories" use arbitrary thresholds (low-frequency share > 0.5, top-1% share > 0.5) and "heavy" = raw std > 1000 in undocumented units. | Categories are descriptive labels only, never physical classifications. | L |
| 12 | Injection-recovery limitations (applies to the original and the extended test). | (a) box-shaped dips only (no ingress/egress, limb darkening); (b) one dip per curve, not periodic trains; (c) depth defined in each curve's own robust σ, so it is not a physical depth; real depths and durations are unknown; (d) the host curves are real negatives that may themselves contain signals; (e) robust scale is computed after injection (small effect for wide dips); (f) start positions are shared across depths and methods (paired design, but not independent); (g) 100 + 100 curves, medians with interquartile ranges, **no confidence intervals**; (h) tests dip **preservation** only, not the creation of **false dips** by detrending near steps/edges — not yet tested; (i) one global sensitivity: SNR gains also depend on the curve's own trend. | M |
| 13 | The original injection table reported a "retention" for z-score that is not meaningful (z-scoring rescales the whole curve) and only medians. | Replaced by input-unit dip depth with interquartile ranges (§4). | L (fixed) |
| 14 | Reproducibility: one shared random generator consumed in order; no data-hash assertion; no version logging. | Audit uses `SeedSequence(42)` spawned into one independent generator per section; asserts raw-file hashes; logs library versions. Two complete audit runs reproduced identical window counts, matched-control mean and fallback counts. Not tested across machines or library versions. p-values that print as 0.0 mean below 1/(draws+1). | M (fixed) |

## 3. Validation design

### 3.1 What cross-validation can and cannot do

Cross-validation reuses the same 37 positive curves. It makes the *most efficient use* of them and gives an out-of-fold prediction for each, but it **does not create new positives and does not remove the small-sample problem**: any pooled estimate rests on 37 positives, whatever the number of folds or repeats.
- **Exact interval widths [measured]:** observed recall 30/37 → 95% interval [0.648, 0.92]; 34/37 → [0.781, 0.983]; 37/37 → [0.905, 1.0]. On the official test set 4/5 → [0.284, 0.995]; 5/5 → [0.478, 1.0].
- **Fold composition [measured]:** with stratified 5-fold, each validation fold holds 7–8 positives (observed across 5×5 repeats: [7, 8]). Per-fold recall can only take multiples of ~1/7, so **fold-level numbers are too coarse to interpret individually**; only pooled out-of-fold results are used.
- **Repeated CV limitations [measured arithmetic + literature]:** two 5-fold training sets share 75% of their training curves, so folds and repeats are strongly dependent. Repetition reduces the randomness of the *partition* but not the sampling uncertainty of the *37 curves*, and there is no unbiased estimator of the CV variance (Bengio & Grandvalet 2004; Nadeau & Bengio 2003 — cited from memory, verify before use). Therefore intervals must come from resampling **curves** (a pooled bootstrap or exact binomial), never from the spread across folds or repeats. Spread across repeats/seeds is reported separately as *partition and initialisation variability*.
- CNN training adds a further source of variance (random initialisation). Each configuration is trained with several seeds and the spread is reported.

### 3.2 Is grouped validation necessary?

| Representation (threshold 0.9) | Multi-curve groups | Curves in groups | Groups containing a positive | Groups split across folds, plain stratified (per repeat) | StratifiedGroupKFold: positives per fold / groups shared between train and validation |
|---|---|---|---|---|---|
| High-passed (101 points) | 10 | 24 | 0 | [9, 8, 8, 10, 9] | [8, 7, 7, 7, 8] / 0 |
| Clipped robust-z (slow trends kept) | 9 | 60 | 1 | [8, 8, 8, 9, 9] | [8, 8, 7, 7, 7] / 0 |

**Interpretation [measured + decision].** Highly similar curves exist but are few and mostly negatives; plain stratified CV would split nearly all such groups across folds, while grouped CV keeps them together *without* disturbing the 7–8 positives per fold. Because grouping costs nothing here, I recommend it as the **primary** scheme, with plain stratified CV as a sensitivity analysis. Two caveats: the 0.9 threshold and the similarity representation are arbitrary (sensitivity will be reported), and **no splitting scheme can fix the clustering of positives with each other (§2 item 8)**: that is a property of the class, not of duplicated curves. Leave-one-campaign-out validation, the natural remedy for source confounding, is impossible because there is no campaign metadata.

### 3.3 Leakage control rules [decision]

| Stage | Rule |
|---|---|
| Per-curve operations (robust scaling, clipping, smoothing, detrending) | Use only the curve itself, so there is no cross-sample leakage by construction. Their *parameters* (window, clip level) are hyperparameters and are chosen inside CV only. |
| Any fitted step (feature scaler, PCA, feature selection, class weights, imputation) | Fit on the training portion of each fold only, via a scikit-learn `Pipeline`; never on all training data before splitting. |
| Augmentation | Applied after the split, to training folds only; never to validation or test curves. |
| Early stopping / epoch count | Use an inner stratified hold-out drawn from the *training* portion, never the outer validation fold (otherwise validation leaks into training). |
| Threshold selection | From inner out-of-fold predictions inside the training portion; frozen before touching the outer validation fold or the test set. |
| Hyperparameter and pipeline selection | Small **pre-registered** list (at most about six configurations per model family, listed before running). Because choosing the best of many on the same out-of-fold predictions is optimistically biased (Varma & Simon 2006 — from memory, verify), the *reported* performance of the selected configuration comes from nested CV (outer 5-fold, inner 3-fold). |
| Official test set | Untouched until the end; evaluated once with the frozen pipeline and threshold; never used for any choice, including preprocessing. EDA on the test set is limited to schema and quality checks. |
| Row order | Shuffle immediately after validation, with a fixed seed. Never use the row index as a feature; keep a `sample_id` only for tracking and error analysis. |
| Sanity tests | Label-permutation test (shuffled labels must give chance performance); fold-composition assertions (7–8 positives per fold; each curve validated exactly once per repeat). |

## 4. Preprocessing: evidence-based comparison

**Design [measured, synthetic injection].** A *synthetic* box dip (depths 3, 6, 12 in each curve's own robust σ; widths 5, 15, 40, 100 points) was injected into 100 normal-scale and 100 heavy-scale **real negative** curves (seeded), and each pipeline's output was measured. This is a test of *preprocessing*, not a dataset property and not training data. Limitations are in §2 item 12. *Retention* = recovered dip depth (relative to the adjacent local baseline) ÷ injected depth, in original robust-σ units, so 1.00 = fully preserved. *SNR* = recovered depth ÷ robust noise of the processed curve. Cells show **median (interquartile range)**.

### 4.1 Dip retention, 6σ injected dip, normal-scale curves

| Pipeline | 5 pts | 15 pts | 40 pts | 100 pts |
|---|---|---|---|---|
| z-score (std) | n/a (rescales the whole curve) | n/a (rescales the whole curve) | n/a (rescales the whole curve) | n/a (rescales the whole curve) |
| robust (median/MAD) | 1.00 (0.94–1.05) | 0.98 (0.94–1.03) | 0.99 (0.95–1.02) | 0.95 (0.93–0.98) |
| robust + clip ±5 | 0.82 (0.74–0.89) | 0.82 (0.76–0.86) | 0.83 (0.78–0.88) | 0.83 (0.78–0.86) |
| robust + clip ±10 | 1.00 (0.94–1.05) | 0.98 (0.94–1.03) | 0.99 (0.95–1.02) | 0.95 (0.93–0.98) |
| robust + clip upper only (+5) | 1.00 (0.94–1.05) | 0.98 (0.94–1.03) | 0.99 (0.95–1.02) | 0.95 (0.93–0.98) |
| robust + Savitzky–Golay 11 | 0.79 (0.74–0.84) | 0.97 (0.91–1.02) | 0.97 (0.94–1.01) | 0.94 (0.92–0.97) |
| robust + Savitzky–Golay 31 | 0.06 (0.04–0.07) | 0.80 (0.75–0.83) | 0.96 (0.92–1.01) | 0.94 (0.91–0.97) |
| robust + running-median detrend 101 | 1.00 (0.94–1.04) | 0.98 (0.94–1.04) | 0.93 (0.90–0.97) | 0.10 (0.07–0.12) |
| robust + running-median detrend 301 | 1.00 (0.94–1.05) | 0.99 (0.94–1.04) | 0.98 (0.95–1.01) | 0.94 (0.91–0.96) |
| robust + polynomial(3) detrend | 1.00 (0.94–1.05) | 0.99 (0.94–1.03) | 0.99 (0.95–1.02) | 0.95 (0.93–0.98) |
| robust + polynomial(5) detrend | 1.00 (0.94–1.05) | 0.98 (0.94–1.03) | 0.99 (0.95–1.02) | 0.95 (0.93–0.98) |
| P1: median-301 detrend + clip upper | 1.00 (0.94–1.05) | 0.99 (0.94–1.04) | 0.98 (0.95–1.01) | 0.94 (0.91–0.96) |
| P2: poly(3) detrend + clip upper | 1.00 (0.94–1.05) | 0.99 (0.94–1.03) | 0.99 (0.95–1.02) | 0.95 (0.93–0.98) |
| P3: P1 + SG 11 | 0.79 (0.74–0.84) | 0.97 (0.90–1.02) | 0.97 (0.93–1.00) | 0.93 (0.90–0.97) |

### 4.2 Dip retention, 6σ injected dip, heavy-scale curves

| Pipeline | 5 pts | 15 pts | 40 pts | 100 pts |
|---|---|---|---|---|
| z-score (std) | n/a (rescales the whole curve) | n/a (rescales the whole curve) | n/a (rescales the whole curve) | n/a (rescales the whole curve) |
| robust (median/MAD) | 1.00 (0.99–1.01) | 0.99 (0.97–1.01) | 0.98 (0.93–1.01) | 0.97 (0.92–1.02) |
| robust + clip ±5 | 0.83 (0.72–0.93) | 0.83 (0.75–0.90) | 0.83 (0.77–0.87) | 0.84 (0.80–0.87) |
| robust + clip ±10 | 1.00 (0.99–1.01) | 0.99 (0.97–1.01) | 0.98 (0.93–1.01) | 0.97 (0.92–1.02) |
| robust + clip upper only (+5) | 1.00 (0.99–1.01) | 0.99 (0.97–1.01) | 0.98 (0.93–1.01) | 0.97 (0.92–1.02) |
| robust + Savitzky–Golay 11 | 0.82 (0.79–0.82) | 0.98 (0.94–1.01) | 0.96 (0.91–0.99) | 0.96 (0.91–1.00) |
| robust + Savitzky–Golay 31 | 0.06 (0.04–0.06) | 0.80 (0.76–0.82) | 0.95 (0.89–0.99) | 0.95 (0.90–0.99) |
| robust + running-median detrend 101 | 1.00 (0.99–1.01) | 0.99 (0.95–1.02) | 0.93 (0.87–0.97) | 0.06 (0.01–0.11) |
| robust + running-median detrend 301 | 1.00 (0.99–1.01) | 0.99 (0.95–1.01) | 0.98 (0.92–1.01) | 0.95 (0.89–1.00) |
| robust + polynomial(3) detrend | 1.00 (0.99–1.01) | 0.99 (0.97–1.01) | 0.98 (0.93–1.01) | 0.97 (0.92–1.02) |
| robust + polynomial(5) detrend | 1.00 (0.99–1.01) | 0.99 (0.97–1.01) | 0.98 (0.93–1.01) | 0.97 (0.92–1.02) |
| P1: median-301 detrend + clip upper | 1.00 (0.99–1.01) | 0.99 (0.95–1.01) | 0.98 (0.92–1.01) | 0.95 (0.89–1.00) |
| P2: poly(3) detrend + clip upper | 1.00 (0.99–1.01) | 0.99 (0.97–1.01) | 0.98 (0.93–1.01) | 0.97 (0.92–1.02) |
| P3: P1 + SG 11 | 0.82 (0.79–0.83) | 0.98 (0.93–1.01) | 0.97 (0.91–0.99) | 0.94 (0.88–0.99) |

### 4.3 Dip signal-to-noise, 6σ dip, normal-scale curves (SNR of the injected dip in the processed curve)

| Pipeline | 5 pts | 15 pts | 40 pts | 100 pts |
|---|---|---|---|---|
| z-score (std) | 6.03 (5.66–6.28) | 5.92 (5.64–6.24) | 6.03 (5.79–6.20) | 5.92 (5.77–6.11) |
| robust (median/MAD) | 6.03 (5.66–6.28) | 5.92 (5.64–6.24) | 6.03 (5.79–6.20) | 5.92 (5.77–6.11) |
| robust + clip ±5 | 4.93 (4.42–5.33) | 4.93 (4.54–5.17) | 5.04 (4.73–5.32) | 5.08 (4.84–5.35) |
| robust + clip ±10 | 6.03 (5.62–6.28) | 5.92 (5.63–6.23) | 6.03 (5.79–6.20) | 5.92 (5.77–6.11) |
| robust + clip upper only (+5) | 6.03 (5.66–6.28) | 5.92 (5.64–6.24) | 6.03 (5.79–6.20) | 5.92 (5.77–6.11) |
| robust + Savitzky–Golay 11 | 5.41 (4.96–6.35) | 6.70 (6.14–7.58) | 6.67 (6.14–7.93) | 6.88 (6.14–7.85) |
| robust + Savitzky–Golay 31 | 0.43 (0.33–0.63) | 6.54 (5.34–7.81) | 7.81 (6.56–9.85) | 8.08 (6.62–9.34) |
| robust + running-median detrend 101 | 7.45 (6.58–9.14) | 7.56 (6.39–8.44) | 7.11 (6.36–8.49) | 0.76 (0.65–0.94) |
| robust + running-median detrend 301 | 6.89 (6.23–8.33) | 7.03 (6.12–7.99) | 6.92 (6.32–7.99) | 6.54 (6.11–7.96) |
| robust + polynomial(3) detrend | 6.10 (5.78–6.50) | 6.03 (5.76–6.48) | 6.06 (5.87–6.38) | 6.03 (5.79–6.33) |
| robust + polynomial(5) detrend | 6.22 (5.81–6.63) | 6.13 (5.72–6.72) | 6.16 (5.89–6.53) | 6.13 (5.86–6.56) |
| P1: median-301 detrend + clip upper | 6.89 (6.23–8.33) | 7.03 (6.12–7.99) | 6.92 (6.32–7.99) | 6.54 (6.11–7.96) |
| P2: poly(3) detrend + clip upper | 6.10 (5.78–6.50) | 6.03 (5.76–6.48) | 6.06 (5.87–6.38) | 6.03 (5.79–6.33) |
| P3: P1 + SG 11 | 7.47 (6.26–8.94) | 9.29 (7.56–10.40) | 9.38 (7.94–10.96) | 9.06 (7.68–10.70) |

### 4.4 Amplitude consistency: same injected dip (6σ, 15 points) seen by the model

| Curves | Scaling | Median dip depth in input units | Interquartile range | IQR ÷ median |
|---|---|---|---|---|
| normal | z-score | 4.30 | 3.12–5.25 | 0.50 |
| normal | robust | 5.91 | 5.63–6.20 | 0.10 |
| heavy | z-score | 5.56 | 4.57–6.19 | 0.29 |
| heavy | robust | 5.96 | 5.82–6.08 | 0.04 |

The same physical dip reaches the network with a far more variable amplitude under z-scoring, because the standard deviation is inflated by spikes. Robust scaling keeps it near the injected 6.

### 4.5 Effect of clipping on deep dips (15-point dip, retention)

| Pipeline | normal 3σ | normal 6σ | normal 12σ | heavy 3σ | heavy 6σ | heavy 12σ |
|---|---|---|---|---|---|---|
| clip ±5 | 0.97 (0.87–1.07) | 0.82 (0.76–0.86) | 0.41 (0.38–0.43) | 0.99 (0.94–1.03) | 0.83 (0.75–0.90) | 0.42 (0.37–0.46) |
| clip ±10 | 0.98 (0.89–1.07) | 0.98 (0.94–1.03) | 0.83 (0.80–0.85) | 0.99 (0.95–1.03) | 0.99 (0.97–1.01) | 0.83 (0.79–0.87) |
| clip upper only (+5) | 0.98 (0.89–1.07) | 0.98 (0.94–1.03) | 0.99 (0.96–1.01) | 0.99 (0.95–1.03) | 0.99 (0.97–1.01) | 1.00 (0.98–1.01) |

Symmetric clipping removes part of any dip deeper than the clip level; upper-only clipping cannot, because transits are decreases in brightness.

### 4.6 Slow-trend burden (median share of variance in components slower than ~301 points) after each pipeline, uninjected curves

| Pipeline | normal-scale | heavy-scale |
|---|---|---|
| z-score (std) | 0.097 | 0.116 |
| robust (median/MAD) | 0.097 | 0.116 |
| robust + clip ±5 | 0.144 | 0.129 |
| robust + clip ±10 | 0.133 | 0.145 |
| robust + clip upper only (+5) | 0.139 | 0.119 |
| robust + Savitzky–Golay 11 | 0.177 | 0.158 |
| robust + Savitzky–Golay 31 | 0.261 | 0.229 |
| robust + running-median detrend 101 | 0.018 | 0.030 |
| robust + running-median detrend 301 | 0.026 | 0.038 |
| robust + polynomial(3) detrend | 0.077 | 0.088 |
| robust + polynomial(5) detrend | 0.069 | 0.066 |
| P1: median-301 detrend + clip upper | 0.031 | 0.039 |
| P2: poly(3) detrend + clip upper | 0.108 | 0.094 |
| P3: P1 + SG 11 | 0.052 | 0.046 |

Failure mode found: running-median detrending returns exactly zero on noise-free monotone curves, making the MAD zero. Fallback events (MAD = 0, std used instead) over all calls: {'robust_med101': 26, 'robust_med301': 1, 'candB_med301_clipup5': 1}. A guarded rescale is mandatory.

### 4.7 Reading the evidence

| Option | Evidence in this report | Verdict |
|---|---|---|
| Standard (z-score) normalization | Dip amplitude seen by the model is about 5–7× more variable across curves (IQR ÷ median) than with robust scaling (§4.4); SNR is unchanged because SNR is scale-free | Not used as the baseline; kept as a labelled comparison only |
| Robust normalization | Preserves dips (≈1.00) with consistent amplitude (§4.1–4.4) | **Baseline foundation** |
| Clipping | Symmetric ±5 shrinks a 6σ dip to ~0.82 and a 12σ dip to ~0.41; ±10 harms only very deep dips; upper-only keeps dips fully (§4.5). Upward spikes are common, downward ones rare [measured, §5.1 of the deep review] | Upper-only only; downward values never clipped by default |
| Smoothing (Savitzky–Golay) | Window 11 keeps ≥15-point dips but cuts 5-point dips to ≈0.79; window 31 nearly erases 5-point dips (≈0.06). SNR improves only for longer dips. Real durations in points are unknown | Off by default; window 11 as a labelled ablation only |
| Detrending | Running median (301) and polynomial (3) keep dips up to 100 points (~0.94–0.95) and raise SNR (median-301: 5.9 → 7.0; polynomial: 5.9 → 6.0, i.e. marginal); window 101 erases 100-point dips (≈0.1) and hit the zero-MAD failure most often. Slow-trend burden falls (§4.6). False-dip risk near steps/edges **untested** | Recommended, but as one of two controlled alternatives; window must be ≥ ~3× the longest dip of interest |

### 4.8 Recommended pipelines for controlled experiments [decision]

| ID | Pipeline (in order) | Role | Why |
|---|---|---|---|
| P0 | validate → robust scaling (median/MAD, guarded) → keep all points | **Baseline pipeline** | Fewest assumptions; dip-preserving; consistent amplitude. Any benefit of the other pipelines must be shown against this |
| P1 | P0 → subtract running median (301) → re-scale (guarded) → clip upper only at +5 | **Primary alternative** | Targets the measured slow-trend problem; highest SNR gain in the test; retention ≥0.94 up to 100-point dips |
| P2 | P0 → subtract polynomial (order 3, iterative 3σ-clipped fit) → re-scale → clip upper only at +5 | Second alternative | No window-size hazard and no zero-MAD failure observed; smaller SNR gain and weaker trend removal |
| P3 | P1 + Savitzky–Golay window 11 | Ablation only | Raises SNR for long dips but costs short dips (≈0.79 at 5 points) |

All pipelines are compared on identical folds. The list is fixed *before* modelling to limit selection bias. Pipeline choice is a hyperparameter and follows §3.3.

## 5. Final Phase 1 report

### 5.1 Confirmed findings [measured]

| Finding | Value |
|---|---|
| Train / test shape | [5087, 3198] / [570, 3198]; 3197 flux values per curve |
| Labels | train {'1': 5050, '2': 37}, test {'1': 565, '2': 5} (keys 1 = no confirmed planet, 2 = confirmed host, per §1) |
| Positive fraction | 0.73% (train), 0.88% (test); always predicting label 1 scores 99.27% / 99.12% accuracy |
| Data quality | NaN 0+0, inf 0+0, duplicate rows 0+0, train/test exact-duplicate curves 0 |
| Row order | Positives are exactly the first 37 train rows and first 5 test rows; the rule `−row_index` has AUC 1.0 (train) and 1.0 (test); an unshuffled last-20% hold-out contains 0 positives |
| Scale and outliers | 265 train curves with std > 1000, 4 of them positive; heavy curves are mostly broadly high-amplitude (median points beyond ±5σ: 0.0), while normal-scale curves have median 8.0 points above +5σ vs 1.0 below −5σ |
| Slow trends | Many curves carry large slow trends despite PDC (gallery: monotone decline, long wandering variability); the data are **not** pre-detrended |
| Fine-scale clustering of positives | 29/37 positives have a positive as nearest neighbour (high-passed); random sets give a mean of 0.234 (max 3); feature-matched negative sets give a mean of 0.667 (max 5); sensitivity {'no_highpass': 8, '51': 29, '101': 29, '201': 28, '401': 17} |
| Simple-feature separability (descriptive, no fitting) | p2p_ratio: train AUC 0.256 (95% CI 0.188–0.329), test 0.166; log10 robust scale: train AUC 0.729 (95% CI 0.664–0.792), test 0.755; low-frequency variance fraction: train AUC 0.706 (95% CI 0.603–0.805), test 0.675 |
| Preprocessing evidence | §4 (synthetic injection; see limitations) |

### 5.2 Remaining uncertainties

| ID | Uncertainty | Status |
|---|---|---|
| U1 | Exact label semantics: validated vs mass-confirmed planets in LABEL 2; whether candidates/false positives sit in LABEL 1; labelling date | Unresolvable from the files; read the Kaggle page |
| U2 | **H1 — cause of the positives' fine-scale clustering and smoothness.** Candidate explanations: positives drawn from other K2 campaigns with different systematics or processing [S2, S3]; selection effects; shared instrument noise. Not explained by scale, smoothness or low-frequency share (§2 item 8) | **Open — highest risk to the project's scientific claims** |
| U3 | Origin of isolated upward spikes (cosmic rays, flares, thruster-related systematics [S11]) and of slow trends (residual systematics vs stellar variability) | Hypothesis; no quality flags or centroids in the data |
| U4 | Whether LABEL 1 stars contain undiscovered or unconfirmed planets (label noise) | Unquantifiable |
| U5 | Time sampling: uniform 29.4-min cadence assumed; 3,197 points vs ~3,389 expected; gaps unknown | Hypothesis (§1.5) |
| U6 | Whether detrending creates false dips near sharp steps/edges | Untested (EDA experiment E4) |
| U7 | Realistic transit depths/durations in this dataset | Unknown; the injection grid is arbitrary |
| U8 | Whether train-set positives that resemble each other are independent stars | Unknown (no IDs) |

### 5.3 Scientific limitations (to be stated in the README and dashboard)

1. **Only 37 training and 5 test positives.** Even a perfect test result (5/5) has a 95% interval of [0.478, 1.0]; results are *exploratory*.
2. **Label meaning is narrow**: confirmed-host star versus not-labelled-host; candidates and false positives are not separated; "no confirmed planet" is not "no planet".
3. **A model score is a candidate-ranking score, not a probability that a planet exists**, and not scientific confirmation. No probability calibration is established.
4. **Possible shortcut learning**: positives differ from negatives in smoothness and scale and cluster at fine scale, which might reflect data provenance or processing and not transits. A high score would not prove transit detection until the shortcut audit (D9) is passed.
5. **No timestamps or star IDs**: no period folding, no physical transit fitting, no cross-matching to NASA catalogues, no discovery claims.
6. **Single campaign (K2 C3) for >99% of the data**, so generalisation to other fields, stars and cadences is untested.
7. **All preprocessing evidence is from synthetic box-dip injection** with arbitrary depths and durations.

### 5.4 Final methodological decisions [decision]

| ID | Decision |
|---|---|
| D1 | Binary mapping {1→0, 2→1}; names "no confirmed planet in this dataset" / "confirmed-host star"; loader raises on any other value. |
| D2 | Official test set untouched until one final evaluation; never used for any decision; not replaced or merged. A supplementary analysis that pools train and test is allowed only with your explicit approval and separate labelling. |
| D3 | Shuffle with fixed seed immediately after validation; `sample_id` for tracking only; label-permutation sanity test in Phase 4. |
| D4 | Primary CV: repeated `StratifiedGroupKFold` (5 folds × 5 repeats, different seed each repeat) on train only, groups = connected components of curves with correlation > 0.9 in the union of both representations; plain stratified CV as sensitivity analysis. |
| D5 | Nested CV for the reported performance of the selected configuration; at most ~6 pre-registered configurations per model family; inner hold-out for early stopping and thresholds. |
| D6 | Primary metric: pooled out-of-fold PR-AUC (plus ROC-AUC). Operating-point precision/recall/F1 at inner-selected thresholds with exact binomial intervals and a pooled curve-level bootstrap; raw counts (TP, FP, FN, TN) always shown; accuracy never primary. |
| D7 | Preprocessing: P0 baseline; P1 and P2 as controlled alternatives; P3 ablation only (§4.8). z-score, symmetric clipping, SG ≥ 31 and median-101 excluded from the main comparison. |
| D8 | Guarded rescaling and logging of every zero-MAD event; non-finite values after any step raise an error. |
| D9 | **Shortcut audit before the CNN**: baselines on non-transit features only (scatter ratio, scale, low-frequency share, lag-1 autocorrelation); label-permutation test; repeat the single-feature and clustering analyses after P1 and P2 detrending. If non-transit features match the CNN's PR-AUC, the CNN's score is not attributed to transit detection. |
| D10 | Imbalance: class weights computed per training fold; threshold tuning; augmentation only after detrending (never circular shifts on trending curves), small non-circular shifts and noise matched to the measured noise, training folds only; no SMOTE on raw series; synthetic injection only as a labelled ablation, never in evaluation. |
| D11 | Provenance language per §1.4 in README and dashboard; scores called model scores. |
| D12 | Reproducibility: `SeedSequence`-spawned generators per component, raw-hash assertions, library-version logging, config snapshot saved with every experiment. |
| D13 | No "better than" claim without paired, curve-level bootstrap evidence on identical folds; CNN reported against baselines even if it does not win. |

### 5.5 Recommended EDA experiments (Phase 2; none trains a model)

| ID | Experiment | Question it answers | Decision it informs |
|---|---|---|---|
| E1 | Gallery of all 37 train positives alongside seeded random negatives and negatives matched on scale/smoothness; annotate spikes and trends | What do positives look like; are the matched negatives visually distinguishable? | U2, D9 |
| E2 | Median power spectral density and autocorrelation function by class (with bootstrap bands) | Where in frequency do the classes differ (the 'texture' difference)? | U2; whether high-frequency or shared-systematic structure drives clustering |
| E3 | Re-run single-feature AUCs and nearest-neighbour clustering after P1 and P2 detrending, and on spike-masked curves | Does the class structure survive removal of slow trends and spikes? | D7, D9 |
| E4 | Detrending stress test on *un-injected* curves: count new dips created near steps and edges; sweep median window 101/201/301/501 against dip width | Does detrending create false dips; which window is safe? | U6, D7 |
| E5 | Blinded visual review: after P0/P1, display the 37 positives mixed with 37 matched negatives in random order with IDs hidden; record visible periodic dips | How many positives show any dip a human can see at all? | Realistic expectations for the CNN; U7 |
| E6 | Group listing and visualisation of similar-curve groups (both representations, thresholds 0.8/0.9/0.95) | Which curves are grouped; is the threshold choice stable? | D4 |
| E7 | Spike catalogue: indices, signs and clusters of |robust z| > 5 excursions, saved as metadata (not deleted); spike counts versus class | Are upward spikes class-related or artefactual? | D7 (clipping) |
| E8 | Optional: box-least-squares scan on detrended curves using the sample index as time (assumes uniform cadence) as a classical, interpretable baseline feature | Does a classical periodic-dip statistic separate the classes at all? | Baseline features; U5 caveat |
| E9 | Test-set EDA restricted to schema, NaN/inf, scale quality checks and label counts | Is the test set consistent with train in format and quality? | Loader tests only; never modelling decisions |

## 6. What remains before Phase 2

1. Your approval of §5.4 (especially D4, D5, D9) or requested changes.
2. Your Python version, operating system and Colab/GPU plan (to pin versions in `requirements.txt`).
3. Your own reading of the original Kaggle dataset page, to confirm §1.2 (I could only read mirrors).
4. Phase 2 will then start with the project skeleton, `config.yaml`, the data loader with tests and the EDA modules (E1–E9 in stages).

## 7. Files and commands

| File | Role |
|---|---|
| `scripts/inspect_dataset.py` → `reports/evaluation/phase1_inspection.json` | Structure, labels, quality, hashes |
| `scripts/phase1_deep_review.py` → `phase1_deep_review.json`, `p1_*.png` | Uncertainty tables, outliers, similarity, ordering, first injection test |
| `scripts/phase1_audit.py` → `phase1_audit.json` | Independent cross-checks, null/matched controls, AUC inference, run-length control, extended preprocessing comparison, CV verification |
| `scripts/build_phase1_report.py` → `reports/phase1_final_review.md` | Builds this report from the JSON files |

```bash
pip install numpy pandas scipy matplotlib scikit-learn
python scripts/inspect_dataset.py          # ~1 min
python scripts/phase1_deep_review.py       # ~30 s
python scripts/phase1_audit.py             # ~1 min
python scripts/build_phase1_report.py      # builds this report
```

**Testing.** (1) Raw-file hashes: `sha256sum data/raw/*.csv` must equal the values in the inspection JSON; the audit aborts if not. (2) Expected values: positives per validation fold `[8,8,7,7,7]` per repeat; positive→positive nearest neighbours 29/37 (window 101); `D_ordering` AUC 1.0. (3) Determinism: run the audit twice; the JSON should be identical. (4) Failure test: point `--data-dir` at an empty folder; the scripts must stop with a clear message.

## 8. References

- **[S1]** Kaggle dataset page (only metadata retrievable) — https://www.kaggle.com/datasets/keplersmachines/kepler-labelled-time-series-data
- **[S2]** Data-portal mirror of the Kaggle description — https://baselight.app/u/kaggle/dataset/keplersmachines_kepler_labelled_time_series_data
- **[S3]** ExoSGAN and ExoACGAN: Exoplanet Detection using Adversarial Training Algorithms (describes K2 Campaign 3 origin and PDC-SAP flux) — https://arxiv.org/pdf/2207.09665
- **[S4]** Machine Learning for Exoplanet Detection: A Comparative Analysis Using Kepler Data — https://arxiv.org/pdf/2508.09689
- **[S5]** Public project README mirror of the dataset label description — https://awesome.ecosyste.ms/projects/github.com%2Fkeyurparalkar%2Fexoplanet-hunting-in-deep-space
- **[S6]** NASA Exoplanet Archive, K2 Planets and Candidates table: column definitions (dispositions) — https://exoplanetarchive.ipac.caltech.edu/docs/API_k2pandc_columns.html
- **[S7]** NASA Exoplanet Archive, targets excluded or demoted (false-positive planets) — https://exoplanetarchive.ipac.caltech.edu/docs/removed_targets.html
- **[S8]** Crossfield et al. 2016, 197 Candidates and 104 Validated Planets in K2's First Five Fields — https://arxiv.org/abs/1607.05263
- **[S9]** Kepler/K2 science website, data products (cadence) — https://keplergo.github.io/KeplerScienceWebsite/data-products.html
- **[S10]** Campaign 3 duration (nominal 80 d, actual 69.2 d), Astronomy & Astrophysics — https://www.aanda.org/10.1051/0004-6361/201629059
- **[S11]** K2 Campaign 3 data release notes (SAP and PDCSAP; thruster-firing quality flags) — https://keplergo.github.io/KeplerScienceWebsite/k2-campaign-3-data-release.html
- **[S12]** Description of SAP vs PDCSAP flux and removal of systematic long-term trends — https://iopscience.iop.org/article/10.3847/1538-4357/ab041c
- **[S14]** Robust vetting of K2 candidates (DAVE): definitions of false positives vs false alarms, K2 candidate/false-positive reclassification — https://arxiv.org/pdf/1901.07459
- **[S13]** Glass & Jin, Stanford CS229 (sources of Kepler false positives) — https://cs229.stanford.edu/proj2014/David%20Glass,%20Xiaofan%20Jin,%20Searching%20for%20exoplanets%20in%20the%20Kepler%20public%20data.pdf

From memory, **verify before citing in the README**: Clopper & Pearson (1934); Nadeau & Bengio (2003, *Machine Learning*); Bengio & Grandvalet (2004, *JMLR*); Varma & Simon (2006, *BMC Bioinformatics*).
