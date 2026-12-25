# Phase 3 decision log

## 2026-12-24
- The researcher states they did not run any training and have no separate Phase 2 work.
  The historical ROC-AUC 0.72 / recall 0.80 page is therefore treated as unsupported. Do not cite it.
- The researcher authorised the work needed to proceed. Recorded as approval to review the fix branch
  and begin the baseline and data-quality work. Methodological choices remain open to revision.
- Disclosure for the manuscript: Phase 1 computed statistics using official test labels.
- WP3.1 code is written and tested on synthetic data. It has NOT been run on the real training data.
- Outstanding: Phase 2 experiments E1-E7, environment pinning, real-data verification.

## 2026-12-24 (after the first real-data run of WP3.1)
- Observed (training data): median is exactly 0 for 5,050/5,050 non-planet curves and 6/37 planet curves.
  Inference: the classes were not prepared identically. Report as a dataset limitation.
- Approved by the researcher: delete, fill and clip nothing; median-centre each curve before modelling.
- WP3.3 criteria are fixed in configs/preprocessing.yaml before the first real-data run.
  Normalization methods are shortlisted on dip preservation, not on classifier score.
- Fixed: WP3.1 run records always reported uncommitted changes (Git was checked after writing output).
