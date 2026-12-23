# Exoplanet Finder

A reproducible research project for exploratory analysis and machine-learning experiments on the labelled Kepler/K2 light-curve dataset. The current repository contains the Phase 1 dataset inspection and scientific audit. **Phase 2 begins with advanced EDA and scientific validation; no model-performance or exoplanet-discovery claim is made by this repository.**

## Project status

- Phase 1 analysis scripts and saved reports are under `Scripts/` and `Reports/`.
- Raw data belongs in `Data/Raw/`; generated reports belong in `Reports/Evaluation/` and figures in `Reports/Figures/`.
- The raw training CSV is tracked through Git LFS. A Git LFS pointer is not the dataset itself: clone with Git LFS and verify the downloaded file before running analysis.
- The official test split must remain untouched for model selection. The Phase 1 scripts inspect it descriptively; later modelling must not use it for tuning.

## Repository layout

```text
ExoPlanet-Finder/
├── Data/
│   ├── Raw/                 # exoTrain.csv and exoTest.csv (not committed as ordinary files)
│   └── Processed/           # derived data; keep raw data immutable
├── Reports/
│   ├── Evaluation/          # machine-readable JSON reports
│   └── Figures/             # figures and the Phase 1 review
├── Scripts/                 # Phase 1 inspection, review, audit and report builder
├── dashboard/               # Streamlit research dashboard
├── models/                  # reserved for later model artefacts
├── notebooks/               # exploratory notebooks
├── tests/                   # automated checks
├── requirements.txt
├── config.yaml
└── README.md
```

## 1. Clone and retrieve the data

Install Git and Git LFS, then:

```bash
git lfs install
git clone https://github.com/theTerminatorrr/ExoPlanet-Finder.git
cd ExoPlanet-Finder
git lfs pull
git lfs ls-files
```

Check the training file. It must be a CSV, not a short text pointer:

```bash
python -c "from pathlib import Path; p=Path('Data/Raw/exoTrain.csv'); print('exists:',p.exists(),'bytes:',p.stat().st_size if p.exists() else 0); print('pointer:',p.read_text(errors='ignore')[:80].startswith('version https://git-lfs.github.com/spec/v1') if p.exists() and p.stat().st_size < 1024 else False)"
```

The expected Phase 1 training-file size is **262,223,348 bytes** and SHA-256 is:

`6f04167636d2fcdce44af6fd5cbef359d8af033ce8457d8c8e917fdb822e044c`

The expected test-file size is **28,907,068 bytes** and SHA-256 is:

`0b9f9aabcaf4058fd38d99431e61e29eeb031d5073c3b74f6139a917356bd163`

If LFS retrieval fails, download the original files from the Kaggle dataset page:
https://www.kaggle.com/datasets/keplersmachines/kepler-labelled-time-series-data

You may use the Kaggle CLI after configuring your Kaggle API credentials:

```bash
pip install kaggle
kaggle datasets download -d keplersmachines/kepler-labelled-time-series-data -p Data/Raw --unzip
```

Place the two files exactly at `Data/Raw/exoTrain.csv` and `Data/Raw/exoTest.csv`. Do not commit the raw CSVs as ordinary Git blobs.

## 2. Environment setup

Python 3.10 or 3.11 is recommended.

### Linux / macOS

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Google Colab

```python
!git clone https://github.com/theTerminatorrr/ExoPlanet-Finder.git
%cd ExoPlanet-Finder
!pip install -r requirements.txt
!git lfs install
!git lfs pull
```

If Git LFS is unavailable in the Colab runtime, retrieve the two CSV files through Kaggle API or upload them to the exact `Data/Raw/` directory. Verify file size and SHA-256 before analysis.

## 3. Run Phase 1 scripts

Run from the repository root:

```bash
python Scripts/inspect_dataset.py
python Scripts/phase1_deep_review.py
python Scripts/phase1_audit.py
python Scripts/build_phase1_report.py
```

All default paths are now case-correct for Linux and Colab:

- Inputs: `Data/Raw/`
- JSON outputs: `Reports/Evaluation/`
- Figures and final review: `Reports/Figures/`

Use `--help` on a script to inspect its supported path overrides.

## 4. Tests

```bash
python -m pytest -q
```

Tests cover repository path conventions, data-file integrity checks, LFS pointer detection, schema/label validation and key project configuration. The scientific scripts still require the real dataset and their full analyses are not run by the lightweight CI suite.

## 5. Research dashboard

Launch the read-only dashboard:

```bash
streamlit run dashboard/app.py
```

The dashboard presents the saved Phase 1 inspection and audit reports when available. It does not train a model, alter raw files, or claim that a model score confirms a planet. Missing reports or data are shown as explicit status messages.

## Scientific and methodological guardrails

1. `LABEL=2` means a confirmed-host star in the dataset's documented labelling; `LABEL=1` means not labelled as a confirmed-host star. It does **not** establish that a star has no planet.
2. There are only 37 positive training examples and 5 positive official-test examples in the saved Phase 1 inspection. Uncertainty is therefore substantial.
3. Never use the official test set for preprocessing selection, feature selection, threshold selection, model selection, or early stopping.
4. Keep raw data read-only. Store hashes and provenance for derived data.
5. Fit any population-level preprocessing only within the training portion of each CV fold. Apply augmentation to training folds only.
6. Treat synthetic injection experiments as preprocessing diagnostics, not real planet detections.
7. Report raw confusion counts and precision/recall alongside PR-AUC; accuracy is not the primary metric for this highly imbalanced dataset.
8. A model score is a ranking score unless probability calibration has been explicitly evaluated. It is not scientific confirmation.

## Data provenance

Dataset: [Kepler labelled time-series data (Kaggle)](https://www.kaggle.com/datasets/keplersmachines/kepler-labelled-time-series-data).

The Phase 1 review documents label caveats and the limits of row-level verification. This project does not have star identifiers or timestamps in the two CSVs, so do not claim row-level cross-matching or period-folded transit validation from these files alone.

## Contributing / workflow

Use feature branches and pull requests. Do not push large raw data or generated bulky model checkpoints to ordinary Git. Update this README when commands, data provenance, or scientific decisions change.
