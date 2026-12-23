# Raw dataset files

Place the original Kaggle files here: `exoTrain.csv` and `exoTest.csv`.

These are immutable inputs. Do not edit, re-save, reformat, or overwrite them with processed data. Expected byte sizes and SHA-256 digests are recorded in the root `config.yaml` and Phase 1 inspection JSON.

Dataset source: https://www.kaggle.com/datasets/keplersmachines/kepler-labelled-time-series-data

The GitHub repository uses Git LFS for CSVs. A pointer text file is not a usable dataset; run `git lfs pull` and verify the resulting file.
