# Start here

## Run the current step
1. Copy your `exoTrain.csv` and `exoTest.csv` into `Data\Raw\` (replace the files there).
2. Double-click `RUN.bat` (needs Python 3.11 and an internet connection the first time).
3. Send the two printed tables: dip retention and preparation clues.

## Where Phase 3 stands
| Step | Status |
|---|---|
| Baseline repair | Done |
| WP3.1 Data quality | Run on real training data; written report still to do |
| WP3.2 Cleaning | Approved: delete, fill and clip nothing; written report still to do |
| WP3.3 Normalization | Code ready; NOT yet run on real data |
| WP3.4 Detrending to WP3.9 Validation | Not started |
| Phase 2 experiments E1-E7 | Outstanding |

## Finding to remember
In the training data, the median is exactly 0 for all 5,050 non-planet curves but only 6 of 37 planet
curves. Each curve is therefore median-centred before modelling.

## Folders
- `Scripts/phase3/` programs you run
- `src/preprocessing/` reusable code
- `tests/` automatic checks
- `configs/` settings
- `Reports/Phase3/` results and decision log
