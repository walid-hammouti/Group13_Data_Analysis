# Data

- `raw/` — untouched copy of the original file
- `data_quality_report.csv` — checks from Tasks 1-4
- `leakage_review.csv` — leakage decisions from Task 5
- `Exploratory_Data.csv`, `class_distribution.csv` — exploration from Tasks 6-7
- `data_clean.csv`, `data_metadata.csv` — cleaned dataset + metadata from Tasks 8-9
- `cleaning_decisions.csv`, `dataset_manifest.json` — rules and manifest from Tasks 8-9
- `Exploratory_temporal.csv` — time-axis checks per variable × sensor (Step 1; cycle tests added in Step 3)
- `spatial_diagnostics.csv`, `sensor_zone_cross_tab.csv` — sensor/zone/coordinate diagnostics (Step 2)
- `lead_lag_analysis.csv` — cross-correlations at lags -6 h..+6 h per pair (Step 4; future lags flagged not usable)
- `dev_index.csv`, `gap_index.csv`, `test_index.csv`, `split_summary.json` — chronological holdout split (Step 5)
- `splits_stratified.csv`, `splits_stratified.json`, `stratified_class_counts.csv`, `stratified_cv_config.json` — stratified 10×3 folds (Step 6)
- `splits_temporal.csv`, `splits_temporal.json`, `temporal_fold_summary.csv`, `temporal_class_counts.csv`, `temporal_cv_config.json` — expanding temporal folds, gap 48 (Step 7)
- `temporal_features.csv`, `temporal_feature_manifest.json` — hour cycle + past-only lags/rolling per sensor (Step 10)
- `splits_spatial.csv`, `splits_spatial.json`, `spatial_cv_config.json` — spatial group decision, no splits created (Step 8)
- `temporal_features.csv`, `temporal_feature_manifest.json` — hour cycle + past-only lags/rolling per sensor (Step 10)
- `fold_metrics.csv`, `fold_predictions.csv`, `experiment_config.json` — Step 11 stratified+temporal experiments, own rows (test untouched)
- `spatial_experiment_config.json` — Step 11 spatial outcome: not evaluated, invalid groups (supporting file)
- `compare_cv_results.csv` — Step 11 comparison aggregates, mean/std over folds (spatial rows empty, n_folds = 0)

The original `precision_agriculture_dataset.csv` can stay in the folder above the repo or in `Data/`. The notebooks find it either way.
