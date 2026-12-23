# Group13_Data_Analysis

Hi, this is HAMMOUTI Walid and FERKIOUI Akram, and this is our Part 1 mini-project.

## Notebooks (in order)

1. **`notebooks/01_load_and_check.ipynb`** — Tasks 1-4 (branch `data/01-load-check`, merged)
   Loads the raw file, keeps an untouched copy in `Data/raw/`, adds `row_id`, checks missing/duplicates/timestamps/types/impossible values.
   → `Data/data_quality_report.csv`

2. **`notebooks/02_leakage_and_exploration.ipynb`** — Tasks 5-7 (branch `data/02-leakage-eda`)
   Leakage check, target distribution, summaries and pictures. Nothing is fitted here.
   → `Data/Exploratory_Data.csv`, `Data/class_distribution.csv`, `Data/leakage_review.csv`, figures in `Results/Figures/`

3. **`notebooks/03_cleaning.ipynb`** — Tasks 8-9 (branch `data/03-cleaning`)
   Fixed rules only: remove the leakage columns, move metadata out, parse types. No rows removed, nothing learned from the data.
   → `Data/data_clean.csv`, `Data/data_metadata.csv`, `Data/cleaning_decisions.csv`, `Data/dataset_manifest.json`

4. **`notebooks/04_time_axis.ipynb`** — Step 1 (branch `analysis/step01-time-axis`)
   Timestamp axis only: order, 30-minute interval, gaps, sparse periods. The file as a whole is a perfect 30-min grid, but each sensor is sparse (~500 records, ~96% empty slots).
   → `Data/Exploratory_temporal.csv`, `Results/Figures/timestamp_checks.png`

5. **`notebooks/05_sensors_and_zones.ipynb`** — Step 2 (branch `analysis/step02-spatial`)
   Sensors/zones/coordinates diagnostics. Every sensor is in every zone and lat/lon change every record, so there is no spatial grouping to use.
   → `Data/spatial_diagnostics.csv`, `Data/sensor_zone_cross_tab.csv`, `Results/spatial_group_decision.md`

6. **`notebooks/06_cycles.ipynb`** — Step 3 (branch `analysis/step03-cycles`)
   ACF/PACF, ADF/KPSS, Ljung-Box, hourly/daily profiles, target drift. Strong daily cycle on the global grid, no seasonal cycle and no drift; per-sensor lags are in record order (irregular), said plainly in the file.
   → `Data/Exploratory_temporal.csv` (Step 3 tests added), figures `acf_pacf.png`, `seasonality_mesure.png`, `target_drift_mesure.png`, `date_per_hour.png`

7. **`notebooks/07_lead_lag.ipynb`** — Step 4 (branch `analysis/step04-lead-lag`)
   Cross-correlations at lags -6 h..+6 h. Lag 0 wins for the 40 pairs with a real correlation; the other pairs' best lags are tiny noise (max |corr| 0.029) and the big links vanish after removing the hour-of-day mean: no variable clearly leads another by hours. Future-directed lags are flagged not usable.
   → `Data/lead_lag_analysis.csv`, `Results/Figures/lead_lag_plot.png`

8. **`notebooks/08_holdout_split.ipynb`** — Step 5 (branch `split/step05-holdout`)
   Chronological holdout: last 20% is the locked test, 48 rows (24 h) before it are the gap, the rest is development.
   → `Data/dev_index.csv`, `Data/gap_index.csv`, `Data/test_index.csv`, `Data/split_summary.json`

9. **`notebooks/09_stratified_kfold.ipynb`** — Step 6 (branch `split/step06-stratified`)
   Stratified 10-fold × 3 repeats (seeds 42/43/44) inside development only — gap and test untouched.
   → `Data/splits_stratified.csv`, `Data/splits_stratified.json`, `Data/stratified_class_counts.csv`, `Data/stratified_cv_config.json`

10. **`notebooks/10_temporal_split.ipynb`** — Step 7 (branch `split/step07-temporal`)
    TimeSeriesSplit: 5 expanding folds with a 48-row (24 h) gap, development only.
    → `Data/splits_temporal.csv`, `Data/splits_temporal.json`, `Data/temporal_fold_summary.csv`, `Data/temporal_class_counts.csv`, `Data/temporal_cv_config.json`

11. **`notebooks/11_group_splits.ipynb`** — Step 8 (branch `split/step08-group`)
    Spatial groups re-checked on development rows: sensor/zone/coordinates are not places, so no GroupKFold splits are created — the files record the decision instead.
    → `Data/splits_spatial.csv`, `Data/splits_spatial.json`, `Data/spatial_cv_config.json`, `Results/spatial_group_decision.md` (updated)

12. **`notebooks/12_preprocessing_pipeline.ipynb`** — Step 9 (branch `model/step09-pipeline`)
    Preprocessing fitted on training folds only (imputation, clipping, scaling, encoding), with leakage test — all in the notebook.
    → leakage test in the notebook

13. **`notebooks/13_temporal_features.ipynb`** — Step 10 (branch `model/step10-features`)
    Hour sin/cos + lag-1/lag-2/rolling mean of the previous 3 records, per sensor, past values only.
    → `src/temporal_features.py`, `Data/temporal_features.csv`, `Data/temporal_feature_manifest.json`

14. **`notebooks/14_experiments_strat_temporal.ipynb`** — Step 11 strat+temporal (branch `model/step11-strat-temporal`)
    9 candidate models, C1 on stratified 5-fold + temporal folds, C2-C5 one change at a time (stratified, 4 models). Trees ~0.99 macro F1 on both schemes; temporal features give no general gain.
    → `Data/fold_metrics.csv`, `Data/fold_predictions.csv`, `Data/experiment_config.json`

15. **`notebooks/15_experiments_spatial.ipynb`** — Step 11 spatial (branch `model/step11-spatial`)
    Spatial groups re-checked: not valid places, so no spatial scores — recorded as decision rows instead.
    → `Data/fold_metrics.csv` (own rows appended), `Data/spatial_experiment_config.json`

16. **`notebooks/16_comparison.ipynb`** — Step 11 comparison (branch `model/step11-comparison`)
    Mean/std over folds for every model and config, confusion matrices for the best model, comparison figure and discussion. Spatial stays "not evaluated" in the table.
    → `Data/compare_cv_results.csv`, `Results/Figures/confusion_matrix.png`, `Results/Figures/cv_results_comparison.png`, `Results/step11_discussion.md`

17. **`notebooks/17_assigned_models.ipynb`** — Step 11 assigned models (branch `model/step11-assigned-models`)
    Extra Trees, MLP variants and Stacking (our assigned models) on the same folds under C1; rows appended to the Step 11 files.
    → `Data/assigned_models_config.json`

18. **`notebooks/18_leakage_checks.ipynb`** — leakage checks (branch `release/leakage-checks`)
    All mandatory checks recorded (9 pass, 2 not-applicable documented, 1 known C5 limitation documented).
    → `src/leakage_checks.py`, `Results/leakage_check_results.csv`

19. **`notebooks/19_assigned_preprocessing.ipynb`** — assigned-model preprocessing comparisons (branch `release/leakage-checks`)
    Extra Trees C4, MLP C2/C3, Stacking C4 vs their C1 results — no material difference anywhere.
    → `Data/assigned_preprocessing_config.json`

## Run it

```bash
pip install -r requirements.txt
```

Then open a notebook and **Run All**. The dataset (`precision_agriculture_dataset.csv`) can be in the folder above the repo, in `Data/`, or in `Data/raw/` — the notebooks find it.

Notebook order for a full from-scratch run: `01`–`15` in order, then **`17`, `19`, `16`, `18`** (16 aggregates the assigned-model rows from 17/19; its self-check also passes if run numerically earlier, just without those rows).

## What we found so far

- 15,000 rows, 32 columns. No missing values, no duplicates, no impossible values. Timestamps: 2024-01-01 to 2024-11-08, in order, every 30 minutes.
- The irrigation columns (`irrigation_status`, `irrigation_amount_l`, `water_flow_rate_l_min`) just repeat Dry_Stress, so we remove them at the cleaning step.
- Classes are unbalanced: Optimal 42.6%, Dry_Stress 23.7%, Adverse 22.4%, High_Humidity 7.3%, Heat_Stress 4.0%.
- Target: `environmental_condition` — multi-class environmental stress states, confirmed in the project brief (§4 main task, §5.2 target drift).

## Next

Report and slides (23 Dec, HAMMOUTI Walid + FERKIOUI Akram): branch `docs/report-slides`.
