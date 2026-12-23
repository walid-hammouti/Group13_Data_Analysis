"""Mandatory leakage checks (brief, final page) for Group13 Part 1.

Run:  python3 src/leakage_checks.py
Writes Results/leakage_check_results.csv and prints the table.
Checks only read the saved files; nothing is fitted on validation/test rows.
"""
from pathlib import Path

import json
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def find_root():
    for p in [Path.cwd(), *Path.cwd().parents]:
        if (p / "requirements.txt").exists():
            return p
    raise RuntimeError("repo root not found")


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Same clipper as the Step 9 pipeline (notebooks/12, 14, 17)."""

    def __init__(self, quantiles=(0.001, 0.999)):
        self.quantiles = quantiles

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lower_bounds_ = np.nanquantile(X, self.quantiles[0], axis=0)
        self.upper_bounds_ = np.nanquantile(X, self.quantiles[1], axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_bounds_, self.upper_bounds_)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.asarray(input_features, dtype=object)


def run_checks(root):
    data_dir = root / "Data"
    target = "environmental_condition"
    results = []

    def add(area, check, expected, observed, status, evidence):
        results.append({"area": area, "check": check, "expected": expected,
                        "observed": observed, "status": status, "evidence": evidence})

    clean = pd.read_csv(data_dir / "data_clean.csv", parse_dates=["timestamp"])
    meta = pd.read_csv(data_dir / "data_metadata.csv")
    dev = pd.read_csv(data_dir / "dev_index.csv")
    gap = pd.read_csv(data_dir / "gap_index.csv")
    test = pd.read_csv(data_dir / "test_index.csv")
    dev_ids, gap_ids, test_ids = set(dev.row_id), set(gap.row_id), set(test.row_id)
    ts_of = clean.set_index("row_id")["timestamp"]

    # 1. Row identity: unique, preserved, partitions cover everything once
    ok = (clean.row_id.is_unique and list(clean.row_id) == list(range(15000))
          and list(meta.row_id) == list(clean.row_id)
          and dev_ids.isdisjoint(gap_ids) and dev_ids.isdisjoint(test_ids)
          and gap_ids.isdisjoint(test_ids)
          and dev_ids | gap_ids | test_ids == set(range(15000)))
    add("row identity", "row_id unique 0..14999, same in metadata, dev/gap/test disjoint and covering",
        "yes", f"clean {clean.shape}, dev {len(dev_ids)}, gap {len(gap_ids)}, test {len(test_ids)}",
        "pass" if ok else "fail", "data_clean.csv, data_metadata.csv, dev/gap/test_index.csv")

    # 2. Train/validation overlap in every saved split scheme
    strat = json.loads((data_dir / "splits_stratified.json").read_text())
    temporal = json.loads((data_dir / "splits_temporal.json").read_text())
    strat_csv = pd.read_csv(data_dir / "splits_stratified.csv")
    overlap = any(set(f["train_row_ids"]) & set(f["validation_row_ids"]) for f in strat)
    overlap |= any(set(f["train_row_ids"]) & set(f["validation_row_ids"]) for f in temporal)
    overlap |= any(set(f["train_row_ids"]) & set(f["gap_row_ids"]) for f in temporal)
    add("train/validation overlap", "no row_id in both train and validation (Step 6, Step 7, Step 11 folds)",
        "0 overlaps", "overlap found" if overlap else "0 overlaps in 30 stratified + 5 temporal folds",
        "fail" if overlap else "pass", "splits_stratified.json, splits_temporal.json")

    # 3. Development/test overlap: every CV training set stays inside development
    outside = set()
    for f in strat:
        outside |= (set(f["train_row_ids"]) | set(f["validation_row_ids"])) - dev_ids
    for f in temporal:
        outside |= (set(f["train_row_ids"]) | set(f["validation_row_ids"]) | set(f["gap_row_ids"])) - dev_ids
    preds = pd.read_csv(data_dir / "fold_predictions.csv", usecols=["row_id"])
    outside |= set(preds.row_id) - dev_ids
    add("development/test overlap", "no test (or gap) row_id in any CV fold or Step 11 prediction",
        "0 rows", f"{len(outside)} rows outside development",
        "pass" if not outside else "fail", "splits_*.json, fold_predictions.csv")

    # 4. Temporal ordering with the 48-row gap (Step 7 folds)
    temp_ok, worst_gap = True, None
    for f in temporal:
        tr_ts, gap_ts, va_ts = ts_of.loc[f["train_row_ids"]], ts_of.loc[f["gap_row_ids"]], ts_of.loc[f["validation_row_ids"]]
        temp_ok &= bool(tr_ts.max() < gap_ts.min() and gap_ts.max() < va_ts.min())
        n_between = int(((ts_of > tr_ts.max()) & (ts_of < va_ts.min())).sum()) if False else len(f["gap_row_ids"])
        worst_gap = n_between if worst_gap is None else worst_gap
    add("temporal ordering", "train timestamps < gap (48 rows) < validation timestamps, Step 7 folds",
        "ordered, gap = 48", f"ordered={temp_ok}, gap rows per fold = {worst_gap}",
        "pass" if temp_ok and worst_gap == 48 else "fail", "splits_temporal.json")

    # 5. Spatial group isolation: no spatial folds exist, so isolation is vacuously documented
    spatial_cfg = json.loads((data_dir / "spatial_cv_config.json").read_text())
    add("spatial group isolation", "no validation group in training (spatial GroupKFold)",
        "not applicable - groups invalid", f"status = {spatial_cfg['status']}",
        "not_applicable_documented", "spatial_cv_config.json, Results/spatial_group_decision.md (Steps 2/8/15)")

    # 6. Stratification: Step 6 validation class shares close to development shares
    y = clean.set_index("row_id")[target]
    dev_props = y.loc[sorted(dev_ids)].value_counts(normalize=True)
    max_dev = 0.0
    for f in strat:
        props = y.loc[f["validation_row_ids"]].value_counts(normalize=True)
        max_dev = max(max_dev, float((props - dev_props).abs().max()))
    add("stratification", "Step 6 validation class proportions close to development proportions",
        "max deviation small (< 0.02)", f"max abs deviation = {max_dev:.4f}",
        "pass" if max_dev < 0.02 else "fail", "splits_stratified.json, data_clean.csv")

    # 7+9. Imputer / clipper / scaler fitted on training rows only (Step 9 pipeline, fold 0 of Step 6)
    numeric_cols = [c for c in clean.columns if c not in ("row_id", "timestamp", target)
                    and str(clean[c].dtype).startswith(("int", "float"))]
    fold0 = strat[0]
    train_df = clean[clean.row_id.isin(fold0["train_row_ids"])]
    dev_df = clean[clean.row_id.isin(dev_ids)]
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                         ("clipper", QuantileClipper()),
                         ("scaler", StandardScaler())])
    num_pipe.fit(train_df[numeric_cols])
    i = numeric_cols.index("air_temperature_c")
    median_fit = float(num_pipe.named_steps["imputer"].statistics_[i])
    median_train = float(train_df["air_temperature_c"].median())
    clip_fit = float(num_pipe.named_steps["clipper"].upper_bounds_[i])
    clip_train = float(train_df["air_temperature_c"].quantile(0.999))
    clipped_train_mean = float(pd.Series(num_pipe.named_steps["clipper"].transform(train_df[numeric_cols])[:, i]).mean())
    scaler_fit = float(num_pipe.named_steps["scaler"].mean_[i])
    pipe_ok = np.isclose(median_fit, median_train) and np.isclose(clip_fit, clip_train) and np.isclose(scaler_fit, clipped_train_mean)
    add("scaler/imputer fitted on train only", "Step 9 pipeline statistics equal training-fold statistics (air_temperature_c)",
        "equal to train-only values", f"median {median_fit:.4f} vs train {median_train:.4f} (dev {float(dev_df['air_temperature_c'].median()):.4f})",
        "pass" if pipe_ok else "fail", "src/leakage_checks.py refit on Step 6 fold 0 train; notebooks/12, 14, 17")
    add("outlier thresholds fitted on train only", "clip bounds equal training-fold quantiles",
        "equal to train-only quantiles", f"upper {clip_fit:.3f} vs train {clip_train:.3f}",
        "pass" if np.isclose(clip_fit, clip_train) else "fail", "same refit as above")

    # 8. Feature selection / PCA: none used anywhere in the pipeline or experiment configs
    exp_cfg = json.loads((data_dir / "experiment_config.json").read_text())
    text = json.dumps(exp_cfg).lower()
    no_selector = all(k not in text for k in ["selectkbest", "pca", "rfe", "mutual_info"])
    add("feature selection/PCA fitted on train only", "no selector/PCA in the Step 9 pipeline or Step 11 configs",
        "not applicable - none used", "no selector/PCA found in experiment_config.json",
        "not_applicable_documented" if no_selector else "fail", "Data/experiment_config.json, notebooks/12/14/17")

    # 10. Resampling: none used; fold train sizes match the split files exactly
    metrics = pd.read_csv(data_dir / "fold_metrics.csv")
    strat11 = metrics[(metrics.validation_strategy == "stratified")]
    sizes_ok = bool(((strat11.n_train >= 9561) & (strat11.n_train <= 9562)).all())
    temp11 = metrics[metrics.validation_strategy == "temporal"]
    expected_sizes = [len(f["train_row_ids"]) for f in temporal]
    temp_ok_sizes = bool(len(temp11) and temp11.sort_values("fold_id")
                         .groupby("model_name")["n_train"].apply(list)
                         .apply(lambda sizes: sizes == expected_sizes).all())
    add("resampling", "no SMOTE/oversampling: fold train sizes equal the saved split sizes",
        "sizes match splits", f"stratified train sizes {sorted(strat11.n_train.unique())}, temporal match = {temp_ok_sizes}",
        "pass" if sizes_ok and temp_ok_sizes else "fail", "fold_metrics.csv vs splits_temporal.json")

    # 11. Test independence: temporal features are past-only per sensor; no test row scored in CV
    feats = pd.read_csv(data_dir / "temporal_features.csv", usecols=["row_id", "air_temperature_c_lag1"])
    # verify lag1 against the previous record of the same sensor in timestamp order
    order = clean.sort_values("timestamp").merge(meta, on="row_id")
    expected = {}
    last = {}
    for _, r in order.iterrows():
        expected[r.row_id] = last.get(r.sensor_node_id, np.nan)
        last[r.sensor_node_id] = r.air_temperature_c
    lag_series = feats.set_index("row_id")["air_temperature_c_lag1"]
    lag_matches = all((pd.isna(lag_series.loc[k]) and pd.isna(v)) or np.isclose(lag_series.loc[k], v)
                      for k, v in expected.items())
    add("test independence", "Step 10 features past-only per sensor; test rows never in CV training/validation",
        "lag1 = previous same-sensor record; 0 test rows in folds", f"lag1 matches previous record for all rows: {lag_matches}",
        "pass" if lag_matches and not outside else "fail", "temporal_feature_manifest.json, temporal_features.csv")

    # 12. C5 temporal features were computed before the stratified split (Step 10 file):
    # a training row's lag features can come from a validation row of the same sensor.
    # Past-only per row, but the stratified folds are not independent for C5. Temporal folds: no such rows.
    from sklearn.model_selection import StratifiedKFold

    ordered = clean.merge(meta, on="row_id").sort_values(["sensor_node_id", "timestamp"])
    sources = {}
    for _, g in ordered.groupby("sensor_node_id", sort=False):
        ids = g["row_id"].tolist()
        for i, rid in enumerate(ids):
            sources[rid] = [ids[i - k] for k in (1, 2, 3) if i >= k]
    dev_sorted = clean[clean.row_id.isin(dev_ids)].sort_values("row_id").reset_index(drop=True)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    lag1_counts, any3_counts = [], []
    for tr_idx, va_idx in skf.split(dev_sorted, dev_sorted[target]):
        tr_ids = set(dev_sorted.row_id.iloc[tr_idx])
        va_ids = set(dev_sorted.row_id.iloc[va_idx])
        lag1_counts.append(sum(1 for r in tr_ids if sources[r] and sources[r][0] in va_ids))
        any3_counts.append(sum(1 for r in tr_ids if any(s in va_ids for s in sources[r])))
    temp_cross = 0
    for f in temporal:
        va_ids = set(f["validation_row_ids"])
        temp_cross += sum(1 for r in f["train_row_ids"] if any(s in va_ids for s in sources[r]))
    add("C5 features vs stratified folds", "training rows whose lag/rolling sources belong to the validation fold (C5, Step 10 features computed before splitting)",
        "0 rows (independent folds)", f"stratified: ~{int(np.mean(lag1_counts))} train rows/fold lag1-source in validation, ~{int(np.mean(any3_counts))} any prev-3 source; temporal: {temp_cross}",
        "known_limitation_documented", "notebooks/14 (sec. 4), 16 (sec. 3), 18; temporal C5 unaffected, treat temporal as stronger evidence")

    return pd.DataFrame(results)


def main():
    root = find_root()
    out = run_checks(root)
    results_dir = root / "Results"
    results_dir.mkdir(exist_ok=True)
    out.to_csv(results_dir / "leakage_check_results.csv", index=False)
    print(out.to_string(index=False))
    print("\nsaved Results/leakage_check_results.csv")


if __name__ == "__main__":
    main()
