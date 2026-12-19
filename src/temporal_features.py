"""Step 10 (HAMMOUTI Walid): temporal features, past values only.

- hour_sin / hour_cos from the timestamp hour (daily cycle justified in Step 3)
- lag-1 / lag-2 and rolling mean of the previous 3 records, computed
  separately inside each sensor series, strictly from earlier records

Records of a sensor are irregular in time (Step 1): a lag is the previous
*available* record of the same sensor, not exactly t-30min. The first
records of each sensor have no history: their lag/rolling features stay
NaN here and are imputed later inside the Step 9 pipeline (train folds).

Used by notebooks/13_temporal_features.ipynb. This filename is asked
by the teacher brief (Detailed workflow, Step 10 files table).
"""

import numpy as np
import pandas as pd

LAG_COLUMNS = [
    "air_temperature_c",
    "relative_humidity_pct",
    "soil_moisture_pct",
    "soil_temperature_c",
]
ROLLING_WINDOW = 3


def add_hour_cycle(df):
    out = df.copy()
    hour = pd.to_datetime(out["timestamp"]).dt.hour
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return out


def add_temporal_features(df, sensor_col="sensor_node_id",
                          lag_columns=LAG_COLUMNS,
                          lags=(1, 2), rolling_window=ROLLING_WINDOW):
    """Lags/rolling means per sensor, past records only. March by row_id out."""
    work = df.sort_values([sensor_col, "timestamp", "row_id"]).copy()
    grouped = work.groupby(sensor_col, sort=False)
    for col in lag_columns:
        for lag in lags:
            work[f"{col}_lag{lag}"] = grouped[col].shift(lag)
        work[f"{col}_rolling_mean_prev{rolling_window}"] = grouped[col].transform(
            lambda s: s.shift(1).rolling(rolling_window, min_periods=rolling_window).mean()
        )
    return work.sort_values("row_id").reset_index(drop=True)


def build_temporal_features(clean, metadata, lag_columns=LAG_COLUMNS,
                            rolling_window=ROLLING_WINDOW):
    """row_id + hour cycle + lag/rolling features for the cleaned dataset."""
    merged = clean.merge(metadata[["row_id", "sensor_node_id"]], on="row_id")
    out = add_temporal_features(add_hour_cycle(merged),
                                lag_columns=lag_columns,
                                rolling_window=rolling_window)
    feature_cols = ["hour_sin", "hour_cos"]
    for col in lag_columns:
        feature_cols += [f"{col}_lag1", f"{col}_lag2",
                         f"{col}_rolling_mean_prev{rolling_window}"]
    return out[["row_id"] + feature_cols]
