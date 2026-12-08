"""Train the fare models and save everything the Streamlit app needs.

Usage:  python train.py [path/to/flight_dataset.csv]
Outputs: model_bundle.joblib, metrics.json
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from flight_utils import (CAT_COLS, CAT_COLS_NO_DERIVED, NUM_COLS,
                          NUM_COLS_NO_DERIVED, build_lookups, fill_itinerary,
                          regression_metrics)

CSV = sys.argv[1] if len(sys.argv) > 1 else "flight_dataset.csv"
DURATION_MAX = 24  # same cleaning rule as the notebook


def make_pipe(cat_cols):
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)],
        remainder="passthrough",  # numeric columns pass straight through
    )
    model = HistGradientBoostingRegressor(
        max_iter=200, learning_rate=0.08, max_leaf_nodes=31,
        l2_regularization=1.0, early_stopping=True, random_state=42)
    return Pipeline([("prep", pre), ("model", model)])


def load_clean(path):
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")], errors="ignore")
    for c in ["airline", "flight", "source_city", "destination_city",
              "stops", "departure_time", "arrival_time", "class"]:
        df[c] = df[c].astype(str).str.strip()
    df = df[df["duration"] <= DURATION_MAX].copy()
    df["log_price"] = np.log1p(df["price"])
    df["flight_group"] = (df["airline"] + "_" + df["flight"] + "_"
                          + df["source_city"] + "_" + df["destination_city"])
    return df


def main():
    df = load_clean(CSV)
    print(f"Rows after cleaning: {len(df):,}")

    # Same grouped split as the notebook: a flight never appears in both sets
    train_idx, test_idx = next(GroupShuffleSplit(
        n_splits=1, test_size=0.20, random_state=42).split(df, groups=df["flight_group"]))
    train, test = df.iloc[train_idx], df.iloc[test_idx]

    metrics = {}
    for cls in ["Economy", "Business"]:
        tr, te = train[train["class"] == cls], test[test["class"] == cls]
        lookups = build_lookups(tr)  # built from TRAIN rows only
        te_filled = fill_itinerary(te[["class", "days_left", "airline", "source_city",
                                       "destination_city", "stops", "departure_time"]],
                                   lookups)

        # A) uses the true duration / arrival_time (not available in the app)
        a = make_pipe(CAT_COLS).fit(tr[CAT_COLS + NUM_COLS], tr["log_price"])
        pa = np.expm1(a.predict(te[CAT_COLS + NUM_COLS]))
        # B) what the app actually does: duration / arrival_time looked up
        pb = np.expm1(a.predict(te_filled[CAT_COLS + NUM_COLS]))
        # C) model trained without those two columns
        c = make_pipe(CAT_COLS_NO_DERIVED).fit(
            tr[CAT_COLS_NO_DERIVED + NUM_COLS_NO_DERIVED], tr["log_price"])
        pc = np.expm1(c.predict(te[CAT_COLS_NO_DERIVED + NUM_COLS_NO_DERIVED]))

        metrics[cls] = {
            "A_true_duration_arrival": regression_metrics(te["price"], pa),
            "B_app_lookup_duration_arrival": regression_metrics(te["price"], pb),
            "C_without_duration_arrival": regression_metrics(te["price"], pc),
        }

    print("\nTest-set results (rupees)")
    for cls, res in metrics.items():
        for name, m in res.items():
            print(f"{cls:9s} {name:32s} MAE={m['MAE']:9.1f}  RMSE={m['RMSE']:9.1f}  "
                  f"R2={m['R2']:.3f}  MAPE={m['MAPE']:.1f}%")

    # Final models: refit on ALL cleaned rows, lookups from all rows
    models = {}
    for cls in ["Economy", "Business"]:
        sub = df[df["class"] == cls]
        models[cls] = make_pipe(CAT_COLS).fit(sub[CAT_COLS + NUM_COLS], sub["log_price"])
    bundle = {
        "models": models,                       # predict log1p(price)
        "lookups": build_lookups(df),
        "days_left_range": (int(df["days_left"].min()), int(df["days_left"].max())),
        "metrics": metrics,
    }
    joblib.dump(bundle, "model_bundle.joblib", compress=3)
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("\nSaved model_bundle.joblib and metrics.json")


if __name__ == "__main__":
    main()
