"""Shared helpers for training and the Streamlit app."""
import numpy as np
import pandas as pd

# Columns that identify an itinerary the traveller can choose
ITINERARY_KEYS = ["airline", "source_city", "destination_city",
                  "stops", "departure_time"]

CAT_COLS = ["airline", "source_city", "destination_city",
            "stops", "departure_time", "arrival_time"]
NUM_COLS = ["days_left", "duration"]

# Feature set WITHOUT duration / arrival_time (used only for comparison)
CAT_COLS_NO_DERIVED = [c for c in CAT_COLS if c != "arrival_time"]
NUM_COLS_NO_DERIVED = ["days_left"]


def _mode(s: pd.Series):
    return s.mode().iloc[0]


def build_lookups(df: pd.DataFrame) -> dict:
    """Median duration and most common arrival_time for each itinerary.

    Three levels, from most to least specific, so unseen combinations
    can fall back to a coarser estimate.
    """
    def agg(keys):
        return (df.groupby(keys)
                  .agg(duration=("duration", "median"),
                       arrival_time=("arrival_time", _mode))
                  .reset_index())

    return {
        "full": agg(["class"] + ITINERARY_KEYS),
        "no_dep": agg(["airline", "source_city", "destination_city", "stops"]),
        "route_stops": agg(["source_city", "destination_city", "stops"]),
    }


def fill_itinerary(df: pd.DataFrame, lookups: dict) -> pd.DataFrame:
    """Add duration and arrival_time to rows that only have the user-choosable
    fields. Needs columns: class + ITINERARY_KEYS."""
    out = df.copy()
    out["duration"] = np.nan
    out["arrival_time"] = pd.Series([None] * len(out), index=out.index, dtype=object)

    levels = [
        ("full", ["class"] + ITINERARY_KEYS),
        ("no_dep", ["airline", "source_city", "destination_city", "stops"]),
        ("route_stops", ["source_city", "destination_city", "stops"]),
    ]
    for name, keys in levels:
        m = out[keys].merge(lookups[name], on=keys, how="left")
        m.index = out.index
        out["duration"] = out["duration"].fillna(m["duration"])
        out["arrival_time"] = out["arrival_time"].where(
            out["arrival_time"].notna(), m["arrival_time"])
    return out


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_true - y_pred
    nz = y_true != 0
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "R2": float(1 - np.sum(err ** 2) / np.sum((y_true - y_true.mean()) ** 2)),
        "MAPE": float(np.mean(np.abs(err[nz] / y_true[nz])) * 100),
    }
