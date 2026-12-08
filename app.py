"""Streamlit app: when to book, and with which airline, for the lowest fare."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from flight_utils import CAT_COLS, NUM_COLS

BUNDLE_PATH = Path(__file__).parent / "model_bundle.joblib"
TIME_ORDER = ["Early_Morning", "Morning", "Afternoon", "Evening", "Night", "Late_Night"]
STOP_LABEL = {"zero": "Non-stop", "one": "1 stop", "two_or_more": "2+ stops"}
STOP_ORDER = ["zero", "one", "two_or_more"]
# The headline says "wait" only if waiting saves more than this share of today's price.
TOLERANCE = 0.02

st.set_page_config(page_title="Flight Fare Advisor", page_icon="✈️", layout="wide")


@st.cache_resource
def load_bundle():
    return joblib.load(BUNDLE_PATH)


def pretty(s: str) -> str:
    return s.replace("_", " ")


def price_grid(bundle, options: pd.DataFrame, cls: str, max_days: int) -> pd.DataFrame:
    """Predicted fare for every itinerary option and every days_left in 1..max_days."""
    days = pd.DataFrame({"days_left": np.arange(1, max_days + 1)})
    grid = options.merge(days, how="cross")
    pred_log = bundle["models"][cls].predict(grid[CAT_COLS + NUM_COLS])
    grid["price"] = np.expm1(pred_log).clip(min=0)
    return grid


def main():
    st.title("✈️ Flight Fare Advisor")
    st.caption("Tell us where you are going and how many days are left. "
               "We estimate which airline is cheapest and the best day to book.")

    if not BUNDLE_PATH.exists():
        st.error("model_bundle.joblib not found. Run `python train.py` first.")
        st.stop()
    bundle = load_bundle()
    opts_all = bundle["lookups"]["full"]
    lo, hi = bundle["days_left_range"]

    # ---------------- inputs ----------------
    c1, c2, c3, c4 = st.columns(4)
    cls = c1.selectbox("Travel class", ["Economy", "Business"])
    cls_opts = opts_all[opts_all["class"] == cls]
    source = c2.selectbox("From", sorted(cls_opts["source_city"].unique()))
    dests = sorted(cls_opts.loc[cls_opts["source_city"] == source, "destination_city"].unique())
    destination = c3.selectbox("To", dests)
    days_left = c4.slider("Days left before departure", lo, hi, min(30, hi))

    with st.expander("Optional preferences"):
        p1, p2 = st.columns(2)
        route_opts = cls_opts[(cls_opts["source_city"] == source)
                              & (cls_opts["destination_city"] == destination)]
        stops_avail = [s for s in STOP_ORDER if s in set(route_opts["stops"])]
        stops_pick = p1.multiselect("Stops", stops_avail, default=stops_avail,
                                    format_func=lambda s: STOP_LABEL[s])
        dep_avail = [t for t in TIME_ORDER if t in set(route_opts["departure_time"])]
        dep_pick = p2.multiselect("Departure time", dep_avail, default=dep_avail,
                                  format_func=pretty)

    options = route_opts[route_opts["stops"].isin(stops_pick)
                         & route_opts["departure_time"].isin(dep_pick)].copy()
    if options.empty:
        st.warning("No itineraries match these choices. Try relaxing the preferences.")
        st.stop()

    # ---------------- predictions ----------------
    grid = price_grid(bundle, options.drop(columns="class"), cls, days_left)

    now = grid[grid["days_left"] == days_left]
    best_now = now.loc[now["price"].idxmin()]

    # Booking window = every day from today (days_left) down to 1 day left.
    # Lowest fare in the window (exact minimum, so it is never above today's fare)
    best_price = grid["price"].min()
    best_min_row = grid.loc[grid["price"].idxmin()]
    best_day = int(best_min_row["days_left"])
    best_row = best_min_row

    # ---------------- recommendation ----------------
    st.subheader(f"{source} → {destination} ({cls})")
    saving = best_now["price"] - best_row["price"]
    book_now = best_day == days_left or saving <= best_now["price"] * TOLERANCE

    if book_now:
        st.success(f"**Book now.** The model expects the cheapest option to be "
                   f"**{pretty(best_now['airline'])}** at about **₹{best_now['price']:,.0f}**, "
                   f"and prices do not drop meaningfully if you wait.")
        show = best_now
    else:
        st.success(f"**Best deal:** **{pretty(best_row['airline'])}**, booked about "
                   f"**{best_day} days before departure**, at about "
                   f"**₹{best_row['price']:,.0f}**. That is roughly "
                   f"₹{saving:,.0f} less than the cheapest fare available today.")
        show = best_row

    m1, m2, m3 = st.columns(3)
    m1.metric("Cheapest fare today", f"₹{best_now['price']:,.0f}", pretty(best_now["airline"]))
    m2.metric("Lowest fare in window", f"₹{best_price:,.0f}",
              f"{pretty(best_min_row['airline'])} · {int(best_min_row['days_left'])} days left",
              delta_color="off",
              help=f"Window = every booking day from today ({days_left} days left) down to 1 day left.")
    m3.metric("Typical itinerary",
              f"{STOP_LABEL[show['stops']]} · {pretty(show['departure_time'])}",
              f"~{show['duration']:.1f} h · arrives {pretty(show['arrival_time'])}",
              delta_color="off")

    # ---------------- by airline ----------------
    rows = []
    for airline, g in grid.groupby("airline"):
        today = g[g["days_left"] == days_left]
        t = today.loc[today["price"].idxmin()]
        best = g.loc[g["price"].idxmin()]
        rows.append({
            "Airline": pretty(airline),
            "Cheapest itinerary today": f"{STOP_LABEL[t['stops']]}, dep. {pretty(t['departure_time'])}",
            "Fare today (₹)": round(t["price"]),
            "Best booking day (days left)": int(best["days_left"]),
            "Lowest fare in window (₹)": round(best["price"]),
        })
    by_airline = pd.DataFrame(rows).sort_values("Lowest fare in window (₹)").reset_index(drop=True)
    st.markdown("#### Airlines ranked by lowest expected fare")
    st.dataframe(by_airline, hide_index=True)

    # ---------------- price curve ----------------
    curve = (grid.groupby(["days_left", "airline"])["price"].min().reset_index()
                 .pivot(index="days_left", columns="airline", values="price"))
    curve.columns = [pretty(c) for c in curve.columns]
    st.markdown("#### Expected fare by booking day")
    st.line_chart(curve, x_label="Days left before departure", y_label="Fare (₹)")
    st.caption("Cheapest itinerary per airline on each day. Prices generally rise as "
               "departure approaches, so read right to left to follow time forward.")

    with st.expander("About these estimates"):
        st.markdown(
            "- Estimates come from a model trained on a historical snapshot of fares, "
            "so treat them as guidance, not live prices.\n"
            "- The dataset has no calendar dates, so timing is given as *days before departure*.\n"
            "- Flight duration and arrival time are not asked from you: the app fills them "
            "in from typical values for each airline, route, stops and departure time.\n"
            f"- Waiting is only suggested if it is expected to save more than {TOLERANCE:.0%}.")
        m = bundle["metrics"][cls]["B_app_lookup_duration_arrival"]
        st.write(f"Held-out test accuracy for {cls}: MAE ₹{m['MAE']:,.0f}, "
                 f"R² {m['R2']:.2f}, MAPE {m['MAPE']:.1f}%.")


main()



