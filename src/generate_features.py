"""Generate inference features from whatever channel CSVs are in the data
directory.

Produces one feature row per (horizon, channel) anchored at the latest
complete week in the data, including default future budgets (trailing
4-week average spend scaled to the horizon) which can be overridden at
prediction time for budget simulation.
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd

from features import (CHANNELS, HORIZON_WEEKS, add_calendar_features,
                      add_forecast_window_features, add_history_features,
                      add_targets, build_channel_table, build_weekly,
                      parse_dates)
from features import channel_feature_cols as feature_cols


def latest_complete_week(data_dir: str, grid: pd.Series) -> pd.Timestamp:
    max_date = pd.Timestamp.min
    for path in glob.glob(os.path.join(data_dir, "*.csv")):
        df = pd.read_csv(path)
        for col in ("segments_date", "TimePeriod", "date_start"):
            if col in df.columns:
                max_date = max(max_date, parse_dates(df[col]).max())
    complete = [w for w in grid if w + pd.Timedelta(days=6) <= max_date]
    if not complete:
        raise ValueError("No complete week found in data")
    return max(complete)


def build_inference_rows(data_dir: str) -> tuple[pd.DataFrame, list[str], float]:
    weekly_raw, acv = build_weekly(data_dir, extend_weeks=14)
    origin = latest_complete_week(data_dir, weekly_raw["week_start"])

    weekly = weekly_raw.copy()
    metric_cols = [c for c in weekly.columns if c != "week_start"]
    weekly.loc[weekly["week_start"] > origin, metric_cols] = np.nan

    weekly = add_calendar_features(weekly)
    weekly = add_history_features(weekly)
    weekly = add_targets(weekly)
    weekly = add_forecast_window_features(weekly)

    table = build_channel_table(weekly, require_target=False)
    rows = table[table["week_start"] == origin].copy()

    hist = weekly[weekly["week_start"] <= origin]
    for ch_idx, ch in enumerate(CHANNELS):
        trailing = float(hist[f"{ch}_spend"].tail(4).mean())
        for h, k in HORIZON_WEEKS.items():
            m = (rows["channel"] == ch_idx) & (rows["horizon_days"] == h)
            rows.loc[m, "future_spend"] = trailing * k
    rows["log_future_spend"] = np.log1p(rows["future_spend"])
    rows["spend_vs_recent"] = rows["future_spend"] / (
        (rows["spend_roll_mean4"] * rows["horizon_weeks"]).replace(0, np.nan)
    )

    wk = weekly.set_index("week_start")["total_revenue"]
    ly = wk.shift(52)
    share = (ly.rolling(4).sum().shift(-4) / ly.rolling(9).sum().shift(-9).replace(0, np.nan)).clip(0.1, 0.9)
    rows["ly_share_4_9"] = share.get(origin, np.nan)
    rows["avg_conversion_value"] = acv
    rows["origin_week"] = origin

    cols = feature_cols(build_channel_table(weekly, require_target=True))
    return rows.reset_index(drop=True), cols, acv


def print_validation_report(data_dir: str) -> None:
    """Campaign consistency report; never fatal so scoring always proceeds."""
    try:
        from validate_data import validate_data
        results = validate_data(data_dir)
        fails = sum(r["level"] == "fail" for r in results)
        warns = sum(r["level"] == "warning" for r in results)
        print(f"campaign consistency: {len(results)} checks, {fails} fail, {warns} warning")
        for r in results:
            if r["level"] != "pass":
                print(f"  [{r['level'].upper()}] {r['check']}: {r['detail']}")
    except Exception as exc:
        print(f"campaign consistency: validation skipped ({exc})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--out", default="./output/features.csv")
    args = parser.parse_args()

    print_validation_report(args.data_dir)
    rows, cols, _ = build_inference_rows(args.data_dir)
    meta_cols = ["origin_week", "week_start", "horizon_days", "horizon_weeks", "channel",
                 "future_spend", "ly_share_4_9", "avg_conversion_value"]
    out = rows[meta_cols + [c for c in cols if c not in meta_cols]]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"origin week: {out['origin_week'].iloc[0]}  rows: {len(out)}  -> {args.out}")


if __name__ == "__main__":
    main()
