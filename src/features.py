"""Feature engineering for probabilistic revenue forecasting.

Reads the three channel CSVs (Google Ads, Bing/MS Ads, Meta Ads) from a data
directory, aggregates to weekly grain, and produces a pooled supervised table
with one row per (week, horizon) where horizon is 30/60/90 days.

The future-period media spend is included as a feature (budget input), which
is explicitly allowed by the brief: the system must accept future media
budget inputs and forecast revenue conditional on them.
"""

from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

HORIZON_WEEKS = {30: 4, 60: 9, 90: 13}
CHANNELS = ["google", "bing", "meta"]
LAGS = [1, 2, 3, 4, 8, 13, 26, 52]
ROLLS = [4, 8, 13, 26]


def find_file(data_dir: str, keyword: str) -> str:
    matches = [p for p in glob.glob(os.path.join(data_dir, "*.csv")) if keyword in os.path.basename(p).lower()]
    if not matches:
        raise FileNotFoundError(f"No CSV containing '{keyword}' found in {data_dir}")
    return matches[0]


def parse_dates(dates: pd.Series) -> pd.Series:
    """Parse dates deterministically: ISO first, then day-first (Bing exports
    use %d-%m-%Y). Avoids pandas silently guessing month-first on ambiguous
    rows in unseen data."""
    for fmt in ("%Y-%m-%d", "%d-%m-%Y"):
        try:
            return pd.to_datetime(dates, format=fmt)
        except ValueError:
            continue
    return pd.to_datetime(dates, dayfirst=True)


def week_start(dates: pd.Series) -> pd.Series:
    dt = parse_dates(dates)
    return dt - pd.to_timedelta(dt.dt.weekday, unit="D")


def load_google(data_dir: str) -> pd.DataFrame:
    df = pd.read_csv(find_file(data_dir, "google"))
    df["week_start"] = week_start(df["segments_date"])
    weekly = df.groupby("week_start").agg(
        google_spend=("metrics_cost_micros", lambda s: s.sum() / 1e6),
        google_revenue=("metrics_conversions_value", "sum"),
        google_clicks=("metrics_clicks", "sum"),
        google_impressions=("metrics_impressions", "sum"),
        google_conversions=("metrics_conversions", "sum"),
    )
    return weekly


def load_bing(data_dir: str) -> pd.DataFrame:
    df = pd.read_csv(find_file(data_dir, "bing"))
    df["week_start"] = week_start(df["TimePeriod"])
    weekly = df.groupby("week_start").agg(
        bing_spend=("Spend", "sum"),
        bing_revenue=("Revenue", "sum"),
        bing_clicks=("Clicks", "sum"),
        bing_impressions=("Impressions", "sum"),
        bing_conversions=("Conversions", "sum"),
    )
    return weekly


def load_meta(data_dir: str, avg_conversion_value: float) -> pd.DataFrame:
    df = pd.read_csv(find_file(data_dir, "meta"))
    df["week_start"] = week_start(df["date_start"])
    weekly = df.groupby("week_start").agg(
        meta_spend=("spend", "sum"),
        meta_clicks=("clicks", "sum"),
        meta_impressions=("impressions", "sum"),
        meta_conversions=("conversion", "sum"),
    )
    weekly["meta_revenue"] = weekly["meta_conversions"] * avg_conversion_value
    return weekly


def compute_avg_conversion_value(data_dir: str) -> float:
    """Meta has no revenue column; derive $/conversion from Google + Bing."""
    g = pd.read_csv(find_file(data_dir, "google"))
    b = pd.read_csv(find_file(data_dir, "bing"))
    total_value = g["metrics_conversions_value"].sum() + b["Revenue"].sum()
    total_conv = g["metrics_conversions"].sum() + b["Conversions"].sum()
    if total_conv <= 0:
        return 0.0
    return float(total_value / total_conv)


def build_weekly(data_dir: str, extend_weeks: int = 0) -> tuple[pd.DataFrame, float]:
    acv = compute_avg_conversion_value(data_dir)
    google = load_google(data_dir)
    bing = load_bing(data_dir)
    meta = load_meta(data_dir, acv)

    start = min(google.index.min(), bing.index.min(), meta.index.min())
    end = max(google.index.max(), bing.index.max(), meta.index.max())
    grid = pd.date_range(start, end, freq="7D")

    weekly = pd.DataFrame(index=grid)
    weekly.index.name = "week_start"
    for part in (google, bing, meta):
        weekly = weekly.join(part, how="left")
    weekly = weekly.fillna(0.0)

    if extend_weeks > 0:
        # Future calendar-only rows (NaN metrics) so forward-looking calendar
        # features exist for the latest origins; NaN metrics keep targets NaN.
        future_grid = pd.date_range(grid[-1] + pd.Timedelta(weeks=1), periods=extend_weeks, freq="7D")
        weekly = pd.concat([weekly, pd.DataFrame(index=future_grid, columns=weekly.columns, dtype=float)])
        weekly.index.name = "week_start"

    for ch in CHANNELS:
        spend = weekly[f"{ch}_spend"]
        weekly[f"{ch}_roas"] = np.where(spend > 0, weekly[f"{ch}_revenue"] / spend, np.nan)

    weekly["total_spend"] = sum(weekly[f"{ch}_spend"] for ch in CHANNELS)
    weekly["total_revenue"] = sum(weekly[f"{ch}_revenue"] for ch in CHANNELS)
    weekly["total_roas"] = np.where(
        weekly["total_spend"] > 0, weekly["total_revenue"] / weekly["total_spend"], np.nan
    )
    return weekly.reset_index(), acv


def add_calendar_features(weekly: pd.DataFrame) -> pd.DataFrame:
    df = weekly.copy()
    woy = df["week_start"].dt.isocalendar().week.astype(float)
    df["week_of_year"] = woy
    df["month"] = df["week_start"].dt.month
    df["quarter"] = df["week_start"].dt.quarter
    df["trend_idx"] = np.arange(len(df), dtype=float)
    for order in (1, 2, 3):
        df[f"woy_sin{order}"] = np.sin(2 * np.pi * order * woy / 52.0)
        df[f"woy_cos{order}"] = np.cos(2 * np.pi * order * woy / 52.0)
    df["is_nov"] = (df["month"] == 11).astype(int)
    df["is_dec"] = (df["month"] == 12).astype(int)
    df["is_bfcm"] = woy.between(46, 49).astype(int)
    df["is_holiday_season"] = woy.between(44, 52).astype(int)
    df["is_jan"] = (df["month"] == 1).astype(int)
    return df


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["total_revenue", "total_spend", "total_roas"]:
        for lag in LAGS:
            out[f"{col}_lag{lag}"] = out[col].shift(lag)
        for w in ROLLS:
            out[f"{col}_roll_mean{w}"] = out[col].shift(1).rolling(w).mean()
            out[f"{col}_roll_std{w}"] = out[col].shift(1).rolling(w).std()
    for ch in CHANNELS:
        col = f"{ch}_revenue"
        for lag in (1, 2, 4, 8, 13):
            out[f"{col}_lag{lag}"] = out[col].shift(lag)
        for w in (4, 8, 13):
            out[f"{col}_roll_mean{w}"] = out[col].shift(1).rolling(w).mean()
        out[f"{ch}_spend_roll_mean4"] = out[f"{ch}_spend"].shift(1).rolling(4).mean()

    rev_roll4 = out["total_revenue"].shift(1).rolling(4).sum()
    for ch in CHANNELS:
        ch_roll4 = out[f"{ch}_revenue"].shift(1).rolling(4).sum()
        out[f"{ch}_share_roll4"] = np.where(rev_roll4 > 0, ch_roll4 / rev_roll4, np.nan)

    out["revenue_growth_1"] = out["total_revenue"].shift(1) / out["total_revenue"].shift(2) - 1
    out["revenue_growth_4"] = (
        out["total_revenue"].shift(1).rolling(4).mean() / out["total_revenue"].shift(5).rolling(4).mean() - 1
    )
    out["roas_roll4_over_roll13"] = out["total_roas_roll_mean4"] / out["total_roas_roll_mean13"]
    out["last_year_rev_roll4"] = out["total_revenue"].shift(52).rolling(4, min_periods=1).mean()
    return out


def fwd_sum(series: pd.Series, k: int) -> pd.Series:
    """Sum of the next k weeks (t+1 .. t+k)."""
    return series.rolling(window=k).sum().shift(-k)


def fwd_mean(series: pd.Series, k: int) -> pd.Series:
    return series.rolling(window=k).mean().shift(-k)


def fwd_max(series: pd.Series, k: int) -> pd.Series:
    return series.rolling(window=k).max().shift(-k)


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for h, k in HORIZON_WEEKS.items():
        out[f"target_revenue_{h}d"] = fwd_sum(out["total_revenue"], k)
        out[f"target_spend_{h}d"] = fwd_sum(out["total_spend"], k)
        for ch in CHANNELS:
            out[f"target_{ch}_revenue_{h}d"] = fwd_sum(out[f"{ch}_revenue"], k)
            out[f"target_{ch}_spend_{h}d"] = fwd_sum(out[f"{ch}_spend"], k)
        out[f"target_roas_{h}d"] = out[f"target_revenue_{h}d"] / out[f"target_spend_{h}d"]
    return out


def add_forecast_window_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calendar and last-year-analog features describing the target window
    (weeks t+1 .. t+k). Calendar is known in advance; the last-year analog
    only uses data from 52 weeks in the past, so there is no leakage."""
    out = df.copy()
    for h, k in HORIZON_WEEKS.items():
        for order in (1, 2, 3):
            out[f"fwd_woy_sin{order}_{h}d"] = fwd_mean(out[f"woy_sin{order}"], k)
            out[f"fwd_woy_cos{order}_{h}d"] = fwd_mean(out[f"woy_cos{order}"], k)
        out[f"fwd_bfcm_weeks_{h}d"] = fwd_sum(out["is_bfcm"], k)
        out[f"fwd_holiday_weeks_{h}d"] = fwd_sum(out["is_holiday_season"], k)
        out[f"fwd_dec_weeks_{h}d"] = fwd_sum(out["is_dec"], k)
        out[f"fwd_jan_weeks_{h}d"] = fwd_sum(out["is_jan"], k)
        out[f"fwd_has_bfcm_{h}d"] = fwd_max(out["is_bfcm"], k)
        out[f"last_year_window_rev_{h}d"] = fwd_sum(out["total_revenue"].shift(52), k)
        out[f"last_year_window_spend_{h}d"] = fwd_sum(out["total_spend"].shift(52), k)
        ly_rev = out[f"last_year_window_rev_{h}d"]
        ly_spend = out[f"last_year_window_spend_{h}d"]
        out[f"last_year_window_roas_{h}d"] = np.where(ly_spend > 0, ly_rev / ly_spend, np.nan)
    return out


def build_weekly_table(data_dir: str) -> tuple[pd.DataFrame, float]:
    weekly, acv = build_weekly(data_dir)
    weekly = add_calendar_features(weekly)
    weekly = add_history_features(weekly)
    weekly = add_targets(weekly)
    weekly = add_forecast_window_features(weekly)
    return weekly, acv


FWD_FEATURE_STEMS = [
    "fwd_woy_sin1", "fwd_woy_cos1", "fwd_woy_sin2", "fwd_woy_cos2",
    "fwd_woy_sin3", "fwd_woy_cos3", "fwd_bfcm_weeks", "fwd_holiday_weeks",
    "fwd_dec_weeks", "fwd_jan_weeks", "fwd_has_bfcm",
    "last_year_window_rev", "last_year_window_spend", "last_year_window_roas",
]


def pool_horizons(weekly: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """One row per (week, horizon) with horizon-specific budget/target columns.

    Horizon-specific forward-window columns (fwd_*_{h}d) are renamed to
    generic stems so each pooled row carries the features of its own window.
    """
    per_horizon_cols = [f"{stem}_{h}d" for h in HORIZON_WEEKS for stem in FWD_FEATURE_STEMS]
    rows = []
    for h in HORIZON_WEEKS:
        sub = weekly.drop(columns=per_horizon_cols).copy()
        for stem in FWD_FEATURE_STEMS:
            sub[stem] = weekly[f"{stem}_{h}d"]
        sub["horizon_days"] = h
        sub["horizon_weeks"] = HORIZON_WEEKS[h]
        sub["future_spend"] = weekly[f"target_spend_{h}d"]
        for ch in CHANNELS:
            sub[f"future_{ch}_spend"] = weekly[f"target_{ch}_spend_{h}d"]
            sub[f"log_future_{ch}_spend"] = np.log1p(weekly[f"target_{ch}_spend_{h}d"])
        sub["target_revenue"] = weekly[f"target_revenue_{h}d"]
        if require_target:
            sub = sub[sub["target_revenue"].notna()]
        rows.append(sub)
    pooled = pd.concat(rows, ignore_index=True)
    pooled["log_future_spend"] = np.log1p(pooled["future_spend"])
    pooled["future_spend_per_week"] = pooled["future_spend"] / pooled["horizon_weeks"]
    pooled["log_future_spend_per_week"] = np.log1p(pooled["future_spend_per_week"])
    pooled["future_spend_vs_recent"] = pooled["future_spend"] / (
        pooled["total_spend_roll_mean4"] * pooled["horizon_weeks"]
    )
    pooled["future_spend_vs_last_year"] = pooled["future_spend"] / pooled["last_year_window_spend"].replace(0, np.nan)
    pooled["baseline_runrate"] = (
        (pooled["total_revenue_roll_mean4"] * pooled["horizon_weeks"]).fillna(0.0)
    )
    return pooled


def feature_columns(pooled: pd.DataFrame) -> list[str]:
    exclude_prefixes = ("target_",)
    exclude = {"week_start", "target_revenue"}
    cols = []
    for c in pooled.columns:
        if c in exclude or c.startswith(exclude_prefixes):
            continue
        if pooled[c].dtype.kind in "ifb":
            cols.append(c)
    return cols


def build_channel_table(weekly: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """One row per (week, horizon, channel): channel history features,
    forward-window calendar, last-year analogs, and the channel's future
    spend (budget input). Target: channel revenue over the horizon."""
    rows = []
    for ch_idx, ch in enumerate(CHANNELS):
        for h, k in HORIZON_WEEKS.items():
            sub = pd.DataFrame({"week_start": weekly["week_start"]})
            sub["channel"] = ch_idx
            sub["horizon_days"] = h
            sub["horizon_weeks"] = k
            sub["future_spend"] = weekly[f"target_{ch}_spend_{h}d"]
            sub["log_future_spend"] = np.log1p(sub["future_spend"])
            sub["target_revenue"] = weekly[f"target_{ch}_revenue_{h}d"]

            for lag in (1, 2, 4, 8, 13):
                sub[f"rev_lag{lag}"] = weekly[f"{ch}_revenue_lag{lag}"]
            for w in (4, 8, 13):
                sub[f"rev_roll_mean{w}"] = weekly[f"{ch}_revenue_roll_mean{w}"]
            sub["spend_roll_mean4"] = weekly[f"{ch}_spend_roll_mean4"]
            ch_roas = weekly[f"{ch}_revenue"] / weekly[f"{ch}_spend"].replace(0, np.nan)
            for w in (4, 8, 13):
                sub[f"roas_roll_mean{w}"] = ch_roas.shift(1).rolling(w, min_periods=1).mean()
            sub["roas_roll_mean4_log"] = np.log1p(sub["roas_roll_mean4"].clip(lower=0))
            sub["share_roll4"] = weekly[f"{ch}_share_roll4"]

            ly_rev = weekly[f"{ch}_revenue"].shift(52).rolling(k).sum().shift(-k)
            ly_spend = weekly[f"{ch}_spend"].shift(52).rolling(k).sum().shift(-k)
            sub["ly_window_rev"] = ly_rev
            sub["ly_window_roas"] = np.where(ly_spend > 0, ly_rev / ly_spend, np.nan)
            sub["log_ly_window_rev"] = np.log1p(ly_rev.clip(lower=0))

            for stem in (
                "fwd_woy_sin1", "fwd_woy_cos1", "fwd_woy_sin2", "fwd_woy_cos2",
                "fwd_bfcm_weeks", "fwd_holiday_weeks", "fwd_dec_weeks", "fwd_jan_weeks",
            ):
                sub[stem] = weekly[f"{stem}_{h}d"]
            sub["trend_idx"] = weekly["trend_idx"]
            sub["month"] = weekly["month"]
            sub["woy_sin1"] = weekly["woy_sin1"]
            sub["woy_cos1"] = weekly["woy_cos1"]

            sub["spend_vs_recent"] = sub["future_spend"] / (
                (sub["spend_roll_mean4"] * k).replace(0, np.nan)
            )
            rows.append(sub)
    table = pd.concat(rows, ignore_index=True)
    if require_target:
        table = table[table["target_revenue"].notna()]
    return table.reset_index(drop=True)


def channel_feature_cols(table: pd.DataFrame) -> list[str]:
    exclude = {"week_start", "target_revenue"}
    return [c for c in table.columns if c not in exclude and table[c].dtype.kind in "ifb"]
