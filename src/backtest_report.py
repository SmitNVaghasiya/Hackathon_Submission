"""Walk-forward backtest report: predicted vs actual for every forecast
origin week in the data.

For each origin week (starting once ~40 weeks of completed target windows
exist), the model is retrained ONLY on windows that had fully completed by
that origin, then forecasts the next 30/60/90 days. This is an honest
simulation: no prediction ever sees its own future.

Output: output/backtest_report.csv with one row per (origin week, horizon,
level) where level is total or a channel. Recent origins whose windows have
not completed yet appear with a blank actual (these are true forecasts).
"""

from __future__ import annotations

import argparse
import os
import pickle
import warnings

import numpy as np
import pandas as pd

from features import CHANNELS, build_channel_table, build_weekly_table
from features import channel_feature_cols as feature_cols
from final_model import combine_recipe, last_year_share_4_9
from validate_recipe import bag_seeds

warnings.filterwarnings("ignore")

MIN_TRAIN_ROWS = 200
SEEDS = range(3)
LEVEL_ORDER = {"total": 0, "google": 1, "bing": 2, "meta": 3}


def wape(a: np.ndarray, p: np.ndarray) -> float:
    return float(np.sum(np.abs(a - p)) / np.sum(np.abs(a)) * 100)


def prepare_table(weekly: pd.DataFrame) -> pd.DataFrame:
    table = build_channel_table(weekly, require_target=False)
    fallback = table["spend_roll_mean4"] * table["horizon_weeks"]
    table["budget_source"] = np.where(
        table["future_spend"].notna(), "actual spend", "estimated (trailing 4wk avg)"
    )
    table["future_spend"] = table["future_spend"].fillna(fallback)
    table["log_future_spend"] = np.log1p(table["future_spend"])
    table["spend_vs_recent"] = table["future_spend"] / (
        (table["spend_roll_mean4"] * table["horizon_weeks"]).replace(0, np.nan)
    )
    return table[table["future_spend"].notna()].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--model", default="./pickle/model.pkl")
    parser.add_argument("--out", default="./output/backtest_report.csv")
    args = parser.parse_args()

    with open(args.model, "rb") as f:
        multipliers = {int(k): v for k, v in pickle.load(f)["interval_multipliers"].items()}

    weekly, _ = build_weekly_table(args.data_dir)
    share49 = last_year_share_4_9(weekly)
    table = prepare_table(weekly)
    cols = feature_cols(build_channel_table(weekly, require_target=True))
    completion = table["week_start"] + pd.to_timedelta(table["horizon_weeks"] * 7, unit="D")

    origins = sorted(table["week_start"].unique())
    records = []
    trained = 0
    for origin in origins:
        train = table[(completion <= origin) & (table["target_revenue"].notna())]
        if len(train) < MIN_TRAIN_ROWS:
            continue
        rows = table[table["week_start"] == origin]
        if len(rows) == 0:
            continue
        channel_preds = {}
        for bag, (alpha, weight) in {
            "plain": (0.50, "none"), "spend": (0.50, "spend"), "a45": (0.45, "none"),
        }.items():
            frame = rows[["week_start", "horizon_days", "channel"]].copy()
            frame["pred"] = bag_seeds(train, rows, cols, alpha, SEEDS, weight)
            channel_preds[bag] = frame
        recipe = combine_recipe(channel_preds, share49)
        merged = recipe.merge(
            rows[["week_start", "horizon_days", "channel", "target_revenue", "future_spend", "budget_source"]],
            on=["week_start", "horizon_days", "channel"], how="left",
        )
        records.append(merged)
        trained += 1
        if trained % 10 == 0:
            print(f"  {trained} origins done (through {pd.Timestamp(origin).date()})")

    detail = pd.concat(records, ignore_index=True)
    detail["level"] = detail["channel"].map(dict(enumerate(CHANNELS)))

    totals = (
        detail.groupby(["week_start", "horizon_days"])
        .agg(pred=("pred", "sum"), target_revenue=("target_revenue", "sum"),
             future_spend=("future_spend", "sum"), budget_source=("budget_source", "first"))
        .reset_index()
    )
    totals["level"] = "total"
    zero_actual = detail.groupby(["week_start", "horizon_days"])["target_revenue"].apply(
        lambda s: s.isna().any()
    )
    totals = totals.merge(zero_actual.rename("any_missing"), on=["week_start", "horizon_days"])
    totals.loc[totals["any_missing"], "target_revenue"] = np.nan
    totals = totals.drop(columns="any_missing")

    out = pd.concat([totals, detail.drop(columns="channel")], ignore_index=True)
    out["horizon_weeks"] = out["horizon_days"].map({30: 4, 60: 9, 90: 13})
    out["window_start"] = out["week_start"] + pd.Timedelta(days=7)
    out["window_end"] = out["week_start"] + pd.to_timedelta(out["horizon_weeks"] * 7 + 6, unit="D")
    out["revenue_p10"] = out.apply(lambda r: r["pred"] * multipliers[int(r["horizon_days"])]["p10"], axis=1)
    out["revenue_p90"] = out.apply(lambda r: r["pred"] * multipliers[int(r["horizon_days"])]["p90"], axis=1)
    out["error"] = out["pred"] - out["target_revenue"]
    out["ape_pct"] = (out["error"].abs() / out["target_revenue"].replace(0, np.nan) * 100).round(1)
    out["within_p10_p90"] = np.where(
        out["target_revenue"].notna(),
        (out["target_revenue"] >= out["revenue_p10"]) & (out["target_revenue"] <= out["revenue_p90"]),
        None,
    )
    out["roas_actual"] = (out["target_revenue"] / out["future_spend"].replace(0, np.nan)).round(2)
    out["roas_p50"] = (out["pred"] / out["future_spend"].replace(0, np.nan)).round(2)

    out = out.rename(columns={
        "week_start": "origin_week", "pred": "revenue_p50",
        "target_revenue": "revenue_actual", "future_spend": "budget_spend",
    })
    out["level_order"] = out["level"].map(LEVEL_ORDER)
    out = out.sort_values(["origin_week", "horizon_days", "level_order"]).drop(columns=["level_order", "horizon_weeks"])
    for c in ["revenue_p50", "revenue_actual", "budget_spend", "revenue_p10", "revenue_p90", "error"]:
        out[c] = out[c].round(2)
    for c in ["origin_week", "window_start", "window_end"]:
        out[c] = pd.to_datetime(out[c]).dt.date

    cols_order = [
        "origin_week", "horizon_days", "window_start", "window_end", "level",
        "budget_spend", "budget_source", "revenue_actual", "revenue_p10",
        "revenue_p50", "revenue_p90", "error", "ape_pct", "within_p10_p90",
        "roas_actual", "roas_p50",
    ]
    out = out[cols_order]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}  ({len(out)} rows, {trained} origins)")

    scored = out[(out["level"] == "total") & (out["revenue_actual"].notna())]
    print("\n=== walk-forward accuracy (total revenue, 100 - WAPE) ===")
    for label, frame in [
        ("all origins", scored),
        ("2025 onwards", scored[pd.to_datetime(scored["origin_week"]) >= "2025-01-01"]),
        ("final 13-origin panel", scored[pd.to_datetime(scored["origin_week"]) >= "2025-12-08"]),
    ]:
        parts = []
        for h in (30, 60, 90):
            m = frame[frame["horizon_days"] == h]
            if len(m) == 0:
                continue
            acc = 100 - wape(m["revenue_actual"].to_numpy(), m["revenue_p50"].to_numpy())
            parts.append(f"{h}d={acc:5.2f}% (n={len(m)})")
        cov = frame["within_p10_p90"].mean() * 100 if len(frame) else float("nan")
        print(f"  {label:<22} " + "  ".join(parts) + f"  band coverage={cov:.0f}%")


if __name__ == "__main__":
    main()
