"""Load the pickled model bundle and produce probabilistic forecasts.

Output: one row per (horizon, level) where level is total or a channel,
with p10/p50/p90 revenue and ROAS forecasts and the budget used.

Budget simulation: --budget-30d/--budget-60d/--budget-90d override the
default trailing-average budgets (values are total media spend for the
horizon, split across channels by their trailing spend share).
"""

from __future__ import annotations

import argparse
import os
import pickle

import numpy as np
import pandas as pd

from features import CHANNELS

QUANTILE_KEYS = ("p10", "p50", "p90")


def apply_budget_override(rows: pd.DataFrame, horizon: int, total_budget: float) -> pd.DataFrame:
    out = rows.copy()
    m = out["horizon_days"] == horizon
    current = out.loc[m, "future_spend"].sum()
    if current <= 0:
        share = pd.Series(1.0 / len(CHANNELS), index=out.loc[m].index)
    else:
        share = out.loc[m, "future_spend"] / current
    out.loc[m, "future_spend"] = total_budget * share
    out.loc[m, "log_future_spend"] = np.log1p(out.loc[m, "future_spend"])
    out.loc[m, "spend_vs_recent"] = out.loc[m, "future_spend"] / (
        (out.loc[m, "spend_roll_mean4"] * out.loc[m, "horizon_weeks"]).replace(0, np.nan)
    )
    return out


def decode(pred: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    return np.maximum(np.expm1(pred), 0.0) * np.maximum(df["future_spend"].to_numpy(), 1.0)


def predict_bag(models: list, df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return np.mean([decode(m.predict(df[cols]), df) for m in models], axis=0)


def recipe_channel_preds(rows: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    cols = bundle["feature_columns"]
    preds = {name: predict_bag(models, rows, cols) for name, models in bundle["bags"].items()}
    frame = rows[["horizon_days", "channel", "future_spend"]].copy()
    for name, values in preds.items():
        frame[f"pred_{name}"] = values
    frame["pred_60style"] = 0.5 * frame["pred_plain"] + 0.5 * frame["pred_spend"]

    recon_weight = bundle["recipe"]["recon_weight"]
    share = rows["ly_share_4_9"].iloc[0]
    if pd.isna(share):
        share = bundle["recipe"]["flat_share_4_9"]

    out = []
    total60 = frame.loc[frame["horizon_days"] == 60, "pred_60style"].sum()
    for horizon, grp in frame.groupby("horizon_days"):
        grp = grp.copy()
        if horizon == 60:
            grp["p50"] = grp["pred_60style"]
        elif horizon == 90:
            grp["p50"] = grp["pred_a45"]
        else:
            direct_total = grp["pred_spend"].sum()
            recon_total = total60 * share if total60 > 0 else direct_total
            total = (1 - recon_weight) * direct_total + recon_weight * recon_total
            scale = total / direct_total if direct_total > 0 else 1.0
            grp["p50"] = grp["pred_spend"] * scale
        out.append(grp[["horizon_days", "channel", "future_spend", "p50"]])
    return pd.concat(out, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="./output/features.csv")
    parser.add_argument("--model", default="./pickle/model.pkl")
    parser.add_argument("--output", default="./output/predictions.csv")
    parser.add_argument("--budget-30d", type=float, default=None)
    parser.add_argument("--budget-60d", type=float, default=None)
    parser.add_argument("--budget-90d", type=float, default=None)
    args = parser.parse_args()

    with open(args.model, "rb") as f:
        bundle = pickle.load(f)

    rows = pd.read_csv(args.features)
    rows["week_start"] = pd.to_datetime(rows["week_start"])
    origin = rows["origin_week"].iloc[0]

    for horizon, budget in ((30, args.budget_30d), (60, args.budget_60d), (90, args.budget_90d)):
        if budget is not None:
            rows = apply_budget_override(rows, horizon, budget)

    channel_p50 = recipe_channel_preds(rows, bundle)
    multipliers = {int(k): v for k, v in bundle["interval_multipliers"].items()}

    records = []
    for horizon, grp in channel_p50.groupby("horizon_days"):
        mult = multipliers[int(horizon)]
        levels = [("total", grp["p50"].sum(), grp["future_spend"].sum())]
        for ch_idx, ch in enumerate(CHANNELS):
            row = grp[grp["channel"] == ch_idx]
            levels.append((ch, float(row["p50"].sum()), float(row["future_spend"].sum())))
        for level, p50, budget in levels:
            p10, p90 = p50 * mult["p10"], p50 * mult["p90"]
            records.append({
                "origin_week": origin,
                "horizon_days": int(horizon),
                "level": level,
                "budget_spend": round(budget, 2),
                "revenue_p10": round(p10, 2),
                "revenue_p50": round(p50, 2),
                "revenue_p90": round(p90, 2),
                "roas_p10": round(p10 / budget, 2) if budget > 0 else np.nan,
                "roas_p50": round(p50 / budget, 2) if budget > 0 else np.nan,
                "roas_p90": round(p90 / budget, 2) if budget > 0 else np.nan,
            })

    out = pd.DataFrame.from_records(records)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    out.to_csv(args.output, index=False)
    print(out.to_string(index=False))
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
