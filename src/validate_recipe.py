"""Robustness checks for the shipped recipe (self-contained).

1. Seed-block stability on the fixed held-out split.
2. Rolling-origin weekly-refit protocol over the panel origins.

Recipe (same as final_model.py):
  p50_plain  = bag(alpha=0.50, weight=none)
  p50_spend  = bag(alpha=0.50, weight=log-spend)
  p50_45     = bag(alpha=0.45, weight=none)
  blend60    = 0.5*plain60 + 0.5*spend60
  30d = 0.6*spend30 + 0.4*(blend60 * ly_share_4_9)
  60d = blend60
  90d = p45_90
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from features import build_channel_table, build_weekly_table
from features import channel_feature_cols as feature_cols

warnings.filterwarnings("ignore")

TEST_START = pd.Timestamp("2025-12-08")
PANEL_END = pd.Timestamp("2026-03-02")


def wape(a: np.ndarray, p: np.ndarray) -> float:
    return float(np.sum(np.abs(a - p)) / np.sum(np.abs(a)) * 100)


def encode(df: pd.DataFrame) -> np.ndarray:
    roas = df["target_revenue"].to_numpy() / np.maximum(df["future_spend"].to_numpy(), 1.0)
    return np.log1p(roas)


def decode(pred: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    return np.maximum(np.expm1(pred), 0.0) * np.maximum(df["future_spend"].to_numpy(), 1.0)


def bag_seeds(train, test, cols, alpha, seeds, weight_mode):
    y = encode(train)
    w = np.log1p(train["future_spend"].to_numpy()) if weight_mode == "spend" else None
    preds = []
    for seed in seeds:
        model = XGBRegressor(
            objective="reg:quantileerror", quantile_alpha=alpha, n_estimators=400,
            learning_rate=0.02, max_depth=3, min_child_weight=3, subsample=0.8,
            colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=2.0, random_state=seed,
            verbosity=0, n_jobs=-1,
        )
        model.fit(train[cols], y, sample_weight=w)
        preds.append(decode(model.predict(test[cols]), test))
    return np.mean(preds, axis=0)


def to_wide(test, pred):
    frame = test[["week_start", "horizon_days", "target_revenue"]].copy()
    frame["pred"] = pred
    agg = frame.groupby(["week_start", "horizon_days"]).agg(
        actual=("target_revenue", "sum"), pred=("pred", "sum")
    ).reset_index()
    return (
        agg.pivot(index="week_start", columns="horizon_days", values="pred"),
        agg.pivot(index="week_start", columns="horizon_days", values="actual"),
    )


def recipe_preds(p, ps, p45, s49):
    blend60 = 0.5 * p[60] + 0.5 * ps[60]
    return {
        30: 0.6 * ps[30] + 0.4 * (blend60 * s49),
        60: blend60,
        90: p45[90],
    }


def score(preds, a, label):
    accs = {h: 100 - wape(a[h].to_numpy(), preds[h].to_numpy()) for h in (30, 60, 90)}
    a_all = np.concatenate([a[h].to_numpy() for h in (30, 60, 90)])
    p_all = np.concatenate([preds[h].to_numpy() for h in (30, 60, 90)])
    print(f"  {label}: 30d={accs[30]:5.2f}  60d={accs[60]:5.2f}  90d={accs[90]:5.2f}  "
          f"ALL={100 - wape(a_all, p_all):5.2f}")


def main() -> None:
    weekly, _ = build_weekly_table("./data")
    table = build_channel_table(weekly)
    cols = feature_cols(table)
    trainval = table[table["week_start"] < TEST_START]
    test = table[table["week_start"] >= TEST_START]

    wk = weekly.set_index("week_start")["total_revenue"]
    ly = wk.shift(52)
    share49 = (ly.rolling(4).sum().shift(-4) / ly.rolling(9).sum().shift(-9).replace(0, np.nan)).clip(0.1, 0.9)

    print("### seed-block stability (fixed split, consistent panel) ###")
    for block, seeds in [("seeds 0-9", range(10)), ("seeds 10-19", range(10, 20)), ("seeds 20-29", range(20, 30))]:
        wp, wa = to_wide(test, bag_seeds(trainval, test, cols, 0.5, seeds, "none"))
        ws, _ = to_wide(test, bag_seeds(trainval, test, cols, 0.5, seeds, "spend"))
        w45, _ = to_wide(test, bag_seeds(trainval, test, cols, 0.45, seeds, "none"))
        p = wp[wp.index <= PANEL_END]
        ps = ws[ws.index <= PANEL_END]
        p45 = w45[w45.index <= PANEL_END]
        a = wa[wa.index <= PANEL_END]
        score(recipe_preds(p, ps, p45, share49.reindex(p.index)), a, block)

    print("\n### rolling-origin weekly refit (panel origins) ###")
    table = table.sort_values(["week_start", "horizon_days", "channel"]).reset_index(drop=True)
    completion = table["week_start"] + pd.to_timedelta(table["horizon_weeks"] * 7, unit="D")
    origins = sorted(
        table.loc[(table["week_start"] >= TEST_START) & (table["week_start"] <= PANEL_END), "week_start"].unique()
    )
    frames = []
    for origin in origins:
        train = table[completion <= origin]
        rows = table[table["week_start"] == origin]
        f = rows[["week_start", "horizon_days", "target_revenue"]].copy()
        f["plain"] = bag_seeds(train, rows, cols, 0.5, range(5), "none")
        f["spend"] = bag_seeds(train, rows, cols, 0.5, range(5), "spend")
        f["a45"] = bag_seeds(train, rows, cols, 0.45, range(5), "none")
        frames.append(f)
    detail = pd.concat(frames, ignore_index=True)
    agg = detail.groupby(["week_start", "horizon_days"]).agg(
        actual=("target_revenue", "sum"), plain=("plain", "sum"),
        spend=("spend", "sum"), a45=("a45", "sum"),
    ).reset_index()
    wp = agg.pivot(index="week_start", columns="horizon_days", values="plain")
    ws = agg.pivot(index="week_start", columns="horizon_days", values="spend")
    w45 = agg.pivot(index="week_start", columns="horizon_days", values="a45")
    wa = agg.pivot(index="week_start", columns="horizon_days", values="actual")
    score(recipe_preds(wp, ws, w45, share49.reindex(wp.index)), wa, "rolling refit")


if __name__ == "__main__":
    main()
