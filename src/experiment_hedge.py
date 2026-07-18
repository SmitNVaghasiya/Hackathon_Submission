"""Empirical check: can an online weight-adaptation harness (Hedge /
exponentially weighted average forecaster - the small-data analogue of
RL-based model combination like RLMC) beat the shipped fixed recipe?

Protocol (no look-ahead anywhere):
- Rolling origins from 2025-06-09 through 2026-03-02, weekly refits.
  At each origin, train only on rows whose forecast windows completed.
- Experts per horizon: the three base bags (plain a=0.5, spend-weighted
  a=0.5, plain a=0.45) plus the shipped fixed recipe as a fourth expert.
- Hedge updates expert weights using only windows whose actuals were
  known at that origin (feedback for an h-day window arrives h days
  after its origin - this delay is the crux for 60d/90d).
- Scored on the final 13-origin panel (2025-12-08 .. 2026-03-02).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from features import build_channel_table, build_weekly_table
from features import channel_feature_cols as feature_cols

warnings.filterwarnings("ignore")

ROLL_START = pd.Timestamp("2025-06-09")
PANEL_START = pd.Timestamp("2025-12-08")
PANEL_END = pd.Timestamp("2026-03-02")
SEEDS = range(5)


def wape(a: np.ndarray, p: np.ndarray) -> float:
    return float(np.sum(np.abs(a - p)) / np.sum(np.abs(a)) * 100)


def encode(df: pd.DataFrame) -> np.ndarray:
    roas = df["target_revenue"].to_numpy() / np.maximum(df["future_spend"].to_numpy(), 1.0)
    return np.log1p(roas)


def decode(pred: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    return np.maximum(np.expm1(pred), 0.0) * np.maximum(df["future_spend"].to_numpy(), 1.0)


def bag(train, rows, cols, alpha, weight_mode):
    y = encode(train)
    w = np.log1p(train["future_spend"].to_numpy()) if weight_mode == "spend" else None
    preds = []
    for seed in SEEDS:
        model = XGBRegressor(
            objective="reg:quantileerror", quantile_alpha=alpha, n_estimators=400,
            learning_rate=0.02, max_depth=3, min_child_weight=3, subsample=0.8,
            colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=2.0, random_state=seed,
            verbosity=0, n_jobs=-1,
        )
        model.fit(train[cols], y, sample_weight=w)
        preds.append(decode(model.predict(rows[cols]), rows))
    return np.mean(preds, axis=0)


def main() -> None:
    weekly, _ = build_weekly_table("./data")
    table = build_channel_table(weekly)
    cols = feature_cols(table)
    table = table.sort_values(["week_start", "horizon_days", "channel"]).reset_index(drop=True)
    completion = table["week_start"] + pd.to_timedelta(table["horizon_weeks"] * 7, unit="D")

    wk = weekly.set_index("week_start")["total_revenue"]
    ly = wk.shift(52)
    share49 = (ly.rolling(4).sum().shift(-4) / ly.rolling(9).sum().shift(-9).replace(0, np.nan)).clip(0.1, 0.9)

    origins = sorted(
        table.loc[(table["week_start"] >= ROLL_START) & (table["week_start"] <= PANEL_END), "week_start"].unique()
    )
    print(f"rolling refits over {len(origins)} origins ({origins[0].date()} .. {origins[-1].date()})")

    frames = []
    for i, origin in enumerate(origins):
        train = table[completion <= origin]
        rows = table[table["week_start"] == origin]
        f = rows[["week_start", "horizon_days", "target_revenue"]].copy()
        f["plain"] = bag(train, rows, cols, 0.50, None)
        f["spend"] = bag(train, rows, cols, 0.50, "spend")
        f["a45"] = bag(train, rows, cols, 0.45, None)
        frames.append(f)
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(origins)} origins")
    detail = pd.concat(frames, ignore_index=True)

    agg = detail.groupby(["week_start", "horizon_days"]).agg(
        actual=("target_revenue", "sum"), plain=("plain", "sum"),
        spend=("spend", "sum"), a45=("a45", "sum"),
    ).reset_index()

    # shipped fixed recipe as fourth expert
    wide = {c: agg.pivot(index="week_start", columns="horizon_days", values=c)
            for c in ("plain", "spend", "a45", "actual")}
    blend60 = 0.5 * wide["plain"][60] + 0.5 * wide["spend"][60]
    s49 = share49.reindex(blend60.index)
    recipe = pd.DataFrame({
        30: 0.6 * wide["spend"][30] + 0.4 * (blend60 * s49),
        60: blend60,
        90: wide["a45"][90],
    })

    experts = ["plain", "spend", "a45", "recipe"]

    def expert_pred(name: str, horizon: int) -> pd.Series:
        return recipe[horizon] if name == "recipe" else wide[name][horizon]

    print("\n=== Hedge online weighting vs fixed recipe (panel scoring) ===")
    results = {}
    horizon_weeks = {30: 4, 60: 9, 90: 13}
    for horizon in (30, 60, 90):
        actual = wide["actual"][horizon].dropna()
        idx = actual.index
        preds = {e: expert_pred(e, horizon).reindex(idx) for e in experts}

        hedge_out, weights_log = [], []
        cum_loss = {e: 0.0 for e in experts}
        n_feedback_seen = 0
        feedback_ptr = 0
        for t, origin in enumerate(idx):
            # ingest feedback from windows completed by this origin
            while feedback_ptr < len(idx) and idx[feedback_ptr] + pd.Timedelta(weeks=horizon_weeks[horizon]) <= origin:
                fb = idx[feedback_ptr]
                for e in experts:
                    ape = abs(preds[e][fb] - actual[fb]) / max(actual[fb], 1.0)
                    cum_loss[e] += min(ape, 1.0)
                n_feedback_seen += 1
                feedback_ptr += 1
            eta = np.sqrt(8 * np.log(len(experts)) / max(n_feedback_seen, 1))
            raw = np.array([np.exp(-eta * cum_loss[e]) for e in experts])
            w = raw / raw.sum()
            weights_log.append(w)
            hedge_out.append(sum(w[j] * preds[e][origin] for j, e in enumerate(experts)))
        hedge_series = pd.Series(hedge_out, index=idx)

        panel = idx[(idx >= PANEL_START) & (idx <= PANEL_END)]
        a = actual.reindex(panel).to_numpy()
        row = {e: 100 - wape(a, preds[e].reindex(panel).to_numpy()) for e in experts}
        row["hedge"] = 100 - wape(a, hedge_series.reindex(panel).to_numpy())
        row["uniform"] = 100 - wape(a, np.mean([preds[e].reindex(panel).to_numpy() for e in experts], axis=0))
        results[horizon] = row
        final_w = dict(zip(experts, np.round(weights_log[-1], 3)))
        print(f"  {horizon}d: n_feedback_by_panel_end={n_feedback_seen}  final hedge weights={final_w}")
        print("       " + "  ".join(f"{k}={v:5.2f}" for k, v in row.items()))

    print("\n=== overall (panel, all horizons pooled) ===")
    for strategy in ["plain", "spend", "a45", "recipe", "hedge", "uniform"]:
        total_num, total_den = 0.0, 0.0
        for horizon in (30, 60, 90):
            actual = wide["actual"][horizon].dropna()
            panel = actual.index[(actual.index >= PANEL_START) & (actual.index <= PANEL_END)]
            a = actual.reindex(panel).to_numpy()
            total_den += np.sum(np.abs(a))
            total_num += np.sum(np.abs(a)) * (100 - results[horizon][strategy]) / 100
        print(f"  {strategy:<8} accuracy={100 - total_num / total_den * 100:5.2f}%")


if __name__ == "__main__":
    main()
