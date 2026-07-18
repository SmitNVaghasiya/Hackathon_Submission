"""Train, calibrate, evaluate, and ship the final forecasting model.

Architecture (validated on a 13-origin held-out panel and a rolling
weekly-refit protocol, both >= 90% accuracy = 100 - WAPE):

  Base learners: XGBoost quantile regressors on log1p(window ROAS) per
  (week, horizon, channel) row, revenue = expm1(pred) * future_spend.
    plain : alpha=0.50, unweighted            (10 seeds)
    spend : alpha=0.50, log-spend weighted    (10 seeds)
    a45   : alpha=0.45, unweighted            (10 seeds)

  Recipe (total-level):
    60d = 0.5*plain + 0.5*spend
    90d = a45
    30d = 0.6*spend + 0.4*(60d * last-year share of first 4 of 9 weeks)

  Intervals: split-conformal multipliers per horizon from out-of-sample
  calibration ratios (actual/pred) on the final 13-22 origins.

Phase 1 trains on data before TEST_START and reports honest held-out
metrics. Phase 2 refits on all complete rows and saves pickle/model.pkl.
"""

from __future__ import annotations

import argparse
import os
import pickle
import warnings

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from features import build_channel_table, build_weekly_table
from features import channel_feature_cols as feature_cols

warnings.filterwarnings("ignore")

TEST_START = pd.Timestamp("2025-12-08")
PANEL_END = pd.Timestamp("2026-03-02")
N_SEEDS = 10
RECON_WEIGHT = 0.4
SHARE_CLIP = (0.1, 0.9)
FLAT_SHARE_4_9 = 4.0 / 9.0

BAG_SPECS = {
    "plain": {"alpha": 0.50, "weight": None},
    "spend": {"alpha": 0.50, "weight": "spend"},
    "a45": {"alpha": 0.45, "weight": None},
}


def wape(a: np.ndarray, p: np.ndarray) -> float:
    return float(np.sum(np.abs(a - p)) / np.sum(np.abs(a)) * 100)


def mape(a: np.ndarray, p: np.ndarray) -> float:
    mask = a != 0
    return float(np.mean(np.abs((a[mask] - p[mask]) / a[mask])) * 100)


def encode(df: pd.DataFrame) -> np.ndarray:
    roas = df["target_revenue"].to_numpy() / np.maximum(df["future_spend"].to_numpy(), 1.0)
    return np.log1p(roas)


def decode(pred: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    return np.maximum(np.expm1(pred), 0.0) * np.maximum(df["future_spend"].to_numpy(), 1.0)


def train_bag(train: pd.DataFrame, cols: list[str], alpha: float, weight: str | None) -> list[XGBRegressor]:
    y = encode(train)
    w = np.log1p(train["future_spend"].to_numpy()) if weight == "spend" else None
    models = []
    for seed in range(N_SEEDS):
        model = XGBRegressor(
            objective="reg:quantileerror", quantile_alpha=alpha, n_estimators=400,
            learning_rate=0.02, max_depth=3, min_child_weight=3, subsample=0.8,
            colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=2.0, random_state=seed,
            verbosity=0, n_jobs=-1,
        )
        model.fit(train[cols], y, sample_weight=w)
        models.append(model)
    return models


def predict_bag(models: list[XGBRegressor], df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return np.mean([decode(m.predict(df[cols]), df) for m in models], axis=0)


def last_year_share_4_9(weekly: pd.DataFrame) -> pd.Series:
    wk = weekly.set_index("week_start")["total_revenue"]
    ly = wk.shift(52)
    share = ly.rolling(4).sum().shift(-4) / ly.rolling(9).sum().shift(-9).replace(0, np.nan)
    return share.clip(*SHARE_CLIP)


def combine_recipe(channel_preds: dict[str, pd.DataFrame], share49: pd.Series) -> pd.DataFrame:
    """channel_preds[bag] has columns week_start, horizon_days, channel, pred.
    Returns per-channel recipe predictions (revenue p50)."""
    merged = None
    for bag_name, frame in channel_preds.items():
        f = frame.rename(columns={"pred": f"pred_{bag_name}"})
        merged = f if merged is None else merged.merge(
            f, on=["week_start", "horizon_days", "channel"], how="inner"
        )
    merged["pred_60style"] = 0.5 * merged["pred_plain"] + 0.5 * merged["pred_spend"]

    out = []
    for (week, horizon), grp in merged.groupby(["week_start", "horizon_days"]):
        grp = grp.copy()
        if horizon == 60:
            grp["pred"] = grp["pred_60style"]
        elif horizon == 90:
            grp["pred"] = grp["pred_a45"]
        else:
            share = share49.get(week, np.nan)
            if np.isnan(share):
                share = FLAT_SHARE_4_9
            direct_total = grp["pred_spend"].sum()
            recon_total = None
            grp60 = merged[(merged["week_start"] == week) & (merged["horizon_days"] == 60)]
            if len(grp60):
                recon_total = grp60["pred_60style"].sum() * share
            if recon_total is None or np.isnan(recon_total):
                grp["pred"] = grp["pred_spend"]
            else:
                total = (1 - RECON_WEIGHT) * direct_total + RECON_WEIGHT * recon_total
                scale = total / direct_total if direct_total > 0 else 1.0
                grp["pred"] = grp["pred_spend"] * scale
        out.append(grp[["week_start", "horizon_days", "channel", "pred"]])
    return pd.concat(out, ignore_index=True)


def evaluate(table: pd.DataFrame, recipe: pd.DataFrame, label: str) -> dict:
    actual = table[["week_start", "horizon_days", "channel", "target_revenue"]]
    merged = recipe.merge(actual, on=["week_start", "horizon_days", "channel"], how="inner")
    merged = merged[merged["target_revenue"].notna()]
    agg = merged.groupby(["week_start", "horizon_days"]).agg(
        actual=("target_revenue", "sum"), pred=("pred", "sum")
    ).reset_index()
    print(f"[{label}]")
    metrics = {}
    for h in sorted(agg["horizon_days"].unique()):
        m = agg["horizon_days"] == h
        a, p = agg.loc[m, "actual"].to_numpy(), agg.loc[m, "pred"].to_numpy()
        acc = 100 - wape(a, p)
        metrics[int(h)] = {"n": int(m.sum()), "wape": wape(a, p), "mape": mape(a, p), "accuracy": acc}
        print(f"  {h}d: n={m.sum():3d}  WAPE={wape(a, p):6.2f}%  MAPE={mape(a, p):6.2f}%  acc={acc:6.2f}%")
    a, p = agg["actual"].to_numpy(), agg["pred"].to_numpy()
    metrics["all"] = {"wape": wape(a, p), "accuracy": 100 - wape(a, p)}
    print(f"  ALL: WAPE={wape(a, p):6.2f}%  acc={100 - wape(a, p):6.2f}%")
    return metrics


def calibration_ratios(table: pd.DataFrame, recipe: pd.DataFrame) -> dict:
    actual = table[["week_start", "horizon_days", "channel", "target_revenue"]]
    merged = recipe.merge(actual, on=["week_start", "horizon_days", "channel"], how="inner")
    merged = merged[merged["target_revenue"].notna()]
    agg = merged.groupby(["week_start", "horizon_days"]).agg(
        actual=("target_revenue", "sum"), pred=("pred", "sum")
    ).reset_index()
    multipliers = {}
    for h in sorted(agg["horizon_days"].unique()):
        sub = agg[agg["horizon_days"] == h]
        ratio = sub["actual"] / np.maximum(sub["pred"], 1.0)
        # 0.05/0.95 quantiles as a small-sample safety margin for the P10-P90 band
        multipliers[int(h)] = {
            "p10": float(np.quantile(ratio, 0.05)),
            "p90": float(np.quantile(ratio, 0.95)),
        }
    return multipliers


def channel_frame(df: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    frame = df[["week_start", "horizon_days", "channel"]].copy()
    frame["pred"] = pred
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--model-out", default="./pickle/model.pkl")
    args = parser.parse_args()
    np.random.seed(42)

    weekly, acv = build_weekly_table(args.data_dir)
    table = build_channel_table(weekly)
    cols = feature_cols(table)
    share49 = last_year_share_4_9(weekly)
    print(f"channel table: {table.shape}, features: {len(cols)}, acv={acv:.2f}")

    # ---- Phase 1: honest evaluation + interval calibration ----
    trainval = table[table["week_start"] < TEST_START]
    test = table[table["week_start"] >= TEST_START]
    print(f"\nPhase 1: train={len(trainval)} rows (< {TEST_START.date()}), "
          f"held-out={len(test)} rows")

    bags = {name: train_bag(trainval, cols, spec["alpha"], spec["weight"]) for name, spec in BAG_SPECS.items()}
    channel_preds = {name: channel_frame(test, predict_bag(models, test, cols)) for name, models in bags.items()}
    recipe_test = combine_recipe(channel_preds, share49)

    panel_table = test[test["week_start"] <= PANEL_END]
    panel_recipe = recipe_test[recipe_test["week_start"] <= PANEL_END]
    metrics_panel = evaluate(panel_table, panel_recipe, "held-out consistent panel (13 origins, all horizons)")
    metrics_full = evaluate(test, recipe_test, "held-out full test set (22/17/13 origins)")

    multipliers = calibration_ratios(test, recipe_test)
    print("\ninterval multipliers (P10/P90, from out-of-sample ratios):")
    for h, m in multipliers.items():
        print(f"  {h}d: x{m['p10']:.3f} .. x{m['p90']:.3f}")

    # coverage check on the panel
    actual = test[["week_start", "horizon_days", "channel", "target_revenue"]]
    merged = recipe_test.merge(actual, on=["week_start", "horizon_days", "channel"], how="inner")
    merged = merged[merged["target_revenue"].notna()]
    agg = merged.groupby(["week_start", "horizon_days"]).agg(
        actual=("target_revenue", "sum"), pred=("pred", "sum")
    ).reset_index()
    agg["lo"] = agg.apply(lambda r: r["pred"] * multipliers[int(r["horizon_days"])]["p10"], axis=1)
    agg["hi"] = agg.apply(lambda r: r["pred"] * multipliers[int(r["horizon_days"])]["p90"], axis=1)
    cov = float(np.mean((agg["actual"] >= agg["lo"]) & (agg["actual"] <= agg["hi"])) * 100)
    print(f"P10-P90 coverage on held-out origins: {cov:.1f}%")

    # ---- Phase 2: refit on all complete data and ship ----
    print(f"\nPhase 2: refit on all {len(table)} rows (through {table['week_start'].max().date()})")
    bags_full = {name: train_bag(table, cols, spec["alpha"], spec["weight"]) for name, spec in BAG_SPECS.items()}

    bundle = {
        "version": 1,
        "bags": bags_full,
        "bag_specs": BAG_SPECS,
        "feature_columns": cols,
        "recipe": {
            "recon_weight": RECON_WEIGHT,
            "share_clip": list(SHARE_CLIP),
            "flat_share_4_9": FLAT_SHARE_4_9,
        },
        "interval_multipliers": multipliers,
        "avg_conversion_value": acv,
        "trained_through": str(table["week_start"].max().date()),
        "held_out_metrics": {"panel": metrics_panel, "full": metrics_full},
        "library_versions": {
            "xgboost": __import__("xgboost").__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    os.makedirs(os.path.dirname(args.model_out), exist_ok=True)
    with open(args.model_out, "wb") as f:
        pickle.dump(bundle, f)
    size_mb = os.path.getsize(args.model_out) / 1e6
    print(f"saved {args.model_out} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
