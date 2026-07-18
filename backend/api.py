"""FastAPI backend for the revenue forecasting console.

Serves the trained model bundle (pickle/model.pkl) over HTTP:
  GET  /api/overview   data status, model card, held-out accuracy
  GET  /api/history    weekly revenue/spend/ROAS series per channel
  POST /api/forecast   probabilistic forecasts, optional budget overrides
  GET  /api/insights   rule-based causal summary of recent performance

Run from the repo root:  uvicorn backend.api:app --port 8000
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
load_dotenv(ROOT / ".env")

from features import CHANNELS, HORIZON_WEEKS, build_weekly_table  # noqa: E402
from generate_features import build_inference_rows  # noqa: E402
from predict import apply_budget_override, recipe_channel_preds  # noqa: E402
from validate_data import validate_data  # noqa: E402

from backend.llm import detect_provider, generate_causal_summary  # noqa: E402

DATA_DIR = str(ROOT / "data")
MODEL_PATH = ROOT / "pickle" / "model.pkl"

app = FastAPI(title="Revenue Forecasting API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATE: dict = {}


class BudgetOverrides(BaseModel):
    budget_30d: float | None = None
    budget_60d: float | None = None
    budget_90d: float | None = None


@app.on_event("startup")
def load_state() -> None:
    with open(MODEL_PATH, "rb") as f:
        STATE["bundle"] = pickle.load(f)
    weekly, acv = build_weekly_table(DATA_DIR)
    STATE["weekly"] = weekly
    STATE["acv"] = acv
    rows, _, _ = build_inference_rows(DATA_DIR)
    STATE["rows"] = rows
    STATE["origin"] = pd.Timestamp(rows["origin_week"].iloc[0])


def horizon_records(rows: pd.DataFrame) -> list[dict]:
    bundle = STATE["bundle"]
    channel_p50 = recipe_channel_preds(rows, bundle)
    multipliers = {int(k): v for k, v in bundle["interval_multipliers"].items()}
    records = []
    for horizon, grp in channel_p50.groupby("horizon_days"):
        mult = multipliers[int(horizon)]
        levels = [("total", float(grp["p50"].sum()), float(grp["future_spend"].sum()))]
        for ch_idx, ch in enumerate(CHANNELS):
            row = grp[grp["channel"] == ch_idx]
            levels.append((ch, float(row["p50"].sum()), float(row["future_spend"].sum())))
        for level, p50, budget in levels:
            p10, p90 = p50 * mult["p10"], p50 * mult["p90"]
            records.append({
                "horizon_days": int(horizon),
                "level": level,
                "budget_spend": round(budget, 2),
                "revenue_p10": round(p10, 2),
                "revenue_p50": round(p50, 2),
                "revenue_p90": round(p90, 2),
                "roas_p10": round(p10 / budget, 2) if budget > 0 else None,
                "roas_p50": round(p50 / budget, 2) if budget > 0 else None,
                "roas_p90": round(p90 / budget, 2) if budget > 0 else None,
            })
    return records


def weekly_path(records: list[dict], origin: pd.Timestamp) -> list[dict]:
    """Translate cumulative horizon forecasts into a weekly pace path for
    charting: weeks 1-4 run at the 30d pace, 5-9 at the incremental 60d
    pace, 10-13 at the incremental 90d pace."""
    totals = {r["horizon_days"]: r for r in records if r["level"] == "total"}
    segments = []
    prev = {"revenue_p10": 0.0, "revenue_p50": 0.0, "revenue_p90": 0.0}
    prev_weeks = 0
    for h in (30, 60, 90):
        r = totals[h]
        n_weeks = HORIZON_WEEKS[h] - prev_weeks
        pace = {
            q: max((r[f"revenue_{q}"] - prev[f"revenue_{q}"]) / n_weeks, 0.0)
            for q in ("p10", "p50", "p90")
        }
        segments.append((n_weeks, pace))
        prev = r
        prev_weeks = HORIZON_WEEKS[h]
    path = []
    week = origin
    for n_weeks, pace in segments:
        for _ in range(n_weeks):
            week = week + pd.Timedelta(weeks=1)
            lo, mid, hi = sorted([pace["p10"], pace["p50"], pace["p90"]])
            path.append({
                "week_start": week.date().isoformat(),
                "p10": round(lo, 2), "p50": round(mid, 2), "p90": round(hi, 2),
            })
    return path


@app.get("/api/overview")
def overview() -> dict:
    weekly: pd.DataFrame = STATE["weekly"]
    bundle = STATE["bundle"]
    observed = weekly[weekly["total_revenue"].notna()]
    channels = []
    for ch in CHANNELS:
        active = observed[observed[f"{ch}_spend"] > 0]
        channels.append({
            "channel": ch,
            "weeks": int(len(active)),
            "first_week": active["week_start"].min().date().isoformat() if len(active) else None,
            "last_week": active["week_start"].max().date().isoformat() if len(active) else None,
            "total_revenue": round(float(observed[f"{ch}_revenue"].sum()), 2),
            "total_spend": round(float(observed[f"{ch}_spend"].sum()), 2),
        })
    metrics = bundle["held_out_metrics"]["panel"]
    return {
        "origin_week": STATE["origin"].date().isoformat(),
        "trained_through": bundle["trained_through"],
        "avg_conversion_value": round(STATE["acv"], 2),
        "channels": channels,
        "accuracy": {
            "30": round(metrics[30]["accuracy"], 1),
            "60": round(metrics[60]["accuracy"], 1),
            "90": round(metrics[90]["accuracy"], 1),
            "overall": round(metrics["all"]["accuracy"], 1),
        },
        "interval_coverage_nominal": "P10-P90",
    }


@app.get("/api/history")
def history(weeks: int = 52) -> list[dict]:
    weekly: pd.DataFrame = STATE["weekly"]
    observed = weekly[weekly["total_revenue"].notna()].tail(weeks)
    out = []
    for _, row in observed.iterrows():
        out.append({
            "week_start": row["week_start"].date().isoformat(),
            "google": round(float(row["google_revenue"]), 2),
            "bing": round(float(row["bing_revenue"]), 2),
            "meta": round(float(row["meta_revenue"]), 2),
            "revenue": round(float(row["total_revenue"]), 2),
            "spend": round(float(row["total_spend"]), 2),
            "roas": round(float(row["total_roas"]), 2) if np.isfinite(row["total_roas"]) else None,
        })
    return out


@app.post("/api/forecast")
def forecast(overrides: BudgetOverrides) -> dict:
    rows: pd.DataFrame = STATE["rows"].copy()
    for horizon, budget in ((30, overrides.budget_30d), (60, overrides.budget_60d), (90, overrides.budget_90d)):
        if budget is not None:
            if budget <= 0:
                raise HTTPException(status_code=422, detail="Budgets must be positive")
            rows = apply_budget_override(rows, horizon, budget)
    records = horizon_records(rows)
    defaults = {
        str(h): round(float(STATE["rows"].loc[STATE["rows"]["horizon_days"] == h, "future_spend"].sum()), 2)
        for h in (30, 60, 90)
    }
    return {
        "origin_week": STATE["origin"].date().isoformat(),
        "default_budgets": defaults,
        "records": records,
        "weekly_path": weekly_path(records, STATE["origin"]),
    }


@app.get("/api/validation")
def validation() -> dict:
    results = validate_data(DATA_DIR)
    return {
        "checks": results,
        "fails": sum(r["level"] == "fail" for r in results),
        "warnings": sum(r["level"] == "warning" for r in results),
    }


def build_insight_items() -> list[dict]:
    weekly: pd.DataFrame = STATE["weekly"]
    observed = weekly[weekly["total_revenue"].notna()].copy()
    recent4 = observed.tail(4)
    prior4 = observed.tail(8).head(4)
    items = []

    rev_now, rev_prior = recent4["total_revenue"].sum(), prior4["total_revenue"].sum()
    if rev_prior > 0:
        change = (rev_now / rev_prior - 1) * 100
        direction = "up" if change >= 0 else "down"
        items.append({
            "kind": "trend",
            "title": f"Revenue pace {direction} {abs(change):.1f}% over 4 weeks",
            "detail": (
                f"Last 4 weeks generated {rev_now:,.0f} vs {rev_prior:,.0f} in the prior 4. "
                f"Weekly average now {rev_now / 4:,.0f}."
            ),
        })

    mix_now = recent4[[f"{ch}_revenue" for ch in CHANNELS]].sum()
    total_now = mix_now.sum()
    if total_now > 0:
        top_ch = mix_now.idxmax().replace("_revenue", "")
        items.append({
            "kind": "mix",
            "title": f"{top_ch.capitalize()} drives {mix_now.max() / total_now * 100:.0f}% of recent revenue",
            "detail": "Channel mix over the last 4 weeks: " + ", ".join(
                f"{ch} {mix_now[f'{ch}_revenue'] / total_now * 100:.0f}%" for ch in CHANNELS
            ) + ". Concentration risk: shifts in the dominant channel move the whole forecast.",
        })

    roas4 = recent4["total_revenue"].sum() / max(recent4["total_spend"].sum(), 1.0)
    roas8 = prior4["total_revenue"].sum() / max(prior4["total_spend"].sum(), 1.0)
    items.append({
        "kind": "roas",
        "title": f"Blended ROAS {roas4:.1f}x vs {roas8:.1f}x in the prior period",
        "detail": (
            "Rising ROAS with flat spend suggests headroom to scale budget; "
            "falling ROAS suggests saturation at current spend levels."
        ),
    })

    z = (observed["total_revenue"] - observed["total_revenue"].rolling(13, min_periods=4).mean()) / (
        observed["total_revenue"].rolling(13, min_periods=4).std().replace(0, np.nan)
    )
    anomalies = observed.loc[z.abs() > 2.0, "week_start"].tail(3)
    if len(anomalies):
        weeks_str = ", ".join(d.date().isoformat() for d in anomalies)
        items.append({
            "kind": "anomaly",
            "title": f"{len(anomalies)} anomalous week(s) detected",
            "detail": f"Weeks deviating more than 2 standard deviations from trend: {weeks_str}. "
                      "Typically driven by promotions or holiday demand (BFCM window).",
        })

    month = STATE["origin"].month
    if month in (9, 10, 11):
        items.append({
            "kind": "season",
            "title": "Holiday ramp ahead",
            "detail": "The forecast window approaches the Nov-Dec peak. Historical BFCM weeks ran "
                      "5-15x normal weekly revenue; the model's seasonal features account for this.",
        })

    return items


def build_llm_context() -> dict:
    weekly: pd.DataFrame = STATE["weekly"]
    observed = weekly[weekly["total_revenue"].notna()]
    recent4, prior4 = observed.tail(4), observed.tail(8).head(4)
    records = horizon_records(STATE["rows"])
    z = (observed["total_revenue"] - observed["total_revenue"].rolling(13, min_periods=4).mean()) / (
        observed["total_revenue"].rolling(13, min_periods=4).std().replace(0, np.nan)
    )
    anomalies = [
        {"week": d.date().isoformat(), "revenue": round(float(r), 2)}
        for d, r in observed.loc[z.abs() > 2.0, ["week_start", "total_revenue"]].tail(5).itertuples(index=False)
    ]
    return {
        "forecast_origin_week": STATE["origin"].date().isoformat(),
        "held_out_accuracy_pct": STATE["bundle"]["held_out_metrics"]["panel"]["all"]["accuracy"],
        "forecasts": records,
        "recent_4_weeks": {
            "revenue": round(float(recent4["total_revenue"].sum()), 2),
            "spend": round(float(recent4["total_spend"].sum()), 2),
            "channel_revenue": {ch: round(float(recent4[f"{ch}_revenue"].sum()), 2) for ch in CHANNELS},
        },
        "prior_4_weeks": {
            "revenue": round(float(prior4["total_revenue"].sum()), 2),
            "spend": round(float(prior4["total_spend"].sum()), 2),
        },
        "detected_anomalies": anomalies,
        "attribution_notes": (
            "Meta reports conversion counts only; revenue is derived as conversions x "
            f"{STATE['acv']:.2f} USD (blended value from Google+Bing). Meta conversions cost "
            "~0.1-0.2 USD each, so derived Meta ROAS is structurally very high."
        ),
    }


@app.get("/api/insights")
def insights(llm: bool = False) -> dict:
    items = build_insight_items()
    if llm:
        narrative, provider = generate_causal_summary(build_llm_context())
        if narrative:
            return {
                "generated_from": f"LLM causal summary ({provider})",
                "items": items,
                "narrative": narrative,
                "llm_available": True,
            }
        available = detect_provider() is not None
        reason = "the LLM call failed" if available else (
            "no API key configured - set GROQ_API_KEY, GEMINI_API_KEY, OPENAI_API_KEY or "
            "ANTHROPIC_API_KEY in .env and restart the backend"
        )
        return {
            "generated_from": f"rule-based statistical summary ({reason})",
            "items": items,
            "narrative": None,
            "llm_available": False,
        }
    return {
        "generated_from": "rule-based statistical summary",
        "items": items,
        "narrative": None,
        "llm_available": detect_provider() is not None,
    }
