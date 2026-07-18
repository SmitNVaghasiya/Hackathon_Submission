# Probabilistic Revenue Forecasting for E-commerce Marketing

Forecasts total and per-channel (Google Ads, Microsoft/Bing Ads, Meta Ads)
e-commerce revenue and ROAS over 30/60/90-day windows, as probabilistic
P10/P50/P90 ranges, conditional on future media budgets.

## How it works

- The three channel CSVs in `data/` are aggregated to weekly grain. Meta has
  no revenue column, so Meta revenue = conversions x average conversion value
  derived from Google + Bing (attribution data treated as source of truth).
- One supervised row per (week, horizon, channel) with lag/rolling revenue and
  ROAS history, seasonality (Fourier terms, holiday/BFCM flags), last-year
  window analogs, and the future window's media spend (the budget input).
- Base learners: seed-bagged XGBoost quantile regressors on log1p(window
  ROAS); revenue = expm1(prediction) x future spend. Three bags: unweighted
  alpha=0.50, log-spend-weighted alpha=0.50, unweighted alpha=0.45.
- Horizon recipe: 60d = mean of the two alpha=0.50 bags; 90d = alpha=0.45 bag;
  30d = spend-weighted bag reconciled against the 60d forecast scaled by last
  year's within-window revenue share.
- Intervals: split-conformal multipliers per horizon estimated from
  out-of-sample forecast ratios.

## Held-out accuracy (100 - WAPE, last 13 forecast origins, never trained on)

| Horizon | Accuracy | MAPE |
|---|---|---|
| 30 days | 87.2% | 15.0% |
| 60 days | 91.6% | 9.2% |
| 90 days | 90.0% | 10.1% |
| Overall | 90.1% | - |

Rolling-origin weekly-refit protocol over the same origins: 90.9% overall.

## Repository structure

```
run.sh                  # entry point: features + predictions in one command
requirements.txt        # pinned dependencies (scoring pipeline)
requirements-app.txt    # extra dependencies for the local dashboard app
data/                   # input CSVs (replaced with held-out data at test time)
pickle/model.pkl        # trained model bundle (committed)
src/
  features.py           # weekly aggregation + feature engineering
  validate_data.py      # campaign consistency validation (schema, dupes, gaps)
  generate_features.py  # builds inference features from data/
  predict.py            # loads model.pkl, writes probabilistic forecasts
  final_model.py        # training: evaluation, calibration, refit, save
  validate_recipe.py    # robustness checks (seed blocks, rolling refits)
  backtest_report.py    # walk-forward predicted-vs-actual report
  experiment_hedge.py   # online weight-adaptation (Hedge) study
backend/
  api.py                # FastAPI server for the dashboard
  llm.py                # LLM causal-summary client (Gemini/OpenAI/Anthropic)
frontend/               # React + Vite forecasting console (Kestrel)
output/predictions.csv  # forecast output
```

## Running

Python 3.12. Install and run:

```bash
pip install -r requirements.txt
./run.sh ./data ./pickle/model.pkl ./output/predictions.csv
```

`run.sh` reads whatever CSVs are in the data directory (matched by filename
keyword: google / bing / meta), anchors the forecast at the latest complete
week, and writes one row per (horizon, level) with P10/P50/P90 revenue and
ROAS plus the budget used.

Budget simulation: default budgets are the trailing 4-week average spend
scaled to the horizon. Override with, e.g.:

```bash
python src/predict.py --budget-30d 100000
```

Retraining: `python src/final_model.py` (prints held-out metrics, then refits
on all data and overwrites `pickle/model.pkl`).

No network access is needed at run time. All randomness is seeded.

## Dashboard (optional, not part of the scoring pipeline)

A local forecasting console with the revenue river chart, P10/P50/P90 horizon
panels, an interactive budget simulator, channel contribution, and a
rule-based operational summary.

```bash
pip install -r requirements-app.txt
uvicorn backend.api:app --port 8000          # from the repo root

cd frontend
npm install
npm run dev                                   # http://localhost:5173
```

Node 18+ (managed via nvm). The Vite dev server proxies /api to the FastAPI
backend on port 8000.

AI-assisted causal summaries: copy `.env.example` to `.env` in the repo root
and fill in one API key (Groq, Gemini, OpenAI, or Anthropic). The backend
loads it on startup, and the dashboard's "AI analysis" button will generate
an LLM narrative (anomaly interpretation, causal drivers, risks, budget
recommendation):

```bash
cp .env.example .env    # then edit .env and add your key
```

`.env` is gitignored so keys never reach the repository. Without a key the
app falls back to the built-in statistical summary. The scoring pipeline
(run.sh) never calls any network API either way.

Campaign consistency validation runs automatically inside run.sh (non-fatal
report) and standalone via `python src/validate_data.py --data-dir ./data`.
