"""Campaign consistency validation for the channel CSVs in a data directory.

Checks schema, duplicates, negative values, weekly coverage gaps, and
campaign naming consistency. Levels: pass / warning / fail. Designed to be
non-fatal: callers report findings but the forecasting pipeline continues
unless files or required columns are missing entirely.
"""

from __future__ import annotations

import argparse

import pandas as pd

from features import find_file, parse_dates

CHANNEL_SPECS = {
    "google": {
        "keyword": "google",
        "date_col": "segments_date",
        "id_col": "campaign_id",
        "name_col": "campaign_name",
        "required": [
            "campaign_id", "segments_date", "metrics_clicks", "metrics_conversions",
            "metrics_cost_micros", "metrics_impressions", "metrics_conversions_value",
            "campaign_name",
        ],
        "non_negative": [
            "metrics_clicks", "metrics_conversions", "metrics_cost_micros",
            "metrics_impressions", "metrics_conversions_value",
        ],
    },
    "bing": {
        "keyword": "bing",
        "date_col": "TimePeriod",
        "id_col": "CampaignId",
        "name_col": "CampaignName",
        "required": [
            "CampaignId", "TimePeriod", "Revenue", "Spend", "Clicks",
            "Impressions", "Conversions", "CampaignName",
        ],
        "non_negative": ["Revenue", "Spend", "Clicks", "Impressions", "Conversions"],
    },
    "meta": {
        "keyword": "meta",
        "date_col": "date_start",
        "id_col": "campaign_id",
        "name_col": "campaign_name",
        "required": [
            "campaign_id", "date_start", "spend", "clicks", "impressions",
            "conversion", "campaign_name",
        ],
        "non_negative": ["spend", "clicks", "impressions", "conversion"],
    },
}


def check(name: str, level: str, detail: str) -> dict:
    return {"check": name, "level": level, "detail": detail}


def validate_channel(channel: str, data_dir: str) -> list[dict]:
    spec = CHANNEL_SPECS[channel]
    results: list[dict] = []
    try:
        path = find_file(data_dir, spec["keyword"])
    except FileNotFoundError:
        results.append(check(f"{channel}: file present", "fail", f"No CSV matching '{spec['keyword']}' in data dir"))
        return results
    df = pd.read_csv(path)
    results.append(check(f"{channel}: file present", "pass", f"{len(df):,} rows"))

    missing = [c for c in spec["required"] if c not in df.columns]
    if missing:
        results.append(check(f"{channel}: schema", "fail", f"Missing columns: {', '.join(missing)}"))
        return results
    results.append(check(f"{channel}: schema", "pass", f"All {len(spec['required'])} required columns present"))

    try:
        dates = parse_dates(df[spec["date_col"]])
    except Exception as exc:
        results.append(check(f"{channel}: dates parseable", "fail", str(exc)[:120]))
        return results
    results.append(check(
        f"{channel}: dates parseable", "pass",
        f"{dates.min().date()} to {dates.max().date()}",
    ))

    dupes = df.duplicated(subset=[spec["id_col"], spec["date_col"]]).sum()
    if dupes:
        results.append(check(
            f"{channel}: duplicate campaign-days", "warning",
            f"{dupes:,} duplicate (campaign, date) rows - aggregated by sum downstream",
        ))
    else:
        results.append(check(f"{channel}: duplicate campaign-days", "pass", "No duplicates"))

    negatives = {c: int((df[c] < 0).sum()) for c in spec["non_negative"] if (df[c] < 0).any()}
    if negatives:
        results.append(check(f"{channel}: non-negative metrics", "warning", f"Negative values in {negatives}"))
    else:
        results.append(check(f"{channel}: non-negative metrics", "pass", "No negative spend/clicks/conversions"))

    null_rates = {c: float(df[c].isna().mean()) for c in spec["required"] if df[c].isna().any()}
    heavy_nulls = {c: f"{r * 100:.0f}%" for c, r in null_rates.items() if r > 0.05}
    if heavy_nulls:
        results.append(check(f"{channel}: null rates", "warning", f"Columns with >5% nulls: {heavy_nulls}"))
    else:
        results.append(check(f"{channel}: null rates", "pass", "No column exceeds 5% nulls"))

    weeks = (dates - pd.to_timedelta(dates.dt.weekday, unit="D")).dt.normalize()
    expected = pd.date_range(weeks.min(), weeks.max(), freq="7D")
    missing_weeks = len(expected.difference(weeks.unique()))
    if missing_weeks:
        results.append(check(
            f"{channel}: weekly coverage", "warning",
            f"{missing_weeks} week(s) with no rows between first and last activity",
        ))
    else:
        results.append(check(f"{channel}: weekly coverage", "pass", f"{len(expected)} consecutive weeks covered"))

    names_per_id = df.groupby(spec["id_col"])[spec["name_col"]].nunique()
    inconsistent = int((names_per_id > 1).sum())
    if inconsistent:
        results.append(check(
            f"{channel}: campaign naming", "warning",
            f"{inconsistent} campaign id(s) mapped to multiple names",
        ))
    else:
        results.append(check(
            f"{channel}: campaign naming", "pass",
            f"{df[spec['id_col']].nunique()} campaigns, one name each",
        ))

    recent_cutoff = dates.max() - pd.Timedelta(weeks=4)
    active_recent = df.loc[dates >= recent_cutoff, spec["id_col"]].nunique()
    results.append(check(
        f"{channel}: campaign continuity", "pass",
        f"{active_recent} of {df[spec['id_col']].nunique()} campaigns active in the last 4 weeks",
    ))
    return results


def validate_data(data_dir: str) -> list[dict]:
    results = []
    for channel in CHANNEL_SPECS:
        results.extend(validate_channel(channel, data_dir))
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="./data")
    args = parser.parse_args()
    results = validate_data(args.data_dir)
    width = max(len(r["check"]) for r in results)
    for r in results:
        print(f"  [{r['level'].upper():<7}] {r['check']:<{width}}  {r['detail']}")
    fails = sum(r["level"] == "fail" for r in results)
    warns = sum(r["level"] == "warning" for r in results)
    print(f"\n{len(results)} checks: {fails} fail, {warns} warning")


if __name__ == "__main__":
    main()
