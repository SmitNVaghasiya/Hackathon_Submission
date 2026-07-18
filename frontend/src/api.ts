export type ChannelStatus = {
  channel: string;
  weeks: number;
  first_week: string | null;
  last_week: string | null;
  total_revenue: number;
  total_spend: number;
};

export type Overview = {
  origin_week: string;
  trained_through: string;
  avg_conversion_value: number;
  channels: ChannelStatus[];
  accuracy: { "30": number; "60": number; "90": number; overall: number };
};

export type HistoryPoint = {
  week_start: string;
  google: number;
  bing: number;
  meta: number;
  revenue: number;
  spend: number;
  roas: number | null;
};

export type ForecastRecord = {
  horizon_days: number;
  level: string;
  budget_spend: number;
  revenue_p10: number;
  revenue_p50: number;
  revenue_p90: number;
  roas_p10: number | null;
  roas_p50: number | null;
  roas_p90: number | null;
};

export type WeeklyPathPoint = {
  week_start: string;
  p10: number;
  p50: number;
  p90: number;
};

export type Forecast = {
  origin_week: string;
  default_budgets: Record<string, number>;
  records: ForecastRecord[];
  weekly_path: WeeklyPathPoint[];
};

export type Insight = { kind: string; title: string; detail: string };

export type Insights = {
  generated_from: string;
  items: Insight[];
  narrative: string | null;
  llm_available: boolean;
};

export type ValidationCheck = { check: string; level: "pass" | "warning" | "fail"; detail: string };

export type Validation = { checks: ValidationCheck[]; fails: number; warnings: number };

export type BudgetOverrides = {
  budget_30d?: number;
  budget_60d?: number;
  budget_90d?: number;
};

const request = async <T>(path: string, init?: RequestInit): Promise<T> => {
  const response = await fetch(path, init);
  if (!response.ok) {
    throw new Error(`${path} responded ${response.status}`);
  }
  return response.json() as Promise<T>;
};

export const fetchOverview = () => request<Overview>("/api/overview");

export const fetchHistory = (weeks = 52) =>
  request<HistoryPoint[]>(`/api/history?weeks=${weeks}`);

export const fetchForecast = (overrides: BudgetOverrides = {}) =>
  request<Forecast>("/api/forecast", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(overrides),
  });

export const fetchInsights = (llm = false) =>
  request<Insights>(`/api/insights?llm=${llm}`);

export const fetchValidation = () => request<Validation>("/api/validation");
