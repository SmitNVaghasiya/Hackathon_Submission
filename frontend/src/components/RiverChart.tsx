import { useMemo } from "react";
import {
  Area,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { Forecast, HistoryPoint } from "../api";
import { formatMoney, formatWeek } from "../format";

type RiverChartProps = {
  history: HistoryPoint[];
  forecast: Forecast | null;
};

type RiverPoint = {
  week: string;
  actual: number | null;
  p50: number | null;
  band: [number, number] | null;
};

const HISTORY_WEEKS = 20;

export const RiverChart = ({ history, forecast }: RiverChartProps) => {
  const points = useMemo<RiverPoint[]>(() => {
    const past: RiverPoint[] = history.slice(-HISTORY_WEEKS).map((h) => ({
      week: h.week_start,
      actual: h.revenue,
      p50: null,
      band: null,
    }));
    if (!forecast) return past;
    const last = past[past.length - 1];
    if (last) {
      last.p50 = last.actual;
      last.band = [last.actual ?? 0, last.actual ?? 0];
    }
    const future: RiverPoint[] = forecast.weekly_path.map((p) => ({
      week: p.week_start,
      actual: null,
      p50: p.p50,
      band: [p.p10, p.p90],
    }));
    return [...past, ...future];
  }, [history, forecast]);

  const originWeek = forecast?.origin_week;

  return (
    <div>
      <div className="flex items-baseline justify-between">
        <div>
          <h2 className="text-lg font-semibold tracking-tight">Revenue river</h2>
          <p className="text-sm text-ink-mute">
            Trailing 20 weeks of actuals flowing into the P10-P90 forecast band
          </p>
        </div>
        <div className="hidden items-center gap-4 text-xs text-ink-mute sm:flex">
          <span className="flex items-center gap-1.5">
            <span className="h-0.5 w-5 bg-ink" aria-hidden /> actuals
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-0.5 w-5 bg-accent" aria-hidden /> P50 pace
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-5 rounded-sm bg-accent/15" aria-hidden /> P10-P90
          </span>
        </div>
      </div>
      <div className="mt-4 h-[320px]">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={points} margin={{ top: 8, right: 8, bottom: 0, left: 8 }}>
            <XAxis
              dataKey="week"
              tickFormatter={formatWeek}
              tick={{ fontSize: 11, fill: "#8b968f", fontFamily: "Geist Mono" }}
              tickLine={false}
              axisLine={{ stroke: "#dde1db" }}
              minTickGap={48}
            />
            <YAxis
              tickFormatter={(v: number) => formatMoney(v)}
              tick={{ fontSize: 11, fill: "#8b968f", fontFamily: "Geist Mono" }}
              tickLine={false}
              axisLine={false}
              width={56}
            />
            <Tooltip
              formatter={(value, name) => {
                if (name === "band" && Array.isArray(value)) {
                  return [
                    `${formatMoney(value[0] as number)} - ${formatMoney(value[1] as number)}`,
                    "P10-P90",
                  ];
                }
                return [formatMoney(Number(value)), name === "actual" ? "Actual" : "P50"];
              }}
              labelFormatter={(label) =>
                `Week of ${formatWeek(String(label))}${String(label) === originWeek ? " (origin)" : ""}`
              }
              contentStyle={{
                border: "1px solid #dde1db",
                borderRadius: 8,
                fontSize: 12,
                fontFamily: "Geist Mono",
                background: "#fbfcfa",
              }}
            />
            <Area
              dataKey="band"
              stroke="none"
              fill="#0f7b5f"
              fillOpacity={0.13}
              isAnimationActive
              animationDuration={700}
            />
            <Line
              dataKey="actual"
              stroke="#1a2420"
              strokeWidth={1.6}
              dot={false}
              isAnimationActive
              animationDuration={700}
            />
            <Line
              dataKey="p50"
              stroke="#0f7b5f"
              strokeWidth={1.8}
              strokeDasharray="5 3"
              dot={false}
              isAnimationActive
              animationDuration={700}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
};
