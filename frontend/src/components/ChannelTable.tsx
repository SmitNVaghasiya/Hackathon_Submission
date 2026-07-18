import type { ForecastRecord } from "../api";
import { formatMoney, formatRoas } from "../format";

type ChannelTableProps = {
  records: ForecastRecord[];
  horizon: number;
  onHorizonChange: (h: number) => void;
};

const CHANNEL_LABELS: Record<string, string> = {
  google: "Google Ads",
  bing: "Microsoft Ads",
  meta: "Meta Ads",
};

export const ChannelTable = ({ records, horizon, onHorizonChange }: ChannelTableProps) => {
  const rows = records.filter((r) => r.horizon_days === horizon && r.level !== "total");
  const total = records.find((r) => r.horizon_days === horizon && r.level === "total");
  const totalP50 = total?.revenue_p50 ?? 0;

  return (
    <div>
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-lg font-semibold tracking-tight">Channel contribution</h2>
          <p className="text-sm text-ink-mute">Forecast revenue and ROAS ranges per channel</p>
        </div>
        <div className="flex rounded-lg border border-line p-0.5" role="tablist" aria-label="Forecast horizon">
          {[30, 60, 90].map((h) => (
            <button
              key={h}
              type="button"
              role="tab"
              aria-selected={horizon === h}
              onClick={() => onHorizonChange(h)}
              className={`rounded-md px-3 py-1 font-mono text-xs transition-colors duration-150 ${
                horizon === h ? "bg-ink text-white" : "text-ink-mute hover:text-ink"
              }`}
            >
              {h}d
            </button>
          ))}
        </div>
      </div>
      <div className="mt-4 divide-y divide-line overflow-x-auto [&>div]:min-w-[560px]">
        <div className="grid grid-cols-[1.4fr_1fr_1fr_1fr_1.2fr] gap-2 pb-2 text-[11px] font-medium uppercase tracking-wide text-ink-faint">
          <span>Channel</span>
          <span className="text-right">Budget</span>
          <span className="text-right">Revenue P50</span>
          <span className="text-right">ROAS P10-P90</span>
          <span className="text-right">Share of forecast</span>
        </div>
        {rows.map((r) => {
          const share = totalP50 > 0 ? (r.revenue_p50 / totalP50) * 100 : 0;
          return (
            <div
              key={r.level}
              className="grid grid-cols-[1.4fr_1fr_1fr_1fr_1.2fr] items-center gap-2 py-3"
            >
              <span className="text-sm font-medium">{CHANNEL_LABELS[r.level] ?? r.level}</span>
              <span className="text-right font-mono text-sm text-ink-mute">
                {formatMoney(r.budget_spend)}
              </span>
              <span className="text-right font-mono text-sm">{formatMoney(r.revenue_p50)}</span>
              <span className="text-right font-mono text-sm text-ink-mute">
                {formatRoas(r.roas_p10)} - {formatRoas(r.roas_p90)}
              </span>
              <span className="flex items-center justify-end gap-2">
                <span className="h-1.5 w-24 overflow-hidden rounded-full bg-accent-soft">
                  <span
                    className="block h-full rounded-full bg-accent transition-all duration-500"
                    style={{ width: `${Math.min(share, 100)}%` }}
                    aria-hidden
                  />
                </span>
                <span className="w-12 text-right font-mono text-xs text-ink-mute">
                  {share.toFixed(1)}%
                </span>
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
};
