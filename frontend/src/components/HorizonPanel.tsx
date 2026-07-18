import { motion } from "framer-motion";
import type { ForecastRecord } from "../api";
import { formatMoney, formatRoas } from "../format";

type HorizonPanelProps = { records: ForecastRecord[] };

const container = {
  hidden: {},
  show: { transition: { staggerChildren: 0.09 } },
};

const item = {
  hidden: { opacity: 0, y: 10 },
  show: {
    opacity: 1,
    y: 0,
    transition: { type: "spring" as const, stiffness: 100, damping: 20 },
  },
};

export const HorizonPanel = ({ records }: HorizonPanelProps) => {
  const totals = records
    .filter((r) => r.level === "total")
    .sort((a, b) => a.horizon_days - b.horizon_days);

  return (
    <motion.div
      variants={container}
      initial="hidden"
      animate="show"
      className="divide-y divide-line"
    >
      {totals.map((r) => {
        const span = r.revenue_p90 - r.revenue_p10;
        const p50Position = span > 0 ? ((r.revenue_p50 - r.revenue_p10) / span) * 100 : 50;
        return (
          <motion.div key={r.horizon_days} variants={item} className="py-5 first:pt-0 last:pb-0">
            <div className="flex items-baseline justify-between">
              <p className="text-[11px] font-medium uppercase tracking-wide text-ink-faint">
                Next {r.horizon_days} days
              </p>
              <p className="font-mono text-xs text-ink-mute">
                budget {formatMoney(r.budget_spend)}
              </p>
            </div>
            <div className="mt-1 flex items-baseline gap-3">
              <p className="font-mono text-3xl font-semibold tracking-tight">
                {formatMoney(r.revenue_p50)}
              </p>
              <p className="font-mono text-sm text-accent">{formatRoas(r.roas_p50)} ROAS</p>
            </div>
            <div className="mt-3">
              <div className="relative h-1.5 rounded-full bg-accent-soft">
                <div className="absolute inset-y-0 left-0 right-0 rounded-full" aria-hidden />
                <div
                  className="absolute top-1/2 h-3 w-[2px] -translate-y-1/2 rounded bg-accent"
                  style={{ left: `${p50Position}%` }}
                  aria-hidden
                />
              </div>
              <div className="mt-1.5 flex justify-between font-mono text-[11px] text-ink-mute">
                <span>P10 {formatMoney(r.revenue_p10)}</span>
                <span>P90 {formatMoney(r.revenue_p90)}</span>
              </div>
            </div>
          </motion.div>
        );
      })}
    </motion.div>
  );
};
