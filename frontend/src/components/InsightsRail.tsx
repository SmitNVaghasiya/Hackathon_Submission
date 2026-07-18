import { useState } from "react";
import { motion } from "framer-motion";
import {
  ChartLineUp,
  ChartPieSlice,
  Lightning,
  Snowflake,
  Sparkle,
  Warning,
} from "@phosphor-icons/react";
import { fetchInsights, type Insights } from "../api";

type InsightsRailProps = { insights: Insights | null };

const ICONS: Record<string, React.ReactNode> = {
  trend: <ChartLineUp size={16} weight="bold" aria-hidden />,
  mix: <ChartPieSlice size={16} weight="bold" aria-hidden />,
  roas: <Lightning size={16} weight="bold" aria-hidden />,
  anomaly: <Warning size={16} weight="bold" aria-hidden />,
  season: <Snowflake size={16} weight="bold" aria-hidden />,
};

export const InsightsRail = ({ insights: initial }: InsightsRailProps) => {
  const [insights, setInsights] = useState<Insights | null>(initial);
  const [generating, setGenerating] = useState(false);

  const current = insights ?? initial;
  if (!current) return null;

  const handleGenerate = async () => {
    setGenerating(true);
    try {
      setInsights(await fetchInsights(true));
    } catch {
      setInsights({
        ...current,
        generated_from: "request failed - is the backend still running?",
      });
    } finally {
      setGenerating(false);
    }
  };

  return (
    <div>
      <div className="flex items-start justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold tracking-tight">Operational read</h2>
          <p className="text-sm text-ink-mute">{current.generated_from}</p>
        </div>
        <button
          type="button"
          onClick={() => void handleGenerate()}
          disabled={generating}
          aria-label="Generate AI causal analysis"
          className="flex shrink-0 items-center gap-1.5 rounded-lg bg-accent px-3.5 py-2 text-xs font-semibold text-white transition-all duration-150 hover:bg-accent/90 active:scale-[0.98] disabled:opacity-60"
        >
          <Sparkle size={14} weight="fill" aria-hidden />
          {generating ? "Analyzing..." : "Generate AI analysis"}
        </button>
      </div>

      {!current.narrative && !generating && (
        <p className="mt-3 rounded-lg bg-accent-soft px-3 py-2 text-xs leading-relaxed text-ink-mute">
          Click Generate AI analysis for an LLM-written causal read of the forecast: drivers,
          anomaly interpretation, risks, and a budget recommendation.
        </p>
      )}

      {generating && (
        <div className="mt-3 animate-pulse space-y-2" aria-hidden>
          <div className="h-3 w-full rounded bg-line" />
          <div className="h-3 w-5/6 rounded bg-line" />
          <div className="h-3 w-4/6 rounded bg-line/70" />
        </div>
      )}

      {current.narrative && (
        <motion.div
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ type: "spring", stiffness: 100, damping: 20 }}
          className="mt-4 border-l-2 border-accent pl-3"
        >
          <p className="whitespace-pre-line text-sm leading-relaxed text-ink">{current.narrative}</p>
        </motion.div>
      )}

      <motion.ul
        initial="hidden"
        animate="show"
        variants={{ hidden: {}, show: { transition: { staggerChildren: 0.08 } } }}
        className="mt-4 space-y-4"
      >
        {current.items.map((item) => (
          <motion.li
            key={item.title}
            variants={{
              hidden: { opacity: 0, x: -8 },
              show: {
                opacity: 1,
                x: 0,
                transition: { type: "spring", stiffness: 100, damping: 20 },
              },
            }}
            className="flex gap-3"
          >
            <span
              className={`mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg ${
                item.kind === "anomaly"
                  ? "bg-clay/10 text-clay"
                  : "bg-accent-soft text-accent"
              }`}
            >
              {ICONS[item.kind] ?? ICONS.trend}
            </span>
            <div>
              <p className="text-sm font-medium leading-snug">{item.title}</p>
              <p className="mt-0.5 text-xs leading-relaxed text-ink-mute">{item.detail}</p>
            </div>
          </motion.li>
        ))}
      </motion.ul>
    </div>
  );
};
