import { CheckCircle, WarningCircle, XCircle } from "@phosphor-icons/react";
import type { Overview, Validation } from "../api";
import { formatMoney } from "../format";

type DataStatusProps = { overview: Overview; validation: Validation | null };

const CHANNEL_LABELS: Record<string, string> = {
  google: "Google Ads",
  bing: "Microsoft Ads",
  meta: "Meta Ads",
};

const LEVEL_ICONS = {
  pass: <CheckCircle size={15} weight="fill" className="text-accent" aria-hidden />,
  warning: <WarningCircle size={15} weight="fill" className="text-clay" aria-hidden />,
  fail: <XCircle size={15} weight="fill" className="text-clay" aria-hidden />,
};

export const DataStatus = ({ overview, validation }: DataStatusProps) => (
  <div className="grid grid-cols-1 gap-10 lg:grid-cols-[2fr_1fr]">
    <div>
      <h2 className="text-lg font-semibold tracking-tight">Data ingestion</h2>
      <p className="text-sm text-ink-mute">
        Channel files read from data/. Attribution treated as source of truth; Meta revenue derived
        at ${overview.avg_conversion_value.toFixed(2)} per conversion.
      </p>
      <div className="mt-4 divide-y divide-line border-t border-line">
        {overview.channels.map((ch) => (
          <div
            key={ch.channel}
            className="grid grid-cols-2 gap-2 py-3 sm:grid-cols-[1.2fr_1fr_1.4fr_1fr_1fr]"
          >
            <span className="text-sm font-medium">{CHANNEL_LABELS[ch.channel] ?? ch.channel}</span>
            <span className="text-right font-mono text-sm sm:text-left">
              {ch.weeks} <span className="text-ink-faint">wks</span>
            </span>
            <span className="hidden font-mono text-xs text-ink-mute sm:block">
              {ch.first_week} to {ch.last_week}
            </span>
            <span className="text-right font-mono text-sm">
              {formatMoney(ch.total_revenue)} <span className="text-ink-faint">rev</span>
            </span>
            <span className="text-right font-mono text-sm text-ink-mute">
              {formatMoney(ch.total_spend)} <span className="text-ink-faint">spend</span>
            </span>
          </div>
        ))}
      </div>
    </div>
    <div className="lg:border-l lg:border-line lg:pl-8">
      <h2 className="text-lg font-semibold tracking-tight">Campaign consistency</h2>
      {validation ? (
        <>
          <p className="text-sm text-ink-mute">
            {validation.checks.length} checks, {validation.fails} failed, {validation.warnings}{" "}
            warning{validation.warnings === 1 ? "" : "s"}
          </p>
          <ul className="mt-4 max-h-64 space-y-2 overflow-y-auto pr-2">
            {validation.checks
              .filter((c) => c.level !== "pass")
              .concat(validation.checks.filter((c) => c.level === "pass"))
              .map((c) => (
                <li key={c.check} className="flex items-start gap-2">
                  <span className="mt-0.5 shrink-0">{LEVEL_ICONS[c.level]}</span>
                  <span className="text-xs leading-snug">
                    <span className="font-medium">{c.check}</span>
                    <span className="text-ink-mute"> - {c.detail}</span>
                  </span>
                </li>
              ))}
          </ul>
        </>
      ) : (
        <p className="text-sm text-ink-mute">Validation unavailable.</p>
      )}
    </div>
  </div>
);
