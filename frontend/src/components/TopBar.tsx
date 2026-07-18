import type { Overview } from "../api";
import { CrosshairSimple } from "@phosphor-icons/react";

type TopBarProps = { overview: Overview | null };

export const TopBar = ({ overview }: TopBarProps) => (
  <header className="border-b border-line bg-surface">
    <div className="mx-auto flex max-w-[1400px] items-center justify-between px-4 py-4 md:px-8">
      <div className="flex items-center gap-3">
        <CrosshairSimple size={22} weight="bold" className="text-accent" aria-hidden />
        <div>
          <p className="text-sm font-semibold tracking-tight">Kestrel</p>
          <p className="text-xs text-ink-mute">Revenue forecast desk</p>
        </div>
      </div>
      <div className="flex items-center gap-6 text-right">
        {overview && (
          <>
            <div className="hidden sm:block">
              <p className="text-[11px] uppercase tracking-wide text-ink-faint">Forecast origin</p>
              <p className="font-mono text-sm">{overview.origin_week}</p>
            </div>
            <div className="hidden md:block">
              <p className="text-[11px] uppercase tracking-wide text-ink-faint">Trained through</p>
              <p className="font-mono text-sm">{overview.trained_through}</p>
            </div>
            <div className="rounded-full bg-accent-soft px-3 py-1.5">
              <p className="font-mono text-sm font-medium text-accent">
                {overview.accuracy.overall.toFixed(1)}% held-out accuracy
              </p>
            </div>
          </>
        )}
      </div>
    </div>
  </header>
);
