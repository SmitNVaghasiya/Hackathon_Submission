import { useState } from "react";
import { ArrowCounterClockwise, Play } from "@phosphor-icons/react";
import type { BudgetOverrides } from "../api";
import { formatMoneyFull } from "../format";

type BudgetSimulatorProps = {
  defaults: Record<string, number>;
  simulating: boolean;
  onSimulate: (overrides: BudgetOverrides) => void;
  onReset: () => void;
};

type SliderState = Record<"30" | "60" | "90", number>;

const HORIZONS: Array<"30" | "60" | "90"> = ["30", "60", "90"];

export const BudgetSimulator = ({
  defaults,
  simulating,
  onSimulate,
  onReset,
}: BudgetSimulatorProps) => {
  const [multipliers, setMultipliers] = useState<SliderState>({ "30": 1, "60": 1, "90": 1 });
  const isDirty = HORIZONS.some((h) => multipliers[h] !== 1);

  const handleSimulate = () => {
    onSimulate({
      budget_30d: multipliers["30"] !== 1 ? defaults["30"] * multipliers["30"] : undefined,
      budget_60d: multipliers["60"] !== 1 ? defaults["60"] * multipliers["60"] : undefined,
      budget_90d: multipliers["90"] !== 1 ? defaults["90"] * multipliers["90"] : undefined,
    });
  };

  const handleReset = () => {
    setMultipliers({ "30": 1, "60": 1, "90": 1 });
    onReset();
  };

  return (
    <div>
      <div className="flex items-baseline justify-between">
        <div>
          <h2 className="text-lg font-semibold tracking-tight">Budget simulator</h2>
          <p className="text-sm text-ink-mute">
            Scale planned media spend per window, then rerun the forecast
          </p>
        </div>
      </div>
      <div className="mt-5 grid grid-cols-1 gap-6 sm:grid-cols-3">
        {HORIZONS.map((h) => {
          const value = multipliers[h];
          const budget = (defaults[h] ?? 0) * value;
          return (
            <div key={h} className="flex flex-col gap-2">
              <div className="flex items-baseline justify-between">
                <label
                  htmlFor={`budget-${h}`}
                  className="text-[11px] font-medium uppercase tracking-wide text-ink-faint"
                >
                  {h}-day budget
                </label>
                <span className="font-mono text-xs text-ink-mute">
                  {(value * 100).toFixed(0)}%
                </span>
              </div>
              <input
                id={`budget-${h}`}
                type="range"
                min={0.25}
                max={3}
                step={0.05}
                value={value}
                aria-label={`Budget multiplier for ${h}-day window`}
                onChange={(e) =>
                  setMultipliers((prev) => ({ ...prev, [h]: Number(e.target.value) }))
                }
                className="h-1.5 w-full cursor-pointer appearance-none rounded-full bg-accent-soft accent-(--color-accent)"
              />
              <p className="font-mono text-sm">{formatMoneyFull(budget)}</p>
            </div>
          );
        })}
      </div>
      <div className="mt-5 flex items-center gap-3">
        <button
          type="button"
          onClick={handleSimulate}
          disabled={simulating || !isDirty}
          aria-label="Run budget simulation"
          className="flex items-center gap-2 rounded-lg bg-accent px-4 py-2 text-sm font-medium text-white transition-transform duration-150 hover:bg-accent/90 active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-40"
        >
          <Play size={14} weight="fill" aria-hidden />
          {simulating ? "Running..." : "Run simulation"}
        </button>
        <button
          type="button"
          onClick={handleReset}
          disabled={simulating}
          aria-label="Reset budgets to planned defaults"
          className="flex items-center gap-2 rounded-lg border border-line px-4 py-2 text-sm text-ink-mute transition-colors duration-150 hover:text-ink active:scale-[0.98]"
        >
          <ArrowCounterClockwise size={14} aria-hidden />
          Reset to plan
        </button>
      </div>
    </div>
  );
};
