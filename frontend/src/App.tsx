import { useCallback, useEffect, useState } from "react";
import { WarningCircle } from "@phosphor-icons/react";
import {
  fetchForecast,
  fetchHistory,
  fetchInsights,
  fetchOverview,
  fetchValidation,
  type BudgetOverrides,
  type Forecast,
  type HistoryPoint,
  type Insights,
  type Overview,
  type Validation,
} from "./api";
import { TopBar } from "./components/TopBar";
import { RiverChart } from "./components/RiverChart";
import { HorizonPanel } from "./components/HorizonPanel";
import { BudgetSimulator } from "./components/BudgetSimulator";
import { ChannelTable } from "./components/ChannelTable";
import { InsightsRail } from "./components/InsightsRail";
import { DataStatus } from "./components/DataStatus";
import { ChartSkeleton, PanelSkeleton, RowsSkeleton } from "./components/Skeletons";

type LoadState = "loading" | "ready" | "error";

const App = () => {
  const [state, setState] = useState<LoadState>("loading");
  const [overview, setOverview] = useState<Overview | null>(null);
  const [history, setHistory] = useState<HistoryPoint[]>([]);
  const [forecast, setForecast] = useState<Forecast | null>(null);
  const [insights, setInsights] = useState<Insights | null>(null);
  const [validation, setValidation] = useState<Validation | null>(null);
  const [simulating, setSimulating] = useState(false);
  const [simulationError, setSimulationError] = useState<string | null>(null);
  const [horizon, setHorizon] = useState(30);

  const loadAll = useCallback(async () => {
    setState("loading");
    try {
      const [ov, hist, fc, ins, val] = await Promise.all([
        fetchOverview(),
        fetchHistory(52),
        fetchForecast(),
        fetchInsights(),
        fetchValidation(),
      ]);
      setOverview(ov);
      setHistory(hist);
      setForecast(fc);
      setInsights(ins);
      setValidation(val);
      setState("ready");
    } catch {
      setState("error");
    }
  }, []);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  const handleSimulate = useCallback(async (overrides: BudgetOverrides) => {
    setSimulating(true);
    setSimulationError(null);
    try {
      setForecast(await fetchForecast(overrides));
    } catch {
      setSimulationError("Simulation failed. Check that the API is running and budgets are positive.");
    } finally {
      setSimulating(false);
    }
  }, []);

  const handleReset = useCallback(() => {
    void handleSimulate({});
  }, [handleSimulate]);

  if (state === "error") {
    return (
      <div className="flex min-h-[100dvh] flex-col">
        <TopBar overview={null} />
        <div className="mx-auto flex max-w-[1400px] flex-1 flex-col items-center justify-center gap-3 px-4 text-center">
          <WarningCircle size={32} className="text-clay" aria-hidden />
          <p className="text-lg font-semibold">The forecasting API is not reachable</p>
          <p className="max-w-md text-sm text-ink-mute">
            Start the backend from the repo root with
            <code className="mx-1 rounded bg-line/60 px-1.5 py-0.5 font-mono text-xs">
              uvicorn backend.api:app --port 8000
            </code>
            and try again.
          </p>
          <button
            type="button"
            onClick={() => void loadAll()}
            className="mt-2 rounded-lg bg-ink px-4 py-2 text-sm font-medium text-white transition-transform active:scale-[0.98]"
          >
            Retry
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-[100dvh]">
      <TopBar overview={overview} />
      <main className="mx-auto max-w-[1400px] px-4 py-8 md:px-8">
        <section className="grid grid-cols-1 gap-10 lg:grid-cols-[2fr_1fr]">
          <div>{state === "loading" ? <ChartSkeleton /> : <RiverChart history={history} forecast={forecast} />}</div>
          <div className="lg:border-l lg:border-line lg:pl-8">
            {state === "loading" || !forecast ? (
              <PanelSkeleton />
            ) : (
              <HorizonPanel records={forecast.records} />
            )}
          </div>
        </section>

        <section className="mt-12 border-t border-line pt-8">
          {state === "loading" || !forecast ? (
            <RowsSkeleton />
          ) : (
            <>
              <BudgetSimulator
                defaults={forecast.default_budgets}
                simulating={simulating}
                onSimulate={(o) => void handleSimulate(o)}
                onReset={handleReset}
              />
              {simulationError && (
                <p className="mt-3 flex items-center gap-2 text-sm text-clay">
                  <WarningCircle size={16} aria-hidden />
                  {simulationError}
                </p>
              )}
            </>
          )}
        </section>

        <section className="mt-12 grid grid-cols-1 gap-10 border-t border-line pt-8 lg:grid-cols-[2fr_1fr]">
          <div>
            {state === "loading" || !forecast ? (
              <RowsSkeleton />
            ) : (
              <ChannelTable
                records={forecast.records}
                horizon={horizon}
                onHorizonChange={setHorizon}
              />
            )}
          </div>
          <div className="lg:border-l lg:border-line lg:pl-8">
            <InsightsRail insights={insights} />
          </div>
        </section>

        <section className="mt-12 border-t border-line pt-8 pb-4">
          {overview && <DataStatus overview={overview} validation={validation} />}
        </section>
      </main>
    </div>
  );
};

export default App;
