export const ChartSkeleton = () => (
  <div className="animate-pulse">
    <div className="h-5 w-40 rounded bg-line" />
    <div className="mt-2 h-3.5 w-72 rounded bg-line/70" />
    <div className="mt-6 h-[300px] rounded-xl bg-line/50" />
  </div>
);

export const PanelSkeleton = () => (
  <div className="animate-pulse space-y-6">
    {[0, 1, 2].map((i) => (
      <div key={i}>
        <div className="h-3 w-24 rounded bg-line/70" />
        <div className="mt-2 h-8 w-36 rounded bg-line" />
        <div className="mt-3 h-1.5 w-full rounded-full bg-line/50" />
      </div>
    ))}
  </div>
);

export const RowsSkeleton = () => (
  <div className="animate-pulse space-y-3">
    {[0, 1, 2].map((i) => (
      <div key={i} className="h-10 rounded bg-line/50" />
    ))}
  </div>
);
