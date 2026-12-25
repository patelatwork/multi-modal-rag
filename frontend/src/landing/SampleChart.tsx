const BARS = [
  { label: "MLR", value: 0.8 },
  { label: "LSTM", value: 0.75 },
  { label: "GRU", value: 0.82 },
  { label: "SA-GNN", value: 0.86 },
];

/** The chart from the sample report, redrawn so it stays sharp at any size. */
export function SampleChart() {
  return (
    <svg
      className="sample-chart"
      viewBox="0 0 400 196"
      role="img"
      aria-label="R2 score by model: MLR 0.80, LSTM 0.75, GRU 0.82, SA-GNN 0.86"
    >
      <text x="200" y="15" textAnchor="middle" fontSize="13">
        R2 score by model
      </text>
      {BARS.map(({ label, value }, index) => {
        const x = 48 + index * 82;
        const height = value * 160;
        return (
          <g key={label} textAnchor="middle" fontSize="12">
            <rect x={x} y={176 - height} width="54" height={height} fill="#3f7fcc" />
            <text x={x + 27} y={171 - height}>
              {value.toFixed(2)}
            </text>
            <text x={x + 27} y="191">
              {label}
            </text>
          </g>
        );
      })}
      <path d="M24 24v152h352" fill="none" stroke="currentColor" strokeWidth="1.5" />
    </svg>
  );
}
