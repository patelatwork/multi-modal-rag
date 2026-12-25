import { useState } from "react";
import { SampleChart } from "./SampleChart";

type Region = "figure" | "table" | "text";

// Content comes from the synthetic report in tests/fixtures/sample_pdf.py. The
// answers are written by hand to match it, and are labelled as an example.
const EXAMPLES: Record<Region, { question: string; answer: string; source: string }> = {
  figure: {
    question: "Which model scores highest in the chart?",
    answer: "SA-GNN, with an R² of 0.86. LSTM is lowest at 0.75.",
    source: "Figure 1",
  },
  table: {
    question: "How far ahead of GRU is SA-GNN on RMSE?",
    answer: "4.54 lower: 29.33 against 33.87 for GRU.",
    source: "Table 1",
  },
  text: {
    question: "What does the architecture combine?",
    answer: "A spatial attention module with a temporal encoder.",
    source: "Passage",
  },
};

const ROWS = [
  ["MLR", "35.57", "21.62", "0.80"],
  ["LSTM", "39.66", "26.41", "0.75"],
  ["GRU", "33.87", "22.14", "0.82"],
  ["SA-GNN", "29.33", "16.20", "0.86"],
];

export function HeroDemo() {
  const [active, setActive] = useState<Region>("figure");
  const example = EXAMPLES[active];

  const region = (kind: Region) => ({
    type: "button" as const,
    className: `region region-${kind}`,
    "aria-pressed": active === kind,
    onClick: () => setActive(kind),
  });

  return (
    <div className="demo">
      <div className="sheet">
        <p className="sheet-title">Multimodal Retrieval Benchmarks</p>

        <button {...region("figure")}>
          <span className="tag">Figure</span>
          <SampleChart />
          <span className="sheet-caption">
            Fig. 1. R2 score achieved by each baseline model on the held-out split.
          </span>
        </button>

        <button {...region("text")}>
          <span className="tag">Text</span>
          <span className="sheet-text">
            The proposed architecture couples a spatial attention module with a temporal
            encoder so that station level readings inform one another across the monitoring
            network.
          </span>
        </button>

        <button {...region("table")}>
          <span className="tag">Table</span>
          <span className="sheet-caption">
            Table 1. Forecast error comparison across candidate architectures.
          </span>
          <span className="sheet-table">
            {["Model", "RMSE", "MAE", "R2"].map((cell) => (
              <b key={cell}>{cell}</b>
            ))}
            {ROWS.flat().map((cell, index) => (
              <span key={index}>{cell}</span>
            ))}
          </span>
        </button>
      </div>

      <div className="demo-answer" aria-live="polite">
        <p className="demo-question">{example.question}</p>
        <p>
          {example.answer} <mark>{example.source}</mark>
        </p>
        <p className="demo-note">Example from a sample report. Pick a region of the page.</p>
      </div>
    </div>
  );
}
