import { Logo } from "../components/Logo";
import { HeroDemo } from "./HeroDemo";
import { SampleChart } from "./SampleChart";
import "./landing.css";

const REPO = "https://github.com/patelatwork/multi-modal-rag";

const STEPS = [
  {
    name: "Extract",
    detail: "Text is chunked. Every figure and table is cropped from the page as an image.",
  },
  {
    name: "Summarise",
    detail: "A vision model describes each figure and transcribes each table to Markdown.",
  },
  {
    name: "Index",
    detail: "Summaries are embedded for search. The full elements are stored beside them.",
  },
  {
    name: "Retrieve",
    detail: "Search blends meaning with exact wording, then returns the original element.",
  },
  {
    name: "Answer",
    detail: "The crops go back to the vision model, which answers and cites its sources.",
  },
];

export function Landing() {
  return (
    <div className="landing">
      <header className="hero">
        <nav className="nav" aria-label="Main">
          <a href="#/" aria-label="Multimodal RAG, home">
            <Logo />
          </a>
          <div className="nav-links">
            <a href="#how-it-works">How it works</a>
            <a href="#run-it">Run it</a>
            <a href={REPO} target="_blank" rel="noreferrer noopener">
              GitHub
            </a>
          </div>
          <a className="button" href="#/app">
            Open workspace
          </a>
        </nav>

        <div className="hero-body">
          <div className="hero-copy">
            <h1>Ask your PDFs about the charts, too</h1>
            <p>
              Upload a paper or report and ask a question. A vision model reads the figures
              and tables along with the text, and every answer shows the crops it came from.
            </p>
            <div className="actions">
              <a className="button button-large" href="#/app">
                Upload a PDF
              </a>
              <a className="text-link" href="#how-it-works">
                See how it works
              </a>
            </div>
          </div>
          <HeroDemo />
        </div>
      </header>

      <main>
        <section className="band">
          <h2>Text extraction leaves the chart behind</h2>
          <div className="compare">
            <figure>
              <div className="compare-stage compare-text">
                <p>
                  Fig. 1. R2 score achieved by each baseline model on the held-out split.
                </p>
              </div>
              <figcaption>
                <strong>A text-only pipeline</strong> indexes the caption. The scores are
                pixels, so they never reach the model.
              </figcaption>
            </figure>
            <figure>
              <div className="compare-stage compare-chart">
                <SampleChart />
              </div>
              <figcaption>
                <strong>This pipeline</strong> keeps the rendered chart, describes it for
                search and hands it to the model when you ask.
              </figcaption>
            </figure>
          </div>
        </section>

        <section className="band band-ink" id="how-it-works">
          <h2>From page to cited answer</h2>
          <ol className="steps">
            {STEPS.map((step) => (
              <li key={step.name}>
                <h3>{step.name}</h3>
                <p>{step.detail}</p>
              </li>
            ))}
          </ol>
        </section>

        <section className="band split">
          <div>
            <h2>Ask for Figure&nbsp;13, get Figure&nbsp;13</h2>
            <p>
              To an embedding model, one figure caption looks much like another. On a test
              paper, vector search alone kept missing the figure that was asked for.
            </p>
            <p>
              Results are now re-ranked on exact wording, and any figure or table you name is
              looked up by its caption and moved to the top.
            </p>
          </div>
          <div className="ranking">
            <p className="ranking-query">What does Figure 13 show?</p>
            <div className="ranking-row">
              <span>Vector search alone</span>
              <ul>
                <li>Figure 5</li>
                <li>Figure 7</li>
                <li>Figure 10</li>
              </ul>
            </div>
            <div className="ranking-row">
              <span>With caption lookup</span>
              <ul>
                <li className="hit">Figure 13</li>
              </ul>
            </div>
          </div>
        </section>

        <section className="band band-blue split" id="run-it">
          <div>
            <h2>Run it on your own machine</h2>
            <p>
              You need Python 3.12, Node 18 and a Groq API key. Documents are stored and
              embedded locally by default. Passages and crops are sent to Groq to be
              summarised and answered.
            </p>
            <a className="button button-large button-light" href="#/app">
              Open workspace
            </a>
          </div>
          <pre tabIndex={0} aria-label="Setup commands">
            <code>{`pip install -r requirements.txt
cp .env.example .env   # add GROQ_API_KEY
python run.py serve

cd frontend
npm install
npm run dev`}</code>
          </pre>
        </section>
      </main>

      <footer className="footer">
        <Logo />
        <a href={REPO} target="_blank" rel="noreferrer noopener">
          Source on GitHub
        </a>
      </footer>
    </div>
  );
}
