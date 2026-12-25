import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import "katex/dist/katex.min.css";

const CITE_PREFIX = "#cite-";

/** Turn [S1] and [S1, S2] into links the renderer can recognise. */
function linkCitations(text: string): string {
  return text.replace(/\[(S\d+(?:\s*,\s*S\d+)*)\](?!\()/g, (_match, labels: string) =>
    labels
      .split(",")
      .map((label) => `[${label.trim()}](${CITE_PREFIX}${label.trim()})`)
      .join(" "),
  );
}

/**
 * Answers routinely contain Markdown tables (the system prompt asks for them
 * when comparing values), so GFM support is required rather than cosmetic.
 * Math is rendered too, because scientific PDFs carry units and symbols like
 * $\mu g/m^3$ straight through into the answer.
 *
 * Tables are wrapped so a wide one scrolls inside the bubble instead of
 * stretching the whole page.
 *
 * With `onCite`, citations such as [S1] become buttons that lead to the source.
 */
export function Markdown({
  children,
  onCite,
}: {
  children: string;
  onCite?: (label: string) => void;
}) {
  return (
    <div className="markdown">
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[[rehypeKatex, { throwOnError: false, strict: false }]]}
        components={{
          table: ({ node: _node, ...props }) => (
            <div className="table-scroll">
              <table {...props} />
            </div>
          ),
          a: ({ node: _node, ...props }) => {
            const label = props.href?.startsWith(CITE_PREFIX)
              ? props.href.slice(CITE_PREFIX.length)
              : null;
            if (label && onCite) {
              return (
                <button
                  type="button"
                  className="cite"
                  aria-label={`Go to source ${label}`}
                  onClick={() => onCite(label)}
                >
                  {label}
                </button>
              );
            }
            return <a {...props} target="_blank" rel="noreferrer noopener" />;
          },
        }}
      >
        {onCite ? linkCitations(children) : children}
      </ReactMarkdown>
    </div>
  );
}
