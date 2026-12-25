import type { ChatMessage } from "../types";
import { Markdown } from "./Markdown";
import { SourceCard } from "./SourceCard";

export function Message({ message }: { message: ChatMessage }) {
  if (message.role === "user") {
    return (
      <div className="message user">
        <div className="bubble">{message.content}</div>
      </div>
    );
  }

  const cardId = (label: string) => `${message.id}-${label}`;
  const showSource = (label: string) => {
    const card = document.getElementById(cardId(label));
    card?.scrollIntoView({ behavior: "smooth", block: "center" });
    card?.focus({ preventScroll: true });
  };

  const visuals = message.sources?.filter((source) => source.image_url) ?? [];
  const textual = message.sources?.filter((source) => !source.image_url) ?? [];

  return (
    <div className="message assistant">
      <div className={`bubble${message.error ? " error" : ""}`}>
        <Markdown onCite={message.sources ? showSource : undefined}>{message.content}</Markdown>

        {visuals.length > 0 && (
          <section className="sources">
            <h2>
              Figures &amp; tables
              {message.meta && message.meta.images > 0 && (
                <span className="sources-note">
                  {message.meta.images} shown to the model
                </span>
              )}
            </h2>
            <div className="source-grid">
              {visuals.map((source) => (
                <SourceCard key={source.id} id={cardId(source.label)} source={source} />
              ))}
            </div>
          </section>
        )}

        {textual.length > 0 && (
          <section className="sources">
            <h2>Passages</h2>
            <div className="source-grid">
              {textual.map((source) => (
                <SourceCard key={source.id} id={cardId(source.label)} source={source} />
              ))}
            </div>
          </section>
        )}

        {message.meta && (
          <div className="meta">Answered in {message.meta.seconds.toFixed(1)}s</div>
        )}
      </div>
    </div>
  );
}
