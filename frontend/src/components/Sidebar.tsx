import type { DocumentSummary, Health, Job } from "../types";
import { Logo } from "./Logo";

interface Props {
  /** Only matters on narrow screens, where the sidebar is a drawer. */
  open: boolean;
  health: Health | null;
  offline: boolean;
  documents: DocumentSummary[];
  selected: string[];
  job: Job | null;
  onClose: () => void;
  onToggle: (id: string) => void;
  onPickFile: () => void;
  onDelete: (id: string) => void;
}

export function Sidebar({
  open,
  health,
  offline,
  documents,
  selected,
  job,
  onClose,
  onToggle,
  onPickFile,
  onDelete,
}: Props) {
  const busy = job?.status === "pending" || job?.status === "running";

  return (
    <>
      {open && <div className="scrim" onClick={onClose} />}
      <aside
        className={`sidebar${open ? " open" : ""}`}
        aria-label="Documents"
        onKeyDown={(event) => {
          if (event.key === "Escape") onClose();
        }}
      >
        <div className="sidebar-head">
          <a href="#/" aria-label="Multimodal RAG, home">
            <Logo />
          </a>
          <button className="quiet-button sidebar-close" onClick={onClose}>
            Close
          </button>
        </div>

        <button className="button upload" disabled={busy} onClick={onPickFile}>
          {busy ? "Reading PDF…" : "Upload PDF"}
        </button>

        {job && busy && (
          <div className="job" role="status">
            <div className="job-name">{job.filename}</div>
            <div className="progress">
              <div
                className="progress-bar"
                style={{ width: job.total ? `${(100 * job.processed) / job.total}%` : "8%" }}
              />
            </div>
            <div className="job-detail">
              {job.total
                ? `Summarising ${job.processed} of ${job.total}`
                : "Finding figures and tables"}
            </div>
          </div>
        )}
        {job?.status === "failed" && (
          <div className="job-error" role="alert">
            {job.error}
          </div>
        )}

        <div className="doc-list">
          <h2>Documents</h2>
          <p className="doc-hint">
            {documents.length === 0
              ? "PDFs you upload appear here."
              : selected.length === 0
                ? "Select documents to limit your question to them."
                : `Asking ${selected.length} of ${documents.length}.`}
          </p>

          {documents.map((doc) => {
            const isSelected = selected.includes(doc.document_id);
            return (
              <div key={doc.document_id} className={`doc${isSelected ? " selected" : ""}`}>
                <button
                  className="doc-main"
                  aria-pressed={isSelected}
                  onClick={() => onToggle(doc.document_id)}
                >
                  <span className="doc-name" title={doc.filename}>
                    {doc.filename}
                  </span>
                  <span className="doc-meta">
                    {doc.pages} pages, {doc.element_count} elements
                  </span>
                </button>
                <button
                  className="doc-delete"
                  aria-label={`Remove ${doc.filename}`}
                  title="Remove from index"
                  onClick={() => onDelete(doc.document_id)}
                >
                  ×
                </button>
              </div>
            );
          })}
        </div>

        {(health || offline) && (
          <div className="health">
            <span className={`dot ${offline ? "degraded" : health?.status}`} />
            <span>{offline ? "API offline" : health?.chat_model}</span>
            {!offline && health?.detail && <span className="health-warn">{health.detail}</span>}
          </div>
        )}
      </aside>
    </>
  );
}
