import { useCallback, useEffect, useRef, useState } from "react";
import { api, waitForJob } from "./api";
import { Message } from "./components/Message";
import { Sidebar } from "./components/Sidebar";
import type { ChatMessage, DocumentSummary, Health, Job } from "./types";

const SUGGESTIONS = [
  "Which model performs best, and by how much?",
  "Summarise what the figures show.",
  "Reproduce the results table.",
];

export default function Workspace() {
  const [health, setHealth] = useState<Health | null>(null);
  const [documents, setDocuments] = useState<DocumentSummary[]>([]);
  const [selected, setSelected] = useState<string[]>([]);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const [job, setJob] = useState<Job | null>(null);

  const [offline, setOffline] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const [dragging, setDragging] = useState(false);

  const transcript = useRef<HTMLDivElement>(null);
  const composer = useRef<HTMLTextAreaElement>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const pickFile = () => fileInput.current?.click();

  const refresh = useCallback(async () => {
    try {
      const [docs, status] = await Promise.all([api.documents(), api.health()]);
      setDocuments(docs);
      setHealth(status);
      setOffline(false);
    } catch {
      // Whatever was already loaded stays on screen, marked as offline.
      setOffline(true);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  useEffect(() => {
    if (messages.length === 0) return;
    // Bring the latest question to the top, so a long answer is read from its
    // start rather than from the end of its sources.
    const questions = transcript.current?.querySelectorAll(".message.user");
    questions?.[questions.length - 1]?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, [messages, asking]);

  const handleUpload = useCallback(
    async (file: File) => {
      try {
        const started = await api.upload(file);
        setJob(started);
        const finished = await waitForJob(started.job_id, setJob);
        setJob(finished);
        if (finished.status === "succeeded") {
          await refresh();
          // Clear the banner once the document shows up in the list.
          setTimeout(() => setJob(null), 1200);
        }
      } catch (error) {
        setJob({
          job_id: "local",
          status: "failed",
          filename: file.name,
          processed: 0,
          total: 0,
          result: null,
          error: error instanceof Error ? error.message : "Upload failed",
        });
      }
    },
    [refresh],
  );

  const handleDelete = useCallback(
    async (id: string) => {
      await api.deleteDocument(id);
      setSelected((current) => current.filter((value) => value !== id));
      await refresh();
    },
    [refresh],
  );

  const submit = useCallback(
    async (text: string) => {
      const trimmed = text.trim();
      if (!trimmed || asking) return;

      const userMessage: ChatMessage = {
        id: `u-${Date.now()}`,
        role: "user",
        content: trimmed,
      };
      setMessages((current) => [...current, userMessage]);
      setQuestion("");
      setAsking(true);

      try {
        const response = await api.ask(trimmed, selected);
        setMessages((current) => [
          ...current,
          {
            id: `a-${Date.now()}`,
            role: "assistant",
            content: response.answer,
            sources: response.sources,
            meta: {
              images: response.images_sent_to_model,
              seconds: response.elapsed_seconds,
            },
          },
        ]);
      } catch (error) {
        setMessages((current) => [
          ...current,
          {
            id: `e-${Date.now()}`,
            role: "assistant",
            content:
              error instanceof Error ? error.message : "Something went wrong.",
            error: true,
          },
        ]);
      } finally {
        setAsking(false);
        composer.current?.focus();
      }
    },
    [asking, selected],
  );

  const empty = messages.length === 0;
  const noDocuments = documents.length === 0;
  const busy = job?.status === "pending" || job?.status === "running";

  return (
    <div
      className="app"
      onDragOver={(event) => {
        if (!event.dataTransfer.types.includes("Files")) return;
        event.preventDefault();
        setDragging(true);
      }}
      onDragLeave={(event) => {
        // Moving between children also fires dragleave; only react when the
        // pointer has left the workspace itself.
        if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
          setDragging(false);
        }
      }}
      onDrop={(event) => {
        event.preventDefault();
        setDragging(false);
        const file = event.dataTransfer.files[0];
        if (file && !busy) void handleUpload(file);
      }}
    >
      <input
        ref={fileInput}
        type="file"
        accept="application/pdf,.pdf"
        hidden
        onChange={(event) => {
          const file = event.target.files?.[0];
          if (file) void handleUpload(file);
          event.target.value = "";
        }}
      />

      <Sidebar
        open={menuOpen}
        health={health}
        offline={offline}
        documents={documents}
        selected={selected}
        job={job}
        onClose={() => setMenuOpen(false)}
        onToggle={(id) =>
          setSelected((current) =>
            current.includes(id)
              ? current.filter((value) => value !== id)
              : [...current, id],
          )
        }
        onPickFile={pickFile}
        onDelete={handleDelete}
      />

      <main className="chat">
        <header className="chat-bar">
          <button className="menu-button" onClick={() => setMenuOpen(true)}>
            Documents
          </button>
          <span className="chat-scope">
            {noDocuments
              ? "No documents yet"
              : selected.length > 0
                ? `Asking ${selected.length} of ${documents.length} documents`
                : `Asking ${documents.length === 1 ? "1 document" : `all ${documents.length} documents`}`}
          </span>
          {!empty && (
            <button className="quiet-button" disabled={asking} onClick={() => setMessages([])}>
              New chat
            </button>
          )}
        </header>

        <div className="transcript" ref={transcript}>
          {empty && noDocuments && (
            <div className="welcome">
              <h1>{offline ? "Can’t reach the API" : "Start with a PDF"}</h1>
              {offline ? (
                <>
                  <p>
                    Start it with <code>python run.py serve</code>, then try again.
                  </p>
                  <button className="button" onClick={() => void refresh()}>
                    Try again
                  </button>
                </>
              ) : (
                <>
                  <p>
                    Figures and tables are cropped from each page and read by a vision model,
                    so you can ask about what a chart shows.
                  </p>
                  <button className="dropzone" disabled={busy} onClick={pickFile}>
                    <strong>{busy ? "Reading your PDF…" : "Drop a PDF here"}</strong>
                    <span>
                      {busy
                        ? "Long documents can take a few minutes."
                        : "or click to choose a file"}
                    </span>
                  </button>
                  {job?.status === "failed" && (
                    <p className="job-error" role="alert">
                      {job.error}
                    </p>
                  )}
                </>
              )}
            </div>
          )}

          {empty && !noDocuments && (
            <div className="welcome">
              <h1>What do you want to know?</h1>
              <p>Ask about the text, a table, or a figure by its number.</p>
              <div className="suggestions">
                {SUGGESTIONS.map((suggestion) => (
                  <button key={suggestion} onClick={() => void submit(suggestion)}>
                    {suggestion}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((message) => (
            <Message key={message.id} message={message} />
          ))}

          {asking && (
            <div className="message assistant thinking" role="status">
              <span className="thinking-bar" aria-hidden="true" />
              Reading the sources…
            </div>
          )}
        </div>

        <form
          className="composer"
          onSubmit={(event) => {
            event.preventDefault();
            void submit(question);
          }}
        >
          <textarea
            ref={composer}
            rows={1}
            value={question}
            aria-label="Your question"
            placeholder={noDocuments ? "Upload a PDF to ask a question" : "Ask a question"}
            disabled={noDocuments}
            onChange={(event) => setQuestion(event.target.value)}
            onKeyDown={(event) => {
              // Enter sends; Shift+Enter inserts a newline. Enter also confirms
              // an IME candidate, which must not send a half-typed question.
              if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault();
                void submit(question);
              }
            }}
          />
          <button className="button" type="submit" disabled={asking || !question.trim()}>
            Ask
          </button>
        </form>
      </main>

      {dragging && (
        <div className="drop-overlay">
          {busy ? "Wait for the current PDF to finish" : "Drop to add this PDF"}
        </div>
      )}
    </div>
  );
}
