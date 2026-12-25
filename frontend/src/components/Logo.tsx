/** A page with one highlighted region: what the project does, in miniature. */
export function Logo() {
  return (
    <span className="logo">
      <svg viewBox="0 0 24 28" width="22" height="26" aria-hidden="true">
        <path d="M1 1h15l7 7v19H1z" fill="#fff" stroke="#14130f" strokeWidth="2" />
        <path d="M5 8h7M5 12h13" stroke="#14130f" strokeWidth="2" />
        <path d="M5 16h14v7H5z" fill="#1f52d9" />
      </svg>
      Multimodal RAG
    </span>
  );
}
