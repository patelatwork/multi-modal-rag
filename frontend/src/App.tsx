import { Suspense, lazy, useEffect, useState } from "react";
import { Landing } from "./landing/Landing";

// The workspace pulls in the markdown and KaTeX stack, which the landing page
// has no use for, so it is only fetched when someone opens it.
const Workspace = lazy(() => import("./Workspace"));

/**
 * Two views, switched on the URL hash.
 *
 * The API serves the build as plain static files with no fallback to
 * index.html, so a path such as /app would 404 on refresh. Any hash other than
 * "#/app" belongs to the landing page, whose section links are ordinary anchors.
 */
const inWorkspace = () => window.location.hash.startsWith("#/app");

export default function App() {
  const [workspace, setWorkspace] = useState(inWorkspace);
  const [visited, setVisited] = useState(workspace);

  useEffect(() => {
    const onHashChange = () => {
      const next = inWorkspace();
      setWorkspace(next);
      if (next) setVisited(true);
    };
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  useEffect(() => {
    document.title = workspace ? "Workspace · Multimodal RAG" : "Multimodal RAG";
    // Leaves #how-it-works style links alone; those scroll themselves.
    if (workspace || !window.location.hash.slice(2)) window.scrollTo(0, 0);
  }, [workspace]);

  return (
    <>
      {!workspace && <Landing />}
      {/* Kept mounted once opened, so a visit to the landing page does not
          discard the conversation or an ingestion in progress. */}
      {visited && (
        <div className="workspace-root" hidden={!workspace}>
          <Suspense fallback={<p className="loading">Opening the workspace…</p>}>
            <Workspace />
          </Suspense>
        </div>
      )}
    </>
  );
}
