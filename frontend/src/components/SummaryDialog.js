import { useEffect, useState } from "react";
import { api } from "../lib/api";
import Banner from "./Banner";
import Dialog from "./Dialog";
import MarkdownMessage from "./MarkdownMessage";

export default function SummaryDialog({ document: doc, onClose }) {
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    const controller = new AbortController();
    api
      .summarize(doc.id, controller.signal)
      .then(setResult)
      .catch((e) => e.name !== "AbortError" && setError(e.message));
    return () => controller.abort();
  }, [doc.id]);

  return (
    <Dialog title={`Summary of ${doc.filename}`} onClose={onClose} wide>
      <Banner>{error}</Banner>
      {result ? (
        <MarkdownMessage content={result.summary} sources={result.sources} />
      ) : (
        !error && (
          <div className="thinking-inline">
            <span className="spinner" />
            <span>Reading the document. Long files can take a few minutes.</span>
          </div>
        )
      )}
    </Dialog>
  );
}
