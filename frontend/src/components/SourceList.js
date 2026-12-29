import { useEffect, useRef, useState } from "react";
import { renderHighlightedText } from "../lib/format";

function SourceCard({ source, first, focused }) {
  const [expanded, setExpanded] = useState(false);
  const ref = useRef(null);
  const place = source.clause_number || source.article_number;

  useEffect(() => {
    if (focused) ref.current.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [focused]);

  return (
    <article ref={ref} className={`source-card${first ? " result-card-top" : ""}${focused ? " is-pulse" : ""}`}>
      <header className="result-card-header">
        <div className="result-source">
          <span className="result-filename">{source.filename}</span>
          <span className="page-badge">Page {source.page_number}</span>
          {place && <span className="page-badge">Article {place}</span>}
        </div>
      </header>
      <p className="source-passage">
        {source.deleted
          ? "This passage is no longer available. The document was removed or read again."
          : renderHighlightedText(
              source.is_truncated && !expanded ? source.snippet : source.highlighted_content,
              source.content,
            )}
      </p>
      {source.is_truncated && (
        <div className="result-card-footer">
          <button type="button" className="expand-toggle-btn" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>
            {expanded ? "Show less" : "Show more"}
          </button>
        </div>
      )}
    </article>
  );
}

export default function SourceList({ sources, focusedId }) {
  return (
    <div className="sources-list">
      {sources.map((source, index) => (
        <SourceCard key={source.chunk_id} source={source} first={index === 0} focused={source.chunk_id === focusedId} />
      ))}
    </div>
  );
}
