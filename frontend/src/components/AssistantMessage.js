import { useEffect, useState } from "react";
import Banner from "./Banner";
import { CheckIcon, CopyIcon, RefreshIcon, SparkIcon } from "./Icons";
import MarkdownMessage, { formatSourceLabel } from "./MarkdownMessage";
import SourceList from "./SourceList";

export default function AssistantMessage({ message, canRetry, onRetry }) {
  const [toggled, setToggled] = useState(null);
  const [focusedId, setFocusedId] = useState(null);
  const [copied, setCopied] = useState(false);
  const { content, sources, isStreaming } = message;
  // Exact-word results and failed answers are mostly their sources, so those start open.
  const open = toggled ?? (message.mode === "keyword" || Boolean(message.error));

  useEffect(() => {
    if (!copied && focusedId === null) return undefined;
    const timer = setTimeout(() => {
      setCopied(false);
      setFocusedId(null);
    }, 1800);
    return () => clearTimeout(timer);
  }, [copied, focusedId]);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(content);
      setCopied(true);
    } catch {
      // Browsers only allow copying on HTTPS or localhost.
    }
  };

  return (
    <div className="chat-row chat-row-assistant">
      <div className={`chat-bubble chat-bubble-assistant${message.failed ? " is-error" : ""}`}>
        <div className="assistant-meta">
          <span className="assistant-label"><SparkIcon /> T-arvis</span>
          {!isStreaming && (
            <div className="meta-right">
              {canRetry && (
                <button type="button" className="copy-btn" onClick={onRetry}><RefreshIcon /><span>Retry</span></button>
              )}
              {content && (
                <button type="button" className="copy-btn" onClick={copy}>
                  {copied ? <CheckIcon /> : <CopyIcon />}<span>{copied ? "Copied" : "Copy"}</span>
                </button>
              )}
            </div>
          )}
        </div>
        {message.scopedFilename && <p className="source-mini-chip">Searched in: {message.scopedFilename}</p>}
        <Banner kind="warning">{message.warning}</Banner>
        <Banner kind="warning">{message.error}</Banner>

        {isStreaming && !content ? (
          <div className="thinking-inline"><span className="spinner" /><span>Thinking…</span></div>
        ) : (
          <MarkdownMessage
            content={content}
            sources={sources}
            onCitationClick={(source) => {
              setToggled(true);
              setFocusedId(source.chunk_id);
            }}
          >
            {isStreaming && <span className="stream-cursor" aria-hidden="true" />}
          </MarkdownMessage>
        )}

        {sources.length > 0 && (
          <div className="sources-block">
            <button type="button" className="sources-toggle" aria-expanded={open} onClick={() => setToggled(!open)}>
              <span>Sources ({sources.length}) {open ? "▲" : "▼"}</span>
              {!open && (
                <span className="source-chips-inline">
                  {sources.slice(0, 3).map((s) => (
                    <span key={s.chunk_id} className="source-mini-chip">{formatSourceLabel(s)}</span>
                  ))}
                </span>
              )}
            </button>
            {open && <SourceList sources={sources} focusedId={focusedId} />}
          </div>
        )}
      </div>
    </div>
  );
}
