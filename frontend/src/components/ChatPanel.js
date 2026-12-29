import { useEffect, useRef, useState } from "react";
import AssistantMessage from "./AssistantMessage";
import Banner from "./Banner";
import { ChatIcon, SendIcon, SparkIcon, StopIcon } from "./Icons";

const STARTERS = [
  "Summarize this document",
  "What is the name, email, or phone number?",
  "ስሙ እና ስልክ ቁጥሩ ምንድን ነው?",
];

export default function ChatPanel({ chat, documents, selectedId, onSelect, aiEnabled, useAi, setUseAi, notice, noDocuments }) {
  const [draft, setDraft] = useState("");
  const inputRef = useRef(null);
  const endRef = useRef(null);
  const { messages, sending } = chat;
  const searchable = documents.filter((d) => d.chunk_count > 0);
  const selected = documents.find((d) => d.id === selectedId);

  useEffect(() => {
    endRef.current.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages]);

  useEffect(() => {
    const input = inputRef.current;
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 160)}px`;
  }, [draft]);

  useEffect(() => {
    const focusInput = (event) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        inputRef.current.focus();
      }
    };
    window.addEventListener("keydown", focusInput);
    return () => window.removeEventListener("keydown", focusInput);
  }, []);

  const send = (event) => {
    event.preventDefault();
    if (!draft.trim() || sending) return;
    chat.ask(draft);
    setDraft("");
  };

  return (
    <section className="panel chat-panel" aria-label="Chat">
      <div className="chat-header">
        <div className="chat-header-title"><ChatIcon size={17} /><span>Chat</span></div>
        <div className="chat-header-actions">
          {searchable.length > 0 && (
            <select
              className="scope-select"
              aria-label="Document scope"
              value={selectedId ?? ""}
              onChange={(e) => onSelect(e.target.value ? Number(e.target.value) : null)}
            >
              <option value="">All documents</option>
              {searchable.map((doc) => <option key={doc.id} value={doc.id}>{doc.filename}</option>)}
            </select>
          )}
          {aiEnabled && (
            <div className="segmented-toggle" role="group" aria-label="Search mode">
              <button type="button" aria-pressed={useAi} className={`seg-btn${useAi ? " is-active" : ""}`} onClick={() => setUseAi(true)}>
                <SparkIcon /><span>Smart</span>
              </button>
              <button type="button" aria-pressed={!useAi} className={`seg-btn${useAi ? "" : " is-active"}`} onClick={() => setUseAi(false)}>
                Exact
              </button>
            </div>
          )}
          {messages.length > 0 && (
            <button type="button" className="btn-xs" onClick={chat.startNew} disabled={sending}>New chat</button>
          )}
        </div>
      </div>
      {(notice || chat.error) && (
        <div className="chat-banner-wrap">
          <Banner kind="warning">{notice}</Banner>
          <Banner onDismiss={chat.clearError}>{chat.error}</Banner>
        </div>
      )}

      <div className="chat-messages" role="log" aria-live="polite">
        {messages.length === 0 ? (
          <div className="chat-empty">
            <div className="state-icon"><SparkIcon /></div>
            <h2 className="state-title">What would you like to know?</h2>
            <p className="state-desc">
              {!noDocuments ? "Ask a question about your documents in English or አማርኛ." : "Add a PDF or Word file under Documents first, then ask about it here."}
            </p>
            {searchable.length > 0 && (
              <div className="starter-chips">
                {STARTERS.map((text) => (
                  <button key={text} type="button" className="starter-chip" onClick={() => chat.ask(text)} disabled={sending}>{text}</button>
                ))}
              </div>
            )}
          </div>
        ) : (
          messages.map((message, index) =>
            message.role === "user" ? (
              <div key={message.id} className="chat-row chat-row-user">
                <div className="chat-bubble chat-bubble-user">{message.content}</div>
              </div>
            ) : (
              <AssistantMessage
                key={message.id}
                message={message}
                canRetry={index === messages.length - 1 && !sending}
                onRetry={chat.regenerate}
              />
            ),
          )
        )}
        <div ref={endRef} />
      </div>

      <form className="chat-composer" onSubmit={send}>
        {selected && (
          <div className="active-filter-row">
            <span className="active-filter-chip">
              <span>Searching only: {selected.filename}</span>
              <button type="button" aria-label="Clear document filter" onClick={() => onSelect(null)}>×</button>
            </span>
          </div>
        )}
        <div className="composer-row">
          <textarea
            ref={inputRef}
            rows={1}
            maxLength={2000}
            className="composer-input"
            aria-label="Ask a question about your documents"
            placeholder={messages.length ? "Ask a follow-up…" : "Ask a question in English or አማርኛ…"}
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) send(e);
            }}
          />
          {sending ? (
            <button type="button" className="composer-stop-btn" onClick={chat.stop}><StopIcon /><span>Stop</span></button>
          ) : (
            <button type="submit" className="composer-send-btn" disabled={!draft.trim()}><SendIcon /><span>Send</span></button>
          )}
        </div>
        <p className="composer-hint">Enter to send · Shift+Enter for new line · Ctrl+K to focus</p>
      </form>
    </section>
  );
}
