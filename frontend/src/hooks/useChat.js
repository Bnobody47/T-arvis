import { useCallback, useEffect, useRef, useState } from "react";
import { api, streamAnswer } from "../lib/api";

const HISTORY_MESSAGES = 4;
const HISTORY_CHARS = 4000;

const WARNINGS = {
  embeddings_missing: "Documents are not fully indexed yet, so only exact word matches are shown.",
  embedding_model_mismatch: "Some documents were indexed with an older model. Choose Update in Documents.",
  embedding_unavailable: "Meaning search is offline, so only exact word matches are shown.",
  partial_embeddings: "Some documents are still being indexed, so results may be incomplete.",
};

function fromServer(message) {
  return {
    id: `db-${message.id}`,
    role: message.role,
    mode: message.mode || "ai",
    content: message.content,
    error: message.ai_error || "",
    sources: message.sources || [],
  };
}

function rememberInUrl(conversationId) {
  const url = new URL(window.location.href);
  if (conversationId) url.searchParams.set("chat", conversationId);
  else url.searchParams.delete("chat");
  window.history.replaceState(null, "", url);
}

/** Saved chats and the open one. The open chat is kept in the address, so a reload returns to it. */
export function useChat({ documentId, setDocumentId, useAi }) {
  const [conversations, setConversations] = useState([]);
  const [activeId, setActiveId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState("");
  const abortRef = useRef(null);
  const counterRef = useRef(0);

  const refresh = useCallback(async () => {
    try {
      setConversations((await api.conversations()).conversations);
    } catch (e) {
      setError(e.message);
    }
  }, []);

  const activate = useCallback((id) => {
    setActiveId(id);
    rememberInUrl(id);
  }, []);

  const startNew = useCallback(() => {
    activate(null);
    setMessages([]);
    setError("");
  }, [activate]);

  const open = useCallback(
    async (id) => {
      try {
        const conversation = await api.conversation(id);
        activate(id);
        setDocumentId(conversation.document_id ?? null);
        setMessages(conversation.messages.map(fromServer));
        setError("");
      } catch (e) {
        if (e.status === 404) startNew();
        else setError(e.message);
      }
    },
    [activate, setDocumentId, startNew],
  );

  useEffect(() => {
    refresh();
    const saved = Number(new URL(window.location.href).searchParams.get("chat"));
    if (Number.isInteger(saved) && saved > 0) open(saved);
    return () => abortRef.current?.abort();
  }, [refresh, open]);

  const remove = async (id) => {
    try {
      await api.deleteConversation(id);
      if (id === activeId) startNew();
    } catch (e) {
      setError(e.message);
    }
    await refresh();
  };

  const ask = async (text, { regenerate = false } = {}) => {
    const question = text.trim();
    if (!question || sending) return;
    const earlier = regenerate ? messages.slice(0, -1) : messages;
    const answerId = `new-${(counterRef.current += 1)}`;
    const update = (change) =>
      setMessages((all) => all.map((m) => (m.id === answerId ? { ...m, ...change(m) } : m)));

    const answer = { id: answerId, role: "assistant", mode: useAi ? "ai" : "keyword", content: "", sources: [] };
    setMessages([
      ...earlier,
      ...(regenerate ? [] : [{ id: `${answerId}-q`, role: "user", content: question }]),
      { ...answer, isStreaming: true },
    ]);
    setSending(true);
    setError("");
    const controller = new AbortController();
    abortRef.current = controller;

    try {
      let conversationId = activeId;
      if (conversationId === null) {
        conversationId = (await api.createConversation(documentId)).conversation.id;
        activate(conversationId);
      }
      const history = earlier
        .filter((m) => m.content.trim() && !m.failed)
        .slice(-HISTORY_MESSAGES)
        .map((m) => ({ role: m.role, content: m.content.slice(0, HISTORY_CHARS) }));
      await streamAnswer(
        {
          query: question,
          use_ai: useAi,
          conversation_id: conversationId,
          document_id: documentId,
          skip_save_user: regenerate,
          ...(useAi && history.length ? { history } : {}),
        },
        {
          signal: controller.signal,
          onEvent: (event) => {
            if (event.type === "meta") {
              const found = event.results.length;
              update(() => ({
                mode: event.mode,
                sources: event.results,
                scopedFilename: event.scoped_filename,
                warning: WARNINGS[(event.retrieval_warning || "").split(":")[0]] || "",
                content:
                  event.mode !== "keyword"
                    ? ""
                    : found
                      ? `Found ${found} matching ${found === 1 ? "passage" : "passages"}.`
                      : "No matching passages found. Try different words.",
              }));
            } else if (event.type === "token") {
              update((m) => ({ content: m.content + event.text }));
            } else if (event.type === "error") {
              update((m) => ({
                error: event.error,
                content: m.content || "No answer could be written. The matching passages are below.",
              }));
            }
          },
        },
      );
    } catch (e) {
      if (e?.name === "AbortError") update((m) => ({ content: m.content || "Stopped." }));
      else update((m) => ({ failed: true, content: m.content, error: e.message }));
    } finally {
      update(() => ({ isStreaming: false }));
      abortRef.current = null;
      setSending(false);
      refresh();
    }
  };

  const regenerate = () => {
    const lastQuestion = messages.findLast((m) => m.role === "user");
    if (lastQuestion) ask(lastQuestion.content, { regenerate: true });
  };

  return {
    conversations, activeId, messages, sending, error,
    clearError: () => setError(""),
    ask,
    regenerate,
    stop: () => abortRef.current?.abort(),
    startNew,
    open,
    remove,
  };
}
