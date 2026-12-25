"use client";

import { useCallback, useEffect, useRef, useState } from "react";

const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"
).replace(/\/+$/, "");

const MAX_FILE_SIZE_MB = 25;
const MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024;
const MAX_HISTORY_TURNS = 4;
const SUPPORTED_EXTS = [".pdf", ".docx", ".doc"];
const HL_START = "[[HL]]";
const HL_END = "[[/HL]]";

const STARTER_PROMPTS = [
  "Summarize the key details in my documents",
  "What is the name, email, or phone number?",
  "What projects, skills, or rules are mentioned?",
];

function CopyIcon() {
  return (
    <svg
      width="13"
      height="13"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <rect x="9" y="9" width="13" height="13" rx="2" ry="2" />
      <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
    </svg>
  );
}

function SparkIcon() {
  return (
    <svg
      width="13"
      height="13"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="M12 3l1.9 5.8a2 2 0 0 0 1.3 1.3L21 12l-5.8 1.9a2 2 0 0 0-1.3 1.3L12 21l-1.9-5.8a2 2 0 0 0-1.3-1.3L3 12l5.8-1.9a2 2 0 0 0 1.3-1.3L12 3z" />
    </svg>
  );
}

function CheckIcon() {
  return (
    <svg
      width="13"
      height="13"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2.4"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <polyline points="20 6 9 17 4 12" />
    </svg>
  );
}

function getFileType(docOrFilename) {
  if (typeof docOrFilename === "object" && docOrFilename?.file_type) {
    return String(docOrFilename.file_type).toLowerCase();
  }
  const name = String(
    typeof docOrFilename === "string"
      ? docOrFilename
      : docOrFilename?.filename || ""
  ).toLowerCase();
  if (name.endsWith(".docx")) return "docx";
  if (name.endsWith(".doc")) return "doc";
  return "pdf";
}

function formatFileSize(bytes) {
  if (typeof bytes !== "number" || Number.isNaN(bytes)) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

/**
 * Safely parse PostgreSQL ts_headline output using [[HL]] / [[/HL]] markers
 * into React elements without using dangerouslySetInnerHTML.
 */
function renderHighlightedText(highlightedText, fallbackText) {
  const source =
    typeof highlightedText === "string" && highlightedText.length > 0
      ? highlightedText
      : fallbackText || "";

  if (!source.includes(HL_START)) {
    return source;
  }

  const nodes = [];
  let cursor = 0;
  let keyIndex = 0;

  while (cursor < source.length) {
    const startIdx = source.indexOf(HL_START, cursor);
    if (startIdx === -1) {
      nodes.push(source.slice(cursor));
      break;
    }

    if (startIdx > cursor) {
      nodes.push(source.slice(cursor, startIdx));
    }

    const contentStart = startIdx + HL_START.length;
    const endIdx = source.indexOf(HL_END, contentStart);
    if (endIdx === -1) {
      nodes.push(source.slice(startIdx));
      break;
    }

    const matchedWord = source.slice(contentStart, endIdx);
    nodes.push(
      <mark key={`hl-${keyIndex++}`} className="hl">
        {matchedWord}
      </mark>
    );
    cursor = endIdx + HL_END.length;
  }

  return nodes;
}

async function extractErrorMessage(response, fallback) {
  try {
    const data = await response.json();
    if (typeof data?.detail === "string" && data.detail.trim()) {
      return data.detail;
    }
    if (Array.isArray(data?.detail) && data.detail.length > 0) {
      return data.detail.map((item) => item.msg || String(item)).join(" ");
    }
  } catch {
    // Ignore non-JSON error responses and fall back to status text.
  }
  return fallback || `Request failed (${response.status}).`;
}

function UploadIcon() {
  return (
    <svg
      width="20"
      height="20"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
      <polyline points="17 8 12 3 7 8" />
      <line x1="12" y1="3" x2="12" y2="15" />
    </svg>
  );
}

function FileIcon() {
  return (
    <svg
      width="16"
      height="16"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
      <polyline points="14 2 14 8 20 8" />
      <line x1="16" y1="13" x2="8" y2="13" />
      <line x1="16" y1="17" x2="8" y2="17" />
    </svg>
  );
}

function ChatIcon({ size = 20 }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />
    </svg>
  );
}

function SendIcon() {
  return (
    <svg
      width="17"
      height="17"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <line x1="22" y1="2" x2="11" y2="13" />
      <polygon points="22 2 15 22 11 13 2 9 22 2" />
    </svg>
  );
}

function StopIcon() {
  return (
    <svg
      width="14"
      height="14"
      viewBox="0 0 24 24"
      fill="currentColor"
      aria-hidden="true"
    >
      <rect x="5" y="5" width="14" height="14" rx="2.5" />
    </svg>
  );
}

function TrashIcon() {
  return (
    <svg
      width="15"
      height="15"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <polyline points="3 6 5 6 21 6" />
      <path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6" />
      <path d="M10 11v6" />
      <path d="M14 11v6" />
      <path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2" />
    </svg>
  );
}

export default function HomePage() {
  const fileInputRef = useRef(null);
  const messagesEndRef = useRef(null);
  const nextMessageIdRef = useRef(1);
  const abortControllerRef = useRef(null);

  const [backendStatus, setBackendStatus] = useState("checking"); // checking | online | offline
  const [searchMode, setSearchMode] = useState("keyword");
  const [aiStatus, setAiStatus] = useState(null);
  const [aiModel, setAiModel] = useState("");
  const [embeddingModel, setEmbeddingModel] = useState("");
  const [hybridEnabled, setHybridEnabled] = useState(false);
  const [embedStats, setEmbedStats] = useState(null);
  const [indexingVectors, setIndexingVectors] = useState(false);
  const [indexMessage, setIndexMessage] = useState("");
  const [copiedMsgId, setCopiedMsgId] = useState(null);
  const [useAi, setUseAi] = useState(false);

  const [documents, setDocuments] = useState([]);
  const [selectedDocId, setSelectedDocId] = useState(null);
  const [loadingDocs, setLoadingDocs] = useState(true);
  const [docsError, setDocsError] = useState("");

  const [isDragActive, setIsDragActive] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadingName, setUploadingName] = useState("");
  const [uploadError, setUploadError] = useState("");
  const [uploadSuccess, setUploadSuccess] = useState("");

  const [confirmDeleteId, setConfirmDeleteId] = useState(null);
  const [deletingId, setDeletingId] = useState(null);

  const [draft, setDraft] = useState("");
  const [messages, setMessages] = useState([]);
  const [sending, setSending] = useState(false);
  const [openSourcesByMsg, setOpenSourcesByMsg] = useState(() => new Set());
  const [expandedChunks, setExpandedChunks] = useState(() => new Set());

  const fetchEmbedStats = useCallback(async () => {
    try {
      const resp = await fetch(`${API_BASE_URL}/embeddings/status`, {
        cache: "no-store",
      });
      if (resp.ok) {
        const data = await resp.json();
        setEmbedStats(data);
        setHybridEnabled(Boolean(data?.enabled));
        if (data?.model) setEmbeddingModel(data.model);
      }
    } catch {
      // Non-blocking status check
    }
  }, []);

  const fetchHealth = useCallback(async () => {
    try {
      const response = await fetch(`${API_BASE_URL}/health`, { cache: "no-store" });
      if (!response.ok) {
        setBackendStatus("offline");
        return;
      }
      const data = await response.json();
      setBackendStatus("online");
      const mode = data?.mode || "keyword";
      setSearchMode(mode);
      setUseAi(mode === "ai");

      if (mode === "ai") {
        try {
          const aiResp = await fetch(`${API_BASE_URL}/ai/status`, {
            cache: "no-store",
          });
          if (aiResp.ok) {
            const aiData = await aiResp.json();
            setAiStatus(aiData);
            setHybridEnabled(Boolean(aiData?.hybrid_search));
            if (aiData?.model) setAiModel(aiData.model);
            if (aiData?.embedding_model) setEmbeddingModel(aiData.embedding_model);
          }
        } catch {
          setAiStatus(null);
        }
        await fetchEmbedStats();
      } else {
        setAiStatus(null);
        setHybridEnabled(false);
        setEmbedStats(null);
      }
    } catch {
      setBackendStatus("offline");
    }
  }, [fetchEmbedStats]);

  const fetchDocuments = useCallback(async () => {
    setLoadingDocs(true);
    setDocsError("");
    try {
      const response = await fetch(`${API_BASE_URL}/documents`, {
        cache: "no-store",
      });
      if (!response.ok) {
        const message = await extractErrorMessage(
          response,
          "Could not load uploaded PDFs."
        );
        setDocsError(message);
        setBackendStatus("offline");
        return;
      }
      const data = await response.json();
      setDocuments(Array.isArray(data?.documents) ? data.documents : []);
      setBackendStatus("online");
    } catch {
      setDocsError(
        `Unable to reach the backend at ${API_BASE_URL}. Make sure FastAPI is running.`
      );
      setBackendStatus("offline");
    } finally {
      setLoadingDocs(false);
    }
  }, []);

  useEffect(() => {
    fetchHealth();
    fetchDocuments();
  }, [fetchHealth, fetchDocuments]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, sending]);

  const handleUploadFile = useCallback(
    async (file) => {
      if (!file || uploading) return;

      setUploadError("");
      setUploadSuccess("");

      const lowerName = file.name.toLowerCase();
      if (!SUPPORTED_EXTS.some((ext) => lowerName.endsWith(ext))) {
        setUploadError(
          "Unsupported file type. Please upload a PDF (.pdf) or Word document (.docx, .doc)."
        );
        return;
      }
      if (file.size === 0) {
        setUploadError("The selected file is empty.");
        return;
      }
      if (file.size > MAX_FILE_SIZE_BYTES) {
        setUploadError(
          `File exceeds the maximum allowed size of ${MAX_FILE_SIZE_MB} MB.`
        );
        return;
      }

      setUploading(true);
      setUploadingName(file.name);

      try {
        const formData = new FormData();
        formData.append("file", file);

        const response = await fetch(`${API_BASE_URL}/upload`, {
          method: "POST",
          body: formData,
        });

        if (!response.ok) {
          const message = await extractErrorMessage(
            response,
            "Upload failed. Please try again."
          );
          setUploadError(message);
          return;
        }

        const data = await response.json();
        const docName = data?.document?.filename || file.name;
        const pageCount = data?.document?.page_count;
        const chunkCount = data?.chunks_created;

        setUploadSuccess(
          `Uploaded “${docName}”${
            pageCount ? ` (${pageCount} ${pageCount === 1 ? "page" : "pages"}` : ""
          }${
            chunkCount != null
              ? `${pageCount ? ", " : " ("}${chunkCount} ${
                  chunkCount === 1 ? "chunk" : "chunks"
                })`
              : pageCount
                ? ")"
                : ""
          }${
            data?.chunks_embedded > 0
              ? ` · ${data.chunks_embedded} vectorized`
              : ""
          }.`
        );
        if (data?.embedding_warning) {
          setIndexMessage(data.embedding_warning);
        } else {
          setIndexMessage("");
        }
        setBackendStatus("online");
        await Promise.all([fetchDocuments(), fetchEmbedStats()]);
      } catch {
        setUploadError(
          `Unable to reach the backend at ${API_BASE_URL}. Make sure FastAPI is running.`
        );
        setBackendStatus("offline");
      } finally {
        setUploading(false);
        setUploadingName("");
        if (fileInputRef.current) {
          fileInputRef.current.value = "";
        }
      }
    },
    [fetchDocuments, uploading]
  );

  const handleFileInputChange = (event) => {
    const file = event.target.files?.[0];
    if (file) {
      handleUploadFile(file);
    }
  };

  const handleDrop = (event) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragActive(false);
    const file = event.dataTransfer?.files?.[0];
    if (file) {
      handleUploadFile(file);
    }
  };

  const handleDragOver = (event) => {
    event.preventDefault();
    event.stopPropagation();
    if (!uploading) setIsDragActive(true);
  };

  const handleDragLeave = (event) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragActive(false);
  };

  const handleDeleteDocument = async (documentId) => {
    setDeletingId(documentId);
    setDocsError("");
    setUploadSuccess("");
    try {
      const response = await fetch(`${API_BASE_URL}/documents/${documentId}`, {
        method: "DELETE",
      });
      if (!response.ok) {
        const message = await extractErrorMessage(
          response,
          "Could not delete document."
        );
        setDocsError(message);
        return;
      }

      setDocuments((prev) => prev.filter((doc) => doc.id !== documentId));
      setSelectedDocId((prev) => (prev === documentId ? null : prev));
      setMessages((prev) =>
        prev.map((msg) =>
          msg.role === "assistant" && Array.isArray(msg.sources)
            ? {
                ...msg,
                sources: msg.sources.filter(
                  (src) => src.document_id !== documentId
                ),
              }
            : msg
        )
      );
      setConfirmDeleteId(null);
      await fetchEmbedStats();
    } catch {
      setDocsError(
        `Unable to reach the backend at ${API_BASE_URL}. Make sure FastAPI is running.`
      );
      setBackendStatus("offline");
    } finally {
      setDeletingId(null);
    }
  };

  const handleBackfillVectors = async () => {
    if (indexingVectors) return;
    setIndexingVectors(true);
    setIndexMessage("");
    setUploadError("");
    try {
      const resp = await fetch(`${API_BASE_URL}/embeddings/backfill`, {
        method: "POST",
      });
      if (!resp.ok) {
        const msg = await extractErrorMessage(
          resp,
          "Could not generate embeddings."
        );
        setUploadError(msg);
        return;
      }
      const data = await resp.json();
      setEmbedStats({ enabled: true, ...data });
      setIndexMessage(
        `Indexed ${data.indexed_now ?? 0} chunk(s) · ${data.embedded_chunks}/${data.total_chunks} ready.`
      );
    } catch {
      setUploadError(
        `Unable to reach the backend at ${API_BASE_URL}. Make sure FastAPI is running.`
      );
    } finally {
      setIndexingVectors(false);
    }
  };

  const handleCopyAnswer = async (msgId, text) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedMsgId(msgId);
      setTimeout(() => {
        setCopiedMsgId((prev) => (prev === msgId ? null : prev));
      }, 1600);
    } catch {
      // Clipboard unavailable in insecure context
    }
  };

  const stopStreaming = useCallback(() => {
    abortControllerRef.current?.abort();
  }, []);

  const sendMessage = useCallback(
    async (rawQuestion) => {
      const question = (rawQuestion ?? draft).trim();
      if (!question || sending) return;

      const userMsgId = nextMessageIdRef.current++;
      const assistantMsgId = nextMessageIdRef.current++;
      const startedAt = performance.now();
      let firstTokenMs = null;

      // Build compact prior history for multi-turn follow-ups in AI mode
      const historyPayload = messages
        .filter(
          (msg) =>
            (msg.role === "user" || msg.role === "assistant") &&
            typeof msg.content === "string" &&
            msg.content.trim().length > 0 &&
            !msg.isError &&
            !msg.isStreaming
        )
        .slice(-MAX_HISTORY_TURNS)
        .map((msg) => ({ role: msg.role, content: msg.content }));

      const controller = new AbortController();
      abortControllerRef.current = controller;

      setMessages((prev) => [
        ...prev,
        { id: userMsgId, role: "user", content: question },
        {
          id: assistantMsgId,
          role: "assistant",
          mode: searchMode === "ai" && useAi ? "ai" : "keyword",
          model: aiModel,
          content: "",
          hasAiAnswer: false,
          aiError: "",
          usedFallbackContext: false,
          sources: [],
          isStreaming: true,
          firstTokenSec: null,
          totalSec: null,
        },
      ]);
      setDraft("");
      setSending(true);

      const updateAssistant = (updater) => {
        setMessages((prev) =>
          prev.map((msg) => (msg.id === assistantMsgId ? updater(msg) : msg))
        );
      };

      try {
        const payload = { query: question };
        if (selectedDocId !== null) {
          payload.document_id = selectedDocId;
        }
        if (searchMode === "ai") {
          payload.use_ai = useAi;
          if (useAi && historyPayload.length > 0) {
            payload.history = historyPayload;
          }
        }

        const response = await fetch(`${API_BASE_URL}/chat/stream`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
          signal: controller.signal,
        });

        if (!response.ok || !response.body) {
          const message = await extractErrorMessage(
            response,
            "Request failed. Please try again."
          );
          updateAssistant((msg) => ({
            ...msg,
            content: message,
            isError: true,
            isStreaming: false,
          }));
          return;
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let metaMode = searchMode === "ai" && useAi ? "ai" : "keyword";
        let metaSourcesCount = 0;
        let streamedText = "";
        let streamError = "";

        const handleLine = (rawLine) => {
          const line = rawLine.trim();
          if (!line) return;
          let event;
          try {
            event = JSON.parse(line);
          } catch {
            return;
          }

          if (event.type === "meta") {
            metaMode = event.mode || metaMode;
            const sources = Array.isArray(event.results) ? event.results : [];
            metaSourcesCount = sources.length;
            if (event.model) setAiModel(event.model);

            updateAssistant((msg) => ({
              ...msg,
              mode: metaMode,
              retrievalMode: event.retrieval_mode || metaMode,
              model: event.model || msg.model,
              answerSource: event.answer_source || (metaMode === "ai" ? "ollama" : "keyword"),
              usedFallbackContext: Boolean(event.used_fallback_context),
              sources,
              content:
                metaMode === "keyword"
                  ? sources.length > 0
                    ? `Found ${sources.length} matching ${
                        sources.length === 1 ? "excerpt" : "excerpts"
                      } in your PDFs.`
                    : "No matching passages found. Try different keywords—keyword search matches words rather than synonyms."
                  : msg.content,
            }));

            // Auto-open sources immediately in keyword mode.
            if (sources.length > 0 && metaMode !== "ai") {
              setOpenSourcesByMsg((prev) => {
                const next = new Set(prev);
                next.add(assistantMsgId);
                return next;
              });
            }
          } else if (event.type === "token" && typeof event.text === "string") {
            if (firstTokenMs === null) {
              firstTokenMs = performance.now() - startedAt;
            }
            streamedText += event.text;
            updateAssistant((msg) => ({
              ...msg,
              hasAiAnswer: true,
              content: streamedText,
              firstTokenSec: Number((firstTokenMs / 1000).toFixed(2)),
            }));
          } else if (event.type === "error" && typeof event.error === "string") {
            streamError = event.error;
            updateAssistant((msg) => ({
              ...msg,
              aiError: streamError,
              content:
                streamedText ||
                (metaSourcesCount > 0
                  ? "Ollama could not generate a written answer — showing matching PDF excerpts below."
                  : streamError),
            }));
            if (metaSourcesCount > 0) {
              setOpenSourcesByMsg((prev) => {
                const next = new Set(prev);
                next.add(assistantMsgId);
                return next;
              });
            }
          }
        };

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n");
          buffer = lines.pop() ?? "";
          for (const line of lines) {
            handleLine(line);
          }
        }
        if (buffer.trim()) {
          handleLine(buffer);
        }

        const totalSec = Number(
          ((performance.now() - startedAt) / 1000).toFixed(2)
        );
        updateAssistant((msg) => ({
          ...msg,
          isStreaming: false,
          totalSec,
        }));
        setBackendStatus("online");
      } catch (err) {
        if (err?.name === "AbortError") {
          const totalSec = Number(
            ((performance.now() - startedAt) / 1000).toFixed(2)
          );
          updateAssistant((msg) => ({
            ...msg,
            isStreaming: false,
            content: msg.content || "Generation stopped.",
            totalSec,
          }));
          return;
        }
        updateAssistant((msg) => ({
          ...msg,
          content: `Unable to reach the backend at ${API_BASE_URL}. Make sure FastAPI is running.`,
          isError: true,
          isStreaming: false,
        }));
        setBackendStatus("offline");
      } finally {
        abortControllerRef.current = null;
        setSending(false);
      }
    },
    [aiModel, draft, messages, searchMode, selectedDocId, sending, useAi]
  );

  const handleSubmit = (event) => {
    event.preventDefault();
    sendMessage();
  };

  const handleComposerKeyDown = (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      sendMessage();
    }
  };

  const clearChat = () => {
    setMessages([]);
    setOpenSourcesByMsg(new Set());
    setExpandedChunks(new Set());
  };

  const toggleSourcesDrawer = (msgId) => {
    setOpenSourcesByMsg((prev) => {
      const next = new Set(prev);
      if (next.has(msgId)) next.delete(msgId);
      else next.add(msgId);
      return next;
    });
  };

  const toggleChunkExpand = (msgId, chunkId) => {
    const key = `${msgId}-${chunkId}`;
    setExpandedChunks((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <div className="brand-mark" aria-hidden="true">
              T
            </div>
            <div>
              <h1 className="brand-title">T-arvis Knowledge Base</h1>
              <p className="brand-subtitle">
                PDF &amp; Word RAG chat powered by PostgreSQL FTS
                {searchMode === "ai" ? " + local Ollama" : ""}
              </p>
            </div>
          </div>

          <div className="topbar-badges">
            <span className="pill pill-mode">
              <SparkIcon />
              {searchMode === "ai"
                ? hybridEnabled
                  ? `Hybrid RRF · ${embeddingModel || "nomic"} + ${aiModel || "Ollama"}`
                  : `FTS + Ollama${aiModel ? ` · ${aiModel}` : ""}`
                : "Keyword Only"}
            </span>
            <span className="pill">
              <span
                className={`status-dot ${
                  backendStatus === "online"
                    ? "online"
                    : backendStatus === "offline"
                      ? "offline"
                      : ""
                }`}
              />
              {backendStatus === "online"
                ? "API connected"
                : backendStatus === "offline"
                  ? "API offline"
                  : "Connecting..."}
            </span>
          </div>
        </div>
      </header>

      <main className="workspace workspace-chat">
        {/* Left Panel: PDF Management */}
        <aside className="panel sidebar-panel" aria-label="PDF management">
          <div className="panel-header">
            <h2 className="panel-title">Knowledge Base</h2>
            <span className="count-badge">{documents.length}</span>
          </div>

          {hybridEnabled && embedStats && (
            <div className="vector-status-card">
              <div className="vector-status-info">
                <span
                  className={`vector-dot${
                    embedStats.total_chunks > 0 && embedStats.missing_chunks === 0
                      ? " ready"
                      : embedStats.missing_chunks > 0
                        ? " pending"
                        : ""
                  }`}
                />
                <span className="vector-status-text">
                  {embedStats.total_chunks === 0
                    ? `Vectors ready (${embedStats.model})`
                    : embedStats.missing_chunks === 0
                      ? `${embedStats.embedded_chunks}/${embedStats.total_chunks} chunks vectorized`
                      : `${embedStats.missing_chunks} chunk${
                          embedStats.missing_chunks === 1 ? "" : "s"
                        } need indexing`}
                </span>
              </div>
              {embedStats.missing_chunks > 0 && (
                <button
                  type="button"
                  className="btn-index"
                  onClick={handleBackfillVectors}
                  disabled={indexingVectors}
                >
                  {indexingVectors ? (
                    <>
                      <span className="spinner spinner-sm" />
                      Indexing
                    </>
                  ) : (
                    "Index now"
                  )}
                </button>
              )}
            </div>
          )}

          {indexMessage && (
            <div className="banner banner-success" role="status">
              <span>{indexMessage}</span>
              <button
                type="button"
                className="banner-dismiss"
                aria-label="Dismiss message"
                onClick={() => setIndexMessage("")}
              >
                ×
              </button>
            </div>
          )}

          <div
            role="button"
            tabIndex={uploading ? -1 : 0}
            aria-label="Upload a PDF file"
            className={`dropzone${isDragActive ? " drag-active" : ""}${
              uploading ? " disabled" : ""
            }`}
            onClick={() => {
              if (!uploading) fileInputRef.current?.click();
            }}
            onKeyDown={(event) => {
              if (!uploading && (event.key === "Enter" || event.key === " ")) {
                event.preventDefault();
                fileInputRef.current?.click();
              }
            }}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,.docx,.doc,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document,application/msword"
              className="dropzone-input"
              onChange={handleFileInputChange}
              disabled={uploading}
            />
            <div className="dropzone-icon">
              {uploading ? <span className="spinner" /> : <UploadIcon />}
            </div>
            {uploading ? (
              <>
                <p className="dropzone-primary">Indexing document…</p>
                <p className="dropzone-hint">{uploadingName}</p>
              </>
            ) : (
              <>
                <p className="dropzone-primary">
                  Drop a PDF or Word doc or <span>browse</span>
                </p>
                <p className="dropzone-hint">
                  PDF, DOCX, DOC · up to {MAX_FILE_SIZE_MB} MB
                </p>
              </>
            )}
          </div>

          {uploadError && (
            <div className="banner banner-error" role="alert">
              <span>{uploadError}</span>
              <button
                type="button"
                className="banner-dismiss"
                aria-label="Dismiss error"
                onClick={() => setUploadError("")}
              >
                ×
              </button>
            </div>
          )}

          {uploadSuccess && (
            <div className="banner banner-success" role="status">
              <span>{uploadSuccess}</span>
              <button
                type="button"
                className="banner-dismiss"
                aria-label="Dismiss message"
                onClick={() => setUploadSuccess("")}
              >
                ×
              </button>
            </div>
          )}

          {docsError && (
            <div className="banner banner-error" role="alert">
              <span>{docsError}</span>
              <button
                type="button"
                className="banner-dismiss"
                aria-label="Dismiss error"
                onClick={() => setDocsError("")}
              >
                ×
              </button>
            </div>
          )}

          <div className="doc-section">
            {loadingDocs ? (
              <div className="empty-sidebar">Loading documents…</div>
            ) : documents.length === 0 ? (
              <div className="empty-sidebar">
                <strong>No documents uploaded yet</strong>
                Upload PDF or Word files (.docx, .doc) above to build your
                searchable knowledge base.
              </div>
            ) : (
              <ul className="doc-list">
                {documents.map((doc) => {
                  const isConfirming = confirmDeleteId === doc.id;
                  const isDeleting = deletingId === doc.id;
                  const isSelected = selectedDocId === doc.id;
                  const ftype = getFileType(doc);
                  const isWord = ftype === "docx" || ftype === "doc";
                  return (
                    <li
                      key={doc.id}
                      className={`doc-item${isSelected ? " is-selected" : ""}`}
                    >
                      <div className="doc-item-row">
                        <div className={`doc-icon${isWord ? " is-word" : ""}`}>
                          <FileIcon />
                        </div>
                        <button
                          type="button"
                          className="doc-meta-btn"
                          title={
                            isSelected
                              ? "Click to search all documents"
                              : `Click to focus chat on ${doc.filename}`
                          }
                          onClick={() =>
                            setSelectedDocId((prev) =>
                              prev === doc.id ? null : doc.id
                            )
                          }
                        >
                          <p className="doc-name" title={doc.filename}>
                            {doc.filename}
                          </p>
                          <p className="doc-details">
                            <span
                              className={`type-chip${isWord ? " is-word" : ""}`}
                            >
                              {ftype.toUpperCase()}
                            </span>{" "}
                            {doc.page_count}{" "}
                            {doc.page_count === 1 ? "page" : "pages"} ·{" "}
                            {formatFileSize(doc.file_size)}
                            {typeof doc.chunk_count === "number"
                              ? ` · ${doc.chunk_count} chunks`
                              : ""}
                          </p>
                        </button>
                        {!isConfirming && (
                          <button
                            type="button"
                            className="icon-btn"
                            title="Delete document"
                            aria-label={`Delete ${doc.filename}`}
                            onClick={() => setConfirmDeleteId(doc.id)}
                          >
                            <TrashIcon />
                          </button>
                        )}
                      </div>

                      {isConfirming && (
                        <div className="confirm-bar">
                          <span>Remove this document?</span>
                          <div className="confirm-actions">
                            <button
                              type="button"
                              className="btn-xs"
                              disabled={isDeleting}
                              onClick={() => setConfirmDeleteId(null)}
                            >
                              Cancel
                            </button>
                            <button
                              type="button"
                              className="btn-xs danger"
                              disabled={isDeleting}
                              onClick={() => handleDeleteDocument(doc.id)}
                            >
                              {isDeleting ? "Deleting…" : "Delete"}
                            </button>
                          </div>
                        </div>
                      )}
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
        </aside>

        {/* Right Panel: RAG Chat */}
        <section className="panel chat-panel" aria-label="Chat with your PDFs">
          <div className="chat-header">
            <div className="chat-header-title">
              <ChatIcon size={18} />
              <span>Ask your documents</span>
            </div>
            <div className="chat-header-actions">
              {documents.length > 0 && (
                <select
                  className="scope-select"
                  aria-label="Document scope"
                  value={selectedDocId === null ? "all" : String(selectedDocId)}
                  onChange={(event) => {
                    const val = event.target.value;
                    setSelectedDocId(val === "all" ? null : Number(val));
                  }}
                >
                  <option value="all">All documents ({documents.length})</option>
                  {documents.map((doc) => (
                    <option key={doc.id} value={String(doc.id)}>
                      {doc.filename}
                    </option>
                  ))}
                </select>
              )}
              {searchMode === "ai" && (
                <div className="segmented-toggle" role="group" aria-label="Search mode">
                  <button
                    type="button"
                    className={`seg-btn${useAi ? " is-active" : ""}`}
                    onClick={() => setUseAi(true)}
                  >
                    <SparkIcon />
                    <span>{hybridEnabled ? "Hybrid + AI" : "AI"}</span>
                  </button>
                  <button
                    type="button"
                    className={`seg-btn${!useAi ? " is-active" : ""}`}
                    onClick={() => setUseAi(false)}
                  >
                    Keyword
                  </button>
                </div>
              )}
              {messages.length > 0 && (
                <button
                  type="button"
                  className="btn-xs"
                  onClick={clearChat}
                  disabled={sending}
                >
                  Clear chat
                </button>
              )}
            </div>
          </div>

          {searchMode === "ai" && aiStatus?.ollama?.error && (
            <div className="chat-banner-wrap">
              <div className="banner banner-warning" role="status">
                <span>{aiStatus.ollama.error}</span>
              </div>
            </div>
          )}

          <div className="chat-messages" role="log" aria-live="polite">
            {messages.length === 0 ? (
              <div className="chat-empty">
                <div className="state-icon">
                  <ChatIcon size={22} />
                </div>
                <h2 className="state-title">Ask your knowledge base</h2>
                <p className="state-desc">
                  {searchMode === "ai" && useAi
                    ? hybridEnabled
                      ? "Combines exact PostgreSQL FTS keywords with nomic-embed-text semantic vectors (RRF) so both exact terms and synonyms find the right document fast."
                      : "Retrieves the most relevant PDF & Word chunks from PostgreSQL and streams a cited answer from local Ollama."
                    : "Enter keywords or phrases below to extract matching PDF & Word passages with exact page numbers."}
                </p>
                <div className="cap-tags">
                  <span className="cap-tag">PDF · DOCX · DOC</span>
                  {hybridEnabled && (
                    <span className="cap-tag is-violet">
                      FTS + Semantic RRF
                    </span>
                  )}
                  <span className="cap-tag is-emerald">
                    Instant Contact Match
                  </span>
                  {searchMode === "ai" && (
                    <span className="cap-tag is-cyan">Live Streaming</span>
                  )}
                </div>
                {documents.length > 0 && (
                  <div className="starter-chips">
                    {STARTER_PROMPTS.map((prompt) => (
                      <button
                        key={prompt}
                        type="button"
                        className="starter-chip"
                        onClick={() => sendMessage(prompt)}
                        disabled={sending}
                      >
                        {prompt}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              messages.map((msg) => {
                if (msg.role === "user") {
                  return (
                    <div key={msg.id} className="chat-row chat-row-user">
                      <div className="chat-bubble chat-bubble-user">
                        {msg.content}
                      </div>
                    </div>
                  );
                }

                const sources = Array.isArray(msg.sources) ? msg.sources : [];
                const sourcesOpen = openSourcesByMsg.has(msg.id);

                return (
                  <div key={msg.id} className="chat-row chat-row-assistant">
                    <div
                      className={`chat-bubble chat-bubble-assistant${
                        msg.isError ? " is-error" : ""
                      }`}
                    >
                      <div className="assistant-meta">
                        <span className="assistant-label">
                          {msg.answerSource === "direct" ? (
                            <>
                              <SparkIcon /> T-arvis · Direct Match
                            </>
                          ) : msg.mode === "ai" &&
                              (msg.hasAiAnswer || msg.isStreaming) ? (
                            <>
                              <SparkIcon /> T-arvis ·{" "}
                              {msg.retrievalMode === "hybrid"
                                ? "Hybrid RRF"
                                : msg.retrievalMode === "semantic"
                                  ? "Semantic"
                                  : "Ollama"}
                              {msg.model ? ` (${msg.model})` : ""}
                            </>
                          ) : (
                            "T-arvis · Keyword Retrieval"
                          )}
                        </span>
                        <div className="meta-right">
                          {!msg.isStreaming && msg.totalSec !== null && (
                            <span className="latency-pill">
                              {msg.firstTokenSec !== null
                                ? `${msg.firstTokenSec}s first · ${msg.totalSec}s`
                                : `${msg.totalSec}s`}
                            </span>
                          )}
                          {!msg.isStreaming && msg.content && !msg.isError && (
                            <button
                              type="button"
                              className="copy-btn"
                              title="Copy answer"
                              aria-label="Copy answer"
                              onClick={() => handleCopyAnswer(msg.id, msg.content)}
                            >
                              {copiedMsgId === msg.id ? (
                                <>
                                  <CheckIcon />
                                  <span>Copied</span>
                                </>
                              ) : (
                                <>
                                  <CopyIcon />
                                  <span>Copy</span>
                                </>
                              )}
                            </button>
                          )}
                        </div>
                      </div>

                      {msg.aiError && (
                        <div className="banner banner-warning" role="status">
                          <span>{msg.aiError}</span>
                        </div>
                      )}

                      {msg.isStreaming && !msg.content ? (
                        <div className="thinking-inline">
                          <span className="spinner" />
                          <span>
                            {msg.mode === "ai"
                              ? "Searching PDFs & generating reply…"
                              : "Searching PDFs…"}
                          </span>
                        </div>
                      ) : (
                        <p className="assistant-text">
                          {msg.content}
                          {msg.isStreaming && (
                            <span
                              className="stream-cursor"
                              aria-hidden="true"
                            />
                          )}
                        </p>
                      )}

                      {msg.hasAiAnswer &&
                        msg.usedFallbackContext &&
                        msg.answerSource !== "direct" && (
                          <p className="assistant-note">
                            No exact keywords matched — answered from contact or
                            opening excerpts below.
                          </p>
                        )}

                      {sources.length > 0 && (
                        <div className="sources-block">
                          <button
                            type="button"
                            className="sources-toggle"
                            aria-expanded={sourcesOpen}
                            onClick={() => toggleSourcesDrawer(msg.id)}
                          >
                            <span>
                              Sources ({sources.length}){" "}
                              {sourcesOpen ? "▲" : "▼"}
                            </span>
                            {!sourcesOpen && (
                              <span className="source-chips-inline">
                                {sources.slice(0, 3).map((src) => (
                                  <span
                                    key={`${msg.id}-chip-${src.chunk_id}`}
                                    className="source-mini-chip"
                                  >
                                    {src.filename} · p.{src.page_number}
                                  </span>
                                ))}
                              </span>
                            )}
                          </button>

                          {sourcesOpen && (
                            <div className="sources-list">
                              {sources.map((src, index) => {
                                const chunkKey = `${msg.id}-${src.chunk_id}`;
                                const isExpanded = expandedChunks.has(chunkKey);
                                const canExpand = Boolean(src.is_truncated);
                                const textToShow =
                                  canExpand && !isExpanded
                                    ? src.snippet || src.highlighted_content
                                    : src.highlighted_content;

                                return (
                                  <article
                                    key={chunkKey}
                                    className={`source-card${
                                      index === 0 ? " result-card-top" : ""
                                    }`}
                                  >
                                    <header className="result-card-header">
                                      <div className="result-source">
                                        <span className="rank-chip">
                                          #{index + 1}
                                        </span>
                                        {index === 0 && (
                                          <span className="best-match-badge">
                                            Best match
                                          </span>
                                        )}
                                        <span className="result-filename">
                                          {src.filename}
                                        </span>
                                        <span
                                          className="result-sep"
                                          aria-hidden="true"
                                        >
                                          ·
                                        </span>
                                        <span className="page-badge">
                                          Page {src.page_number}
                                        </span>
                                      </div>
                                      <div className="meta-right">
                                        {src.match_type &&
                                          src.match_type !== "fallback" && (
                                            <span
                                              className={`match-badge is-${src.match_type}`}
                                            >
                                              {src.match_type === "hybrid"
                                                ? "Hybrid"
                                                : src.match_type === "semantic"
                                                  ? "Semantic"
                                                  : "Keyword"}
                                            </span>
                                          )}
                                        {typeof src.semantic_score === "number" && (
                                          <span
                                            className="score-badge"
                                            title="Cosine similarity (nomic-embed-text)"
                                          >
                                            {Math.round(src.semantic_score * 100)}%
                                            sim
                                          </span>
                                        )}
                                        {typeof src.score === "number" &&
                                          src.score > 0 && (
                                            <span className="score-badge">
                                              FTS {src.score.toFixed(2)}
                                            </span>
                                          )}
                                      </div>
                                    </header>
                                    <p className="source-passage">
                                      {renderHighlightedText(
                                        textToShow,
                                        src.content
                                      )}
                                    </p>
                                    {canExpand && (
                                      <div className="result-card-footer">
                                        <button
                                          type="button"
                                          className="expand-toggle-btn"
                                          aria-expanded={isExpanded}
                                          onClick={() =>
                                            toggleChunkExpand(
                                              msg.id,
                                              src.chunk_id
                                            )
                                          }
                                        >
                                          {isExpanded
                                            ? "Show key excerpt only ▲"
                                            : "Show full passage ▼"}
                                        </button>
                                      </div>
                                    )}
                                  </article>
                                );
                              })}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  </div>
                );
              })
            )}

            <div ref={messagesEndRef} />
          </div>

          <form className="chat-composer" onSubmit={handleSubmit}>
            <div className="composer-row">
              <textarea
                rows={1}
                className="composer-input"
                aria-label="Ask a question about your PDFs"
                placeholder={
                  messages.length > 0
                    ? "Ask a follow-up question…"
                    : "Ask a question about your PDFs…"
                }
                value={draft}
                onChange={(event) => setDraft(event.target.value)}
                onKeyDown={handleComposerKeyDown}
              />
              {sending ? (
                <button
                  type="button"
                  className="composer-stop-btn"
                  onClick={stopStreaming}
                  aria-label="Stop generating"
                >
                  <StopIcon />
                  <span>Stop</span>
                </button>
              ) : (
                <button
                  type="submit"
                  className="composer-send-btn"
                  disabled={!draft.trim()}
                  aria-label="Send message"
                >
                  <SendIcon />
                  <span>Send</span>
                </button>
              )}
            </div>
            <p className="composer-hint">
              Enter to send · Shift+Enter for new line · Answers are grounded in
              your uploaded PDFs.
            </p>
          </form>
        </section>
      </main>
    </div>
  );
}
