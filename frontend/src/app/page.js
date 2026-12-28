"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import MarkdownMessage, { formatSourceLabel } from "../components/MarkdownMessage";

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
  "Summarize this document",
  "What is the name, email, or phone number?",
  "ስሙ እና ስልክ ቁጥሩ ምንድን ነው?",
];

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
    nodes.push(
      <mark key={`hl-${keyIndex++}`} className="hl">
        {source.slice(contentStart, endIdx)}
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
    // Ignore non-JSON error bodies.
  }
  return fallback || `Request failed (${response.status}).`;
}

function UploadIcon() {
  return (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
      <polyline points="17 8 12 3 7 8" />
      <line x1="12" y1="3" x2="12" y2="15" />
    </svg>
  );
}

function FileIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
      <polyline points="14 2 14 8 20 8" />
      <line x1="16" y1="13" x2="8" y2="13" />
      <line x1="16" y1="17" x2="8" y2="17" />
    </svg>
  );
}

function ChatIcon({ size = 18 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />
    </svg>
  );
}

function SparkIcon() {
  return (
    <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M12 3l1.9 5.8a2 2 0 0 0 1.3 1.3L21 12l-5.8 1.9a2 2 0 0 0-1.3 1.3L12 21l-1.9-5.8a2 2 0 0 0-1.3-1.3L3 12l5.8-1.9a2 2 0 0 0 1.3-1.3L12 3z" />
    </svg>
  );
}

function SendIcon() {
  return (
    <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <line x1="22" y1="2" x2="11" y2="13" />
      <polygon points="22 2 15 22 11 13 2 9 22 2" />
    </svg>
  );
}

function StopIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <rect x="5" y="5" width="14" height="14" rx="2.5" />
    </svg>
  );
}

function CopyIcon() {
  return (
    <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <rect x="9" y="9" width="13" height="13" rx="2" ry="2" />
      <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
    </svg>
  );
}

function CheckIcon() {
  return (
    <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <polyline points="20 6 9 17 4 12" />
    </svg>
  );
}

function RefreshIcon() {
  return (
    <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <polyline points="23 4 23 10 17 10" />
      <path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10" />
    </svg>
  );
}

function PlusIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <line x1="12" y1="5" x2="12" y2="19" />
      <line x1="5" y1="12" x2="19" y2="12" />
    </svg>
  );
}

function SidebarIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <rect x="3" y="3" width="18" height="18" rx="2" />
      <line x1="9" y1="3" x2="9" y2="21" />
    </svg>
  );
}

function TrashIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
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
  const composerRef = useRef(null);
  const messagesEndRef = useRef(null);
  const nextMessageIdRef = useRef(1);
  const abortControllerRef = useRef(null);

  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [sidebarTab, setSidebarTab] = useState("docs"); // docs | chats

  const [backendStatus, setBackendStatus] = useState("checking");
  const [searchMode, setSearchMode] = useState("keyword");
  const [aiStatus, setAiStatus] = useState(null);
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

  const [conversations, setConversations] = useState([]);
  const [activeConvId, setActiveConvId] = useState(null);

  const [isDragActive, setIsDragActive] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadProgressLabel, setUploadProgressLabel] = useState("");
  const [uploadError, setUploadError] = useState("");
  const [uploadSuccess, setUploadSuccess] = useState("");

  const [confirmDeleteId, setConfirmDeleteId] = useState(null);
  const [deletingId, setDeletingId] = useState(null);

  const [draft, setDraft] = useState("");
  const [messages, setMessages] = useState([]);
  const [sending, setSending] = useState(false);
  const [openSourcesByMsg, setOpenSourcesByMsg] = useState(() => new Set());
  const [expandedChunks, setExpandedChunks] = useState(() => new Set());
  const [highlightedSourceKey, setHighlightedSourceKey] = useState(null);

  const fetchEmbedStats = useCallback(async () => {
    try {
      const resp = await fetch(`${API_BASE_URL}/embeddings/status`, {
        cache: "no-store",
      });
      if (resp.ok) {
        const data = await resp.json();
        setEmbedStats(data);
        setHybridEnabled(Boolean(data?.enabled));
      }
    } catch {
      // Non-blocking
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
        setDocsError(
          await extractErrorMessage(response, "Could not load documents.")
        );
        setBackendStatus("offline");
        return;
      }
      const data = await response.json();
      setDocuments(Array.isArray(data?.documents) ? data.documents : []);
      setBackendStatus("online");
    } catch {
      setDocsError(`Unable to reach ${API_BASE_URL}. Make sure the server is running.`);
      setBackendStatus("offline");
    } finally {
      setLoadingDocs(false);
    }
  }, []);

  const fetchConversations = useCallback(async () => {
    try {
      const resp = await fetch(`${API_BASE_URL}/conversations`, {
        cache: "no-store",
      });
      if (resp.ok) {
        const data = await resp.json();
        setConversations(Array.isArray(data?.conversations) ? data.conversations : []);
      }
    } catch {
      // Non-blocking
    }
  }, []);

  useEffect(() => {
    fetchHealth();
    fetchDocuments();
    fetchConversations();
  }, [fetchHealth, fetchDocuments, fetchConversations]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, sending]);

  // Auto-grow composer textarea
  useEffect(() => {
    const el = composerRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }, [draft]);

  // Ctrl+K / Cmd+K focuses the chat input
  useEffect(() => {
    const onKeyDown = (event) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        composerRef.current?.focus();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const handleUploadFiles = useCallback(
    async (fileList) => {
      const files = Array.from(fileList || []);
      if (files.length === 0 || uploading) return;

      setUploadError("");
      setUploadSuccess("");
      setUploading(true);

      const added = [];
      const errors = [];
      let lastWarning = "";

      try {
        for (let idx = 0; idx < files.length; idx++) {
          const file = files[idx];
          const label =
            files.length > 1
              ? `Adding ${idx + 1} of ${files.length}: ${file.name}`
              : `Adding ${file.name}…`;
          setUploadProgressLabel(label);

          const lowerName = file.name.toLowerCase();
          if (!SUPPORTED_EXTS.some((ext) => lowerName.endsWith(ext))) {
            errors.push(`${file.name}: unsupported type (use PDF or Word).`);
            continue;
          }
          if (file.size === 0) {
            errors.push(`${file.name}: file is empty.`);
            continue;
          }
          if (file.size > MAX_FILE_SIZE_BYTES) {
            errors.push(`${file.name}: exceeds ${MAX_FILE_SIZE_MB} MB.`);
            continue;
          }

          try {
            const formData = new FormData();
            formData.append("file", file);
            const response = await fetch(`${API_BASE_URL}/upload`, {
              method: "POST",
              body: formData,
            });
            if (!response.ok) {
              const msg = await extractErrorMessage(response, "Upload failed.");
              errors.push(`${file.name}: ${msg}`);
              continue;
            }
            const data = await response.json();
            const docName = data?.document?.filename || file.name;
            added.push(docName);
            if (data?.embedding_warning) {
              lastWarning = data.embedding_warning;
            }
            if (Array.isArray(data?.warnings) && data.warnings.length > 0) {
              lastWarning = lastWarning
                ? `${lastWarning} ${data.warnings.join(" ")}`
                : data.warnings.join(" ");
            }
          } catch {
            errors.push(`${file.name}: could not reach server.`);
            setBackendStatus("offline");
          }
        }

        if (added.length === 1) {
          setUploadSuccess(`Added “${added[0]}”.`);
        } else if (added.length > 1) {
          setUploadSuccess(`Added ${added.length} documents.`);
        }
        if (errors.length > 0) {
          setUploadError(errors.join(" "));
        }
        if (lastWarning) {
          setIndexMessage(lastWarning);
        }
        setBackendStatus("online");
        await Promise.all([fetchDocuments(), fetchEmbedStats()]);
      } finally {
        setUploading(false);
        setUploadProgressLabel("");
        if (fileInputRef.current) {
          fileInputRef.current.value = "";
        }
      }
    },
    [fetchDocuments, fetchEmbedStats, uploading]
  );

  const handleFileInputChange = (event) => {
    if (event.target.files?.length) {
      handleUploadFiles(event.target.files);
    }
  };

  const handleDrop = (event) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragActive(false);
    if (event.dataTransfer?.files?.length) {
      handleUploadFiles(event.dataTransfer.files);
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
        setDocsError(
          await extractErrorMessage(response, "Could not delete document.")
        );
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
      setDocsError(`Unable to reach ${API_BASE_URL}.`);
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
        setUploadError(
          await extractErrorMessage(resp, "Could not finish indexing.")
        );
        return;
      }
      const data = await resp.json();
      setEmbedStats({ enabled: true, ...data });
      setIndexMessage("Documents are up to date.");
    } catch {
      setUploadError(`Unable to reach ${API_BASE_URL}.`);
    } finally {
      setIndexingVectors(false);
    }
  };

  const handleOpenConversation = async (convId) => {
    if (sending) return;
    try {
      const resp = await fetch(`${API_BASE_URL}/conversations/${convId}`, {
        cache: "no-store",
      });
      if (!resp.ok) return;
      const data = await resp.json();
      setActiveConvId(convId);
      setSelectedDocId(data.document_id ?? null);
      const loaded = (data.messages || []).map((m) => ({
        id: `db-${m.id}`,
        role: m.role,
        mode: m.mode || "ai",
        content: m.content,
        hasAiAnswer: m.role === "assistant" && m.mode === "ai" && !m.ai_error,
        aiError: m.ai_error || "",
        sources: Array.isArray(m.sources) ? m.sources : [],
        isStreaming: false,
      }));
      setMessages(loaded);
      setOpenSourcesByMsg(new Set());
      setExpandedChunks(new Set());
    } catch {
      // Ignore transient load error
    }
  };

  const handleDeleteConversation = async (convId) => {
    try {
      const resp = await fetch(`${API_BASE_URL}/conversations/${convId}`, {
        method: "DELETE",
      });
      if (!resp.ok) return;
      setConversations((prev) => prev.filter((c) => c.id !== convId));
      if (activeConvId === convId) {
        setActiveConvId(null);
        setMessages([]);
        setOpenSourcesByMsg(new Set());
        setExpandedChunks(new Set());
      }
    } catch {
      // Ignore
    }
  };

  const handleNewChat = () => {
    if (sending) return;
    setActiveConvId(null);
    setMessages([]);
    setOpenSourcesByMsg(new Set());
    setExpandedChunks(new Set());
    setDraft("");
    composerRef.current?.focus();
  };

  const ensureConversation = useCallback(async () => {
    if (activeConvId !== null) return activeConvId;
    try {
      const resp = await fetch(`${API_BASE_URL}/conversations`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: "New chat",
          document_id: selectedDocId,
        }),
      });
      if (resp.ok) {
        const data = await resp.json();
        const convId = data?.conversation?.id ?? null;
        if (convId !== null) {
          setActiveConvId(convId);
          return convId;
        }
      }
    } catch {
      // Continue chat without persistence if unavailable
    }
    return null;
  }, [activeConvId, selectedDocId]);

  const handleCopyAnswer = async (msgId, text) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedMsgId(msgId);
      setTimeout(() => {
        setCopiedMsgId((prev) => (prev === msgId ? null : prev));
      }, 1600);
    } catch {
      // Clipboard unavailable
    }
  };

  const handleCitationClick = (msgId, src) => {
    const key = `${msgId}-${src.chunk_id}`;
    setOpenSourcesByMsg((prev) => {
      const next = new Set(prev);
      next.add(msgId);
      return next;
    });
    setHighlightedSourceKey(key);
    setTimeout(() => {
      const el = document.getElementById(`src-${key}`);
      el?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }, 60);
    setTimeout(() => {
      setHighlightedSourceKey((prev) => (prev === key ? null : prev));
    }, 2000);
  };

  const stopStreaming = useCallback(() => {
    abortControllerRef.current?.abort();
  }, []);

  const sendMessage = useCallback(
    async (rawQuestion, options = {}) => {
      const { skipUserBubble = false, baseMessages = null } = options;
      const question = (rawQuestion ?? draft).trim();
      if (!question || sending) return;

      const workingMessages = baseMessages ?? messages;
      const userMsgId = nextMessageIdRef.current++;
      const assistantMsgId = nextMessageIdRef.current++;

      const historyPayload = workingMessages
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

      setMessages((prev) => {
        const base = baseMessages ?? prev;
        const next = skipUserBubble
          ? [...base]
          : [...base, { id: userMsgId, role: "user", content: question }];
        next.push({
          id: assistantMsgId,
          role: "assistant",
          mode: searchMode === "ai" && useAi ? "ai" : "keyword",
          content: "",
          hasAiAnswer: false,
          aiError: "",
          sources: [],
          isStreaming: true,
        });
        return next;
      });
      if (!skipUserBubble) {
        setDraft("");
      }
      setSending(true);

      const updateAssistant = (updater) => {
        setMessages((prev) =>
          prev.map((msg) => (msg.id === assistantMsgId ? updater(msg) : msg))
        );
      };

      const convId = await ensureConversation();

      try {
        const payload = {
          query: question,
          skip_save_user: Boolean(skipUserBubble),
        };
        if (convId !== null) {
          payload.conversation_id = convId;
        }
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
            const rawWarn = event.retrieval_warning || "";
            let friendlyWarning = "";
            if (rawWarn === "embeddings_missing") {
              friendlyWarning = "Documents are not fully indexed yet — showing direct word matches.";
            } else if (rawWarn === "embedding_model_mismatch") {
              friendlyWarning = "Search index uses an older embedding model — update indexing in Documents.";
            } else if (rawWarn.startsWith("partial_embeddings")) {
              friendlyWarning = "Some documents are still being indexed — showing available matches.";
            } else if (rawWarn === "embedding_unavailable") {
              friendlyWarning = "Semantic search is temporarily offline — showing direct word matches.";
            }

            updateAssistant((msg) => ({
              ...msg,
              mode: metaMode,
              sources,
              scopedFilename: event.scoped_filename || "",
              retrievalWarning: friendlyWarning,
              content:
                metaMode === "keyword"
                  ? sources.length > 0
                    ? `Found ${sources.length} matching ${
                        sources.length === 1 ? "passage" : "passages"
                      }.`
                    : "No matching passages found. Try different keywords."
                  : msg.content,
            }));

            if (sources.length > 0 && metaMode !== "ai") {
              setOpenSourcesByMsg((prev) => {
                const next = new Set(prev);
                next.add(assistantMsgId);
                return next;
              });
            }
          } else if (event.type === "token" && typeof event.text === "string") {
            streamedText += event.text;
            updateAssistant((msg) => ({
              ...msg,
              hasAiAnswer: true,
              content: streamedText,
            }));
          } else if (event.type === "error" && typeof event.error === "string") {
            updateAssistant((msg) => ({
              ...msg,
              aiError: event.error,
              content:
                streamedText ||
                (metaSourcesCount > 0
                  ? "Could not generate an answer right now — here are the matching passages."
                  : event.error),
            }));
            if (metaSourcesCount > 0) {
              setOpenSourcesByMsg((prev) => {
                const next = new Set(prev);
                next.add(assistantMsgId);
                return next;
              });
            }
          } else if (event.type === "done" && event.usage?.incomplete) {
            updateAssistant((msg) => ({
              ...msg,
              incomplete: true,
            }));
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

        updateAssistant((msg) => ({
          ...msg,
          isStreaming: false,
        }));
        setBackendStatus("online");
        fetchConversations();
      } catch (err) {
        if (err?.name === "AbortError") {
          updateAssistant((msg) => ({
            ...msg,
            isStreaming: false,
            content: msg.content || "Stopped.",
          }));
          return;
        }
        updateAssistant((msg) => ({
          ...msg,
          content: `Unable to reach ${API_BASE_URL}. Make sure the server is running.`,
          isError: true,
          isStreaming: false,
        }));
        setBackendStatus("offline");
      } finally {
        abortControllerRef.current = null;
        setSending(false);
      }
    },
    [
      draft,
      ensureConversation,
      fetchConversations,
      messages,
      searchMode,
      selectedDocId,
      sending,
      useAi,
    ]
  );

  const handleRegenerate = () => {
    if (sending || messages.length < 2) return;
    const lastIdx = messages.length - 1;
    if (messages[lastIdx]?.role !== "assistant") return;
    const prevUserMsg = [...messages.slice(0, lastIdx)]
      .reverse()
      .find((m) => m.role === "user");
    if (!prevUserMsg) return;
    const trimmed = messages.slice(0, lastIdx);
    sendMessage(prevUserMsg.content, {
      skipUserBubble: true,
      baseMessages: trimmed,
    });
  };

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

  const selectedDocObj =
    selectedDocId !== null
      ? documents.find((d) => d.id === selectedDocId) || null
      : null;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <button
              type="button"
              className="icon-btn sidebar-toggle-btn"
              title={sidebarOpen ? "Hide sidebar" : "Show sidebar"}
              aria-label={sidebarOpen ? "Hide sidebar" : "Show sidebar"}
              onClick={() => setSidebarOpen((prev) => !prev)}
            >
              <SidebarIcon />
            </button>
            <div className="brand-mark" aria-hidden="true">
              T
            </div>
            <div>
              <h1 className="brand-title">T-arvis</h1>
              <p className="brand-subtitle">Ask your documents</p>
            </div>
          </div>

          <div className="topbar-badges">
            <span className="pill status-pill">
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
                ? "Connected"
                : backendStatus === "offline"
                  ? "Offline"
                  : "Connecting"}
            </span>
          </div>
        </div>
      </header>

      <main className={`workspace${sidebarOpen ? "" : " sidebar-collapsed"}`}>
        {sidebarOpen && (
          <aside className="panel sidebar-panel" aria-label="Documents and chats">
            <div className="sidebar-tabs" role="tablist">
              <button
                type="button"
                role="tab"
                aria-selected={sidebarTab === "docs"}
                className={`sidebar-tab${sidebarTab === "docs" ? " is-active" : ""}`}
                onClick={() => setSidebarTab("docs")}
              >
                Documents
                <span className="tab-count">{documents.length}</span>
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={sidebarTab === "chats"}
                className={`sidebar-tab${sidebarTab === "chats" ? " is-active" : ""}`}
                onClick={() => setSidebarTab("chats")}
              >
                Chats
                <span className="tab-count">{conversations.length}</span>
              </button>
            </div>

            {sidebarTab === "docs" ? (
              <>
                {hybridEnabled && embedStats && embedStats.missing_chunks > 0 && (
                  <div className="vector-status-card">
                    <div className="vector-status-info">
                      <span className="vector-dot pending" />
                      <span className="vector-status-text">
                        Finish indexing files
                      </span>
                    </div>
                    <button
                      type="button"
                      className="btn-index"
                      onClick={handleBackfillVectors}
                      disabled={indexingVectors}
                    >
                      {indexingVectors ? (
                        <>
                          <span className="spinner spinner-sm" />
                          Updating
                        </>
                      ) : (
                        "Update"
                      )}
                    </button>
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
                  aria-label="Upload PDF or Word files"
                  className={`dropzone${isDragActive ? " drag-active" : ""}${
                    uploading ? " disabled" : ""
                  }`}
                  onClick={() => {
                    if (!uploading) fileInputRef.current?.click();
                  }}
                  onKeyDown={(event) => {
                    if (
                      !uploading &&
                      (event.key === "Enter" || event.key === " ")
                    ) {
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
                    multiple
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
                      <p className="dropzone-primary">Adding files…</p>
                      <p className="dropzone-hint">{uploadProgressLabel}</p>
                    </>
                  ) : (
                    <>
                      <p className="dropzone-primary">
                        Drop files or <span>browse</span>
                      </p>
                      <p className="dropzone-hint">
                        PDF or Word · up to {MAX_FILE_SIZE_MB} MB each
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
                      <strong>No documents yet</strong>
                      Upload one or more PDF or Word files to get started.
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
                              <div
                                className={`doc-icon${isWord ? " is-word" : ""}`}
                              >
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
                                    className={`type-chip${
                                      isWord ? " is-word" : ""
                                    }`}
                                  >
                                    {ftype.toUpperCase()}
                                  </span>{" "}
                                  {doc.page_count}{" "}
                                  {doc.page_count === 1 ? "page" : "pages"} ·{" "}
                                  {formatFileSize(doc.file_size)}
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
              </>
            ) : (
              <div className="doc-section">
                <button
                  type="button"
                  className="new-chat-btn"
                  onClick={handleNewChat}
                  disabled={sending}
                >
                  <PlusIcon />
                  <span>New chat</span>
                </button>

                {conversations.length === 0 ? (
                  <div className="empty-sidebar">
                    <strong>No saved chats yet</strong>
                    Ask a question to start your first conversation.
                  </div>
                ) : (
                  <ul className="doc-list">
                    {conversations.map((conv) => {
                      const isActive = activeConvId === conv.id;
                      return (
                        <li
                          key={conv.id}
                          className={`doc-item chat-history-item${
                            isActive ? " is-selected" : ""
                          }`}
                        >
                          <div className="doc-item-row">
                            <button
                              type="button"
                              className="doc-meta-btn"
                              onClick={() => handleOpenConversation(conv.id)}
                            >
                              <p className="doc-name" title={conv.title}>
                                {conv.title}
                              </p>
                              <p className="doc-details">
                                {conv.message_count}{" "}
                                {conv.message_count === 1
                                  ? "message"
                                  : "messages"}
                              </p>
                            </button>
                            <button
                              type="button"
                              className="icon-btn"
                              title="Delete chat"
                              aria-label={`Delete chat ${conv.title}`}
                              onClick={() => handleDeleteConversation(conv.id)}
                            >
                              <TrashIcon />
                            </button>
                          </div>
                        </li>
                      );
                    })}
                  </ul>
                )}
              </div>
            )}
          </aside>
        )}

        {/* Right Panel: Chat */}
        <section className="panel chat-panel" aria-label="Chat">
          <div className="chat-header">
            <div className="chat-header-title">
              <ChatIcon size={17} />
              <span>Chat</span>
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
                  <option value="all">All documents</option>
                  {documents.map((doc) => (
                    <option key={doc.id} value={String(doc.id)}>
                      {doc.filename}
                    </option>
                  ))}
                </select>
              )}
              {searchMode === "ai" && (
                <div
                  className="segmented-toggle"
                  role="group"
                  aria-label="Search mode"
                >
                  <button
                    type="button"
                    className={`seg-btn${useAi ? " is-active" : ""}`}
                    onClick={() => setUseAi(true)}
                  >
                    <SparkIcon />
                    <span>Smart</span>
                  </button>
                  <button
                    type="button"
                    className={`seg-btn${!useAi ? " is-active" : ""}`}
                    onClick={() => setUseAi(false)}
                  >
                    Exact
                  </button>
                </div>
              )}
              {messages.length > 0 && (
                <button
                  type="button"
                  className="btn-xs"
                  onClick={handleNewChat}
                  disabled={sending}
                >
                  New chat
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
                  <SparkIcon />
                </div>
                <h2 className="state-title">What would you like to know?</h2>
                <p className="state-desc">
                  Ask a question about your documents in English or አማርኛ.
                </p>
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
              messages.map((msg, msgIndex) => {
                if (msg.role === "user") {
                  return (
                    <div key={msg.id} className="chat-row chat-row-user">
                      <div className="chat-bubble chat-bubble-user">
                        {msg.content}
                      </div>
                    </div>
                  );
                }

                const rawSources = Array.isArray(msg.sources) ? msg.sources : [];
                const seenSrcKeys = new Set();
                const sources = rawSources.filter((src) => {
                  const dk = `${src.document_id ?? src.filename}:${src.page_number}:${src.clause_number ?? src.chunk_id}`;
                  if (seenSrcKeys.has(dk)) return false;
                  seenSrcKeys.add(dk);
                  return true;
                });
                const sourcesOpen = openSourcesByMsg.has(msg.id);
                const isLastAssistant = msgIndex === messages.length - 1;

                return (
                  <div key={msg.id} className="chat-row chat-row-assistant">
                    <div
                      className={`chat-bubble chat-bubble-assistant${
                        msg.isError ? " is-error" : ""
                      }`}
                    >
                      <div className="assistant-meta">
                        <span className="assistant-label">
                          <SparkIcon /> T-arvis
                        </span>
                        <div className="meta-right">
                          {isLastAssistant &&
                            !msg.isStreaming &&
                            !sending &&
                            messages.length >= 2 && (
                              <button
                                type="button"
                                className="copy-btn"
                                title="Regenerate answer"
                                aria-label="Regenerate answer"
                                onClick={handleRegenerate}
                              >
                                <RefreshIcon />
                                <span>Retry</span>
                              </button>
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

                      {msg.scopedFilename && (
                        <div className="source-chips-inline" style={{ marginBottom: 6 }}>
                          <span className="source-mini-chip">
                            Searched in: {msg.scopedFilename}
                          </span>
                        </div>
                      )}

                      {msg.retrievalWarning && (
                        <div className="banner banner-warning" role="status">
                          <span>{msg.retrievalWarning}</span>
                        </div>
                      )}

                      {msg.aiError && (
                        <div className="banner banner-warning" role="status">
                          <span>{msg.aiError}</span>
                        </div>
                      )}

                      {msg.incomplete && !msg.aiError && (
                        <div className="banner banner-warning" role="status">
                          <span>This response may be incomplete. Try asking for one section at a time.</span>
                        </div>
                      )}

                      {msg.isStreaming && !msg.content ? (
                        <div className="thinking-inline">
                          <span className="spinner" />
                          <span>Thinking…</span>
                        </div>
                      ) : (
                        <MarkdownMessage
                          content={msg.content}
                          sources={sources}
                          onCitationClick={(src) =>
                            handleCitationClick(msg.id, src)
                          }
                        >
                          {msg.isStreaming && (
                            <span
                              className="stream-cursor"
                              aria-hidden="true"
                            />
                          )}
                        </MarkdownMessage>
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
                                    {formatSourceLabel(src, { long: false })}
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
                                const isHighlighted =
                                  highlightedSourceKey === chunkKey;
                                const canExpand = Boolean(src.is_truncated);
                                const textToShow =
                                  canExpand && !isExpanded
                                    ? src.snippet || src.highlighted_content
                                    : src.highlighted_content;

                                return (
                                  <article
                                    id={`src-${chunkKey}`}
                                    key={chunkKey}
                                    className={`source-card${
                                      index === 0 ? " result-card-top" : ""
                                    }${isHighlighted ? " is-pulse" : ""}`}
                                  >
                                    <header className="result-card-header">
                                      <div className="result-source">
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
                                        {(src.clause_number || src.article_number) && (
                                          <>
                                            <span className="result-sep" aria-hidden="true">·</span>
                                            <span className="page-badge">
                                              Article {src.clause_number || src.article_number}
                                            </span>
                                          </>
                                        )}
                                      </div>
                                    </header>
                                    <p className="source-passage">
                                      {src.deleted
                                        ? "This document has been removed."
                                        : renderHighlightedText(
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
                                            ? "Show less"
                                            : "Show more"}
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
            {selectedDocObj && (
              <div className="active-filter-row">
                <span className="active-filter-chip">
                  <span>Searching only: {selectedDocObj.filename}</span>
                  <button
                    type="button"
                    aria-label="Clear document filter"
                    onClick={() => setSelectedDocId(null)}
                  >
                    ×
                  </button>
                </span>
              </div>
            )}
            <div className="composer-row">
              <textarea
                ref={composerRef}
                rows={1}
                className="composer-input"
                aria-label="Ask a question about your documents"
                placeholder={
                  messages.length > 0
                    ? "Ask a follow-up…"
                    : "Ask a question in English or አማርኛ…"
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
              Enter to send · Shift+Enter for new line · Ctrl+K to focus
            </p>
          </form>
        </section>
      </main>
    </div>
  );
}
