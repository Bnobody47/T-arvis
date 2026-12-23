"use client";

import { useCallback, useEffect, useRef, useState } from "react";

const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"
).replace(/\/+$/, "");

const MAX_FILE_SIZE_MB = 25;
const MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024;
const HL_START = "[[HL]]";
const HL_END = "[[/HL]]";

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
      // Unclosed marker — emit remaining text literally rather than dropping it.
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

function SearchIcon({ size = 18 }) {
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
      <circle cx="11" cy="11" r="8" />
      <line x1="21" y1="21" x2="16.65" y2="16.65" />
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

  const [backendStatus, setBackendStatus] = useState("checking"); // checking | online | offline
  const [searchMode, setSearchMode] = useState("keyword");
  const [aiStatus, setAiStatus] = useState(null);
  const [useAi, setUseAi] = useState(false);

  const [documents, setDocuments] = useState([]);
  const [loadingDocs, setLoadingDocs] = useState(true);
  const [docsError, setDocsError] = useState("");

  const [isDragActive, setIsDragActive] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadingName, setUploadingName] = useState("");
  const [uploadError, setUploadError] = useState("");
  const [uploadSuccess, setUploadSuccess] = useState("");

  const [confirmDeleteId, setConfirmDeleteId] = useState(null);
  const [deletingId, setDeletingId] = useState(null);

  const [query, setQuery] = useState("");
  const [lastQuery, setLastQuery] = useState("");
  const [aiAnswer, setAiAnswer] = useState(null);
  const [aiModel, setAiModel] = useState("");
  const [aiError, setAiError] = useState("");
  const [results, setResults] = useState([]);
  const [expandedIds, setExpandedIds] = useState(() => new Set());
  const [hasSearched, setHasSearched] = useState(false);
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState("");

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
            if (aiData?.model) setAiModel(aiData.model);
          }
        } catch {
          setAiStatus(null);
        }
      } else {
        setAiStatus(null);
      }
    } catch {
      setBackendStatus("offline");
    }
  }, []);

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

  const handleUploadFile = useCallback(
    async (file) => {
      if (!file || uploading) return;

      setUploadError("");
      setUploadSuccess("");

      // Client-side pre-validation before hitting the API
      if (!file.name.toLowerCase().endsWith(".pdf")) {
        setUploadError("Only PDF files (.pdf) are allowed.");
        return;
      }
      if (file.size === 0) {
        setUploadError("The selected PDF file is empty.");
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
          }.`
        );
        setBackendStatus("online");
        await fetchDocuments();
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
      setResults((prev) =>
        prev.filter((item) => item.document_id !== documentId)
      );
      setConfirmDeleteId(null);
    } catch {
      setDocsError(
        `Unable to reach the backend at ${API_BASE_URL}. Make sure FastAPI is running.`
      );
      setBackendStatus("offline");
    } finally {
      setDeletingId(null);
    }
  };

  const handleSearch = async (event) => {
    event.preventDefault();
    const trimmed = query.trim();
    if (!trimmed) {
      setSearchError("Enter at least one word to search.");
      return;
    }

    setSearching(true);
    setSearchError("");
    setAiAnswer(null);
    setAiError("");
    setExpandedIds(new Set());
    setHasSearched(true);
    setLastQuery(trimmed);

    try {
      const payload = { query: trimmed };
      if (searchMode === "ai") {
        payload.use_ai = useAi;
      }
      const response = await fetch(`${API_BASE_URL}/search`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!response.ok) {
        const message = await extractErrorMessage(
          response,
          "Search request failed."
        );
        setSearchError(message);
        setResults([]);
        return;
      }

      const data = await response.json();
      setResults(Array.isArray(data?.results) ? data.results : []);
      setAiAnswer(typeof data?.answer === "string" ? data.answer : null);
      setAiError(typeof data?.ai_error === "string" ? data.ai_error : "");
      if (data?.model) setAiModel(data.model);
      setBackendStatus("online");
    } catch {
      setSearchError(
        `Unable to reach the backend at ${API_BASE_URL}. Make sure FastAPI is running.`
      );
      setResults([]);
      setBackendStatus("offline");
    } finally {
      setSearching(false);
    }
  };

  const clearSearch = () => {
    setQuery("");
    setLastQuery("");
    setAiAnswer(null);
    setAiError("");
    setResults([]);
    setExpandedIds(new Set());
    setHasSearched(false);
    setSearchError("");
  };

  const toggleExpanded = (chunkId) => {
    setExpandedIds((prev) => {
      const next = new Set(prev);
      if (next.has(chunkId)) {
        next.delete(chunkId);
      } else {
        next.add(chunkId);
      }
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
              <h1 className="brand-title">T-arvis PDF Search</h1>
              <p className="brand-subtitle">
                Fast, deterministic search powered by PostgreSQL Full-Text Search
              </p>
            </div>
          </div>

          <div className="topbar-badges">
            <span className="pill pill-mode">
              Mode:{" "}
              {searchMode === "ai"
                ? `FTS + Ollama${aiModel ? ` · ${aiModel}` : ""}`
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

      <main className="workspace">
        {/* Left Panel: PDF Management */}
        <aside className="panel sidebar-panel" aria-label="PDF management">
          <div className="panel-header">
            <h2 className="panel-title">Documents</h2>
            <span className="count-badge">{documents.length}</span>
          </div>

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
              accept=".pdf,application/pdf"
              className="dropzone-input"
              onChange={handleFileInputChange}
              disabled={uploading}
            />
            <div className="dropzone-icon">
              {uploading ? <span className="spinner" /> : <UploadIcon />}
            </div>
            {uploading ? (
              <>
                <p className="dropzone-primary">Indexing PDF…</p>
                <p className="dropzone-hint">{uploadingName}</p>
              </>
            ) : (
              <>
                <p className="dropzone-primary">
                  Drop a PDF here or <span>browse</span>
                </p>
                <p className="dropzone-hint">
                  PDF only · up to {MAX_FILE_SIZE_MB} MB · selectable text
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
                <strong>No PDFs uploaded yet</strong>
                Upload a PDF above to extract and index its text for instant
                keyword search.
              </div>
            ) : (
              <ul className="doc-list">
                {documents.map((doc) => {
                  const isConfirming = confirmDeleteId === doc.id;
                  const isDeleting = deletingId === doc.id;
                  return (
                    <li key={doc.id} className="doc-item">
                      <div className="doc-item-row">
                        <div className="doc-icon">
                          <FileIcon />
                        </div>
                        <div className="doc-meta">
                          <p className="doc-name" title={doc.filename}>
                            {doc.filename}
                          </p>
                          <p className="doc-details">
                            {doc.page_count}{" "}
                            {doc.page_count === 1 ? "page" : "pages"} ·{" "}
                            {formatFileSize(doc.file_size)}
                            {typeof doc.chunk_count === "number"
                              ? ` · ${doc.chunk_count} chunks`
                              : ""}
                          </p>
                        </div>
                        {!isConfirming && (
                          <button
                            type="button"
                            className="icon-btn"
                            title="Delete PDF"
                            aria-label={`Delete ${doc.filename}`}
                            onClick={() => setConfirmDeleteId(doc.id)}
                          >
                            <TrashIcon />
                          </button>
                        )}
                      </div>

                      {isConfirming && (
                        <div className="confirm-bar">
                          <span>Remove this PDF?</span>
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

        {/* Right Panel: Search & Results */}
        <section className="search-column" aria-label="Search and results">
          <div className="panel search-card">
            <form className="search-form" onSubmit={handleSearch}>
              <div className="search-input-wrap">
                <span className="search-leading-icon">
                  <SearchIcon size={18} />
                </span>
                <input
                  type="text"
                  className="search-input"
                  aria-label="Search PDF passages"
                  placeholder="Ask a question or enter keywords (e.g., how many days of annual leave)"
                  value={query}
                  onChange={(event) => setQuery(event.target.value)}
                />
                {query && (
                  <button
                    type="button"
                    className="clear-input-btn"
                    aria-label="Clear search"
                    onClick={clearSearch}
                  >
                    ×
                  </button>
                )}
              </div>
              <button
                type="submit"
                className="search-submit-btn"
                disabled={searching}
              >
                {searching ? (
                  <>
                    <span className="spinner" />
                    Searching…
                  </>
                ) : (
                  "Search"
                )}
              </button>
            </form>
            <div className="search-meta-row">
              <p className="search-helper">
                {searchMode === "ai" && useAi
                  ? "Finds matching PDF excerpts with PostgreSQL FTS, then asks local Ollama to write a short cited answer."
                  : "Extracts the best-matching sentence(s) directly from your PDFs with matched word forms highlighted (no AI). Expand any card to read the full passage."}
              </p>
              {searchMode === "ai" && (
                <label className="ai-toggle">
                  <input
                    type="checkbox"
                    checked={useAi}
                    onChange={(event) => setUseAi(event.target.checked)}
                  />
                  <span>AI answer (Ollama)</span>
                </label>
              )}
            </div>
            {searchMode === "ai" && aiStatus?.ollama?.error && (
              <div className="banner banner-warning" role="status">
                <span>{aiStatus.ollama.error}</span>
              </div>
            )}
          </div>

          {searchError && (
            <div className="banner banner-error" role="alert">
              <span>{searchError}</span>
              <button
                type="button"
                className="banner-dismiss"
                aria-label="Dismiss search error"
                onClick={() => setSearchError("")}
              >
                ×
              </button>
            </div>
          )}

          {searching ? (
            <div className="results-list" aria-live="polite" aria-busy="true">
              {[0, 1, 2].map((idx) => (
                <div key={idx} className="skeleton-card">
                  <div className="skeleton-line short" />
                  <div className="skeleton-line" />
                  <div className="skeleton-line medium" />
                  <div className="skeleton-line" />
                </div>
              ))}
            </div>
          ) : !hasSearched ? (
            <div className="state-card">
              <div className="state-icon">
                <SearchIcon size={22} />
              </div>
              <h3 className="state-title">Search across your uploaded PDFs</h3>
              <p className="state-desc">
                {searchMode === "ai" && useAi
                  ? "Ask a question above to get a concise, cited answer from local Ollama backed by the exact highlighted PDF excerpts."
                  : "Enter keywords or a question above to extract the best-matching sentence(s) from the top 5 results with highlighted terms and exact page numbers. Expand any card to inspect the full passage."}
              </p>
            </div>
          ) : results.length === 0 && !searchError ? (
            <div className="state-card" role="status">
              <div className="state-icon">
                <SearchIcon size={22} />
              </div>
              <h3 className="state-title">No matching passages found</h3>
              <p className="state-desc">
                Try different keywords—keyword search matches words rather than
                synonyms.
              </p>
            </div>
          ) : results.length > 0 ? (
            <>
              {aiError && (
                <div className="banner banner-warning" role="status">
                  <span>{aiError} Showing matching PDF excerpts below.</span>
                </div>
              )}

              {aiAnswer && (
                <section className="ai-answer-card" aria-label="AI answer">
                  <div className="ai-answer-header">
                    <span className="ai-answer-title">Answer</span>
                    <span className="pill pill-mode">
                      Ollama{aiModel ? ` · ${aiModel}` : ""}
                    </span>
                  </div>
                  <p className="ai-answer-body">{aiAnswer}</p>
                  <p className="ai-answer-footnote">
                    Generated locally from the highlighted PDF excerpts below.
                    Always verify against the cited page.
                  </p>
                </section>
              )}

              <div className="results-header">
                <p className="results-summary">
                  {aiAnswer ? "Source excerpts — top " : "Showing top "}
                  <strong>
                    {results.length}{" "}
                    {results.length === 1 ? "passage" : "passages"}
                  </strong>{" "}
                  for “{lastQuery}”
                </p>
              </div>

              <div className="results-list">
                {results.map((result, index) => {
                  const isTopMatch = index === 0;
                  const isExpanded = expandedIds.has(result.chunk_id);
                  const canExpand = Boolean(result.is_truncated);
                  const textToShow =
                    canExpand && !isExpanded
                      ? result.snippet || result.highlighted_content
                      : result.highlighted_content;

                  return (
                    <article
                      key={result.chunk_id}
                      className={`result-card${
                        isTopMatch ? " result-card-top" : ""
                      }`}
                    >
                      <header className="result-card-header">
                        <div className="result-source">
                          <span className="rank-chip">#{index + 1}</span>
                          {isTopMatch && (
                            <span className="best-match-badge">Best match</span>
                          )}
                          <span className="result-filename">
                            {result.filename}
                          </span>
                          <span className="result-sep" aria-hidden="true">
                            ·
                          </span>
                          <span className="page-badge">
                            Page {result.page_number}
                          </span>
                        </div>
                        {typeof result.score === "number" && (
                          <span
                            className="score-badge"
                            title="PostgreSQL ts_rank_cd relevance score"
                          >
                            Score {result.score.toFixed(3)}
                          </span>
                        )}
                      </header>
                      <p className="result-passage">
                        {renderHighlightedText(textToShow, result.content)}
                      </p>
                      {canExpand && (
                        <div className="result-card-footer">
                          <button
                            type="button"
                            className="expand-toggle-btn"
                            aria-expanded={isExpanded}
                            onClick={() => toggleExpanded(result.chunk_id)}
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
            </>
          ) : null}
        </section>
      </main>
    </div>
  );
}
