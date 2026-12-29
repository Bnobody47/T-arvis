import { useRef, useState } from "react";
import Banner from "./Banner";
import DocumentItem from "./DocumentItem";
import { UploadIcon } from "./Icons";
import SummaryDialog from "./SummaryDialog";

export default function DocumentsPanel({ library, selectedId, onSelect, maxFileSizeMb, hybrid }) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);
  const [summaryOf, setSummaryOf] = useState(null);
  const uploading = Boolean(library.uploadLabel);
  const incomplete = hybrid && library.documents.some((d) => d.index_status === "partial");

  const drag = (active) => (event) => {
    event.preventDefault();
    setDragging(active && !uploading);
  };
  const remove = async (id) => {
    const removed = await library.remove(id);
    if (removed && id === selectedId) onSelect(null);
    return removed;
  };

  return (
    <>
      {incomplete && (
        <div className="vector-status-card">
          <div className="vector-status-info">
            <span className="vector-dot pending" />
            <span className="vector-status-text">Some files are not fully indexed</span>
          </div>
          <button type="button" className="btn-index" onClick={library.finishIndexing}>Update</button>
        </div>
      )}
      <button
        type="button"
        className={`dropzone${dragging ? " drag-active" : ""}${uploading ? " disabled" : ""}`}
        disabled={uploading}
        onClick={() => inputRef.current.click()}
        onDragOver={drag(true)}
        onDragLeave={drag(false)}
        onDrop={(event) => {
          drag(false)(event);
          library.upload(event.dataTransfer.files);
        }}
      >
        <span className="dropzone-icon">{uploading ? <span className="spinner" /> : <UploadIcon />}</span>
        <span className="dropzone-primary">{uploading ? "Adding files…" : <>Drop files or <span>browse</span></>}</span>
        <span className="dropzone-hint">{library.uploadLabel || `PDF or Word · up to ${maxFileSizeMb} MB each`}</span>
      </button>
      <input
        ref={inputRef}
        type="file"
        multiple
        hidden
        accept=".pdf,.docx,.doc"
        aria-label="Upload PDF or Word files"
        onChange={async (event) => {
          const input = event.target;
          await library.upload(input.files);
          input.value = "";
        }}
      />
      <Banner onDismiss={library.clearError}>{library.error}</Banner>
      <Banner kind="success" onDismiss={library.clearNotice}>{library.notice}</Banner>

      <div className="doc-section">
        {library.loading ? (
          <div className="empty-sidebar">Loading documents…</div>
        ) : library.documents.length === 0 ? (
          <div className="empty-sidebar">
            <strong>No documents yet</strong>
            Upload one or more PDF or Word files to get started.
          </div>
        ) : (
          <ul className="doc-list">
            {library.documents.map((doc) => (
              <DocumentItem
                key={doc.id}
                doc={doc}
                selected={doc.id === selectedId}
                onSelect={onSelect}
                onRemove={remove}
                onReprocess={library.reprocess}
                onSummarize={setSummaryOf}
              />
            ))}
          </ul>
        )}
      </div>
      {summaryOf && <SummaryDialog document={summaryOf} onClose={() => setSummaryOf(null)} />}
    </>
  );
}
