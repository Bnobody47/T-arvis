import { useState } from "react";
import { api } from "../lib/api";
import { formatFileSize, getFileType } from "../lib/format";
import { FileIcon, TrashIcon } from "./Icons";

const STATUS = {
  queued: "Waiting",
  processing: "Reading…",
  indexing: "Indexing…",
  partial: "Exact words only",
  failed: "Could not be read",
};

export default function DocumentItem({ doc, selected, onSelect, onRemove, onReprocess, onSummarize }) {
  const [confirming, setConfirming] = useState(false);
  const [removing, setRemoving] = useState(false);
  const type = getFileType(doc);
  const word = type === "docx" || type === "doc" ? " is-word" : "";
  const status = STATUS[doc.index_status];
  const needsHelp = doc.index_status === "partial" || doc.index_status === "failed";

  const remove = async () => {
    setRemoving(true);
    if (!(await onRemove(doc.id))) setRemoving(false);
  };

  return (
    <li className={`doc-item${selected ? " is-selected" : ""}`}>
      <div className="doc-item-row">
        <div className={`doc-icon${word}`}><FileIcon /></div>
        <button
          type="button"
          className="doc-meta-btn"
          aria-pressed={selected}
          disabled={doc.chunk_count === 0}
          title={selected ? "Click to search all documents" : `Ask only about ${doc.filename}`}
          onClick={() => onSelect(selected ? null : doc.id)}
        >
          <p className="doc-name" title={doc.filename}>{doc.filename}</p>
          <p className="doc-details">
            <span className={`type-chip${word}`}>{type.toUpperCase()}</span>{" "}
            {doc.page_count > 0 && `${doc.page_count} ${doc.page_count === 1 ? "page" : "pages"} · `}
            {formatFileSize(doc.file_size)}
          </p>
        </button>
        {doc.can_manage && !confirming && (
          <button type="button" className="icon-btn" title="Delete document" aria-label={`Delete ${doc.filename}`} onClick={() => setConfirming(true)}>
            <TrashIcon />
          </button>
        )}
      </div>

      {status && (
        <p className={`doc-status${needsHelp ? " needs-help" : ""}`} role="status">
          {!needsHelp && <span className="spinner spinner-sm" />}
          <span>{status}{needsHelp && doc.error_message ? `: ${doc.error_message}` : ""}</span>
        </p>
      )}
      {doc.extraction_warnings?.length > 0 && selected && (
        <p className="doc-status needs-help">{doc.extraction_warnings.join(" ")}</p>
      )}

      {(selected || needsHelp) && !confirming && (
        <div className="doc-actions">
          {doc.chunk_count > 0 && <button type="button" className="btn-xs" onClick={() => onSummarize(doc)}>Summarize</button>}
          {doc.has_original && <a className="btn-xs" href={api.originalUrl(doc.id)}>Download</a>}
          {doc.can_manage && doc.has_original && (
            <button type="button" className="btn-xs" onClick={() => onReprocess(doc.id)}>Read again</button>
          )}
        </div>
      )}

      {confirming && (
        <div className="confirm-bar">
          <span>Remove this document?</span>
          <div className="confirm-actions">
            <button type="button" className="btn-xs" disabled={removing} onClick={() => setConfirming(false)}>Cancel</button>
            <button type="button" className="btn-xs danger" disabled={removing} onClick={remove}>
              {removing ? "Deleting…" : "Delete"}
            </button>
          </div>
        </div>
      )}
    </li>
  );
}
