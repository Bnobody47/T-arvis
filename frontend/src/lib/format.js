const HL_START = "[[HL]]";
const HL_END = "[[/HL]]";

export function getFileType(docOrFilename) {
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

export function formatFileSize(bytes) {
  if (typeof bytes !== "number" || Number.isNaN(bytes)) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function renderHighlightedText(highlightedText, fallbackText) {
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
