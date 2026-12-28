"use client";

import React from "react";

// Matches short immutable source IDs like [S1] or legacy [HR_Policy.pdf, Page 1]
const INLINE_TOKEN_RE =
  /(\[S\d+\]|\[[^\[\]\n]+?,\s*Page\s+\d+\]|\*\*[^*\n]+\*\*|\*[^*\n]+\*|`[^`\n]+`)/g;

const SOURCE_ID_PARSE_RE = /^\[(S\d+)\]$/;
const CITATION_PARSE_RE = /^\[(.+?),\s*Page\s+(\d+)\]$/i;
const HEADING_RE = /^(#{1,3})\s+(.+)$/;
const UL_ITEM_RE = /^\s*(?:[-*•])\s+(.+)$/;
const OL_ITEM_RE = /^\s*\d+[.)]\s+(.+)$/;
const TABLE_SEP_RE = /^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?$/;

function findSourceById(sourceId, sources) {
  if (!Array.isArray(sources) || sources.length === 0) return null;
  const exact = sources.find(
    (s) => String(s.source_id || "").trim() === sourceId
  );
  if (exact) return exact;
  return null;
}

function findMatchingSource(filename, pageNum, sources) {
  if (!Array.isArray(sources) || sources.length === 0) return null;
  const targetName = filename.trim().toLowerCase();
  const targetPage = Number(pageNum);
  // Exact filename + page match only (no fuzzy substring collision).
  return (
    sources.find(
      (s) =>
        String(s.filename || "").trim().toLowerCase() === targetName &&
        Number(s.page_number) === targetPage
    ) || null
  );
}

function formatSourceLabel(src, { long = false } = {}) {
  if (!src) return "";
  if (src.deleted) return "Removed document";
  const pagePart = long ? `Page ${src.page_number}` : `p.${src.page_number}`;
  const clausePart = src.clause_number
    ? (long ? `Article ${src.clause_number}` : `Art. ${src.clause_number}`)
    : src.article_number
      ? (long ? `Article ${src.article_number}` : `Art. ${src.article_number}`)
      : "";
  return clausePart
    ? `${src.filename} · ${pagePart} · ${clausePart}`
    : `${src.filename} · ${pagePart}`;
}

export { formatSourceLabel };

function renderInline(text, sources, onCitationClick, keyPrefix) {
  if (!text) return null;
  const nodes = [];
  let lastIndex = 0;
  let tokenIdx = 0;

  INLINE_TOKEN_RE.lastIndex = 0;
  let match;
  while ((match = INLINE_TOKEN_RE.exec(text)) !== null) {
    if (match.index > lastIndex) {
      nodes.push(text.slice(lastIndex, match.index));
    }

    const token = match[0];
    const sidMatch = token.match(SOURCE_ID_PARSE_RE);
    const citeMatch = !sidMatch ? token.match(CITATION_PARSE_RE) : null;
    if (sidMatch) {
      const sid = sidMatch[1];
      const matched = findSourceById(sid, sources);
      if (matched) {
        const isDeleted = Boolean(matched.deleted);
        const label = formatSourceLabel(matched, { long: false });
        if (!isDeleted && onCitationClick) {
          nodes.push(
            <button
              key={`${keyPrefix}-c-${tokenIdx++}`}
              type="button"
              className="inline-cite-pill"
              title={`Jump to ${formatSourceLabel(matched, { long: true })}`}
              onClick={() => onCitationClick(matched)}
            >
              {label}
            </button>
          );
        } else {
          nodes.push(
            <span key={`${keyPrefix}-c-${tokenIdx++}`} className="inline-cite-pill is-static">
              {label}
            </span>
          );
        }
      }
      // Drop unsupported/unmatched [S99] tokens silently instead of rendering fake citations.
    } else if (citeMatch) {
      const fname = citeMatch[1].trim();
      const page = Number(citeMatch[2]);
      const matched = findMatchingSource(fname, page, sources);
      const label = `${fname} · p.${page}`;
      if (matched && !matched.deleted && onCitationClick) {
        nodes.push(
          <button
            key={`${keyPrefix}-c-${tokenIdx++}`}
            type="button"
            className="inline-cite-pill"
            title={`Jump to ${fname}, Page ${page}`}
            onClick={() => onCitationClick(matched)}
          >
            {label}
          </button>
        );
      } else {
        nodes.push(
          <span key={`${keyPrefix}-c-${tokenIdx++}`} className="inline-cite-pill is-static">
            {label}
          </span>
        );
      }
    } else if (token.startsWith("**") && token.endsWith("**")) {
      nodes.push(
        <strong key={`${keyPrefix}-b-${tokenIdx++}`}>
          {token.slice(2, -2)}
        </strong>
      );
    } else if (token.startsWith("*") && token.endsWith("*")) {
      nodes.push(
        <em key={`${keyPrefix}-i-${tokenIdx++}`}>{token.slice(1, -1)}</em>
      );
    } else if (token.startsWith("`") && token.endsWith("`")) {
      nodes.push(
        <code key={`${keyPrefix}-k-${tokenIdx++}`} className="md-code">
          {token.slice(1, -1)}
        </code>
      );
    } else {
      nodes.push(token);
    }

    lastIndex = match.index + token.length;
  }

  if (lastIndex < text.length) {
    nodes.push(text.slice(lastIndex));
  }
  return nodes;
}

function splitTableRow(line) {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((cell) => cell.trim());
}

/**
 * Lightweight, XSS-safe Markdown renderer (zero dangerouslySetInnerHTML).
 * Supports headings, bold, italic, inline code, bullet/numbered lists,
 * pipe tables, and clickable [filename, Page N] citation pills.
 */
export default function MarkdownMessage({ content, sources, onCitationClick, children }) {
  const raw = String(content || "");
  if (!raw) return children || null;

  const lines = raw.replace(/\r\n/g, "\n").split("\n");
  const blocks = [];
  let i = 0;
  let blockKey = 0;

  while (i < lines.length) {
    const line = lines[i];

    if (!line.trim()) {
      i++;
      continue;
    }

    // Markdown table
    if (
      line.includes("|") &&
      i + 1 < lines.length &&
      TABLE_SEP_RE.test(lines[i + 1].trim())
    ) {
      const headers = splitTableRow(line);
      i += 2;
      const bodyRows = [];
      while (i < lines.length && lines[i].trim() && lines[i].includes("|")) {
        bodyRows.push(splitTableRow(lines[i]));
        i++;
      }
      blocks.push(
        <div key={`tbl-${blockKey++}`} className="md-table-wrap">
          <table className="md-table">
            <thead>
              <tr>
                {headers.map((h, ci) => (
                  <th key={ci}>
                    {renderInline(h, sources, onCitationClick, `th-${blockKey}-${ci}`)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {bodyRows.map((row, ri) => (
                <tr key={ri}>
                  {headers.map((_, ci) => (
                    <td key={ci}>
                      {renderInline(
                        row[ci] || "",
                        sources,
                        onCitationClick,
                        `td-${blockKey}-${ri}-${ci}`
                      )}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
      continue;
    }

    // Headings
    const headingMatch = line.match(HEADING_RE);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const text = headingMatch[2].trim();
      const Tag = level === 1 ? "h3" : level === 2 ? "h4" : "h5";
      blocks.push(
        <Tag key={`h-${blockKey++}`} className="md-heading">
          {renderInline(text, sources, onCitationClick, `h-${blockKey}`)}
        </Tag>
      );
      i++;
      continue;
    }

    // Unordered list
    if (UL_ITEM_RE.test(line)) {
      const items = [];
      while (i < lines.length && UL_ITEM_RE.test(lines[i])) {
        items.push(lines[i].match(UL_ITEM_RE)[1]);
        i++;
      }
      blocks.push(
        <ul key={`ul-${blockKey++}`} className="md-list">
          {items.map((item, idx) => (
            <li key={idx}>
              {renderInline(item, sources, onCitationClick, `ul-${blockKey}-${idx}`)}
            </li>
          ))}
        </ul>
      );
      continue;
    }

    // Ordered list
    if (OL_ITEM_RE.test(line)) {
      const items = [];
      while (i < lines.length && OL_ITEM_RE.test(lines[i])) {
        items.push(lines[i].match(OL_ITEM_RE)[1]);
        i++;
      }
      blocks.push(
        <ol key={`ol-${blockKey++}`} className="md-list md-ol">
          {items.map((item, idx) => (
            <li key={idx}>
              {renderInline(item, sources, onCitationClick, `ol-${blockKey}-${idx}`)}
            </li>
          ))}
        </ol>
      );
      continue;
    }

    // Paragraph (collect consecutive non-special lines)
    const paraLines = [line];
    i++;
    while (
      i < lines.length &&
      lines[i].trim() &&
      !HEADING_RE.test(lines[i]) &&
      !UL_ITEM_RE.test(lines[i]) &&
      !OL_ITEM_RE.test(lines[i]) &&
      !(
        lines[i].includes("|") &&
        i + 1 < lines.length &&
        TABLE_SEP_RE.test(lines[i + 1].trim())
      )
    ) {
      paraLines.push(lines[i]);
      i++;
    }

    blocks.push(
      <p key={`p-${blockKey++}`} className="md-paragraph">
        {paraLines.map((pl, idx) => (
          <React.Fragment key={idx}>
            {idx > 0 && <br />}
            {renderInline(pl, sources, onCitationClick, `p-${blockKey}-${idx}`)}
          </React.Fragment>
        ))}
      </p>
    );
  }

  return (
    <div className="md-root">
      {blocks}
      {children}
    </div>
  );
}
