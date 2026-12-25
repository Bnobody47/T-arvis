"""PDF validation, text extraction (PyMuPDF), and sentence-aware chunking.

Keeping parsing and chunking isolated here makes it straightforward to plug in
additional document parsers (DOCX, TXT, OCR) later without changing routes.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import PurePath
from typing import Any, Final

import fitz  # PyMuPDF

from config import CHUNK_OVERLAP, CHUNK_SIZE, MAX_FILE_SIZE_BYTES

PDF_MAGIC_BYTES: Final[bytes] = b"%PDF-"
EMPTY_PDF_MESSAGE: Final[str] = (
    "No selectable text found in this PDF. "
    "Scanned PDFs require OCR (coming in a later version)."
)

ETHIOPIC_RE = re.compile(r"[\u1200-\u137F\u1380-\u139F\u2D80-\u2DDF]")
_ETHIOPIC_PUNCT_RE = re.compile(r"[።፣፤፥፦፧፨፡]+")

_BULLET_LINE_RE = re.compile(r"^(?:[-*•▪◦●]|\d+[.)]|[A-Za-z][.)])\s+")
_SENTENCE_END_RE = re.compile(r"[.!?:;።፧]$")

_HL_TOKEN_RE = re.compile(r"\[\[HL\]\](.*?)\[\[/HL\]\]", re.DOTALL)
_HL_TAG_RE = re.compile(r"\[\[/?HL\]\]")
# Split on English sentence punctuation (.!?) or Ethiopic sentence enders (።፧).
_SENTENCE_BOUNDARY_RE = re.compile(
    r"((?:[.!?][\"')\]]*)|(?:[።፧][\"')\]]*))(\s+)(?=(?:\[\[HL\]\])?(?:[A-Z0-9\"'(\[]|[\u1200-\u137F]))"
)
_QUESTION_NUMERIC_RE = re.compile(
    r"(?:\b(?:how\s+many|how\s+much|how\s+long|how\s+often|number\s+of|percentage|percent|amount|when|date|deadline|duration)\b|ስንት|መቼ|ምን\s+ያህል|ቀናት|ብዛት)",
    re.IGNORECASE,
)


def contains_ethiopic(text: str) -> bool:
    """Return True if text contains any Ethiopic (Amharic/Ge'ez) characters."""
    return bool(ETHIOPIC_RE.search(text or ""))


def replace_ethiopic_punctuation(text: str, replacement: str = " ") -> str:
    """Replace Ethiopic punctuation marks (።፣፤፥፦፧፨፡) with whitespace for tokenization."""
    return _ETHIOPIC_PUNCT_RE.sub(replacement, text or "")


def ethiopic_morphology_regex(term: str) -> str:
    """Build a compact regex matching common Ethiopic final-vowel inflections.

    Example: 'ፈቃድ' -> 'ፈቃ[ደ-ዶ]' (matches ፈቃድ, ፈቃዱ, ፈቃዶች, ...)
             'ቤት'  -> 'ቤ[ተ-ቶ]'  (matches ቤት, ቤቱ, ቤቶች, ቤታችን, ...)
             'ስልክ' -> 'ስል[ከ-ኮ]' (matches ስልክ, ስልኩ, ስልኬ, ...)
    """
    if not term:
        return ""
    last = term[-1]
    cp = ord(last)
    # In Ethiopic Unicode, consonant rows are 8-slot blocks where offset % 8 == 5
    # is the 6th-order (sädis / vowelless) form (e.g. ድ, ት, ክ, ር, ን, ል, ም, ስ, ብ).
    if len(term) >= 2 and 0x1200 <= cp <= 0x1356 and ((cp - 0x1200) % 8) == 5:
        base = cp - 5
        return re.escape(term[:-1]) + f"[{chr(base)}-{chr(base + 6)}]"
    return re.escape(term)
_ABBREVIATIONS: Final[frozenset[str]] = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "sr",
        "jr",
        "vs",
        "etc",
        "e.g",
        "i.e",
        "fig",
        "no",
        "inc",
        "ltd",
        "st",
        "jan",
        "feb",
        "mar",
        "apr",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
        "approx",
        "dept",
    }
)


class PDFProcessingError(Exception):
    """Base exception carrying an HTTP status code and user-facing detail."""

    def __init__(self, detail: str, status_code: int = 400) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


class InvalidPDFError(PDFProcessingError):
    def __init__(self, detail: str) -> None:
        super().__init__(detail, status_code=400)


class FileTooLargeError(PDFProcessingError):
    def __init__(self, max_size_mb: int) -> None:
        super().__init__(
            f"File exceeds the maximum allowed size of {max_size_mb} MB.",
            status_code=413,
        )


class EmptyPDFTextError(PDFProcessingError):
    def __init__(self) -> None:
        super().__init__(EMPTY_PDF_MESSAGE, status_code=422)


def sanitize_filename(filename: str | None) -> str:
    """Strip directory components and control characters from an uploaded filename."""
    if not filename:
        return ""
    name = PurePath(filename.replace("\\", "/")).name
    name = re.sub(r"[\x00-\x1f\x7f]+", "", name).strip()
    return name


def compute_sha256(file_bytes: bytes) -> str:
    """Return lowercase SHA-256 hex digest for deduplication."""
    return hashlib.sha256(file_bytes).hexdigest()


def validate_pdf_extension(filename: str | None) -> str:
    """Ensure the filename is present and ends with .pdf (case-insensitive)."""
    safe_name = sanitize_filename(filename)
    if not safe_name or not safe_name.lower().endswith(".pdf"):
        raise InvalidPDFError("Only PDF files (.pdf) are allowed.")
    return safe_name


def validate_pdf_bytes(
    filename: str | None,
    file_bytes: bytes,
    max_size_bytes: int = MAX_FILE_SIZE_BYTES,
) -> str:
    """Validate extension, size, non-emptiness, and %PDF- magic header."""
    safe_name = validate_pdf_extension(filename)

    if len(file_bytes) > max_size_bytes:
        max_mb = max(1, max_size_bytes // (1024 * 1024))
        raise FileTooLargeError(max_mb)

    if not file_bytes:
        raise InvalidPDFError("The uploaded PDF file is empty.")

    if not file_bytes.startswith(PDF_MAGIC_BYTES):
        raise InvalidPDFError(
            "Invalid PDF file. The file contents do not start with a valid %PDF- header."
        )

    return safe_name


def normalize_page_text(raw_text: str) -> str:
    """Normalize excessive whitespace while preserving readable paragraphs and lists."""
    if not raw_text:
        return ""

    # PostgreSQL TEXT columns reject NUL bytes.
    text = raw_text.replace("\x00", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse horizontal whitespace (tabs, form feeds, non-breaking spaces, repeated spaces).
    text = re.sub(r"[ \t\f\v\u00a0]+", " ", text)

    paragraphs: list[str] = []
    current_lines: list[str] = []

    def _flush_paragraph() -> None:
        if not current_lines:
            return
        merged = current_lines[0]
        prev_line = current_lines[0]
        for line in current_lines[1:]:
            if (
                _BULLET_LINE_RE.match(line)
                or _is_standalone_heading(prev_line)
                or _is_standalone_heading(line)
            ):
                merged = f"{merged}\n{line}"
            elif _SENTENCE_END_RE.search(merged):
                merged = f"{merged} {line}"
            elif merged.endswith("-") and len(merged) >= 2 and merged[-2].isalpha() and line[0].islower():
                # Rejoin simple hyphenated line breaks produced by PDF layout.
                merged = merged[:-1] + line
            else:
                merged = f"{merged} {line}"
            prev_line = line
        paragraphs.append(merged.strip())
        current_lines.clear()

    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            _flush_paragraph()
        else:
            current_lines.append(line)

    _flush_paragraph()
    return "\n\n".join(paragraphs).strip()


def _find_best_split(text: str, start: int, end: int, chunk_size: int) -> int:
    """Choose a clean boundary near `end` without breaking words or sentences."""
    min_split = start + max(1, int(chunk_size * 0.5))
    window = text[min_split:end]

    # 1. Paragraph break
    idx = window.rfind("\n\n")
    if idx != -1:
        return min_split + idx

    # 2. Sentence ending (Latin or Ethiopic ። / ፧) followed by space or newline
    best_sentence = -1
    for sep in (". ", "? ", "! ", ".\n", "?\n", "!\n", "። ", "።\n", "፧ ", "፧\n"):
        pos = window.rfind(sep)
        if pos != -1:
            candidate = pos + 1  # Keep punctuation with the preceding chunk
            if candidate > best_sentence:
                best_sentence = candidate
    if best_sentence == -1:
        for sep in ("።", "፧"):
            pos = window.rfind(sep)
            if pos != -1:
                candidate = pos + 1
                if candidate > best_sentence:
                    best_sentence = candidate
    if best_sentence != -1:
        return min_split + best_sentence

    # 3. Line break
    idx = window.rfind("\n")
    if idx != -1:
        return min_split + idx

    # 4. Whitespace or Ethiopic word separator (፡)
    idx = max(window.rfind(" "), window.rfind("፡"))
    if idx != -1:
        return min_split + idx

    # 5. Fallback hard cut (e.g., an unbroken token longer than chunk_size)
    return end


def _snap_overlap_start(text: str, raw_start: int, floor_start: int, limit: int) -> int:
    """Advance overlap start to the beginning of a word when possible."""
    pos = max(raw_start, floor_start)
    if pos <= 0 or pos >= limit:
        return pos

    # Already right after whitespace or a newline.
    if text[pos - 1].isspace():
        while pos < limit and text[pos].isspace():
            pos += 1
        return pos

    # Advance past the partial word at `pos`.
    next_space = pos
    while next_space < limit and not text[next_space].isspace():
        next_space += 1
    while next_space < limit and text[next_space].isspace():
        next_space += 1

    # Only snap forward if it keeps meaningful overlap; otherwise keep raw_start.
    if next_space < limit:
        return next_space
    return pos


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split normalized text into overlapping chunks preferring sentence boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    total_len = len(cleaned)

    while start < total_len:
        end = start + chunk_size
        if end >= total_len:
            tail = cleaned[start:].strip()
            if tail:
                chunks.append(tail)
            break

        split_at = _find_best_split(cleaned, start, end, chunk_size)
        piece = cleaned[start:split_at].strip()
        if piece:
            chunks.append(piece)

        raw_next_start = max(split_at - chunk_overlap, start + 1)
        next_start = _snap_overlap_start(cleaned, raw_next_start, start + 1, split_at)
        if next_start <= start:
            next_start = split_at
        start = next_start

    return chunks


_STANDALONE_PAGE_NUM_RE = re.compile(
    r"^[\s\-–—\[\](]*(?:page\s*)?\d+(?:\s*(?:of|/)\s*\d+)?[\s\-–—\[\])]*$",
    re.IGNORECASE,
)
_NUMBERED_HEADING_RE = re.compile(
    r"^(?:\d+(?:\.\d+){1,3}\.?|\d+)\s+[A-Z\u1200-\u137F][^.?!።፧]{1,70}$"
)


def _is_standalone_heading(line: str) -> bool:
    """Return True if a single PDF line looks like a standalone section heading."""
    stripped = line.strip()
    if not (3 <= len(stripped) <= 72):
        return False
    if "|" in stripped or "@" in stripped:
        return False
    if _NUMBERED_HEADING_RE.match(stripped) and not _BULLET_LINE_RE.match(stripped):
        return True
    letters = [ch for ch in stripped if ch.isalpha()]
    if (
        letters
        and stripped.isupper()
        and len(stripped.split()) <= 7
        and not stripped.endswith((".", "?", "!"))
    ):
        return True
    if stripped.endswith(":") and len(stripped.split()) <= 6:
        return True
    return False


def _extract_page_text_with_tables(page: fitz.Page) -> str:
    """Extract PDF page text keeping detected tables as pipe-delimited rows in order."""
    detected_tables: list[Any] = []
    if hasattr(page, "find_tables"):
        try:
            finder = page.find_tables()
            if finder and finder.tables:
                detected_tables = [t for t in finder.tables if getattr(t, "bbox", None)]
        except Exception:
            detected_tables = []

    if not detected_tables:
        return page.get_text("text")

    items: list[tuple[float, str]] = []
    table_rects = [fitz.Rect(t.bbox) for t in detected_tables]

    # Collect body text blocks that do not overlap detected tables.
    try:
        blocks = page.get_text("blocks")
    except Exception:
        return page.get_text("text")

    for block in blocks:
        # block = (x0, y0, x1, y1, text, block_no, block_type)
        if len(block) < 7 or block[6] != 0:
            continue
        b_rect = fitz.Rect(block[:4])
        if any(b_rect.intersects(t_rect) and (b_rect & t_rect).get_area() > 0.35 * max(b_rect.get_area(), 1.0) for t_rect in table_rects):
            continue
        text = str(block[4]).strip()
        if text:
            items.append((float(block[1]), text))

    # Format each table cleanly as pipe-delimited rows in vertical order.
    for table in detected_tables:
        try:
            rows = table.extract()
        except Exception:
            continue
        row_lines: list[str] = []
        for row in rows or []:
            cells = [re.sub(r"\s+", " ", str(c or "")).strip() for c in row]
            if any(cells):
                row_lines.append(" | ".join(cells))
        if row_lines:
            items.append((float(table.bbox[1]), "\n".join(row_lines)))

    if not items:
        return page.get_text("text")

    items.sort(key=lambda pair: pair[0])
    return "\n\n".join(text for _y, text in items)


def _canonical_edge_line(line: str) -> str:
    """Normalize only standalone page numbers so real body sentences aren't collapsed."""
    stripped = re.sub(r"\s+", " ", line.strip())
    if _STANDALONE_PAGE_NUM_RE.match(stripped):
        return "__PAGE_NUM__"
    return stripped.lower()


def _strip_repeating_headers_footers(pages: list[str]) -> list[str]:
    """Remove running header/footer lines repeated across >=60% of pages (4+ page PDFs).

    Only inspects pages that contain at least 3 non-empty lines so short pages
    (like 1-2 line cover sheets or sparse notes) never lose body content.
    """
    if len(pages) < 4:
        return pages

    top_counts: dict[str, int] = {}
    bottom_counts: dict[str, int] = {}
    split_pages: list[list[str]] = []

    for page_text in pages:
        lines = [ln for ln in page_text.split("\n")]
        non_empty = [i for i, ln in enumerate(lines) if ln.strip()]
        split_pages.append(lines)
        if len(non_empty) < 3:
            continue
        top_key = _canonical_edge_line(lines[non_empty[0]])
        if 3 <= len(top_key) <= 90:
            top_counts[top_key] = top_counts.get(top_key, 0) + 1
        bot_key = _canonical_edge_line(lines[non_empty[-1]])
        if 3 <= len(bot_key) <= 90:
            bottom_counts[bot_key] = bottom_counts.get(bot_key, 0) + 1

    threshold = max(3, int(len(pages) * 0.6))
    repeated_tops = {k for k, v in top_counts.items() if v >= threshold}
    repeated_bots = {k for k, v in bottom_counts.items() if v >= threshold}
    if not repeated_tops and not repeated_bots:
        return pages

    cleaned_pages: list[str] = []
    for lines in split_pages:
        non_empty = [i for i, ln in enumerate(lines) if ln.strip()]
        if len(non_empty) >= 3:
            first_idx = non_empty[0]
            if _canonical_edge_line(lines[first_idx]) in repeated_tops:
                lines[first_idx] = ""
            last_idx = non_empty[-1]
            if _canonical_edge_line(lines[last_idx]) in repeated_bots:
                lines[last_idx] = ""
        cleaned_pages.append("\n".join(lines).strip())
    return cleaned_pages


def _detect_heading_in_text(text: str) -> str | None:
    """Detect a crisp section heading line inside a page/chunk (English or Amharic)."""
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if _is_standalone_heading(line):
            return line.rstrip(":").strip() if line.endswith(":") else line
    return None


def extract_and_chunk_pdf(
    file_bytes: bytes,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> tuple[int, list[dict[str, int | str]]]:
    """Extract text and tables page-by-page using PyMuPDF and return (page_count, chunks).

    Also strips repeated running headers/footers on multi-page PDFs and prefixes
    continuation chunks with their active section heading for better retrieval.
    """
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise InvalidPDFError("Unable to open PDF. The file may be corrupted or invalid.") from exc

    try:
        if doc.is_encrypted:
            raise InvalidPDFError("Encrypted or password-protected PDFs are not supported.")

        page_count = doc.page_count
        raw_pages: list[str] = []
        for page in doc:
            raw_pages.append(_extract_page_text_with_tables(page))

        stripped_pages = _strip_repeating_headers_footers(raw_pages)
        chunks: list[dict[str, int | str]] = []
        active_heading: str | None = None

        for page_number, raw_text in enumerate(stripped_pages, start=1):
            normalized = normalize_page_text(raw_text)
            if not normalized:
                continue

            page_chunks = chunk_text(
                normalized,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            for chunk_index, content in enumerate(page_chunks):
                heading_in_chunk = _detect_heading_in_text(content)
                if (
                    active_heading
                    and not heading_in_chunk
                    and active_heading.lower() not in content[:120].lower()
                    and chunk_index > 0
                ):
                    content = f"[{active_heading}]\n{content}"
                if heading_in_chunk:
                    active_heading = heading_in_chunk

                chunks.append(
                    {
                        "page_number": page_number,
                        "chunk_index": chunk_index,
                        "content": content,
                    }
                )
    except PDFProcessingError:
        raise
    except Exception as exc:
        raise InvalidPDFError("Failed to read text from PDF. The file may be corrupted.") from exc
    finally:
        doc.close()

    if not chunks:
        raise EmptyPDFTextError()

    return page_count, chunks


def _is_abbreviation_before_dot(text_before_punct: str) -> bool:
    """Return True if the token immediately preceding a period is an abbreviation or initial."""
    plain = _HL_TAG_RE.sub("", text_before_punct).rstrip()
    if not plain:
        return False
    last_word = plain.split()[-1].strip("\"'([")
    lower = last_word.lower()
    if lower in _ABBREVIATIONS:
        return True
    if len(last_word) == 1 and last_word.isalpha():
        return True
    # Catch dotted abbreviations such as "e.g" or "U.S"
    if "." in lower and all(part.isalpha() and len(part) <= 2 for part in lower.split(".") if part):
        return True
    return False


def _split_into_sentences(text: str) -> list[tuple[str, str]]:
    """Split highlighted passage text into (sentence, trailing_separator) pairs.

    Preserves [[HL]]...[[/HL]] tags intact and avoids splitting on decimals or
    common abbreviations.
    """
    if not text:
        return []

    sentences: list[tuple[str, str]] = []
    # Split on line breaks first so headings and bullet items stay distinct.
    parts = re.split(r"(\n+)", text)

    for idx in range(0, len(parts), 2):
        segment = parts[idx].strip()
        line_sep = parts[idx + 1] if idx + 1 < len(parts) else ""
        if not segment:
            continue

        cursor = 0
        for match in _SENTENCE_BOUNDARY_RE.finditer(segment):
            punct_and_close = match.group(1)
            ws = match.group(2)
            # Only guard abbreviation rules on Latin periods (not ?, !, ።, or ፧).
            if punct_and_close.startswith(".") and _is_abbreviation_before_dot(
                segment[cursor : match.start()]
            ):
                continue
            piece = segment[cursor : match.end(1)].strip()
            if piece:
                sentences.append((piece, ws))
            cursor = match.end()

        tail = segment[cursor:].strip()
        if tail:
            sentences.append((tail, line_sep))

    return sentences


def extract_best_snippet(
    highlighted_text: str,
    query: str = "",
    max_sentences: int = 2,
    max_chars: int = 450,
) -> tuple[str, bool]:
    """Select the most relevant complete sentence(s) from ts_headline output.

    Uses PostgreSQL's existing [[HL]]...[[/HL]] markers (already stemmed with
    stop words removed) so extraction stays 100% deterministic and AI-free.

    Returns (snippet_with_markers, is_truncated).
    """
    source = (highlighted_text or "").strip()
    if not source:
        return "", False

    sentences = _split_into_sentences(source)
    if len(sentences) <= 1:
        return source, False

    prefer_numeric = bool(_QUESTION_NUMERIC_RE.search(query or ""))

    scored: list[tuple[float, int, int, str]] = []
    for idx, (sent, _sep) in enumerate(sentences):
        matches = _HL_TOKEN_RE.findall(sent)
        total_hits = len(matches)
        unique_hits = len({m.lower() for m in matches})
        plain = _HL_TAG_RE.sub("", sent).strip()

        score = unique_hits * 3.0 + min(total_hits, 6) * 0.5
        if prefer_numeric and total_hits > 0 and re.search(r"\d", plain):
            score += 0.75
        # Slightly deprioritize ultra-short bare headings when a full matching sentence exists.
        if total_hits > 0 and len(plain) < 40 and not plain.endswith((".", "?", "!")):
            score -= 0.4

        scored.append((score, total_hits, idx, plain))

    # Fall back to the opening sentence(s) if no highlight markers were present.
    if not any(total_hits > 0 for _s, total_hits, _i, _p in scored):
        chosen = list(range(min(max_sentences, len(sentences))))
    else:
        ranked = sorted(scored, key=lambda item: (item[0], item[1], -item[2]), reverse=True)
        best_idx = ranked[0][2]
        best_plain = scored[best_idx][3]
        chosen = [best_idx]
        total_chars = len(best_plain)

        if max_sentences > 1:
            # If the top match is a heading ending with ':' or a short sentence-less title, pull the next sentence in.
            is_heading = best_plain.endswith(":") or (
                len(best_plain) < 45
                and not best_plain.endswith((".", "?", "!", "።", "፧"))
            )
            if (
                best_idx + 1 < len(sentences)
                and is_heading
                and scored[best_idx + 1][1] == 0
                and total_chars + len(scored[best_idx + 1][3]) <= max_chars
            ):
                chosen.append(best_idx + 1)
                total_chars += len(scored[best_idx + 1][3])
            else:
                # Otherwise pick the strongest companion sentence that also matched.
                candidates = [
                    item
                    for item in ranked[1:]
                    if item[1] > 0
                ]
                # Lightly prefer an adjacent sentence on close scores for natural flow.
                candidates.sort(
                    key=lambda item: (
                        item[0] + (0.4 if abs(item[2] - best_idx) == 1 else 0.0),
                        item[1],
                        -item[2],
                    ),
                    reverse=True,
                )
                for _score, _hits, idx, plain in candidates:
                    if len(chosen) >= max_sentences:
                        break
                    if total_chars + len(plain) <= max_chars:
                        chosen.append(idx)
                        total_chars += len(plain)

    chosen.sort()
    is_truncated = len(chosen) < len(sentences)

    parts: list[str] = []
    for pos, idx in enumerate(chosen):
        sent, sep = sentences[idx]
        parts.append(sent)
        if pos + 1 < len(chosen):
            next_idx = chosen[pos + 1]
            if next_idx == idx + 1:
                parts.append("\n" if "\n" in sep else " ")
            else:
                parts.append(" … ")

    snippet = "".join(parts).strip()
    return snippet, is_truncated
