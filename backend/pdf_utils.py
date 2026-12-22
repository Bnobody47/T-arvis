"""PDF validation, text extraction (PyMuPDF), and sentence-aware chunking.

Keeping parsing and chunking isolated here makes it straightforward to plug in
additional document parsers (DOCX, TXT, OCR) later without changing routes.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import PurePath
from typing import Final

import fitz  # PyMuPDF

from config import CHUNK_OVERLAP, CHUNK_SIZE, MAX_FILE_SIZE_BYTES

PDF_MAGIC_BYTES: Final[bytes] = b"%PDF-"
EMPTY_PDF_MESSAGE: Final[str] = (
    "No selectable text found in this PDF. "
    "Scanned PDFs require OCR (coming in a later version)."
)

_BULLET_LINE_RE = re.compile(r"^(?:[-*•▪◦●]|\d+[.)]|[A-Za-z][.)])\s+")
_SENTENCE_END_RE = re.compile(r"[.!?:;]$")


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
        for line in current_lines[1:]:
            if _BULLET_LINE_RE.match(line) or _SENTENCE_END_RE.search(merged):
                merged = f"{merged}\n{line}" if _BULLET_LINE_RE.match(line) else f"{merged} {line}"
            elif merged.endswith("-") and len(merged) >= 2 and merged[-2].isalpha() and line[0].islower():
                # Rejoin simple hyphenated line breaks produced by PDF layout.
                merged = merged[:-1] + line
            else:
                merged = f"{merged} {line}"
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

    # 2. Sentence ending followed by space or newline
    best_sentence = -1
    for sep in (". ", "? ", "! ", ".\n", "?\n", "!\n"):
        pos = window.rfind(sep)
        if pos != -1:
            candidate = pos + 1  # Keep punctuation with the preceding chunk
            if candidate > best_sentence:
                best_sentence = candidate
    if best_sentence != -1:
        return min_split + best_sentence

    # 3. Line break
    idx = window.rfind("\n")
    if idx != -1:
        return min_split + idx

    # 4. Whitespace
    idx = window.rfind(" ")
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


def extract_and_chunk_pdf(
    file_bytes: bytes,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> tuple[int, list[dict[str, int | str]]]:
    """Extract text page-by-page using PyMuPDF and return (page_count, chunks).

    Each chunk dict contains:
      - page_number: 1-based PDF page number
      - chunk_index: 0-based index within that page
      - content: normalized chunk text
    """
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise InvalidPDFError("Unable to open PDF. The file may be corrupted or invalid.") from exc

    try:
        if doc.is_encrypted:
            raise InvalidPDFError("Encrypted or password-protected PDFs are not supported.")

        page_count = doc.page_count
        chunks: list[dict[str, int | str]] = []

        for page_number, page in enumerate(doc, start=1):
            raw_text = page.get_text("text")
            normalized = normalize_page_text(raw_text)
            if not normalized:
                continue

            for chunk_index, content in enumerate(
                chunk_text(normalized, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            ):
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
