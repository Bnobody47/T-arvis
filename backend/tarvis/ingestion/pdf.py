"""PDF validation, text extraction (PyMuPDF), and sentence-aware chunking.

Keeping parsing and chunking isolated here makes it straightforward to plug in
additional document parsers (DOCX, TXT, OCR) later without changing routes.
"""

from __future__ import annotations

import hashlib
import io
import re
import unicodedata
from collections import Counter
from pathlib import PurePath
from typing import Any, Final

import pymupdf as fitz

from tarvis.nlp.amharic_nlp import (
    detect_script_language,
    ethiopic_ortho_regex,
    normalize_ethiopic_orthography,
)
from tarvis.core.config import CHUNK_OVERLAP, CHUNK_SIZE, ENABLE_OCR, MAX_FILE_SIZE_BYTES, PDF_EXTRACTION_VERSION

PDF_MAGIC_BYTES: Final[bytes] = b"%PDF-"
EMPTY_PDF_MESSAGE: Final[str] = (
    "No selectable text found in this PDF. "
    "If it is a scan, text recognition is switched off or could not read it."
)

ETHIOPIC_RE = re.compile(r"[\u1200-\u137F\u1380-\u139F\u2D80-\u2DDF]")
_ETHIOPIC_PUNCT_RE = re.compile(r"[።፣፤፥፦፧፨፡]+")

_BULLET_LINE_RE = re.compile(r"^(?:[-*•▪◦●]|\d+[.)]|[A-Za-z][.)])\s+")
_SENTENCE_END_RE = re.compile(r"(?:[.!?:;።፧]|፡፡)$")

_HL_TOKEN_RE = re.compile(r"\[\[HL\]\](.*?)\[\[/HL\]\]", re.DOTALL)
_HL_TAG_RE = re.compile(r"\[\[/?HL\]\]")
# Split on English sentence punctuation (.!?) or Ethiopic sentence enders (።, ፧, ፡፡).
_SENTENCE_BOUNDARY_RE = re.compile(
    r"((?:[.!?][\"')\]]*)|(?:(?:።|፧|፡፡)[\"')\]]*))(\s+)(?=(?:\[\[HL\]\])?(?:[A-Z0-9\"'(\[]|[\u1200-\u137F]))"
)
_ETHIOPIC_ARTICLE_RE = re.compile(r"^አንቀ[ፅጽ]\s*\d+\b")
_ENGLISH_ARTICLE_RE = re.compile(r"^(?:ARTICLE|SECTION|CHAPTER)\s+\d+\b", re.IGNORECASE)
_NUMBERED_CLAUSE_RE = re.compile(r"^\d+\.\d+(?:\.\d+){0,2}\.?(?:\s|$)")
_ETHIOPIC_RUN_RE = re.compile(r"[\u1200-\u137F]{18,}")
_ALL_ETHIOPIC_RUNS_RE = re.compile(r"[\u1200-\u137F]+")
_COLLAPSED_GLYPH_RATIO_THRESHOLD: Final[float] = 0.45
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
    """Build a regex matching Ethiopic orthographic + final-vowel inflections.

    Example: 'ፈቃድ' -> matches ፈቃድ, ፈቃዱ, ፈቃዶች
             'አንቀጽ' -> matches አንቀጽ, አንቀፅ, አንቀጹ
             'መሣሪያ' -> matches መሣሪያ, መሳሪያ
             'ኃላፊነት' -> matches ኃላፊነት, ሀላፊነት, ሃላፊነት
    """
    return ethiopic_ortho_regex(term)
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
    text = unicodedata.normalize("NFC", raw_text.replace("\x00", ""))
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
                or "|" in prev_line
                or "|" in line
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

    # 2. Sentence ending (Latin or Ethiopic ። / ፧ / ፡፡) followed by space or newline
    best_sentence = -1
    for sep in (". ", "? ", "! ", ".\n", "?\n", "!\n", "። ", "።\n", "፧ ", "፧\n", "፡፡ ", "፡፡\n"):
        pos = window.rfind(sep)
        if pos != -1:
            candidate = pos + (2 if sep.startswith("፡፡") else 1)  # Keep punctuation with the preceding chunk
            if candidate > best_sentence:
                best_sentence = candidate
    if best_sentence == -1:
        for sep in ("።", "፧", "፡፡"):
            pos = window.rfind(sep)
            if pos != -1:
                candidate = pos + len(sep)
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


def split_table(rows: list[str], max_chars: int) -> list[str]:
    """Split between rows and repeat the column names, so every part makes sense by itself."""
    parts: list[str] = []
    header, current = rows[0], [rows[0]]
    for row in rows[1:]:
        if sum(map(len, current)) + len(current) + len(row) > max_chars and len(current) > 1:
            parts.append("\n".join(current))
            current = [header, row] if len(header) + len(row) < max_chars else [row]
        else:
            current.append(row)
    return [*parts, "\n".join(current)]


_TABLE_RE = re.compile(r"(?:^[^\n]*\|[^\n]*(?:\n|\Z)){3,}", re.MULTILINE)


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split normalized text into chunks: tables between rows, the rest preferring sentence ends."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    prose, position = "", 0
    for table in _TABLE_RE.finditer(cleaned):
        before = cleaned[position : table.start()].strip()
        if prose and len(prose) + len(before) + 2 > chunk_size:
            chunks.append(prose)
            prose = ""
        before = f"{prose}\n\n{before}".strip()
        prose, position = "", table.end()
        parts = split_table(table.group().strip().split("\n"), chunk_size)
        pieces = _chunk_prose(before, chunk_size, chunk_overlap)
        # The words just before a table usually say what it is about.
        if pieces and len(pieces[-1]) + len(parts[0]) + 2 <= chunk_size:
            parts[0] = f"{pieces.pop()}\n\n{parts[0]}"
        chunks += pieces
        # The last part may still have room for the text that follows.
        if len(parts[-1]) < chunk_size // 2:
            prose = parts.pop()
        chunks += parts
    rest = cleaned[position:].strip()
    if prose and len(prose) + len(rest) + 2 > chunk_size:
        chunks.append(prose)
        prose = ""
    return chunks + _chunk_prose(f"{prose}\n\n{rest}".strip(), chunk_size, chunk_overlap)


def _chunk_prose(cleaned: str, chunk_size: int, chunk_overlap: int) -> list[str]:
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


def _is_article_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 90:
        return False
    return bool(
        _ETHIOPIC_ARTICLE_RE.match(stripped)
        or _ENGLISH_ARTICLE_RE.match(stripped)
    )


def _is_standalone_heading(line: str) -> bool:
    """Return True if a single PDF line looks like a standalone section heading."""
    stripped = line.strip()
    if not (3 <= len(stripped) <= 72):
        return False
    if "|" in stripped or "@" in stripped:
        return False
    if _is_article_heading(stripped):
        return True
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


def _analyze_text_quality(text: str) -> dict[str, Any]:
    """Measure spacing, invalid-char rate, and collapsed Ethiopic glyph corruption."""
    raw = text or ""
    if not raw.strip():
        return {
            "char_count": 0,
            "word_count": 0,
            "ethiopic_count": 0,
            "digit_count": 0,
            "long_ethiopic_runs": 0,
            "max_ethiopic_run": 0,
            "invalid_rate": 0.0,
            "collapsed_glyph_ratio": 0.0,
            "corrupted": False,
            "unspaced": False,
        }

    eth_chars = [ch for ch in raw if "\u1200" <= ch <= "\u137F"]
    eth_count = len(eth_chars)
    digit_count = sum(1 for ch in raw if ch.isdigit())
    word_count = len(raw.split())
    runs = _ALL_ETHIOPIC_RUNS_RE.findall(raw)
    max_eth_run = max((len(r) for r in runs), default=0)
    long_eth_runs = len(_ETHIOPIC_RUN_RE.findall(raw))
    invalid_count = sum(
        1 for ch in raw if ch == "\ufffd" or (ord(ch) < 32 and ch not in "\n\r\t")
    )
    invalid_rate = invalid_count / max(len(raw), 1)
    collapsed_ratio = 0.0
    if eth_count >= 40:
        counts = Counter(eth_chars)
        collapsed_ratio = sum(c for _ch, c in counts.most_common(2)) / eth_count

    corrupted = (eth_count >= 40 and collapsed_ratio >= _COLLAPSED_GLYPH_RATIO_THRESHOLD) or (
        invalid_rate >= 0.05
    )
    unspaced = eth_count >= 60 and (long_eth_runs >= 2 or max_eth_run >= 26)
    return {
        "char_count": len(raw.strip()),
        "word_count": word_count,
        "ethiopic_count": eth_count,
        "digit_count": digit_count,
        "long_ethiopic_runs": long_eth_runs,
        "max_ethiopic_run": max_eth_run,
        "invalid_rate": invalid_rate,
        "collapsed_glyph_ratio": collapsed_ratio,
        "corrupted": corrupted,
        "unspaced": unspaced,
    }


def _extract_pdfplumber_page_text(pl_page: Any, x_tolerance: float = 1.8) -> str:
    """Extract page text via pdfplumber preserving word gaps and explicit table cells."""
    detected_tables: list[Any] = []
    try:
        detected_tables = [t for t in (pl_page.find_tables() or []) if getattr(t, "bbox", None)]
    except Exception:
        detected_tables = []

    if not detected_tables:
        return pl_page.extract_text(x_tolerance=x_tolerance) or ""

    table_bboxes = [t.bbox for t in detected_tables]

    def _outside_tables(obj: dict[str, Any]) -> bool:
        if obj.get("object_type") != "char":
            return True
        cx = (float(obj.get("x0", 0.0)) + float(obj.get("x1", 0.0))) / 2.0
        cy = (float(obj.get("top", 0.0)) + float(obj.get("bottom", 0.0))) / 2.0
        for x0, top, x1, bottom in table_bboxes:
            if x0 <= cx <= x1 and top <= cy <= bottom:
                return False
        return True

    items: list[tuple[float, str]] = []
    try:
        non_table_page = pl_page.filter(_outside_tables)
        body_text = non_table_page.extract_text(x_tolerance=x_tolerance) or ""
        # Place body lines in vertical order alongside tables using bbox top when available.
        lines_with_top = non_table_page.extract_text_lines(x_tolerance=x_tolerance) or []
        if lines_with_top:
            for ln in lines_with_top:
                txt = str(ln.get("text") or "").strip()
                if txt:
                    items.append((float(ln.get("top", 0.0)), txt))
        elif body_text.strip():
            items.append((0.0, body_text.strip()))
    except Exception:
        plain = pl_page.extract_text(x_tolerance=x_tolerance) or ""
        if plain.strip():
            items.append((0.0, plain.strip()))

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
        return pl_page.extract_text(x_tolerance=x_tolerance) or ""

    items.sort(key=lambda pair: pair[0])
    return "\n".join(text for _top, text in items)


def _should_prefer_pdfplumber(fitz_text: str, plumber_text: str) -> bool:
    """Choose pdfplumber when it keeps comparable content with better word spacing."""
    q_fitz = _analyze_text_quality(fitz_text)
    q_plumb = _analyze_text_quality(plumber_text)
    if q_plumb["char_count"] == 0:
        return False
    if q_fitz["char_count"] == 0:
        return True
    if q_plumb["invalid_rate"] > q_fitz["invalid_rate"] + 0.01:
        return False
    if q_fitz["ethiopic_count"] >= 20 and q_plumb["ethiopic_count"] < int(q_fitz["ethiopic_count"] * 0.90):
        return False
    if q_fitz["digit_count"] >= 5 and q_plumb["digit_count"] < int(q_fitz["digit_count"] * 0.90):
        return False
    if q_plumb["long_ethiopic_runs"] < q_fitz["long_ethiopic_runs"]:
        return True
    if q_fitz["max_ethiopic_run"] >= 16 and q_plumb["max_ethiopic_run"] <= q_fitz["max_ethiopic_run"] - 6:
        return True
    if (
        (q_fitz["unspaced"] or q_fitz["long_ethiopic_runs"] >= 1)
        and q_plumb["word_count"] >= max(q_fitz["word_count"] + 10, int(q_fitz["word_count"] * 1.25))
    ):
        return True
    return False


def _is_structured_document(pages: list[str]) -> bool:
    """Return True if pages clearly follow article / numbered-clause structure."""
    article_hits = 0
    clause_hits = 0
    for page_text in pages:
        for raw_line in page_text.splitlines():
            line = raw_line.strip()
            if _is_article_heading(line):
                article_hits += 1
            elif _NUMBERED_CLAUSE_RE.match(line):
                clause_hits += 1
    return clause_hits >= 2 or article_hits >= 2


def _chunk_structured_page(
    page_text: str,
    active_article_title: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[list[tuple[str, str]], str]:
    """Split a structured contract/policy page into article- and clause-aware chunks.

    Carries `active_article_title` across page breaks so clauses like 3.7-3.12 or
    8.1 retain their article context in compact, self-contained chunks.

    Returns ([(article title, text)], the article still open at the end of the page).
    """
    lines = [ln.strip() for ln in page_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    # Drop blank padding lines at edges; keep single blank lines inside prose.
    blocks: list[tuple[str, str]] = []
    current_lines: list[str] = []
    article_title = active_article_title

    def _flush_block() -> None:
        nonlocal current_lines
        if not current_lines:
            return
        text = "\n".join(current_lines).strip()
        if text:
            blocks.append((article_title, text))
        current_lines = []

    i = 0
    while i < len(lines):
        line = lines[i]
        if not line:
            # Keep table rows contiguous inside the current article block.
            if current_lines and "|" in current_lines[-1]:
                i += 1
                continue
            i += 1
            continue

        # Article header (e.g., "አንቀፅ 1" / "አንቀጽ 8" / "ARTICLE 2")
        if _is_article_heading(line):
            _flush_block()
            title_parts = [line]
            # Merge a bare article number line with its short title line immediately below.
            rest = re.sub(r"^(?:አንቀ[ፅጽ]|ARTICLE|SECTION|CHAPTER)\s*\d+\s*[:.\-–]?\s*", "", line, flags=re.IGNORECASE).strip()
            if not rest and i + 1 < len(lines) and lines[i + 1]:
                next_line = lines[i + 1]
                if (
                    len(next_line) <= 72
                    and not _NUMBERED_CLAUSE_RE.match(next_line)
                    and not _is_article_heading(next_line)
                    and "|" not in next_line
                    and not next_line.endswith(("።", "፡፡"))
                ):
                    title_parts.append(next_line)
                    i += 1
            article_title = " ".join(title_parts).strip()
            current_lines = [article_title]
            i += 1
            continue

        # Numbered clause (e.g., "2.1 ...", "3.4 ...", "8.1 ...")
        if _NUMBERED_CLAUSE_RE.match(line):
            _flush_block()
            if article_title:
                current_lines = [article_title, line]
            else:
                current_lines = [line]
            i += 1
            continue

        # Continuation line inside current clause / preamble / article table
        current_lines.append(line)
        i += 1

    _flush_block()

    # Drop lone article-header blocks when the next block on the same page already carries that title.
    compacted: list[tuple[str, str]] = []
    for idx, (title, blk) in enumerate(blocks):
        lines_in_blk = [ln for ln in blk.splitlines() if ln.strip()]
        if (
            len(lines_in_blk) == 1
            and _is_article_heading(lines_in_blk[0])
            and idx + 1 < len(blocks)
            and blocks[idx + 1][1].startswith(lines_in_blk[0])
        ):
            continue
        compacted.append((title, blk))

    chunks: list[tuple[str, str]] = []
    for title, blk in compacted:
        normalized = normalize_page_text(blk)
        if not normalized:
            continue
        if len(normalized) <= chunk_size:
            chunks.append((title, normalized))
        else:
            first_line = normalized.splitlines()[0].strip()
            sub_chunks = chunk_text(
                normalized,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            for s_idx, piece in enumerate(sub_chunks):
                if (
                    s_idx > 0
                    and first_line
                    and _is_article_heading(first_line)
                    and first_line.lower() not in piece[:120].lower()
                ):
                    piece = f"[{first_line}]\n{piece}"
                chunks.append((title, piece))

    return chunks, article_title


def _text_with_open_tables(page: fitz.Page) -> str:
    """Page text where columns that are only lined up, without drawn borders, become table rows.

    Read cell by cell, the last number of one row would otherwise run into the name of the next row.
    """
    plain = page.get_text("text")
    lines = [
        (fitz.Rect(line["bbox"]), " ".join("".join(s["text"] for s in line["spans"]).split()), block_no)
        for block_no, block in enumerate(page.get_text("dict")["blocks"])
        for line in block.get("lines", [])
    ]
    lines = [line for line in lines if line[1]]
    rows: list[list[int]] = []  # indexes of the lines on one height, left to right
    for i in sorted(range(len(lines)), key=lambda n: (lines[n][0].y0 + lines[n][0].y1) / 2):
        rect = lines[i][0]
        last = lines[rows[-1][0]][0] if rows else None
        if last is not None and abs((rect.y0 + rect.y1) - (last.y0 + last.y1)) < 0.6 * min(rect.height, last.height):
            rows[-1].append(i)
        else:
            rows.append([i])
    for row in rows:
        row.sort(key=lambda n: lines[n][0].x0)

    def is_table_row(row: list[int]) -> bool:
        gaps = [lines[b][0].x0 - lines[a][0].x1 for a, b in zip(row, row[1:], strict=False)]
        return len(row) >= 3 and min(gaps) > 5 and sum(len(lines[n][1]) for n in row) / len(row) <= 25

    tables: list[list[list[int]]] = []
    current: list[list[int]] = []
    for row in [*rows, []]:
        if row and is_table_row(row):
            current.append(row)
        else:
            if len(current) >= 3:
                tables.append(current)
            current = []
    if not tables:
        return plain

    used = {n for table in tables for row in table for n in row}
    items = [
        (lines[table[0][0]][0].y0, "\n".join(" | ".join(lines[n][1] for n in row) for row in table))
        for table in tables
    ]
    blocks: dict[int, list[int]] = {}
    for n, (_rect, _text, block_no) in enumerate(lines):
        if n not in used:
            blocks.setdefault(block_no, []).append(n)
    table_tops = [top for top, _ in items]
    for members in blocks.values():
        # A block can start above a table and go on below it.
        groups: dict[int, list[int]] = {}
        for n in members:
            groups.setdefault(sum(top < lines[n][0].y0 for top in table_tops), []).append(n)
        items += [(lines[g[0]][0].y0, "\n".join(lines[n][1] for n in g)) for g in groups.values()]
    items.sort(key=lambda item: item[0])
    return "\n\n".join(text for _top, text in items)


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
        return _text_with_open_tables(page)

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


_ARTICLE_NUM_EXTRACT_RE = re.compile(
    r"(?:አንቀ[ፅጽ]|ARTICLE|SECTION|CHAPTER)\s*(\d+)\b",
    re.IGNORECASE,
)
_CLAUSE_NUM_EXTRACT_RE = re.compile(r"(?<!\d)(\d+\.\d+(?:\.\d+){0,2})(?![0-9.])")


def build_chunk_record(
    *,
    page_number: int,
    chunk_index: int,
    content: str,
    section_title: str | None = None,
    article_number: str | None = None,
    clause_number: str | None = None,
    content_type: str | None = None,
    extraction_version: str = PDF_EXTRACTION_VERSION,
) -> dict[str, Any]:
    """Build a metadata-rich chunk dict keeping original & normalized text separate."""
    orig = (content or "").strip()
    norm = normalize_ethiopic_orthography(orig, fold_punctuation=True)
    detected_article = article_number
    if not detected_article:
        m_art = _ARTICLE_NUM_EXTRACT_RE.search(section_title or orig[:160])
        if m_art:
            detected_article = m_art.group(1)
    detected_clause = clause_number
    if not detected_clause:
        for ln in orig.splitlines()[:4]:
            m_cl = _CLAUSE_NUM_EXTRACT_RE.match(ln.strip())
            if m_cl:
                detected_clause = m_cl.group(1)
                break
        if not detected_clause and detected_article:
            m_any = _CLAUSE_NUM_EXTRACT_RE.search(orig[:200])
            if m_any and m_any.group(1).startswith(f"{detected_article}."):
                detected_clause = m_any.group(1)
    if not detected_article and detected_clause:
        detected_article = detected_clause.split(".")[0]

    detected_type = content_type
    if not detected_type:
        pipe_lines = sum(1 for ln in orig.splitlines() if ln.count("|") >= 1)
        if pipe_lines >= 2:
            detected_type = "table"
        elif detected_clause:
            detected_type = "clause"
        elif len(orig) <= 90 and _is_standalone_heading(orig.splitlines()[0]):
            detected_type = "header"
        else:
            detected_type = "prose"

    return {
        "page_number": int(page_number),
        "chunk_index": int(chunk_index),
        "content": orig,
        "original_text": orig,
        "normalized_text": norm,
        "section_title": (section_title or "").strip() or None,
        "article_number": detected_article,
        "clause_number": detected_clause,
        "language": detect_script_language(orig),
        "content_type": detected_type,
        "extraction_version": extraction_version,
    }


def _detect_heading_in_text(text: str) -> str | None:
    """Detect a crisp section heading line inside a page/chunk (English or Amharic)."""
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if _is_standalone_heading(line):
            return line.rstrip(":").strip() if line.endswith(":") else line
    return None


def _looks_scanned(page: Any, text: str) -> bool:
    """No text at all, or hardly any on a page that is mostly a picture."""
    length = len("".join((text or "").split()))
    if length == 0:
        return True
    if length > 200:
        return False
    pictures = [fitz.Rect(info["bbox"]) & page.rect for info in page.get_image_info()]
    return sum(abs(p.get_area()) for p in pictures if not p.is_empty) > 0.5 * abs(page.rect.get_area())


def extract_and_chunk_pdf_report(
    file_bytes: bytes,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> tuple[int, list[dict[str, int | str]], dict[str, Any]]:
    """Extract PDF text/tables with spacing quality checks and clause-aware chunking.

    Returns (page_count, chunks, report) where report tracks skipped/image-only pages,
    low-quality/corrupted pages, which extractor was selected, and user warnings.
    """
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise InvalidPDFError("Unable to open PDF. The file may be corrupted or invalid.") from exc

    plumber_pdf: Any = None
    try:
        if doc.is_encrypted:
            raise InvalidPDFError("Encrypted or password-protected PDFs are not supported.")

        page_count = doc.page_count
        raw_pages: list[str] = []
        used_pdfplumber_pages: list[int] = []
        low_quality_pages: list[int] = []
        corrupted_pages: list[int] = []
        warnings: list[str] = []

        for page_number, page in enumerate(doc, start=1):
            fitz_text = _extract_page_text_with_tables(page)
            chosen_text = fitz_text
            fitz_q = _analyze_text_quality(fitz_text)

            # Scanned pages. Scanner apps often stamp a line of real text on them.
            if ENABLE_OCR and _looks_scanned(page, chosen_text):
                try:
                    from tarvis.ingestion import ocr

                    ocr_text = ocr.ocr_pdf_page(page)
                    if len(ocr_text.strip()) > len(chosen_text.strip()):
                        chosen_text = ocr_text
                        fitz_q = _analyze_text_quality(chosen_text)
                except Exception:
                    pass

            # Consult pdfplumber when PyMuPDF produces unspaced Ethiopic runs or weak text.
            if fitz_q["unspaced"] or fitz_q["long_ethiopic_runs"] >= 1 or fitz_q["corrupted"]:
                if plumber_pdf is None:
                    try:
                        import pdfplumber

                        plumber_pdf = pdfplumber.open(io.BytesIO(file_bytes))
                    except Exception:
                        plumber_pdf = False
                if plumber_pdf and page_number - 1 < len(plumber_pdf.pages):
                    try:
                        pl_text = _extract_pdfplumber_page_text(
                            plumber_pdf.pages[page_number - 1],
                            x_tolerance=1.8,
                        )
                        if _should_prefer_pdfplumber(fitz_text, pl_text):
                            chosen_text = pl_text
                            used_pdfplumber_pages.append(page_number)
                    except Exception:
                        pass

            chosen_q = _analyze_text_quality(chosen_text)
            if chosen_q["corrupted"]:
                corrupted_pages.append(page_number)
                low_quality_pages.append(page_number)
            elif chosen_q["unspaced"]:
                low_quality_pages.append(page_number)

            raw_pages.append(chosen_text)

        stripped_pages = _strip_repeating_headers_footers(raw_pages)
        structured = _is_structured_document(stripped_pages)
        skipped_pages: list[int] = []
        chunks: list[dict[str, int | str]] = []
        active_heading: str | None = None
        active_article_title = ""

        for page_number, raw_text in enumerate(stripped_pages, start=1):
            if not (raw_text or "").strip():
                skipped_pages.append(page_number)
                continue

            if structured:
                page_chunks, active_article_title = _chunk_structured_page(
                    raw_text,
                    active_article_title,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
                if not page_chunks:
                    skipped_pages.append(page_number)
                    continue
                for chunk_index, (title, content) in enumerate(page_chunks):
                    chunks.append(
                        build_chunk_record(
                            page_number=page_number,
                            chunk_index=chunk_index,
                            content=content,
                            section_title=title or None,
                            extraction_version=PDF_EXTRACTION_VERSION,
                        )
                    )
            else:
                normalized = normalize_page_text(raw_text)
                if not normalized:
                    skipped_pages.append(page_number)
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
                        build_chunk_record(
                            page_number=page_number,
                            chunk_index=chunk_index,
                            content=content,
                            section_title=heading_in_chunk or active_heading,
                            extraction_version=PDF_EXTRACTION_VERSION,
                        )
                    )
    except PDFProcessingError:
        raise
    except Exception as exc:
        raise InvalidPDFError("Failed to read text from PDF. The file may be corrupted.") from exc
    finally:
        if plumber_pdf and plumber_pdf is not False:
            try:
                plumber_pdf.close()
            except Exception:
                pass
        doc.close()

    if not chunks:
        raise EmptyPDFTextError()

    if skipped_pages:
        pages_str = ", ".join(str(p) for p in skipped_pages[:10])
        warnings.append(
            f"Page(s) {pages_str} contained no selectable text (may be scanned or image-only; OCR is required)."
        )
    if corrupted_pages:
        pages_str = ", ".join(str(p) for p in corrupted_pages[:10])
        warnings.append(
            f"Page(s) {pages_str} appear to have broken font encoding (collapsed or garbled characters). "
            "Re-export with a Unicode font or upload the original .docx."
        )
    elif low_quality_pages:
        pages_str = ", ".join(str(p) for p in low_quality_pages[:10])
        warnings.append(
            f"Page(s) {pages_str} contain long unspaced Amharic text runs that may lower search accuracy."
        )

    report: dict[str, Any] = {
        "skipped_pages": skipped_pages,
        "low_quality_pages": low_quality_pages,
        "corrupted_pages": corrupted_pages,
        "pdfplumber_pages": used_pdfplumber_pages,
        "structured_clauses": structured,
        "warnings": warnings,
    }
    return page_count, chunks, report


def extract_and_chunk_pdf(
    file_bytes: bytes,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> tuple[int, list[dict[str, int | str]]]:
    """Extract text and tables page-by-page and return (page_count, chunks)."""
    page_count, chunks, _report = extract_and_chunk_pdf_report(
        file_bytes,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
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
