"""Unified document validation, extraction, and chunking for PDF and Word files.

Supports:
- .pdf  -> PyMuPDF (fitz), page-by-page extraction
- .docx -> Pure stdlib zipfile + XML OOXML parser (exact paragraph & table order,
           explicit/rendered page breaks, logical pagination fallback, zip-bomb guard)
- .doc  -> Legacy OLE2 binary Word via Microsoft Word COM (Windows) or LibreOffice
           if installed; otherwise returns a clear 422 guidance message.
"""

from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from tarvis.core.config import CHUNK_OVERLAP, CHUNK_SIZE, DOCX_EXTRACTION_VERSION, MAX_FILE_SIZE_BYTES
from tarvis.ingestion.pdf import (
    _ARTICLE_NUM_EXTRACT_RE,
    EmptyPDFTextError,
    FileTooLargeError,
    InvalidPDFError,
    PDFProcessingError,
    _is_article_heading,
    build_chunk_record,
    chunk_text,
    compute_sha256,
    extract_and_chunk_pdf,
    extract_and_chunk_pdf_report,
    normalize_page_text,
    sanitize_filename,
)
from tarvis.nlp.document_names import find_named_documents

SUPPORTED_EXTENSIONS: Final[tuple[str, ...]] = (".pdf", ".docx", ".doc")
PDF_MAGIC_BYTES: Final[bytes] = b"%PDF-"
ZIP_MAGIC_BYTES: Final[tuple[bytes, ...]] = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")
OLE2_MAGIC_BYTES: Final[bytes] = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"

MAX_DOCX_UNCOMPRESSED_BYTES: Final[int] = 100 * 1024 * 1024  # 100 MB zip-bomb guard
MAX_DOCX_ENTRY_COUNT: Final[int] = 2000
LOGICAL_PAGE_CHARS: Final[int] = 2800

EMPTY_WORD_MESSAGE: Final[str] = (
    "No selectable text found in this Word document."
)
LEGACY_DOC_UNAVAILABLE_MESSAGE: Final[str] = (
    "Legacy .doc conversion requires Microsoft Word or LibreOffice on this machine. "
    "Please save the file as .docx or .pdf and upload again."
)

# WordprocessingML XML namespace
_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_W = f"{{{_W_NS}}}"
_W_BODY = f"{_W}body"
_W_P = f"{_W}p"
_W_TBL = f"{_W}tbl"
_W_TR = f"{_W}tr"
_W_TC = f"{_W}tc"
_W_T = f"{_W}t"
_W_TAB = f"{_W}tab"
_W_BR = f"{_W}br"
_W_CR = f"{_W}cr"
_W_TYPE = f"{_W}type"
_W_LAST_PAGE_BREAK = f"{_W}lastRenderedPageBreak"
_W_NUMPR = f"{_W}numPr"
_W_NUMID = f"{_W}numId"
_W_ILVL = f"{_W}ilvl"
_W_VAL = f"{_W}val"
_W_PPR = f"{_W}pPr"
_W_PSTYLE = f"{_W}pStyle"
_W_ABSTRACT_NUM = f"{_W}abstractNum"
_W_ABSTRACT_NUM_ID = f"{_W}abstractNumId"
_W_NUM = f"{_W}num"
_W_LVL = f"{_W}lvl"
_W_NUMFMT = f"{_W}numFmt"
_W_START = f"{_W}start"

_SAFE_DOC_FILENAME_STOP_WORDS: Final[frozenset[str]] = frozenset(
    {
        "what",
        "whats",
        "when",
        "where",
        "which",
        "whom",
        "from",
        "about",
        "with",
        "does",
        "this",
        "that",
        "these",
        "those",
        "have",
        "info",
        "information",
        "details",
        "file",
        "document",
        "docs",
        "docx",
        "page",
        "pages",
        "tell",
        "show",
        "give",
        "find",
        "list",
        "please",
        "there",
        "their",
        "your",
        "they",
        "them",
        "read",
        "check",
        "search",
        "look",
        "said",
        "says",
        "say",
    }
)


class EmptyDocumentTextError(PDFProcessingError):
    def __init__(self, detail: str = EMPTY_WORD_MESSAGE) -> None:
        super().__init__(detail, status_code=422)


def validate_document_extension(filename: str | None) -> tuple[str, str]:
    """Ensure filename ends with .pdf, .docx, or .doc and return (safe_name, file_type)."""
    safe_name = sanitize_filename(filename)
    if not safe_name:
        raise InvalidPDFError("Missing filename. Supported formats: PDF, DOCX, DOC.")

    lower = safe_name.lower()
    for ext in SUPPORTED_EXTENSIONS:
        if lower.endswith(ext):
            return safe_name, ext.lstrip(".")

    raise InvalidPDFError(
        "Unsupported file type. Please upload a PDF (.pdf) or Word document (.docx, .doc)."
    )


def validate_document_bytes(
    filename: str | None,
    file_bytes: bytes,
    max_size_bytes: int = MAX_FILE_SIZE_BYTES,
) -> tuple[str, str]:
    """Validate extension, size, non-emptiness, and format magic bytes."""
    safe_name, file_type = validate_document_extension(filename)

    if len(file_bytes) > max_size_bytes:
        max_mb = max(1, max_size_bytes // (1024 * 1024))
        raise FileTooLargeError(max_mb)

    if not file_bytes:
        raise InvalidPDFError("The uploaded file is empty.")

    if file_type == "pdf":
        if not file_bytes.startswith(PDF_MAGIC_BYTES):
            raise InvalidPDFError(
                "Invalid PDF file. The file contents do not start with a valid %PDF- header."
            )
    elif file_type == "docx":
        if file_bytes.startswith(OLE2_MAGIC_BYTES):
            raise InvalidPDFError(
                "Encrypted or password-protected Word documents are not supported."
            )
        if not any(file_bytes.startswith(sig) for sig in ZIP_MAGIC_BYTES):
            raise InvalidPDFError(
                "Invalid .docx file. The file is not a valid Word OOXML archive."
            )
    elif file_type == "doc":
        if not file_bytes.startswith(OLE2_MAGIC_BYTES):
            raise InvalidPDFError(
                "Invalid .doc file. The file does not match the legacy Word (.doc) format."
            )

    return safe_name, file_type


def _parse_numbering_formats(zf: zipfile.ZipFile) -> dict[tuple[str, str], tuple[str, int]]:
    """Map (numId, ilvl) -> (numFmt, start) from word/numbering.xml if present."""
    if "word/numbering.xml" not in zf.namelist():
        return {}
    try:
        root = ET.fromstring(zf.read("word/numbering.xml"))
    except Exception:
        return {}

    abstract_lvls: dict[str, dict[str, tuple[str, int]]] = {}
    for abs_num in root.findall(_W_ABSTRACT_NUM):
        abs_id = abs_num.attrib.get(_W_ABSTRACT_NUM_ID, "")
        if not abs_id:
            continue
        lvl_map: dict[str, tuple[str, int]] = {}
        for lvl in abs_num.findall(_W_LVL):
            ilvl = lvl.attrib.get(_W_ILVL, "0")
            fmt_el = lvl.find(_W_NUMFMT)
            fmt = fmt_el.attrib.get(_W_VAL, "bullet") if fmt_el is not None else "bullet"
            start_el = lvl.find(_W_START)
            try:
                start = int(start_el.attrib.get(_W_VAL, "1")) if start_el is not None else 1
            except ValueError:
                start = 1
            lvl_map[ilvl] = (fmt, start)
        abstract_lvls[abs_id] = lvl_map

    result: dict[tuple[str, str], tuple[str, int]] = {}
    for num in root.findall(_W_NUM):
        num_id = num.attrib.get(_W_NUMID, "")
        abs_ref = num.find(_W_ABSTRACT_NUM_ID)
        abs_id = abs_ref.attrib.get(_W_VAL, "") if abs_ref is not None else ""
        if num_id and abs_id in abstract_lvls:
            for ilvl, spec in abstract_lvls[abs_id].items():
                result[(num_id, ilvl)] = spec
    return result


def _get_heading_level(p_elem: ET.Element) -> int | None:
    """Detect Word heading styles like Heading1..Heading6."""
    p_pr = p_elem.find(_W_PPR)
    if p_pr is None:
        return None
    style_el = p_pr.find(_W_PSTYLE)
    if style_el is None:
        return None
    val = style_el.attrib.get(_W_VAL, "")
    match = re.fullmatch(r"Heading\s*([1-6])", val, re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None


def _extract_paragraph_segments(
    p_elem: ET.Element,
    num_formats: dict[tuple[str, str], tuple[str, int]] | None = None,
    counters: dict[tuple[str, str], int] | None = None,
) -> list[tuple[str, str]]:
    """Extract ordered ('text', str) and ('page_break', '') segments from a <w:p>."""
    segments: list[tuple[str, str]] = []
    buf: list[str] = []

    p_pr = p_elem.find(_W_PPR)
    num_pr = p_pr.find(_W_NUMPR) if p_pr is not None else None
    if num_pr is not None:
        num_id_el = num_pr.find(_W_NUMID)
        ilvl_el = num_pr.find(_W_ILVL)
        num_id = num_id_el.attrib.get(_W_VAL, "") if num_id_el is not None else ""
        ilvl = ilvl_el.attrib.get(_W_VAL, "0") if ilvl_el is not None else "0"
        spec = (num_formats or {}).get((num_id, ilvl))
        if spec and spec[0].lower() in ("decimal", "lowerletter", "upperletter", "lowerroman", "upperroman"):
            c_key = (num_id, ilvl)
            c_map = counters if counters is not None else {}
            next_val = c_map.get(c_key, spec[1] - 1) + 1
            c_map[c_key] = next_val
            buf.append(f"{next_val}. ")
        else:
            buf.append("• ")

    def _flush_buf() -> None:
        if buf:
            segments.append(("text", "".join(buf)))
            buf.clear()

    for node in p_elem.iter():
        tag = node.tag
        if tag == _W_T and node.text:
            buf.append(node.text)
        elif tag == _W_TAB:
            buf.append("\t")
        elif tag == _W_CR:
            buf.append("\n")
        elif tag == _W_BR:
            if node.attrib.get(_W_TYPE) == "page":
                _flush_buf()
                segments.append(("page_break", ""))
            else:
                buf.append("\n")
        elif tag == _W_LAST_PAGE_BREAK:
            _flush_buf()
            segments.append(("page_break", ""))

    _flush_buf()
    return segments


def _extract_table_text(tbl_elem: ET.Element) -> str:
    """Flatten a Word <w:tbl> into readable pipe-delimited rows."""
    rows: list[str] = []
    for tr in tbl_elem.findall(_W_TR):
        cells: list[str] = []
        for tc in tr.findall(_W_TC):
            cell_parts: list[str] = []
            for p in tc.findall(_W_P):
                segs = _extract_paragraph_segments(p)
                text = "".join(val for kind, val in segs if kind == "text").strip()
                if text:
                    cell_parts.append(re.sub(r"\s+", " ", text))
            cell_text = " ".join(cell_parts).strip()
            cells.append(cell_text)
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows).strip()


@dataclass
class _Block:
    text: str
    headings: tuple[str, ...]  # the open headings, outermost first
    is_heading: bool = False


def _paginate_logical_blocks(blocks: list[_Block], target_chars: int = LOGICAL_PAGE_CHARS) -> list[list[_Block]]:
    """Group paragraphs into logical pages when a .docx lacks page-break markers."""
    pages: list[list[_Block]] = []
    current: list[_Block] = []
    current_len = 0

    for block in blocks:
        block_len = len(block.text)
        if current and current_len + block_len + 2 > target_chars:
            pages.append(current)
            current = [block]
            current_len = block_len
        else:
            current.append(block)
            current_len += block_len + (2 if len(current) > 1 else 0)

    if current:
        pages.append(current)
    return pages


def _split_into_sections(blocks: list[_Block]) -> list[tuple[tuple[str, ...], str]]:
    """(headings, text) for each run of paragraphs under one heading. A heading without text of its own
    stays with the section that follows it."""
    sections: list[tuple[tuple[str, ...], str]] = []
    texts: list[str] = []
    headings: tuple[str, ...] = ()
    has_body = False
    for block in blocks:
        if has_body and block.headings != headings:
            sections.append((headings, "\n\n".join(texts)))
            texts, has_body = [], False
        texts.append(block.text)
        headings = block.headings
        has_body = has_body or not block.is_heading
    if texts:
        sections.append((headings, "\n\n".join(texts)))
    return sections


def _article_of(headings: tuple[str, ...]) -> str | None:
    for heading in reversed(headings):
        match = _ARTICLE_NUM_EXTRACT_RE.search(heading)
        if match:
            return match.group(1)
    return None


def extract_and_chunk_docx_report(
    file_bytes: bytes,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> tuple[int, list[dict[str, int | str]], dict[str, Any]]:
    """Extract paragraphs, headings, real list numbering, and tables from a .docx archive."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(file_bytes))
    except Exception as exc:
        raise InvalidPDFError("Unable to open .docx file. It may be corrupted.") from exc

    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_DOCX_ENTRY_COUNT:
            raise InvalidPDFError("Invalid .docx file: archive contains too many entries.")
        total_uncompressed = sum(info.file_size for info in infos)
        if total_uncompressed > MAX_DOCX_UNCOMPRESSED_BYTES:
            raise InvalidPDFError("Invalid .docx file: uncompressed content exceeds safety limit.")

        if "word/document.xml" not in zf.namelist():
            raise InvalidPDFError(
                "Invalid .docx file: missing word/document.xml inside archive."
            )

        num_formats = _parse_numbering_formats(zf)
        try:
            xml_bytes = zf.read("word/document.xml")
            root = ET.fromstring(xml_bytes)
        except Exception as exc:
            raise InvalidPDFError("Failed to parse Word XML content.") from exc

    body = root.find(_W_BODY)
    if body is None:
        raise EmptyDocumentTextError()

    pages_blocks: list[list[_Block]] = [[]]
    saw_page_break = False
    num_counters: dict[tuple[str, str], int] = {}
    heading_path: list[str] = []

    def _push_block(block_text: str, *, is_heading: bool = False) -> None:
        cleaned = block_text.strip()
        if cleaned:
            pages_blocks[-1].append(_Block(cleaned, tuple(heading_path), is_heading))

    def _new_page() -> None:
        nonlocal saw_page_break
        saw_page_break = True
        if pages_blocks[-1]:
            pages_blocks.append([])

    for child in list(body):
        if child.tag == _W_P:
            h_level = _get_heading_level(child)
            segments = _extract_paragraph_segments(child, num_formats=num_formats, counters=num_counters)
            pending: list[str] = []
            for kind, val in segments:
                if kind == "page_break":
                    if pending:
                        _push_block("".join(pending))
                        pending.clear()
                    _new_page()
                else:
                    pending.append(val)
            if pending:
                text_val = "".join(pending).strip()
                if h_level is None and _is_article_heading(text_val) and text_val[-1] not in ".;,።፤፣":
                    h_level = 1  # typed as normal text, which is common in contracts
                if h_level is not None and text_val:
                    heading_path = heading_path[: max(0, h_level - 1)]
                    heading_path.append(text_val)
                    _push_block(text_val, is_heading=True)
                elif text_val:
                    _push_block(text_val)
        elif child.tag == _W_TBL:
            tbl_text = _extract_table_text(child)
            if tbl_text:
                _push_block(tbl_text)

    if not saw_page_break:
        all_blocks = pages_blocks[0]
        raw_pages = _paginate_logical_blocks(all_blocks)
    else:
        raw_pages = [blocks for blocks in pages_blocks if blocks]

    page_count = max(1, len(raw_pages)) if raw_pages else 0
    chunks: list[dict[str, int | str]] = []
    warnings: list[str] = []
    if not saw_page_break and page_count > 1:
        warnings.append(
            "This Word document has no explicit page breaks; page numbers are estimated sections."
        )

    for page_number, blocks in enumerate(raw_pages, start=1):
        chunk_index = 0
        for headings, text in _split_into_sections(blocks):
            for content in chunk_text(
                normalize_page_text(text), chunk_size=chunk_size, chunk_overlap=chunk_overlap
            ):
                chunks.append(
                    build_chunk_record(
                        page_number=page_number,
                        chunk_index=chunk_index,
                        content=content,
                        section_title=headings[-1] if headings else None,
                        article_number=_article_of(headings),
                        extraction_version=DOCX_EXTRACTION_VERSION,
                    )
                )
                chunk_index += 1

    if not chunks:
        raise EmptyDocumentTextError()

    report: dict[str, Any] = {
        "skipped_pages": [],
        "low_quality_pages": [],
        "corrupted_pages": [],
        "pdfplumber_pages": [],
        "structured_clauses": False,
        "page_source": "explicit" if saw_page_break else "estimated",
        "warnings": warnings,
    }
    return page_count, chunks, report


def extract_and_chunk_docx(
    file_bytes: bytes,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> tuple[int, list[dict[str, int | str]]]:
    """Extract paragraphs and tables from a .docx archive in exact reading order."""
    page_count, chunks, _report = extract_and_chunk_docx_report(
        file_bytes, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    return page_count, chunks


def _convert_doc_with_word_com(doc_path: Path, docx_path: Path) -> bool:
    """Attempt legacy .doc -> .docx conversion using Microsoft Word COM (Windows)."""
    if os.name != "nt":
        return False
    try:
        import pythoncom
        import win32com.client
    except ImportError:
        return False

    word = None
    document = None
    pythoncom.CoInitialize()
    try:
        word = win32com.client.DispatchEx("Word.Application")
        word.Visible = False
        word.DisplayAlerts = 0
        document = word.Documents.Open(str(doc_path), ReadOnly=True)
        # 16 = wdFormatXMLDocument (.docx)
        document.SaveAs2(str(docx_path), FileFormat=16)
        return docx_path.exists() and docx_path.stat().st_size > 0
    except Exception:
        return False
    finally:
        if document is not None:
            try:
                document.Close(False)
            except Exception:
                pass
        if word is not None:
            try:
                word.Quit()
            except Exception:
                pass
        pythoncom.CoUninitialize()


def _convert_doc_with_libreoffice(doc_path: Path, out_dir: Path) -> Path | None:
    """Attempt legacy .doc -> .docx conversion using LibreOffice if available."""
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        return None
    try:
        subprocess.run(
            [
                soffice,
                "--headless",
                "--convert-to",
                "docx",
                "--outdir",
                str(out_dir),
                str(doc_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=60,
        )
        converted = out_dir / (doc_path.stem + ".docx")
        if converted.exists() and converted.stat().st_size > 0:
            return converted
    except Exception:
        return None
    return None


def extract_and_chunk_doc(
    file_bytes: bytes,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> tuple[int, list[dict[str, int | str]]]:
    """Convert a legacy .doc file to .docx (Word COM or LibreOffice) and extract it."""
    with tempfile.TemporaryDirectory(prefix="tarvis_doc_") as tmpdir:
        tmp_path = Path(tmpdir)
        doc_path = tmp_path / "input.doc"
        docx_path = tmp_path / "input.docx"
        doc_path.write_bytes(file_bytes)

        converted = _convert_doc_with_word_com(doc_path, docx_path)
        if converted:
            return extract_and_chunk_docx(
                docx_path.read_bytes(),
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )

        lo_path = _convert_doc_with_libreoffice(doc_path, tmp_path)
        if lo_path is not None:
            return extract_and_chunk_docx(
                lo_path.read_bytes(),
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )

    raise EmptyDocumentTextError(LEGACY_DOC_UNAVAILABLE_MESSAGE)


def extract_and_chunk_document_report(
    file_bytes: bytes,
    file_type: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> tuple[int, list[dict[str, int | str]], dict[str, Any]]:
    """Dispatch extraction and return (page_count, chunks, extraction_report)."""
    kind = file_type.lower().lstrip(".")
    if kind == "pdf":
        return extract_and_chunk_pdf_report(
            file_bytes, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
    empty_report: dict[str, Any] = {
        "skipped_pages": [],
        "low_quality_pages": [],
        "corrupted_pages": [],
        "pdfplumber_pages": [],
        "structured_clauses": False,
        "warnings": [],
    }
    if kind == "docx":
        return extract_and_chunk_docx_report(
            file_bytes, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
    if kind == "doc":
        pc, ch = extract_and_chunk_doc(
            file_bytes, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        return pc, ch, empty_report
    raise InvalidPDFError(f"Unsupported document type: {file_type!r}.")


def extract_and_chunk_document(
    file_bytes: bytes,
    file_type: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> tuple[int, list[dict[str, int | str]]]:
    """Dispatch extraction by validated document type ('pdf', 'docx', 'doc')."""
    page_count, chunks, _report = extract_and_chunk_document_report(
        file_bytes, file_type=file_type, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    return page_count, chunks


def _light_stem(token: str) -> str:
    if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


_DOC_TOKEN_RE = re.compile(r"[a-zA-Z0-9\u1200-\u137F]{2,}")


def infer_document_scope_from_query(
    query: str,
    documents: list[dict],
) -> tuple[int | None, list[dict]]:
    """Detect when a query explicitly names uploaded document(s).

    Returns:
      - (doc_id, []) when exactly one document matches uniquely.
      - (None, matched_docs) when multiple documents match ambiguously.
      - (None, []) when no document name matches.
    """
    if not query or len(documents) < 2:
        return None, []
    named = find_named_documents(query, documents)
    if len(named) == 1:
        return int(named[0]["id"]), []
    return None, named


def infer_document_id_from_query(
    query: str,
    documents: list[dict],
) -> int | None:
    """Return a document's ID only when the query uniquely names one uploaded file."""
    doc_id, _ambiguous = infer_document_scope_from_query(query, documents)
    return doc_id


_SCOPE_PHRASE_EN_RE = re.compile(
    r"\b(?:in|from|inside)\s+(?:the\s+)?[a-z0-9_.\- ]{2,40}?\s+"
    r"(?:file|doc|docx|pdf|document|contract|manual|agreement|policy|handbook|report|guide|lease)\b",
    re.IGNORECASE,
)


def strip_document_scope_phrase(query: str, filename: str | None) -> str:
    """Remove an explicit 'in the <file> file' clause before searching inside that file.

    Prevents the filename word itself (e.g. 'machinery') from matching unrelated clauses
    when the actual topic terms ('insurance', 'premium') are absent from the document.
    """
    cleaned = (query or "").strip()
    if not cleaned or not filename:
        return cleaned
    stem_tokens = {
        _light_stem(t.lower()) if not any("\u1200" <= ch <= "\u137F" for ch in t) else t.lower()
        for t in _DOC_TOKEN_RE.findall(Path(filename).stem)
        if t.lower() not in _SAFE_DOC_FILENAME_STOP_WORDS and len(t) >= 2
    }
    if not stem_tokens:
        return cleaned

    def _drop_if_matches(match: re.Match[str]) -> str:
        phrase = match.group(0)
        phrase_tokens = {
            _light_stem(t.lower()) if not any("\u1200" <= ch <= "\u137F" for ch in t) else t.lower()
            for t in _DOC_TOKEN_RE.findall(phrase)
            if t.lower() not in _SAFE_DOC_FILENAME_STOP_WORDS and len(t) >= 2
        }
        if phrase_tokens & stem_tokens:
            return " "
        return phrase

    stripped = _SCOPE_PHRASE_EN_RE.sub(_drop_if_matches, cleaned)
    stripped = re.sub(r"\s+", " ", stripped).strip(" ?.,!")
    return stripped if len(stripped) >= 3 else cleaned


__all__ = [
    "EMPTY_WORD_MESSAGE",
    "LEGACY_DOC_UNAVAILABLE_MESSAGE",
    "SUPPORTED_EXTENSIONS",
    "EmptyDocumentTextError",
    "EmptyPDFTextError",
    "FileTooLargeError",
    "InvalidPDFError",
    "PDFProcessingError",
    "compute_sha256",
    "extract_and_chunk_doc",
    "extract_and_chunk_document",
    "extract_and_chunk_document_report",
    "extract_and_chunk_docx",
    "extract_and_chunk_pdf",
    "extract_and_chunk_pdf_report",
    "infer_document_id_from_query",
    "infer_document_scope_from_query",
    "strip_document_scope_phrase",
    "validate_document_bytes",
    "validate_document_extension",
]
