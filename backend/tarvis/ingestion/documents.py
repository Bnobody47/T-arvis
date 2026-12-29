"""Unified document validation, extraction, and chunking for PDF and Word files.

Supports:
- .pdf  -> PyMuPDF (fitz), page-by-page extraction
- .docx -> word.py (standard library only), explicit/rendered page breaks,
           logical pagination fallback, zip-bomb guard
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
    split_table,
)
from tarvis.ingestion.word import PAGE_BREAK, WordFile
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
    "Old Word files (.doc) cannot be read on this server because LibreOffice is not installed. "
    "Please save the file as .docx or .pdf and upload again."
)
LEGACY_DOC_UNREADABLE_MESSAGE: Final[str] = (
    "This .doc file could not be opened. It may be damaged or password-protected. "
    "Open it in Word, save it as .docx and upload it again."
)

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

        try:
            word = WordFile(zf)
        except KeyError as exc:
            raise InvalidPDFError("Invalid .docx file: the main text is missing.") from exc
        except Exception as exc:
            raise InvalidPDFError("Failed to parse Word XML content.") from exc
        if word.body is None:
            raise EmptyDocumentTextError()

        pages_blocks: list[list[_Block]] = [[]]
        saw_page_break = False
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

        for child in word.blocks(word.body):
            if child.tag.endswith("}tbl"):
                rows: list[str] = []
                header = ""
                for row, starts_page in word.table_rows(child):
                    if starts_page and rows:
                        _push_block("\n".join(rows))
                        _new_page()
                        rows = [header]  # column names, so the rest of the table still makes sense
                    elif starts_page:
                        _new_page()
                    header = header or row
                    rows.append(row)
                for part in split_table(rows, LOGICAL_PAGE_CHARS) if rows else []:
                    _push_block(part)
                continue
            pieces, extras = word.paragraph(child)
            text_val = ""
            for piece in pieces:
                if piece is PAGE_BREAK:
                    _push_block(text_val)
                    text_val = ""
                    _new_page()
                else:
                    text_val += piece
            text_val = text_val.strip()
            h_level = word.heading_level(child)
            if h_level is None and _is_article_heading(text_val) and text_val[-1] not in ".;,።፤፣":
                h_level = 1  # typed as normal text, which is common in contracts
            if text_val.endswith((".", ";", "።", "፤")) and not _is_article_heading(text_val):
                h_level = None  # a whole sentence: contracts often give clauses a heading style
            if h_level is not None and text_val:
                heading_path = [*heading_path[: h_level - 1], text_val]
                _push_block(text_val, is_heading=True)
            else:
                _push_block(text_val)
            for extra in extras:
                _push_block(extra)

        headers = word.page_headers()
        if headers and any(pages_blocks):
            pages_blocks[0].insert(0, _Block("\n".join(headers), ()))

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


def _find_libreoffice() -> str | None:
    return shutil.which("soffice") or shutil.which("libreoffice")


def _convert_doc_with_libreoffice(doc_path: Path, out_dir: Path) -> Path | None:
    """Attempt legacy .doc -> .docx conversion using LibreOffice if available."""
    soffice = _find_libreoffice()
    if not soffice:
        return None
    try:
        subprocess.run(
            [
                soffice,
                "--headless",
                f"-env:UserInstallation={(out_dir / 'profile').as_uri()}",
                # Without this, a damaged file is opened as plain text and becomes pages of garbage.
                "--infilter=MS Word 97",
                "--convert-to",
                "docx",
                "--outdir",
                str(out_dir),
                str(doc_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=180,
        )
        converted = out_dir / (doc_path.stem + ".docx")
        if converted.exists() and converted.stat().st_size > 0:
            return converted
    except Exception:
        return None
    return None


def _convert_doc(file_bytes: bytes) -> bytes:
    """Convert a legacy .doc file to .docx with Word or LibreOffice."""
    with tempfile.TemporaryDirectory(prefix="tarvis_doc_") as tmpdir:
        tmp_path = Path(tmpdir)
        doc_path = tmp_path / "input.doc"
        docx_path = tmp_path / "input.docx"
        doc_path.write_bytes(file_bytes)
        if _convert_doc_with_word_com(doc_path, docx_path):
            return docx_path.read_bytes()
        converted = _convert_doc_with_libreoffice(doc_path, tmp_path)
        if converted is not None:
            return converted.read_bytes()
    raise InvalidPDFError(LEGACY_DOC_UNREADABLE_MESSAGE if _find_libreoffice() else LEGACY_DOC_UNAVAILABLE_MESSAGE)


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
    if kind == "doc":
        page_count, chunks, report = extract_and_chunk_docx_report(
            _convert_doc(file_bytes), chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        report["page_source"] = "estimated"
        if len(chunks) > 1:
            report["warnings"] = ["Old Word files (.doc) do not store page numbers, so they are estimated."]
        return page_count, chunks, report
    if kind == "docx":
        return extract_and_chunk_docx_report(
            file_bytes, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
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
