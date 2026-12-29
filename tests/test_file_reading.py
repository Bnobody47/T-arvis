"""What T-arvis reads from PDF and Word files. The samples were saved by Microsoft Word."""

from __future__ import annotations

from pathlib import Path
import shutil

import fitz
import pytest

from tarvis.ingestion import documents, ocr, pdf
from tarvis.ingestion.documents import extract_and_chunk_document_report
from tarvis.ingestion.pdf import InvalidPDFError, chunk_text
from tarvis.ingestion.word import _Numbering
import xml.etree.ElementTree as ET

FILES = Path(__file__).parent / "files"
NS = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
needs_libreoffice = pytest.mark.skipif(not shutil.which("soffice"), reason="LibreOffice is not installed")


def read(data: bytes, kind: str) -> tuple[int, list[dict]]:
    pages, chunks, _ = extract_and_chunk_document_report(data, kind)
    return pages, chunks


def text_of(chunks: list[dict]) -> str:
    return "\n".join(c["content"] for c in chunks)


def test_word_file_is_read_completely_and_only_once() -> None:
    text = text_of(read((FILES / "everything.docx").read_bytes(), "docx")[1])
    for part in (
        "BODYPLAIN normal text.",
        "CONTROLTEXT contract number 7781",  # form field
        "BOXTEXT emergency phone 0911223344",  # text box, stored twice in the file
        "FOOTNOTETEXT penalty is 5 percent",
        "HEADERTEXT Ref 5512",
        "CELLC | NESTEDONE, NESTEDTWO",  # table inside a table
        "TRACK keepword INSERTEDWORD end.",
    ):
        assert text.count(part) == 1, part
    assert "dropword" not in text


def test_automatic_numbers_look_like_in_word() -> None:
    xml = f"""<w:numbering {NS}><w:abstractNum w:abstractNumId="1">
      <w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="Article %1"/></w:lvl>
      <w:lvl w:ilvl="1"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%1.%2"/></w:lvl>
      <w:lvl w:ilvl="2"><w:start w:val="1"/><w:numFmt w:val="lowerLetter"/><w:lvlText w:val="(%3)"/></w:lvl>
      </w:abstractNum><w:num w:numId="5"><w:abstractNumId w:val="1"/></w:num>
      <w:num w:numId="6"><w:abstractNumId w:val="1"/><w:lvlOverride w:ilvl="0"><w:startOverride w:val="1"/>
      </w:lvlOverride></w:num></w:numbering>"""
    numbering = _Numbering(ET.fromstring(xml))
    labels = [numbering.next_label("5", level) for level in (0, 1, 2, 2, 1, 0, 1)]
    assert labels == ["Article 1 ", "1.1 ", "(a) ", "(b) ", "1.2 ", "Article 2 ", "2.1 "]
    assert numbering.next_label("6", 0) == "Article 1 "
    assert numbering.next_label("0", 0) == ""


def test_long_tables_keep_whole_rows_and_column_names() -> None:
    rows = [f"Part {n} | {n * 10} Birr | {n + 5}" for n in range(1, 101)]
    chunks = chunk_text("Price list\n\n" + "\n".join(["Item | Price | Stock", *rows]) + "\n\nEnd note.", 500, 60)
    assert all(len(c) <= 500 and "Item | Price | Stock" in c for c in chunks)
    found = [line for c in chunks for line in c.split("\n") if line.startswith("Part ")]
    assert found == rows
    assert chunks[0].startswith("Price list") and chunks[-1].endswith("End note.")


def make_pdf(*lines: tuple[float, float, str]) -> fitz.Document:
    doc = fitz.open()
    page = doc.new_page()
    for x, y, text in lines:
        page.insert_text((x, y), text)
    return doc


def test_pdf_table_without_borders_keeps_rows_together() -> None:
    cells = [(72 + 150 * c, 100 + 20 * r, t) for r, row in enumerate(
        [("Item", "Price", "Stock"), ("Drill", "900 Birr", "6"), ("Saw", "450 Birr", "7"), ("Pump", "80 Birr", "9")]
    ) for c, t in enumerate(row)]  # fmt: skip
    doc = make_pdf((72, 60, "Tool prices for the main store."), *cells, (72, 220, "Prices include tax."))
    text = text_of(read(doc.tobytes(), "pdf")[1])
    assert "Item | Price | Stock\nDrill | 900 Birr | 6\nSaw | 450 Birr | 7\nPump | 80 Birr | 9" in text
    assert text.index("Tool prices") < text.index("Drill") < text.index("Prices include tax.")


def test_pdf_text_before_the_first_article_is_not_part_of_the_last_one() -> None:
    doc = make_pdf(
        (72, 60, "This lease is between Abay and Selam."),
        (72, 100, "Article 1 Term"),
        (72, 120, "It runs for 18 months."),
        (72, 160, "Article 2 Rent"),
        (72, 180, "The rent is 500 Birr."),
    )
    _, chunks = read(doc.tobytes(), "pdf")
    assert [c["article_number"] for c in chunks] == [None, "1", "2"]


def test_scan_with_a_stamped_line_still_goes_through_text_recognition(monkeypatch: pytest.MonkeyPatch) -> None:
    picture = make_pdf((72, 100, "photo"))[0].get_pixmap(dpi=72)
    doc = make_pdf()
    doc[0].insert_image(doc[0].rect, pixmap=picture)
    doc[0].insert_text((200, 830), "Scanned by CamScanner")
    monkeypatch.setattr(pdf, "ENABLE_OCR", True)
    monkeypatch.setattr(ocr, "ocr_pdf_page", lambda _page: "The guard is paid 1,150 Birr every month by the company.")
    assert "1,150 Birr" in text_of(read(doc.tobytes(), "pdf")[1])


def test_old_word_file_says_why_it_cannot_be_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(documents, "_convert_doc_with_word_com", lambda *_: False)
    monkeypatch.setattr(documents, "_find_libreoffice", lambda: None)
    with pytest.raises(InvalidPDFError, match="LibreOffice is not installed"):
        read((FILES / "lease.doc").read_bytes(), "doc")


@needs_libreoffice
def test_old_word_file() -> None:
    _, chunks = read((FILES / "lease.doc").read_bytes(), "doc")
    rent = next(c for c in chunks if c["article_number"] == "2")
    assert "47,500 Birr" in rent["content"] and "Toyota van | AA-55128 | 62,000 Birr" in rent["content"]


@needs_libreoffice
def test_damaged_old_word_file_is_refused() -> None:
    with pytest.raises(InvalidPDFError, match="damaged or password-protected"):
        read((FILES / "lease.doc").read_bytes()[:3000], "doc")
