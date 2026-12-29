"""Reads everything a person sees in a .docx file, in reading order.

Covers paragraphs, automatic numbering, tables (also nested), form fields, text boxes, footnotes and
page headers. Deleted text of tracked changes and hidden copies of text boxes are left out.
"""

from __future__ import annotations

from collections.abc import Iterator
import posixpath
import re
from typing import Final
import xml.etree.ElementTree as ET
import zipfile

PAGE_BREAK: Final = None  # stands for a page break in a list of text pieces

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
_REL_ID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
_STRICT_NS = b"http://purl.oclc.org/ooxml/wordprocessingml/main"
_NORMAL_NS = b"http://schemas.openxmlformats.org/wordprocessingml/2006/main"

_P, _TBL, _TR, _TC, _SDT, _VAL = (_W + n for n in ("p", "tbl", "tr", "tc", "sdt", "val"))
_WRAPPERS = {_W + n for n in ("customXml", "ins", "moveTo", "sdtContent")}
_SKIPPED = {_W + n for n in ("pPr", "rPr", "sdtPr", "del", "moveFrom")}
_CHARACTERS = {_W + "tab": "\t", _W + "cr": "\n", _W + "noBreakHyphen": "-"}
_NOTES = {_W + "footnoteReference": "footnotes", _W + "endnoteReference": "endnotes"}

_HEADING_NAME_RE = re.compile(r"heading\s*([1-6])", re.IGNORECASE)
_LEVEL_RE = re.compile(r"%([1-9])")
_ROMAN = ((1000, "m"), (900, "cm"), (500, "d"), (400, "cd"), (100, "c"), (90, "xc"), (50, "l"), (40, "xl"),
          (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i"))  # fmt: skip


def _val(parent: ET.Element | None, name: str, default: str = "") -> str:
    found = parent.find(_W + name) if parent is not None else None
    return found.attrib.get(_VAL, default) if found is not None else default


def _number_text(number: int, fmt: str) -> str:
    kind = fmt.lower()
    if kind.endswith("letter"):
        text = chr(ord("a") + (number - 1) % 26) * ((number - 1) // 26 + 1) if number > 0 else str(number)
    elif kind.endswith("roman"):
        text, rest = "", number
        for value, letters in _ROMAN:
            text += letters * (rest // value)
            rest %= value
    else:
        return f"{number:02d}" if kind == "decimalzero" else str(number)
    return text.upper() if kind.startswith("upper") else text


class _Numbering:
    """Works out the numbers Word shows but does not store as text, such as "Article 3" or "2.1"."""

    def __init__(self, root: ET.Element | None) -> None:
        # list id -> level -> (number format, start, text pattern)
        self._lists: dict[str, dict[int, tuple[str, int, str]]] = {}
        self._list_of: dict[str, str] = {}
        self._restarts: dict[str, dict[int, int]] = {}
        self._counts: dict[str, dict[int, int]] = {}
        if root is None:
            return
        for abstract in root.findall(_W + "abstractNum"):
            levels = {}
            for level in abstract.findall(_W + "lvl"):
                index = int(level.attrib.get(_W + "ilvl", "0"))
                start = int(_val(level, "start", "1") or 1)
                levels[index] = (_val(level, "numFmt", "bullet"), start, _val(level, "lvlText", f"%{index + 1}."))
            self._lists[abstract.attrib.get(_W + "abstractNumId", "")] = levels
        for num in root.findall(_W + "num"):
            num_id = num.attrib.get(_W + "numId", "")
            self._list_of[num_id] = _val(num, "abstractNumId")
            self._restarts[num_id] = {
                int(o.attrib.get(_W + "ilvl", "0")): int(_val(o, "startOverride"))
                for o in num.findall(_W + "lvlOverride")
                if _val(o, "startOverride")
            }

    def next_label(self, num_id: str, level: int) -> str:
        if num_id in ("", "0"):
            return ""
        list_id = self._list_of.get(num_id, "")
        levels = self._lists.get(list_id, {})
        fmt, start, pattern = levels.get(level, ("bullet", 1, ""))
        if fmt == "bullet":
            return "• "
        counts = self._counts.setdefault(list_id, {})
        for restarted, first in self._restarts.pop(num_id, {}).items():
            counts[restarted] = first - 1
        counts[level] = counts.get(level, start - 1) + 1
        for deeper in [n for n in counts if n > level]:
            del counts[deeper]

        def shown(match: re.Match[str]) -> str:
            index = int(match.group(1)) - 1
            level_fmt, level_start, _ = levels.get(index, ("decimal", 1, ""))
            return _number_text(counts.setdefault(index, level_start), level_fmt)

        label = "" if fmt == "none" else _LEVEL_RE.sub(shown, pattern).strip()
        return f"{label} " if label else ""


class WordFile:
    """An opened .docx archive. Raises KeyError or ParseError when the main text is missing or broken."""

    def __init__(self, archive: zipfile.ZipFile) -> None:
        self._zip = archive
        self._names = set(archive.namelist())
        self._main = self._related("", "officeDocument") or ["word/document.xml"]
        self.body = self._parse(self._main[0]).find(_W + "body")
        self._styles = {s.attrib.get(_W + "styleId", ""): s for s in self._children("styles", "style")}
        self._numbering = _Numbering(self._part("numbering"))
        self._notes = {
            kind: {n.attrib.get(_W + "id", ""): n for n in self._children(kind, kind[:-1])}
            for kind in ("footnotes", "endnotes")
        }

    # --- parts of the archive ---

    def _parse(self, name: str) -> ET.Element:
        return ET.fromstring(self._zip.read(name).replace(_STRICT_NS, _NORMAL_NS))

    def _related(self, source: str, kind: str) -> list[str]:
        """Names of the parts of one kind that `source` points to ("" is the whole file)."""
        folder, base = posixpath.split(source)
        rels = posixpath.join(folder, "_rels", f"{base}.rels")
        if rels not in self._names:
            return []
        found = []
        for rel in ET.fromstring(self._zip.read(rels)):
            if rel.attrib.get("Type", "").endswith(f"/{kind}"):
                name = posixpath.normpath(posixpath.join("/", folder, rel.attrib.get("Target", ""))).lstrip("/")
                if name in self._names:
                    found.append(name)
        return found

    def _part(self, kind: str) -> ET.Element | None:
        """Helpful but not essential, so a broken one does not stop the reading."""
        names = self._related(self._main[0], kind) or [n for n in (f"word/{kind}.xml",) if n in self._names]
        try:
            return self._parse(names[0]) if names else None
        except ET.ParseError:
            return None

    def _children(self, kind: str, tag: str) -> list[ET.Element]:
        root = self._part(kind)
        return root.findall(_W + tag) if root is not None else []

    # --- styles ---

    def _style_chain(self, p: ET.Element) -> Iterator[ET.Element]:
        """The paragraph's own settings, then its style and the styles that one builds on."""
        own = p.find(_W + "pPr")
        if own is not None:
            yield own
        style_id, seen = _val(own, "pStyle"), set()
        while style_id in self._styles and style_id not in seen:
            seen.add(style_id)
            style = self._styles[style_id]
            settings = style.find(_W + "pPr")
            if settings is not None:
                yield settings
            style_id = _val(style, "basedOn")

    def heading_level(self, p: ET.Element) -> int | None:
        style_id, seen = _val(p.find(_W + "pPr"), "pStyle"), set()
        while style_id and style_id not in seen:
            seen.add(style_id)
            style = self._styles.get(style_id)
            for name in (_val(style, "name"), style_id):
                if match := _HEADING_NAME_RE.fullmatch(name):
                    return int(match.group(1))
            style_id = _val(style, "basedOn")
        for settings in self._style_chain(p):
            outline = _val(settings, "outlineLvl")
            if outline:
                return int(outline) + 1 if int(outline) < 6 else None
        return None

    def _label(self, p: ET.Element) -> str:
        num_id, level = "", ""
        for settings in self._style_chain(p):
            num = settings.find(_W + "numPr")
            if num is not None:
                num_id, level = num_id or _val(num, "numId"), level or _val(num, "ilvl")
        return self._numbering.next_label(num_id, int(level or 0))

    # --- text ---

    def blocks(self, parent: ET.Element, wanted: tuple[str, ...] = (_P, _TBL)) -> Iterator[ET.Element]:
        """Direct children of the wanted kinds, also those inside form fields and tracked insertions."""
        for child in parent:
            if child.tag in wanted:
                yield child
            elif child.tag in _WRAPPERS:
                yield from self.blocks(child, wanted)
            elif child.tag == _SDT and not _is_placeholder(child):
                yield from self.blocks(child, wanted)
            elif child.tag == _MC + "AlternateContent" and len(child):
                yield from self.blocks(child[0], wanted)

    def _walk(self, node: ET.Element, out: list[str | None], boxes: list[ET.Element], notes: list[str]) -> None:
        for child in node:
            tag = child.tag
            if tag == _W + "t":
                out.append(child.text or "")
            elif tag in _CHARACTERS:
                out.append(_CHARACTERS[tag])
            elif tag == _W + "br":
                out.append(PAGE_BREAK if child.attrib.get(_W + "type") == "page" else "\n")
            elif tag == _W + "lastRenderedPageBreak":
                out.append(PAGE_BREAK)
            elif tag == _W + "txbxContent":
                boxes.append(child)
            elif tag in _NOTES:
                note = self._notes[_NOTES[tag]].get(child.attrib.get(_W + "id", ""))
                text = self._plain(note) if note is not None else ""
                if text:
                    notes.append(text)
            elif tag == _MC + "AlternateContent" and len(child):
                self._walk(child[0], out, boxes, notes)  # the others repeat it for old programs
            elif tag not in _SKIPPED and not (tag == _SDT and _is_placeholder(child)):
                self._walk(child, out, boxes, notes)

    def paragraph(self, p: ET.Element) -> tuple[list[str | None], list[str]]:
        """(text pieces with PAGE_BREAK between pages, texts of its boxes and footnotes)"""
        out: list[str | None] = []
        boxes: list[ET.Element] = []
        notes: list[str] = []
        self._walk(p, out, boxes, notes)
        label = self._label(p)
        if label and any(piece and piece.strip() for piece in out):
            first = next(i for i, piece in enumerate(out) if piece is not PAGE_BREAK)
            out.insert(first, label)
        extras = [text for box in boxes if (text := self._plain(box, "\n"))]
        return out, extras + [f"Footnote: {note}" for note in notes]

    def _plain(self, parent: ET.Element, separator: str = " ") -> str:
        """All text inside a table cell, text box, footnote or page header."""
        parts: list[str] = []
        for block in self.blocks(parent):
            if block.tag == _TBL:
                rows = [row.replace(" | ", ", ") for row, _ in self.table_rows(block)]
                parts.append("; ".join(rows))
            else:
                pieces, extras = self.paragraph(block)
                parts.append(" ".join("".join(piece or " " for piece in pieces).split()))
                parts.extend(extras)
        return separator.join(part for part in parts if part)

    def table_rows(self, table: ET.Element) -> Iterator[tuple[str, bool]]:
        """(cells joined with "|", whether a new page starts at this row)"""
        for row in self.blocks(table, (_TR,)):
            if row.find(f"{_W}trPr/{_W}del") is not None:
                continue
            cells = [" ".join(self._plain(cell).split()) for cell in self.blocks(row, (_TC,))]
            if any(cells):
                yield " | ".join(cells), row.find(f".//{_W}lastRenderedPageBreak") is not None

    def page_headers(self) -> list[str]:
        """Each different page header and footer once. Bare page numbers are left out."""
        texts: list[str] = []
        used = {
            ref.attrib.get(_REL_ID)
            for kind in ("headerReference", "footerReference")
            for ref in self.body.iter(_W + kind)
        }
        if not used:
            return texts
        for kind in ("header", "footer"):
            for name in self._related(self._main[0], kind):
                try:
                    text = self._plain(self._parse(name))
                except ET.ParseError:
                    continue
                words = re.sub(r"\b(?:page|of|ገጽ|ገፅ)\b|[\W\d_]", "", text, flags=re.IGNORECASE)
                if len(words) >= 3 and text not in texts:
                    texts.append(text)
        return texts


def _is_placeholder(sdt: ET.Element) -> bool:
    """An empty form field, which only shows a hint such as "Click here to enter text"."""
    return sdt.find(f"{_W}sdtPr/{_W}showingPlcHdr") is not None
