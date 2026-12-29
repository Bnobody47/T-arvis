"""Which document does a question name? Sharing a topic word with a filename is not naming it."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from tarvis.nlp.amharic_nlp import contains_ethiopic, normalize_ethiopic_orthography

_KINDS = frozenset(
    "file doc docx pdf document contract agreement manual policy handbook report guide lease".split()
) | {normalize_ethiopic_orthography(w) for w in ("ሰነድ", "ፋይል", "ውል", "ስምምነት", "መመሪያ", "ፖሊሲ", "ሪፖርት")}
_IGNORED = frozenset("the our my your this that a an of and final copy signed draft version new".split())
_LEADS_TO_NAME = frozenset({"in", "from", "inside", "per", "to", "of"})  # "to": according to
_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u1200-\u135a]+")


def _tokens(text: str) -> list[str]:
    out = []
    for token in _TOKEN_RE.findall(normalize_ethiopic_orthography(text.replace("_", " ")).lower()):
        if contains_ethiopic(token):
            # በቤት / የቤት -> ቤት. The kind of document keeps its full form.
            out.append(token[1:] if len(token) >= 3 and token[0] in "በየከለ" else token)
        else:
            out.append(token[:-1] if len(token) > 4 and token.endswith("s") and token[-2] != "s" else token)
    return out


def _is_version(token: str) -> bool:
    return token in _IGNORED or bool(re.fullmatch(r"v?\d+", token))


def _full_name_score(question: list[str], name: list[str]) -> int:
    """The whole name in one piece, as in "the HR policy" or "Travel_Expenses.docx"."""
    core = [t for t in name if not _is_version(t)]
    if not core:
        return 0
    size = len(core)
    for start in range(len(question) - size + 1):
        if question[start : start + size] != core:
            continue
        following = question[start + size] if start + size < len(question) else ""
        # One word can be part of several names, so it only counts together with the file extension.
        if following in ("pdf", "doc", "docx") or (size > 1 and (following in _KINDS or _KINDS.intersection(core))):
            versions = {t for t in name if _is_version(t)} - _IGNORED
            return 100 * size + len(versions.intersection(question))
    return 0


def _short_name_score(question: list[str], raw: list[str], name: set[str]) -> int:
    """Part of the name in a phrase that points at a document: "in the rental agreement"."""
    best = 0
    for end, token in enumerate(question):
        if token not in _KINDS:
            continue
        for start in range(max(0, end - 4), end):
            leads = question[start - 1] in _LEADS_TO_NAME if start else False
            if not leads and not (contains_ethiopic(raw[start]) and raw[start][0] in "በከ"):
                continue
            words = {t for t in question[start:end] if t not in _IGNORED}
            if words and words <= name:
                best = max(best, len(words))
    return best


def find_named_documents(question: str, documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The documents the question names: none, one, or several that fit equally well."""
    asked = _tokens(question)
    raw = _TOKEN_RE.findall(normalize_ethiopic_orthography(question.replace("_", " ")).lower())
    names = [_tokens(Path(str(doc.get("filename") or "")).stem) for doc in documents]
    for scores in (
        [_full_name_score(asked, name) for name in names],
        [_short_name_score(asked, raw, set(name)) for name in names],
    ):
        best = max(scores, default=0)
        if best:
            return [doc for doc, score in zip(documents, scores, strict=True) if score == best]
    return []
