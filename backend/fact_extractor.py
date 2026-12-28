"""Deterministic contact & identity fact extraction from PDF chunks.

Solves two real-world issues cleanly without waiting on or trusting a 1B LLM:
1. Speed: answers direct name/phone/email queries in milliseconds instead of 8-12s.
2. Accuracy: never drops an unlabelled email like `user@gmail.com` or phone
   number like `+251 940819290` sitting beside pipe-separated CV headers, and
   never triggers small-model privacy over-refusals.
"""

from __future__ import annotations

import re
from typing import Any

from pdf_utils import contains_ethiopic

# Common query words & minor typos (English + Amharic) that still count as pure contact/identity.
_ALLOWED_FILLER_WORDS: frozenset[str] = frozenset(
    {
        "what",
        "whats",
        "hwta",
        "whta",
        "waht",
        "is",
        "are",
        "was",
        "the",
        "his",
        "her",
        "their",
        "your",
        "my",
        "him",
        "he",
        "she",
        "they",
        "them",
        "who",
        "a",
        "an",
        "of",
        "and",
        "or",
        "for",
        "in",
        "on",
        "from",
        "about",
        "to",
        "please",
        "pls",
        "plz",
        "tell",
        "me",
        "give",
        "get",
        "show",
        "find",
        "list",
        "can",
        "you",
        "i",
        "need",
        "want",
        "know",
        "provide",
        "share",
        "full",
        "contact",
        "info",
        "information",
        "details",
        "detail",
        "address",
        "this",
        "that",
        "candidate",
        "candidates",
        "person",
        "persons",
        "applicant",
        "author",
        "owner",
        "user",
        "pdf",
        "cv",
        "resume",
        "file",
        "document",
        "doc",
        "name",
        "names",
        "phone",
        "phoen",
        "fone",
        "number",
        "numbers",
        "num",
        "no",
        "tel",
        "telephone",
        "mobile",
        "cell",
        "whatsapp",
        "call",
        "email",
        "emial",
        "e-mail",
        "mail",
        "gmail",
        "id",
        # Amharic filler & contact tokens
        "ምን",
        "ምንድን",
        "ነው",
        "ናት",
        "ናቸው",
        "ማን",
        "ማነው",
        "ማናት",
        "የእሱ",
        "የእሷ",
        "የእነሱ",
        "እሱ",
        "እሷ",
        "እነሱ",
        "እባክህ",
        "እባክዎ",
        "ንገረኝ",
        "ስጠኝ",
        "አሳየኝ",
        "እና",
        "ወይም",
        "ስለ",
        "ፋይል",
        "ሰነድ",
        "ፒዲኤፍ",
        "ሲቪ",
        "የ",
        "ሙሉ",
        "ስም",
        "ስሙ",
        "ስሟ",
        "ስማቸው",
        "ስልክ",
        "ስልኩ",
        "ስልኳ",
        "ስልካቸው",
        "ቁጥር",
        "ቁጥሩ",
        "ቁጥሯ",
        "ቁጥራቸው",
        "ሞባይል",
        "ቴሌፎን",
        "ኢሜይል",
        "ኢሜይሉ",
        "ኢሜይሏ",
        "ኢሜል",
        "ኢሜሉ",
        "ሜይል",
        "አድራሻ",
        "መገኛ",
        "መረጃ",
        "ኮንታክት",
    }
)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9'\-\u1200-\u137F]+")
_EMAIL_QUERY_RE = re.compile(
    r"(?:\b(?:e-?mail|emial|mail|gmail)\b|ኢሜይል|ኢሜይሉ|ኢሜይሏ|ኢሜል|ኢሜሉ|ሜይል)",
    re.IGNORECASE,
)
_PHONE_QUERY_RE = re.compile(
    r"(?:\b(?:phone|phoen|fone|tel|telephone|mobile|cell|whatsapp|number|numbers|num)\b|ስልክ|ስልኩ|ስልኳ|ስልካቸው|ቁጥር|ቁጥሩ|ቁጥሯ|ቁጥራቸው|ሞባይል|ቴሌፎን)",
    re.IGNORECASE,
)
_NAME_QUERY_RE = re.compile(
    r"(?:\b(?:full\s+name|names?|who\s+is\s+(?:he|she|this|the\s+candidate|the\s+person))\b|ሙሉ\s+ስም|ስም|ስሙ|ስሟ|ስማቸው|ማን\s+ነው|ማን\s+ናት|ማነው|ማናት)",
    re.IGNORECASE,
)
_CONTACT_ALL_RE = re.compile(
    r"(?:\bcontact(?:\s+info(?:rmation)?|\s+details?)?\b|የመገኛ\s+መረጃ|መገኛ|አድራሻ|ኮንታክት)",
    re.IGNORECASE,
)

# Content extraction patterns (Latin + Ethiopic name labels)
_EMAIL_CONTENT_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_CONTENT_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)\d{3,4}[\s.-]?\d{3,4}(?![A-Za-z0-9])"
)
_YEAR_RANGE_RE = re.compile(r"^(?:19|20)\d{2}\s*[–—-]\s*(?:19|20)\d{2}$")
_EXPLICIT_NAME_RE = re.compile(
    r"(?:^|\n|\||።|፣)\s*(?:(?:full\s+)?name|ሙሉ\s+ስም|ስም)\s*[:\-፡]\s*([A-Za-z\u1200-\u137F][A-Za-z\u1200-\u137F'\-]+(?:\s+[A-Za-z\u1200-\u137F][A-Za-z\u1200-\u137F'\-]+){1,3})",
    re.IGNORECASE,
)

# Words that mark the boundary after a person's name on a CV/resume header line.
_HEADER_STOP_WORDS: frozenset[str] = frozenset(
    {
        "full",
        "full-stack",
        "fullstack",
        "software",
        "developer",
        "engineer",
        "engineering",
        "senior",
        "junior",
        "lead",
        "staff",
        "principal",
        "architect",
        "manager",
        "designer",
        "analyst",
        "consultant",
        "specialist",
        "director",
        "officer",
        "coordinator",
        "assistant",
        "intern",
        "product",
        "project",
        "data",
        "ai",
        "ml",
        "machine",
        "backend",
        "back-end",
        "frontend",
        "front-end",
        "devops",
        "cloud",
        "mobile",
        "web",
        "qa",
        "marketing",
        "sales",
        "finance",
        "hr",
        "accountant",
        "professional",
        "summary",
        "profile",
        "objective",
        "experience",
        "education",
        "skills",
        "contact",
        "phone",
        "email",
        "mobile",
        "tel",
        "address",
        "location",
    }
)

# Non-person header words so policy/invoice PDFs don't get mistaken for a person's name.
_NON_NAME_WORDS: frozenset[str] = frozenset(
    {
        "annual",
        "leave",
        "policy",
        "handbook",
        "employee",
        "company",
        "manual",
        "guide",
        "report",
        "invoice",
        "receipt",
        "contract",
        "agreement",
        "terms",
        "privacy",
        "statement",
        "table",
        "contents",
        "overview",
        "chapter",
        "section",
        "document",
        "summary",
        "resume",
        "curriculum",
        "vitae",
        "confidential",
        "notice",
        "memorandum",
        "proposal",
        # Amharic non-person document header words
        "መመሪያ",
        "ፖሊሲ",
        "ውል",
        "ደረሰኝ",
        "ሪፖርት",
        "ማንዋል",
        "ማጠቃለያ",
        "የሰራተኞች",
        "የስራ",
        "ሰነድ",
        "ግንባታ",
    }
)


def _requested_fields_in_order(query: str) -> list[str]:
    """Return requested contact fields ('name', 'phone', 'email') in query order."""
    matches: list[tuple[int, str]] = []

    m = _NAME_QUERY_RE.search(query)
    if m:
        matches.append((m.start(), "name"))

    m = _PHONE_QUERY_RE.search(query)
    if m:
        matches.append((m.start(), "phone"))

    m = _EMAIL_QUERY_RE.search(query)
    if m:
        matches.append((m.start(), "email"))

    if not matches and _CONTACT_ALL_RE.search(query):
        return ["name", "phone", "email"]

    matches.sort(key=lambda item: item[0])
    seen: set[str] = set()
    ordered: list[str] = []
    for _pos, field in matches:
        if field not in seen:
            seen.add(field)
            ordered.append(field)
    return ordered


def get_pure_contact_fields(query: str) -> list[str]:
    """Return requested fields iff the entire query is about contact/identity info.

    Returns [] for mixed or unrelated queries (e.g., 'what is his name and projects?'
    or 'what is the policy number?').
    """
    raw = (query or "").strip()
    if not raw:
        return []

    fields = _requested_fields_in_order(raw)
    if not fields:
        return []

    tokens = [tok.lower().strip("'") for tok in _TOKEN_RE.findall(raw)]
    cleaned_tokens = [tok for tok in tokens if tok]
    if not cleaned_tokens:
        return []

    # Strip possessive 's on words like "candidate's"
    normalized = [tok[:-2] if tok.endswith("'s") else tok for tok in cleaned_tokens]
    if all(tok in _ALLOWED_FILLER_WORDS for tok in normalized):
        return fields
    return []


def _format_name_casing(raw_name: str) -> str:
    """Convert ALL-CAPS CV header names like 'BEAMLAK ADANE' to 'Beamlak Adane'."""
    words = raw_name.strip().split()
    if raw_name.isupper():
        return " ".join(w.capitalize() for w in words)
    return " ".join(words)


def _extract_name_from_text(text: str, *, is_opening_chunk: bool) -> str | None:
    if not text:
        return None

    explicit = _EXPLICIT_NAME_RE.search(text)
    if explicit:
        candidate = explicit.group(1).strip()
        words = candidate.split()
        if 2 <= len(words) <= 4 and not any(w.lower() in _NON_NAME_WORDS for w in words):
            return _format_name_casing(candidate)

    if not is_opening_chunk:
        return None

    # Inspect the very start of the opening chunk (before '|', newline, comma, ።, or title words).
    head = re.split(r"[\n|•–—,።፣]", text.strip(), maxsplit=1)[0].strip()
    raw_words = head.split()
    name_words: list[str] = []

    for word in raw_words[:6]:
        clean = word.strip(".,:;()[]{}፡")
        lower = clean.lower()
        if not clean:
            continue
        if lower in _HEADER_STOP_WORDS:
            break
        if any(ch.isdigit() for ch in clean) or "@" in clean:
            break
        if not re.fullmatch(r"[A-Za-z\u1200-\u137F][A-Za-z\u1200-\u137F'-]*", clean):
            break
        if lower in _NON_NAME_WORDS:
            return None
        # For normal mixed-case Latin text, stop on lowercase connectors like "with", "of", "the".
        if (
            not contains_ethiopic(clean)
            and not head.isupper()
            and clean[0].islower()
        ):
            break
        name_words.append(clean)

    if 2 <= len(name_words) <= 4:
        joined = " ".join(name_words)
        return joined if contains_ethiopic(joined) else _format_name_casing(joined)
    return None


def _extract_phones(text: str) -> list[str]:
    found: list[str] = []
    seen_digits: set[str] = set()
    for match in _PHONE_CONTENT_RE.finditer(text or ""):
        raw = match.group(0).strip(" .,-")
        if _YEAR_RANGE_RE.match(raw):
            continue
        digits = re.sub(r"\D", "", raw)
        if not (8 <= len(digits) <= 15):
            continue
        # Skip ISO-style calendar dates such as 2026-12-23
        if re.fullmatch(r"(?:19|20)\d{2}[-/.]\d{2}[-/.]\d{2}", raw):
            continue
        # Skip tax / TIN / VAT IDs (e.g. Ethiopian "የግብርከፋይመለያቁጥር0078809552")
        prefix = (text or "")[max(0, match.start() - 28) : match.start()]
        if re.search(r"(?:tin|tax\s*id|vat|ግብር|መለያ)", prefix, re.IGNORECASE):
            continue
        if digits not in seen_digits:
            seen_digits.add(digits)
            found.append(raw)
    return found


def _extract_emails(text: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for match in _EMAIL_CONTENT_RE.finditer(text or ""):
        email = match.group(0).strip(".,;:")
        key = email.lower()
        if key not in seen:
            seen.add(key)
            found.append(email)
    return found


def extract_contact_facts(passages: list[dict[str, Any]]) -> dict[str, Any]:
    """Extract name, phone numbers, and email addresses with their source citations."""
    name: str | None = None
    phones: list[str] = []
    emails: list[str] = []
    citations: list[tuple[str, int]] = []
    seen_phones: set[str] = set()
    seen_emails: set[str] = set()
    seen_cites: set[tuple[str, int]] = set()

    def _add_cite(p: dict[str, Any]) -> None:
        fname = str(p.get("filename") or "")
        page = int(p.get("page_number") or 1)
        key = (fname, page)
        if fname and key not in seen_cites:
            seen_cites.add(key)
            citations.append(key)

    for p in passages:
        content = str(p.get("content") or "")
        is_opening = int(p.get("chunk_index") or 0) == 0 and int(p.get("page_number") or 1) == 1

        if name is None:
            candidate_name = _extract_name_from_text(content, is_opening_chunk=is_opening)
            if candidate_name:
                name = candidate_name
                _add_cite(p)

        for phone in _extract_phones(content):
            digits = re.sub(r"\D", "", phone)
            if digits not in seen_phones:
                seen_phones.add(digits)
                phones.append(phone)
                _add_cite(p)

        for email in _extract_emails(content):
            key = email.lower()
            if key not in seen_emails:
                seen_emails.add(key)
                emails.append(email)
                _add_cite(p)

    return {
        "name": name,
        "phones": phones,
        "emails": emails,
        "citations": citations,
    }


def format_fact_hints_for_prompt(passages: list[dict[str, Any]]) -> str:
    """Build a compact structured hint block so small LLMs don't miss unlabelled facts."""
    facts = extract_contact_facts(passages)
    lines: list[str] = []
    if facts["name"]:
        lines.append(f"- Name: {facts['name']}")
    if facts["phones"]:
        lines.append(f"- Phone number(s): {', '.join(facts['phones'])}")
    if facts["emails"]:
        lines.append(f"- Email address(es): {', '.join(facts['emails'])}")
    if not lines:
        return ""
    return "Key contact facts detected in the excerpts above:\n" + "\n".join(lines)


def _detect_possessive(query: str) -> str:
    lower = query.lower()
    if re.search(r"\b(?:his|he|him)\b", lower):
        return "his"
    if re.search(r"\b(?:her|she)\b", lower):
        return "her"
    if re.search(r"\b(?:their|they|them)\b", lower):
        return "their"
    return "the"


def _join_clauses(clauses: list[str]) -> str:
    if len(clauses) == 1:
        return clauses[0]
    if len(clauses) == 2:
        return f"{clauses[0]}, and {clauses[1]}"
    return ", ".join(clauses[:-1]) + f", and {clauses[-1]}"


def _join_values(values: list[str]) -> str:
    if len(values) == 1:
        return values[0]
    if len(values) == 2:
        return f"{values[0]} and {values[1]}"
    return ", ".join(values[:-1]) + f", and {values[-1]}"


def _format_amharic_contact_answer(
    requested_fields: list[str],
    facts: dict[str, Any],
) -> str:
    clauses: list[str] = []
    any_found = False

    for field in requested_fields:
        if field == "name":
            if facts["name"]:
                any_found = True
                clauses.append(f"ስሙ {facts['name']} ነው")
            else:
                clauses.append("ስም በተጫኑት ሰነዶች ውስጥ አልተገኘም")
        elif field == "phone":
            if facts["phones"]:
                any_found = True
                clauses.append(f"ስልክ ቁጥሩ {', '.join(facts['phones'])} ነው")
            else:
                clauses.append("ስልክ ቁጥር በተጫኑት ሰነዶች ውስጥ አልተገኘም")
        elif field == "email":
            if facts["emails"]:
                any_found = True
                clauses.append(f"ኢሜይሉ {', '.join(facts['emails'])} ነው")
            else:
                clauses.append("ኢሜይል በተጫኑት ሰነዶች ውስጥ አልተገኘም")

    body = "፣ ".join(clauses)
    if any_found and facts["citations"]:
        cite_text = ", ".join(f"{fname}, Page {page}" for fname, page in facts["citations"])
        return f"{body} [{cite_text}]።"
    return f"{body}።"


def format_contact_answer(
    query: str,
    requested_fields: list[str],
    facts: dict[str, Any],
) -> str:
    """Format a natural, direct sentence matching the user's language and pronoun."""
    if contains_ethiopic(query):
        return _format_amharic_contact_answer(requested_fields, facts)

    pron = _detect_possessive(query)
    clauses: list[str] = []
    any_found = False

    for field in requested_fields:
        if field == "name":
            if facts["name"]:
                any_found = True
                clauses.append(f"{pron} name is {facts['name']}")
            else:
                clauses.append("no name was found in the uploaded PDFs")
        elif field == "phone":
            if facts["phones"]:
                any_found = True
                if len(facts["phones"]) == 1:
                    clauses.append(f"{pron} phone number is {facts['phones'][0]}")
                else:
                    clauses.append(
                        f"{pron} phone numbers are {_join_values(facts['phones'])}"
                    )
            else:
                clauses.append("no phone number was found in the uploaded PDFs")
        elif field == "email":
            if facts["emails"]:
                any_found = True
                if len(facts["emails"]) == 1:
                    clauses.append(f"{pron} email address is {facts['emails'][0]}")
                else:
                    clauses.append(
                        f"{pron} email addresses are {_join_values(facts['emails'])}"
                    )
            else:
                clauses.append("no email address was found in the uploaded PDFs")

    sentence = _join_clauses(clauses)
    sentence = sentence[0].upper() + sentence[1:]

    if any_found and facts["citations"]:
        cite_text = ", ".join(f"{fname}, Page {page}" for fname, page in facts["citations"])
        return f"{sentence} [{cite_text}]."
    return f"{sentence}."


def try_direct_contact_answer(
    query: str,
    passages: list[dict[str, Any]],
) -> str | None:
    """Return an instant natural-language answer for pure contact/identity questions."""
    requested = get_pure_contact_fields(query)
    if not requested or not passages:
        return None
    facts = extract_contact_facts(passages)
    return format_contact_answer(query, requested, facts)
