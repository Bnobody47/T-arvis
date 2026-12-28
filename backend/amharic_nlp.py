"""Reusable, document-agnostic Amharic & bilingual NLP utilities.

Handles Unicode NFC normalization, Ethiopic punctuation, orthographic folding
(for searchable text only — never mutating original document wording), Ethiopic
numerals, safe morphological matching, and general bilingual concept expansion.

Design invariants:
- NEVER conflates opposing roles (e.g., lessor `አከራይ` vs lessee `ተከራይ`,
  employer `አሰሪ` vs employee `ሰራተኛ`, buyer `ገዢ` vs seller `ሻጭ`).
- NEVER strips negation prefixes (`አል-`, `ካል-`, `የማይ-`, `ባል-`, `ያል-`).
- Contains ZERO document-specific answer logic.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Final

# ---------------------------------------------------------------------------
# Unicode ranges & regexes
# ---------------------------------------------------------------------------

ETHIOPIC_CHAR_RE: Final[re.Pattern[str]] = re.compile(r"[\u1200-\u137F\u1380-\u139F\u2D80-\u2DDF]")
ETHIOPIC_WORD_RE: Final[re.Pattern[str]] = re.compile(r"[\u1200-\u135A]+")
ETHIOPIC_PUNCT_RE: Final[re.Pattern[str]] = re.compile(r"[።፣፤፥፦፧፨፡]+")
TOKEN_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9\u1200-\u135A]+(?:[.\-'][A-Za-z0-9\u1200-\u135A]+)*")

# Ethiopic homophone family mappings -> canonical searchable base row.
# Only applied to `normalized_text` / search queries, NEVER to `original_text`.
_ORTHO_FAMILY_MAP: Final[dict[int, int]] = {}
for _offset in range(7):
    # ሠ (1220..1226) -> ሰ (1230..1236)  e.g. ሥራ -> ስራ, መሣሪያ -> መሳሪያ
    _ORTHO_FAMILY_MAP[0x1220 + _offset] = 0x1230 + _offset
    # ፀ (1340..1346) -> ጸ (1338..133E)  e.g. አንቀፅ -> አንቀጽ, ፈፀመ -> ፈጸመ
    _ORTHO_FAMILY_MAP[0x1340 + _offset] = 0x1338 + _offset
    # ሐ (1210..1216) -> ሀ (1200..1206)
    _ORTHO_FAMILY_MAP[0x1210 + _offset] = 0x1200 + _offset
    # ኀ (1280..1286) -> ሀ (1200..1206)  e.g. ኃላፊነት -> ሀ/ሃላፊነት
    _ORTHO_FAMILY_MAP[0x1280 + _offset] = 0x1200 + _offset
    # ዐ (12D0..12D6) -> አ (12A0..12A6)  e.g. ዓላማ -> አላማ, ሰዓት -> ሰአት
    _ORTHO_FAMILY_MAP[0x12D0 + _offset] = 0x12A0 + _offset

_ORTHO_TRANSLATION: Final[dict[int, str]] = {
    src: chr(dst) for src, dst in _ORTHO_FAMILY_MAP.items()
}

# Common non-initial/initial vowel-order spelling variants (for search only).
_ORTHO_WORD_FIXES: Final[tuple[tuple[re.Pattern[str], str], ...]] = (
    (re.compile(r"ስአት"), "ሰአት"),   # ስዓት / ሰዓት after family map
    (re.compile(r"ስራ"), "ስራ"),
    (re.compile(r"እንደገና"), "እንደገና"),
)

# Word-initial 4th-order `ሃ`/`ኣ` -> 1st-order `ሀ`/`አ` (modern Amharic pronunciation merger).
_WORD_INITIAL_ORDER4_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![\u1200-\u135A])([ሃኣ])"
)
_ORDER4_TO_ORDER1: Final[dict[str, str]] = {"ሃ": "ሀ", "ኣ": "አ"}

# Ethiopic numerals (፩..፼).
_ETHIOPIC_UNITS: Final[dict[str, int]] = {
    "፩": 1, "፪": 2, "፫": 3, "፬": 4, "፭": 5, "፮": 6, "፯": 7, "፰": 8, "፱": 9,
    "፲": 10, "፳": 20, "፴": 30, "፵": 40, "፶": 50, "፷": 60, "፸": 70, "፹": 80, "፺": 90,
}
_ETHIOPIC_NUM_RUN_RE: Final[re.Pattern[str]] = re.compile(r"[\u1369-\u137C]+")

# ---------------------------------------------------------------------------
# Opposing roles — NEVER collapse or swap these
# ---------------------------------------------------------------------------

OPPOSING_ROLE_PAIRS: Final[tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]] = (
    (("አከራይ", "አከራዩ", "lessor", "landlord", "owner"),
     ("ተከራይ", "ተከራዩ", "lessee", "tenant", "renter")),
    (("አሰሪ", "አሠሪ", "employer"),
     ("ሰራተኛ", "ሠራተኛ", "employee", "worker")),
    (("ገዢ", "ገዥ", "buyer", "purchaser"),
     ("ሻጭ", "seller", "vendor")),
    (("አበዳሪ", "lender", "creditor"),
     ("ተበዳሪ", "borrower", "debtor")),
    (("አቅራቢ", "supplier"),
     ("ደንበኛ", "client", "customer")),
)

# Protected role stems: morphological prefix stripping must NOT strip `ተ-`/`አ-`.
_PROTECTED_ROLE_STEMS: Final[frozenset[str]] = frozenset(
    {
        "አከራይ", "አከራዩ", "አከራዮች",
        "ተከራይ", "ተከራዩ", "ተከራዮች",
        "አሰሪ", "አሰሪው", "ሰራተኛ", "ሰራተኛው", "ሰራተኞች",
        "ገዢ", "ገዥ", "ሻጭ",
        "አበዳሪ", "ተበዳሪ",
        "አቅራቢ", "ተቀባይ",
    }
)

# Negation / conditional / exception markers (EN + AM).
_NEGATION_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\b(?:not|no|never|neither|nor|cannot|can't|won't|don't|doesn't|didn't|"
    r"without|unless|except|fails?\s+to|unable\s+to|non-?\w+)\b|"
    r"(?<![\u1200-\u135A])(?:አል|ካል|ባል|ያል|አይ|የማይ|የሌለ|ያለ|በስተቀር|ሳይ|አይችል|አይሆን|አይፈቀድ))",
    re.IGNORECASE,
)

_CONDITIONAL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\b(?:if|when|unless|provided\s+that|in\s+the\s+event|subject\s+to|"
    r"fails?\s+to|failure\s+to|otherwise|however|except|notwithstanding)\b|"
    r"ከሆነ|ካል|ቢ|ሲ|በስተቀር|ሆኖም|ነገር\s*ግን|በሚከተሉት|ካልተፈጸመ|ካልከፈለ|ቢበላሽ|ከተበላሸ)",
    re.IGNORECASE,
)

_OBLIGATION_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\b(?:must|shall|should|required\s+to|responsible\s+for|responsibility|"
    r"obligation|liable\s+for|duty|has\s+the\s+right|entitled\s+to)\b|"
    r"አለበት|ይገደዳል|ይሆናል|ሀላፊነት|ኃላፊነት|ግዴታ|መብት|የተጠበቀ|ይጠበቅበታል)",
    re.IGNORECASE,
)

# Stop words used for token overlap / Jaccard scoring (never drop negation words!).
AMHARIC_STOP_WORDS: Final[frozenset[str]] = frozenset(
    {
        "ነው", "ናት", "ናቸው", "ነበር", "ነበሩ", "እና", "ወይም", "ግን", "ነገር",
        "ላይ", "ውስጥ", "ጋር", "ወደ", "ስለ", "ከ", "በ", "ለ", "የ",
        "ምን", "ምንድን", "ማን", "የት", "መቼ", "እንዴት", "ስንት", "ለምን",
        "ይህ", "ያ", "እነዚህ", "እነዚያ", "የሆነ", "ሆኖ",
        "እባክህ", "እባክዎ", "ንገረኝ", "አሳየኝ", "ስጠኝ",
        "እሱ", "እሷ", "እነሱ", "የእሱ", "የእሷ", "የእነሱ",
        "በዚህ", "ከዚህ", "ስለዚህ", "እያለ", "ሆነ", "ነገርግን", "ብቻ", "ደግሞ",
    }
)

ENGLISH_STOP_WORDS: Final[frozenset[str]] = frozenset(
    {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "of", "to", "in", "on", "at", "for", "from", "by", "with", "as", "into",
        "and", "or", "that", "this", "these", "those", "it", "its",
        "what", "whats", "who", "whom", "whose", "which", "where", "when", "why", "how",
        "does", "do", "did", "will", "would", "can", "could", "should", "may", "might",
        "there", "here", "any", "many", "much", "please", "tell", "me", "give", "show",
    }
)

# Domain-general bilingual concept clusters for retrieval expansion only.
# These represent general business/legal/HR/engineering vocabulary — NEVER answers.
_CONCEPT_CLUSTERS: Final[tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]] = (
    # Repair / maintenance / breakdown
    (
        ("ጥገና", "መጠገን", "ጠገነ", "ቢበላሽ", "ከተበላሸ", "ብልሽት", "ተበላሸ", "ሜካኒካል", "ችግር", "ማሰራት", "ማስጠገን", "repair", "maintenance", "breakdown", "malfunction", "defect", "fault"),
        ("ጥገና", "ብልሽት", "ተበላሸ", "ሜካኒካል", "ማሰራት", "ማስጠገን", "repair", "maintenance", "breakdown"),
    ),
    # Payment / non-payment / default / overdue
    (
        ("ክፍያ", "መክፈል", "ካልከፈለ", "ካልፈጸመ", "የማይፈጽሙ", "አልከፈለም", "ዘግይቶ", "ቅድመ ክፍያ", "ቀሪ", "payment", "pay", "paid", "unpaid", "overdue", "default", "invoice", "advance"),
        ("ክፍያ", "ካልከፈለ", "ካልፈጸመ", "የማይፈጽሙ", "ቅድመ", "መክፈል", "payment", "overdue", "default"),
    ),
    # Termination / cancel / breach / rescind
    (
        ("ማቋረጥ", "ሊቋረጥ", "ተቋረጠ", "ተቋርጦ", "ይቋረጣል", "ማፍረስ", "ሊፈርስ", "መሰረዝ", "cancel", "cancellation", "terminate", "termination", "rescind", "breach", "end contract"),
        ("ማቋረጥ", "ተቋርጦ", "ይቋረጣል", "ማፍረስ", "መብት", "terminate", "termination", "cancel"),
    ),
    # Duration / validity / term / indefinite
    (
        ("ቆይታ", "ጸንቶ", "ፀንቶ", "የሚቆይበት", "ላልተወሰነ", "ጊዜ", "ዘመን", "duration", "validity", "valid", "term", "expire", "expiration", "indefinite"),
        ("ቆይታ", "ጸንቶ", "ላልተወሰነ", "ጊዜ", "duration", "term", "indefinite"),
    ),
    # Extension / renewal
    (
        ("ማራዘም", "እድሳት", "ማደስ", "extend", "extension", "renew", "renewal"),
        ("ማራዘም", "እድሳት", "extend", "renewal"),
    ),
    # Responsibility / obligation / duty / liability
    (
        ("ሀላፊነት", "ኃላፊነት", "ግዴታ", "መብት", "responsibility", "responsible", "obligation", "duty", "liability", "liable", "rights"),
        ("ሀላፊነት", "ግዴታ", "መብት", "responsibility", "obligation", "duty"),
    ),
    # Price / rate / cost / fee / amount / salary
    (
        ("ዋጋ", "ተመን", "ወጪ", "ብር", "ዶላር", "መጠን", "ደመወዝ", "price", "rate", "cost", "fee", "amount", "salary", "hourly", "daily", "monthly", "etb", "usd"),
        ("ዋጋ", "ተመን", "ብር", "መጠን", "price", "rate", "cost", "amount"),
    ),
    # Notice / deadline / schedule / hours
    (
        ("ማስጠንቀቂያ", "ቀነ ገደብ", "ገደብ", "ሰአት", "ቀን", "ቀናት", "notice", "deadline", "schedule", "prior notice", "within", "hours", "days"),
        ("ማስጠንቀቂያ", "ገደብ", "ሰአት", "ቀን", "notice", "deadline"),
    ),
    # Purpose / objective / scope
    (
        ("አላማ", "ዓላማ", "ግብ", "መግቢያ", "purpose", "objective", "scope", "goal"),
        ("አላማ", "purpose", "objective", "scope"),
    ),
    # Leave / vacation / absence
    (
        ("ፈቃድ", "እረፍት", "እረፍ", "leave", "vacation", "pto", "absence", "holiday"),
        ("ፈቃድ", "leave", "vacation"),
    ),
    # Safety / hazard / protection
    (
        ("ደህንነት", "አደጋ", "ጉዳት", "ጥበቃ", "safety", "hazard", "injury", "protection", "ppe"),
        ("ደህንነት", "አደጋ", "ጥበቃ", "safety", "hazard"),
    ),
    # Parties / operator / worker / staffing
    (
        ("ኦፕሬተር", "ሰራተኛ", "ባለሙያ", "ወገን", "ወገኖች", "operator", "driver", "staff", "worker", "employee", "party", "parties"),
        ("ኦፕሬተር", "ሰራተኛ", "operator", "staff", "worker", "party"),
    ),
    # Delivery / transport / site
    (
        ("ማጓጓዝ", "ትራንስፖርት", "ማስረከብ", "ርክክብ", "ቦታ", "ሳይት", "transport", "transportation", "delivery", "handover", "site", "workplace"),
        ("ማጓጓዝ", "ትራንስፖርት", "ማስረከብ", "ቦታ", "transport", "delivery", "site"),
    ),
    # Insurance / tax / penalty
    (
        ("ኢንሹራንስ", "መድን", "ግብር", "ቅጣት", "insurance", "premium", "tax", "vat", "tin", "penalty", "fine"),
        ("ኢንሹራንስ", "ግብር", "ቅጣት", "insurance", "tax", "penalty"),
    ),
)

# Pre-normalized concept lookups so orthographic variants match seamlessly.
def _raw_ortho_fold(text: str) -> str:
    if not text:
        return ""
    nfc = unicodedata.normalize("NFC", text)
    folded = nfc.translate(_ORTHO_TRANSLATION)
    folded = _WORD_INITIAL_ORDER4_RE.sub(
        lambda m: _ORDER4_TO_ORDER1.get(m.group(1), m.group(1)),
        folded,
    )
    for pat, repl in _ORTHO_WORD_FIXES:
        folded = pat.sub(repl, folded)
    return folded


_NORMALIZED_CLUSTERS: Final[list[tuple[tuple[str, ...], tuple[str, ...]]]] = [
    (
        tuple(_raw_ortho_fold(t).lower() for t in triggers),
        tuple(_raw_ortho_fold(t).lower() for t in expansions),
    )
    for triggers, expansions in _CONCEPT_CLUSTERS
]


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def contains_ethiopic(text: str) -> bool:
    """Return True if text contains any Ethiopic (Amharic/Ge'ez) characters."""
    return bool(ETHIOPIC_CHAR_RE.search(text or ""))


def ethiopic_ratio(text: str) -> float:
    """Return fraction of alphabetic characters that are Ethiopic."""
    if not text:
        return 0.0
    eth = 0
    lat = 0
    for ch in text:
        if "\u1200" <= ch <= "\u135A":
            eth += 1
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            lat += 1
    total = eth + lat
    return (eth / total) if total > 0 else 0.0


def detect_script_language(text: str) -> str:
    """Classify text script as 'am', 'en', or 'mixed'."""
    if not text or not text.strip():
        return "en"
    ratio = ethiopic_ratio(text)
    if ratio >= 0.65:
        return "am"
    if ratio <= 0.15:
        return "en"
    return "mixed"


def ethiopic_numerals_to_ascii(text: str) -> str:
    """Convert Ethiopic numerals (፩..፼) to ASCII digits cleanly."""
    if not text:
        return ""

    def _convert(match: re.Match[str]) -> str:
        s = match.group(0)
        total = 0
        current = 0
        for ch in s:
            if ch in _ETHIOPIC_UNITS:
                current += _ETHIOPIC_UNITS[ch]
            elif ch == "፻":  # 100
                total += (current or 1) * 100
                current = 0
            elif ch == "፼":  # 10000
                total = ((total + (current or 1)) * 10000)
                current = 0
            else:
                return s
        return str(total + current)

    return _ETHIOPIC_NUM_RUN_RE.sub(_convert, text)


def normalize_ethiopic_orthography(text: str, *, fold_punctuation: bool = True) -> str:
    """Normalize Amharic text for **search/matching only** (never alters stored originals).

    - NFC Unicode normalization
    - Converts Ethiopic numerals to ASCII digits
    - Normalizes orthographic homophones (`ሥ→ስ`, `ሣ→ሳ`, `ፀ→ጸ`, `ፅ→ጽ`, `ኃ→ሀ`, `ዓ→አ`, `ስዓት→ሰአት`)
    - Optionally replaces Ethiopic punctuation with spaces
    - Preserves `አከራይ` vs `ተከራይ` and all negation/role prefixes intact!
    """
    if not text:
        return ""
    out = _raw_ortho_fold(text)
    out = ethiopic_numerals_to_ascii(out)
    if fold_punctuation:
        out = out.replace("፡፡", " ").replace("።", " ").replace("፧", " ")
        out = ETHIOPIC_PUNCT_RE.sub(" ", out)
    out = re.sub(r"[ \t\f\v\u00a0]+", " ", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def normalize_for_comparison(text: str) -> str:
    """Canonical lowercase alphanumeric/Ethiopic string for echo & duplicate checks."""
    folded = normalize_ethiopic_orthography(text or "", fold_punctuation=True).lower()
    return re.sub(r"[^a-z0-9\u1200-\u135A]+", "", folded)


def tokenize_searchable(text: str, *, drop_stop_words: bool = True) -> list[str]:
    """Extract normalized searchable tokens preserving clause numbers & negation."""
    norm = normalize_ethiopic_orthography(text or "", fold_punctuation=True).lower()
    out: list[str] = []
    for raw in TOKEN_SPLIT_RE.findall(norm):
        tok = raw.strip(".-'")
        if not tok:
            continue
        if drop_stop_words:
            if contains_ethiopic(tok):
                if tok in AMHARIC_STOP_WORDS or len(tok) < 2:
                    continue
            elif tok in ENGLISH_STOP_WORDS or (len(tok) < 2 and not tok.isdigit()):
                continue
        out.append(tok)
    return out


# Preposition/conjunction prefixes safe to strip ONLY when the remainder is >= 3 chars
# and the word is NOT a protected role or negation form.
_SAFE_AM_PREFIXES: Final[tuple[str, ...]] = ("ስለ", "እንደ", "ወደ", "በ", "ለ", "ከ", "የ")
_SAFE_AM_SUFFIXES: Final[tuple[str, ...]] = ("ዎች", "ኦች", "ቸው", "ችን", "ና", "ም", "ው", "ዋ", "ቱ", "ን")
_NEGATION_PREFIXES: Final[tuple[str, ...]] = ("አል", "ካል", "ባል", "ያል", "የማይ", "አይ")


def amharic_stem_variants(token: str) -> list[str]:
    """Generate safe normalized lookup variants for an Amharic token.

    Never strips negation prefixes (`አል-`, `ካል-`, `የማይ-`, etc.) and never mutates
    opposing role nouns (`አከራይ` vs `ተከራይ`).
    """
    norm = normalize_ethiopic_orthography(token, fold_punctuation=True)
    if not norm or not contains_ethiopic(norm):
        return [norm] if norm else []

    variants: list[str] = [norm]
    seen: set[str] = {norm}

    def _add(v: str) -> None:
        if v and len(v) >= 2 and v not in seen:
            seen.add(v)
            variants.append(v)

    if norm in _PROTECTED_ROLE_STEMS:
        # Still allow pure genitive/locative prefixes like የአከራይ / በአከራይ -> አከራይ.
        for pref in ("በ", "ለ", "ከ", "የ"):
            if norm.startswith(pref) and norm[len(pref):] in _PROTECTED_ROLE_STEMS:
                _add(norm[len(pref):])
        return variants

    # Strip at most one leading preposition/genitive (never negation!).
    base = norm
    if not norm.startswith(_NEGATION_PREFIXES):
        for pref in _SAFE_AM_PREFIXES:
            if norm.startswith(pref) and len(norm) - len(pref) >= 3:
                cand = norm[len(pref):]
                # Never collapse ተከራይ -> ከራይ via prefix rules (already guarded above).
                if cand in _PROTECTED_ROLE_STEMS:
                    _add(cand)
                    base = cand
                    break
                if pref in ("የ", "በ", "ለ", "ከ", "ስለ", "እንደ", "ወደ"):
                    _add(cand)
                    base = cand
                    break

    # Strip common possessive/plural suffixes for matching inflected stems.
    if base not in _PROTECTED_ROLE_STEMS:
        for suf in _SAFE_AM_SUFFIXES:
            if base.endswith(suf) and len(base) - len(suf) >= 2:
                _add(base[: -len(suf)])

    return variants


def expand_general_concepts(query: str, *, max_terms: int = 8) -> list[str]:
    """Return general bilingual concept terms triggered by the query (no doc answers)."""
    norm_q = normalize_ethiopic_orthography(query or "", fold_punctuation=True).lower()
    if not norm_q:
        return []
    existing = set(tokenize_searchable(norm_q, drop_stop_words=True))
    additions: list[str] = []
    seen: set[str] = set()

    for triggers, expansions in _NORMALIZED_CLUSTERS:
        if any(trig in norm_q for trig in triggers):
            for term in expansions:
                if term in seen or term in existing:
                    continue
                seen.add(term)
                additions.append(term)
                if len(additions) >= max_terms:
                    return additions
    return additions


def ethiopic_ortho_regex(term: str) -> str:
    """Build a PostgreSQL/Python regex matching orthographic + final-fidel variants.

    Examples:
      `አንቀጽ` matches `አንቀጽ`, `አንቀፅ`, `አንቀጹ`
      `መሣሪያ` matches `መሣሪያ`, `መሳሪያ`
      `ኃላፊነት` matches `ኃላፊነት`, `ሀላፊነት`, `ሃላፊነት`
      `ሰዓት` matches `ሰዓት`, `ስዓት`, `ሰአት`
    """
    if not term:
        return ""
    norm = normalize_ethiopic_orthography(term, fold_punctuation=True)
    # Build character class per Ethiopic glyph covering its homophone family.
    rev_classes: dict[str, str] = {}
    for offset in range(7):
        s_cls = f"[{chr(0x1230 + offset)}{chr(0x1220 + offset)}]"
        rev_classes[chr(0x1230 + offset)] = s_cls
        ts_cls = f"[{chr(0x1338 + offset)}{chr(0x1340 + offset)}]"
        rev_classes[chr(0x1338 + offset)] = ts_cls
        h_cls = f"[{chr(0x1200 + offset)}{chr(0x1210 + offset)}{chr(0x1280 + offset)}]"
        rev_classes[chr(0x1200 + offset)] = h_cls
        a_cls = f"[{chr(0x12A0 + offset)}{chr(0x12D0 + offset)}]"
        rev_classes[chr(0x12A0 + offset)] = a_cls

    parts: list[str] = []
    for idx, ch in enumerate(norm):
        if idx == 0 and ch == "ሀ":
            parts.append("[ሀሃሐሓኀኃ]")
        elif idx == 0 and ch == "አ":
            parts.append("[አኣዐዓ]")
        elif idx == len(norm) - 1 and len(norm) >= 2:
            cp = ord(ch)
            # Final 6th-order consonant row (e.g. ድ -> [ደ-ዶ], ጽ -> [ጸ-ጾፀ-ፆ])
            if 0x1200 <= cp <= 0x1356 and ((cp - 0x1200) % 8) == 5:
                base = cp - 5
                if ch == "ጽ":
                    parts.append("[ጸ-ጾፀ-ፆ]")
                elif ch == "ስ":
                    parts.append("[ሰ-ሶሠ-ሦ]")
                elif ch == "ህ":
                    parts.append("[ሀ-ሆሐ-ሖኀ-ኆ]")
                elif ch == "እ":
                    parts.append("[አ-ኦዐ-ዖ]")
                else:
                    parts.append(f"[{chr(base)}-{chr(base + 6)}]")
            else:
                parts.append(rev_classes.get(ch, re.escape(ch)))
        elif ch == "ሰ" and idx + 1 < len(norm) and norm[idx + 1] == "አ":
            parts.append("[ሰሠስ]")
        else:
            parts.append(rev_classes.get(ch, re.escape(ch)))
    return "".join(parts)


def has_negation(text: str) -> bool:
    return bool(_NEGATION_RE.search(text or ""))


def has_conditional(text: str) -> bool:
    return bool(_CONDITIONAL_RE.search(text or ""))


def has_obligation(text: str) -> bool:
    return bool(_OBLIGATION_RE.search(text or ""))


def detect_roles(text: str) -> dict[str, set[int]]:
    """Return {pair_index -> set of side indices (0 or 1)} present in text."""
    norm = normalize_ethiopic_orthography(text or "", fold_punctuation=True).lower()
    detected: dict[str, set[int]] = {}
    for pair_idx, (side_a, side_b) in enumerate(OPPOSING_ROLE_PAIRS):
        sides: set[int] = set()
        if any(_role_in_text(w, norm) for w in side_a):
            sides.add(0)
        if any(_role_in_text(w, norm) for w in side_b):
            sides.add(1)
        if sides:
            detected[str(pair_idx)] = sides
    return detected


def _role_in_text(role_word: str, norm_text: str) -> bool:
    rw = normalize_ethiopic_orthography(role_word, fold_punctuation=True).lower()
    if contains_ethiopic(rw):
        # Avoid matching `ተከራይ` inside an unrelated token or confusing `አከራይ` vs `ተከራይ`.
        return bool(re.search(rf"(?<![\u1200-\u135A])(?:የ|በ|ለ|ከ)?{re.escape(rw)}", norm_text))
    return bool(re.search(rf"\b{re.escape(rw)}s?\b", norm_text))


_BLANK_TABLE_ROW_RE: Final[re.Pattern[str]] = re.compile(
    r"\|[ \t]*(?:\|[ \t]*)+|\|[^\n|]+\|[ \t]*$"
)
_BLANK_LINE_FIELD_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:_{3,}|\.{4,}|:\s*(?:\n|$)|፡\s*(?:\n|$))"
)


def has_blank_field_indicator(text: str) -> bool:
    """Return True when a passage/table visibly contains empty form/table cells."""
    raw = text or ""
    if "[EMPTY]" in raw or "[blank]" in raw.lower():
        return True
    if _BLANK_LINE_FIELD_RE.search(raw):
        return True
    for line in raw.splitlines():
        if "|" in line:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) >= 2 and any(c == "" for c in cells) and any(c != "" for c in cells):
                return True
    return False
