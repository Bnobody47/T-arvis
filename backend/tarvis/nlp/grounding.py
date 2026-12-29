"""Does an answer say the same as its source? Rule-based checks for the most harmful mistakes.

They compare an answer sentence with the source sentences that share its words, and look for a flipped
"not", swapped parties, and numbers, names or contacts that are not in the source. They are careful
rather than complete: a paraphrase that shares few words with the source is not judged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Optional

from tarvis.nlp.amharic_nlp import (
    ENGLISH_STOP_WORDS,
    OPPOSING_ROLE_PAIRS,
    amharic_stem_variants,
    contains_ethiopic,
    detect_roles,
    ethiopic_numerals_to_ascii,
    normalize_ethiopic_orthography,
)

# Share of the answer's words a source sentence must have before the two are compared.
SAME_TOPIC = 0.6
SAME_STATEMENT = 0.85

_HELPER_WORDS = ENGLISH_STOP_WORDS | {
    "must", "shall", "has", "have", "had", "also", "only", "then", "than", "yes", "they", "their", "he", "she",
    "his", "her", "you", "your", "we", "our", "if", "allowed", "able", "within",
}  # fmt: skip
_WORD_RE = re.compile(r"[a-z0-9]+(?:[.,]\d+)*|[\u1200-\u135a]+")
_SENTENCE_END_RE = re.compile(r"[!?።፧;\n]+|፡፡|\.(?=\s|$)")
# Line breaks in a source are often just layout. Only these start something new.
_WRAPPED_LINE_RE = re.compile(r"(?<!\n)\n(?!\n|\s*(?:\d+[.)]|[-•*|]))")


def _sentences(text: str, *, wrapped: bool = False) -> list[str]:
    if wrapped:
        text = _WRAPPED_LINE_RE.sub(" ", text)
    return [part.strip() for part in _SENTENCE_END_RE.split(text) if part.strip()]


# --- Numbers -------------------------------------------------------------------------------------

_EN_NUMBERS = {
    word: value
    for value, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
        "sixteen seventeen eighteen nineteen".split()
    )
} | {word: 10 * n for n, word in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_EN_SCALES = {"hundred": 100, "thousand": 1000, "million": 1_000_000}
_AM_NUMBERS = {
    normalize_ethiopic_orthography(word): value
    for word, value in {
        "አንድ": 1, "ሁለት": 2, "ሦስት": 3, "ሶስት": 3, "አራት": 4, "አምስት": 5, "ስድስት": 6, "ሰባት": 7, "ስምንት": 8,
        "ዘጠኝ": 9, "አሥር": 10, "አስር": 10, "አሥራ": 10, "አስራ": 10, "ሃያ": 20, "ሠላሳ": 30, "ሰላሳ": 30, "አርባ": 40,
        "ሃምሳ": 50, "አምሳ": 50, "ስልሳ": 60, "ስድሳ": 60, "ሰባ": 70, "ሰማንያ": 80, "ዘጠና": 90,
    }.items()
}  # fmt: skip
_AM_SCALES = {"መቶ": 100, "ሺ": 1000, "ሺህ": 1000, "ሚሊዮን": 1_000_000}
_AM_PERCENT = "በመቶ"
_UNIT_RE = re.compile(
    r"^(?:days?|weeks?|months?|years?|hours?|minutes?|percent|birr|dollars?|euros?|times|copies|"
    r"working|calendar|business|ቀን|ቀና|ሳምንት|ወር|ወራት|አመት|አመታት|ሰአት|ደቂቃ|ብር|ጊዜ|በመቶ)"
)
_DIGITS_RE = re.compile(r"\d+(?:[.,]\d+)*")


def _number_word(token: str) -> tuple[Optional[int], Optional[int]]:
    """(value, scale) of a word such as "five" or "hundred"; (None, None) for any other word."""
    if token == _AM_PERCENT:
        return None, None
    forms = [token]
    if contains_ethiopic(token) and token[0] in "በየለከ":
        forms.append(token[1:])
    for form in forms:
        value = _EN_NUMBERS.get(form, _AM_NUMBERS.get(form))
        scale = _EN_SCALES.get(form, _AM_SCALES.get(form))
        if value is not None or scale is not None:
            return value, scale
    return None, None


def _spelled_numbers(text: str) -> list[tuple[int, str]]:
    """Numbers written as words, each with the word that follows it."""
    tokens = re.findall(r"[a-z]+|[\u1200-\u135a]+|\d+", normalize_ethiopic_orthography(text).lower())
    found: list[tuple[int, str]] = []
    total, current, last = 0, 0, None
    for token in [*tokens, ""]:
        value, scale = _number_word(token)
        inside = last is not None
        if value is not None and (not inside or last == "scale" or (last == "tens" and value < 10)):
            current += value
            last = "tens" if value >= 10 and value % 10 == 0 else "unit"
        elif scale is not None:
            if scale == 100:
                current = (current or 1) * 100
            else:
                total, current = total + (current or 1) * scale, 0
            last = "scale"
        elif token == "and" and last == "scale":
            continue
        else:
            if inside:
                found.append((total + current, token))
            total, current, last = 0, 0, None
            if value is not None:  # "five six": a new number starts here
                current, last = value, "tens" if value >= 10 and value % 10 == 0 else "unit"
    return found


def _digits(text: str) -> set[str]:
    return {n.replace(",", "") for n in _DIGITS_RE.findall(ethiopic_numerals_to_ascii(text))}


def unknown_numbers(answer: str, source: str) -> set[str]:
    known = _digits(source) | {str(n) for n, _ in _spelled_numbers(source)}
    # Words like "both" and "two parties" are normal language; "six days" is a claim.
    claimed = {str(n) for n, following in _spelled_numbers(answer) if n > 1 and _UNIT_RE.match(following)}
    return (_digits(answer) | claimed) - known


# --- Names and contacts --------------------------------------------------------------------------

_CONTACT_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+|(?:https?://|www\.)[^\s,;)]+", re.IGNORECASE)
_NAME_RE = re.compile(r"\b[A-Z][a-z]+(?:[ ][A-Z][a-z]+)+\b(?!\s*(?::|$))", re.MULTILINE)
_CALENDAR_WORDS = frozenset(
    "january february march april may june july august september october november december monday tuesday "
    "wednesday thursday friday saturday sunday".split()
)


def unknown_contacts(answer: str, source: str) -> list[str]:
    known = source.lower()
    return [c for c in (m.rstrip(".") for m in _CONTACT_RE.findall(answer)) if c.lower() not in known]


def unknown_names(answer: str, source: str) -> list[str]:
    """Names of two or more words of which no part is in the source."""
    if contains_ethiopic(source):
        return []  # The name may be a correct transliteration.
    known = set(re.findall(r"[a-z]+", source.lower()))
    missing = []
    for name in _NAME_RE.findall(answer.replace("*", "")):
        words = [w for w in name.lower().split() if w not in _HELPER_WORDS | _CALENDAR_WORDS]
        initials = "".join(w[0] for w in words)
        if len(words) >= 2 and initials not in known and not known.intersection(words):
            missing.append(name)
    return missing


# --- Meaning of a sentence -----------------------------------------------------------------------

_NEGATORS = frozenset({"not", "never", "no", "cannot"})
# "not later than", "not only": the word after "not" is a limit, not a denied fact.
_LIMIT_WORDS = frozenset("only later less more fewer longer earlier limited just until necessarily".split())
_OPENS_CONDITION = frozenset("if when unless where whether except without until who which that failing".split())
_EXCEPTION_RE = re.compile(r"\b(?:unless|except|without|until|only)\b|በስተቀር|ብቻ|ካል|ያለ\s")
_CONDITION_RE = re.compile(r"\b(?:if|when|unless|where|in case)\b")
_DUTY_RE = re.compile(r"\b(?:must|shall|will|may|can|pays?|owes?|gives?|is to)\b")

_AM_FIXED = {
    normalize_ethiopic_orthography(word): key
    for word, key in {
        "አለበት": ("must", False), "አለባቸው": ("must", False), "ይኖርበታል": ("must", False),
        "የለበትም": ("must", True), "የለባቸውም": ("must", True),
        "አለው": ("has", False), "አላቸው": ("has", False), "የለውም": ("has", True), "የላቸውም": ("has", True),
        "አለ": ("exists", False), "የለም": ("exists", True),
    }.items()
}  # fmt: skip
_AM_IS = frozenset({"ነው", "ናቸው", "ናት"})
_AM_IS_NOT = frozenset({"አይደለም", "አይደሉም", "አይደለችም"})


def _consonants(word: str) -> str:
    """Ethiopic letters without their vowels, so that forms of one verb look alike."""
    return "".join(chr(0x1200 + (ord(ch) - 0x1200) // 8 * 8) for ch in word)


def _amharic_key(token: str) -> tuple[str, Optional[bool]]:
    """(key, denied?) - None when the token is not a verb form that can be denied."""
    if token in _AM_FIXED:
        return _AM_FIXED[token]
    if len(token) >= 4 and token[:2] in ("አይ", "አል", "አት") and token.endswith("ም"):
        return _consonants(token[2:-1]), True
    if len(token) >= 5 and token.startswith(("የማይ", "የማት")):
        return _consonants(token[3:]), True
    if len(token) >= 4 and token[0] in "ይት" and token[-1] in "ልሉ":
        return _consonants(token[1:-1]), False
    if len(token) >= 4 and token.startswith("የሚ"):
        return _consonants(token[2:]), False
    return _consonants(min(amharic_stem_variants(token) or [token], key=len))[:4], None


_ROLE_WORDS = {
    normalize_ethiopic_orthography(word).lower(): f"role{pair}{side}"
    for pair, sides in enumerate(OPPOSING_ROLE_PAIRS)
    for side, words in enumerate(sides)
    for word in words
}


def _role_key(token: str) -> Optional[str]:
    for form in (token, token.removesuffix("s"), token[1:] if token[0] in "የበለከ" else token):
        if form in _ROLE_WORDS:
            return _ROLE_WORDS[form]
    return None


@dataclass
class _Statement:
    text: str
    topic: set[str] = field(default_factory=set)
    roles: list[str] = field(default_factory=list)
    said: set[str] = field(default_factory=set)
    denied: set[str] = field(default_factory=set)

    def coverage(self, topic: set[str]) -> float:
        return len(topic & self.topic) / len(topic) if topic else 0.0


def _read(sentence: str) -> _Statement:
    text = normalize_ethiopic_orthography(sentence, fold_punctuation=False).lower().replace("’", "'")
    text = re.sub(r"^\W*(?:yes|no|አዎ|አይ)\s*[,.፣:]\s*", "", text)
    text = re.sub(r"\bcan't\b", "can not", re.sub(r"\bwon't\b", "will not", text)).replace("n't", " not")
    text = re.sub(r"\bnon-?(?=[a-z]{4,})", "not ", text)
    result = _Statement(text)
    deny_next = after_denial = in_condition = False
    previous = ""
    for token in _WORD_RE.findall(text):
        role = _role_key(token)
        if role:
            result.roles.append(role)
            continue
        if contains_ethiopic(token):
            if token in _AM_IS or token in _AM_IS_NOT:
                if previous:
                    (result.denied if token in _AM_IS_NOT else result.said).add(previous)
                    if token in _AM_IS_NOT:
                        result.said.discard(previous)
                continue
            key, is_denied = _amharic_key(token)
            result.topic.add(key)
            if is_denied is not None:
                (result.denied if is_denied else result.said).add(key)
            previous = key
            continue
        if token in _OPENS_CONDITION:
            in_condition = True
        if token in _NEGATORS:
            deny_next = True
            continue
        if deny_next and token in _LIMIT_WORDS:
            deny_next, after_denial = False, True
            continue
        if token in _HELPER_WORDS or token in _OPENS_CONDITION:
            continue
        key = token[:5]
        result.topic.add(key)
        if deny_next:
            # "If rent is not paid" does not deny that rent must be paid.
            if not in_condition:
                result.denied.add(key)
            deny_next, after_denial = False, True
        elif not after_denial:
            # After a "not" it is unclear what else is denied ("not refundable or transferable").
            result.said.add(key)
    result.said -= result.denied
    return result


def _negation_flipped(answer: _Statement, sources: list[_Statement]) -> bool:
    if _EXCEPTION_RE.search(answer.text):
        return False
    for key in answer.said | answer.denied:
        same = opposite = 0.0
        for source in sources:
            coverage = source.coverage(answer.topic)
            if coverage < SAME_TOPIC or answer.roles and source.roles and not set(answer.roles) & set(source.roles):
                continue
            if key in (source.denied if key in answer.denied else source.said):
                same = max(same, coverage)
            elif key in (source.said if key in answer.denied else source.denied):
                if not _EXCEPTION_RE.search(source.text):
                    opposite = max(opposite, coverage)
        if opposite > same:
            return True
    return False


def _roles_swapped(answer: _Statement, sources: list[_Statement], question: _Statement) -> bool:
    topic = answer.topic
    if len(topic) < 1 and not question.roles:
        topic = question.topic  # "The lessee." only has a meaning together with the question.
    scored = [(s.coverage(topic), s) for s in sources]
    best = max((score for score, _ in scored), default=0.0)
    if best < SAME_STATEMENT:
        return False
    matches = [s for score, s in scored if score == best]
    for pair in {role[:-1] for role in answer.roles}:
        mine = [r for r in answer.roles if r.startswith(pair)]
        theirs = [[r for r in s.roles if r.startswith(pair)] for s in matches]
        if len(set(mine)) == 1:
            if any(theirs) and not any(mine[0] in roles for roles in theirs):
                return True
        elif _is_plain_duty(answer.text):
            # "The lessor shall pay the lessee" against "The lessee shall pay the lessor".
            pairs = [r for s, r in zip(matches, theirs, strict=True) if len(set(r)) == 2 and _is_plain_duty(s.text)]
            if pairs and all(roles[0] != mine[0] for roles in pairs):
                return True
    return False


def _is_plain_duty(text: str) -> bool:
    return bool(
        _DUTY_RE.search(text)
        and not _CONDITION_RE.search(text)
        and not re.search(r"\b(?:by|between|both|and|or|from)\b", text)
        and not contains_ethiopic(text)
    )


def _only_other_party_in_source(answer: str, source: str, question: str) -> bool:
    """The source names one side of a pair such as lessor/lessee, the answer only the other."""
    asked, given = detect_roles(question), detect_roles(answer)
    return any(
        len(sides) == 1 and len(given.get(pair, ())) == 1 and given[pair] != sides and pair not in asked
        for pair, sides in detect_roles(source).items()
    )


def find_problem(answer: str, source: str, question: str = "") -> Optional[str]:
    """A reason to reject the answer, or None."""
    context = f"{source}\n{question}"
    numbers = unknown_numbers(answer, context)
    if numbers:
        return f"ungrounded_numbers:{','.join(sorted(numbers))}"
    if unknown_contacts(answer, context):
        return "ungrounded_contact"
    if unknown_names(answer, context):
        return "ungrounded_name"
    sources = [_read(s) for s in _sentences(source, wrapped=True)]
    asked = _read(question)
    statements = [_read(s) for s in _sentences(answer)]
    if _only_other_party_in_source(answer, source, question) or any(
        _roles_swapped(s, sources, asked) for s in statements
    ):
        return "role_reversal"
    if any(_negation_flipped(s, sources) for s in statements):
        return "negation_mismatch"
    return None
