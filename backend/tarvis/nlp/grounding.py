"""Does an answer say the same as its source? Rule-based checks for the most harmful mistakes.

They compare an answer sentence with the source sentences that share its words, and look for a flipped
"not", swapped parties, changed units ("working days" for "consecutive days"), replies about something
else, and numbers, names or contacts that are not in the source. They are careful rather than complete:
a paraphrase that shares few words with the source is not judged.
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
    expand_general_concepts,
    has_negation,
    normalize_ethiopic_orthography,
    tokenize_searchable,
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


def _fold(text: str) -> str:
    """Lower case with one spelling per sound; punctuation stays."""
    return normalize_ethiopic_orthography(text, fold_punctuation=False).lower().replace("ኣ", "አ")


def _spelled_numbers(text: str) -> list[tuple[int, str]]:
    """Numbers written as words, each with the text that follows it."""
    folded = _fold(text)
    found: list[tuple[int, str]] = []
    total, current, last = 0, 0, None
    tokens = [(m.group(), m.start()) for m in re.finditer(r"[a-z]+|[\u1200-\u135a]+|\d+", folded)]
    for token, start in [*tokens, ("", len(folded))]:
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
                found.append((total + current, folded[start:]))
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


# --- Units: what a number counts -----------------------------------------------------------------

# unit: (pattern, English, Amharic)
_UNITS = {
    "day": (r"days?|(?:ቀን|ቀናት|ቀኖች)[ምናንው]?", "days", "ቀናት"),
    "week": (r"weeks?|ሳምንታ?ት[ምናን]?", "weeks", "ሳምንታት"),
    "month": (r"months?|(?:ወር|ወራት)[ምናን]?", "months", "ወራት"),
    "year": (r"years?|አመታ?ት[ምናን]?", "years", "ዓመታት"),
    "hour": (r"hours?|ሰአታ?ት[ምናን]?", "hours", "ሰዓታት"),
    "minute": (r"minutes?|ደቂቃ(?:ዎች)?[ምናን]?", "minutes", "ደቂቃዎች"),
    "percent": (r"percent|%|(?:በመቶ|ፐርሰንት)[ምናን]?", "percent", "በመቶ"),
    "birr": (r"birr|etb|ብር[ምናን]?", "Birr", "ብር"),
    "dollar": (r"dollars?|usd|\$|ዶላር[ምናን]?", "dollars", "ዶላር"),
    "euro": (r"euros?|eur|€|ዩሮ[ምናን]?", "euros", "ዩሮ"),
}
_KINDS = {
    "working": (r"working|business|የ?ስራ", "working", "የስራ"),
    "consecutive": (r"consecutive|calendar|successive|consecutively|በ?ተከታታይ|የ?ካላንደር", "consecutive", "ተከታታይ"),
}
# Words that may stand between a number and its unit.
_FILLER_WORDS = frozenset("full paid additional extra more further whole us ሙሉ ተጨማሪ".split())
_UNIT_TOKEN_RE = re.compile(r"[\s\-]*([a-z]+|[\u1200-\u135a]+|[%$€])")
_CURRENCY_BEFORE_RE = re.compile(r"(birr|etb|usd|eur|ብር|ዶላር|[$€])\.?\s*$")
_AM_DATE_BEFORE_RE = re.compile(
    r"(?:መስከረም|ጥቅምት|ህዳር|ታህሳስ|ታህሣሥ|ጥር|የካቲት|መጋቢት|ሚያዝያ|ግንቦት|ሰኔ|ሀምሌ|ነሀሴ|ጳጉሜን?)\s*$"
)


def _name_in(table: dict[str, tuple[str, str, str]], word: str) -> Optional[str]:
    return next((name for name, (pattern, *_) in table.items() if re.fullmatch(pattern, word)), None)


@dataclass(frozen=True)
class _Quantity:
    value: str
    unit: Optional[str] = None
    kinds: frozenset[str] = frozenset()


def _unit_after(text: str) -> tuple[Optional[str], frozenset[str]]:
    """The unit at the start of the text, and which days are counted: "(five) working days"."""
    text = re.sub(r"^\s*\([^)\n]*\)", "", text.lstrip(" \t)"))
    text = re.sub(r"^\s*per cent\b", " percent", text)
    unit, kinds, position = None, set(), 0
    for _ in range(5):
        match = _UNIT_TOKEN_RE.match(text, position)
        if not match or "\n" in match.group():
            break
        word, position = match.group(1), match.end()
        kind = _name_in(_KINDS, word)
        if kind:
            kinds.add(kind)
        elif unit:
            break
        elif found := _name_in(_UNITS, word):
            unit = found
        elif word not in _FILLER_WORDS:
            break
    return unit, frozenset(kinds) if unit == "day" else frozenset()


def _quantities(text: str) -> list[_Quantity]:
    folded = _fold(text)
    found = [_Quantity(str(n), *_unit_after(rest)) for n, rest in _spelled_numbers(text)]
    for match in _DIGITS_RE.finditer(folded):
        unit, kinds = _unit_after(folded[match.end() :])
        before = folded[: match.start()]
        if unit == "day" and _AM_DATE_BEFORE_RE.search(before):
            unit = None  # "መጋቢት 1 ቀን" is a date.
        if unit is None and (currency := _CURRENCY_BEFORE_RE.search(before)):
            unit = _name_in(_UNITS, currency.group(1))
        found.append(_Quantity(match.group().replace(",", ""), unit, kinds))
    return found


def _unit_changed(answer: str, source: str) -> bool:
    """The answer gives a number of the source another unit, or other days."""
    in_source = _quantities(source)
    for said in _quantities(answer):
        if not said.unit:
            continue
        same_number = [q for q in in_source if q.value == said.value]
        with_unit = [q for q in same_number if q.unit]
        if not with_unit:
            # A table can have the unit in its heading, far from the number.
            words = set(re.findall(r"[a-z]+|[\u1200-\u135a]+", _fold(source)))
            if same_number and any(not any(_name_in(_KINDS, w) == kind for w in words) for kind in said.kinds):
                return True
            continue
        same_unit = [q for q in with_unit if q.unit == said.unit]
        if not any(said.kinds <= q.kinds for q in same_unit):
            return True
        # "10 days" is a shorter time than "10 working days".
        if "working" not in said.kinds and all("working" in q.kinds for q in same_unit):
            return True
    return False


_AM_SINGULAR = {"ቀናት": "ቀን", "ሳምንታት": "ሳምንት", "ወራት": "ወር", "ዓመታት": "ዓመት", "ሰዓታት": "ሰዓት", "ደቂቃዎች": "ደቂቃ"}
_ONLY_NUMBER_RE = re.compile(r"(?P<before>[^\d]*)(?P<number>\d+(?:[.,]\d+)*)(?P<after>[^\d]*)")


def _write(number: str, unit: str, kinds: frozenset[str], language: str) -> str:
    amharic = language == "am"
    column = 2 if amharic else 1
    word = _UNITS[unit][column]
    if number == "1":
        word = _AM_SINGULAR.get(word, word) if amharic else word.removesuffix("s")
    return " ".join([number, *(_KINDS[kind][column] for kind in sorted(kinds)), word])


def _only_number(answer: str) -> Optional[re.Match[str]]:
    """Match an answer that is just a number, with or without a unit: "60", "47,500 Birr", "$500"."""
    text = re.sub(r"\bper cent\b", "percent", _fold(ethiopic_numerals_to_ascii(answer)))
    match = _ONLY_NUMBER_RE.fullmatch(text.strip(" \n.።"))
    if not match:
        return None
    before, after = match["before"].strip(), re.findall(r"[^\s\-]+", match["after"])
    if before and not _CURRENCY_BEFORE_RE.fullmatch(before):
        return None
    return match if all(_name_in(_UNITS | _KINDS, word) for word in after) else None


def is_only_number(answer: str) -> bool:
    return _only_number(answer) is not None


def complete_number(answer: str, source: str, language: str) -> Optional[str]:
    """Write a number with its unit in the language of the answer.

    A missing unit comes from the source. None when the source has several units for the number.
    """
    match = _only_number(answer)
    if not match:
        return answer
    number = match["number"]
    said = _quantities(match.group())[0]
    if said.unit:
        in_language = contains_ethiopic(answer) if language == "am" else not contains_ethiopic(answer)
        return answer if in_language else _write(number, said.unit, said.kinds, language)
    units = {(q.unit, q.kinds) for q in _quantities(source) if q.value == said.value and q.unit}
    if not units:
        return number
    return _write(number, *units.pop(), language) if len(units) == 1 else None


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


# --- Is it about the question at all? ------------------------------------------------------------

_ASKS_NUMBER_RE = re.compile(r"\bhow (?:much|many)\b|ስንት")
_ASKS_WHICH_RE = re.compile(r"\bor\b|ወይስ|ወይም")
_BOTH_OR_NONE_RE = re.compile(r"\b(?:both|neither|each|either|nobody|none|free|unlimited)\b|ሁለቱ|እያንዳንዱ|ማንም|ነጻ")

# Different names for the document itself.
_THIS_DOCUMENT_RE = re.compile(r"(?:contract|agreement|lease|deal)s?$|[የበለከ]?(?:ውል|ውሉ|ስምምነት)")


def _topic_words(text: str) -> set[str]:
    topic = set()
    for word in tokenize_searchable(text):
        if word[0].isdigit() or word in _HELPER_WORDS or _name_in(_UNITS | _KINDS, _fold(word)):
            continue
        if _THIS_DOCUMENT_RE.match(word):
            topic.add("document")
        else:
            topic.add(_amharic_key(word)[0] if contains_ethiopic(word) else word[:5])
    return topic


def _share_topic(question: str, text: str) -> bool:
    asked = _topic_words(question)
    related = " ".join(expand_general_concepts(question, max_terms=60))
    return not asked or bool((asked | _topic_words(related)) & _topic_words(text))


def _off_topic(answer: str, source: str, question: str) -> bool:
    """The answer lacks what was asked for, and neither it nor its source mentions the subject.

    Different words for the same thing are common, so missing words alone are not a reason.
    """
    same_script = contains_ethiopic(question) == contains_ethiopic(source)
    if _share_topic(question, answer) or same_script and _share_topic(question, source):
        return False
    asked, said = _fold(question), _fold(answer)
    if not _topic_words(answer):
        return same_script and bool(_digits(answer))  # Only a number, from a passage about something else.
    if has_negation(answer) or _BOTH_OR_NONE_RE.search(said):
        return False
    if _ASKS_NUMBER_RE.search(asked) and not _quantities(answer):
        return True
    given = detect_roles(answer)
    if _ASKS_WHICH_RE.search(asked) and any(
        len(sides) == 2 and pair not in given for pair, sides in detect_roles(question).items()
    ):
        return True
    # A heading copied from the source.
    lines = {_fold(line).strip() for line in source.splitlines()}
    return same_script and said.strip() in lines and not _SENTENCE_END_RE.search(answer)


def find_problem(answer: str, source: str, question: str = "") -> Optional[str]:
    """A reason to reject the answer, or None."""
    context = f"{source}\n{question}"
    numbers = unknown_numbers(answer, context)
    if numbers:
        return f"ungrounded_numbers:{','.join(sorted(numbers))}"
    if _unit_changed(answer, source):
        return "wrong_unit"
    if question and _off_topic(answer, source, question):
        return "off_topic"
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
