"""Wrong answers found in review: each must stay fixed, without rejecting correct answers."""

from __future__ import annotations

import io
import json
import zipfile

from fastapi.testclient import TestClient
import pymupdf
import pytest
from support import drain_queue, upload_file

from tarvis import cli
from tarvis.ai import service as ai
from tarvis.core import config
from tarvis.db.pool import get_connection
from tarvis.ingestion.documents import extract_and_chunk_docx_report, infer_document_scope_from_query
from tarvis.nlp.amharic_qa import validate_structured_response
from tarvis.nlp.query_engine import classify_conversation_dependency

# --- Which document is meant ---------------------------------------------------------------------

DOCS = [
    {"id": 1, "filename": "HR_Policy.pdf"},
    {"id": 2, "filename": "Machinery_Rental_Agreement.pdf"},
    {"id": 3, "filename": "Travel_Expenses.docx"},
    {"id": 4, "filename": "የቤት_ኪራይ_ውል.pdf"},
]


@pytest.mark.parametrize(
    "question",
    [
        "What is the refund policy?",
        "What is the rental price per day?",
        "Is there an agreement about confidentiality?",
        "How are expenses approved?",
        "What are the travel expenses limits?",
        "Is there an exception in the refund policy?",
        "What does the contract say about delays?",
        "የኪራይ ዋጋው ስንት ነው?",
        "የቤት ኪራይ አበል ስንት ነው?",
    ],
)
def test_topic_words_do_not_pick_a_document(question: str) -> None:
    assert infer_document_scope_from_query(question, DOCS) == (None, [])


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What does HR_Policy.pdf say about refunds?", 1),
        ("What does the HR policy say about refunds?", 1),
        ("Summarize the machinery rental agreement", 2),
        ("Who repairs it according to the machinery agreement?", 2),
        ("What is the price in the rental agreement?", 2),
        ("What is the limit in the travel file?", 3),
        ("በቤት ኪራይ ውል ውስጥ ቅጣቱ ስንት ነው?", 4),
    ],
)
def test_a_named_document_is_used(question: str, expected: int) -> None:
    assert infer_document_scope_from_query(question, DOCS) == (expected, [])


def test_a_name_that_fits_two_documents_is_ambiguous() -> None:
    docs = [{"id": 1, "filename": "Rental_2023.pdf"}, {"id": 2, "filename": "Rental_2024.pdf"}]
    found, options = infer_document_scope_from_query("What is the price in the rental contract?", docs)
    assert found is None and len(options) == 2
    assert infer_document_scope_from_query("price in the rental 2024 contract", docs) == (2, [])


# --- Word headings -------------------------------------------------------------------------------

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def docx(*paragraphs: tuple[int, str]) -> bytes:
    """(0, text) is a normal paragraph, (n, text) a heading of level n."""
    xml = ""
    for level, text in paragraphs:
        style = f'<w:pPr><w:pStyle w:val="Heading{level}"/></w:pPr>' if level else ""
        xml += f"<w:p>{style}<w:r><w:t>{text}</w:t></w:r></w:p>"
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr("word/document.xml", f"<w:document {W}><w:body>{xml}</w:body></w:document>")
    return out.getvalue()


FILLER = "The parties agree to follow this rule carefully and in good faith. "


@pytest.mark.parametrize("level", [1, 0])
@pytest.mark.parametrize("length", [1, 14, 60])
def test_word_passages_carry_their_own_heading(level: int, length: int) -> None:
    topics = {"1": "Payment is due in 30 days.", "2": "Repair takes 24 hours.", "3": "Notice is 60 days."}
    parts = [(0, "This contract has three articles.")]
    for number, text in topics.items():
        parts += [(level, f"Article {number} Rule"), (0, f"{text} {FILLER * length}")]
    _, chunks, _ = extract_and_chunk_docx_report(docx(*parts))
    for number, text in topics.items():
        chunk = next(c for c in chunks if text in c["content"])
        assert (chunk["article_number"], chunk["section_title"]) == (number, f"Article {number} Rule")
    intro = next(c for c in chunks if "three articles" in c["content"])
    assert intro["section_title"] is None and intro["article_number"] is None
    keys = [(c["page_number"], c["chunk_index"]) for c in chunks]
    assert len(keys) == len(set(keys))


def test_word_subheadings_keep_the_article_and_no_text_is_lost() -> None:
    data = docx((1, "Article 7 Leave"), (2, "Sick leave"), (0, "Ten days."), (2, "Annual leave"), (0, "16 days."))
    _, chunks, _ = extract_and_chunk_docx_report(data)
    by_title = {c["section_title"]: c for c in chunks}
    assert by_title["Sick leave"]["article_number"] == by_title["Annual leave"]["article_number"] == "7"
    everything = " ".join(c["content"] for c in chunks)
    assert all(text in everything for text in ("Article 7 Leave", "Sick leave", "Ten days.", "16 days."))


# --- Checking an answer against its sources ------------------------------------------------------


def verdict(answer: str, evidence: str, question: str = "", language: str = "en") -> str | None:
    raw = json.dumps({"answer": answer, "sources": ["S1"], "status": "answered"})
    result = validate_structured_response(raw, {"S1": evidence}, response_language=language, query=question)
    return None if result["valid"] else result["reason"].split(":")[0]


@pytest.mark.parametrize(
    ("answer", "evidence", "question", "reason"),
    [
        ("The deposit is refundable.", "The deposit is not refundable.", "", "negation_mismatch"),
        ("The deposit is not refundable.", "The deposit is refundable.", "", "negation_mismatch"),
        ("The deposit will be refunded.", "The deposit shall not be refunded.", "", "negation_mismatch"),
        ("The tenant may sublet the house.", "The tenant may not sublet the house.", "", "negation_mismatch"),
        ("Yes, the tenant can sublet it.", "The tenant cannot sublet the house.", "", "negation_mismatch"),
        ("The deposit is refundable.", "The deposit is non-refundable.", "", "negation_mismatch"),
        ("The deposit is refundable.", "The fee is refundable. The deposit is not refundable.", "", "negation_mismatch"),
        ("The lessee must repair it.", "The lessor must repair it. The lessee pays rent.", "", "role_reversal"),
        ("The lessee must repair the machine.", "The lessor must repair the machine.", "Must the lessor or lessee repair it?", "role_reversal"),
        ("The lessee.", "The lessor must repair the machine. The lessee pays rent.", "Who must repair the machine?", "role_reversal"),
        ("The lessor shall pay the lessee 500 birr.", "The lessee shall pay the lessor 500 birr.", "", "role_reversal"),
        ("The CEO is John Smith.", "The company was founded in Addis Ababa.", "", "ungrounded_name"),
        ("John Smith is the CEO.", "The company has a CEO.", "", "ungrounded_name"),
        ("Write to boss@example.com.", "Write to info@example.com.", "", "ungrounded_contact"),
        ("You get six days of leave.", "You get five days of leave.", "", "ungrounded_numbers"),
        ("You get 6 days of leave.", "You get five days of leave.", "", "ungrounded_numbers"),
    ],
)  # fmt: skip
def test_wrong_answers_are_rejected(answer: str, evidence: str, question: str, reason: str) -> None:
    assert verdict(answer, evidence, question) == reason


@pytest.mark.parametrize(
    ("answer", "evidence", "question"),
    [
        ("You get 5 days.", "You get five days.", ""),
        ("You get twenty-five days.", "You get 25 days.", ""),
        ("The notice period is 120 days.", "Notice: one hundred and twenty days.", ""),
        ("The two parties must agree.", "The lessor and the lessee must agree.", ""),
        ("The deposit is not refundable.", "The deposit is not refundable.", ""),
        ("No, the deposit cannot be refunded.", "The deposit is not refundable.", "Is the deposit refundable?"),
        ("The deposit is refundable.", "The fee is not refundable. The deposit is refundable.", ""),
        ("The deposit is refundable if the lessor cancels.", "The deposit is not refundable unless the lessor cancels.", ""),
        ("The stay is up to 5 days.", "The stay shall not exceed 5 days.", ""),
        ("Pay within 5 days.", "Pay not later than 5 days after delivery.", ""),
        ("Rent is paid even if the machine is not used.", "Rent is due even when the machine is not used.", ""),
        ("Leave is granted with approval.", "Leave is not granted without approval. Leave is granted with approval.", ""),
        ("The lessor must repair the machine.", "The lessor must repair the machine rented by the lessee.", ""),
        ("The lessor.", "The lessor must repair the machine. The lessee pays rent.", "Who must repair the machine?"),
        ("The machine is repaired by the lessor for the lessee.", "The lessor shall repair the machine for the lessee.", ""),
        ("The agreement is between the lessee and the lessor.", "This agreement is between the lessor and the lessee.", ""),
        ("The tenant pays the landlord.", "The lessee shall pay the lessor.", ""),
        ("The CEO is Abebe Kebede.", "ዋና ሥራ አስኪያጅ አበበ ከበደ ነው።", ""),
        ("Human Resources approves leave.", "Leave is approved by HR.", ""),
        ("Key Dates:\n- Payment is due in 30 days.", "Payment is due in 30 days.", ""),
        ("The Company must pay on Monday.", "The employer must pay on Monday.", ""),
        ("Rent must be paid within 5 days.", "If rent is not paid within 5 days, the lessor may terminate.", ""),
        ("The lessor may terminate if the lessee does not pay.", "If the lessee does not pay, the lessor may terminate.", ""),
        ("The lessee pays rent of 500 birr monthly.", "The lessor receives rent of 500 birr monthly. The lessee uses it.", ""),
        ("It is not transferable.", "The licence is not refundable or transferable.", ""),
        ("Pay Abebe Kebede 500 birr.", "Payment of 500 birr goes to ABEBE KEBEDE.", ""),
    ],
)  # fmt: skip
def test_correct_answers_are_accepted(answer: str, evidence: str, question: str) -> None:
    assert verdict(answer, evidence, question) is None


@pytest.mark.parametrize(
    ("answer", "evidence", "reason"),
    [
        ("ቅድመ ክፍያው ይመለሳል።", "ቅድመ ክፍያው አይመለስም።", "negation_mismatch"),
        ("ቅድመ ክፍያው አይመለስም።", "ቅድመ ክፍያው ይመለሳል።", "negation_mismatch"),
        ("ተከራዩ ማሽኑን ማከራየት ይችላል።", "ተከራዩ ማሽኑን ማከራየት አይችልም።", "negation_mismatch"),
        ("ተከራዩ ማሽኑን መጠገን አለበት።", "ተከራዩ ማሽኑን መጠገን የለበትም።", "negation_mismatch"),
        ("ማሽኑን የመጠገን ኃላፊነት የተከራዩ ነው።", "ማሽኑን የመጠገን ኃላፊነት የአከራዩ ነው። ተከራዩ ኪራይ ይከፍላል።", "role_reversal"),
        ("የዓመት ፈቃድ 5 ቀን ነው።", "የዓመት ፈቃድ አስራ ስድስት ቀን ነው።", "ungrounded_numbers"),
        ("አከራዩ ይከፍላል፡፡", "ተከራዩ ይከፍላል፡፡ አከራዩ ይቀበላል፡፡", "role_reversal"),
        ("ቅድመ ክፍያው አይመለስም።", "ቅድመ ክፍያው አይመለስም።", None),
        ("ቅድመ ክፍያው ይመለሳል።", "ቅድመ ክፍያው ይመለሳል።", None),
        ("የዓመት ፈቃድ 16 ቀን ነው።", "የዓመት ፈቃድ አስራ ስድስት ቀን ነው።", None),
        ("የዓመት ፈቃድ አምስት ቀን ነው።", "የዓመት ፈቃድ 5 ቀናት ነው።", None),
        ("ማሽኑን የመጠገን ኃላፊነት የአከራዩ ነው።", "ማሽኑን የመጠገን ኃላፊነት የአከራዩ ነው። ተከራዩ ኪራይ ይከፍላል።", None),
        ("አከራዩ ውሉን ማቋረጥ ይችላል።", "ተከራዩ ካልከፈለ አከራዩ ውሉን ማቋረጥ ይችላል።", None),
    ],
)  # fmt: skip
def test_amharic_answers(answer: str, evidence: str, reason: str | None) -> None:
    assert verdict(answer, evidence, language="am") == reason


LEAVE = "አንቀጽ 2 የወሊድ ፈቃድ\n\nነፍሰ ጡር ሰራተኛ 120 ተከታታይ ቀናት የወሊድ ፈቃድ ከሙሉ ደመወዝ ጋር ታገኛለች።"
PROBATION = "አንቀጽ 3 የሙከራ ጊዜ\n\nየሙከራ ጊዜ ከ60 የስራ ቀናት መብለጥ የለበትም።\n\nየስራ መደብ | አበል\nጥበቃ | 1,150 ብር"
MANUAL = "የሰራተኞች አስተዳደር መመሪያ\n\nአንቀጽ 1 የዓመት ፈቃድ\n\nማንኛውም ቋሚ ሰራተኛ በዓመት 16 የስራ ቀናት የዓመት ፈቃድ ያገኛል።"
RENT = "Article 2 Payment\n\nThe lessee shall pay a monthly rent of 47,500 Birr no later than the fifth day of each month."


@pytest.mark.parametrize(
    ("answer", "evidence", "reason"),
    [
        ("120 የስራ ቀናት", LEAVE, "wrong_unit"),
        ("120 ተከታታይ ቀናት", LEAVE, None),
        ("120 ቀናት በተከታታይ", LEAVE, None),
        ("120 ቀናት", LEAVE, None),
        ("120 ወራት", LEAVE, "wrong_unit"),
        ("ከ60 ቀናት መብለጥ የለበትም።", PROBATION, "wrong_unit"),
        ("ከስልሳ የሥራ ቀናት መብለጥ የለበትም።", PROBATION, None),
        ("ወርሃዊ ኪራዩ 47,500 ብር ነው።", RENT, None),
        ("ወርሃዊ ኪራዩ 47,500 ዶላር ነው።", RENT, "wrong_unit"),
        ("ውሉ ከመጋቢት 1 ቀን ይጀምራል።", "The lease starts on 1 March and is extended by 1 month.", None),
        ("በ4 ሰዓት ውስጥ", "Technicians arrive within 4 hours.", None),
        ("Within 10 working days.", "Within 10 days.", "wrong_unit"),
        ("Within 10 days.", "Within ten (10) working days.", "wrong_unit"),
        ("Within ten business days.", "Within 10 (ten) working days.", None),
        ("Within 10 working days.", "Article 10\nPay within 10 working days or 10 months.", None),
        ("16 working days", "Leave | Working days\nAnnual | 16", None),
        ("16 working days", "Leave | Days\nAnnual | 16", "wrong_unit"),
        ("18 days", "The lease runs for 18 months.", "wrong_unit"),
        ("A 24-hour repair time applies.", "Repairs take 24 hours.", None),
        ("The fee is $500.", "The fee is USD 500.", None),
        ("The fee is ETB 500.", "The fee is USD 500.", "wrong_unit"),
        ("A penalty of 2% applies.", "A penalty of 2 per cent is charged.", None),
        ("5 employees get 30 days.", "30 days for each of the 5 employees.", None),
    ],
)  # fmt: skip
def test_units_stay_with_their_number(answer: str, evidence: str, reason: str | None) -> None:
    language = "am" if any(c > "ሀ" for c in answer) else "en"
    assert verdict(answer, evidence, language=language) == reason


@pytest.mark.parametrize(
    ("answer", "evidence", "question", "expected"),
    [
        ("60", PROBATION, "የሙከራ ጊዜ ከስንት ቀን መብለጥ የለበትም?", "60 የስራ ቀናት [S1]"),
        ("120", LEAVE, "የወሊድ ፈቃድ ስንት ቀን ነው?", "120 ተከታታይ ቀናት [S1]"),
        ("47,500", RENT, "ወርሃዊ ኪራዩ ስንት ብር ነው?", "47,500 ብር [S1]"),
        ("47,500 Birr", RENT, "ወርሃዊ ኪራዩ ስንት ብር ነው?", "47,500 ብር [S1]"),
        ("47,500 Birr.", RENT, "What is the monthly rent?", "47,500 Birr. [S1]"),
        ("ETB 47,500", RENT, "ወርሃዊ ኪራዩ ስንት ብር ነው?", "47,500 ብር [S1]"),
        ("47,500 dollars", RENT, "ወርሃዊ ኪራዩ ስንት ብር ነው?", "wrong_unit"),
        ("48,500 Birr", RENT, "ወርሃዊ ኪራዩ ስንት ብር ነው?", "ungrounded_numbers:48500"),
        ("10 working days", "Pay within 10 working days.", "ክፍያው በስንት ቀን ይፈጸማል?", "10 የስራ ቀናት [S1]"),
        ("2%", "A penalty of 2 percent is charged.", "ቅጣቱ ስንት ነው?", "2 በመቶ [S1]"),
        ("1", "The lease is extended by 1 month.", "ውሉ ስንት ጊዜ ይራዘማል?", "1 ወር [S1]"),
        ("1 ወር", "ውሉ ለ1 ወር ይራዘማል።", "How long is the extension?", "1 month [S1]"),
        ("120 ተከታታይ ቀናት", LEAVE, "How many days of maternity leave?", "120 consecutive days [S1]"),
        ("120", LEAVE, "How many days of maternity leave?", "120 consecutive days [S1]"),
        ("120", "Users | 120", "How many users are covered?", "120 [S1]"),
        ("60", PROBATION, "የወሊድ ፈቃድ ስንት ቀን ነው?", "off_topic"),
        ("61", PROBATION, "የሙከራ ጊዜ ስንት ቀን ነው?", "ungrounded_numbers:61"),
        ("5", "Pay in 5 days. The term is 5 months.", "How long is the term?", "bare_number"),
    ],
)  # fmt: skip
def test_a_number_alone_gets_its_unit_in_the_right_language(answer: str, evidence: str, question: str, expected: str) -> None:
    raw = json.dumps({"answer": answer, "sources": ["S1"], "status": "answered"})
    language = "am" if question.endswith("ው?") or "ስንት" in question else "en"
    result = validate_structured_response(raw, {"S1": evidence}, response_language=language, query=question)
    assert (result["answer"] or result["reason"]) == expected


@pytest.mark.parametrize(
    ("answer", "evidence", "question", "reason"),
    [
        ("የተሰጠው መስፈር ሁኔታ የአምባሳይ ሰራተኞች የሰራተኞች አስተዳደር መመሪያ ዓላማ ብቻ።", MANUAL, "ወርሃዊ ኪራዩ ስንት ብር ነው?", "off_topic"),
        ("የሰራተኞች አስተዳደር መመሪያ", MANUAL, "የጎማ ወጪ የሚሸፍነው አከራዩ ነው ወይስ ተከራዩ?", "off_topic"),
        ("Staff Manual", "Staff Manual\n\nLeave is 16 days.", "Who insures the vehicles?", "off_topic"),
        ("ተከራዩ", "The lessee pays for tyres and fuel.", "የጎማ ወጪ የሚሸፍነው አከራዩ ነው ወይስ ተከራዩ?", None),
        ("ሁለቱም ወገኖች", "Both parties pay for tyres.", "የጎማ ወጪ የሚሸፍነው አከራዩ ነው ወይስ ተከራዩ?", None),
        ("By negotiation, then arbitration.", "Disputes are settled by negotiation, then arbitration.", "How are disagreements resolved?", None),
        ("As agreed by the parties.", "The penalty is agreed by the parties.", "How much is the penalty?", None),
        ("Abay Transport", "Parties\nAbay Transport\nSelam Trading", "Who are the parties?", None),
    ],
)  # fmt: skip
def test_replies_about_something_else_are_rejected(
    answer: str, evidence: str, question: str, reason: str | None
) -> None:
    language = "am" if any(c > "ሀ" for c in question) else "en"
    assert verdict(answer, evidence, question, language) == reason


# The same facts in both languages: (English passage, Amharic passage, questions, right answers).
CONTRACT_FACTS = [
    ("If payment is late, a penalty of 2 percent of the unpaid amount is charged for every week of delay.",
     "ክፍያ ከዘገየ ለእያንዳንዱ የዘገየ ሳምንት ካልተከፈለው መጠን 2 በመቶ ቅጣት ይከፈላል።",
     "What happens if we pay late?", "ክፍያ ብናዘገይ ምን ይሆናል?", "A penalty of 2 percent per week.", "2 በመቶ ቅጣት"),
    ("Either party may terminate this contract by giving 60 days written notice.",
     "ማንኛውም ወገን የ60 ቀናት የጽሑፍ ማስጠንቀቂያ በመስጠት ውሉን ማቋረጥ ይችላል።",
     "How can we cancel the agreement?", "ውሉን እንዴት ማፍረስ እንችላለን?", "By 60 days written notice.", "የ60 ቀናት ማስጠንቀቂያ በመስጠት"),
    ("The lessor is responsible for repairing breakdowns of the printers at its own cost.",
     "አከራዩ የማተሚያ ማሽኖቹ ሲበላሹ በራሱ ወጪ የመጠገን ኃላፊነት አለበት።",
     "Who fixes the printers when they break?", "ፕሪንተሮቹ ቢበላሹ ማን ይጠግናል?", "The lessor.", "አከራዩ"),
    ("This agreement takes effect on 1 March 2026 and remains valid for 18 months.",
     "ይህ ስምምነት ከመጋቢት 1 ቀን ጀምሮ ለ18 ወራት የጸና ይሆናል።",
     "How long does the contract last?", "ውሉ ለምን ያህል ጊዜ ይቆያል?", "18 months", "18 ወራት"),
    ("Both parties shall keep all technical and business information secret for three years.",
     "ሁለቱም ወገኖች ማንኛውንም የቴክኒክና የንግድ መረጃ ለሦስት ዓመታት በሚስጥር ይጠብቃሉ።",
     "For how long must information stay confidential?", "መረጃውን ለስንት ዓመት ሚስጥር ማድረግ አለብን?", "Three years", "ሦስት ዓመታት"),
    ("Technicians must arrive on site within 4 hours after a fault is reported.",
     "ብልሽት ከተገለጸ በኋላ ቴክኒሻኖች በ4 ሰዓት ውስጥ በቦታው መድረስ አለባቸው።",
     "How quickly will support come after we report a problem?", "ችግር ካሳወቅን በኋላ ባለሙያ በምን ያህል ጊዜ ይመጣል?",
     "Within 4 hours", "በ4 ሰዓት ውስጥ"),
    ("The software license covers 120 users; additional users cost 1,800 Birr each per year.",
     "የሶፍትዌር ፈቃዱ ለ120 ተጠቃሚዎች ነው፤ ለእያንዳንዱ ተጨማሪ ተጠቃሚ በዓመት 1,800 ብር ይከፈላል።",
     "How many people can use the software?", "ሶፍትዌሩን ስንት ሰው መጠቀም ይችላል?", "120 users", "120 ተጠቃሚዎች"),
    ("The deposit of 90,000 Birr is returned within 30 days after the equipment is handed back undamaged.",
     "የ90,000 ብር ማስያዣ ዕቃው ያለ ጉዳት ከተመለሰ በኋላ በ30 ቀናት ውስጥ ይመለሳል።",
     "When do we get our security money back?", "ያስያዝነው ገንዘብ መቼ ይመለስልናል?", "Within 30 days", "በ30 ቀናት ውስጥ"),
]  # fmt: skip


@pytest.mark.parametrize("fact", CONTRACT_FACTS, ids=lambda fact: fact[2])
def test_right_answers_pass_in_and_across_languages(fact: tuple[str, ...]) -> None:
    english, amharic, question_en, question_am, answer_en, answer_am = fact
    for evidence in (english, amharic):
        assert verdict(answer_en, evidence, question_en) is None
        assert verdict(answer_am, evidence, question_am, "am") is None


def test_a_second_try_leaves_out_the_misleading_passage(monkeypatch: pytest.MonkeyPatch) -> None:
    offered: list[list[str]] = []

    def fake_chat(_endpoint, body):
        offered.append(body["format"]["properties"]["sources"]["items"]["enum"])
        first = {"answer": "የሰራተኞች አስተዳደር መመሪያ", "sources": ["S2"], "status": "answered"}
        second = {"answer": "47,500", "sources": ["S1"], "status": "answered"}
        return json.dumps(first if len(offered) == 1 else second), {"incomplete": False}

    monkeypatch.setattr(ai, "_post_chat", fake_chat)
    passages = [{"chunk_id": n, "page_number": 1, "content": c, "filename": "a"} for n, c in enumerate((RENT, MANUAL), 1)]
    answer, usage = ai.generate_answer_with_meta("ወርሃዊ ኪራዩ ስንት ብር ነው?", passages)
    assert offered == [["S1", "S2"], ["S1"]]
    assert answer == "47,500 ብር [S1]" and usage["attempts"] == 2


@pytest.mark.parametrize("status", ["insufficient_evidence", "answered"])
@pytest.mark.parametrize(
    "copied",
    [
        "የተጠየቀውን ብቻ መልስ። መልሱ በምንጮቹ ውስጥ ከሌለ status ን insufficient_evidence አድርግ።",
        "የተጠየቀው መረጃ በሰነዱ ውስጥ ካልተገኘ በግልጽ አሳውቅ።",
    ],
)
def test_instructions_are_never_shown_as_the_answer(monkeypatch: pytest.MonkeyPatch, status: str, copied: str) -> None:
    replies = [
        {"answer": "የሰራተኞች አስተዳደር መመሪያ", "sources": ["S2"], "status": "answered"},
        {"answer": copied, "sources": ["S1"], "status": status},
    ]
    monkeypatch.setattr(ai, "_post_chat", lambda *_: (json.dumps(replies.pop(0)), {"incomplete": False}))
    passages = [{"chunk_id": n, "page_number": 1, "content": c, "filename": "a"} for n, c in enumerate((RENT, MANUAL), 1)]
    question = "ወርሃዊ ኪራዩ ስንት ብር ነው?"
    answer, _ = ai.generate_answer_with_meta(question, passages)
    build = ai.build_insufficient_evidence_message if status != "answered" else ai.build_validation_failure_message
    assert answer == build(question)


def test_not_found_never_shows_an_unrelated_fact(monkeypatch: pytest.MonkeyPatch) -> None:
    rent = "The lessee shall pay a monthly rent of 47,500 Birr no later than the fifth day of each month."
    reply = json.dumps({"answer": rent, "sources": ["S1"], "status": "insufficient_evidence"})
    monkeypatch.setattr(ai, "_post_chat", lambda *_: (reply, {"incomplete": False}))
    question = "What is the penalty for late payment of rent?"
    passages = [{"chunk_id": 1, "page_number": 1, "content": rent, "filename": "a"}]
    answer, usage = ai.generate_answer_with_meta(question, passages)
    assert answer == ai.build_insufficient_evidence_message(question) and usage["no_evidence"]


def test_lists_keep_their_lines() -> None:
    raw = json.dumps({"answer": "- Pay  rent\n\n\n- Keep it clean", "sources": ["S1"], "status": "answered"})
    result = validate_structured_response(raw, {"S1": "Pay rent. Keep it clean."}, response_language="en")
    assert result["answer"] == "- Pay rent\n- Keep it clean [S1]"


# --- Follow-up questions -------------------------------------------------------------------------

HISTORY = [
    {"role": "user", "content": "What is the notice period for termination?"},
    {"role": "assistant", "content": "Sixty days. [S1]"},
]


@pytest.mark.parametrize(
    "question",
    [
        "Who approves annual leave?",
        "When is salary paid?",
        "How long is probation?",
        "Does the policy also cover contractors?",
        "What documents are required for leave that exceeds ten days?",
        "Which payments above 5000 birr need approval?",
        "Can an employee carry over their leave?",
        "ደመወዝ መቼ ይከፈላል?",
        "ተጨማሪ ክፍያ ስንት ነው?",
        "በዚህ ውል ውስጥ ቅጣቱ ስንት ነው?",
    ],
)
def test_new_questions_do_not_use_the_previous_one(question: str) -> None:
    result = classify_conversation_dependency(question, HISTORY)
    assert (result["dependency"], result["retrieval_query"]) == ("independent", question)


@pytest.mark.parametrize(
    "question",
    [
        "and for managers?",
        "What about managers?",
        "How long?",
        "Who pays?",
        "Who is responsible?",
        "Is that refundable?",
        "Who must pay for it?",
        "Can they cancel?",
        "For managers?",
        "በስንት ቀን ውስጥ?",
        "እና ለሠራተኞች?",
    ],
)
def test_follow_ups_use_the_previous_question(question: str) -> None:
    result = classify_conversation_dependency(question, HISTORY)
    assert result["dependency"] == "followup"
    assert "termination" in result["retrieval_query"]


# --- Summaries -----------------------------------------------------------------------------------


def test_summary_reads_everything_and_cites_the_right_passages(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def fake_chat(_endpoint, body):
        ids = body["format"]["properties"]["sources"]["items"]["enum"]
        seen.extend(ids)
        reply = {"answer": "- A point\n- Another point", "sources": [ids[0]], "status": "answered"}
        return json.dumps(reply), {"incomplete": False}

    monkeypatch.setattr(ai, "_post_chat", fake_chat)
    monkeypatch.setattr(config, "SEARCH_MODE", "ai")
    chunks = [
        {"chunk_id": n, "page_number": n, "content": f"Clause {n}. " + "word " * 40, "filename": "a.pdf"}
        for n in range(1, 31)
    ]
    result = ai.summarize_document_staged("a.pdf", chunks)
    assert seen == [f"S{n}" for n in range(1, 31)]
    assert result["pages_covered"] == list(range(1, 31)) and not result["incomplete"]
    cited = [n for n in range(1, 31) if f"[S{n}]" in result["summary"]]
    assert len(cited) == result["sections_covered"] > 1
    assert "\n- Another point" in result["summary"]


def test_summary_admits_a_part_it_could_not_write(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ai, "_post_chat", lambda *_: ("not json", {"incomplete": False}))
    monkeypatch.setattr(config, "SEARCH_MODE", "ai")
    chunks = [{"chunk_id": 1, "page_number": 4, "content": "Rent is due monthly.", "filename": "a.pdf"}]
    result = ai.summarize_document_staged("a.pdf", chunks)
    assert result["incomplete"] and result["pages_covered"] == []
    assert "[S1]" in result["summary"] and "Rent is due monthly." in result["summary"]


# --- Saved chats ---------------------------------------------------------------------------------


def lease(name: str = "Lease.pdf") -> dict:
    with pymupdf.open() as doc:
        doc.new_page().insert_textbox(pymupdf.Rect(50, 50, 550, 750), "The lessor must repair the machine.")
        return {"file": (name, doc.tobytes(), "application/pdf")}


def test_reading_a_file_again_keeps_the_sources_of_old_chats(client: TestClient) -> None:
    document_id = upload_file(client, files=lease()).json()["document"]["id"]
    chat = client.post("/conversations", json={}).json()["conversation"]["id"]
    client.post("/chat/stream", json={"query": "repair machine", "use_ai": False, "conversation_id": chat})

    def source() -> dict:
        return client.get(f"/conversations/{chat}").json()["messages"][-1]["sources"][0]

    before = source()
    assert client.post(f"/documents/{document_id}/reprocess").status_code == 202
    drain_queue()
    after = source()
    assert after["chunk_id"] != before["chunk_id"] and not after["deleted"]
    assert after["content"] == before["content"]
    client.delete(f"/documents/{document_id}")
    assert source()["deleted"] and source()["content"] == ""


def test_reread_queues_only_outdated_files(client: TestClient, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    upload_file(client, files={"file": ("Contract.docx", docx((1, "Article 1 Rent"), (0, "Due monthly.")))})
    upload_file(client, files=lease())
    with get_connection() as conn:
        conn.execute("UPDATE documents SET extraction_version = 'docx-v3' WHERE file_type = 'docx';")
    monkeypatch.setattr("sys.argv", ["tarvis", "reread"])
    assert cli.main() == 0 and "Queued 1 document" in capsys.readouterr().out
    drain_queue()
    assert cli.main() == 0 and "Queued 0 document" in capsys.readouterr().out


def test_retry_replaces_the_answer(client: TestClient) -> None:
    upload_file(client, files=lease())
    chat = client.post("/conversations", json={}).json()["conversation"]["id"]
    ask = {"query": "repair machine", "use_ai": False, "conversation_id": chat}
    client.post("/chat/stream", json=ask)
    client.post("/chat/stream", json={**ask, "skip_save_user": True})
    messages = client.get(f"/conversations/{chat}").json()["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"]
