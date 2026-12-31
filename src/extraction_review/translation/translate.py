"""OpenRouter translation and the checks that run before the English PDF.

Translation stays on OpenRouter even when filing scrutiny uses Vertex.
call_structured follows LLM_PROVIDER and cannot be used here.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from typing import Any

import httpx
from pydantic import BaseModel, Field, ValidationError

from extraction_review.llm import (
    DEFAULT_BASE_URL,
    LLMError,
    LLMFatalError,
    LlmUsage,
    _extract_content,
    _headers,
    openrouter_max_attempts,
    parse_openrouter_usage,
    strict_json_schema,
)

from .glossary import apply_official_english, glossary_note
from .models import FlaggedBlock, rows_text
from .page_model import ROW_KINDS, Element, PageModel

_INDIC_DIGIT_BASES = (
    0x0660,
    0x06F0,
    0x0966,
    0x09E6,
    0x0A66,
    0x0AE6,
    0x0B66,
    0x0BE6,
    0x0C66,
    0x0CE6,
    0x0D66,
    0x1C50,
    0xABF0,
)
_DIGIT_MAP = {
    base + offset: str(offset) for base in _INDIC_DIGIT_BASES for offset in range(10)
}
_NUMBER = re.compile(r"\d{2,}")
_WESTERN_GROUP = re.compile(r"(?<!\d)\d{1,3}(?:,\d{3})+(?!\d|,)")
_INDIAN_GROUP = re.compile(r"(?<!\d)\d{1,3}(?:,\d{2})+,\d{3}(?!\d|,)")
_FENCE = re.compile(r"^```[a-zA-Z]*\n?|\n?```$")
_IMAGE_PLACEHOLDER = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MARKDOWN = re.compile(r"\*\*|__|`+")


def indic_to_western(text: str) -> str:
    return (text or "").translate(_DIGIT_MAP)


def clean_english(text: str) -> str:
    """Western digits, and no markdown image leftovers from the scan reader."""
    cleaned = _IMAGE_PLACEHOLDER.sub(" ", text or "")
    cleaned = _MARKDOWN.sub("", cleaned)
    cleaned = cleaned.translate(_DIGIT_MAP)
    lines = [" ".join(line.split()) for line in cleaned.splitlines()]
    return "\n".join(line for line in lines if line)


def number_tokens(text: str) -> set[str]:
    """Digit runs of length two or more, after Indic digits.

    A thousands separator (1,000 or 1,00,000) is the same number either way.
    A list such as 420, 406, 34 stays as those separate numbers.
    """
    normalized = re.sub(r"\s*,\s*", ",", (text or "").translate(_DIGIT_MAP))
    tokens = set(_NUMBER.findall(normalized))
    for pattern in (_WESTERN_GROUP, _INDIAN_GROUP):
        for match in pattern.finditer(normalized):
            glued = match.group(0).replace(",", "")
            if len(glued) >= 2:
                tokens.add(glued)
    return tokens


LEGAL_ENGLISH_PROMPT = """You translate legal and official documents of any kind and from any language into English, for filing before the Supreme Court of India and the Indian High Courts: judgments, orders, petitions, affidavits, FIRs, police and court notices, certificates, deeds, agreements, government letters, forms, registers, receipts, and foreign notarial or official papers. Write in the formal register of certified court translations in India.

Languages
- The source can be in any Indian language, in its own script or in another: Hindi, Marathi, Bengali, Tamil, Telugu, Kannada, Malayalam, Gujarati, Punjabi (Gurmukhi or Shahmukhi), Odia, Assamese, Urdu, Sanskrit, Nepali, Konkani, Maithili, Dogri, Kashmiri, Sindhi, Manipuri (Meitei Mayek, Bengali script, or Latin letters), Bodo, Santali (Ol Chiki or Devanagari), and dialects such as Bhojpuri, Awadhi, Rajasthani, or Tulu. It can also be a foreign language.
- The whole file has one source language. Read every word in that language, even when the letters look English. Romanized Meitei is Meitei. Do not leave a source-language word because it is written in Latin letters.
- First read what this document is and what it says. Then read the two neighbouring paragraphs on each side, then the complete sentence, including any words of that sentence that sit in a neighbouring element. Only after that, translate.
- Translate only the text or rows of the element itself. The sentence and neighbouring paragraphs are context for meaning. Do not copy their words, numbers, citations, or holdings into this element.
- Write readable court English that a reader can follow. Do not repeat the same English word twice in a row unless the source itself repeats it.
- A settled English is used only when it is the ordinary reading of that source word in this file. If a settled English names a different legal classification, substance, person, or act, keep the ordinary reading of the source word.
- A later page keeps the same English for a source word that the rest of the file already settles. The same source word keeps one English reading throughout this file, unless the source itself uses that word in two different senses. When the file uses the same word in two senses, translate each occurrence from its own sentence and the whole document. Do not force one English onto both senses.
- Give the ordinary meaning of the source word in the source language. Do not replace that word with a different legal classification, substance, person, or act named only by a cited section, heading, or charge. A cited provision does not rename the thing the source itself names. Do not rename a seized article to a statutory class unless the source itself uses that class word.
- Keep a span only when the source itself prints English: a party name, a case citation, or an Act title already written in English. Translate every other word.
- Read each language with its own legal vocabulary: the same word can differ in meaning between languages that share a script (Hindi and Marathi in Devanagari, Bengali and Assamese).

Fidelity
- Translate faithfully and completely, sentence by sentence and element by element, in the same order. Read the whole sentence before writing its English. Never summarise, explain, add, or drop words. Do not correct a holding, a fact, or a quotation. If the source names the wrong Act, translate the name it uses: ফৌজদাৰী কাৰ্যবিধি আইন, ১৮৬০ is the Code of Criminal Procedure, 1860, not the Indian Penal Code.
- These papers are for Indian courts. Use the established English name of an Indian State, Union Territory, and court. There is no State named Utter Pradesh: write Uttar Pradesh. The same rule applies to any other impossible State or court name.
- Do not leave a source-language word in the English. When the source places an English term beside a vernacular gloss of that term, including after its word for "or", translate the gloss into English as well.
- Translate a quotation from the words inside it, once, and stop. Use none of the official English text of a statute, Schedule, or the Constitution unless that clause is written in the source quotation. Do not add a clause the quotation does not contain, and do not print the quotation a second time.
- Do not strengthen a step. Permission to carry a case up to a stage is not an order admitting it. A place keeps its established English spelling, not a phonetic guess: চানমাৰী = Chanmari.
- Write every numeral with Western digits 0-9 with the same value. Keep dates, times, amounts, and units in the form printed (12.11.2025, 11/10/2023, 11.00 a.m., Rs. 5,000/-). A date or number spelled out in words stays in words.
- Copy identifiers exactly: case, registration, survey, account, and document numbers, emails, URLs, and codes. Transliterate the letters of an identifier written in another script letter by letter (एचएसजी/५७८/२००९ = HSG/578/2009).
- Names of persons, places, organisations, and societies are transliterated in their usual English spelling, never translated word by word, and spelled the same way every time.
- A word that is unclear stays literal; never guess a meaning. Keep [EMBLEM] and [illegible] as they are.
- Keep the <b>, <i>, and <u> tags around the matching English words, and keep each line break where the source has one.
- For a label_value or table element, return rows with the same number of rows and cells, translated cell by cell. For any other element, rows is [].

Conventions
- Use the standard English term an Indian advocate would use for each court, office, statute, and procedure, and the official English name of an Act, rule, court, ministry, or office when one exists (the Maharashtra Co-operative Societies Act, 1960; the Code of Criminal Procedure). A foreign term with no English equivalent is transliterated. A quotation is not given that official text: it is translated from the words on the page.
- Usual Indian court phrasing: "Heard Shri X, learned counsel for the petitioner", "learned A.G.A. for the State", "Hon'ble", "R/o" for resident of, "the said", "the aforesaid", "vide", "u/s", "respondent No. 4", "Sd/-" for a signature mark.
- Printed wording of certificates and forms takes the standard English wording of such instruments ("This is to certify that ...", "Given under my hand and seal ...").
- Write the title of the document, the type of a case, and the name of the issuing court or government in a heading in capital letters: SUMMONS, HABEAS CORPUS WRIT PETITION, GOVERNMENT OF MAHARASHTRA.
- Keep a label's punctuation: "Petitioner :- Kanya Devi", "Date : 12.11.2025". In a case-title line ("Case :- ..."), write 266/2021 as "No. - 266 of 2021"; everywhere else keep a number as printed.
- Honorifics: श्री = Shri, श्रीमती = Smt., कुमारी = Km., माननीय न्यायमूर्ति X = Hon'ble X, J.
- When the request has a glossary or examples for the page, use those English terms and that wording.
- When the request settles a source word for this file, use that English for the listed element ids. If the same source word has two senses, use the English given for that element. Do not copy one sense onto the other.

Examples
- प्रकरण:- बंदी प्रत्यक्षीकरण रिट याचिका संख्या- 266/2021 = Case :- HABEAS CORPUS WRIT PETITION No. - 266 of 2021
- याचिकाकर्ता के विद्वान अधिवक्ता श्री उल्झान सिंह बिंद को सुना गया। = Heard Shri Uljhan Singh Bind, learned counsel for the petitioner.
- सदर गुन्हयाचा तपास आम्ही स्वतः करीत आहोत. = we are personally investigating the said crime.

Return JSON only."""


class TermSense(BaseModel):
    """One English reading of a source word, for the elements that use that sense."""

    english: str
    ids: list[str] = Field(default_factory=list)
    cue: str = ""


class LockedTerm(BaseModel):
    """One source word whose English reading this file has settled.

    ``english`` is the file-wide reading when every occurrence has the same
    sense. ``senses`` is used when the same source word means two things in
    this PDF. Each sense lists the element ids that use that reading.
    ``cue`` is a short source phrase that settles the reading.
    """

    source: str
    english: str = ""
    cue: str = ""
    senses: list[TermSense] = Field(default_factory=list)

    def settled_senses(self) -> list[TermSense]:
        found = [
            TermSense(
                english=" ".join((sense.english or "").split()),
                ids=[item.strip() for item in sense.ids if item and item.strip()],
                cue=" ".join((sense.cue or "").split()),
            )
            for sense in self.senses
            if (sense.english or "").strip()
        ]
        if found:
            return found
        english = " ".join((self.english or "").split())
        if english:
            return [TermSense(english=english)]
        return []

    def english_for(self, element_id: str) -> str | None:
        """The settled English for this element, or None when this use is open."""
        senses = self.settled_senses()
        if not senses:
            return None
        matched = [sense.english for sense in senses if element_id in sense.ids]
        if matched:
            return matched[0]
        readings = {sense.english.casefold() for sense in senses}
        if len(readings) == 1 and all(not sense.ids for sense in senses):
            return senses[0].english
        if len(readings) == 1 and not any(sense.ids for sense in senses):
            return senses[0].english
        return None

    def covers(self, element_id: str) -> bool:
        return self.english_for(element_id) is not None


class DocumentBriefOut(BaseModel):
    """What the file is, and the source words this file has settled."""

    document: str = ""
    terms: list[LockedTerm] = Field(default_factory=list)


class TranslatedElement(BaseModel):
    id: str
    english: str
    rows: list[list[str]]


class TranslatedPage(BaseModel):
    elements: list[TranslatedElement]


_SENTENCE_RUNNING = frozenset({"paragraph", "quote", "list_item"})
_SENTENCE_CLOSED = re.compile(r'[.?!।]["\'”’)\]]*\s*$')
_DOCUMENT_SOURCE_CHARS = 24000
_PARAGRAPH_NEIGHBOURS = 2


def _plain_source(element: Element) -> str:
    return " ".join(_TAG.sub(" ", element.source_text()).split())


def _sentence_closed(text: str) -> bool:
    return bool(_SENTENCE_CLOSED.search(text or ""))


def reading_elements(pages: list[PageModel]) -> list[Element]:
    return [
        element
        for page in pages
        for element in page.elements
        if element.kind != "rule" and element.id
    ]


def sentence_windows(pages: list[PageModel]) -> dict[str, dict[str, str]]:
    """The complete sentence around each element, plus the sentences beside it."""
    elements = reading_elements(pages)
    windows: dict[str, dict[str, str]] = {}
    for index, element in enumerate(elements):
        start = index
        end = index
        if element.kind in _SENTENCE_RUNNING:
            while (
                start > 0
                and elements[start - 1].kind in _SENTENCE_RUNNING
                and not _sentence_closed(_plain_source(elements[start - 1]))
            ):
                start -= 1
            while (
                end + 1 < len(elements)
                and elements[end].kind in _SENTENCE_RUNNING
                and not _sentence_closed(_plain_source(elements[end]))
            ):
                end += 1
        sentence = " ".join(_plain_source(elements[pos]) for pos in range(start, end + 1))
        before = _plain_source(elements[start - 1]) if start else ""
        after = _plain_source(elements[end + 1]) if end + 1 < len(elements) else ""
        para_start = max(0, index - _PARAGRAPH_NEIGHBOURS)
        para_end = min(len(elements), index + 1 + _PARAGRAPH_NEIGHBOURS)
        windows[element.id] = {
            "sentence": sentence,
            "before": before,
            "after": after,
            "paragraph_before": " ".join(
                _plain_source(elements[pos]) for pos in range(para_start, index)
            ),
            "paragraph": sentence,
            "paragraph_after": " ".join(
                _plain_source(elements[pos]) for pos in range(index + 1, para_end)
            ),
        }
    return windows


def document_source_text(pages: list[PageModel]) -> str:
    """The source of the whole file, so the translator knows what it is."""
    lines = [
        _plain_source(element)
        for element in reading_elements(pages)
        if _plain_source(element)
    ]
    text = "\n".join(lines)
    if len(text) <= _DOCUMENT_SOURCE_CHARS:
        return text
    headings = [
        _plain_source(element)
        for element in reading_elements(pages)
        if element.kind == "heading" and _plain_source(element)
    ]
    head = text[: _DOCUMENT_SOURCE_CHARS // 2]
    tail = text[-(_DOCUMENT_SOURCE_CHARS // 2) :]
    parts = headings + [head, tail]
    return "\n".join(part for part in parts if part)


def element_payload(
    elements: list[Element],
    windows: dict[str, dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for element in elements:
        item: dict[str, Any] = {"id": element.id, "kind": element.kind}
        window = (windows or {}).get(element.id) or {}
        if window.get("sentence"):
            item["sentence"] = window["sentence"]
        if window.get("before"):
            item["before"] = window["before"]
        if window.get("after"):
            item["after"] = window["after"]
        if window.get("paragraph_before"):
            item["paragraph_before"] = window["paragraph_before"]
        if window.get("paragraph"):
            item["paragraph"] = window["paragraph"]
        if window.get("paragraph_after"):
            item["paragraph_after"] = window["paragraph_after"]
        if element.kind in ROW_KINDS:
            item["rows"] = element.rows or []
        else:
            item["text"] = element.text
        payload.append(item)
    return payload


# Romanized Meitei function words. They are Latin letters, and they are not English.
_MEITEI_MARKERS = (
    "amasung",
    "waakatliba",
    "waayel",
    "haaina",
    "makhaada",
    "oirammi",
    "ngamde",
    "leite",
    "madudi",
    "asumna",
)
_SCRIPT_RANGES = (
    ("devanagari", 0x0900, 0x097F),
    ("bengali", 0x0980, 0x09FF),
    ("gurmukhi", 0x0A00, 0x0A7F),
    ("gujarati", 0x0A80, 0x0AFF),
    ("odia", 0x0B00, 0x0B7F),
    ("tamil", 0x0B80, 0x0BFF),
    ("telugu", 0x0C00, 0x0C7F),
    ("kannada", 0x0C80, 0x0CFF),
    ("malayalam", 0x0D00, 0x0D7F),
    ("meetei", 0xABC0, 0xABFF),
    ("ol_chiki", 0x1C50, 0x1C7F),
    ("arabic", 0x0600, 0x06FF),
    ("georgian", 0x10A0, 0x10FF),
)
_LANGUAGE_NAMES = {
    "hi": "Hindi",
    "hindi": "Hindi",
    "mr": "Marathi",
    "marathi": "Marathi",
    "bn": "Bengali",
    "bengali": "Bengali",
    "as": "Assamese",
    "asm": "Assamese",
    "assamese": "Assamese",
    "pa": "Punjabi",
    "punjabi": "Punjabi",
    "gu": "Gujarati",
    "gujarati": "Gujarati",
    "or": "Odia",
    "odia": "Odia",
    "ta": "Tamil",
    "tamil": "Tamil",
    "te": "Telugu",
    "telugu": "Telugu",
    "kn": "Kannada",
    "kannada": "Kannada",
    "ml": "Malayalam",
    "malayalam": "Malayalam",
    "ur": "Urdu",
    "urdu": "Urdu",
    "mni": "Meitei",
    "meitei": "Meitei",
    "manipuri": "Meitei",
    "ne": "Nepali",
    "nepali": "Nepali",
    "sa": "Sanskrit",
    "sanskrit": "Sanskrit",
    "ka": "Georgian",
    "georgian": "Georgian",
    "devanagari": "Hindi",
    "gurmukhi": "Punjabi",
    "meetei": "Meitei",
    "ol_chiki": "Santali",
    "arabic": "Urdu",
}


_MARATHI_MARKERS = (
    "आहे",
    "आणि",
    "नाही",
    "केले",
    "नोंदणी",
    "अर्जदार",
    "कलम",
    "जिल्हा",
    "तालुका",
    "यांचे",
    "यांची",
    "करण्यात",
    "म्हणून",
)
_HINDI_MARKERS = (
    "है",
    "हैं",
    "और",
    "नहीं",
    "किया",
    "याचिकाकर्ता",
    "प्रत्यर्थी",
    "धारा",
    "के लिए",
)


def document_language(texts: list[str]) -> str | None:
    """The one language of the whole file, from the script on the page."""
    joined = " ".join(texts)
    counts: dict[str, int] = {}
    for char in joined:
        code = ord(char)
        for name, start, end in _SCRIPT_RANGES:
            if start <= code <= end:
                counts[name] = counts.get(name, 0) + 1
                break
    if counts:
        script = max(counts, key=counts.get)
        if counts[script] >= 8:
            if script == "devanagari":
                marathi = sum(joined.count(marker) for marker in _MARATHI_MARKERS)
                hindi = sum(joined.count(marker) for marker in _HINDI_MARKERS)
                if marathi >= 3 and marathi > hindi:
                    return "Marathi"
            return _LANGUAGE_NAMES.get(script)
    lowered = joined.casefold()
    hits = sum(1 for marker in _MEITEI_MARKERS if marker in lowered)
    if hits >= 3:
        return "Meitei"
    return None


def locked_term_note(terms: list[LockedTerm] | None) -> str:
    """The settled source words for this file, or "" when none are locked."""
    lines: list[str] = []
    for term in terms or []:
        source = term.source.strip()
        if not source:
            continue
        senses = term.settled_senses()
        if not senses:
            continue
        if len({sense.english.casefold() for sense in senses}) == 1 and all(
            not sense.ids for sense in senses
        ):
            lines.append(f"- {source} = {senses[0].english}")
            continue
        for sense in senses:
            where = ", ".join(sense.ids) if sense.ids else "every occurrence of this sense"
            cue = f" ({sense.cue})" if sense.cue else ""
            lines.append(f"- {source} in {where} = {sense.english}{cue}")
    if not lines:
        return ""
    return (
        "This file has settled these source words. Use the English for the "
        "listed element ids. If the same source word has two senses, keep both:\n"
        + "\n".join(lines)
    )


def document_context_note(context: str | None) -> str:
    text = (context or "").strip()
    if not text:
        return ""
    return (
        "What this document is and what it says. Read this first. "
        "Do not add a fact that the element itself does not contain. "
        "If this note names a thing differently from the source word, "
        "keep the ordinary meaning of the source word:\n"
        + text
    )


def page_user_prompt(
    elements: list[Element],
    *,
    feedback: dict[str, str] | None = None,
    source_language: str | None = None,
    organization_id: str | None = None,
    document_context: str | None = None,
    locked_terms: list[LockedTerm] | None = None,
    windows: dict[str, dict[str, str]] | None = None,
) -> str:
    note = ""
    if feedback:
        note = (
            "Your last answer for these ids failed a check. Fix it:\n"
            + "\n".join(
                f"- {element_id}: {reason}" for element_id, reason in feedback.items()
            )
            + "\n"
        )
    language = ""
    if source_language:
        language = (
            f"The source language of this whole file is {source_language}. "
            "Read every word as that language, including words written in Latin letters. "
            "Do not treat a word as English merely because it uses English letters. "
            "Translate every word of that language. Keep only text that the source "
            "itself prints in English, such as a party name, a case citation, or an "
            "Act title already written in English.\n"
        )
    glossary = glossary_note(
        [element.source_text() for element in elements],
        language=source_language,
        organization_id=organization_id,
    )
    settled = locked_term_note(locked_terms)
    facts = document_context_note(document_context)
    return (
        "Read what this document is and what it says, then read the neighbouring "
        "paragraphs, then read each complete sentence, then translate every "
        "element into English. Return the same ids.\n"
        + language
        + (facts + "\n" if facts else "")
        + (settled + "\n" if settled else "")
        + (glossary + "\n" if glossary else "")
        + note
        + json.dumps(
            {"elements": element_payload(elements, windows)}, ensure_ascii=False
        )
    )


def apply_page_translation(elements: list[Element], out: TranslatedPage) -> None:
    by_id = {item.id: item for item in out.elements}
    for element in elements:
        item = by_id.get(element.id)
        if item is None:
            element.english = None
            element.english_rows = None
            continue
        if element.kind in ROW_KINDS:
            element.english_rows = [
                [clean_english(cell) for cell in row] for row in item.rows
            ] or None
            element.english = (
                rows_text(element.english_rows) if element.english_rows else None
            )
        else:
            element.english = clean_english(item.english) or None


_LATIN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9@._:/\-]*[A-Za-z0-9]")
_TAG = re.compile(r"<[^>]*>")
_IMAGE_FILES = (".jpeg", ".jpg", ".png")


def _plain(text: str) -> str:
    return _TAG.sub("", text or "")


def latin_identifiers(text: str) -> set[str]:
    """Emails, URLs, and letter-digit ids that must survive translation."""
    found: set[str] = set()
    for token in _LATIN_ID.findall(_plain(text)):
        lowered = token.lower()
        if len(token) < 5 or lowered.endswith(_IMAGE_FILES):
            continue
        web = "@" in token or lowered.startswith(("www.", "http"))
        mixed = any(char.isdigit() for char in token) and any(
            char.isalpha() for char in token
        )
        if web or mixed:
            found.add(lowered)
    return found


def _element_english(element: Element) -> str:
    if element.kind in ROW_KINDS and element.english_rows:
        return rows_text(element.english_rows)
    return element.english or ""


def locked_term_problem(
    element: Element, locked_terms: list[LockedTerm] | None
) -> str | None:
    """Why this element missed a source word this file has settled."""
    source = _plain(element.source_text()).casefold()
    english = _plain(_element_english(element)).casefold()
    missing = []
    for term in locked_terms or []:
        word = term.source.strip()
        settled = term.english_for(element.id)
        if not word or not settled:
            continue
        if word.casefold() not in source:
            continue
        if settled.casefold() not in english:
            missing.append(f"{word} = {settled}")
    if not missing:
        return None
    return "use the settled English for this file: " + ", ".join(missing[:6])


_REPEATED_ENGLISH = re.compile(r"\b([A-Za-z]{3,})\b(?:\s*[,;:]?\s+)\1\b", re.I)


def _added_neighbouring_text(source: str, english: str) -> bool:
    """True when the English is far longer than this element's own source."""
    source_len = len(" ".join((source or "").split()))
    english_len = len(" ".join((english or "").split()))
    if source_len < 8 or english_len < 80:
        return False
    return english_len > max(80, source_len * 4) and english_len - source_len > 80


def _repeated_english_word(source: str, english: str) -> str | None:
    """A doubled English word that the source itself does not repeat."""
    source_fold = (source or "").casefold()
    for match in _REPEATED_ENGLISH.finditer(english or ""):
        word = match.group(1)
        doubled = f"{word} {word}".casefold()
        if doubled in source_fold or f"{word}, {word}".casefold() in source_fold:
            continue
        return word
    return None


def review_element(
    element: Element, *, source_language: str | None = None
) -> str | None:
    """Why this element must not ship as translated, or None."""
    source_text = _plain(element.source_text())
    if element.kind in ROW_KINDS:
        source_rows = element.rows or []
        english_rows = element.english_rows or []
        if len(source_rows) != len(english_rows) or any(
            len(source_row) != len(english_row)
            for source_row, english_row in zip(source_rows, english_rows, strict=False)
        ):
            return "rows or cells changed; return the same number of rows and cells"
        english_text = rows_text(english_rows)
    else:
        english_text = element.english or ""
        if element.kind != "rule" and not english_text.strip():
            return "missing English"
    english_plain = _plain(english_text)
    extra = number_tokens(english_plain) - number_tokens(source_text)
    if extra:
        return "numbers not in the source: " + ", ".join(sorted(extra)[:6])
    english_squashed = re.sub(r"\s+", "", english_plain).lower()
    lost = [
        token
        for token in latin_identifiers(source_text)
        if token.rstrip(".") not in english_squashed
    ]
    if lost:
        return "identifiers changed; copy exactly: " + ", ".join(sorted(lost)[:6])
    repeated = _repeated_english_word(source_text, english_plain)
    if repeated:
        return "repeated English word; write it once: " + repeated
    if _added_neighbouring_text(source_text, english_plain):
        return "English added text that is not in this element; translate only this element"
    if (source_language or "").casefold() in {"meitei", "manipuri", "mni"}:
        source_fold = source_text.casefold()
        english_fold = english_plain.casefold()
        left = [
            marker
            for marker in _MEITEI_MARKERS
            if marker in source_fold and marker in english_fold
        ]
        if left:
            return (
                "Meitei words left untranslated; read them as Meitei: "
                + ", ".join(left[:6])
            )
    return None


# Several pages share one translation call. The check and the single retry
# stay per element, so a missed identifier is still sent back on its own.
_TRANSLATE_BATCH_CHARS = 7000
# Copying ASCII text through skipped translation of Meitei written in Latin
# letters. Leave this off. The check stays so it can be turned on after a
# run that keeps the English.
_PASS_THROUGH_ENGLISH = False


def translation_batches(pages: list[PageModel]) -> list[list[Element]]:
    """Group whole pages until the next page would pass the character budget."""
    batches: list[list[Element]] = []
    current: list[Element] = []
    size = 0
    for page in pages:
        elements = [element for element in page.elements if element.kind != "rule"]
        page_size = sum(len(element.source_text()) for element in elements)
        if current and size + page_size > _TRANSLATE_BATCH_CHARS:
            batches.append(current)
            current = []
            size = 0
        current.extend(elements)
        size += page_size
    if current:
        batches.append(current)
    return batches


def element_is_already_english(element: Element) -> bool:
    """True when every letter is plain English. Any other script is translated."""
    if not _PASS_THROUGH_ENGLISH:
        return False
    text = _plain(element.source_text())
    if not any(char.isalpha() for char in text):
        return False
    return all(ord(char) < 128 or not char.isalpha() for char in text)


def _copy_source_as_english(element: Element) -> None:
    if element.kind in ROW_KINDS:
        element.english_rows = [
            [clean_english(cell) for cell in row] for row in (element.rows or [])
        ] or None
        element.english = (
            rows_text(element.english_rows) if element.english_rows else None
        )
        return
    element.english = clean_english(element.text) or None


async def translate_elements(
    elements: list[Element],
    *,
    model: str,
    page_of: dict[str, int],
    source_language: str | None = None,
    organization_id: str | None = None,
    document_context: str | None = None,
    locked_terms: list[LockedTerm] | None = None,
    windows: dict[str, dict[str, str]] | None = None,
    client: httpx.AsyncClient | None = None,
) -> tuple[list[FlaggedBlock], LlmUsage]:
    """Translate these elements, check each one, and retry the failures once."""
    usage = LlmUsage(model=model)
    pending: list[Element] = []
    for element in elements:
        if element_is_already_english(element):
            _copy_source_as_english(element)
        else:
            pending.append(element)
    if not pending:
        return [], usage
    feedback: dict[str, str] = {}
    accepted: dict[str, tuple[str | None, list[list[str]] | None]] = {}
    for _attempt in range(2):
        if not pending:
            break
        out, call_usage, _payload = await call_openrouter_structured(
            model=model,
            system_prompt=LEGAL_ENGLISH_PROMPT,
            user_content=page_user_prompt(
                pending,
                feedback=feedback,
                source_language=source_language,
                organization_id=organization_id,
                document_context=document_context,
                locked_terms=locked_terms,
                windows=windows,
            ),
            response_model=TranslatedPage,
            client=client,
            max_tokens=16000,
        )
        usage = usage.plus(call_usage)
        apply_page_translation(pending, out)  # type: ignore[arg-type]
        feedback = {}
        for element in pending:
            reason = review_element(element, source_language=source_language)
            if not reason:
                accepted[element.id] = (element.english, element.english_rows)
                reason = locked_term_problem(element, locked_terms)
            if reason:
                feedback[element.id] = reason
        pending = [element for element in pending if element.id in feedback]
    flagged: list[FlaggedBlock] = []
    for element in pending:
        reason = review_element(element, source_language=source_language)
        if element.id in accepted:
            element.english, element.english_rows = accepted[element.id]
        elif reason and (
            "numbers not in the source" in reason
            or "identifiers changed" in reason
            or "added text" in reason
            or "missing English" in reason
        ):
            element.english = None
            element.english_rows = None
        if not reason:
            # A settled word that still missed its English is kept. Omitting
            # the element would drop a whole paragraph from the court copy.
            continue
        flagged.append(
            FlaggedBlock(
                id=element.id,
                page=page_of.get(element.id, 0),
                type=element.kind,
                reason=reason,
                source=_plain(element.source_text()),
                english=element.english,
            )
        )
        if not (element.english or element.english_rows):
            element.english = None
            element.english_rows = None
    return flagged, usage


async def translate_page(
    page: PageModel,
    *,
    model: str,
    client: httpx.AsyncClient | None = None,
) -> tuple[list[FlaggedBlock], LlmUsage]:
    """Translate one page, check it, and retry the failed elements once."""
    elements = [element for element in page.elements if element.kind != "rule"]
    return await translate_elements(
        elements,
        model=model,
        page_of={element.id: page.page for element in elements},
        document_context=document_source_text([page]),
        windows=sentence_windows([page]),
        client=client,
    )


_DOCUMENT_BRIEF_PROMPT = """You read a complete legal document in its source language before it is translated.

Return JSON only:
- document: what this file is and what it says. Name the kind of paper, the parties, and the outcome or request. Use only facts written in the source. Keep it short. Do not translate the whole file. Name every article, person, and act by the ordinary meaning of the source word. Do not rename a seized article to the statutory class of the charged section.
- terms: source words or expressions whose English reading is settled by the document. Each item has source, copied from the source, english, the ordinary English reading when every occurrence has the same sense, and cue, a short phrase copied from the source sentence that settles that reading. Also return senses: each sense has english, ids of the elements that use that sense, and a short cue from the source. Use an empty senses list when every occurrence has the same reading.

Lock any source word or expression whose reading the whole file settles: a person, role, article, substance, action, quantity, place, document, right, or other legally material term. If two places name the same thing with the same source word, return one English reading for that word. Do not lock an ordinary word that each sentence already makes clear.

If the same source word means two different things in this PDF, do not force one English. Return both senses, and put each element id under the sense that sentence uses.

Do not lock a word that the whole file still leaves open. Give the ordinary meaning of the source word in the source language. Do not replace a source word with a different legal classification, substance, person, or act named only by a cited section, heading, or charge. A cited provision does not rename the thing the source itself names. Do not rename a seized article to a statutory class unless the source itself uses that class word. The cue must come from the source sentence, not from a section number, charge, or Act title.

If no word is settled, return an empty terms list. Do not invent a term. Do not favour one kind of word over another."""


def _source_payload(pages: list[PageModel]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for page in pages:
        for element in page.elements:
            if element.kind == "rule":
                continue
            item: dict[str, Any] = {
                "id": element.id,
                "page": page.page,
                "kind": element.kind,
            }
            if element.kind in ROW_KINDS:
                item["rows"] = element.rows or []
            else:
                item["text"] = element.text
            items.append(item)
    return items


async def read_document_brief(
    pages: list[PageModel],
    *,
    model: str,
    source_language: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> tuple[str, list[LockedTerm], LlmUsage]:
    """One whole-file call: what the document is, and the words it has settled."""
    usage = LlmUsage(model=model)
    payload = _source_payload(pages)
    if not payload:
        return "", [], usage
    language = (
        f"The source language of this whole file is {source_language}. "
        "Read every source word in that language.\n"
        if source_language
        else ""
    )
    try:
        out, call_usage, _payload = await call_openrouter_structured(
            model=model,
            system_prompt=_DOCUMENT_BRIEF_PROMPT,
            user_content=(
                language
                + "Read the complete file. Return what this document is and "
                "what it says, and every source word whose English reading "
                "this whole document settles.\n"
                + json.dumps({"elements": payload}, ensure_ascii=False)
            ),
            response_model=DocumentBriefOut,
            client=client,
            max_tokens=4000,
        )
    except LLMFatalError:
        raise
    except LLMError:
        return "", [], usage
    usage = usage.plus(call_usage)
    document = " ".join((out.document or "").split())  # type: ignore[attr-defined]
    terms = keep_locked_terms(
        list(out.terms), pages, source_language  # type: ignore[attr-defined]
    )
    return document, terms, usage


def _element_ids(pages: list[PageModel]) -> set[str]:
    return {
        element.id
        for page in pages
        for element in page.elements
        if element.id
    }


def _merge_locked_terms(terms: list[LockedTerm]) -> list[LockedTerm]:
    """Join two rows for the same source word into one term with its senses."""
    merged: dict[str, LockedTerm] = {}
    order: list[str] = []
    for term in terms:
        word = " ".join((term.source or "").split())
        key = word.casefold()
        if not word:
            continue
        incoming = term.settled_senses()
        if key not in merged:
            merged[key] = LockedTerm(
                source=word,
                english=" ".join((term.english or "").split()),
                cue=" ".join((term.cue or "").split()),
                senses=incoming,
            )
            order.append(key)
            continue
        current = merged[key]
        senses = current.settled_senses()
        seen = {
            (sense.english.casefold(), tuple(sense.ids))
            for sense in senses
        }
        for sense in incoming:
            marker = (sense.english.casefold(), tuple(sense.ids))
            if marker not in seen:
                senses.append(sense)
                seen.add(marker)
        english = current.english
        readings = {sense.english.casefold() for sense in senses}
        if len(readings) > 1:
            english = ""
        elif senses:
            english = senses[0].english
        merged[key] = LockedTerm(
            source=word,
            english=english,
            cue=current.cue or " ".join((term.cue or "").split()),
            senses=senses,
        )
    return [merged[key] for key in order]


_PROVISION_CUE = re.compile(
    r"^(?:under\s+)?(?:"
    r"u/ss?\.?"
    r"|ss?\."
    r"|sections?"
    r"|articles?"
    r"|arts?\."
    r"|charges?"
    r")\s*[\d,./\s-]*$",
    re.I,
)


def _provision_only_cue(cue: str) -> bool:
    text = " ".join((cue or "").split())
    return bool(text) and bool(_PROVISION_CUE.match(text))


def keep_locked_terms(
    terms: list[LockedTerm],
    pages: list[PageModel],
    source_language: str | None = None,
) -> list[LockedTerm]:
    """Keep a settled word only when that source wording is in the file."""
    del source_language
    source = " ".join(
        element.source_text()
        for page in pages
        for element in page.elements
        if element.kind != "rule"
    )
    folded = source.casefold()
    known_ids = _element_ids(pages)
    kept: list[LockedTerm] = []
    seen: set[str] = set()
    for term in _merge_locked_terms(terms):
        word = " ".join((term.source or "").split())
        key = word.casefold()
        if not word or key in seen or key not in folded:
            continue
        cue = " ".join((term.cue or "").split())
        if _provision_only_cue(cue):
            continue
        senses: list[TermSense] = []
        for sense in term.settled_senses():
            english = " ".join((sense.english or "").split())
            if not english or not any(char.isalpha() for char in english):
                continue
            sense_cue = " ".join((sense.cue or cue).split())
            if _provision_only_cue(sense_cue):
                continue
            ids = [item for item in sense.ids if item in known_ids]
            senses.append(TermSense(english=english, ids=ids, cue=sense_cue))
        if not senses:
            continue
        readings = {sense.english.casefold() for sense in senses}
        english = senses[0].english if len(readings) == 1 else ""
        if len(readings) == 1 and not any(sense.ids for sense in senses):
            senses = []
        seen.add(key)
        kept.append(LockedTerm(source=word, english=english, cue=cue, senses=senses))
    return kept


async def translate_pages(
    pages: list[PageModel],
    *,
    model: str,
    source_language: str | None = None,
    organization_id: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> tuple[list[PageModel], list[FlaggedBlock], dict[str, Any], list[LockedTerm]]:
    gate = asyncio.Semaphore(4)
    page_of = {element.id: page.page for page in pages for element in page.elements}
    language = source_language or document_language(
        [element.source_text() for page in pages for element in page.elements]
    )
    document, locked_terms, brief_usage = await read_document_brief(
        pages, model=model, source_language=language, client=client
    )
    locked_terms = keep_locked_terms(locked_terms, pages, language)
    windows = sentence_windows(pages)

    async def one(elements: list[Element]) -> tuple[list[FlaggedBlock], LlmUsage]:
        async with gate:
            return await translate_elements(
                elements,
                model=model,
                page_of=page_of,
                source_language=language,
                organization_id=organization_id,
                document_context=document,
                windows=windows,
                client=client,
            )

    results = await asyncio.gather(
        *(one(elements) for elements in translation_batches(pages))
    )
    usage = LlmUsage(model=model)
    usage = usage.plus(brief_usage)
    flagged: list[FlaggedBlock] = []
    for page_flags, page_usage in results:
        usage = usage.plus(page_usage)
        flagged.extend(page_flags)
    usage = usage.plus(
        await verify_translation(
            pages,
            model=model,
            source_language=language,
            document_context=document,
            client=client,
        )
    )
    apply_indian_name_fixes(pages)
    apply_official_english(pages, language, organization_id)
    return pages, flagged, _usage_payload(usage), locked_terms


# Misspellings that cannot be an Indian State or Union Territory.
_STATE_FIXES = (
    (re.compile(r"\bUtter Pradesh\b", re.IGNORECASE), "Uttar Pradesh"),
    (re.compile(r"\bMaharastra\b", re.IGNORECASE), "Maharashtra"),
    (re.compile(r"\bChattisgarh\b", re.IGNORECASE), "Chhattisgarh"),
    (re.compile(r"\bPondicherry\b", re.IGNORECASE), "Puducherry"),
)

_VERIFY_PROMPT = """You verify an English translation for filing in an Indian court. The papers are for the Supreme Court of India and the Indian High Courts. You see the source and the English.

First read what this document is and what it says. Then read the two neighbouring paragraphs on each side and each complete sentence. Check every element against its source. Correct the English where it does not match the source: a missed or added word, a reversed or unclear meaning, a sentence a court reader cannot follow, a repeated English word, a source-language word left untranslated, a quotation that does not follow the source words, or an impossible Indian State or court name. If the English is unclear, rewrite that element so the source meaning is readable, without adding a fact. There is no State named Utter Pradesh. Write Uttar Pradesh.

Read the whole file. The same source word keeps the same English throughout, unless the source itself uses that word in two different senses. If two elements translate the same source word with two legally different English words, and the source uses that word in one sense, correct every such element to the one reading the whole document supports. If the source itself uses that word in two senses, keep both English readings, each on the element that uses that sense. A cited provision does not rename the thing the source itself names. Give the ordinary meaning of the source word in the source language. Do not replace that word with a different legal classification named only by a cited section, heading, or charge. Do not rename a seized article to a statutory class unless the source itself uses that class word.

Translate only the source of the element itself. Neighbouring paragraphs are context for meaning. Do not copy their words, numbers, or citations into this element.

Do not rewrite an element that already matches the source. Do not replace the translation with any official English judgment. Do not add a fact the source does not contain. Keep every number, date, and identifier. Return the same ids. Return JSON only."""


def correct_indian_names(text: str) -> str:
    """Fix a State name that cannot exist. Leave every other word."""
    fixed = text
    for pattern, replacement in _STATE_FIXES:
        fixed = pattern.sub(
            lambda match, name=replacement: name.upper()
            if match.group(0).isupper()
            else name,
            fixed,
        )
    return fixed


def apply_indian_name_fixes(pages: list[PageModel]) -> None:
    for page in pages:
        for element in page.elements:
            if element.english:
                element.english = correct_indian_names(element.english)
            if element.english_rows:
                element.english_rows = [
                    [correct_indian_names(cell) for cell in row]
                    for row in element.english_rows
                ]


async def verify_translation(
    pages: list[PageModel],
    *,
    model: str,
    source_language: str | None = None,
    document_context: str | None = None,
    locked_terms: list[LockedTerm] | None = None,
    client: httpx.AsyncClient | None = None,
) -> LlmUsage:
    """One last call: check the English against the source, and correct only a mismatch."""
    elements = [
        element
        for page in pages
        for element in page.elements
        if element.kind != "rule" and (element.english or element.english_rows)
    ]
    usage = LlmUsage(model=model)
    if not elements:
        return usage
    windows = sentence_windows(pages)
    payload = []
    for element in elements:
        item: dict[str, Any] = {"id": element.id, "kind": element.kind}
        window = windows.get(element.id) or {}
        if window.get("sentence"):
            item["sentence"] = window["sentence"]
        if window.get("paragraph_before"):
            item["paragraph_before"] = window["paragraph_before"]
        if window.get("paragraph"):
            item["paragraph"] = window["paragraph"]
        if window.get("paragraph_after"):
            item["paragraph_after"] = window["paragraph_after"]
        if element.kind in ROW_KINDS:
            item["source_rows"] = element.rows or []
            item["english_rows"] = element.english_rows or []
        else:
            item["source"] = element.text
            item["english"] = element.english or ""
        payload.append(item)
    language = (
        f"The source language of this whole file is {source_language}. "
        "Read every source word in that language.\n"
        if source_language
        else ""
    )
    settled = locked_term_note(locked_terms)
    facts = document_context_note(document_context)
    try:
        out, call_usage, _payload = await call_openrouter_structured(
            model=model,
            system_prompt=_VERIFY_PROMPT,
            user_content=(
                language
                + (facts + "\n" if facts else "")
                + (settled + "\n" if settled else "")
                + "Read the whole document, the neighbouring paragraphs, and "
                "each complete sentence. Verify each English element against "
                "its source. Keep one English reading for the same source word. "
                "Return the same ids, with the verified English.\n"
                + json.dumps({"elements": payload}, ensure_ascii=False)
            ),
            response_model=TranslatedPage,
            client=client,
            max_tokens=16000,
        )
    except LLMFatalError:
        raise
    except LLMError:
        return usage
    usage = usage.plus(call_usage)
    by_id = {item.id: item for item in out.elements}  # type: ignore[attr-defined]
    for element in elements:
        item = by_id.get(element.id)
        if item is None:
            continue
        if element.kind in ROW_KINDS:
            rows = [[clean_english(cell) for cell in row] for row in item.rows]
            source_rows = element.rows or []
            if len(rows) != len(source_rows) or any(
                len(row) != len(source_row)
                for row, source_row in zip(rows, source_rows, strict=False)
            ):
                continue
            if number_tokens(element.source_text()) != number_tokens(rows_text(rows)):
                continue
            element.english_rows = rows or None
            element.english = rows_text(rows) if rows else element.english
            continue
        english = clean_english(item.english)
        if not english:
            continue
        if number_tokens(element.source_text()) - number_tokens(english):
            continue
        if number_tokens(english) - number_tokens(element.source_text()):
            continue
        if _added_neighbouring_text(_plain(element.source_text()), english):
            continue
        element.english = english
    return usage


def _usage_payload(usage: LlmUsage, *, reader_pages: int = 0) -> dict[str, Any]:
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "cost_usd": usage.cost_usd,
        "calls": usage.calls,
        "model": usage.model,
        "reader_pages": reader_pages,
    }


def load_json_content(content: str) -> Any:
    text = _FENCE.sub("", (content or "").strip()).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise


class OpenRouterStatusError(LLMError):
    def __init__(self, message: str, *, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


async def post_openrouter(
    body: dict[str, Any],
    *,
    client: httpx.AsyncClient | None = None,
    timeout: float = 180,
) -> tuple[dict[str, Any], LlmUsage]:
    """POST /chat/completions on OpenRouter. Ignores LLM_PROVIDER."""
    base_url = os.getenv("OPENROUTER_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=timeout)
    last_error: Exception | None = None
    try:
        for attempt in range(1, openrouter_max_attempts() + 1):
            response = await http.post(
                f"{base_url}/chat/completions",
                headers=_headers(),
                json=body,
            )
            status_code = response.status_code
            if status_code in {408, 409, 429} or status_code >= 500:
                last_error = OpenRouterStatusError(
                    f"OpenRouter {status_code}",
                    status_code=status_code,
                )
                if attempt < openrouter_max_attempts():
                    await asyncio.sleep(min(2.0 * attempt, 10.0))
                    continue
                raise last_error
            if status_code in {401, 402, 403}:
                raise LLMFatalError(f"OpenRouter {status_code}")
            if status_code >= 400:
                raise OpenRouterStatusError(
                    f"OpenRouter {status_code}",
                    status_code=status_code,
                )
            payload = response.json()
            if not isinstance(payload, dict):
                raise LLMError("OpenRouter returned a non-object body")
            usage = parse_openrouter_usage(payload, model=str(body.get("model") or ""))
            return payload, usage
        raise LLMError("OpenRouter request failed") from last_error
    finally:
        if owns_client:
            await http.aclose()


def _reasoning_effort(model: str) -> str:
    # Gemini endpoints refuse a request with reasoning off. Other reasoning
    # models spend the whole budget thinking and return an empty message.
    return "low" if model.startswith("google/gemini") else "none"


async def call_openrouter_structured(
    *,
    model: str,
    system_prompt: str,
    user_content: str | list[dict[str, Any]],
    response_model: type[BaseModel],
    plugins: list[dict[str, Any]] | None = None,
    client: httpx.AsyncClient | None = None,
    max_tokens: int = 8000,
) -> tuple[BaseModel, LlmUsage, dict[str, Any]]:
    schema = strict_json_schema(response_model)
    use_schema = True
    usage = LlmUsage(model=model)
    last_error: Exception | None = None
    for _attempt in range(1, openrouter_max_attempts() + 1):
        body: dict[str, Any] = {
            "model": model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "reasoning": {"effort": _reasoning_effort(model)},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "response_format": (
                {
                    "type": "json_schema",
                    "json_schema": {
                        "name": response_model.__name__,
                        "strict": True,
                        "schema": schema,
                    },
                }
                if use_schema
                else {"type": "json_object"}
            ),
        }
        if plugins:
            body["plugins"] = plugins
        try:
            payload, call_usage = await post_openrouter(body, client=client)
        except OpenRouterStatusError as exc:
            last_error = exc
            if exc.status_code == 400 and use_schema:
                use_schema = False
                continue
            raise
        usage = usage.plus(call_usage)
        try:
            parsed = response_model.model_validate(
                load_json_content(_extract_content(payload))
            )
        except (ValidationError, json.JSONDecodeError, LLMError) as exc:
            last_error = exc
            continue
        return parsed, usage, payload
    raise LLMError("OpenRouter did not return the requested JSON") from last_error
