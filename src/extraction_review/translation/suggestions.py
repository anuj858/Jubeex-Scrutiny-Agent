"""Legally material translation ambiguities after translation.

One model call looks at the source and the English. Code then drops a
suggestion when the source reading is already clear, when the alternatives
are not legally different, or when the current English word is not in that
element. The English PDF is not changed.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field, ValidationError

from extraction_review.llm import LLMError, LLMFatalError, LlmUsage

from .models import rows_text
from .page_model import ROW_KINDS, Element, PageModel
from .translate import (
    LockedTerm,
    call_openrouter_structured,
    indic_to_western,
    locked_term_note,
)

logger = logging.getLogger(__name__)

SuggestionReason = Literal[
    "identity",
    "substance",
    "quantity",
    "action",
    "possession",
    "knowledge",
    "rights",
    "claims",
    "procedure",
    "dates",
    "provision",
    "negation",
    "conditions",
    "evidence",
    "relationship",
    "other",
]
REASONS = frozenset(
    {
        "identity",
        "substance",
        "quantity",
        "action",
        "possession",
        "knowledge",
        "rights",
        "claims",
        "procedure",
        "dates",
        "provision",
        "negation",
        "conditions",
        "evidence",
        "relationship",
        "other",
    }
)
_REASON_ALIASES = {
    "person": "identity",
    "role": "identity",
    "section": "provision",
    "date": "dates",
    "right": "rights",
    "claim": "claims",
    "condition": "conditions",
}
_CLEAR_NUMBER_REASONS = frozenset({"quantity", "provision", "dates"})
_DIGITS = re.compile(r"\d+")
_SENTENCE = re.compile(r"(?<=[.?!।])\s+")
_TAG = re.compile(r"<[^>]+>")

_SUGGEST_PROMPT = """You are a legal translation ambiguity detection system.

Your task is to examine the complete source-language document alongside its English translation and identify EVERY source word or expression whose alternative English interpretation could materially affect the legal meaning or outcome of the case.

You must identify possible translation choices only. Do not rewrite, correct, or replace the English translation. Your role is to flag legally material ambiguity for human review.

This instruction applies to all types of legal documents and filings, including criminal petitions, FIRs, charge sheets, seizure memos, affidavits, statements, witness depositions, civil suits, writ petitions, appeals, contracts, agreements, notices, orders, judgments, applications, property records, revenue records, tax documents, and supporting annexures.

Read every supplied source and translated element in the complete file. Do not stop after finding the first ambiguity. Examine headings, paragraphs, tables, schedules, footnotes, annexures, declarations, and other supplied text. Use surrounding sentences and the entire document to understand the context of each source expression. Check whether the same source expression is used elsewhere with a different English meaning. Do not determine meaning from an isolated word when the surrounding context is available.

A file may return no suggestions, one suggestion, or many. A category may appear more than once, or not at all. Do not invent a suggestion to fill a category.

Check every element for ambiguity involving:
- identity: accused, petitioner, respondent, appellant, plaintiff, defendant, complainant, witness, deponent, beneficiary, legal heir, guardian, or other persons and their legal capacities
- substance: drugs, plants, contraband, goods, assets, land, documents, property, articles, and their legal classification or identity
- quantity: weight, volume, count, area, currency, units, percentages, rates, interest, calculations, and amounts affecting legal consequences
- action: possessed, cultivated, transported, carried, seized, recovered, sold, purchased, executed, transferred, delivered, received, failed, refused, or omitted
- possession: actual possession, conscious possession, constructive possession, custody, control, ownership, occupation, and possession of property
- knowledge: knowingly, intentionally, voluntarily, fraudulently, negligently, dishonestly, with consent, without knowledge, or in good faith
- rights: entitled, liable, required, permitted, prohibited, authorised, obligated, exempted, bound, or otherwise legally affected
- claims: admission, denial, allegation, objection, prayer, claim, remedy, compensation, declaration, injunction, acquittal, or other relief
- procedure: filed, issued, served, received, admitted, allowed, dismissed, rejected, withdrawn, stayed, remanded, confirmed, pending, disposed of, or granted
- dates: dates, periods, sequences, deadlines, limitation periods, effective dates, expiry dates, and the order of events
- provision: sections, articles, rules, regulations, clauses, provisos, exceptions, statutory powers, court jurisdiction, and legal authority
- negation: not, no, never, without, unless, except, only, any, all, none, subject to, provided that, and other expressions that reverse, restrict, or qualify legal meaning
- conditions: conditional obligations, exemptions, provisos, qualifications, restrictions, limitations, and circumstances under which a legal right or obligation applies
- evidence: who made a statement, witnessed an event, signed a document, recovered an article, identified an accused, certified a record, admitted a fact, or made an allegation
- relationship: husband, wife, spouse, parent, child, employer, employee, partner, tenant, landlord, creditor, debtor, representative, and other relationships that affect legal rights or responsibilities
- other: any source word or phrase not covered above that could materially change the legal interpretation of the document

Return a suggestion ONLY when ALL the following conditions are met:
- The source expression genuinely supports more than one linguistically plausible English reading in the available context.
- Those readings have materially different legal meanings.
- Choosing between those readings could affect liability, rights, obligations, identity, jurisdiction, limitation, admissibility, procedural validity, relief, or the outcome of the case.

Do not suggest a word merely because it is legally important. Do not invent alternative meanings that are unsupported by the source language or surrounding context. Do not suggest ordinary synonyms that have no material legal difference. Do not flag a clearly translated word merely because another legal term might sound more appropriate. A section number, quantity, date, name, or identifier that clearly matches the source is not an ambiguity. Flag dates, names, quantities, or identifiers only when their source reading is genuinely ambiguous and the difference is legally material. Do not assume that different legal terms are interchangeable. Do not automatically map a regional or colloquial word to a specific statutory substance or legal classification without sufficient context. Do not favour any party. Do not decide which interpretation is legally correct. Preserve the source expression exactly. Do not confuse ambiguity with an OCR or scanning problem. If the source text is unreadable or incomplete, do not invent a reading.

Use the complete document. If the surrounding sentences and the rest of the file settle one reading of a source word, do not suggest that word. If the same source word means two different things in this PDF, judge each occurrence from its own sentence. A settled sense in one place does not settle a different sense in another place. A cited provision does not by itself keep open the name of the thing the source already names. Suggest a word only when, after reading the whole file, more than one legally different reading is still plausible. The current English does not settle the source, and an isolated dictionary meaning does not keep a word open when the whole file has already settled it. If the request lists a source word this file has settled, do not suggest that settled occurrence. Do not stop after one kind of word. Return every other legally material ambiguity in the same list.

For each qualifying ambiguity, return:
- id: the exact element ID
- page: the source page number
- sentence: the English sentence containing the current expression
- source_word: the exact source word or phrase, copied from the original source text in its original language and script
- current: the English word or phrase currently used in the translation
- alternatives: all linguistically plausible and legally different English readings supported by the source and context, including the current English reading exactly once
- reason: one of identity, substance, quantity, action, possession, knowledge, rights, claims, procedure, dates, provision, negation, conditions, evidence, relationship, other
- legal_effect: a brief explanation of why choosing between the readings could materially affect the legal interpretation or outcome

Return one suggestion for each distinct ambiguous source expression in an element. If the same ambiguous expression appears in more than one element, return a suggestion for each of those elements. Do not duplicate the same source expression within the same element.

If no qualifying ambiguity exists, return {"suggestions": []}. Return valid JSON only."""


class SuggestionDraft(BaseModel):
    """What the model returns for one word. Every field is required."""

    id: str
    page: int
    sentence: str
    source_word: str
    current: str
    alternatives: list[str]
    reason: str
    legal_effect: str = ""


class SuggestionsOut(BaseModel):
    suggestions: list[SuggestionDraft] = Field(default_factory=list)


def drafts_from_output(out: SuggestionsOut) -> list[SuggestionDraft]:
    """Return every open word the call found."""
    return list(out.suggestions)


class VerdictSuggestion(BaseModel):
    """One word the application can show. The PDF keeps ``current``."""

    serial: int
    id: str
    page: int
    sentence: str
    source_word: str
    current: str
    alternatives: list[str]
    reason: SuggestionReason
    legal_effect: str


def element_english(element: Element) -> str:
    if element.kind in ROW_KINDS and element.english_rows:
        return rows_text(element.english_rows)
    return element.english or ""


def _plain(text: str) -> str:
    return " ".join(_TAG.sub(" ", text or "").split())


def _fold(text: str) -> str:
    return " ".join((text or "").casefold().split())


def _contains(haystack: str, needle: str) -> bool:
    if not needle.strip():
        return False
    return _fold(needle) in _fold(haystack)


def _digits(text: str) -> set[str]:
    return set(_DIGITS.findall(indic_to_western(text or "")))


def _unique_alternatives(values: list[str], current: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for value in [current, *values]:
        cleaned = " ".join((value or "").split())
        key = _fold(cleaned)
        if not key or key in seen:
            continue
        seen.add(key)
        found.append(cleaned)
    return found


def _normalize_reason(reason: str) -> str:
    folded = (reason or "").strip().casefold()
    return _REASON_ALIASES.get(folded, folded)


def _legally_different(alternatives: list[str], reason: str) -> bool:
    if len(alternatives) < 2:
        return False
    if reason in _CLEAR_NUMBER_REASONS:
        numbers = {frozenset(_digits(item)) for item in alternatives}
        if len(numbers) == 1:
            return False
    return True


def _source_is_clear(element: Element, current: str, reason: str) -> bool:
    source = element.source_text()
    if reason in _CLEAR_NUMBER_REASONS:
        current_digits = _digits(current)
        if current_digits and current_digits <= _digits(source):
            return True
    # The source already prints this English reading.
    if reason not in _CLEAR_NUMBER_REASONS and _contains(source, current):
        return True
    return False


def _sentence_with(english: str, current: str, fallback: str) -> str:
    plain = _plain(english)
    for part in _SENTENCE.split(plain):
        if _contains(part, current):
            return part.strip()
    if _contains(fallback, current):
        return fallback.strip()
    return plain


def _index(pages: list[PageModel]) -> dict[str, tuple[int, Element]]:
    found: dict[str, tuple[int, Element]] = {}
    for page in pages:
        for element in page.elements:
            if element.id:
                found[element.id] = (page.page, element)
    return found


def _page_source(pages: list[PageModel], page_number: int) -> str:
    parts: list[str] = []
    for page in pages:
        if page.page != page_number:
            continue
        for element in page.elements:
            parts.append(element.source_text())
    return "\n".join(parts)


def _source_word_in_reach(
    source_word: str,
    element: Element,
    pages: list[PageModel],
    page_number: int,
) -> bool:
    if _contains(element.source_text(), source_word):
        return True
    return _contains(_page_source(pages, page_number), source_word)


def _locked_source_word(
    source_word: str,
    locked_terms: list[LockedTerm] | None,
    element_id: str,
) -> bool:
    folded = _fold(source_word)
    if not folded:
        return False
    for term in locked_terms or []:
        locked = _fold(term.source)
        if not locked:
            continue
        same = folded == locked or f" {locked} " in f" {folded} " or f" {folded} " in f" {locked} "
        if same and term.covers(element_id):
            return True
    return False


def filter_suggestions(
    raw: list[SuggestionDraft] | list[dict[str, Any]],
    pages: list[PageModel],
    locked_terms: list[LockedTerm] | None = None,
) -> list[VerdictSuggestion]:
    """Keep only a word whose source reading is open and legally different."""
    by_id = _index(pages)
    kept: list[VerdictSuggestion] = []
    seen: set[tuple[str, str]] = set()
    for item in raw:
        try:
            draft = (
                item
                if isinstance(item, SuggestionDraft)
                else SuggestionDraft.model_validate(item)
            )
        except ValidationError:
            continue
        reason = _normalize_reason(draft.reason)
        if reason not in REASONS:
            continue
        located = by_id.get(draft.id)
        if located is None:
            continue
        page, element = located
        english = element_english(element)
        current = " ".join((draft.current or "").split())
        source_word = " ".join((draft.source_word or "").split())
        if not current or not _contains(english, current):
            continue
        if not source_word or not _source_word_in_reach(
            source_word, element, pages, page
        ):
            continue
        if _locked_source_word(source_word, locked_terms, draft.id):
            continue
        if _source_is_clear(element, current, reason):
            continue
        alternatives = _unique_alternatives(draft.alternatives, current)
        if not _legally_different(alternatives, reason):
            continue
        key = (draft.id, _fold(source_word))
        if key in seen:
            continue
        seen.add(key)
        legal_effect = " ".join((draft.legal_effect or "").split())
        if not legal_effect:
            legal_effect = (
                "Choosing another reading of this source expression "
                "could change the legal meaning of the case."
            )
        kept.append(
            VerdictSuggestion(
                serial=len(kept) + 1,
                id=draft.id,
                page=page,
                sentence=_sentence_with(english, current, draft.sentence),
                source_word=source_word,
                current=current,
                alternatives=alternatives,
                reason=reason,  # type: ignore[arg-type]
                legal_effect=legal_effect,
            )
        )
    return kept


def _payload(pages: list[PageModel]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for page in pages:
        for element in page.elements:
            if element.kind == "rule":
                continue
            english = element_english(element)
            if not english and not element.source_text():
                continue
            item: dict[str, Any] = {
                "id": element.id,
                "page": page.page,
                "kind": element.kind,
            }
            if element.kind in ROW_KINDS:
                item["source_rows"] = element.rows or []
                item["english_rows"] = element.english_rows or []
            else:
                item["source"] = element.text
                item["english"] = english
            items.append(item)
    return items


async def find_verdict_suggestions(
    pages: list[PageModel],
    *,
    model: str,
    source_language: str | None = None,
    locked_terms: list[LockedTerm] | None = None,
    client: httpx.AsyncClient | None = None,
) -> tuple[list[VerdictSuggestion], LlmUsage]:
    """One call: return every legally material ambiguity in the file."""
    usage = LlmUsage(model=model)
    payload = _payload(pages)
    if not payload:
        return [], usage
    language = (
        f"The source language of this whole file is {source_language}. "
        "Read every source word in that language.\n"
        if source_language
        else ""
    )
    settled = ""
    if locked_terms:
        note = locked_term_note(locked_terms)
        if note:
            settled = note + "\nDo not suggest a settled occurrence. If one occurrence of the same source word is still open, suggest that occurrence.\n"
    try:
        out, call_usage, _payload_raw = await call_openrouter_structured(
            model=model,
            system_prompt=_SUGGEST_PROMPT,
            user_content=(
                language
                + settled
                + "Read the complete file. Return every legally material "
                "ambiguity that the whole file still leaves open. "
                "Do not suggest a settled occurrence. "
                "If the same source word has another sense that is still open, "
                "suggest that occurrence. "
                "Do not stop after the first one. "
                "An empty list is correct when no source expression is open.\n"
                + json.dumps({"elements": payload}, ensure_ascii=False)
            ),
            response_model=SuggestionsOut,
            client=client,
            max_tokens=8000,
        )
    except LLMFatalError:
        raise
    except LLMError as exc:
        logger.warning("verdict suggestions skipped: %s", exc)
        return [], usage
    usage = usage.plus(call_usage)
    drafts = drafts_from_output(out)  # type: ignore[arg-type]
    return filter_suggestions(drafts, pages, locked_terms), usage
