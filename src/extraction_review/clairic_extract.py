"""Extract a filing record from the markdown pack with Cloudflare Clairic.

Clairic reads typed questions from a short text state on OpenRouter's
Decisions API. Parse, layout boxes, and split stay on LlamaParse.
"""

from __future__ import annotations

import asyncio
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from .llm import (
    DEFAULT_BASE_URL,
    _headers,
    acquire_openrouter_slot,
    openrouter_max_attempts,
    parse_openrouter_usage,
)
from .scaledown_extract import (
    backfill_sources,
    complete_filing_record,
    filing_text,
    provenance_for,
)

DEFAULT_CLAIRIC_EXTRACT_MODEL = "cloudflare/clairic"
_HEADING = re.compile(r"^## \[(?P<label>[^\]]+)\] \(p\. (?P<page>\d+)\)", re.MULTILINE)
_ANNEXURE_PAGE = re.compile(r"^(?:annexure|appendix)\b", re.IGNORECASE)
_CHECKLIST_PAGE = re.compile(
    r"annexure\s+d\b|proposed advocate|advocate'?s check list|"
    r"modified check\s*list|check\s*list|"
    r"his full name, complete postal address",
    re.IGNORECASE,
)
_COVER_PAGE = re.compile(
    r"in the supreme court|in the matter of|versus",
    re.IGNORECASE,
)
_PARTY_PAGE = re.compile(
    r"memo of parties|amended memo of parties|position of parties|"
    r"advocate[- ]on[- ]record|\.{2,}\s*petitioners?",
    re.IGNORECASE,
)
_LISTING_PAGE = re.compile(
    r"listing proforma|proforma for first listing|listed performa|"
    r"listing performa|names?\s+of\s+judges",
    re.IGNORECASE,
)
_DRAWN_ON_PAGE = re.compile(r"\b(?:drawn on|date drafted)\b", re.IGNORECASE)
_MEMO_PAGE = re.compile(
    r"memo of parties|position of parties|"
    r"respondent\s*no\.?\s*\d.{0,80}(?:contesting|respondent)",
    re.IGNORECASE,
)
_ORDER_PAGE = re.compile(
    r"arising out of|impugned|synopsis|list of dates|judgment dated|"
    r"order dated|civil appeal no|criminal appeal no",
    re.IGNORECASE,
)
_SKIP_PAGE = re.compile(
    r"^(?:index|i n d e x|record of proceeding)\b",
    re.IGNORECASE,
)
_SYNOPSIS_PAGE = re.compile(r"\b(?:synopsis|list of dates)\b", re.IGNORECASE)
_CHALLENGED_ORDER_PAGE = re.compile(
    r"\[\s*[A-Z][A-Z. ]{2,40}\s*\]|\bsd/-\b|\bjudge\b",
    re.IGNORECASE,
)
_ISO_DATE = re.compile(r"^(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})$")
_PRINTED_DATE = re.compile(
    r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b"
)
_STATE_CHAR_BUDGET = 12_000
_SHORT_STATE_BUDGET = 6_000
_GUESS_MIN_CONFIDENCE = 0.8


@dataclass
class ClairicExtractResult:
    data: dict[str, Any]
    confidence: dict[str, float] = field(default_factory=dict)
    provenance: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    usage: dict[str, Any] = field(default_factory=dict)


def clairic_extract_model() -> str:
    return (
        os.getenv("CLAIRIC_EXTRACT_MODEL") or DEFAULT_CLAIRIC_EXTRACT_MODEL
    ).strip() or DEFAULT_CLAIRIC_EXTRACT_MODEL


def clairic_question_groups() -> dict[str, dict[str, dict[str, Any]]]:
    """Short Clairic questions, split so each request stays small."""
    return {
        "cover": {
            "court": {
                "type": "extract_text",
                "instructions": (
                    "Copy Supreme Court of India when the filing heading says "
                    "IN THE SUPREME COURT OF INDIA. Do not leave this empty. "
                    "Do not copy a High Court name from the challenged judgment."
                ),
            },
            "petition_type": {
                "type": "extract_text",
                "instructions": (
                    "Copy the petition type printed under the Supreme Court "
                    "heading, including Civil or Criminal when that side is "
                    "printed, such as Special Leave Petition (Crl.) or Writ "
                    "Petition (Civil). Ignore a checklist line that says a "
                    "petition has been filed. Ignore the High Court case type."
                ),
            },
            "petition_date": {
                "type": "extract_text",
                "instructions": (
                    "Copy the full Drawn on or Date Drafted date, keeping every "
                    "digit of the day, month, and year. Use Filed on only when "
                    "Drawn on and Date Drafted are absent. Do not copy Filed on "
                    "when Drawn on is printed. Do not copy the challenged order "
                    "date or a High Court upload date."
                ),
            },
            "caption_text": {
                "type": "extract_text",
                "instructions": (
                    "Copy the Supreme Court cause title: petitioner versus "
                    "respondent, as printed on the petition cover, limitation "
                    "report, or certificate. Do not copy a sentence from the "
                    "challenged judgment, and do not copy a case citation "
                    "such as X vs Y from that judgment."
                ),
            },
        },
        "parties": {
            "petitioners": {
                "type": "multi_extract_text",
                "instructions": (
                    "Copy every petitioner in this Supreme Court filing. Use "
                    "the petition cover, memo of parties, listing proforma, "
                    "or vakalatnama. If a cover table has an In this Court "
                    "column, use that column: Petitioner means petitioner "
                    "here, even when the same person was not a party below. "
                    "Do not take names from the High Court judgment, a case "
                    "citation, or the High Court memo of parties. Copy the "
                    "party name only. Do not copy a shared residence or "
                    "address line printed under the names. Skip And Anr. and And Ors."
                ),
            },
            "respondents": {
                "type": "multi_extract_text",
                "instructions": (
                    "Copy every respondent in this Supreme Court filing. Use "
                    "the petition cover, memo of parties, or listing "
                    "proforma. If a cover table has an In this Court column, "
                    "use that column: Respondent means respondent here. A "
                    "person marked Petitioner in this Court is not a "
                    "respondent. Do not take names from the High Court "
                    "judgment or the High Court memo of parties. Copy every "
                    "named respondent, including Respondent No. 2 and later. "
                    "Copy the party name only. Skip And Anr. and And Ors."
                ),
            },
            "advocate_name": {
                "type": "extract_text",
                "instructions": (
                    "Copy the advocate-on-record name from the vakalatnama, "
                    "memo of appearance, or AOR footer. Include every printed "
                    "surname. Do not copy a party name or a High Court counsel."
                ),
            },
            "registration_number": {
                "type": "extract_text",
                "instructions": (
                    "Copy the advocate-on-record code, AOR Code, or Computer "
                    "Code. A page number or diary number is not a code."
                ),
            },
            "email": {
                "type": "extract_text",
                "instructions": (
                    "Copy the advocate-on-record email from the vakalatnama, "
                    "memo of appearance, listing proforma, or AOR footer."
                ),
            },
            "mobile": {
                "type": "extract_text",
                "instructions": (
                    "Copy the advocate-on-record phone from the vakalatnama, "
                    "memo of appearance, listing proforma, or chamber line. "
                    "Do not copy a bank branch phone, IFSC line, or a party's "
                    "personal number from an annexure."
                ),
            },
            "office_address": {
                "type": "extract_text",
                "instructions": (
                    "Copy the advocate-on-record office or chamber address "
                    "from the vakalatnama or memo of appearance. Do not copy "
                    "a party's home address."
                ),
            },
        },
        "order": {
            "case_number": {
                "type": "extract_text",
                "instructions": (
                    "Copy the full High Court case label of the challenged "
                    "order, including the case type and number. Prefer the "
                    "cover line after Arising out of. Do not copy this Special "
                    "Leave Petition or diary number."
                ),
            },
            "order_date": {
                "type": "extract_text",
                "instructions": (
                    "Copy the date of the challenged High Court order. Prefer "
                    "the date printed on that order itself, or the listing "
                    "proforma Impugned Final Order date. Petition pages may "
                    "repeat a different date; do not copy that repeated date "
                    "when the challenged order prints another date. Do not "
                    "copy a certified-copy stamp date, a date of an earlier "
                    "order cited inside the judgment, an FIR date, or the "
                    "petition Drawn on or Filed on date."
                ),
            },
            "Forum": {
                "type": "extract_text",
                "instructions": (
                    "Copy the court that passed the challenged order, usually "
                    "the High Court named on the cover or on the order. If "
                    "the cover says this Hon'ble Court, copy Supreme Court of "
                    "India."
                ),
            },
            "bench": {
                "type": "extract_text",
                "instructions": (
                    "Copy every judge named on the challenged order, such as "
                    "Hon'ble Mr. Justice, or on the listing proforma Name of "
                    "Judges line. Do not leave this empty when a judge is "
                    "named. Do not copy the petition address to the Chief Justice."
                ),
            },
        },
    }


def clairic_questions() -> dict[str, dict[str, Any]]:
    """All Clairic questions, flattened for tests and one-shot callers."""
    questions: dict[str, dict[str, Any]] = {}
    for group in clairic_question_groups().values():
        questions.update(group)
    return questions


def _page_chunks(markdown: str) -> list[tuple[int, str, str]]:
    text = filing_text(markdown)
    headings = list(_HEADING.finditer(text))
    if not headings:
        return [(1, "", text)]
    pages: list[tuple[int, str, str]] = []
    for index, match in enumerate(headings):
        start = match.start()
        end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        body = text[match.end() : end]
        first = next(
            (
                re.sub(r"<[^>]+>", "", line).strip(" \t#*\"'")
                for line in body.splitlines()
                if line.strip() and not re.fullmatch(r"\d{1,4}", line.strip())
            ),
            "",
        )
        pages.append((int(match.group("page")), first, text[start:end].strip()))
    return pages


def _join_pages(chunks: list[str], *, budget: int) -> str:
    joined = "\n\n".join(part for part in chunks if part).strip()
    if len(joined) > budget:
        joined = joined[:budget].rsplit("\n", 1)[0].strip() or joined[:budget]
    return joined


def _chunk_is_sc_filing(body: str) -> bool:
    return bool(re.search(r"in the supreme court of india", body, re.IGNORECASE))


def _chunk_is_appearance(body: str) -> bool:
    """A vakalatnama or memo of appearance page, not an index that only names one."""
    for line in (body or "").splitlines():
        compact = re.sub(r"[\s*_#]+", "", line)
        if re.fullmatch(r"vakalatnama|memoofappearance", compact, re.IGNORECASE):
            return True
        if re.search(r"\bmemo\s+of\s+appearance\b", line, re.IGNORECASE):
            return True
    return False


def _chunk_is_hc_judgment(body: str) -> bool:
    if _chunk_is_sc_filing(body):
        return False
    head = body[:400]
    return bool(re.search(r"in the high court", head, re.IGNORECASE))


def _chunk_is_challenged_order(body: str) -> bool:
    """The challenged order itself, including a continuation page."""
    if _chunk_is_sc_filing(body):
        return False
    if _chunk_is_hc_judgment(body):
        return True
    return bool(
        re.search(
            r"dated\s+the\s+\d|in the high court|"
            r"hon.?ble.+(?:justice|judge)",
            body,
            re.IGNORECASE,
        )
    )


def _join_priority(chunks: list[str], *, budget: int) -> str:
    """Keep earlier pages first so a later annexure cannot push them out."""
    kept: list[str] = []
    size = 0
    for chunk in chunks:
        if not chunk:
            continue
        extra = len(chunk) + (2 if kept else 0)
        if size + extra <= budget:
            kept.append(chunk)
            size += extra
            continue
        if not kept:
            return chunk[:budget]
    return "\n\n".join(kept).strip()


def clairic_group_state(markdown: str, group: str, *, short: bool = False) -> str:
    """Keep only the pages one Clairic request needs."""
    budget = _SHORT_STATE_BUDGET if short else _STATE_CHAR_BUDGET
    cover: list[str] = []
    synopsis: list[str] = []
    listing: list[str] = []
    challenged: list[str] = []
    drawn: list[str] = []
    memo: list[str] = []
    memo_follow: list[str] = []
    appearance_pages: list[str] = []
    later_pages: list[str] = []
    last_memo_page: int | None = None
    for page, first, chunk in _page_chunks(markdown):
        body = chunk
        if (
            _CHECKLIST_PAGE.search(first)
            or _CHECKLIST_PAGE.search(body[:240])
            or _SKIP_PAGE.search(body[:240])
            or re.search(
                r"particulars of documents|page no\. of part|master index",
                body[:400],
                re.I,
            )
            or (
                re.search(r"\bwhether\b", body[:240], re.I)
                and not _chunk_is_sc_filing(body)
                and not _LISTING_PAGE.search(body)
            )
        ):
            continue
        if _SKIP_PAGE.match(first):
            continue
        appearance = _chunk_is_appearance(body)
        sc_filing = _chunk_is_sc_filing(body)
        listing_page = bool(_LISTING_PAGE.search(body))
        drawn_page = bool(_DRAWN_ON_PAGE.search(body))
        caption = bool(
            re.search(r"in the matter of|versus", body, re.IGNORECASE)
            and (sc_filing or _PARTY_PAGE.search(body) or listing_page)
        )
        plain = re.sub(r"<[^>]+>", " ", body)
        synopsis_page = bool(_SYNOPSIS_PAGE.search(body))
        strong_memo = bool(
            caption or re.search(r"memo of parties|position of parties", plain, re.I)
        )
        memo_page = bool(
            strong_memo
            or (
                not synopsis_page
                and (
                    _MEMO_PAGE.search(plain)
                    or (
                        _PARTY_PAGE.search(plain)
                        and re.search(
                            r"versus|petitioner|respondent", plain, re.IGNORECASE
                        )
                    )
                )
            )
        )
        if _ANNEXURE_PAGE.match(first) and not appearance:
            continue
        if group in {"cover", "parties"} and _chunk_is_hc_judgment(body):
            continue
        if listing_page:
            listing.append(chunk)
        if drawn_page:
            drawn.append(chunk)
        if group == "cover":
            if sc_filing and (
                caption
                or re.search(
                    r"special leave petition|writ petition|review petition|"
                    r"transfer petition|arising out of",
                    body,
                    re.IGNORECASE,
                )
            ):
                cover.append(chunk)
        elif group == "parties":
            if appearance:
                appearance_pages.append(chunk)
            elif memo_page and not re.search(
                r"page no|annexure p-", body[:300], re.IGNORECASE
            ):
                if strong_memo:
                    memo.append(chunk)
                    last_memo_page = page
                elif last_memo_page is not None and page <= last_memo_page + 3:
                    memo_follow.append(chunk)
                    last_memo_page = page
            elif listing_page:
                memo.append(chunk)
            elif sc_filing:
                later_pages.append(chunk)
        elif group == "order":
            if _SYNOPSIS_PAGE.search(body) and len(synopsis) < 1:
                synopsis.append(chunk)
            elif _chunk_is_challenged_order(body) and (
                _ORDER_PAGE.search(body)
                or _CHALLENGED_ORDER_PAGE.search(body)
                or re.search(r"dated\s+the\s+\d", body, re.IGNORECASE)
            ):
                challenged.append(chunk)
            elif re.search(
                r"arising out of|against the final impugned|against order",
                body,
                re.I,
            ) or (sc_filing and _COVER_PAGE.search(body)):
                cover.append(chunk)
        if short and len(cover) + len(listing) + len(challenged) + len(memo) >= 4:
            break
    if group == "cover":
        selected = [*cover[:2], *drawn, *listing[:1], *cover[2:]]
    elif group == "parties":
        party_core = [
            chunk
            for chunk in memo
            if re.search(
                r"position of parties|memo of parties|in the matter of",
                chunk,
                re.IGNORECASE,
            )
        ]
        party_core.sort(
            key=lambda chunk: (
                0
                if re.search(r"position of parties|memo of parties", chunk, re.I)
                else 1
            )
        )
        selected = [
            *party_core[:4],
            *memo_follow,
            *appearance_pages,
            *listing[:1],
            *memo[:1],
        ]
    else:
        selected = [*listing[:2], *challenged[:3], *synopsis, *cover[:2]]
    deduped: list[str] = []
    for chunk in selected:
        if chunk not in deduped:
            deduped.append(chunk)
    selected = deduped
    if not selected:
        return clairic_filing_state(markdown)[:budget]
    return _join_priority(selected, budget=budget)


def clairic_filing_state(markdown: str) -> str:
    """Keep the opening filing pages Clairic can read without truncating."""
    kept: list[str] = []
    for page, first, chunk in _page_chunks(markdown):
        if (
            _CHECKLIST_PAGE.search(first)
            or _CHECKLIST_PAGE.search(chunk[:240])
            or _SKIP_PAGE.search(chunk[:240])
            or re.search(r"particulars of documents|page no\. of part", chunk[:400], re.I)
        ):
            continue
        if _ANNEXURE_PAGE.match(first) and not _chunk_is_appearance(chunk):
            continue
        if (
            _chunk_is_sc_filing(chunk)
            or _chunk_is_appearance(chunk)
            or _COVER_PAGE.search(chunk)
            or _PARTY_PAGE.search(chunk)
            or _ORDER_PAGE.search(chunk)
            or _LISTING_PAGE.search(chunk)
        ):
            kept.append(chunk)
    return _join_pages(kept, budget=_STATE_CHAR_BUDGET) or filing_text(markdown)[:_STATE_CHAR_BUDGET]


def _answer_payload(answers: Mapping[str, Any], name: str) -> dict[str, Any]:
    answer = answers.get(name)
    return answer if isinstance(answer, dict) else {}


def _guess_in_state(guess: Any, state: str) -> bool:
    text = _text_value(guess)
    if not text or not state:
        return False
    haystack = " ".join(state.split()).casefold()
    needle = text.casefold()
    return needle in haystack


def _answer_value(answers: Mapping[str, Any], name: str, *, state: str = "") -> Any:
    answer = _answer_payload(answers, name)
    value = answer.get("value")
    if value not in (None, "", []):
        return value
    guess = answer.get("guess")
    confidence = answer.get("confidence")
    if (
        guess not in (None, "", [])
        and isinstance(confidence, (int, float))
        and not isinstance(confidence, bool)
        and float(confidence) >= _GUESS_MIN_CONFIDENCE
        and _guess_in_state(guess, state)
    ):
        return guess
    return value


def _text_value(value: Any) -> str | None:
    if isinstance(value, str):
        text = " ".join(value.split())
        return text or None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    return None


def _filing_date(value: Any) -> str | None:
    text = _text_value(value)
    if text is None:
        return None
    match = _ISO_DATE.fullmatch(text)
    if match:
        return f"{match.group('day')}.{match.group('month')}.{match.group('year')}"
    printed = _PRINTED_DATE.search(text)
    return printed.group(0) if printed else text


def _name_rows(value: Any) -> list[dict[str, Any]]:
    names: list[str] = []
    if isinstance(value, str) and value.strip():
        names = [value.strip()]
    elif isinstance(value, list):
        for item in value:
            text = _text_value(item)
            if text:
                names.append(text)
    return [{"name": name} for name in names]


def record_from_clairic_answers(
    answers: Mapping[str, Any],
    *,
    markdown: str,
    state: str = "",
) -> tuple[dict[str, Any], dict[str, float]]:
    """Turn Clairic answers into the front-extract record."""
    record: dict[str, Any] = {
        "court": _text_value(_answer_value(answers, "court", state=state)),
        "petition_type": _text_value(_answer_value(answers, "petition_type", state=state)),
        "petition_date": _filing_date(_answer_value(answers, "petition_date", state=state)),
        "cause_title": {
            "raw_text": _text_value(_answer_value(answers, "caption_text", state=state))
        },
        "petitioners": _name_rows(_answer_value(answers, "petitioners", state=state)),
        "respondents": _name_rows(_answer_value(answers, "respondents", state=state)),
        "relief_sort": None,
    }
    advocate = _text_value(_answer_value(answers, "advocate_name", state=state))
    if advocate:
        row: dict[str, Any] = {"name": advocate}
        for key in ("registration_number", "email", "mobile", "office_address"):
            value = _text_value(_answer_value(answers, key, state=state))
            if value:
                row[key] = value
        record["advocates_on_record"] = [row]
    order: dict[str, Any] = {}
    case_number = _text_value(_answer_value(answers, "case_number", state=state))
    order_date = _filing_date(_answer_value(answers, "order_date", state=state))
    forum = _text_value(_answer_value(answers, "Forum", state=state))
    bench = _text_value(_answer_value(answers, "bench", state=state))
    if case_number:
        order["case_number"] = case_number
    if order_date:
        order["order_date"] = order_date
    if forum:
        order["Forum"] = forum
    if bench:
        order["bench"] = bench
    if order:
        record["impugned_orders"] = [order]
    if not record["cause_title"].get("raw_text"):
        record["cause_title"] = None
    finished = complete_filing_record(record)
    finished = backfill_sources(finished, markdown)
    confidence: dict[str, float] = {}
    for key, answer in answers.items():
        if not isinstance(answer, dict):
            continue
        score = answer.get("confidence")
        if isinstance(score, (int, float)) and not isinstance(score, bool):
            confidence[str(key)] = float(score)
    return finished, confidence


def clairic_request_payload(
    state: str,
    *,
    model_name: str | None = None,
    questions: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "model": model_name or clairic_extract_model(),
        "state": state,
        "questions": dict(questions or clairic_questions()),
    }


def _merge_usage(parts: list[dict[str, Any]], *, model_name: str) -> dict[str, Any]:
    prompt = sum(int(part.get("prompt_tokens") or 0) for part in parts)
    completion = sum(int(part.get("completion_tokens") or 0) for part in parts)
    cost = sum(float(part.get("cost_usd") or 0.0) for part in parts)
    passes = sum(int(part.get("passes") or 0) for part in parts)
    generation_ids = [str(part.get("generation_id") or "") for part in parts if part.get("generation_id")]
    return {
        "model": model_name,
        "request_mode": "decisions",
        "attempts": len(parts),
        "truncated": any(bool(part.get("truncated")) for part in parts),
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "cost_usd": round(cost, 6),
        "generation_id": generation_ids[-1] if generation_ids else "",
        "generation_ids": generation_ids,
        "passes": passes,
        "state_tokens": sum(int(part.get("state_tokens") or 0) for part in parts),
    }


def _usage_from_body(body: Mapping[str, Any], *, model_name: str) -> dict[str, Any]:
    usage = parse_openrouter_usage(dict(body), model=model_name)
    raw_usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    return {
        "prompt_tokens": usage.prompt_tokens or int(raw_usage.get("input_tokens") or 0),
        "completion_tokens": usage.completion_tokens or int(raw_usage.get("output_tokens") or 0),
        "cost_usd": round(usage.cost_usd or float(raw_usage.get("cost") or 0.0), 6),
        "generation_id": usage.generation_id or body.get("id") or "",
        "passes": raw_usage.get("passes"),
        "state_tokens": raw_usage.get("state_tokens"),
        "truncated": bool(body.get("truncated")),
    }


async def extract_markdown_pack_with_clairic(
    *,
    markdown: str,
    response_model: type[BaseModel],
    client: httpx.AsyncClient | None = None,
) -> ClairicExtractResult:
    """Send short cover, party, and order pages to cloudflare/clairic."""
    text = filing_text(markdown)
    if not text:
        raise RuntimeError(
            "Clairic extract needs the markdown extract pack. "
            "The pack was empty, so no PDF was sent."
        )
    model_name = clairic_extract_model()
    timeout = float(os.getenv("OPENROUTER_TIMEOUT_S", "180"))
    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=timeout)
    try:
        answers: dict[str, Any] = {}
        usage_parts: list[dict[str, Any]] = []
        states: list[str] = []
        for group, questions in clairic_question_groups().items():
            state = clairic_group_state(markdown, group)
            body = await _post_clairic(
                http,
                clairic_request_payload(state, model_name=model_name, questions=questions),
            )
            if body.get("truncated"):
                short_state = clairic_group_state(markdown, group, short=True)
                if short_state and short_state != state:
                    body = await _post_clairic(
                        http,
                        clairic_request_payload(
                            short_state, model_name=model_name, questions=questions
                        ),
                    )
                    state = short_state
            group_answers = body.get("answers")
            if not isinstance(group_answers, dict) or not group_answers:
                raise RuntimeError(f"Clairic extract returned no answers for {group}")
            answers.update(group_answers)
            usage_parts.append(_usage_from_body(body, model_name=model_name))
            states.append(state)
        merged, confidence = record_from_clairic_answers(
            answers, markdown=text, state="\n".join(states)
        )
        try:
            validated = response_model.model_validate(merged)
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}"
                for err in exc.errors()[:8]
            )
            raise RuntimeError(
                f"Clairic extract did not match the filing schema: {details}"
            ) from exc
        data = validated.model_dump(mode="json")
        return ClairicExtractResult(
            data=data,
            confidence={key: confidence[key] for key in data if key in confidence},
            provenance=provenance_for(data, text),
            usage=_merge_usage(usage_parts, model_name=model_name),
        )
    finally:
        if owns_client:
            await http.aclose()


async def _post_clairic(
    http: httpx.AsyncClient,
    payload: dict[str, Any],
) -> dict[str, Any]:
    base_url = os.getenv("OPENROUTER_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    retries = openrouter_max_attempts()
    last_error = "Clairic extract was not accepted"
    rate_limits = 0
    attempt = 0
    while attempt < retries:
        attempt += 1
        await acquire_openrouter_slot(request_label="clairic-extract")
        try:
            response = await http.post(
                f"{base_url}/decisions",
                headers=_headers(),
                json=payload,
            )
        except httpx.HTTPError as exc:
            last_error = f"Clairic extract request failed: {exc}"
            continue
        if response.status_code == 200:
            try:
                body = response.json()
            except ValueError as exc:
                raise RuntimeError("Clairic extract returned a non-JSON response") from exc
            if not isinstance(body, dict):
                raise RuntimeError("Clairic extract returned a non-object response")
            return body
        detail = _error_detail(response)
        if response.status_code in {401, 402, 403}:
            raise RuntimeError(f"Clairic extract was refused: {detail}")
        last_error = f"Clairic extract failed ({response.status_code}): {detail}"
        if response.status_code == 429 and rate_limits < 2:
            rate_limits += 1
            await asyncio.sleep(20)
            attempt -= 1
            continue
        if response.status_code not in {408, 409, 429, 500, 502, 503, 504}:
            raise RuntimeError(last_error)
    raise RuntimeError(last_error)


def _error_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return (response.text or "")[:240]
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])
        if isinstance(error, str):
            return error
    return (response.text or "")[:240]
