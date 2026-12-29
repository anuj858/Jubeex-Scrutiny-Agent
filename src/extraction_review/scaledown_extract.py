"""Extract a filing record from the markdown pack with ScaleDown Extract.

The pack text is the only document input. No PDF and no page image is attached.
Parse, layout boxes, and split stay on LlamaParse.
"""

from __future__ import annotations

import asyncio
import json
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

DEFAULT_SCALEDOWN_EXTRACT_MODEL = "scaledown/extract"
_HEADING = re.compile(r"^## \[(?P<label>[^\]]+)\] \(p\. (?P<page>\d+)\)", re.MULTILINE)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_DROP_SCHEMA_KEYS = {
    "title",
    "default",
    "examples",
    "example",
    "additionalProperties",
    "$defs",
    "definitions",
    "required",
}
# Filled after the call from scores and heading offsets. ScaleDown copies
# spans, and these fields are not spans in the petition.
_PIPELINE_FIELDS = {"confidence", "source_pages", "source_part"}
_SCALAR_FIELDS = {
    "court",
    "petition_type",
    "relief_sort",
    "petition_date",
    "special_category",
}
_OBJECT_LIST_FIELDS = {
    "petitioners",
    "respondents",
    "advocates_on_record",
    "impugned_orders",
}
_INSTRUCTION = (
    "Copy only words that are printed in the filing. Never copy these instructions. "
    "The court is the Supreme Court heading, not a court named only inside an annexure. "
    "Petitioners are every numbered name printed before Versus in the cause title. "
    "Respondents are every numbered name printed after Versus. "
    "An index row, a page range, and And Anr. or And Ors. are not names. "
    "The advocate on record is the name printed beside Advocate-on-Record or an AOR code. "
    "The filing date is the date beside Date Drafted or Drawn on, or else beside Filed on. "
    "The challenged order is the earlier order this petition attacks. "
    "For subject_category and procedural_category, choose one stored name or None."
)
_CATEGORY_INSTRUCTION = (
    "Choose which stored special categories substantively apply to this filing. "
    "The petition type itself is not a category. "
    "A passing mention, the index, or a checklist answer does not count."
)
_CATEGORY_YES_MIN = 0.5
_DATE_RE = re.compile(
    r"\b(?:\d{1,2}[./-]\d{1,2}[./-]\d{2,4}"
    r"|\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]{3,12},?\s+\d{4})\b",
    re.IGNORECASE,
)
# ScaleDown treats the property name and description as the search. The LlamaExtract
# descriptions are rules, and the model copied those rules into the date and prayer.
# The property name and description are the search. Later names exist so a
# test can compare a rephrased label. The extract call uses the first wording.
_COPY: dict[str, tuple[str, ...]] = {
    "court": (
        "Copy the court heading printed in the petition, such as Supreme Court of India.",
        "Find the court this case is filed in and copy that heading.",
        "The court named in the heading of this petition.",
        "Printed name of the court hearing this petition.",
        "Court heading on the petition.",
    ),
    "petition_type": (
        "Copy the petition type printed under the Supreme Court heading, such as Special Leave Petition (Criminal), Writ Petition (Civil), or Review Petition (Civil). Ignore the Annexure D checklist line that says a petition has been filed.",
        "Find the kind of petition printed under the court heading and copy it.",
        "The type of case printed on the petition, such as a special leave petition or a writ petition.",
        "Printed petition type.",
        "Words that name the kind of petition.",
    ),
    "petition_date": (
        "Copy the date printed beside Date Drafted or Drawn on. If that label is absent, copy the date beside Dated or Date Filed.",
        "Find the date this petition was drafted or filed and copy only that date.",
        "The date on the same line as Date Drafted, Dated, or Date Filed.",
        "Drafted or filed date of this petition.",
        "Date printed with Date Drafted.",
    ),
    "caption_text": (
        "Copy the printed lines that contain the petitioner, the word Versus, and the respondent.",
        "Find the cause title and copy it as printed, including Versus.",
        "The caption lines naming one side versus the other.",
        "Printed cause title.",
        "Lines containing Versus.",
    ),
    "first_petitioner": (
        "Copy the cause-title name printed before Versus and marked Petitioner or Appellant.",
        "Find the name of petitioner number 1 and copy that name only.",
        "The first name printed before the word Versus.",
        "Petitioner number 1.",
        "Name before Versus.",
    ),
    "first_respondent": (
        "Copy the cause-title name printed after Versus and marked Respondent.",
        "Find the name of respondent number 1 and copy that name only.",
        "The first name printed after the word Versus.",
        "Respondent number 1.",
        "Name after Versus.",
    ),
    "short_title": (
        "Copy the short case name printed as one side versus the other.",
        "Find the short title of the case and copy it.",
        "The case name with versus in it.",
        "Short case title.",
        "Case name.",
    ),
    "petitioner_list": (
        "Copy only the cause-title names printed before Versus and marked Petitioner or Appellant. One object per person or office. Skip And Anr., And Ors., index headings, and listing-proforma labels such as Diary No.",
        "Each person or office listed as a petitioner before the word Versus.",
        "The numbered petitioner names printed before Versus.",
        "Petitioners in the cause title.",
        "Names of the petitioners.",
    ),
    "respondent_list": (
        "Copy only the cause-title names printed after Versus and marked Respondent. One object per person or office. Skip And Anr., And Ors., SYNOPSIS, IMPUGNED JUDGMENT, and APPENDIX.",
        "Each person or office listed as a respondent after the word Versus.",
        "The numbered respondent names printed after Versus.",
        "Respondents in the cause title.",
        "Names of the respondents.",
    ),
    "petitioner_name": (
        "Copy this petitioner's name as printed. Do not include And Anr or the word Petitioner.",
        "Find this petitioner's full name and copy it.",
        "The petitioner name on this numbered line.",
        "Petitioner name.",
        "Name of this petitioner.",
    ),
    "respondent_name": (
        "Copy this respondent's name as printed. Do not include And Ors or the word Respondent.",
        "Find this respondent's full name and copy it.",
        "The respondent name on this numbered line.",
        "Respondent name.",
        "Name of this respondent.",
    ),
    "party_block": (
        "Copy this party's name and the lines printed directly under it.",
        "Find this party's block and copy the name, relation, and address lines.",
        "The printed block for this one party.",
        "This party's printed lines.",
        "Name and address block.",
    ),
    "relation": (
        "Copy S/o, D/o, or W/o when it is printed under this name.",
        "Find the relation prefix printed under this name.",
        "S/o, D/o, or W/o printed for this party.",
        "Relation prefix.",
        "Son of, daughter of, or wife of prefix.",
    ),
    "guardian": (
        "Copy the related person's name printed after S/o, D/o, or W/o.",
        "Find the parent or spouse name printed after S/o, D/o, or W/o.",
        "The name that follows S/o, D/o, or W/o.",
        "Related person's name.",
        "Name after the relation prefix.",
    ),
    "age": (
        "Copy the age printed under this name, such as 52 years.",
        "Find the age printed for this party and copy it.",
        "The age in years printed under this name.",
        "Printed age.",
        "Age of this party.",
    ),
    "occupation": (
        "Copy the occupation printed under this name.",
        "Find the occupation printed for this party and copy it.",
        "The job or description printed under this name.",
        "Printed occupation.",
        "Occupation of this party.",
    ),
    "address": (
        "Copy the address lines printed under this party's name.",
        "Find the residence or office address printed for this party and copy it.",
        "The place printed under this party's name.",
        "Printed address of this party.",
        "Address under this name.",
    ),
    "acting_through": (
        "Copy the person named after through or represented by under this party.",
        "Find who this party acts through and copy that name.",
        "The name printed after through, represented by, or rep by.",
        "Person this party acts through.",
        "Name after through.",
    ),
    "advocate_list": (
        "The advocate on record. One object for the name printed with Advocate-on-Record or an AOR code.",
        "Each advocate on record whose name is printed with a code or a chamber.",
        "The advocate who filed this petition.",
        "Advocate on record.",
        "Filing advocate.",
    ),
    "advocate_name": (
        "Copy the advocate-on-record name printed beside Advocate-on-Record or AOR.",
        "Find the filing advocate's name and copy it.",
        "The name printed with the advocate-on-record code.",
        "Advocate on record name.",
        "Name of the filing advocate.",
    ),
    "registration_number": (
        "Copy the advocate code or CC number printed with the advocate.",
        "Find the AOR code printed beside the advocate and copy it.",
        "The code number printed with the advocate on record.",
        "Advocate code.",
        "AOR registration number.",
    ),
    "mobile": (
        "Copy the phone number printed for the advocate.",
        "Find the advocate's phone or mobile number and copy it.",
        "The phone printed with the advocate or the chamber.",
        "Advocate phone number.",
        "Phone of the advocate.",
    ),
    "email": (
        "Copy the email printed for the advocate.",
        "Find the advocate's email address and copy it.",
        "The email printed with the advocate.",
        "Advocate email.",
        "Email of the advocate.",
    ),
    "office_address": (
        "Copy the chamber or office address printed under the advocate's name.",
        "Find the advocate's chamber address and copy it.",
        "The chamber lines printed under the advocate.",
        "Advocate chamber address.",
        "Chamber of the advocate.",
    ),
    "advocate_block": (
        "Copy the advocate's name, code, chamber, and phone as printed together.",
        "Find the advocate footer and copy it.",
        "The printed advocate-on-record block.",
        "Advocate footer.",
        "Advocate name and chamber.",
    ),
    "order_list": (
        "The earlier order this petition challenges. One object with its case number, date, and court.",
        "Each order under challenge, with the case number and the date it was passed.",
        "The impugned order identified in the petition.",
        "Order under challenge.",
        "Challenged order.",
    ),
    "case_number": (
        "Copy the case number of the order named on the cover after Arising out of, or the High Court case this petition challenges.",
        "Find the number of the impugned case and copy it.",
        "The case number of the earlier order.",
        "Impugned case number.",
        "Number of the challenged case.",
    ),
    "order_date": (
        "Copy the date of the order named on the cover after Arising out of Order dated. Do not copy an earlier annexure judgment date.",
        "Find the date the impugned order was passed and copy it.",
        "The date printed with the order under challenge.",
        "Date of the impugned order.",
        "Date of the challenged order.",
    ),
    "Forum": (
        "Copy the court that passed the order under challenge.",
        "Find the court or forum of the impugned order and copy its name.",
        "The earlier court named with the order under challenge.",
        "Court that passed the impugned order.",
        "Forum of the challenged order.",
    ),
    "bench": (
        "Copy the judge names printed under CORAM.",
        "Find the coram and copy the judges' names.",
        "The judges named under CORAM.",
        "Coram judge names.",
        "Judges on the coram.",
    ),
    "order_block": (
        "Copy the lines that identify the order under challenge.",
        "Find the impugned-order description and copy it.",
        "The printed identification of the challenged order.",
        "Impugned order text.",
        "Text identifying the challenged order.",
    ),
}
_TOP_ALIASES = {
    "filing_court": "court",
    "case_type": "petition_type",
    "date_drafted": "petition_date",
    "case_caption": "cause_title",
    "petitioner_list": "petitioners",
    "respondent_list": "respondents",
    "advocate_on_record": "advocates_on_record",
    "order_under_challenge": "impugned_orders",
}
_NESTED_ALIASES = {
    "party_name": "name",
    "caption_text": "raw_text",
    "first_petitioner": "main_petitioner",
    "first_respondent": "main_respondent",
    "short_title": "title",
    "aor_name": "name",
    "aor_code": "registration_number",
    "chamber_address": "office_address",
    "phone_number": "mobile",
    "advocate_email": "email",
    "advocate_block": "raw_text",
    "challenged_case_number": "case_number",
    "challenged_order_date": "order_date",
    "challenged_court": "Forum",
    "coram_judges": "bench",
    "order_block": "raw_text",
}


@dataclass
class ScaledownExtractResult:
    data: dict[str, Any]
    confidence: dict[str, float] = field(default_factory=dict)
    provenance: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    usage: dict[str, Any] = field(default_factory=dict)


def scaledown_extract_model() -> str:
    return (
        os.getenv("SCALEDOWN_EXTRACT_MODEL") or DEFAULT_SCALEDOWN_EXTRACT_MODEL
    ).strip() or DEFAULT_SCALEDOWN_EXTRACT_MODEL


def prepare_scaledown_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Inline Pydantic's $ref schema into the object shape ScaleDown accepts."""
    inlined = _inline(dict(schema), dict(schema.get("$defs") or {}))
    cleaned = _clean_node(inlined)
    if not isinstance(cleaned, dict) or cleaned.get("type") != "object":
        raise ValueError("ScaleDown extract schema must be an object")
    properties = cleaned.get("properties")
    if not isinstance(properties, dict) or not properties:
        raise ValueError("ScaleDown extract schema has no fields")
    return cleaned


def entities_from_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Top-level fields in the provider.options.scaledown.entities shape."""
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        return {}
    entities: dict[str, Any] = {}
    for name, spec in properties.items():
        if not isinstance(spec, dict):
            continue
        if spec.get("type") in {"object", "array"}:
            entities[name] = spec
            continue
        entities[name] = {"description": str(spec.get("description") or name)}
    return entities


def record_from_scaledown_payload(
    payload: Mapping[str, Any],
    *,
    markdown: str,
    response_model: type[BaseModel],
) -> tuple[dict[str, Any], dict[str, float], dict[str, list[dict[str, Any]]]]:
    """Map entities / structured_result onto the filing schema."""
    entities = payload.get("entities")
    entity_rows = (
        [row for row in entities if isinstance(row, dict)]
        if isinstance(entities, list)
        else []
    )
    record = _record_dict(payload, entity_rows)
    record = _unwrap_value(record)
    if not isinstance(record, dict):
        raise RuntimeError("ScaleDown extract did not return an object")  # noqa: TRY004
    record = _coerce_record(record)
    record = backfill_sources(record, markdown)
    try:
        validated = response_model.model_validate(record)
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}"
            for err in exc.errors()[:8]
        )
        raise RuntimeError(
            f"ScaleDown extract did not match the filing schema: {details}"
        ) from exc
    data = validated.model_dump(mode="json")
    confidence = _confidence_by_type(entity_rows)
    field_confidence = {key: confidence[key] for key in data if key in confidence}
    return data, field_confidence, provenance_for(data, markdown)


def backfill_sources(record: dict[str, Any], markdown: str) -> dict[str, Any]:
    """Fill source_part and source_pages from the pack headings."""
    headings = _headings(markdown)

    def apply(node: dict[str, Any]) -> None:
        needle = _anchor_text(node)
        if needle is None:
            return
        start = _find_span(markdown, needle)
        if start < 0:
            return
        label, page = _heading_at(headings, start)
        if page is not None and not node.get("source_pages"):
            node["source_pages"] = [page]
        if label and not node.get("source_part"):
            node["source_part"] = label

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            apply(node)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    for value in record.values():
        walk(value)
    return record


def provenance_for(
    record: Mapping[str, Any],
    markdown: str,
) -> dict[str, list[dict[str, Any]]]:
    headings = _headings(markdown)
    found: dict[str, list[dict[str, Any]]] = {}
    for key, value in record.items():
        hits: list[dict[str, Any]] = []
        seen: set[int] = set()
        for text in _collect_texts(value):
            start = _find_span(markdown, text)
            if start < 0 or start in seen:
                continue
            seen.add(start)
            label, page = _heading_at(headings, start)
            hits.append(
                {
                    "text": text[:240],
                    "physical_page": page,
                    "source_part": label,
                    "start": start,
                }
            )
            if len(hits) >= 8:
                break
        if hits:
            found[key] = hits
    return found


def filing_text(markdown: str) -> str:
    """Page text only. The pack preamble is LlamaExtract rules, not the filing."""
    match = _HEADING.search(markdown)
    if match and match.start() > 0:
        return markdown[match.start() :].strip()
    return markdown.strip()


_ANNEXURE_PAGE = re.compile(
    r"^(?:annexure|appendix)\b",
    re.IGNORECASE,
)
_MODEL_CHAR_BUDGET = 90_000


def model_markdown(markdown: str) -> str:
    """The pages one extract call should read.

    Annexed copies are left out. They name another court, and OpenRouter
    returns a 504 when they are added to this request. When the petition
    itself is still too long for that limit, the call keeps the opening and
    the closing. The position-of-parties table is read from the full parse.
    """
    text = filing_text(markdown)
    headings = list(_HEADING.finditer(text))
    kept: list[str] = []
    for index, match in enumerate(headings):
        start = match.start()
        end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        body = text[match.end() : end]
        lines = [
            re.sub(r"<[^>]+>", "", line).strip(" \t#*\"'")
            for line in body.splitlines()
            if line.strip()
        ]
        first = next((line for line in lines if not re.fullmatch(r"\d{1,4}", line)), "")
        if int(match.group("page")) > 8 and _ANNEXURE_PAGE.match(first):
            break
        kept.append(text[start:end].strip())
    if len(kept) > 37 and sum(len(part) for part in kept) > _MODEL_CHAR_BUDGET:
        kept = [*kept[:25], *kept[-12:]]
    joined = "\n\n".join(part for part in kept if part).strip()
    return joined or text


_CHUNK_PAGE_LIMIT = 100


def markdown_page_chunks(markdown: str, *, max_pages: int = _CHUNK_PAGE_LIMIT) -> list[str]:
    """Split a long filing into parts the extract call can finish.

    A pack of 100 pages or fewer stays one call. A longer pack is sent in
    successive parts of that size. The page headings stay on each part.
    """
    text = markdown.strip()
    headings = list(_HEADING.finditer(text))
    if len(headings) <= max_pages:
        return [text] if text else []
    chunks: list[str] = []
    for start in range(0, len(headings), max_pages):
        begin = headings[start].start()
        following = start + max_pages
        end = headings[following].start() if following < len(headings) else len(text)
        piece = text[begin:end].strip()
        if piece:
            chunks.append(piece)
    return chunks


def scaledown_schema_for_pass(
    attempt: int,
    fields: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Span-search schema. Later passes rename the labels ScaleDown searches for."""
    index = min(max(attempt, 0), 4)
    properties = _schema_properties(index)
    if fields is not None:
        properties = {key: value for key, value in properties.items() if key in fields}
    schema = {"type": "object", "properties": properties}
    if index >= 2:
        schema = _rename_schema(schema)
    schema["properties"].update(special_category_schema()["properties"])
    return schema


def record_is_complete(record: Mapping[str, Any]) -> bool:
    """Court, type, date, both sides, and the advocate.

    The impugned order is still requested. A filing with no challenged order
    does not force another pass. Special category is chosen in the same call.
    """
    finished = complete_filing_record(dict(record))
    cause = finished.get("cause_title")
    caption = cause if isinstance(cause, dict) else {}
    return all(
        (
            _filled_text(finished.get("court")),
            _filled_text(finished.get("petition_type")),
            _filled_date(finished.get("petition_date")),
            bool(_party_names(finished.get("petitioners"))),
            bool(_party_names(finished.get("respondents"))),
            bool(_party_names(finished.get("advocates_on_record"))),
            _filled_text(caption.get("formatted_title") or caption.get("main_petitioner")),
        )
    )


def complete_filing_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Fill the formatted title and primary flags from the names ScaleDown copied."""
    filled = dict(record)
    petitioners = _drop_label_parties(_with_names(_party_rows(filled.get("petitioners"))))
    respondents = _drop_label_parties(_with_names(_party_rows(filled.get("respondents"))))
    advocates = _with_names(_party_rows(filled.get("advocates_on_record")))
    cause = filled.get("cause_title")
    caption = dict(cause) if isinstance(cause, dict) else {}
    caption_petitioners, caption_respondents, petitioner_suffix, respondent_suffix = (
        _parties_from_caption(str(caption.get("raw_text") or ""))
    )
    if not petitioners and caption_petitioners:
        petitioners = caption_petitioners
    if not respondents and caption_respondents:
        respondents = caption_respondents
    for index, party in enumerate(petitioners):
        party["serial"] = index + 1
        party["is_primary"] = index == 0
        if not party.get("kind"):
            party["kind"] = _party_kind(str(party.get("name") or ""))
    for index, party in enumerate(respondents):
        party["serial"] = index + 1
        party["is_primary"] = index == 0
        if not party.get("kind"):
            party["kind"] = _party_kind(str(party.get("name") or ""))
    if petitioners:
        filled["petitioners"] = petitioners
    if respondents:
        filled["respondents"] = respondents
    if advocates:
        filled["advocates_on_record"] = advocates
    petitioner_name = _party_names(petitioners)
    respondent_name = _party_names(respondents)
    if petitioner_name:
        caption["main_petitioner"] = petitioner_name[0]
    if respondent_name:
        caption["main_respondent"] = respondent_name[0]
    if petitioner_name and respondent_name:
        caption["formatted_title"] = (
            f"{_caption_side(petitioner_name, petitioner_suffix)} VS "
            f"{_caption_side(respondent_name, respondent_suffix)}"
        )
        caption["title"] = f"{petitioner_name[0]} v. {respondent_name[0]}"
    if caption:
        filled["cause_title"] = caption
    date = filled.get("petition_date")
    if isinstance(date, str) and not _filled_date(date):
        filled["petition_date"] = None
    filled["relief_sort"] = None
    category = filled.get("special_category")
    if isinstance(category, str):
        filled["special_category"] = _stored_categories(category)
    return filled


async def extract_markdown_pack(
    *,
    markdown: str,
    schema: Mapping[str, Any],
    system_prompt: str,
    response_model: type[BaseModel],
    client: httpx.AsyncClient | None = None,
) -> ScaledownExtractResult:
    """Send every page of one filing to scaledown/extract in one request.

    ``schema`` and ``system_prompt`` stay on the LlamaExtract path. The model
    receives the petition pages and one schema: the printed headings plus
    two short category choices. ScaleDown routes those choices to its
    classifier inside the same call. A refusal or an empty answer fails the
    extract. Party lines are read afterwards from the position-of-parties table.
    """
    del schema, system_prompt
    text = filing_text(markdown)
    if not text:
        raise RuntimeError(
            "ScaleDown extract needs the markdown extract pack. "
            "The pack was empty, so no PDF was sent."
        )
    model_name = scaledown_extract_model()
    merged: dict[str, Any] = {}
    confidence: dict[str, float] = {}
    entity_rows: list[dict[str, Any]] = []
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    cost_usd = 0.0
    generation_id = ""
    request_mode = "schema"
    owns_client = client is None
    page_count = len(_headings(text))
    timeout = float(os.getenv("OPENROUTER_TIMEOUT_S", "180"))
    if page_count > 80:
        timeout = max(timeout, 600.0)
    http = client or httpx.AsyncClient(timeout=timeout)
    try:
        source = model_markdown(text)
        filing_schema = single_filing_schema()
        names = special_category_names()
        model_calls = 1
        body, request_mode = await _post_schema(
            http,
            model_name=model_name,
            markdown=source,
            schema=filing_schema,
            schema_name=response_model.__name__,
            tries=1,
            fallback=False,
        )
        payload = _parse_content(_message_content(body))
        usage = parse_openrouter_usage(body, model=model_name)
        prompt_tokens += usage.prompt_tokens or 0
        completion_tokens += usage.completion_tokens or 0
        total_tokens += usage.total_tokens or 0
        if usage.cost_usd:
            cost_usd += usage.cost_usd
        if usage.generation_id:
            generation_id = usage.generation_id
        piece, piece_confidence, rows = _piece_from_payload(
            payload,
            markdown=text,
            descriptions=_description_set(filing_schema),
        )
        piece = _lift_heading_fields(piece)
        piece.pop("subject_category", None)
        piece.pop("procedural_category", None)
        piece.pop("special_category", None)
        _merge_filled(merged, piece)
        confidence.update(piece_confidence)
        entity_rows.extend(rows)
        merged.pop("subject_category", None)
        merged.pop("procedural_category", None)
        merged["special_category"] = _without_petition_type(
            special_categories_from_payload(payload, names),
            str(merged.get("petition_type") or ""),
        )
        merged["relief_sort"] = None
        merged = complete_filing_record(merged)
        merged = backfill_sources(merged, source)
        try:
            validated = response_model.model_validate(merged)
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}"
                for err in exc.errors()[:8]
            )
            raise RuntimeError(
                f"ScaleDown extract did not match the filing schema: {details}"
            ) from exc
        data = validated.model_dump(mode="json")
    finally:
        if owns_client:
            await http.aclose()
    field_confidence = {key: confidence[key] for key in data if key in confidence}
    return ScaledownExtractResult(
        data=data,
        confidence=field_confidence or _confidence_by_type(entity_rows),
        provenance=provenance_for(data, source),
        usage={
            "model": model_name,
            "request_mode": request_mode,
            "attempts": model_calls if request_mode == "schema" else model_calls + 1,
            "complete": record_is_complete(data),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "cost_usd": round(cost_usd, 6),
            "generation_id": generation_id,
            "entity_count": len(entity_rows),
        },
    )


def _schema_properties(attempt: int) -> dict[str, Any]:
    detailed = attempt in {0, 3}
    return {
        "court": _text("court", attempt),
        "petition_type": _text("petition_type", attempt),
        "petition_date": _text("petition_date", attempt),
        "cause_title": {
            "type": "object",
            "description": _phrase("caption_text", attempt),
            "properties": {
                "raw_text": _text("caption_text", attempt),
                "main_petitioner": _text("first_petitioner", attempt),
                "main_respondent": _text("first_respondent", attempt),
                "title": _text("short_title", attempt),
            },
        },
        "petitioners": _party_array("petitioner", attempt, detailed),
        "respondents": _party_array("respondent", attempt, detailed),
        "advocates_on_record": {
            "type": "array",
            "description": _phrase("advocate_list", attempt),
            "items": {
                "type": "object",
                "properties": {
                    "name": _text("advocate_name", attempt),
                    "registration_number": _text("registration_number", attempt),
                    "mobile": _text("mobile", attempt),
                    "email": _text("email", attempt),
                    "office_address": _text("office_address", attempt),
                    "raw_text": _text("advocate_block", attempt),
                },
            },
        },
        "impugned_orders": {
            "type": "array",
            "description": _phrase("order_list", attempt),
            "items": {
                "type": "object",
                "properties": {
                    "case_number": _text("case_number", attempt),
                    "order_date": _text("order_date", attempt),
                    "Forum": _text("Forum", attempt),
                    "bench": _text("bench", attempt),
                    "raw_text": _text("order_block", attempt),
                },
            },
        },
    }


def _party_array(role: str, attempt: int, detailed: bool) -> dict[str, Any]:
    properties: dict[str, Any] = {
        "name": _text(f"{role}_name", attempt),
        "raw_text": _text("party_block", attempt),
    }
    if detailed:
        properties.update(
            {
                "relation": _text("relation", attempt),
                "guardian": _text("guardian", attempt),
                "age": _text("age", attempt),
                "occupation": _text("occupation", attempt),
                "address": _text("address", attempt),
                "acting_through": _text("acting_through", attempt),
            }
        )
    return {
        "type": "array",
        "description": _phrase(f"{role}_list", attempt),
        "items": {"type": "object", "properties": properties},
    }


def _text(key: str, attempt: int) -> dict[str, str]:
    return {"type": "string", "description": _phrase(key, attempt)}


def _phrase(key: str, attempt: int) -> str:
    options = _COPY[key]
    return options[min(attempt, len(options) - 1)]


def _rename_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Rename top-level labels. ScaleDown searches the property name."""
    reverse_top = {canonical: alias for alias, canonical in _TOP_ALIASES.items()}
    return {
        "type": "object",
        "properties": {
            reverse_top.get(key, key): spec
            for key, spec in schema["properties"].items()
        },
    }


def _description_set(schema: Mapping[str, Any]) -> set[str]:
    found: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            description = node.get("description")
            if isinstance(description, str) and description.strip():
                found.add(" ".join(description.split()))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(schema)
    return found


def _piece_from_payload(
    payload: Mapping[str, Any],
    *,
    markdown: str,
    descriptions: set[str],
) -> tuple[dict[str, Any], dict[str, float], list[dict[str, Any]]]:
    entities = payload.get("entities")
    rows = (
        [row for row in entities if isinstance(row, dict)]
        if isinstance(entities, list)
        else []
    )
    record = _canonicalize(_record_dict(payload, rows))
    record = _unwrap_value(record)
    if not isinstance(record, dict):
        return {}, {}, rows
    record = _scrub_echoes(record, descriptions)
    record = _coerce_record(record)
    record = backfill_sources(record, markdown)
    return record, _confidence_by_type(rows), rows


def _canonicalize(node: Any) -> Any:
    aliases = {**_TOP_ALIASES, **_NESTED_ALIASES}
    if isinstance(node, list):
        return [_canonicalize(item) for item in node]
    if not isinstance(node, dict):
        return node
    renamed: dict[str, Any] = {}
    for key, value in node.items():
        renamed[aliases.get(key, key)] = _canonicalize(value)
    return renamed


def _scrub_echoes(node: Any, descriptions: set[str]) -> Any:
    if isinstance(node, list):
        return [_scrub_echoes(item, descriptions) for item in node]
    if isinstance(node, dict):
        return {key: _scrub_echoes(value, descriptions) for key, value in node.items()}
    if isinstance(node, str):
        text = " ".join(node.split())
        if text in descriptions or text.lower().startswith(("copy the", "find the", "find whether")):
            return None
    return node


def _merge_filled(base: dict[str, Any], extra: Mapping[str, Any]) -> None:
    for key, value in extra.items():
        if key in {"source_pages", "source_part", "confidence"}:
            continue
        if key == "cause_title" and isinstance(value, dict):
            current = base.get("cause_title")
            caption = dict(current) if isinstance(current, dict) else {}
            for sub_key, sub_value in value.items():
                if _filled_text(sub_value) and not _filled_text(caption.get(sub_key)):
                    caption[sub_key] = sub_value
            if caption:
                base["cause_title"] = caption
            continue
        if key in _OBJECT_LIST_FIELDS:
            if _list_has_content(key, value) and not _list_has_content(key, base.get(key)):
                base[key] = value
            continue
        if key == "petition_date":
            if _filled_date(value) and not _filled_date(base.get(key)):
                base[key] = _date_text(value)
            continue
        if key == "relief_sort":
            if _filled_relief(value) and not _filled_relief(base.get(key)):
                base[key] = str(value).strip()
            continue
        if _filled_text(value) and not _filled_text(base.get(key)):
            base[key] = value


def special_category_names() -> list[str]:
    """Stored catalogue labels, including the checklist spellings."""
    from .scrutiny.rules import get_case_types

    names: list[str] = []
    for spec in get_case_types().values():
        if not isinstance(spec, dict):
            continue
        for label in spec.get("special_categories") or []:
            text = str(label).strip()
            if text and text not in names:
                names.append(text)
    return names


_PROCEDURAL_CATEGORIES = (
    "Interlocutory Applications",
    "Re-filing defect",
    "Miscellaneous Application",
)
_CATEGORY_NONE = "None"


def single_filing_schema() -> dict[str, Any]:
    """One request for the printed headings and two category choices.

    Party rows are not asked here. A position-of-parties table can hold more
    names than this call can copy before the provider stops, and the parse
    already has every row of that table. ScaleDown still sees every page, so
    the court, the date, the advocate, and the challenged order are chosen
    from the whole filing.
    """
    properties = dict(flat_heading_schema()["properties"])
    properties.update(_compact_category_properties())
    return {"type": "object", "properties": properties}


def lean_filing_schema() -> dict[str, Any]:
    """Caption, advocate, and order. Party rows are repaired from the parse."""
    schema = single_filing_schema()
    properties = {
        key: value
        for key, value in schema["properties"].items()
        if key not in {"petitioners", "respondents"}
    }
    return {"type": "object", "properties": properties}


def flat_heading_schema() -> dict[str, Any]:
    """Printed headings only, after a larger request was not answered."""
    return {
        "type": "object",
        "properties": {
            "court": _text("court", 0),
            "petition_type": _text("petition_type", 0),
            "petition_date": _text("petition_date", 0),
            "caption_text": _text("caption_text", 0),
            "advocate_name": _text("advocate_name", 0),
            "registration_number": _text("registration_number", 0),
            "email": _text("email", 0),
            "mobile": _text("mobile", 0),
            "office_address": _text("office_address", 0),
            "case_number": _text("case_number", 0),
            "order_date": _text("order_date", 0),
            "Forum": _text("Forum", 0),
            "bench": _text("bench", 0),
        },
    }


def _lift_heading_fields(piece: dict[str, Any]) -> dict[str, Any]:
    """Turn a flat heading answer into the filing record."""
    caption = piece.pop("caption_text", None) or piece.pop("raw_text", None)
    if _filled_text(caption) and not isinstance(piece.get("cause_title"), dict):
        piece["cause_title"] = {"raw_text": str(caption).strip()}
    advocate = piece.pop("advocate_name", None)
    registration = piece.pop("registration_number", None)
    email = piece.pop("email", None)
    mobile = piece.pop("mobile", None)
    office = piece.pop("office_address", None)
    if _filled_text(advocate) and not piece.get("advocates_on_record"):
        row: dict[str, Any] = {"name": str(advocate).strip()}
        if _filled_text(registration):
            row["registration_number"] = str(registration).strip()
        if _filled_text(email):
            row["email"] = str(email).strip()
        if _filled_text(mobile):
            row["mobile"] = str(mobile).strip()
        if _filled_text(office):
            row["office_address"] = str(office).strip()
        piece["advocates_on_record"] = [row]
    case_number = piece.pop("case_number", None)
    order_date = piece.pop("order_date", None)
    forum = piece.pop("Forum", None)
    bench = piece.pop("bench", None)
    if not piece.get("impugned_orders") and any(
        _filled_text(value) for value in (case_number, order_date, forum, bench)
    ):
        order: dict[str, Any] = {}
        if _filled_text(case_number):
            order["case_number"] = str(case_number).strip()
        if _filled_text(order_date):
            order["order_date"] = str(order_date).strip()
        if _filled_text(forum):
            order["Forum"] = str(forum).strip()
        if _filled_text(bench):
            order["bench"] = str(bench).strip()
        piece["impugned_orders"] = [order]
    return piece


def _compact_category_properties(names: list[str] | None = None) -> dict[str, Any]:
    """Stored names as an enum. A rubric for every label is a second job."""
    labels = names if names is not None else special_category_names()
    procedural = [name for name in labels if name in _PROCEDURAL_CATEGORIES]
    subjects = [name for name in labels if name not in _PROCEDURAL_CATEGORIES]
    return {
        "subject_category": {
            "type": "string",
            "description": (
                "Choose the one stored subject this petition is actually about, or None. "
                "The petition type, the index, and a passing mention do not count."
            ),
            "enum": [*subjects, _CATEGORY_NONE],
        },
        "procedural_category": {
            "type": "string",
            "description": (
                "Choose one procedural category that is itself in issue, or None. "
                "An application mentioned only in the index does not count."
            ),
            "enum": [*procedural, _CATEGORY_NONE],
        },
    }


def special_category_schema(names: list[str] | None = None) -> dict[str, Any]:
    """Two classification choices over the stored catalogue.

    One key picks the subject. The other picks a procedural category.
    ScaleDown routes each constrained key to its classifier and returns the
    stored name, so a free-text field cannot come back as "eviction".
    """
    labels = names if names is not None else special_category_names()
    procedural = [name for name in labels if name in _PROCEDURAL_CATEGORIES]
    subjects = [name for name in labels if name not in _PROCEDURAL_CATEGORIES]
    return {
        "type": "object",
        "properties": {
            "subject_category": _category_choice(
                subjects,
                "Choose the subject category that substantively applies, or None.",
            ),
            "procedural_category": _category_choice(
                procedural,
                "Choose a procedural category that is itself in issue, or None.",
            ),
        },
    }


def _category_choice(labels: list[str], description: str) -> dict[str, Any]:
    from .config import _SPECIAL_CATEGORY_GUIDE

    branches: list[dict[str, str]] = []
    for name in labels:
        key = name.casefold()
        if key == "motor vehical act":
            key = "motor vehicle act"
        rubric = _SPECIAL_CATEGORY_GUIDE.get(key) or (
            f"This filing substantively concerns {name}."
        )
        branches.append({"const": name, "description": rubric})
    branches.append(
        {
            "const": _CATEGORY_NONE,
            "description": (
                "No category in this list substantively applies. "
                "A passing mention, the index, a checklist answer, or the petition "
                "type itself does not count."
            ),
        }
    )
    return {"description": description, "oneOf": branches}


def special_categories_from_payload(
    payload: Mapping[str, Any],
    names: list[str],
    *,
    minimum: float = _CATEGORY_YES_MIN,
) -> str | None:
    """Join the subject and procedural choices, skipping None."""
    chosen: list[str] = []
    allowed = {name.casefold(): name for name in names}
    for key in ("subject_category", "procedural_category"):
        label, score = _choice_from_payload(payload, key)
        stored = allowed.get(label.casefold()) if label else None
        if stored is None or score < minimum or stored in chosen:
            continue
        chosen.append(stored)
    if not chosen:
        return None
    return ", ".join(chosen[:3])


def _choice_from_payload(
    payload: Mapping[str, Any],
    key: str,
) -> tuple[str, float]:
    entities = payload.get("entities")
    rows = entities if isinstance(entities, list) else []
    for row in rows:
        if not isinstance(row, dict) or str(row.get("type") or "") != key:
            continue
        text = str(row.get("text") or "").strip()
        if not text or text.casefold() == _CATEGORY_NONE.casefold():
            return "", 0.0
        score = row.get("confidence")
        confidence = (
            float(score)
            if isinstance(score, (int, float)) and not isinstance(score, bool)
            else 1.0
        )
        return text, confidence
    structured = payload.get("structured_result")
    if isinstance(structured, dict):
        value = structured.get(key)
        if isinstance(value, str) and value.strip():
            if value.strip().casefold() == _CATEGORY_NONE.casefold():
                return "", 0.0
            return value.strip(), 1.0
    return "", 0.0


def _stored_categories(value: str) -> str | None:
    """Keep catalogue names only, in the order they were chosen, at most three."""
    found = _labels_in(value)
    if not found:
        return None
    return ", ".join(found[:3])


def _without_petition_type(category: str | None, petition_type: str) -> str | None:
    if not category:
        return None
    folded_type = re.sub(r"[^a-z0-9]+", " ", petition_type.casefold()).strip()
    if not folded_type:
        return category
    kept: list[str] = []
    for name in _labels_in(category):
        folded = re.sub(r"[^a-z0-9]+", " ", name.casefold()).strip()
        if folded and folded in folded_type:
            continue
        kept.append(name)
    if not kept:
        return None
    return ", ".join(kept)


def _labels_in(value: str) -> list[str]:
    labels = sorted(special_category_names(), key=len, reverse=True)
    found: list[str] = []
    index = 0
    while index < len(value):
        while index < len(value) and value[index] in " ,;":
            index += 1
        if index >= len(value):
            break
        rest = value[index:]
        matched = next(
            (
                name
                for name in labels
                if rest.casefold().startswith(name.casefold())
                and (len(rest) == len(name) or rest[len(name)] in " ,;")
            ),
            None,
        )
        if matched is None:
            break
        if matched not in found:
            found.append(matched)
        index += len(matched)
    return found


async def _post_schema(
    http: httpx.AsyncClient,
    *,
    model_name: str,
    markdown: str,
    schema: Mapping[str, Any],
    schema_name: str,
    instruction: str | None = None,
    tries: int = 1,
    fallback: bool = True,
) -> tuple[dict[str, Any], str]:
    messages = [
        {"role": "system", "content": instruction or _INSTRUCTION},
        {"role": "user", "content": markdown},
    ]
    response_format = {
        "type": "json_schema",
        "json_schema": {"name": schema_name, "schema": schema},
    }
    entities = entities_from_schema(schema)
    attempts = [
        (
            "schema",
            {
                "model": model_name,
                "messages": messages,
                "response_format": response_format,
                # A long filing returns a span for every field. The default
                # 500 characters of context around each span makes that one
                # response too large to finish. The span text is still returned.
                "context_chars": 0,
            },
        ),
    ]
    if fallback:
        attempts.append(
            (
                "entities",
                {
                    "model": model_name,
                    "messages": messages,
                    "provider": {
                        "options": {"scaledown": {"entities": _flat_entities(entities)}}
                    },
                },
            )
        )
    return await _post_first_accepted(attempts, client=http, tries=tries)


def _flat_entities(entities: Mapping[str, Any]) -> dict[str, str]:
    flat: dict[str, str] = {}
    for name, spec in entities.items():
        if isinstance(spec, str):
            flat[name] = spec
        elif isinstance(spec, dict):
            flat[name] = str(spec.get("description") or name)
        else:
            flat[name] = name
    return flat


def _inline(node: Any, defs: Mapping[str, Any]) -> Any:
    if isinstance(node, list):
        return [_inline(item, defs) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        name = str(node["$ref"]).rsplit("/", 1)[-1]
        if name not in defs:
            raise ValueError(f"ScaleDown schema is missing definition {name}")
        resolved = _inline(dict(defs[name]), defs)
        description = node.get("description")
        if (
            description
            and isinstance(resolved, dict)
            and not resolved.get("description")
        ):
            resolved["description"] = description
        return resolved
    if "anyOf" in node or "oneOf" in node:
        options = [
            _inline(option, defs)
            for option in node.get("anyOf") or node.get("oneOf") or []
        ]
        chosen = next(
            (
                option
                for option in options
                if isinstance(option, dict) and option.get("type") != "null"
            ),
            options[0] if options else {},
        )
        if isinstance(chosen, dict) and node.get("description"):
            chosen = dict(chosen)
            chosen["description"] = node["description"]
        return chosen
    return {key: _inline(value, defs) for key, value in node.items()}


def _clean_node(node: Any) -> Any:
    if isinstance(node, list):
        return [_clean_node(item) for item in node]
    if not isinstance(node, dict):
        return node
    if isinstance(node.get("properties"), dict):
        properties = {
            name: _clean_node(spec)
            for name, spec in node["properties"].items()
            if name not in _PIPELINE_FIELDS
        }
        cleaned: dict[str, Any] = {"type": "object", "properties": properties}
        if node.get("description"):
            cleaned["description"] = node["description"]
        return cleaned
    if node.get("type") == "array":
        items = _clean_node(node.get("items") or {})
        description = str(node.get("description") or "Copy the printed value.")
        if not isinstance(items, dict) or items.get("type") != "object":
            return {"type": "string", "description": description}
        cleaned = {"type": "array", "items": items, "description": description}
        return cleaned
    cleaned = {}
    for key, value in node.items():
        if key in _DROP_SCHEMA_KEYS:
            continue
        cleaned[key] = _clean_node(value)
    return cleaned


def _record_dict(
    payload: Mapping[str, Any], entities: list[dict[str, Any]]
) -> dict[str, Any]:
    structured = payload.get("structured_result")
    if isinstance(structured, dict) and structured:
        return _overlay_entities(dict(structured), entities)
    record_keys = (
        _SCALAR_FIELDS | _OBJECT_LIST_FIELDS | {"cause_title", "inconsistencies"}
    )
    if any(key in payload for key in record_keys):
        return {
            key: value
            for key, value in payload.items()
            if key not in {"entities", "structured_result", "input_tokens", "ocr_text"}
        }
    if entities:
        return _record_from_entities(entities)
    raise RuntimeError(
        "ScaleDown extract returned no structured_result and no entities"
    )


def _overlay_entities(
    record: dict[str, Any], entities: list[dict[str, Any]]
) -> dict[str, Any]:
    """Use span hits when the nested object came back empty."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in entities:
        kind = row.get("type")
        text = row.get("text")
        if isinstance(kind, str) and isinstance(text, str) and text.strip():
            grouped.setdefault(kind, []).append(row)
    for kind, rows in grouped.items():
        if kind in _OBJECT_LIST_FIELDS:
            if _list_has_content(kind, record.get(kind)):
                continue
            texts = [str(row.get("text")).strip() for row in rows]
            if texts:
                record[kind] = texts
            continue
        if kind == "petition_date":
            if _filled_date(record.get(kind)):
                continue
            picked = _best_date(rows)
            if picked:
                record[kind] = picked
            continue
        if _filled_text(record.get(kind)):
            continue
        best = max(rows, key=lambda row: float(row.get("confidence") or 0))
        record[kind] = best.get("text")
    return record


def _best_date(rows: list[dict[str, Any]]) -> str | None:
    ranked: list[tuple[float, str]] = []
    for row in rows:
        text = str(row.get("text") or "")
        if _DATE_RE.search(text) is None:
            continue
        score = float(row.get("confidence") or 0)
        context = str(row.get("context") or "").casefold()
        if "date drafted" in context:
            score += 0.4
        elif "date filed" in context or "dated" in context:
            score += 0.2
        if "impugned" in context or "order dated" in context:
            score -= 0.25
        ranked.append((score, _date_text(text)))
    if not ranked:
        return None
    ranked.sort(reverse=True)
    return ranked[0][1]


def _filled_text(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    text = value.strip()
    return len(text) >= 2 and text.casefold() not in {"n/a", "na", "none", "null"}


def _filled_date(value: Any) -> bool:
    return isinstance(value, str) and _DATE_RE.search(value) is not None


def _date_text(value: Any) -> str:
    match = _DATE_RE.search(str(value))
    return match.group(0) if match else str(value).strip()


def _filled_relief(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    text = " ".join(value.split())
    if len(text) < 24:
        return False
    lowered = text.casefold()
    return not lowered.startswith(
        ("copy the", "find the", "prayer paragraph", "prayer body")
    )


def _party_rows(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [dict(item) for item in value if isinstance(item, dict)]


def _with_names(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    named: list[dict[str, Any]] = []
    for row in rows:
        if not _filled_text(row.get("name")):
            raw = row.get("raw_text")
            if isinstance(raw, str) and raw.strip():
                first = re.sub(r"^[0-9]+[.)]\s*", "", raw.strip().splitlines()[0]).strip(" .")
                if _filled_text(first) and len(first) <= 120:
                    row["name"] = first
        if _filled_text(row.get("name")):
            named.append(row)
    return named


def _party_names(value: Any) -> list[str]:
    names: list[str] = []
    for row in _party_rows(value):
        name = row.get("name")
        if _filled_text(name):
            names.append(str(name).strip())
    return names


def _order_filled(value: Any) -> bool:
    for row in _party_rows(value):
        if any(
            _filled_text(row.get(key))
            for key in ("case_number", "order_date", "Forum", "raw_text")
        ):
            return True
    return False


def _list_has_content(key: str, value: Any) -> bool:
    if key == "impugned_orders":
        return _order_filled(value)
    if key in _OBJECT_LIST_FIELDS:
        return bool(_party_names(value))
    return False


def _party_kind(name: str) -> str | None:
    text = name.strip()
    if len(text) < 3:
        return None
    lowered = text.casefold()
    org_bits = (
        "union of",
        "state of",
        "government",
        "ministry",
        "department",
        "pvt",
        "ltd",
        "limited",
        "llp",
        "corporation",
        "company",
        "commission",
        "authority",
        "board",
        "council",
    )
    if any(bit in lowered for bit in org_bits):
        return "ORGANIZATION"
    return "INDIVIDUAL"


def _side_label(names: list[str]) -> str:
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and Anr."
    return f"{names[0]} and Ors."


_VERSUS_SPLIT = re.compile(r"\s*-+\s*versus\s*-+\s*|\s+versus\s+", re.IGNORECASE)
_ROLE_TAIL = re.compile(
    r"(?:\s|\.)*(?:\.{2,}\s*)?"
    r"(?:petitioners?|appellants?|plaintiffs?|respondents?|defendants?)\s*$",
    re.IGNORECASE,
)
_TRAILING_ANR = re.compile(
    r"\s*(?:&|and)\s+(anr\.?|ors\.?|another|others)\.?\s*$",
    re.IGNORECASE,
)
_LABEL_PARTY = re.compile(
    r"^(?:diary\s+no|date\s+of|police\s+station|synopsis|impugned|appendix|"
    r"particulars|office\s+report|list\s+of\s+dates|index\b)",
    re.IGNORECASE,
)


def _label_party_name(name: str) -> bool:
    """A listing-proforma label or an index heading, not a party."""
    text = " ".join(name.split())
    if not text:
        return True
    folded = text.casefold()
    return bool(
        _LABEL_PARTY.match(text)
        or "issued notice" in folded
        or folded.endswith(" of")
    )


def _drop_label_parties(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if not _label_party_name(str(row.get("name") or ""))]


def _caption_name(side: str) -> tuple[str, str | None]:
    cleaned = _ROLE_TAIL.sub("", side).strip(" .-")
    match = _TRAILING_ANR.search(cleaned)
    suffix = None
    if match:
        word = match.group(1).casefold()
        suffix = "and Ors." if word.startswith(("or", "other")) else "and Anr."
        cleaned = cleaned[: match.start()].strip(" .-")
    return cleaned, suffix


def _parties_from_caption(
    raw: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str | None, str | None]:
    parts = _VERSUS_SPLIT.split(raw, maxsplit=1)
    if len(parts) != 2:
        return [], [], None, None
    left, left_suffix = _caption_name(parts[0])
    right, right_suffix = _caption_name(parts[1])
    petitioners = [{"name": left}] if _filled_text(left) else []
    respondents = [{"name": right}] if _filled_text(right) else []
    return petitioners, respondents, left_suffix, right_suffix


def _caption_side(names: list[str], suffix: str | None) -> str:
    if len(names) == 1 and suffix:
        return f"{names[0]} {suffix}"
    return _side_label(names)


def _keep_item(key: str, item: Mapping[str, Any]) -> bool:
    if key == "impugned_orders":
        return _order_filled([item])
    return any(
        _filled_text(item.get(name))
        for name in ("name", "raw_text", "address", "registration_number", "office_address")
    )


def _record_from_entities(entities: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[str]] = {}
    for row in entities:
        kind = row.get("type")
        text = row.get("text")
        if not isinstance(kind, str) or not isinstance(text, str) or not text.strip():
            continue
        grouped.setdefault(kind, []).append(text.strip())
    record: dict[str, Any] = {}
    for kind, values in grouped.items():
        record[kind] = values[0] if len(values) == 1 else values
    return record


def _unwrap_value(value: Any) -> Any:
    if isinstance(value, list):
        return [_unwrap_value(item) for item in value]
    if isinstance(value, dict):
        if {"text", "type", "confidence"} <= set(value):
            return value.get("text")
        return {key: _unwrap_value(item) for key, item in value.items()}
    if isinstance(value, str):
        text = value.strip()
        return text or None
    return value


def _coerce_record(record: dict[str, Any]) -> dict[str, Any]:
    coerced = dict(record)
    for key in _SCALAR_FIELDS:
        value = coerced.get(key)
        if isinstance(value, list):
            texts = [
                item.strip() for item in value if isinstance(item, str) and item.strip()
            ]
            coerced[key] = texts[0] if texts else None
    cause = coerced.get("cause_title")
    if isinstance(cause, str):
        coerced["cause_title"] = {"raw_text": cause, "title": cause}
    for key in _OBJECT_LIST_FIELDS:
        value = coerced.get(key)
        if isinstance(value, dict):
            nested = value.get("items")
            if isinstance(nested, list):
                value = nested
            elif any(name in value for name in ("name", "raw_text", "case_number")):
                value = [value]
            elif value and all(isinstance(item, dict) for item in value.values()):
                value = list(value.values())
            else:
                value = [value]
            coerced[key] = value
        if isinstance(value, str) and value.strip():
            if key == "impugned_orders":
                coerced[key] = [{"raw_text": value.strip()}]
            else:
                coerced[key] = [{"name": value.strip()}]
        elif isinstance(value, list):
            items = []
            for item in value:
                if isinstance(item, str) and item.strip():
                    if key == "impugned_orders":
                        items.append({"raw_text": item.strip()})
                    else:
                        items.append({"name": item.strip()})
                elif isinstance(item, dict):
                    items.append(item)
            coerced[key] = [item for item in items if _keep_item(key, item)]
    inconsistencies = coerced.get("inconsistencies")
    if isinstance(inconsistencies, list):
        coerced["inconsistencies"] = {"items": inconsistencies}
    return coerced


def _confidence_by_type(entities: list[dict[str, Any]]) -> dict[str, float]:
    buckets: dict[str, list[float]] = {}
    for row in entities:
        kind = row.get("type")
        score = row.get("confidence")
        if (
            isinstance(kind, str)
            and isinstance(score, (int, float))
            and not isinstance(score, bool)
        ):
            buckets.setdefault(kind, []).append(float(score))
    return {
        kind: round(sum(scores) / len(scores), 4)
        for kind, scores in buckets.items()
        if scores
    }


def _headings(markdown: str) -> list[tuple[int, str, int]]:
    return [
        (match.start(), match.group("label").strip(), int(match.group("page")))
        for match in _HEADING.finditer(markdown)
    ]


def _heading_at(
    headings: list[tuple[int, str, int]],
    offset: int,
) -> tuple[str | None, int | None]:
    label: str | None = None
    page: int | None = None
    for start, heading_label, heading_page in headings:
        if start <= offset:
            label, page = heading_label, heading_page
        else:
            break
    return label, page


def _anchor_text(node: Mapping[str, Any]) -> str | None:
    for key in ("raw_text", "name", "title", "formatted_title", "case_number"):
        value = node.get(key)
        if isinstance(value, str) and len(value.strip()) >= 4:
            return value.strip()
    return None


def _collect_texts(value: Any) -> list[str]:
    found: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, str):
            text = " ".join(node.split())
            if len(text) >= 4:
                found.append(text[:240])
        elif isinstance(node, dict):
            for item in node.values():
                walk(item)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(value)
    return found


def _find_span(markdown: str, text: str) -> int:
    stripped = text.strip()
    if len(stripped) < 4:
        return -1
    direct = markdown.find(stripped)
    if direct >= 0:
        return direct
    snippet = " ".join(stripped.split())[:60]
    if len(snippet) < 4:
        return -1
    match = re.search(re.escape(snippet), markdown, re.IGNORECASE)
    return match.start() if match else -1


def _parse_content(content: str) -> dict[str, Any]:
    text = _FENCE.sub("", content.strip()).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RuntimeError("ScaleDown extract did not return JSON") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError(  # noqa: TRY004
            "ScaleDown extract returned a JSON value that is not an object"
        )
    return parsed


def _empty_choice_error(body: Mapping[str, Any]) -> str:
    generation = body.get("id") if isinstance(body.get("id"), str) else ""
    finish = ""
    choices = body.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        finish = str(choices[0].get("finish_reason") or "")
    error = body.get("error")
    detail = ""
    if isinstance(error, dict) and error.get("message"):
        detail = str(error["message"])[:200]
    extra = " ".join(part for part in (generation, finish, detail) if part)
    if extra:
        return f"ScaleDown extract returned no choices ({extra})"
    return "ScaleDown extract returned no choices"


def _has_choices(body: Mapping[str, Any]) -> bool:
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return False
    message = choices[0].get("message")
    return isinstance(message, dict) and bool(message.get("content"))


def _message_content(body: Mapping[str, Any]) -> str:
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("ScaleDown extract returned no choices")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, list):
        parts = [
            part.get("text")
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        content = "\n".join(parts)
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("ScaleDown extract returned an empty message")
    return content


async def _post_first_accepted(
    attempts: list[tuple[str, dict[str, Any]]],
    *,
    client: httpx.AsyncClient | None,
    tries: int | None = None,
) -> tuple[dict[str, Any], str]:
    owns_client = client is None
    timeout = float(os.getenv("OPENROUTER_TIMEOUT_S", "180"))
    http = client or httpx.AsyncClient(timeout=timeout)
    base_url = os.getenv("OPENROUTER_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    last_error = "ScaleDown extract was not accepted"
    try:
        for mode, payload in attempts:
            try:
                body, error = await _post_with_retries(
                    http, base_url, payload, tries=tries
                )
            except RuntimeError as exc:
                if "was refused" in str(exc):
                    raise
                last_error = str(exc)
                continue
            if body is not None:
                return body, mode
            last_error = error or last_error
        raise RuntimeError(last_error)
    finally:
        if owns_client:
            await http.aclose()


async def _post_with_retries(
    http: httpx.AsyncClient,
    base_url: str,
    payload: dict[str, Any],
    *,
    tries: int | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    retries = openrouter_max_attempts() if tries is None else max(1, tries)
    last_error: str | None = None
    rate_limits = 0
    attempt = 0
    while attempt < retries:
        attempt += 1
        await acquire_openrouter_slot(request_label="scaledown-extract")
        try:
            response = await http.post(
                f"{base_url}/chat/completions",
                headers=_headers(),
                json=payload,
            )
        except httpx.HTTPError as exc:
            last_error = f"ScaleDown extract request failed: {exc}"
            continue
        if response.status_code == 200:
            try:
                body = response.json()
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    "ScaleDown extract returned a non-JSON response"
                ) from exc
            if not isinstance(body, dict):
                raise RuntimeError("ScaleDown extract returned a non-object response")
            if not _has_choices(body):
                last_error = _empty_choice_error(body)
                if "504" in last_error and rate_limits < 1:
                    rate_limits += 1
                    await asyncio.sleep(15)
                    attempt -= 1
                continue
            try:
                _parse_content(_message_content(body))
            except RuntimeError as exc:
                last_error = str(exc)
                continue
            return body, None
        detail = _error_detail(response)
        if response.status_code == 400:
            return None, f"ScaleDown extract rejected the request: {detail}"
        if response.status_code in {401, 402, 403}:
            raise RuntimeError(f"ScaleDown extract was refused: {detail}")
        last_error = f"ScaleDown extract failed ({response.status_code}): {detail}"
        if response.status_code == 429 and rate_limits < 2:
            rate_limits += 1
            await asyncio.sleep(20)
            attempt -= 1
            continue
        if response.status_code not in {408, 409, 429, 500, 502, 503, 504}:
            raise RuntimeError(last_error)
    raise RuntimeError(last_error or "ScaleDown extract failed")


def _error_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])[:500]
        if isinstance(error, str):
            return error[:500]
    text = response.text.strip()
    return text[:500] or f"HTTP {response.status_code}"
