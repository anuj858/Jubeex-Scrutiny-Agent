"""Split a batch of PDFs into old, new, and uncategorized page ranges.

The request ``name`` is the PDF the application cuts. Every part repeats that
name with the pages that belong to it. The name is not a document type: old
versus new, and petition versus annexure, come from the page text.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from workflows import Context, Workflow, step
from workflows.events import Event, StartEvent, StopEvent

from .bundle_slicer import map_slot_pages
from .config import SplitConfig, load_config_payload
from .document_parts import page_ranges
from .sequence_db import (
    SequenceSlot,
    fill_missing_descriptions,
    load_sequence,
    save_description,
)
from .split_upload import (
    UNDEFINED_SLOT_ID,
    SplitUploadError,
    resolve_upload_slot,
    type_catalog,
)

logger = logging.getLogger(__name__)

OPENING_PAGES = 6
OPENING_CHARS = 2500
THIN_TEXT_CHARS = 80
SideName = Literal["new", "old", "unknown"]
EXHIBIT_KINDS = frozenset({"photo", "email", "whatsapp", "chat"})
UNMATCHED_PAGE_REASON = (
    "These pages did not match a document section with enough confidence "
    "to assign them safely."
)
UNKNOWN_FILE_REASON = (
    "The file does not match the new or the old court and filing type."
)
NO_SEQUENCE_REASON = (
    "No document sequence is configured for this court and filing type."
)
FAILED_FILE_REASON = "The file could not be downloaded or split."

_SCI_COURT = re.compile(
    r"(?<![a-z])supreme\s+court(?:\s+of\s+india)?(?![a-z])",
    re.IGNORECASE,
)
_WHATSAPP = re.compile(r"(?<![a-z])whatsapp(?![a-z])", re.IGNORECASE)
_CHAT = re.compile(
    r"(?<![a-z])(?:telegram|signal|imessage|wechat|messenger)(?![a-z])",
    re.IGNORECASE,
)
_EMAIL = re.compile(
    r"(?:^|\n)\s*(?:from|to|subject)\s*:\s*\S+",
    re.IGNORECASE,
)
_EMAIL_ADDRESS = re.compile(r"[\w.+-]+@[\w.-]+\.[a-z]{2,}", re.IGNORECASE)


class Status(Event):
    level: Literal["info", "warning", "error"] = "info"
    message: str


class SplitWeaveDocument(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    document_id: str | None = None
    download_url: str


class SplitWeaveEvent(StartEvent):
    model_config = ConfigDict(extra="ignore")

    organization_id: str | None = None
    workspace_id: str | None = None
    user_id: str | None = None
    new_court_type: str
    new_filing_type: str
    old_court_type: str | None = None
    old_filing_type: str | None = None
    custom_sequence: bool = False
    callback_url: str | None = None
    documents: list[SplitWeaveDocument] = Field(min_length=1)


class SplitWeaveResult(StopEvent):
    documents: list[dict[str, Any]] = Field(default_factory=list)
    new_parts: list[dict[str, Any]] = Field(default_factory=list)
    old_parts: list[dict[str, Any]] = Field(default_factory=list)
    uncategorized_parts: list[dict[str, Any]] = Field(default_factory=list)


@dataclass(frozen=True)
class SidePair:
    side: Literal["new", "old"]
    court_type: str
    filing_type: str


@dataclass(frozen=True)
class FileDecision:
    side: SideName
    exhibit: str | None = None


@dataclass(frozen=True)
class SplitCall:
    """What one file asks the splitter to do. ``source_name`` is the request PDF."""

    source_name: str
    document_id: str | None
    repair: bool
    categories: tuple[tuple[str, str], ...] | None
    filing_type: str
    side: Literal["new", "old"]


LoadPdf = Callable[[SplitWeaveDocument], Awaitable[bytes]]
ReadText = Callable[[bytes], Awaitable[tuple[str, bool]]]
Splitter = Callable[[bytes, SplitCall], Awaitable[Mapping[int, Sequence[str]]]]
LoadSlots = Callable[[str, str, str], list[SequenceSlot]]
SaveDescription = Callable[[str, str, str, str, str], None]


def _phrase_in(text: str, phrase: str) -> bool:
    pattern = rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])"
    return re.search(pattern, text, re.IGNORECASE) is not None


def _classify_descriptions() -> dict[str, str]:
    rules = load_config_payload().get("classify", {}).get("rules") or []
    found: dict[str, str] = {}
    for rule in rules:
        if isinstance(rule, dict) and rule.get("type"):
            found[str(rule["type"])] = str(rule.get("description") or "")
    return found


def filing_phrases(filing_type: str) -> tuple[str, ...]:
    phrases: list[str] = []
    spaced = " ".join((filing_type or "").replace("_", " ").split())
    if spaced:
        phrases.append(spaced)
    description = _classify_descriptions().get((filing_type or "").strip(), "")
    says = re.search(r"\bsays\s+(.+?)\.", description, re.IGNORECASE)
    if says:
        for part in re.split(r",|\bor\b", says.group(1)):
            cleaned = part.strip(" .")
            if len(cleaned) >= 3:
                phrases.append(cleaned)
    return tuple(dict.fromkeys(phrases))


def court_matches(text: str, court_type: str) -> bool:
    key = " ".join((court_type or "").replace("_", " ").split()).casefold()
    if not key:
        return False
    if key in {"sci", "sc", "supreme court"}:
        return _SCI_COURT.search(text) is not None
    return _phrase_in(text, key)


def filing_matches(text: str, filing_type: str) -> bool:
    return any(_phrase_in(text, phrase) for phrase in filing_phrases(filing_type))


def pair_matches(text: str, pair: SidePair) -> bool:
    window = text[:OPENING_CHARS]
    return court_matches(window, pair.court_type) and filing_matches(
        window, pair.filing_type
    )


def exhibit_kind(text: str, *, image_pages: bool) -> str | None:
    if _WHATSAPP.search(text):
        return "whatsapp"
    if _EMAIL.search(text) or _EMAIL_ADDRESS.search(text):
        return "email"
    if _CHAT.search(text):
        return "chat"
    if image_pages and len(" ".join(text.split())) < THIN_TEXT_CHARS:
        return "photo"
    return None


def classify_text(
    text: str,
    *,
    new_pair: SidePair,
    old_pair: SidePair | None,
    image_pages: bool = False,
) -> FileDecision:
    """Choose a side from the opening caption. The PDF name is not an input."""
    new_hit = pair_matches(text, new_pair)
    old_hit = bool(old_pair and pair_matches(text, old_pair))
    if new_hit and old_hit:
        return FileDecision(side="unknown")
    if new_hit:
        return FileDecision(side="new")
    if old_hit and old_pair is not None:
        return FileDecision(side="old")
    exhibit = exhibit_kind(text, image_pages=image_pages)
    if exhibit:
        return FileDecision(side="new", exhibit=exhibit)
    return FileDecision(side="unknown")


def uses_table(custom_sequence: bool, filing_type: str) -> bool:
    if custom_sequence:
        return True
    try:
        type_catalog(filing_type)
    except SplitUploadError:
        return True
    return False


def slot_id_for_name(name: str) -> str:
    token = re.sub(r"[^a-z0-9]+", "_", (name or "").casefold()).strip("_")
    return token or "document"


def _example_description() -> str:
    categories = load_config_payload().get("split", {}).get("categories") or []
    if categories and isinstance(categories[0], dict):
        return str(categories[0].get("description") or "")
    return ""


def _part(
    *,
    name: str,
    document_id: str | None,
    side: SideName,
    slot_id: str | None,
    label: str | None,
    detected_as: str | None,
    page_span: list[dict[str, int]],
    reason: str | None,
) -> dict[str, Any]:
    return {
        "name": name,
        "document_id": document_id,
        "side": side,
        "slot_id": slot_id,
        "label": label,
        "detected_as": detected_as,
        "page_span": page_span,
        "reason": reason,
    }


def _full_span(page_count: int) -> list[dict[str, int]]:
    if page_count < 1:
        return []
    return [{"start": 1, "end": page_count}]


def _runs(page_count: int, used: set[int]) -> list[list[int]]:
    runs: list[list[int]] = []
    current: list[int] = []
    for page in range(1, page_count + 1):
        if page in used:
            if current:
                runs.append(current)
                current = []
            continue
        current.append(page)
    if current:
        runs.append(current)
    return runs


def _labels(value: Sequence[str] | str | None) -> list[str]:
    if not value:
        return []
    if isinstance(value, str):
        items = [value]
    else:
        items = [str(item) for item in value]
    return [item.strip() for item in items if item and item.strip()]


def catalog_parts(
    *,
    name: str,
    document_id: str | None,
    side: Literal["new", "old"],
    filing_type: str,
    page_parts: Mapping[int, Sequence[str]],
    page_count: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    catalog = type_catalog(filing_type)
    mapped = map_slot_pages(catalog, page_parts)
    used: set[int] = set()
    ordered: dict[str, list[int]] = {}
    slot_ids = [slot.id for slot in catalog.slots if slot.id != UNDEFINED_SLOT_ID]
    for slot_id in [*slot_ids, *mapped]:
        if slot_id in ordered or slot_id == UNDEFINED_SLOT_ID:
            continue
        pages = [
            page
            for page in mapped.get(slot_id, [])
            if page not in used and 1 <= page <= page_count
        ]
        if not pages:
            continue
        used.update(pages)
        ordered[slot_id] = pages
    parts: list[dict[str, Any]] = []
    for slot_id, pages in ordered.items():
        slot = resolve_upload_slot(catalog, slot_id)
        label = slot.label if slot else slot_id
        parts.append(
            _part(
                name=name,
                document_id=document_id,
                side=side,
                slot_id=slot_id,
                label=label,
                detected_as=slot_id,
                page_span=page_ranges(pages),
                reason=None,
            )
        )
    uncategorized = [
        _part(
            name=name,
            document_id=document_id,
            side=side,
            slot_id=None,
            label=None,
            detected_as=None,
            page_span=page_ranges(run),
            reason=UNMATCHED_PAGE_REASON,
        )
        for run in _runs(page_count, used)
    ]
    return parts, uncategorized


def table_parts(
    *,
    name: str,
    document_id: str | None,
    side: Literal["new", "old"],
    slots: Sequence[SequenceSlot],
    page_parts: Mapping[int, Sequence[str]],
    page_count: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_name = {slot.doc_name.casefold(): slot for slot in slots}
    pages_for = {slot.doc_name: [] for slot in slots}
    used: set[int] = set()
    normalized = {int(page): labels for page, labels in page_parts.items()}
    for page in range(1, page_count + 1):
        chosen: SequenceSlot | None = None
        for label in _labels(normalized.get(page)):
            slot = by_name.get(label.casefold())
            if slot is not None:
                chosen = slot
                break
        if chosen is None:
            continue
        pages_for[chosen.doc_name].append(page)
        used.add(page)
    parts = [
        _part(
            name=name,
            document_id=document_id,
            side=side,
            slot_id=slot_id_for_name(slot.doc_name),
            label=slot.doc_name,
            detected_as=slot_id_for_name(slot.doc_name),
            page_span=page_ranges(pages_for[slot.doc_name]),
            reason=None,
        )
        for slot in slots
        if pages_for[slot.doc_name]
    ]
    uncategorized = [
        _part(
            name=name,
            document_id=document_id,
            side=side,
            slot_id=None,
            label=None,
            detected_as=None,
            page_span=page_ranges(run),
            reason=UNMATCHED_PAGE_REASON,
        )
        for run in _runs(page_count, used)
    ]
    return parts, uncategorized


def _number_loose_annexures(parts: list[dict[str, Any]]) -> None:
    used = {
        str(part.get("slot_id"))
        for part in parts
        if part.get("side") == "new" and part.get("slot_id")
    }
    number = 1
    for part in parts:
        if part.get("detected_as") not in EXHIBIT_KINDS:
            continue
        while f"annexure_{number}" in used:
            number += 1
        slot_id = f"annexure_{number}"
        part["slot_id"] = slot_id
        part["label"] = f"Annexure {number}"
        used.add(slot_id)
        number += 1


def _echo(document: SplitWeaveDocument) -> dict[str, Any]:
    return {
        "name": document.name,
        "document_id": document.document_id,
        "download_url": document.download_url,
    }


def _whole_file(
    document: SplitWeaveDocument,
    *,
    side: SideName,
    page_count: int,
    reason: str,
    detected_as: str | None = None,
) -> dict[str, Any]:
    return _part(
        name=document.name,
        document_id=document.document_id,
        side=side,
        slot_id=None,
        label=None,
        detected_as=detected_as,
        page_span=_full_span(page_count),
        reason=reason,
    )


def _page_count(pdf_bytes: bytes) -> int:
    from .process_file import pdf_page_count

    return pdf_page_count(pdf_bytes)


async def _weave_one(
    document: SplitWeaveDocument,
    *,
    new_pair: SidePair,
    old_pair: SidePair | None,
    custom_sequence: bool,
    workspace_id: str,
    load_pdf: LoadPdf,
    read_text: ReadText,
    splitter: Splitter,
    load_slots: LoadSlots,
    save_slot_description: SaveDescription,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(side parts, uncategorized parts)`` for one request PDF."""
    try:
        pdf_bytes = await load_pdf(document)
        page_count = _page_count(pdf_bytes)
        text, image_pages = await read_text(pdf_bytes)
        decision = classify_text(
            text,
            new_pair=new_pair,
            old_pair=old_pair,
            image_pages=image_pages,
        )
    except Exception as exc:  # noqa: BLE001 - one bad file must not drop the batch
        logger.warning(
            "split-weave could not read %s: %s",
            document.document_id or document.name,
            type(exc).__name__,
        )
        failed = _whole_file(
            document,
            side="unknown",
            page_count=0,
            reason=FAILED_FILE_REASON,
        )
        return [], [failed]

    if decision.exhibit:
        exhibit = _whole_file(
            document,
            side="new",
            page_count=page_count,
            reason=None,
            detected_as=decision.exhibit,
        )
        return [exhibit], []
    if decision.side == "unknown":
        return [], [
            _whole_file(
                document,
                side="unknown",
                page_count=page_count,
                reason=UNKNOWN_FILE_REASON,
            )
        ]

    pair = new_pair if decision.side == "new" else old_pair
    assert pair is not None
    try:
        if uses_table(custom_sequence, pair.filing_type):
            slots = load_slots(workspace_id, pair.court_type, pair.filing_type)
            if not slots:
                return [], [
                    _whole_file(
                        document,
                        side=decision.side,
                        page_count=page_count,
                        reason=NO_SEQUENCE_REASON,
                    )
                ]
            slots = fill_missing_descriptions(
                slots,
                court_type=pair.court_type,
                filing_type=pair.filing_type,
                example=_example_description(),
                save=lambda doc_name, description: save_slot_description(
                    workspace_id,
                    pair.court_type,
                    pair.filing_type,
                    doc_name,
                    description,
                ),
            )
            call = SplitCall(
                source_name=document.name,
                document_id=document.document_id,
                repair=False,
                categories=tuple((slot.doc_name, slot.description) for slot in slots),
                filing_type=pair.filing_type,
                side=decision.side,
            )
            page_parts = await splitter(pdf_bytes, call)
            return table_parts(
                name=document.name,
                document_id=document.document_id,
                side=decision.side,
                slots=slots,
                page_parts=page_parts,
                page_count=page_count,
            )
        call = SplitCall(
            source_name=document.name,
            document_id=document.document_id,
            repair=True,
            categories=None,
            filing_type=pair.filing_type,
            side=decision.side,
        )
        page_parts = await splitter(pdf_bytes, call)
        return catalog_parts(
            name=document.name,
            document_id=document.document_id,
            side=decision.side,
            filing_type=pair.filing_type,
            page_parts=page_parts,
            page_count=page_count,
        )
    except Exception as exc:  # noqa: BLE001 - one bad file must not drop the batch
        logger.warning(
            "split-weave could not split %s: %s",
            document.document_id or document.name,
            type(exc).__name__,
        )
        return [], [
            _whole_file(
                document,
                side="unknown",
                page_count=page_count,
                reason=FAILED_FILE_REASON,
            )
        ]


async def run_split_weave(
    event: SplitWeaveEvent,
    *,
    load_pdf: LoadPdf | None = None,
    read_text: ReadText | None = None,
    splitter: Splitter | None = None,
    load_slots: LoadSlots | None = None,
    save_slot_description: SaveDescription | None = None,
) -> dict[str, Any]:
    new_pair = SidePair("new", event.new_court_type, event.new_filing_type)
    old_pair = None
    if (event.old_court_type or "").strip() and (event.old_filing_type or "").strip():
        old_pair = SidePair(
            "old",
            event.old_court_type or "",
            event.old_filing_type or "",
        )
    if load_pdf is None:

        async def loader(document: SplitWeaveDocument) -> bytes:
            return await _default_load_pdf(
                document,
                organization_id=event.organization_id,
                workspace_id=event.workspace_id,
            )

    else:
        loader = load_pdf
    reader = read_text or read_opening
    split = splitter or default_splitter
    slots_of = load_slots or load_sequence
    save = save_slot_description or save_description
    workspace_id = (event.workspace_id or "").strip()

    async def one(document: SplitWeaveDocument) -> tuple[list[dict], list[dict]]:
        return await _weave_one(
            document,
            new_pair=new_pair,
            old_pair=old_pair,
            custom_sequence=event.custom_sequence,
            workspace_id=workspace_id,
            load_pdf=loader,
            read_text=reader,
            splitter=split,
            load_slots=slots_of,
            save_slot_description=save,
        )

    results = await asyncio.gather(*(one(document) for document in event.documents))
    new_parts: list[dict[str, Any]] = []
    old_parts: list[dict[str, Any]] = []
    uncategorized: list[dict[str, Any]] = []
    for side_parts, leftover in results:
        for part in side_parts:
            if part["side"] == "old":
                old_parts.append(part)
            else:
                new_parts.append(part)
        uncategorized.extend(leftover)
    _number_loose_annexures(new_parts)
    return {
        "documents": [_echo(document) for document in event.documents],
        "new_parts": new_parts,
        "old_parts": old_parts,
        "uncategorized_parts": uncategorized,
    }


def catalog_split_config() -> SplitConfig:
    block = load_config_payload().get("split") or {}
    return SplitConfig.model_validate(block)


def table_split_config(categories: Sequence[tuple[str, str]]) -> SplitConfig:
    data = catalog_split_config().model_dump()
    data["categories"] = [
        {"name": name, "description": description} for name, description in categories
    ]
    data["configuration_id"] = None
    strategy = data.get("splitting_strategy") or {}
    if isinstance(strategy, dict):
        strategy = dict(strategy)
        strategy["allow_uncategorized"] = "include"
        data["splitting_strategy"] = strategy
    return SplitConfig.model_validate(data)


async def default_splitter(pdf_bytes: bytes, call: SplitCall) -> dict[int, list[str]]:
    """Upload the PDF under a neutral name, then split it.

    The request filename stays on the returned parts. It is not sent as the
    LlamaCloud object name, so the model cannot treat that name as a slot.
    """
    from .clients import get_llama_cloud_client
    from .process_file import _split_page_parts, _upload_slot_pdf

    client = get_llama_cloud_client()
    file_id = await _upload_slot_pdf(
        client,
        filename="document.pdf",
        pdf_bytes=pdf_bytes,
    )
    config = (
        table_split_config(call.categories)
        if call.categories is not None
        else catalog_split_config()
    )
    page_parts, _job_id, _exchange = await _split_page_parts(
        client,
        file_id=file_id,
        split_config=config,
        filename="document.pdf",
    )
    if call.repair:
        from .split_repair import repair_compiled_split

        texts = _page_text(pdf_bytes)
        page_parts, _duplicates = repair_compiled_split(
            page_parts,
            texts,
            page_count=_page_count(pdf_bytes),
        )
    return {int(page): list(labels) for page, labels in page_parts.items()}


def _page_text(pdf_bytes: bytes) -> dict[int, str]:
    import pymupdf

    document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        return {
            index + 1: document[index].get_text() or ""
            for index in range(document.page_count)
        }
    finally:
        document.close()


async def read_opening(pdf_bytes: bytes) -> tuple[str, bool]:
    from .split_ocr import ocr_sparse_pages, pages_with_large_images

    texts = _page_text(pdf_bytes)
    opening = "\n".join(
        texts[page] for page in range(1, OPENING_PAGES + 1) if page in texts
    )
    images = pages_with_large_images(pdf_bytes) & set(range(1, OPENING_PAGES + 1))
    if len(" ".join(opening.split())) < THIN_TEXT_CHARS and texts:
        last = min(OPENING_PAGES, max(texts))
        ocr = await asyncio.to_thread(
            ocr_sparse_pages, pdf_bytes, list(range(1, last + 1))
        )
        opening = (
            opening + "\n" + "\n".join(ocr.get(page, "") for page in range(1, last + 1))
        )
    return opening, bool(images)


async def _default_load_pdf(
    document: SplitWeaveDocument,
    *,
    organization_id: str | None,
    workspace_id: str | None,
) -> bytes:
    from .process_file import FILE_DOWNLOAD_TIMEOUT_S, _require_pdf_bytes
    from .remote_download import download_remote_pdf
    from .source_url import renew_workspace_s3_url

    url = await asyncio.to_thread(
        renew_workspace_s3_url,
        document.download_url,
        organization_id=organization_id,
        workspace_id=workspace_id,
    )
    data = await download_remote_pdf(url, timeout_seconds=FILE_DOWNLOAD_TIMEOUT_S)
    _require_pdf_bytes(data, url)
    return data


class SplitWeaveWorkflow(Workflow):
    @step()
    async def weave(self, event: SplitWeaveEvent, ctx: Context) -> SplitWeaveResult:
        ctx.write_event_to_stream(Status(message="Reading the batch"))
        ctx.write_event_to_stream(Status(message="Splitting the batch"))
        payload = await run_split_weave(event)
        ctx.write_event_to_stream(Status(message="Split weave ready"))
        return SplitWeaveResult.model_validate(payload)


workflow = SplitWeaveWorkflow(timeout=None)
