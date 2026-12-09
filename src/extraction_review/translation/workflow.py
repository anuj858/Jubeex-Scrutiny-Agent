"""One translation job: read, translate, check, and reflow."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import ConfigDict, Field
from workflows import Context, Workflow, step
from workflows.events import Event, StartEvent, StopEvent

from extraction_review.llm import LlmUsage
from extraction_review.remote_download import download_remote_pdf
from extraction_review.s3_artifacts import (
    artifact_bucket,
    get_object_bytes,
    presign_get,
    put_object_bytes,
    upload_step_bytes,
    upload_step_json,
)

from .blocks import (
    pdf_page_size,
    read_typed_blocks,
    text_layer_chars,
    text_layer_is_broken,
)
from .models import (
    FlaggedBlock,
    select_reader,
    select_reader_model,
    select_translator,
)
from .readers import read_positioned_blocks, read_scanned_blocks
from .render import render_english_pdf
from .translate import translate_blocks

PDF_DOWNLOAD_TIMEOUT_S = 120.0
_CACHE_VERSION = "layout6"
_THIN_TEXT_LAYER = 40
READ_MESSAGE = "Reading the source PDF"
TRANSLATE_MESSAGE = "Translating blocks into English"
REFLOW_MESSAGE = "Reflowing the English PDF"

_MEMORY: dict[str, dict[str, Any]] = {}


class Status(Event):
    level: Literal["info", "warning", "error"] = "info"
    message: str


class TranslationEvent(StartEvent):
    model_config = ConfigDict(extra="ignore")

    model_tier: str
    handwritten_or_scanned: bool
    download_url: str
    source_language: str | None = None
    organization_id: str | None = None
    workspace_id: str | None = None
    user_id: str | None = None


class TranslationResult(StopEvent):
    model_tier: str
    handwritten_or_scanned: bool
    reader: str
    reader_model: str
    translator: str
    pdf_url: str | None = None
    flagged_blocks: list[FlaggedBlock] = Field(default_factory=list)
    usage: dict[str, Any] = Field(default_factory=dict)
    cached: bool = False
    page_count: int = 0
    block_count: int = 0
    omitted_block_ids: list[str] = Field(default_factory=list)


def clear_translation_cache() -> None:
    _MEMORY.clear()


def _cache_id(digest: str, model_tier: str, handwritten_or_scanned: bool) -> str:
    flag = "scan" if handwritten_or_scanned else "typed"
    return f"{digest}:{model_tier}:{flag}:{_CACHE_VERSION}"


def _cache_keys(
    digest: str, model_tier: str, handwritten_or_scanned: bool
) -> tuple[str, str]:
    flag = "scan" if handwritten_or_scanned else "typed"
    prefix = f"translation-cache/{digest}/{model_tier}/{flag}/{_CACHE_VERSION}"
    return f"{prefix}/result.json", f"{prefix}/english.pdf"


def load_cached_translation(
    digest: str,
    model_tier: str,
    handwritten_or_scanned: bool,
) -> dict[str, Any] | None:
    found = _MEMORY.get(_cache_id(digest, model_tier, handwritten_or_scanned))
    if found:
        return dict(found)
    meta_key, pdf_key = _cache_keys(digest, model_tier, handwritten_or_scanned)
    raw = get_object_bytes(meta_key)
    if not raw:
        return None
    try:
        meta = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(meta, dict):
        return None
    meta["pdf_url"] = presign_get(pdf_key, filename="english.pdf")
    meta["cached"] = True
    _MEMORY[_cache_id(digest, model_tier, handwritten_or_scanned)] = meta
    return dict(meta)


def store_cached_translation(
    digest: str,
    model_tier: str,
    handwritten_or_scanned: bool,
    record: dict[str, Any],
    pdf: bytes,
) -> str | None:
    meta_key, pdf_key = _cache_keys(digest, model_tier, handwritten_or_scanned)
    pdf_url = put_object_bytes(
        pdf_key,
        pdf,
        content_type="application/pdf",
        download_name="english.pdf",
    )
    if artifact_bucket() and not pdf_url:
        return None
    meta = {key: value for key, value in record.items() if key != "pdf_bytes"}
    meta["pdf_key"] = pdf_key
    meta["cached"] = True
    put_object_bytes(
        meta_key,
        json.dumps(meta, ensure_ascii=False).encode("utf-8"),
        content_type="application/json",
        download_name="result.json",
    )
    saved = dict(meta)
    saved["pdf_url"] = pdf_url
    _MEMORY[_cache_id(digest, model_tier, handwritten_or_scanned)] = saved
    return pdf_url


def _result_from_cache(cached: dict[str, Any]) -> TranslationResult:
    flagged = [
        FlaggedBlock.model_validate(item)
        for item in (cached.get("flagged_blocks") or [])
        if isinstance(item, dict)
    ]
    usage = cached.get("usage") if isinstance(cached.get("usage"), dict) else {}
    return TranslationResult(
        model_tier=str(cached.get("model_tier") or ""),
        handwritten_or_scanned=bool(cached.get("handwritten_or_scanned")),
        reader=str(cached.get("reader") or ""),
        reader_model=str(cached.get("reader_model") or ""),
        translator=str(cached.get("translator") or ""),
        pdf_url=cached.get("pdf_url"),
        flagged_blocks=flagged,
        usage=usage,
        cached=True,
        page_count=int(cached.get("page_count") or 0),
        block_count=int(cached.get("block_count") or 0),
        omitted_block_ids=list(cached.get("omitted_block_ids") or []),
    )


class TranslationWorkflow(Workflow):
    """Read a PDF, translate its blocks, and write an English PDF."""

    @step
    async def translate_document(
        self,
        event: TranslationEvent,
        ctx: Context,
    ) -> TranslationResult:
        ctx.write_event_to_stream(Status(message=READ_MESSAGE))
        pdf = await download_remote_pdf(
            event.download_url,
            timeout_seconds=PDF_DOWNLOAD_TIMEOUT_S,
        )
        digest = hashlib.sha256(pdf).hexdigest()
        cached = load_cached_translation(
            digest,
            event.model_tier,
            event.handwritten_or_scanned,
        )
        if cached:
            return _result_from_cache(cached)

        width, height, page_count = pdf_page_size(pdf)
        reader = select_reader(event.handwritten_or_scanned, event.model_tier)
        reader_model = select_reader_model(
            event.handwritten_or_scanned, event.model_tier
        )
        translator = select_translator(event.model_tier)
        reader_usage = LlmUsage(model=reader_model)
        reader_pages = page_count
        # A scan, or a typed file whose text layer is not the printed letters,
        # is read from the page image. The English copy is a new document.
        if event.handwritten_or_scanned and text_layer_chars(pdf) < _THIN_TEXT_LAYER:
            positioned = read_positioned_blocks(pdf)
        elif not event.handwritten_or_scanned and text_layer_is_broken(pdf):
            # The letters on the page are not the characters in the text layer.
            positioned = read_positioned_blocks(pdf, extra_langs=("kat",))
        else:
            positioned = []
        if positioned:
            blocks = positioned
            reader = "tesseract"
            reader_model = "tesseract"
            reader_usage = LlmUsage(model="tesseract")
        elif event.handwritten_or_scanned:
            blocks, reader_pages, reader_usage = await read_scanned_blocks(
                pdf,
                model_tier=event.model_tier,
                source_language=event.source_language,
            )
        else:
            blocks = read_typed_blocks(pdf)
        ctx.write_event_to_stream(Status(message=TRANSLATE_MESSAGE))
        _blocks, flagged, usage = await translate_blocks(blocks, model=translator)
        usage["reader_pages"] = reader_pages
        usage["reader_prompt_tokens"] = reader_usage.prompt_tokens
        usage["reader_completion_tokens"] = reader_usage.completion_tokens
        if reader_usage.cost_usd is not None or usage.get("cost_usd") is not None:
            usage["cost_usd"] = (usage.get("cost_usd") or 0.0) + (
                reader_usage.cost_usd or 0.0
            )
        omitted = {item.id for item in flagged}
        kept = [block for block in blocks if block.id not in omitted]
        ctx.write_event_to_stream(Status(message=REFLOW_MESSAGE))
        english_pdf = render_english_pdf(kept, width=width, height=height)
        upload_step_json(
            "translation_blocks",
            {
                "document_id": digest,
                "blocks": [block.model_dump(mode="json") for block in blocks],
            },
            organization_id=event.organization_id,
            workspace_id=event.workspace_id,
        )
        upload_step_json(
            "translation_review",
            {
                "document_id": digest,
                "flagged_blocks": [item.model_dump(mode="json") for item in flagged],
            },
            organization_id=event.organization_id,
            workspace_id=event.workspace_id,
        )
        uploaded = upload_step_bytes(
            "translation_pdf",
            english_pdf,
            content_type="application/pdf",
            suffix=".pdf",
            filename_stem=digest,
            organization_id=event.organization_id,
            workspace_id=event.workspace_id,
        )
        pdf_url = uploaded.get("url") if uploaded else None
        record = {
            "model_tier": event.model_tier,
            "handwritten_or_scanned": event.handwritten_or_scanned,
            "reader": reader,
            "reader_model": reader_model,
            "translator": translator,
            "flagged_blocks": [item.model_dump(mode="json") for item in flagged],
            "usage": usage,
            "page_count": page_count,
            "block_count": len(blocks),
            "omitted_block_ids": [item.id for item in flagged],
        }
        cached_url = store_cached_translation(
            digest,
            event.model_tier,
            event.handwritten_or_scanned,
            record,
            english_pdf,
        )
        return TranslationResult(
            model_tier=event.model_tier,
            handwritten_or_scanned=event.handwritten_or_scanned,
            reader=reader,
            reader_model=reader_model,
            translator=translator,
            pdf_url=pdf_url or cached_url,
            flagged_blocks=flagged,
            usage=usage,
            cached=False,
            page_count=page_count,
            block_count=len(blocks),
            omitted_block_ids=[item.id for item in flagged],
        )


workflow = TranslationWorkflow(timeout=None)
