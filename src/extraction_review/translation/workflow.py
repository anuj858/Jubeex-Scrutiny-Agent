"""One translation job: read, rebuild the layout, translate, check, and render.

Layers, cheapest that is still exact at each step:
- read: a usable text layer, otherwise Google Cloud Vision, then Mistral OCR,
  then Tesseract. The PDF decides. A broken font is not treated as text.
- handwriting (scanned or handwritten jobs): Gemini Flash finds the filled-in
  blanks and reads each zoomed crop until two reads agree; a word no two reads
  agree on is written [illegible] and listed for review.
- layout: Gemini Flash turns the page image and the read lines into
  source-language elements; code rejects any number it did not read. A typed
  text layer is used as it stands, unless any page in the file needs OCR.
- translate: one whole-file call says what the document is and what
  it says. DeepSeek (low) or Gemini (high) then reads that note, the
  two neighbouring paragraphs, and each complete sentence before
  translating. A failed check is retried once.
- suggestions: one call finds every legally material ambiguity that the
  whole file still leaves open. The English PDF keeps the translator's wording.
- render: print HTML through Chromium for the PDF.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from typing import Any, Literal

from pydantic import ConfigDict, Field, field_validator, model_validator
from workflows import Context, Workflow, step
from workflows.events import Event, StartEvent, StopEvent

from extraction_review.billing import meter as credit_meter
from extraction_review.llm import LlmUsage
from extraction_review.remote_download import download_remote_pdf
from extraction_review.s3_artifacts import upload_step_bytes, upload_step_json

from .blocks import open_pdf
from .glossary import refresh_wordbank
from .handwriting import Fill, fills_note, page_fills, unagreed
from .html_render import document_html
from .layout import (
    layout_pages,
    page_can_skip_handwriting,
    page_from_typed_page,
    review_page,
)
from .models import FlaggedBlock, select_translator
from .page_model import (
    PageModel,
    add_true_copy_line,
    apply_continuations,
    assign_element_ids,
)
from .render import html_page_images, render_pdf
from .sources import LAYOUT_DPI, page_image, read_source_pages
from .suggestions import VerdictSuggestion, find_verdict_suggestions
from .translate import document_language, translate_pages

logger = logging.getLogger(__name__)

PDF_DOWNLOAD_TIMEOUT_S = 120.0
_HANDWRITING_PAGES = 3
READ_MESSAGE = "Reading the source PDF"
LAYOUT_MESSAGE = "Rebuilding the page layout"
TRANSLATE_MESSAGE = "Translating the document into English"
REFLOW_MESSAGE = "Reflowing the English PDF"
PDF_MIME = "application/pdf"


class Status(Event):
    level: Literal["info", "warning", "error"] = "info"
    message: str


class TranslationEvent(StartEvent):
    model_config = ConfigDict(extra="ignore")

    model_tier: str
    download_url: str
    organization_id: str = Field(min_length=1)
    translation_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    translated: bool = True
    team_id: str | None = None

    @field_validator("organization_id", "translation_id", "user_id", mode="before")
    @classmethod
    def _required_id(cls, value: object) -> str:
        if isinstance(value, str):
            text = value.strip()
            if text:
                return text
        raise ValueError("organization_id, translation_id and user_id are required")

    @model_validator(mode="after")
    def _require_ids(self) -> TranslationEvent:
        if not self.organization_id:
            raise ValueError("organization_id is required")
        if not self.translation_id:
            raise ValueError("translation_id is required")
        if not self.user_id:
            raise ValueError("user_id is required")
        return self


class TranslationResult(StopEvent):
    model_tier: str
    handwritten_or_scanned: bool
    reader: str
    reader_model: str
    translator: str
    pdf_url: str | None = None
    docx_url: str | None = None
    renderer: str = ""
    flagged_blocks: list[FlaggedBlock] = Field(default_factory=list)
    usage: dict[str, Any] = Field(default_factory=dict)
    suggestions: list[VerdictSuggestion] = Field(default_factory=list)
    page_count: int = 0
    block_count: int = 0
    omitted_block_ids: list[str] = Field(default_factory=list)


def layout_images(pdf: bytes) -> list[bytes]:
    document = open_pdf(pdf)
    try:
        return [page_image(page, LAYOUT_DPI, jpeg=True)[0] for page in document]
    finally:
        document.close()


async def visual_review(
    pages: list[PageModel], source_images: list[bytes]
) -> tuple[dict[int, list[str]], LlmUsage]:
    """Compare a rendered English page with its source. The job does not call this."""
    usage = LlmUsage(model="")
    found: dict[int, list[str]] = {}
    try:
        rendered = await html_page_images(document_html(pages))
    except Exception as exc:  # noqa: BLE001 - the review is advisory
        logger.warning("visual review skipped: %s", exc)
        return found, usage
    if len(rendered) != len(pages):
        return found, usage
    results = await asyncio.gather(
        *(
            review_page(source, english)
            for source, english in zip(source_images, rendered, strict=True)
        )
    )
    for page, (issues, call_usage) in zip(pages, results, strict=True):
        usage = usage.plus(call_usage)
        if issues:
            found[page.page] = issues
    return found, usage


async def read_fills(
    pdf: bytes,
    images: list[bytes],
    *,
    skip: list[bool] | None = None,
) -> tuple[list[list[Fill]], LlmUsage]:
    """Handwritten fills on the pages that are not printed prose."""
    document = open_pdf(pdf)
    gate = asyncio.Semaphore(_HANDWRITING_PAGES)
    skipped = skip or [False] * len(images)

    async def one(page: Any, image: bytes, leave: bool) -> tuple[list[Fill], LlmUsage]:
        if leave:
            return [], LlmUsage(model="handwriting")
        async with gate:
            return await page_fills(page, image)

    try:
        results = await asyncio.gather(
            *(
                one(page, image, leave)
                for page, image, leave in zip(
                    list(document), images, skipped, strict=True
                )
            )
        )
    finally:
        document.close()
    usage = LlmUsage(model="handwriting")
    for _fills, page_usage in results:
        usage = usage.plus(page_usage)
    return [fills for fills, _usage in results], usage


def _add_cost(usage: dict[str, Any], name: str, extra: LlmUsage) -> None:
    usage[f"{name}_prompt_tokens"] = extra.prompt_tokens
    usage[f"{name}_completion_tokens"] = extra.completion_tokens
    usage[f"{name}_cost_usd"] = extra.cost_usd
    if extra.cost_usd is not None or usage.get("cost_usd") is not None:
        usage["cost_usd"] = (usage.get("cost_usd") or 0.0) + (extra.cost_usd or 0.0)


class TranslationWorkflow(Workflow):
    """Read a PDF, rebuild its pages, translate them, and write the English PDF."""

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
        from extraction_review.process_file import pdf_page_count

        translation_credit = await credit_meter.begin(
            "translation", pdf_page_count(pdf), event.translation_id
        )
        translator = select_translator(event.model_tier)
        source = await read_source_pages(
            pdf,
            model_tier=event.model_tier,
        )
        ocr_flags = list(source.ocr_pages)
        scanned = any(ocr_flags)

        ctx.write_event_to_stream(Status(message=LAYOUT_MESSAGE))
        images = layout_images(pdf)
        fills: list[list[Fill]] = [[] for _ in images]
        handwriting_usage = LlmUsage(model="handwriting")
        rejected: dict[int, list[str]] = {}
        layout_usage = LlmUsage(model="text-layer")
        built: list[PageModel | None] = [None] * len(source.pages)
        document = open_pdf(pdf)
        try:
            for index, source_page in enumerate(source.pages):
                if not ocr_flags[index]:
                    built[index] = page_from_typed_page(source_page, document[index])
            if scanned:
                skip = [
                    (not flag) or page_can_skip_handwriting(page, document[index])
                    for index, (page, flag) in enumerate(
                        zip(source.pages, ocr_flags, strict=True)
                    )
                ]
                logger.info("handwriting skipped: %s", skip)
                fills, handwriting_usage = await read_fills(pdf, images, skip=skip)
        finally:
            document.close()
        if scanned:
            subset = [
                page for page, flag in zip(source.pages, ocr_flags, strict=True) if flag
            ]
            subset_images = [
                image for image, flag in zip(images, ocr_flags, strict=True) if flag
            ]
            subset_fills = [
                found for found, flag in zip(fills, ocr_flags, strict=True) if flag
            ]
            laid, layout_usage, rejected = await layout_pages(
                subset,
                subset_images,
                hints=[fills_note(found) for found in subset_fills],
            )
            cursor = 0
            for index, flag in enumerate(ocr_flags):
                if flag:
                    built[index] = laid[cursor]
                    cursor += 1
        pages = [page for page in built if page is not None]
        for page, found in zip(pages, fills, strict=False):
            page.unverified.extend(unagreed(found))
        apply_continuations(pages)
        logger.info(
            "page continuation: %s",
            [(page.page, page.continues_previous) for page in pages],
        )
        logger.info("page ocr: %s", ocr_flags)
        assign_element_ids(pages)

        ctx.write_event_to_stream(Status(message=TRANSLATE_MESSAGE))
        refresh_wordbank()
        language = document_language([page.text for page in source.pages])
        logger.info("document language: %s", language or "unknown")
        pages, flagged, usage, _locked_terms = await translate_pages(
            pages,
            model=translator,
            source_language=language,
            organization_id=event.organization_id,
        )
        suggestions, suggestion_usage = await find_verdict_suggestions(
            pages,
            model=translator,
            source_language=language,
        )
        element_count = sum(len(page.elements) for page in pages)
        add_true_copy_line(pages, translated=event.translated)
        usage["reader_pages"] = source.reader_pages
        _add_cost(usage, "reader", source.usage)
        _add_cost(usage, "layout", layout_usage)
        _add_cost(usage, "handwriting", handwriting_usage)
        _add_cost(usage, "suggestions", suggestion_usage)

        ctx.write_event_to_stream(Status(message=REFLOW_MESSAGE))
        english_pdf, renderer = await render_pdf(pages)
        # The PDF is finished. A later image comparison would not change a word
        # of it, so the high tier does not pay for that pass.
        visual: dict[int, list[str]] = {}

        upload_step_json(
            "translation_blocks",
            {
                "document_id": digest,
                "reader": source.reader,
                "pages": [page.model_dump(mode="json") for page in pages],
            },
            organization_id=event.organization_id,
            translation_id=event.translation_id,
            user_id=event.user_id,
        )
        upload_step_json(
            "translation_review",
            {
                "document_id": digest,
                "flagged_blocks": [item.model_dump(mode="json") for item in flagged],
                "layout_rejected": {
                    str(page): items for page, items in rejected.items()
                },
                "unverified": {
                    str(page.page): page.unverified for page in pages if page.unverified
                },
                "skipped": {
                    str(page.page): page.skipped for page in pages if page.skipped
                },
                "handwriting": {
                    str(index): [fill.model_dump(mode="json") for fill in found]
                    for index, found in enumerate(fills, start=1)
                    if found
                },
                "visual_review": {str(page): items for page, items in visual.items()},
                "suggestions": [item.model_dump(mode="json") for item in suggestions],
            },
            organization_id=event.organization_id,
            translation_id=event.translation_id,
            user_id=event.user_id,
        )
        uploaded_pdf = upload_step_bytes(
            "translation_pdf",
            english_pdf,
            content_type=PDF_MIME,
            suffix=".pdf",
            filename_stem=digest,
            organization_id=event.organization_id,
            translation_id=event.translation_id,
            user_id=event.user_id,
        )
        await credit_meter.complete(translation_credit)
        return TranslationResult(
            model_tier=event.model_tier,
            handwritten_or_scanned=scanned,
            reader=source.reader,
            reader_model=source.reader_model,
            translator=translator,
            pdf_url=(uploaded_pdf or {}).get("url"),
            docx_url=None,
            renderer=renderer,
            flagged_blocks=flagged,
            usage=usage,
            suggestions=suggestions,
            page_count=len(pages),
            block_count=element_count,
            omitted_block_ids=[item.id for item in flagged],
        )


workflow = TranslationWorkflow(timeout=None)
