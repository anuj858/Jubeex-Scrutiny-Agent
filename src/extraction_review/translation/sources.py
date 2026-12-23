"""The read layer: exact source characters for every page.

A usable text layer is read as text. A scan, a photo, handwriting, or a
broken font is read with Google Cloud Vision, then Mistral OCR, then
Tesseract. The PDF itself decides which path; the request does not.
Jev checks pages in order and stops at the first scan. If any page needs
OCR, the whole file uses the scan path, so one typed page cannot sit
between two scans with a different layout.
"""

from __future__ import annotations

import asyncio
import logging
import re

import httpx
import pymupdf

from extraction_review.llm import LlmUsage

from .blocks import (
    open_pdf,
    page_text_lines,
)
from .models import (
    PYMUPDF_READER,
    Block,
    select_reader,
    select_reader_model,
)
from .page_model import SourceLine, SourcePage
from .read_mode import page_ocr_flags
from .readers import read_positioned_blocks, read_scanned_blocks
from .vision_ocr import (
    GOOGLE_VISION_READER,
    VisionUnavailableError,
    vision_page_lines,
)

logger = logging.getLogger(__name__)

VISION_DPI = 200
LAYOUT_DPI = 150
_VISION_CONCURRENCY = 4
# Markdown image placeholders and bold markers from the scan readers.
_READER_MARKUP = re.compile(r"!\[[^\]]*\]\([^)]*\)|\*\*|__")


class SourceRead:
    def __init__(
        self,
        pages: list[SourcePage],
        *,
        reader: str,
        reader_model: str,
        usage: LlmUsage,
        reader_pages: int,
        from_text_layer: bool,
        ocr_pages: list[bool] | None = None,
    ) -> None:
        self.pages = pages
        self.reader = reader
        self.reader_model = reader_model
        self.usage = usage
        self.reader_pages = reader_pages
        self.from_text_layer = from_text_layer
        self.ocr_pages = (
            ocr_pages
            if ocr_pages is not None
            else [not from_text_layer] * len(pages)
        )


def page_image(
    page: pymupdf.Page, dpi: int, *, jpeg: bool = False
) -> tuple[bytes, float]:
    """The page as an image and its pixels per PDF point."""
    scale = dpi / 72.0
    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
    if jpeg:
        return pixmap.tobytes("jpeg", jpg_quality=82), scale
    return pixmap.tobytes("png"), scale


def page_sizes(pdf: bytes) -> list[tuple[float, float]]:
    document = open_pdf(pdf)
    try:
        return [(float(page.rect.width), float(page.rect.height)) for page in document]
    finally:
        document.close()


async def read_source_pages(
    pdf: bytes,
    *,
    model_tier: str,
    source_language: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> SourceRead:
    ocr_flags, detect_usage = await page_ocr_flags(pdf, client=client)
    if any(ocr_flags) and not all(ocr_flags):
        logger.info(
            "Jev marked pages %s; reading the whole file as a scan",
            ocr_flags,
        )
        ocr_flags = [True] * len(ocr_flags)
    pages = _text_layer_pages(pdf)
    usage = detect_usage
    reader = PYMUPDF_READER
    reader_model = PYMUPDF_READER
    reader_pages = 0
    if any(ocr_flags):
        ocr_indexes = [index for index, flag in enumerate(ocr_flags) if flag]
        ocr_pages, ocr_reader, ocr_model, ocr_usage, reader_pages = await _read_ocr_pages(
            pdf,
            ocr_indexes,
            model_tier=model_tier,
            source_language=source_language,
            client=client,
        )
        for index, page in ocr_pages.items():
            pages[index] = page
        reader = ocr_reader
        reader_model = ocr_model
        usage = detect_usage.plus(ocr_usage)
    return SourceRead(
        pages,
        reader=reader,
        reader_model=reader_model,
        usage=usage,
        reader_pages=reader_pages,
        from_text_layer=not any(ocr_flags),
        ocr_pages=ocr_flags,
    )


async def _read_ocr_pages(
    pdf: bytes,
    indexes: list[int],
    *,
    model_tier: str,
    source_language: str | None,
    client: httpx.AsyncClient | None,
) -> tuple[dict[int, SourcePage], str, str, LlmUsage, int]:
    """OCR only the pages Jev marked, and put them back on their original numbers."""
    part = _pdf_of_pages(pdf, indexes)
    try:
        pages = await _vision_pages(part, source_language=source_language, client=client)
        found = {
            indexes[page.page - 1]: _renumber(page, indexes[page.page - 1] + 1)
            for page in pages
        }
        return found, GOOGLE_VISION_READER, GOOGLE_VISION_READER, LlmUsage(model=GOOGLE_VISION_READER), len(indexes)
    except VisionUnavailableError as exc:
        logger.warning("Cloud Vision unavailable (%s); using the tier scan reader", exc)
    try:
        blocks, reader_pages, usage = await read_scanned_blocks(
            part,
            model_tier=model_tier,
            source_language=source_language,
            client=client,
        )
        sizes = page_sizes(part)
        pages = _pages_from_blocks(blocks, sizes, reader=select_reader(True, model_tier))
        found = {
            indexes[page.page - 1]: _renumber(page, indexes[page.page - 1] + 1)
            for page in pages
        }
        return found, select_reader(True, model_tier), select_reader_model(True, model_tier), usage, reader_pages
    except Exception as exc:
        logger.warning(
            "Scan reader failed (%s: %s); trying Tesseract", type(exc).__name__, exc
        )
        blocks = await asyncio.to_thread(read_positioned_blocks, part)
        if not blocks:
            raise RuntimeError("No reader could read this PDF") from exc
        sizes = page_sizes(part)
        pages = _pages_from_blocks(blocks, sizes, reader="tesseract")
        found = {
            indexes[page.page - 1]: _renumber(page, indexes[page.page - 1] + 1)
            for page in pages
        }
        return found, "tesseract", "tesseract", LlmUsage(model="tesseract"), len(indexes)


def _pdf_of_pages(pdf: bytes, indexes: list[int]) -> bytes:
    source = open_pdf(pdf)
    output = pymupdf.open()
    try:
        for index in indexes:
            output.insert_pdf(source, from_page=index, to_page=index)
        return output.tobytes()
    finally:
        source.close()
        output.close()


def _renumber(page: SourcePage, number: int) -> SourcePage:
    page.page = number
    for line in page.lines:
        line.page = number
    return page


def _text_layer_pages(pdf: bytes) -> list[SourcePage]:
    document = open_pdf(pdf)
    try:
        pages: list[SourcePage] = []
        for index, page in enumerate(document, start=1):
            lines = [
                SourceLine(
                    page=index,
                    text=str(line["text"]),
                    bbox=[round(float(value), 1) for value in tuple(line["bbox"])[:4]],
                    size=float(line["size"]) if line.get("size") else None,
                    bold=bool(line.get("bold")),
                )
                for line in page_text_lines(page)
            ]
            lines.sort(
                key=lambda line: ((line.bbox or [0, 0])[1], (line.bbox or [0])[0])
            )
            pages.append(
                SourcePage(
                    page=index,
                    width=float(page.rect.width),
                    height=float(page.rect.height),
                    reader=PYMUPDF_READER,
                    lines=lines,
                )
            )
        return pages
    finally:
        document.close()


async def _vision_pages(
    pdf: bytes,
    *,
    source_language: str | None,
    client: httpx.AsyncClient | None,
) -> list[SourcePage]:
    document = open_pdf(pdf)
    try:
        images = [
            (
                index,
                float(page.rect.width),
                float(page.rect.height),
                *page_image(page, VISION_DPI),
            )
            for index, page in enumerate(document, start=1)
        ]
    finally:
        document.close()
    gate = asyncio.Semaphore(_VISION_CONCURRENCY)

    async def one(item: tuple[int, float, float, bytes, float]) -> SourcePage:
        index, width, height, png, scale = item
        async with gate:
            lines = await vision_page_lines(
                png,
                page=index,
                scale=scale,
                source_language=source_language,
                client=client,
            )
        return SourcePage(
            page=index,
            width=width,
            height=height,
            reader=GOOGLE_VISION_READER,
            lines=lines,
        )

    return list(await asyncio.gather(*(one(item) for item in images)))


def _pages_from_blocks(
    blocks: list[Block],
    sizes: list[tuple[float, float]],
    *,
    reader: str,
) -> list[SourcePage]:
    pages = [
        SourcePage(page=index, width=width, height=height, reader=reader)
        for index, (width, height) in enumerate(sizes, start=1)
    ]
    for block in blocks:
        if block.page < 1 or block.page > len(pages):
            continue
        texts = (
            [" | ".join(row) for row in block.rows]
            if block.rows
            else [part for part in block.source.split("\n") if part.strip()]
        )
        for text in texts:
            cleaned = " ".join(_READER_MARKUP.sub(" ", text).split())
            if cleaned:
                pages[block.page - 1].lines.append(
                    SourceLine(page=block.page, text=cleaned, bbox=block.bbox)
                )
    return pages
