"""The read layer: exact source characters for every page.

A text layer is free, including one the user left unmarked. OCR runs only when
handwritten_or_scanned is true: Google Cloud Vision, then the tier's scan
reader (Mistral OCR for low, Sarvam Parse for high), then Tesseract.
"""

from __future__ import annotations

import asyncio
import logging
import re

import httpx
import pymupdf

from extraction_review.llm import LlmUsage

from .blocks import (
    NoTextLayerError,
    open_pdf,
    page_text_lines,
    text_layer_chars,
)
from .models import (
    PYMUPDF_READER,
    Block,
    select_reader,
    select_reader_model,
)
from .page_model import SourceLine, SourcePage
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
_MIN_TYPED_CHARS = 8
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
    ) -> None:
        self.pages = pages
        self.reader = reader
        self.reader_model = reader_model
        self.usage = usage
        self.reader_pages = reader_pages
        self.from_text_layer = from_text_layer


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


def needs_ocr(pdf: bytes, *, handwritten_or_scanned: bool) -> bool:
    """OCR only when the caller says the PDF is scanned or handwritten."""
    del pdf
    return handwritten_or_scanned


async def read_source_pages(
    pdf: bytes,
    *,
    handwritten_or_scanned: bool,
    model_tier: str,
    source_language: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> SourceRead:
    sizes = page_sizes(pdf)
    if not needs_ocr(pdf, handwritten_or_scanned=handwritten_or_scanned):
        if text_layer_chars(pdf) < _MIN_TYPED_CHARS:
            raise NoTextLayerError
        return SourceRead(
            _text_layer_pages(pdf),
            reader=PYMUPDF_READER,
            reader_model=PYMUPDF_READER,
            usage=LlmUsage(model=PYMUPDF_READER),
            reader_pages=len(sizes),
            from_text_layer=True,
        )
    try:
        pages = await _vision_pages(pdf, source_language=source_language, client=client)
        return SourceRead(
            pages,
            reader=GOOGLE_VISION_READER,
            reader_model=GOOGLE_VISION_READER,
            usage=LlmUsage(model=GOOGLE_VISION_READER),
            reader_pages=len(sizes),
            from_text_layer=False,
        )
    except VisionUnavailableError as exc:
        logger.warning("Cloud Vision unavailable (%s); using the tier scan reader", exc)
    try:
        blocks, reader_pages, usage = await read_scanned_blocks(
            pdf,
            model_tier=model_tier,
            source_language=source_language,
            client=client,
        )
        return SourceRead(
            _pages_from_blocks(blocks, sizes, reader=select_reader(True, model_tier)),
            reader=select_reader(True, model_tier),
            reader_model=select_reader_model(True, model_tier),
            usage=usage,
            reader_pages=reader_pages,
            from_text_layer=False,
        )
    except Exception as exc:
        logger.warning(
            "Scan reader failed (%s: %s); trying Tesseract", type(exc).__name__, exc
        )
        extra = () if handwritten_or_scanned else ("kat",)
        blocks = await asyncio.to_thread(read_positioned_blocks, pdf, extra_langs=extra)
        if not blocks:
            raise RuntimeError("No reader could read this PDF") from exc
        return SourceRead(
            _pages_from_blocks(blocks, sizes, reader="tesseract"),
            reader="tesseract",
            reader_model="tesseract",
            usage=LlmUsage(model="tesseract"),
            reader_pages=len(sizes),
            from_text_layer=False,
        )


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
