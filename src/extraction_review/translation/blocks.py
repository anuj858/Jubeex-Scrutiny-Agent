"""PDF text-layer helpers for the read layer.

A page with no text layer fails; the caller must resubmit with
handwritten_or_scanned true. A noisy text layer is still used when that
flag is false.
"""

from __future__ import annotations

import statistics
from typing import Any

import pymupdf

from .models import Block, BlockType, rows_text

NO_TEXT_LAYER = "This PDF has no text layer. Resubmit with handwritten_or_scanned true."


class NoTextLayerError(RuntimeError):
    """Typed path found no extractable text. Do not switch to a scan reader."""

    def __init__(self) -> None:
        super().__init__(NO_TEXT_LAYER)


def open_pdf(pdf: bytes) -> pymupdf.Document:
    try:
        document = pymupdf.open(stream=pdf, filetype="pdf")
    except Exception as exc:
        raise RuntimeError("The file is not a readable PDF") from exc
    if document.page_count < 1:
        document.close()
        raise RuntimeError("The PDF has no pages")
    return document


def text_layer_is_broken(pdf: bytes) -> bool:
    """True when the text layer is font garbage rather than real letters."""
    document = open_pdf(pdf)
    try:
        text = "".join((page.get_text("text") or "") for page in document)
    finally:
        document.close()
    if len(text) < 80:
        return False
    noise = sum(1 for char in text if char in "^\\~`|")
    return noise >= 20 or noise / len(text) > 0.02


def text_layer_chars(pdf: bytes) -> int:
    document = open_pdf(pdf)
    try:
        return sum(
            sum(1 for char in (page.get_text("text") or "") if char.isalnum())
            for page in document
        )
    finally:
        document.close()


def page_text_lines(page: pymupdf.Page) -> list[dict[str, Any]]:
    """Text-layer lines with text, size, bbox, and bold."""
    raw = page.get_text("dict") or {}
    lines: list[dict[str, Any]] = []
    for block in raw.get("blocks") or []:
        if block.get("type") != 0:
            continue
        for line in block.get("lines") or []:
            spans = [
                span
                for span in (line.get("spans") or [])
                if str(span.get("text") or "").strip()
            ]
            if not spans:
                continue
            text = " ".join(str(span.get("text") or "").strip() for span in spans)
            text = " ".join(text.split())
            if not text or not any(char.isalnum() for char in text):
                continue
            bbox = tuple(line.get("bbox") or spans[0].get("bbox") or (0, 0, 0, 0))
            size = max(float(span.get("size") or 0) for span in spans)
            flags = max(int(span.get("flags") or 0) for span in spans)
            lines.append(
                {
                    "text": text,
                    "size": size,
                    "bbox": bbox,
                    "spans": spans,
                    "bold": bool(flags & 16),
                }
            )
    return lines


def _horizontal_align(bbox: list[float], page_width: float) -> str:
    left = float(bbox[0])
    right = page_width - float(bbox[2])
    if left > 90 and right < 72 and left > right + 36:
        return "right"
    if left > 70 and right > 70 and abs(left - right) < 40:
        return "center"
    return "left"


def _style(lines: list[dict[str, Any]], page_width: float) -> dict[str, Any]:
    boxes = [tuple(line["bbox"])[:4] for line in lines]
    bbox = [
        min(float(box[0]) for box in boxes),
        min(float(box[1]) for box in boxes),
        max(float(box[2]) for box in boxes),
        max(float(box[3]) for box in boxes),
    ]
    covers = [
        [float(box[0]), float(box[1]), float(box[2]), float(box[3])] for box in boxes
    ]
    sizes = [float(line["size"]) for line in lines if line.get("size")]
    align = _horizontal_align(bbox, page_width)
    if len(lines) > 1 and bbox[2] - bbox[0] > page_width * 0.62 and align == "left":
        align = "justify"
    font_size = statistics.median(sizes) if sizes else None
    bold_count = sum(1 for line in lines if line.get("bold"))
    return {
        "bbox": [round(value, 2) for value in bbox],
        "covers": [[round(value, 2) for value in cover] for cover in covers],
        "bold": bold_count * 2 >= len(lines),
        "font_size": round(font_size, 2) if font_size else None,
        "align": align,
    }


def placed_block(
    lines: list[dict[str, Any]],
    *,
    page_number: int,
    page_width: float,
    block_type: BlockType = "paragraph",
    level: int | None = None,
    ordered: bool | None = None,
    rows: list[list[str]] | None = None,
) -> Block:
    source = " ".join(str(line.get("text") or "") for line in lines).strip()
    if rows:
        source = rows_text(rows)
    return Block(
        id="",
        page=page_number,
        type=block_type,
        level=level,
        ordered=ordered,
        source=source,
        rows=rows,
        **_style(lines, page_width),
    )
