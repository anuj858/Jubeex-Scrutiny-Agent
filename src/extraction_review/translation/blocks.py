"""Typed-page blocks from the PyMuPDF text layer.

A larger font on the page becomes a heading. A bullet or number marker becomes
a list item. A grid of aligned cells becomes a table. A page with no real text
layer fails; the caller must resubmit with handwritten_or_scanned true.
"""

from __future__ import annotations

import re
import statistics
from typing import Any

import pymupdf

from .models import Block, BlockType, assign_block_ids, rows_text

NO_TEXT_LAYER = "This PDF has no text layer. Resubmit with handwritten_or_scanned true."
_MIN_TEXT_CHARS = 8
_HEADING_RATIO = 1.18
_LEVEL_ONE_RATIO = 1.45
_COLUMN_GAP = 36.0
_ALIGN_TOLERANCE = 14.0

_ORDERED_MARKER = re.compile(
    r"^(?:(?P<plain>\d{1,3})[.)]|[\(\[](?P<wrapped>\d{1,3}|[a-zA-Z])[\)\]])\s+\S"
)
_BULLET_MARKER = re.compile(
    r"^(?:[\u2022\u2023\u25E6\u2043\u2219\u25AA\u25CF•●▪◦‣∙]|\*\s+|-\s+|–\s+|—\s+)\S"
)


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


def pdf_page_size(pdf: bytes) -> tuple[float, float, int]:
    document = open_pdf(pdf)
    try:
        page = document[0]
        return float(page.rect.width), float(page.rect.height), int(document.page_count)
    finally:
        document.close()


def read_typed_blocks(pdf: bytes) -> list[Block]:
    document = open_pdf(pdf)
    try:
        blocks: list[Block] = []
        characters = 0
        for index, page in enumerate(document, start=1):
            plain = page.get_text("text") or ""
            characters += sum(1 for char in plain if char.isalnum())
            blocks.extend(_page_blocks(page, index))
        if characters < _MIN_TEXT_CHARS or not blocks:
            raise NoTextLayerError
        return assign_block_ids(blocks)
    finally:
        document.close()


def _page_blocks(page: pymupdf.Page, page_number: int) -> list[Block]:
    ruled = _ruled_tables(page) if _has_rules(page) else []
    ruled_boxes = [item["bbox"] for item in ruled]
    lines = [
        line
        for line in _text_lines(page)
        if not any(_inside(line["bbox"], box) for box in ruled_boxes)
    ]
    sizes = [line["size"] for line in lines if line["size"] > 0]
    body = statistics.median(sizes) if sizes else 11.0
    text_blocks = _lines_to_blocks(
        lines, body, page_number, float(page.rect.width)
    )
    return _merge_ruled(text_blocks, ruled, page_number)


def _has_rules(page: pymupdf.Page) -> bool:
    return bool(page.get_drawings())


def _ruled_tables(page: pymupdf.Page) -> list[dict[str, Any]]:
    found = page.find_tables()
    tables: list[dict[str, Any]] = []
    for table in getattr(found, "tables", []) or []:
        rows = [
            [str(cell or "").strip() for cell in (row or [])]
            for row in (table.extract() or [])
        ]
        rows = [row for row in rows if any(cell for cell in row)]
        text = rows_text(rows)
        if sum(len(row) for row in rows) < 2 or not any(
            char.isalnum() for char in text
        ):
            continue
        bbox = tuple(table.bbox)
        tables.append({"bbox": bbox, "rows": rows, "y": float(bbox[1])})
    return tables


def _text_lines(page: pymupdf.Page) -> list[dict[str, Any]]:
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


def _inside(bbox: tuple[float, ...], table_bbox: tuple[float, ...]) -> bool:
    x0, y0, x1, y1 = bbox[:4]
    center_x = (x0 + x1) / 2
    center_y = (y0 + y1) / 2
    left, top, right, bottom = table_bbox[:4]
    return left - 2 <= center_x <= right + 2 and top - 2 <= center_y <= bottom + 2


def _cells(spans: list[dict[str, Any]]) -> tuple[list[str], list[float]]:
    ordered = sorted(spans, key=lambda span: float(span.get("bbox", (0, 0))[0]))
    groups: list[list[dict[str, Any]]] = []
    last_x1: float | None = None
    for span in ordered:
        box = span.get("bbox") or (0, 0, 0, 0)
        x0 = float(box[0])
        if last_x1 is not None and x0 - last_x1 > _COLUMN_GAP and groups:
            groups.append([span])
        else:
            if not groups:
                groups.append([])
            groups[-1].append(span)
        last_x1 = float(box[2])
    texts: list[str] = []
    anchors: list[float] = []
    for group in groups:
        text = " ".join(str(span.get("text") or "").strip() for span in group)
        text = " ".join(text.split())
        if not text:
            continue
        texts.append(text)
        anchors.append(float((group[0].get("bbox") or (0, 0))[0]))
    return texts, anchors


def _aligned(left: list[float], right: list[float]) -> bool:
    if len(left) < 2 or len(left) != len(right):
        return False
    return all(abs(a - b) <= _ALIGN_TOLERANCE for a, b in zip(left, right, strict=True))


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


def _continues(previous: dict[str, Any], line: dict[str, Any]) -> bool:
    gap = float(line["bbox"][1]) - float(previous["bbox"][3])
    size = float(previous.get("size") or 11)
    if gap > max(size * 1.15, 14):
        return False
    if bool(previous.get("bold")) != bool(line.get("bold")):
        return False
    return not (previous.get("bold") and line.get("bold") and gap > 4)


def _list_ordered(text: str) -> bool | None:
    if _ORDERED_MARKER.match(text):
        return True
    if _BULLET_MARKER.match(text):
        return False
    return None


def _lines_to_blocks(
    lines: list[dict[str, Any]],
    body: float,
    page_number: int,
    page_width: float,
) -> list[tuple[float, Block]]:
    items: list[tuple[float, Block]] = []
    paragraph: list[dict[str, Any]] = []

    def flush_paragraph() -> None:
        if not paragraph:
            return
        lines_in_block = list(paragraph)
        paragraph.clear()
        block = placed_block(
            lines_in_block,
            page_number=page_number,
            page_width=page_width,
        )
        if block.source:
            items.append((float(block.bbox[1] if block.bbox else 0), block))

    index = 0
    while index < len(lines):
        texts, anchors = _cells(lines[index]["spans"])
        table_end = index + 1
        if len(texts) >= 2:
            while table_end < len(lines):
                _next_texts, next_anchors = _cells(lines[table_end]["spans"])
                if not _aligned(anchors, next_anchors):
                    break
                table_end += 1
        if table_end - index >= 2:
            flush_paragraph()
            rows: list[list[str]] = []
            for line in lines[index:table_end]:
                row_texts, _anchors = _cells(line["spans"])
                rows.append(row_texts)
            block = placed_block(
                lines[index:table_end],
                page_number=page_number,
                page_width=page_width,
                block_type="table",
                rows=rows,
            )
            items.append((float(block.bbox[1] if block.bbox else 0), block))
            index = table_end
            continue

        line = lines[index]
        ordered = _list_ordered(line["text"])
        size = float(line["size"] or body)
        if ordered is not None:
            flush_paragraph()
            group = [line]
            index += 1
            while index < len(lines):
                nxt = lines[index]
                nxt_size = float(nxt["size"] or body)
                if _list_ordered(nxt["text"]) is not None:
                    break
                if nxt_size >= body * _HEADING_RATIO:
                    break
                if not _continues(group[-1], nxt):
                    break
                group.append(nxt)
                index += 1
            block = placed_block(
                group,
                page_number=page_number,
                page_width=page_width,
                block_type="list_item",
                ordered=ordered,
            )
            items.append((float(line["bbox"][1]), block))
            continue
        elif size >= body * _HEADING_RATIO:
            flush_paragraph()
            level = 1 if size >= body * _LEVEL_ONE_RATIO else 2
            block = placed_block(
                [line],
                page_number=page_number,
                page_width=page_width,
                block_type="heading",
                level=level,
            )
            items.append((float(line["bbox"][1]), block))
        else:
            if paragraph and not _continues(paragraph[-1], line):
                flush_paragraph()
            paragraph.append(line)
        index += 1
    flush_paragraph()
    return items


def _ruled_block(table: dict[str, Any], page_number: int) -> Block:
    box = [float(value) for value in tuple(table["bbox"])[:4]]
    return Block(
        id="",
        page=page_number,
        type="table",
        source=rows_text(table["rows"]),
        rows=table["rows"],
        bbox=[round(value, 2) for value in box],
        covers=[[round(value, 2) for value in box]],
        font_size=9,
    )


def _merge_ruled(
    text_blocks: list[tuple[float, Block]],
    ruled: list[dict[str, Any]],
    page_number: int,
) -> list[Block]:
    tables = sorted(ruled, key=lambda item: float(item["y"]))
    merged: list[Block] = []
    cursor = 0
    for y, block in text_blocks:
        while cursor < len(tables) and float(tables[cursor]["y"]) <= y:
            merged.append(_ruled_block(tables[cursor], page_number))
            cursor += 1
        merged.append(block)
    while cursor < len(tables):
        merged.append(_ruled_block(tables[cursor], page_number))
        cursor += 1
    return merged
