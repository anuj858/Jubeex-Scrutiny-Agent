"""A new English PDF of the document text.

The original page is not edited. Stamps, signatures, barcodes, and other
non-text marks are left out. Text that was read from the page is set in
reading order.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

import pymupdf

from .models import Block
from .translate import clean_english

_MARKER = re.compile(
    r"^\s*(?:\d{1,3}[.)]|[\(\[](?:\d{1,3}|[a-zA-Z])[\)\]]|[•●▪◦‣∙\-\*–—])\s+"
)
_CSS = """
body { font-family: helvetica; font-size: 11pt; line-height: 1.35; }
h1 { font-family: helvetica; font-size: 14pt; text-align: center;
     line-height: 1.25; margin: 12pt 0 8pt 0; }
h2 { font-family: helvetica; font-size: 12pt; text-align: center;
     line-height: 1.25; margin: 10pt 0 6pt 0; }
p { font-family: helvetica; font-size: 11pt; margin: 0 0 8pt 0; }
li { font-family: helvetica; font-size: 11pt; margin: 0 0 4pt 0; }
table { border-collapse: collapse; width: 100%; margin: 0 0 10pt 0; }
td { border: 0.6pt solid #222222; padding: 4pt 6pt; vertical-align: top;
     font-family: helvetica; font-size: 10pt; }
"""


def render_english_pdf(
    blocks: list[Block],
    *,
    width: float,
    height: float,
) -> bytes:
    if width <= 0 or height <= 0:
        raise RuntimeError("The source PDF has no page size")
    html_body = blocks_to_html(blocks) or "<p></p>"
    margin = max(36.0, min(54.0, width * 0.08, height * 0.06))
    mediabox = pymupdf.Rect(0, 0, width, height)
    where = mediabox + (margin, margin, -margin, -margin)
    story = pymupdf.Story(html=html_body, user_css=_CSS)
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "english.pdf")
        writer = pymupdf.DocumentWriter(path)
        more = 1
        written = 0
        while more and written < 200:
            device = writer.begin_page(mediabox)
            more, _filled = story.place(where)
            story.draw(device)
            writer.end_page()
            written += 1
        writer.close()
        return Path(path).read_bytes()


def blocks_to_html(blocks: list[Block]) -> str:
    kept = [block for block in blocks if _is_document_text(block)]
    parts: list[str] = []
    index = 0
    while index < len(kept):
        block = kept[index]
        row = _header_row(block, kept[index + 1 :])
        if len(row) > 1:
            parts.append(_row_table(row))
            index += len(row)
            continue
        if block.type == "list_item":
            ordered = bool(block.ordered)
            items: list[Block] = []
            while (
                index < len(kept)
                and kept[index].type == "list_item"
                and bool(kept[index].ordered) == ordered
            ):
                items.append(kept[index])
                index += 1
            tag = "ol" if ordered else "ul"
            lis = "".join(
                f"<li>{_inline(_MARKER.sub('', clean_english(item.english or '')))}</li>"
                for item in items
            )
            parts.append(f"<{tag}>{lis}</{tag}>")
            continue
        if block.type == "heading":
            level = min(max(int(block.level or 1), 1), 2)
            parts.append(f"<h{level}>{_inline(clean_english(block.english or ''))}</h{level}>")
        elif block.type == "table":
            rows = block.english_rows or []
            body = "".join(
                "<tr>"
                + "".join(f"<td>{_inline(clean_english(cell))}</td>" for cell in row)
                + "</tr>"
                for row in rows
            )
            parts.append(f"<table>{body}</table>")
        else:
            parts.append(_paragraph(block))
        index += 1
    return "\n".join(parts)


def _paragraph(block: Block) -> str:
    text = _display_text(block)
    align = _align(block)
    style = f"text-align:{align}"
    if block.bold or (align == "center" and len(text) < 80):
        return f'<p style="{style}"><b>{_inline(text)}</b></p>'
    return f'<p style="{style}">{_inline(text)}</p>'


def _align(block: Block) -> str:
    if block.type == "heading" or block.align == "center":
        return "center"
    if block.align == "right":
        return "right"
    if block.bbox and float(block.bbox[0]) > 300 and len(block.english or "") < 240:
        return "right"
    return "left"


def _header_row(block: Block, following: list[Block]) -> list[Block]:
    """A letterhead is side by side. A word beside a paragraph is not a table."""
    if not block.bbox or not _header_cell(block):
        return [block]
    row = [block]
    for other in following:
        if not other.bbox or other.page != block.page or not _header_cell(other):
            break
        if abs(float(other.bbox[1]) - float(block.bbox[1])) > 16:
            break
        if not _overlaps_vertically(block.bbox, other.bbox):
            break
        row.append(other)
    if len(row) < 2 or len(row) > 3:
        return [block]
    heights = [float(item.bbox[3]) - float(item.bbox[1]) for item in row if item.bbox]
    if max(heights) > min(heights) * 2.2:
        return [block]
    return sorted(row, key=lambda item: float((item.bbox or [0])[0]))


def _header_cell(block: Block) -> bool:
    if not block.bbox:
        return False
    text = clean_english(block.english or "")
    height = float(block.bbox[3]) - float(block.bbox[1])
    return bool(text) and len(text) <= 240 and height < 100


def _overlaps_vertically(
    left: list[float] | None, right: list[float] | None
) -> bool:
    if not left or not right:
        return False
    overlap = min(float(left[3]), float(right[3])) - max(float(left[1]), float(right[1]))
    height = min(float(left[3]) - float(left[1]), float(right[3]) - float(right[1]))
    return height > 8 and overlap > height * 0.35


def _row_table(row: list[Block]) -> str:
    cells = "".join(
        f"<td>{_inline(_display_text(block))}</td>" for block in row
    )
    return f"<table><tr>{cells}</tr></table>"


def _display_text(block: Block) -> str:
    """A body paragraph reflows. An address or a signature keeps its lines."""
    cleaned = clean_english(block.english or "")
    lines = [line.strip() for line in cleaned.split("\n") if line.strip()]
    if len(lines) <= 1:
        return cleaned
    joined = " ".join(lines)
    if block.align == "justify" or (_align(block) == "center" and len(joined) > 180):
        return joined
    return "\n".join(lines)


def _is_document_text(block: Block) -> bool:
    """Keep wording. Drop a stamp, barcode, or signature mark with no sentence."""
    text = clean_english(block.english or "")
    if not text:
        return False
    if any(mark in text for mark in ("^", "�")):
        return False
    letters = [char for char in text if char.isalpha()]
    digits = [char for char in text if char.isdigit()]
    if len(letters) >= 4:
        pipes = text.count("|") + text.count("I")
        return not (pipes > len(text) * 0.55 and len(letters) < 8)
    return len(digits) >= 2


def _inline(text: str) -> str:
    escaped = (
        (text or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    )
    return escaped.replace("\n", "<br/>")
