"""The layout layer: rebuild each page as source-language elements.

Gemini sees the page image and the read layer's lines. It returns structure
and the source text; it never translates. A code check then rejects any
number or Latin identifier that the read layer did not see on the page.
"""

from __future__ import annotations

import asyncio
import base64
import html
import logging
import re
from typing import Any

import httpx
from pydantic import BaseModel

from extraction_review.llm import LLMError, LLMFatalError, LlmUsage

from .models import LAYOUT_MODEL, PYMUPDF_READER
from .page_model import (
    ROW_KINDS,
    Element,
    LayoutPageOut,
    PageModel,
    SourceLine,
    SourcePage,
)
from .translate import call_openrouter_structured, indic_to_western, latin_identifiers
from .vision_ocr import GOOGLE_VISION_READER

logger = logging.getLogger(__name__)

_LAYOUT_CONCURRENCY = 4
# Only these readers are exact enough to veto the layout model's digits. The
# fallback OCRs misread handwriting and rare scripts more often than Gemini
# reading the image, so their disagreements are recorded, not enforced.
_STRICT_READERS = frozenset({PYMUPDF_READER, GOOGLE_VISION_READER})
_DIGITS = re.compile(r"\d+")
_ALLOWED_TAG = re.compile(r"&lt;(/?)(b|i|u)&gt;", re.IGNORECASE)
_ANY_TAG = re.compile(r"<[^>]*>")

LAYOUT_SYSTEM_PROMPT = """You rebuild one page of a legal document as structured elements, so the page can be retyped cleanly. You do not translate.

Text
- Copy the text in its source language and script. Use the OCR lines for the exact characters, and the page image for layout. Where the OCR letters differ from what the image clearly shows (a misread letter in a name, a broken font encoding), write what the image shows; digits must still match the OCR lines.
- Keep every digit exactly as printed, in the same script. Never add, guess, summarise, or translate words.
- Use each piece of text once, in reading order: top to bottom; side-by-side columns of a letterhead become one table row.

Leave out
- Stamps and seals (round or box office stamps, date stamps) and every word inside them, signature ink, barcodes, QR codes, logos and emblems, decorative borders, and watermarks. Name each left-out item in "skipped".
- Keep handwriting that fills in the document: a name, number, date, place, or classification written on a blank or between the printed lines. Copy those words. Leave out only a signature scribble and a doodle.
- A dotted or underlined blank of a form is not text. When something is written on it, copy only the written words ("स्थळ औरंगाबाद", not "स्थळ .....औरंगाबाद....."). Keep a blank that was left empty as "........".
- Keep printed text near a signature: the signatory's printed name, designation, and office.
- When the request lists handwritten fills, those are the agreed reads of the handwriting: use their words, and keep [illegible] for a word nobody could read. Never replace [illegible] with a guess.
- A logo or emblem that sits inside a letterhead box becomes the cell text [EMBLEM]. Printed words beside or under it in that cell (such as an office name) stay, before [EMBLEM].

Element kinds
- page_number: a printed page number or page mark such as "20", "139", "21A".
- header_right: a short line printed at the top right, such as a citation number or "ANNEXURE P-16".
- label_value: label and value pairs printed in two separate columns; rows is [[label, value], ...]. A label and value on the same line separated by ":-" is a paragraph instead, with the label in <b>.
- heading: a title line, such as "SUMMONS" or a court name.
- paragraph: body text. Join the lines of one paragraph into one string with no line breaks.
- quote: an indented quotation or prayer.
- list_item: a numbered, lettered, or bulleted point. Keep the marker ("1.", "(i)", "(a)") at the start of text; write any bullet, arrow, tick, or pointer mark as "•".
- table: a ruled table, a boxed letterhead, or text printed inside a drawn box (one row with one cell); rows of cells with the same number of cells in every row. A cell may use "\\n" between its lines.
- signature_block: the signatory's printed lines, or a "Notary ---- Name" line. Use "\\n" between lines.
- footer_note: a disclaimer or small print. A disclaimer that repeats on every page is a footer_note even when it is printed at the top.
- rule: a horizontal line between sections; text is empty.
- Use "\\n" inside text only for an address block, a letterhead cell, or a signature block.

Formatting
- Wrap bold words in <b>...</b>, italic words in <i>...</i>, and underlined words in <u>...</u>. No other tags and no markdown.
- align is left, center, right, or justify, as printed. first_line_indent is true when the first line starts further in. indent is 0 to 3 for an indent of the whole element.
- size is large for text clearly bigger than the body (a big page number, "ANNEXURE P-16"), small for small print (a citation line, a disclaimer, a note), otherwise normal.
- gap_before is large when a clearly bigger blank space than the usual paragraph spacing sits above the element (two or more empty lines), small for about one empty line, otherwise none.
- rows is [] unless kind is label_value or table. text is "" when kind is label_value or table.

Return JSON only."""


def layout_user_content(
    source: SourcePage,
    image_jpeg: bytes,
    feedback: str = "",
    hints: str = "",
) -> list[dict[str, Any]]:
    lines = []
    for index, line in enumerate(source.lines, start=1):
        box = ",".join(str(round(value)) for value in (line.bbox or []))
        lines.append(f"L{index} [{box}] {line.text}")
    note = (
        f"Page {source.page}, {round(source.width)} x {round(source.height)} points. "
        f"OCR lines from {source.reader} (box is x0,y0,x1,y1 in points):\n"
        + ("\n".join(lines) if lines else "(no OCR text; read the image)")
    )
    if hints:
        note += "\n\n" + hints
    if feedback:
        note += "\n\nFix this in your answer:\n" + feedback
    encoded = base64.b64encode(image_jpeg).decode("ascii")
    return [
        {"type": "text", "text": note},
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
        },
    ]


def sanitize_inline(text: str) -> str:
    """Keep <b>, <i>, <u>; drop every other tag."""
    kept = html.unescape(_ANY_TAG.sub(_keep_allowed, text or ""))
    escaped = html.escape(kept, quote=False)
    restored = _ALLOWED_TAG.sub(
        lambda match: f"<{match.group(1)}{match.group(2).lower()}>", escaped
    )
    return restored.replace("\\n", "\n").strip()


def _keep_allowed(match: re.Match[str]) -> str:
    tag = match.group(0)
    return tag if re.fullmatch(r"</?(b|i|u)>", tag, re.IGNORECASE) else ""


def plain_text(text: str) -> str:
    return html.unescape(_ANY_TAG.sub("", text or ""))


def page_from_layout(out: LayoutPageOut, source: SourcePage) -> PageModel:
    elements: list[Element] = []
    for item in out.elements:
        rows = [[sanitize_inline(cell) for cell in row] for row in item.rows if row]
        element = Element(
            kind=item.kind,
            text="" if item.kind in ROW_KINDS else sanitize_inline(item.text),
            rows=rows if item.kind in ROW_KINDS else None,
            align=item.align,
            first_line_indent=item.first_line_indent,
            indent=max(0, min(3, int(item.indent or 0))),
            size=item.size,
            gap_before=item.gap_before,
        )
        if element.kind in ROW_KINDS:
            if not element.rows:
                continue
            width = max(len(row) for row in element.rows)
            element.rows = [row + [""] * (width - len(row)) for row in element.rows]
        elif element.kind != "rule" and not plain_text(element.text).strip():
            continue
        elements.append(element)
    _normalize_sizes(elements)
    return PageModel(
        page=source.page,
        width=source.width,
        height=source.height,
        elements=elements,
        skipped=[str(item) for item in out.skipped],
    )


def _normalize_sizes(elements: list[Element]) -> None:
    """The page's body text is normal size, whatever the model called it."""
    weight: dict[str, int] = {}
    for element in elements:
        if element.kind in {"paragraph", "list_item", "quote"}:
            weight[element.size] = weight.get(element.size, 0) + len(
                plain_text(element.text)
            )
    if not weight:
        return
    body = max(weight, key=lambda size: weight[size])
    if body == "normal":
        return
    for element in elements:
        if element.size == body:
            element.size = "normal"


def _normalized(text: str) -> str:
    return indic_to_western(plain_text(text))


def fidelity_problems(page: PageModel, source: SourcePage) -> list[str]:
    """Numbers and Latin identifiers the read layer did not see on this page."""
    if not source.lines:
        return []
    source_text = _normalized(source.text)
    source_runs = set(_DIGITS.findall(source_text))
    squashed = re.sub(r"\s+", "", source_text).lower()
    problems: list[str] = []
    for element in page.elements:
        text = _normalized(element.source_text())
        for run in _DIGITS.findall(text):
            if len(run) < 2 or run in source_runs:
                continue
            if any(run in found for found in source_runs):
                continue
            problems.append(run)
        problems.extend(
            token
            for token in latin_identifiers(text)
            if token.rstrip(".") not in squashed
        )
    return sorted(set(problems))


def page_from_lines(source: SourcePage) -> PageModel:
    """Reading-order paragraphs straight from the read layer, with no model."""
    elements: list[Element] = []
    last_box: list[float] | None = None
    align = "left"
    group: list[SourceLine] = []

    def flush() -> None:
        if not group:
            return
        text = " ".join(html.escape(line.text, quote=False) for line in group)
        kind = "paragraph"
        size = "normal"
        only = group[0]
        plain = only.text.strip()
        large = only.size is not None and only.size >= 13
        # A court title is one short line, larger, bold, or centered.
        # The words stay exactly as the text layer stored them.
        if (
            len(group) == 1
            and len(plain) <= 140
            and not plain[:1].isdigit()
            and (only.bold or large or align == "center")
        ):
            kind = "heading"
            size = "large" if large else "normal"
        elements.append(Element(kind=kind, text=text, align=align, size=size))
        group.clear()

    for line in source.lines:
        box = line.bbox
        if not box or not last_box:
            # Without boxes a line is the reader's own block.
            flush()
        else:
            height = max(float(last_box[3]) - float(last_box[1]), 8.0)
            if float(box[1]) - float(last_box[3]) > height * 0.8:
                flush()
        if not group:
            align = _line_align(box, source.width)
        group.append(line)
        last_box = box
    flush()
    return PageModel(
        page=source.page,
        width=source.width,
        height=source.height,
        elements=elements,
        layout_source="ocr",
    )


def _line_align(box: list[float] | None, width: float) -> str:
    if not box or width <= 0:
        return "left"
    left = float(box[0])
    right = width - float(box[2])
    if left > width * 0.55:
        return "right"
    if abs(left - right) < width * 0.08 and left > width * 0.2:
        return "center"
    return "justify"


async def layout_page(
    source: SourcePage,
    image_jpeg: bytes,
    *,
    model: str = LAYOUT_MODEL,
    feedback: str = "",
    hints: str = "",
    client: httpx.AsyncClient | None = None,
) -> tuple[PageModel, LlmUsage, list[str]]:
    """One page through the layout model, the fidelity check, and one retry."""
    usage = LlmUsage(model=model)
    note = feedback
    problems: list[str] = []
    for _attempt in range(2):
        try:
            out, call_usage, _payload = await call_openrouter_structured(
                model=model,
                system_prompt=LAYOUT_SYSTEM_PROMPT,
                user_content=layout_user_content(source, image_jpeg, note, hints),
                response_model=LayoutPageOut,
                client=client,
                max_tokens=16000,
            )
        except LLMFatalError:
            raise
        except LLMError as exc:
            logger.warning("layout model failed on page %s: %s", source.page, exc)
            break
        usage = usage.plus(call_usage)
        page = page_from_layout(out, source)  # type: ignore[arg-type]
        problems = fidelity_problems(page, source)
        if page.elements and (not problems or source.reader not in _STRICT_READERS):
            page.unverified = problems
            return page, usage, []
        note = (
            (feedback + "\n" if feedback else "")
            + "These numbers or identifiers are not in the OCR lines; copy them exactly "
            + "as the OCR lines show them: "
            + ", ".join(problems or ["(no elements returned)"])
        )
    return page_from_lines(source), usage, problems


async def layout_pages(
    sources: list[SourcePage],
    images: list[bytes],
    *,
    model: str = LAYOUT_MODEL,
    hints: list[str] | None = None,
    client: httpx.AsyncClient | None = None,
) -> tuple[list[PageModel], LlmUsage, dict[int, list[str]]]:
    gate = asyncio.Semaphore(_LAYOUT_CONCURRENCY)
    page_hints = hints or [""] * len(sources)

    async def one(
        source: SourcePage, image: bytes, hint: str
    ) -> tuple[PageModel, LlmUsage, list[str]]:
        async with gate:
            return await layout_page(
                source, image, model=model, hints=hint, client=client
            )

    results = await asyncio.gather(
        *(one(s, i, h) for s, i, h in zip(sources, images, page_hints, strict=True))
    )
    usage = LlmUsage(model=model)
    rejected: dict[int, list[str]] = {}
    pages: list[PageModel] = []
    for page, call_usage, problems in results:
        usage = usage.plus(call_usage)
        pages.append(page)
        if problems:
            rejected[page.page] = problems
    return pages, usage, rejected


REVIEW_SYSTEM_PROMPT = """You compare a source page (first image) with its retyped English copy (second image).
List the text items from the source page that are missing from the copy, and items placed clearly wrong (for example a right-aligned line set on the left).
Ignore stamps, seals, signature ink, barcodes, logos, and the language difference. Return JSON only."""


class ReviewOut(BaseModel):
    missing_or_misplaced: list[str]


async def review_page(
    source_jpeg: bytes,
    rendered_jpeg: bytes,
    *,
    model: str = LAYOUT_MODEL,
    client: httpx.AsyncClient | None = None,
) -> tuple[list[str], LlmUsage]:
    content = [
        {"type": "text", "text": "Source page, then the English copy."},
        {
            "type": "image_url",
            "image_url": {
                "url": "data:image/jpeg;base64,"
                + base64.b64encode(source_jpeg).decode()
            },
        },
        {
            "type": "image_url",
            "image_url": {
                "url": "data:image/jpeg;base64,"
                + base64.b64encode(rendered_jpeg).decode()
            },
        },
    ]
    try:
        out, usage, _payload = await call_openrouter_structured(
            model=model,
            system_prompt=REVIEW_SYSTEM_PROMPT,
            user_content=content,
            response_model=ReviewOut,
            client=client,
            max_tokens=2000,
        )
    except LLMFatalError:
        raise
    except LLMError as exc:
        logger.warning("visual review failed: %s", exc)
        return [], LlmUsage(model=model)
    return [str(item) for item in out.missing_or_misplaced][:12], usage  # type: ignore[attr-defined]
