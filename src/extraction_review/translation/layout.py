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
- list_item: a short ground, prayer, or point. Keep the marker ("1.", "(i)", "(a)") at the start of text; write any bullet, arrow, tick, or pointer mark as "•". A numbered paragraph of a judgment or order ("1." followed by a full sentence) is a paragraph, with the number kept at the start of text.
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

continues_previous is false on page 1. On later pages it is true only when this page carries on the same document, including a sentence split from the previous page. It is false for a new letter, form, annexure, addressee, or title. A page number alone is not a new document. Use the previous page's last lines when they are given.

Return JSON only."""


def layout_user_content(
    source: SourcePage,
    image_jpeg: bytes,
    feedback: str = "",
    hints: str = "",
    previous_tail: str = "",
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
    if previous_tail.strip():
        note += "\n\nLast lines of the previous page:\n" + previous_tail.strip()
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
        continues_previous=bool(out.continues_previous) and source.page > 1,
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


def _alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def fidelity_problems(
    page: PageModel, source: SourcePage, evidence: str = ""
) -> list[str]:
    """Numbers and Latin identifiers the read layer did not see on this page.

    ``evidence`` is the handwriting note already given to the layout call.
    A number that note supplied is not treated as invented. A slash or a
    line break inside an identifier is the same identifier.
    """
    if not source.lines and not evidence.strip():
        return []
    source_text = _normalized(source.text + "\n" + evidence)
    source_runs = set(_DIGITS.findall(source_text))
    squashed = re.sub(r"\s+", "", source_text).lower()
    source_ids = _alnum(source_text)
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
            and _alnum(token) not in source_ids
        )
    return sorted(set(problems))


def _drop_unseen_page_numbers(
    page: PageModel, source: SourcePage, evidence: str = ""
) -> PageModel:
    """Remove a page number the OCR and the handwriting never saw."""
    kept: list[Element] = []
    for element in page.elements:
        if element.kind != "page_number":
            kept.append(element)
            continue
        probe = page.model_copy(update={"elements": [element]})
        if fidelity_problems(probe, source, evidence):
            continue
        kept.append(element)
    return page.model_copy(update={"elements": kept})


# A dotted or underlined blank is a form field, even on an otherwise long page.
_BLANK_FILL = re.compile(r"_{3,}|\.{4,}|…{2,}")


def page_is_printed_prose(page: SourcePage) -> bool:
    """True only for a page of running printed paragraphs.

    This does not skip layout. It only decides that a handwriting search
    would be looking at body text. A form, a letterhead of short lines, or
    a blank left to be filled stays False, and the search still runs.
    """
    lines = [line.text.strip() for line in page.lines if line.text.strip()]
    if len(lines) < 8 or any(_BLANK_FILL.search(line) for line in lines):
        return False
    words = [word for line in lines for word in line.split()]
    if len(words) < 80:
        return False
    long_lines = sum(1 for line in lines if len(line.split()) >= 8)
    short_lines = sum(1 for line in lines if len(line.split()) <= 3)
    return long_lines >= 6 and long_lines / len(lines) >= 0.6 and short_lines <= 4


def page_has_form_rules(pdf_page: Any) -> bool:
    """Ruled lines on the page. A scan that is only an image has none."""
    try:
        drawings = pdf_page.get_drawings()
    except Exception:  # noqa: BLE001 - a page we cannot inspect still gets the search
        return False
    rules = 0
    for drawing in drawings:
        rect = drawing.get("rect")
        if rect is None:
            continue
        width = float(rect.width)
        height = float(rect.height)
        if (width >= 36 and height <= 2.5) or (height >= 36 and width <= 2.5):
            rules += 1
    return rules >= 6


def page_can_skip_handwriting(source: SourcePage, pdf_page: Any) -> bool:
    """Skip the handwriting search only when the page cannot be a form."""
    if page_has_form_rules(pdf_page):
        return False
    return page_is_printed_prose(source)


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


def _center_in(box: list[float], rect: tuple[float, float, float, float]) -> bool:
    x = (float(box[0]) + float(box[2])) / 2
    y = (float(box[1]) + float(box[3])) / 2
    return rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]


def _ruled_table_rows(pdf_page: Any) -> list[tuple[tuple[float, float, float, float], list[list[str]]]]:
    """Ruled tables only. Text that merely lines up is left as paragraphs."""
    try:
        found = pdf_page.find_tables(
            horizontal_strategy="lines",
            vertical_strategy="lines",
        )
    except Exception:  # noqa: BLE001 - no table is the same as the line path
        return []
    tables: list[tuple[tuple[float, float, float, float], list[list[str]]]] = []
    for table in getattr(found, "tables", []) or []:
        raw = table.extract() or []
        rows: list[list[str]] = []
        for row in raw:
            cells = [
                html.escape(" ".join((cell or "").split()), quote=False) for cell in row
            ]
            if any(cell for cell in cells):
                rows.append(cells)
        if len(rows) < 2:
            continue
        width = max(len(row) for row in rows)
        if width < 2:
            continue
        rows = [row + [""] * (width - len(row)) for row in rows]
        bbox = tuple(float(value) for value in table.bbox)
        tables.append((bbox, rows))  # type: ignore[arg-type]
    return tables


def page_from_typed_page(source: SourcePage, pdf_page: Any) -> PageModel:
    """Typed page: ruled tables from the PDF, and the other lines as paragraphs."""
    tables = _ruled_table_rows(pdf_page)
    if not tables:
        return page_from_lines(source)
    consumed = [False] * len(source.lines)
    for bbox, _rows in tables:
        for index, line in enumerate(source.lines):
            if line.bbox and _center_in(line.bbox, bbox):
                consumed[index] = True

    pieces: list[tuple[float, list[Element]]] = []
    group: list[SourceLine] = []
    emitted: set[int] = set()

    def flush() -> None:
        if not group:
            return
        chunk = page_from_lines(
            source.model_copy(update={"lines": list(group)})
        )
        top = group[0].bbox[1] if group[0].bbox else 0.0
        pieces.append((float(top), chunk.elements))
        group.clear()

    for index, line in enumerate(source.lines):
        if not consumed[index]:
            group.append(line)
            continue
        flush()
        if not line.bbox:
            continue
        for table_index, (bbox, rows) in enumerate(tables):
            if table_index in emitted or not _center_in(line.bbox, bbox):
                continue
            pieces.append(
                (
                    float(bbox[1]),
                    [Element(kind="table", text="", rows=rows)],
                )
            )
            emitted.add(table_index)
    flush()
    for table_index, (bbox, rows) in enumerate(tables):
        if table_index in emitted:
            continue
        pieces.append((float(bbox[1]), [Element(kind="table", text="", rows=rows)]))
    pieces.sort(key=lambda item: item[0])
    elements = [element for _top, grouped in pieces for element in grouped]
    return PageModel(
        page=source.page,
        width=source.width,
        height=source.height,
        elements=elements,
        layout_source="text-layer",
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


def _previous_tail(source: SourcePage) -> str:
    """The end of a page, so the next layout call can see what it follows."""
    lines = [line.text.strip() for line in source.lines if line.text.strip()]
    return "\n".join(lines[-4:])[-400:]


async def layout_page(
    source: SourcePage,
    image_jpeg: bytes,
    *,
    model: str = LAYOUT_MODEL,
    feedback: str = "",
    hints: str = "",
    previous_tail: str = "",
    client: httpx.AsyncClient | None = None,
) -> tuple[PageModel, LlmUsage, list[str]]:
    """One page through the layout model, the fidelity check, and one retry."""
    usage = LlmUsage(model=model)
    note = feedback
    problems: list[str] = []
    last: PageModel | None = None
    for _attempt in range(2):
        try:
            out, call_usage, _payload = await call_openrouter_structured(
                model=model,
                system_prompt=LAYOUT_SYSTEM_PROMPT,
                user_content=layout_user_content(
                    source, image_jpeg, note, hints, previous_tail
                ),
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
        last = page
        problems = fidelity_problems(page, source, hints)
        if page.elements and (not problems or source.reader not in _STRICT_READERS):
            page.unverified = problems
            return page, usage, []
        note = (
            (feedback + "\n" if feedback else "")
            + "These numbers or identifiers are not in the OCR lines; copy them exactly "
            + "as the OCR lines show them: "
            + ", ".join(problems or ["(no elements returned)"])
        )
    # A wrong page number must not throw away a page the layout otherwise read.
    if last is not None and last.elements and source.reader in _STRICT_READERS:
        trimmed = _drop_unseen_page_numbers(last, source, hints)
        problems = fidelity_problems(trimmed, source, hints)
        if trimmed.elements and not problems:
            return trimmed, usage, []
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

    tails = [""] + [_previous_tail(source) for source in sources[:-1]]

    async def one(
        source: SourcePage, image: bytes, hint: str, previous_tail: str
    ) -> tuple[PageModel, LlmUsage, list[str]]:
        async with gate:
            return await layout_page(
                source,
                image,
                model=model,
                hints=hint,
                previous_tail=previous_tail,
                client=client,
            )

    results = await asyncio.gather(
        *(
            one(source, image, hint, tail)
            for source, image, hint, tail in zip(
                sources, images, page_hints, tails, strict=True
            )
        )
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
