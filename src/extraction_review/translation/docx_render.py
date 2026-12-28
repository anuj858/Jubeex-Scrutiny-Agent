"""The English DOCX: the same pages and house format as the PDF, editable in Word."""

from __future__ import annotations

import io
import re

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from docx.text.paragraph import Paragraph

from .html_render import (
    BODY_PT,
    FONT_FAMILY,
    HEADING_PT,
    LINE_SPACING,
    LIST_MARKER,
    MARGIN_BOTTOM_PT,
    MARGIN_SIDE_PT,
    MARGIN_TOP_PT,
    PAGE_HEIGHT_PT,
    PAGE_WIDTH_PT,
    SMALL_PT,
)
from .layout import plain_text
from .page_model import Element, PageModel, is_true_copy, true_copy_text
from .translate import clean_english

_SIZES = {"small": SMALL_PT, "normal": BODY_PT, "large": HEADING_PT}
_GAPS = {"none": 0.0, "small": 0.8, "large": 2.0}
_ALIGN = {
    "left": WD_ALIGN_PARAGRAPH.LEFT,
    "center": WD_ALIGN_PARAGRAPH.CENTER,
    "right": WD_ALIGN_PARAGRAPH.RIGHT,
    "justify": WD_ALIGN_PARAGRAPH.JUSTIFY,
}
_TOKEN = re.compile(r"(</?[biu]>|\n)")


def render_docx(pages: list[PageModel]) -> bytes:
    document = Document()
    section = document.sections[0]
    section.page_width = Pt(PAGE_WIDTH_PT)
    section.page_height = Pt(PAGE_HEIGHT_PT)
    section.top_margin = Pt(MARGIN_TOP_PT)
    section.bottom_margin = Pt(MARGIN_BOTTOM_PT)
    section.left_margin = Pt(MARGIN_SIDE_PT)
    section.right_margin = Pt(MARGIN_SIDE_PT)
    normal = document.styles["Normal"]
    normal.font.name = FONT_FAMILY
    normal.font.size = Pt(BODY_PT)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT_FAMILY)
    normal.paragraph_format.space_after = Pt(BODY_PT * 0.6)
    normal.paragraph_format.line_spacing = LINE_SPACING

    for index, page in enumerate(pages):
        if index:
            document.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        for element in page.elements:
            if is_true_copy(element):
                continue
            _add_element(document, element)
    if any(is_true_copy(element) for page in pages for element in page.elements):
        footer = document.sections[-1].footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = footer.add_run(true_copy_text(pages))
        run.bold = True
        run.font.name = FONT_FAMILY
        run.font.size = Pt(BODY_PT)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _add_element(document: Document, element: Element) -> None:
    size = _SIZES.get(element.size, BODY_PT)
    if element.kind == "heading" and element.size != "small":
        size = HEADING_PT
    if element.kind == "rule":
        _bottom_border(document.add_paragraph())
        return
    if element.kind in {"label_value", "table"}:
        rows = element.english_rows or []
        if rows:
            _add_table(document, element, rows, size)
        return
    english = clean_english(element.english or "")
    if not english:
        return
    paragraph = document.add_paragraph()
    paragraph.alignment = _ALIGN.get(element.align, WD_ALIGN_PARAGRAPH.LEFT)
    fmt = paragraph.paragraph_format
    left = Inches(0.5 * element.indent)
    fmt.left_indent = left
    fmt.space_before = Pt(BODY_PT * _GAPS.get(element.gap_before, 0.0))
    italic = False
    if element.kind in {"page_number", "heading"}:
        english = f"<b>{english}</b>"
    elif element.kind == "list_item":
        match = LIST_MARKER.match(english)
        if match:
            fmt.left_indent = left + Inches(0.5)
            fmt.first_line_indent = -Inches(0.5)
            english = f"{match.group(1)}\t{match.group(2)}"
    elif element.kind == "quote":
        italic = True
        fmt.left_indent = left + Inches(0.5)
        fmt.right_indent = Inches(0.5)
    elif element.kind == "footer_note":
        italic = True
        size = SMALL_PT
        paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        fmt.space_before = Pt(BODY_PT * 1.5)
    elif element.kind == "signature_block":
        fmt.space_before = Pt(BODY_PT * 1.5)
        fmt.keep_together = True
    if element.first_line_indent and element.kind == "paragraph":
        fmt.first_line_indent = Inches(0.5)
    add_runs(paragraph, english, size=size, italic=italic)


def _add_table(document: Document, element: Element, rows: list[list[str]], size: float) -> None:
    width = max(len(row) for row in rows)
    table = document.add_table(rows=len(rows), cols=width)
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    if element.kind == "table":
        table.style = document.styles["Table Grid"]
    for row_index, row in enumerate(rows):
        for col_index in range(width):
            cell = table.cell(row_index, col_index)
            if element.kind == "label_value" and width == 2:
                cell.width = Pt((PAGE_WIDTH_PT - 2 * MARGIN_SIDE_PT) * (0.4 if col_index == 0 else 0.6))
            text = clean_english(row[col_index]) if col_index < len(row) else ""
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(1)
            paragraph.paragraph_format.line_spacing = 1.15
            add_runs(paragraph, text, size=size)
    document.add_paragraph().paragraph_format.space_after = Pt(2)


def add_runs(paragraph: Paragraph, text: str, *, size: float, italic: bool = False) -> None:
    """Runs for <b>, <i>, <u>, and line breaks. Other markup is dropped."""
    bold = under = False
    slanted = italic
    for token in _TOKEN.split(text):
        if not token:
            continue
        if token == "\n":
            if paragraph.runs:
                paragraph.runs[-1].add_break()
            continue
        lowered = token.lower()
        if lowered in {"<b>", "</b>"}:
            bold = lowered == "<b>"
            continue
        if lowered in {"<i>", "</i>"}:
            slanted = italic or lowered == "<i>"
            continue
        if lowered in {"<u>", "</u>"}:
            under = lowered == "<u>"
            continue
        run = paragraph.add_run(plain_text(token))
        run.bold = bold or None
        run.italic = slanted or None
        run.underline = under or None
        run.font.size = Pt(round(size * 2) / 2)


def _bottom_border(paragraph: Paragraph) -> None:
    borders = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    for key, value in {"w:val": "single", "w:sz": "6", "w:space": "1", "w:color": "000000"}.items():
        bottom.set(qn(key), value)
    borders.append(bottom)
    paragraph._p.get_or_add_pPr().append(borders)
