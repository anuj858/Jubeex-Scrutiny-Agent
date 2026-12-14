"""Source lines, layout elements, and pages for the layered translation.

Text in an element may carry only <b>, <i>, and <u>. A newline is a line break.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ElementKind = Literal[
    "page_number",
    "header_right",
    "label_value",
    "heading",
    "paragraph",
    "quote",
    "list_item",
    "table",
    "signature_block",
    "footer_note",
    "rule",
]
Align = Literal["left", "center", "right", "justify"]
Size = Literal["small", "normal", "large"]
Gap = Literal["none", "small", "large"]
ROW_KINDS = frozenset({"label_value", "table"})


class SourceLine(BaseModel):
    """One line of source text. ``bbox`` is in PDF points when known."""

    page: int
    text: str
    bbox: list[float] | None = None
    size: float | None = None
    bold: bool = False


class SourcePage(BaseModel):
    page: int
    width: float
    height: float
    reader: str
    lines: list[SourceLine] = Field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)


class Element(BaseModel):
    id: str = ""
    kind: ElementKind = "paragraph"
    text: str = ""
    rows: list[list[str]] | None = None
    align: Align = "left"
    first_line_indent: bool = False
    indent: int = 0
    size: Size = "normal"
    gap_before: Gap = "none"
    english: str | None = None
    english_rows: list[list[str]] | None = None

    def source_text(self) -> str:
        if self.kind in ROW_KINDS and self.rows:
            return "\n".join(" | ".join(row) for row in self.rows)
        return self.text


class PageModel(BaseModel):
    page: int
    width: float = 595.0
    height: float = 842.0
    elements: list[Element] = Field(default_factory=list)
    skipped: list[str] = Field(default_factory=list)
    layout_source: str = "layout"
    # Tokens a weak reader could not confirm. They go to the review JSON.
    unverified: list[str] = Field(default_factory=list)


class LayoutElementOut(BaseModel):
    """What the layout model returns for one element. Every field is required."""

    kind: ElementKind
    text: str
    rows: list[list[str]]
    align: Align
    first_line_indent: bool
    indent: int
    size: Size
    gap_before: Gap


class LayoutPageOut(BaseModel):
    elements: list[LayoutElementOut]
    skipped: list[str]


def assign_element_ids(pages: list[PageModel]) -> list[PageModel]:
    for page in pages:
        for index, element in enumerate(page.elements, start=1):
            element.id = f"p{page.page}e{index}"
    return pages


TRUE_COPY_LINE = "/True Translated Copy/"


def add_true_copy_line(pages: list[PageModel]) -> list[PageModel]:
    """Close the last page with the certification line of a filed translation."""
    if pages:
        last = pages[-1]
        last.elements.append(
            Element(
                id=f"p{last.page}true_copy",
                kind="paragraph",
                english=f"<b>{TRUE_COPY_LINE}</b>",
                align="center",
                gap_before="large",
            )
        )
    return pages
