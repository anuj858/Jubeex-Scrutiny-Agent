"""Source lines, layout elements, and pages for the layered translation.

Text in an element may carry only <b>, <i>, and <u>. A newline is a line break.
"""

from __future__ import annotations

import itertools
import re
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
    # The layout call saw the previous page and said this page carries it on.
    continues_previous: bool = False
    # The English copy stays on the same sheet as the previous page.
    flows: bool = False
    # Tokens a weak reader could not confirm. They go to the review JSON.
    unverified: list[str] = Field(default_factory=list)


_TAG = re.compile(r"<[^>]+>")
_SENTENCE_END = re.compile(r"[.?!।:;]\s*[\"'”’)\]]*\s*$")
_PAGE_MARK = re.compile(
    r"^(?:page\s*(?:no\.?)?\s*[-–.]?\s*)?[\(\[]?\d{1,4}[\)\]]?(?:\s*[-–]\s*\d{1,4})?\.?$",
    re.IGNORECASE,
)
_FURNITURE = frozenset({"rule", "page_number", "header_right"})
_RUNNING = frozenset({"paragraph", "quote", "list_item"})


def _plain(element: Element) -> str:
    return " ".join(_TAG.sub(" ", element.source_text()).split())


def _is_page_mark(element: Element) -> bool:
    if element.kind in _FURNITURE:
        return True
    return bool(_PAGE_MARK.match(_plain(element)))


def _body(page: PageModel) -> list[Element]:
    return [element for element in page.elements if not _is_page_mark(element)]


def apply_continuations(pages: list[PageModel]) -> list[PageModel]:
    """Flow only the pages the layout call marked as the same document.

    A sentence split across those pages is joined before translation. A page
    the layout call did not mark stays its own English page. No extra call.
    """
    if pages:
        pages[0].continues_previous = False
    for previous, nxt in itertools.pairwise(pages):
        if not nxt.continues_previous:
            continue
        nxt.flows = True
        last = _body(previous)
        first = _body(nxt)
        if (
            last
            and first
            and last[-1].kind in _RUNNING
            and first[0].kind in _RUNNING
            and not _SENTENCE_END.search(_plain(last[-1]))
        ):
            last[-1].text = f"{last[-1].text.rstrip()} {first[0].text.lstrip()}"
            nxt.elements = [
                element for element in nxt.elements if element is not first[0]
            ]
        nxt.elements = [
            element for element in nxt.elements if not _is_page_mark(element)
        ]
    return pages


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
    continues_previous: bool = False


def assign_element_ids(pages: list[PageModel]) -> list[PageModel]:
    for page in pages:
        for index, element in enumerate(page.elements, start=1):
            element.id = f"p{page.page}e{index}"
    return pages


TRUE_COPY_LINE = "/True Translated Copy/"
TRUE_TYPED_LINE = "/True Typed Copy/"


def is_true_copy(element: Element) -> bool:
    """The certification line. It is drawn in the margin, not in the body."""
    return element.id.endswith("true_copy")


def true_copy_text(pages: list[PageModel]) -> str:
    """The certification line already placed on the last page."""
    for page in pages:
        for element in page.elements:
            if is_true_copy(element) and element.english:
                return element.english
    return TRUE_COPY_LINE


def add_true_copy_line(
    pages: list[PageModel], *, translated: bool = True
) -> list[PageModel]:
    """Mark the last page. The PDF draws this in the bottom margin."""
    if pages:
        last = pages[-1]
        last.elements.append(
            Element(
                id=f"p{last.page}true_copy",
                kind="paragraph",
                english=TRUE_COPY_LINE if translated else TRUE_TYPED_LINE,
                align="center",
            )
        )
    return pages
