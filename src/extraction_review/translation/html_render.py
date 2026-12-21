"""English pages as print HTML in the Supreme Court house format.

Every copy, whether the source was typed, scanned, handwritten, or mixed, is a
typed document: A4, 1 inch margins, Times New Roman, 12 pt text, 14 pt
headings, and 10 pt notes. Boxes, tables, and numbered or bulleted points keep
their shape; images, stamps, and decorations are never drawn. A page the
layout call marks as the same document stays in the same flow. Any other
source page starts its own English page.
"""

from __future__ import annotations

import re

from jinja2 import Environment
from markupsafe import Markup

from .layout import sanitize_inline
from .page_model import Element, PageModel, is_true_copy
from .translate import clean_english

PAGE_WIDTH_PT = 595.28
PAGE_HEIGHT_PT = 841.89
MARGIN_TOP_PT = 72.0
MARGIN_BOTTOM_PT = 72.0
MARGIN_SIDE_PT = 72.0
FONT_FAMILY = "Times New Roman"
BODY_PT = 12.0
HEADING_PT = 14.0
SMALL_PT = 10.0
LINE_SPACING = 1.5

_LINK = re.compile(
    r"(?<![\w@/])((?:https?://|www\.)[^\s<]+[^\s<.,;)]|[\w.+-]+@[\w-]+(?:\.[\w-]+)+)"
)
LIST_MARKER = re.compile(
    r"^\s*((?:\(?[0-9]{1,3}[.)]|\(?[ivxlcdm]{1,6}[.)]|\(?[a-zA-Z][.)]|[•●▪◦‣➤►▶✓✔◆○\-–*]))\s+(.*)$",
    re.DOTALL,
)

CSS = f"""
@page {{ size: A4; margin: {MARGIN_TOP_PT}pt {MARGIN_SIDE_PT}pt {MARGIN_BOTTOM_PT}pt {MARGIN_SIDE_PT}pt; }}
* {{ box-sizing: border-box; }}
html, body {{ margin: 0; padding: 0; }}
body {{ font-family: "{FONT_FAMILY}", "Liberation Serif", Times, serif; color: #000; }}
.page {{ break-before: page; page-break-before: always; }}
.page.flow, .page:first-child {{ break-before: auto; page-break-before: auto; }}
.content {{ font-size: {BODY_PT}pt; line-height: {LINE_SPACING}; }}
.el {{ margin: 0 0 0.6em 0; }}
.left {{ text-align: left; }} .center {{ text-align: center; }}
.right {{ text-align: right; }} .justify {{ text-align: justify; }}
.indent-1 {{ margin-left: 0.5in; }} .indent-2 {{ margin-left: 1in; }} .indent-3 {{ margin-left: 1.5in; }}
.first-indent {{ text-indent: 0.5in; }}
.small {{ font-size: {SMALL_PT}pt; }} .large {{ font-size: {HEADING_PT}pt; }}
.gap-small {{ margin-top: 0.8em; }} .gap-large {{ margin-top: 2em; }}
.page_number {{ font-weight: bold; }}
.heading {{ font-size: {HEADING_PT}pt; font-weight: bold; margin-top: 0.3em; }}
.heading.small {{ font-size: {BODY_PT}pt; }}
.quote {{ font-style: italic; margin-left: 0.5in; margin-right: 0.5in; }}
.list_item {{ display: flex; }}
.list_item .marker {{ flex: 0 0 0.5in; text-indent: 0; }}
.list_item .body {{ flex: 1 1 auto; }}
table {{ border-collapse: collapse; width: 100%; break-inside: auto; }}
tr {{ break-inside: avoid; }}
td {{ vertical-align: top; padding: 0.1em 0.5em 0.1em 0; text-indent: 0; text-align: left; line-height: 1.3; }}
td.emblem {{ text-align: center; vertical-align: middle; }}
table.lv td:first-child {{ width: 40%; }}
table.ruled td {{ border: 0.75pt solid #000; padding: 0.3em 0.5em; }}
.signature_block {{ margin-top: 1.5em; break-inside: avoid; }}
.footer_note {{ font-size: {SMALL_PT}pt; font-style: italic; text-align: justify; margin-top: 1.5em; }}
hr.rule {{ border: 0; border-top: 0.75pt solid #000; margin: 0.4em 0; }}
a {{ color: inherit; text-decoration: underline; }}
"""

_TEMPLATE = Environment(autoescape=True).from_string(
    """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{{ title }}</title>
<style>{{ css }}</style></head>
<body>
{%- for page in pages %}
<section class="page{% if page.flow %} flow{% endif %}" data-source-page="{{ page.number }}"><div class="content">
{%- for item in page.elements %}
{{ item }}
{%- endfor %}
</div></section>
{%- endfor %}
</body></html>
"""
)


def inline_html(text: str | None) -> Markup:
    """English text with only <b>, <i>, <u>, links, and line breaks."""
    safe = sanitize_inline(clean_english(text or ""))
    linked = _LINK.sub(lambda match: f'<a href="{_href(match.group(1))}">{match.group(1)}</a>', safe)
    return Markup(linked.replace("\n", "<br>"))


def _href(target: str) -> str:
    if "@" in target and not target.startswith(("http", "www.")):
        return "mailto:" + target
    return target if target.startswith("http") else "http://" + target


def _classes(element: Element, *extra: str) -> str:
    names = ["el", element.kind, element.align, *extra]
    if element.indent:
        names.append(f"indent-{element.indent}")
    if element.size != "normal":
        names.append(element.size)
    if element.gap_before != "none":
        names.append(f"gap-{element.gap_before}")
    return " ".join(names)


def element_html(element: Element) -> Markup | None:
    if is_true_copy(element):
        return None
    if element.kind == "rule":
        return Markup('<hr class="rule">')
    if element.kind in {"label_value", "table"}:
        rows = element.english_rows or []
        if not rows:
            return None
        table_class = "lv" if element.kind == "label_value" else "ruled"
        body = "".join(
            "<tr>"
            + "".join(
                f'<td class="emblem">{inline_html(cell)}</td>' if "[EMBLEM]" in cell else f"<td>{inline_html(cell)}</td>"
                for cell in row
            )
            + "</tr>"
            for row in rows
        )
        return Markup(f'<table class="{_classes(element, table_class)}">{body}</table>')
    if not (element.english or "").strip():
        return None
    if element.kind == "list_item":
        match = LIST_MARKER.match(clean_english(element.english))
        # A long numbered paragraph is body text. A hanging indent is for a short point.
        if match and len(match.group(2)) <= 80:
            return Markup(
                f'<div class="{_classes(element)}"><span class="marker">{inline_html(match.group(1))}</span>'
                f'<span class="body">{inline_html(match.group(2))}</span></div>'
            )
    extra = ("first-indent",) if element.first_line_indent else ()
    return Markup(f'<div class="{_classes(element, *extra)}">{inline_html(element.english)}</div>')


def document_html(pages: list[PageModel], *, title: str = "English translation") -> str:
    rendered = []
    for page in pages:
        items = [html for html in (element_html(element) for element in page.elements) if html]
        rendered.append(
            {"number": page.page, "elements": items, "flow": page.flows}
        )
    return _TEMPLATE.render(title=title, css=Markup(CSS), pages=rendered)
