"""The English PDF: print HTML through headless Chromium.

The original page is not edited. Stamps, signatures, barcodes, and other
non-text marks were left out by the layout layer. When Chromium is missing,
PyMuPDF's Story sets the same HTML with simpler CSS.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import pymupdf

from .html_render import (
    BODY_PT,
    HEADING_PT,
    MARGIN_BOTTOM_PT,
    MARGIN_SIDE_PT,
    MARGIN_TOP_PT,
    PAGE_HEIGHT_PT,
    PAGE_WIDTH_PT,
    SMALL_PT,
    document_html,
    element_html,
)
from .page_model import PageModel, is_true_copy, true_copy_text

logger = logging.getLogger(__name__)

CHROMIUM_RENDERER = "chromium"
STORY_RENDERER = "pymupdf-story"

_STORY_CSS = f"""
body {{ font-family: serif; font-size: {BODY_PT}pt; line-height: 1.4; }}
div {{ margin: 0 0 7pt 0; }}
.center {{ text-align: center; }} .right {{ text-align: right; }} .justify {{ text-align: justify; }}
.page_number, .heading {{ font-weight: bold; }}
.heading, .large {{ font-size: {HEADING_PT}pt; }}
.small {{ font-size: {SMALL_PT}pt; }}
.quote {{ font-style: italic; margin-left: 36pt; }}
.footer_note {{ font-size: {SMALL_PT}pt; font-style: italic; }}
table {{ border-collapse: collapse; width: 100%; margin: 0 0 7pt 0; }}
td {{ vertical-align: top; padding: 2pt 4pt; font-size: {BODY_PT}pt; }}
table.ruled td {{ border: 0.6pt solid #000; }}
"""


def stamp_true_copy(pdf: bytes, pages: list[PageModel]) -> bytes:
    """Draw the certification line in the bottom margin of the last sheet."""
    if not any(is_true_copy(element) for page in pages for element in page.elements):
        return pdf
    with pymupdf.open(stream=pdf, filetype="pdf") as document:
        if not document.page_count:
            return pdf
        page = document[-1]
        band_top = PAGE_HEIGHT_PT - MARGIN_BOTTOM_PT
        rect = pymupdf.Rect(
            MARGIN_SIDE_PT,
            band_top + 24,
            PAGE_WIDTH_PT - MARGIN_SIDE_PT,
            PAGE_HEIGHT_PT - 18,
        )
        page.insert_textbox(
            rect,
            true_copy_text(pages),
            fontsize=BODY_PT,
            fontname="times-bold",
            align=pymupdf.TEXT_ALIGN_CENTER,
        )
        return document.tobytes()


async def render_pdf(pages: list[PageModel]) -> tuple[bytes, str]:
    """The PDF and which renderer made it."""
    html = document_html(pages)
    try:
        pdf = await chromium_pdf(html)
        return stamp_true_copy(pdf, pages), CHROMIUM_RENDERER
    except Exception as exc:  # noqa: BLE001 - any browser failure falls back to Story
        logger.warning("Chromium PDF failed, using PyMuPDF Story: %s", exc)
        return story_pdf(pages), STORY_RENDERER


async def chromium_pdf(html: str) -> bytes:
    from playwright.async_api import Error as PlaywrightError
    from playwright.async_api import async_playwright

    async with async_playwright() as playwright:
        try:
            browser = await playwright.chromium.launch()
        except PlaywrightError:
            # A developer machine may have Chrome but not Playwright's build.
            browser = await playwright.chromium.launch(channel="chrome")
        try:
            page = await browser.new_page()
            await page.set_content(html, wait_until="load")
            await page.evaluate("document.fonts.ready")
            return await page.pdf(
                width=f"{PAGE_WIDTH_PT / 72:.4f}in",
                height=f"{PAGE_HEIGHT_PT / 72:.4f}in",
                print_background=True,
                prefer_css_page_size=True,
            )
        finally:
            await browser.close()


async def html_page_images(html: str, *, dpi: int = 100) -> list[bytes]:
    """JPEG images of the rendered pages, for the visual review."""
    pdf = await chromium_pdf(html)
    images: list[bytes] = []
    with pymupdf.open(stream=pdf, filetype="pdf") as document:
        for page in document:
            images.append(page.get_pixmap(dpi=dpi).tobytes("jpeg", jpg_quality=80))
    return images


def story_pdf(pages: list[PageModel]) -> bytes:
    mediabox = pymupdf.Rect(0, 0, PAGE_WIDTH_PT, PAGE_HEIGHT_PT)
    where = mediabox + (MARGIN_SIDE_PT, MARGIN_TOP_PT, -MARGIN_SIDE_PT, -MARGIN_BOTTOM_PT)
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "english.pdf")
        writer = pymupdf.DocumentWriter(path)
        for page in pages or [PageModel(page=1)]:
            body = "".join(str(html) for html in map(element_html, page.elements) if html)
            story = pymupdf.Story(html=body or "<div></div>", user_css=_STORY_CSS)
            more, written = 1, 0
            while more and written < 50:
                device = writer.begin_page(mediabox)
                more, _filled = story.place(where)
                story.draw(device)
                writer.end_page()
                written += 1
        writer.close()
        return stamp_true_copy(Path(path).read_bytes(), pages)
