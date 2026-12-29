"""Render a PDF page to a JPEG preview for the vision model."""

from __future__ import annotations

DEFAULT_PREVIEW_DPI = 160


def preview_dpi(raw: str | None = None) -> int:
    text = (raw or "").strip()
    try:
        value = int(text) if text else DEFAULT_PREVIEW_DPI
    except ValueError:
        value = DEFAULT_PREVIEW_DPI
    return min(240, max(72, value))


def render_page_jpeg(
    pdf_bytes: bytes,
    local_page: int,
    *,
    dpi: int = DEFAULT_PREVIEW_DPI,
) -> bytes:
    """Rasterize one 1-indexed local PDF page. Requires PyMuPDF."""
    import pymupdf

    document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        index = local_page - 1
        if index < 0 or index >= document.page_count:
            raise ValueError(
                f"local page {local_page} is outside 1..{document.page_count}"
            )
        page = document[index]
        pixmap = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
        try:
            return pixmap.tobytes("jpeg", jpg_quality=82)
        except TypeError:
            return pixmap.tobytes("jpeg")
    finally:
        document.close()


def jpeg_data_url(image_bytes: bytes) -> str:
    import base64

    encoded = base64.b64encode(image_bytes).decode("ascii")
    media = (
        "image/jpeg"
        if image_bytes.startswith(b"\xff\xd8\xff")
        else "image/webp"
        if image_bytes.startswith(b"RIFF")
        else "image/png"
    )
    return f"data:{media};base64,{encoded}"


def native_typography(pdf_bytes: bytes, local_page: int) -> dict | None:
    try:
        return _native_typography(pdf_bytes, local_page)
    except (ValueError, RuntimeError, KeyError, TypeError, IndexError, OverflowError):
        return None  # Optional measurements must never prevent image inspection.


def _native_typography(pdf_bytes: bytes, local_page: int) -> dict | None:
    """Measure visible body text only; hidden OCR is never font-size evidence.

    Baseline distances are measurements, not an automatic legal line-spacing
    verdict. Vision still assesses the rendered document's paragraph layout.
    """
    import collections
    import statistics
    from itertools import pairwise

    import pymupdf

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        page = doc[local_page - 1]
        spans = [
            s
            for s in page.get_texttrace()
            if s.get("type") != 3
            and s.get("opacity", 1) > 0.5
            and page.rect.height * 0.15 < s["bbox"][1] < page.rect.height * 0.90
        ]
        sizes = collections.Counter()
        for span in spans:
            count = sum(
                chr(c[0]).isalpha()
                for c in span.get("chars", [])
                if 0 <= c[0] <= 0x10FFFF
            )
            sizes[round(span["size"], 1)] += count
        if not sizes or sizes.most_common(1)[0][1] < 50:
            return None
        size, count = sizes.most_common(1)[0]
        baselines = sorted(
            {
                round(c[2][1], 1)
                for s in spans
                if abs(s["size"] - size) < 0.2
                for c in s.get("chars", [])
            }
        )
        gaps = [
            round(b - a, 1)
            for a, b in pairwise(baselines)
            if size * 0.8 <= b - a <= size * 3
        ]
        return {
            "source": "visible_pdf_text",
            "body_font_size_pt": size,
            "visible_letters": count,
            "median_baseline_gap_pt": round(statistics.median(gaps), 1)
            if len(gaps) >= 3
            else None,
            "spacing_caution": "Baseline distance alone does not identify the authored line-spacing multiplier.",
        }
