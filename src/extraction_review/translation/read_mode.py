"""Decide whether each PDF page must be read from its image.

Jev answers one page at a time, in order. A yes means that page has a
scan, a photo, or handwriting. A no means the extracted text is already
the printed words. The first yes sends the whole file through the scan
reader, so later pages are not checked.
"""

from __future__ import annotations

import os

import httpx
import pymupdf

from extraction_review.llm import (
    DEFAULT_BASE_URL,
    LLMError,
    LLMFatalError,
    LlmUsage,
    _headers,
    openrouter_max_attempts,
    parse_openrouter_usage,
)

from .blocks import open_pdf

JEV_MODEL = "typesafe/jev-1.14"
# A score above this sends the page through the scan path.
_OCR_PROBABILITY = 0.4


async def page_ocr_flags(
    pdf: bytes, *, client: httpx.AsyncClient | None = None
) -> tuple[list[bool], LlmUsage]:
    """Jev in page order. The first scan marks the whole file. A failure is a scan."""
    document = open_pdf(pdf)
    usage = LlmUsage(model=JEV_MODEL)
    flags: list[bool] = []
    try:
        page_count = document.page_count
        for page in document:
            image = page_image_jpeg(page)
            sample = " ".join((page.get_text("text") or "").split())[:1200]
            try:
                needs_ocr, call_usage = await _jev_needs_ocr(
                    image, sample, client=client
                )
            except LLMError:
                needs_ocr, call_usage = True, LlmUsage(model=JEV_MODEL)
            usage = usage.plus(call_usage)
            flags.append(needs_ocr)
            if needs_ocr:
                return [True] * page_count, usage
        return flags, usage
    finally:
        document.close()


def page_image_jpeg(page) -> bytes:
    from .sources import page_image

    return page_image(page, 120, jpeg=True)[0]


async def _jev_needs_ocr(
    image: bytes,
    sample: str,
    *,
    client: httpx.AsyncClient | None = None,
) -> tuple[bool, LlmUsage]:
    """Jev 1.14 yes-or-no: must this page be read from the image?"""
    payload, usage = await _post_decision(
        _decision_body(_fit_jpeg(image), sample), client=client
    )
    answers = payload.get("answers") if isinstance(payload, dict) else None
    answer = answers.get("needs_ocr") if isinstance(answers, dict) else None
    probability = 0.0
    if isinstance(answer, dict):
        try:
            probability = float(answer.get("noul") or 0)
        except (TypeError, ValueError):
            probability = 0.0
    return probability > _OCR_PROBABILITY, usage


def _decision_body(image: bytes, sample: str) -> dict:
    return {
        "model": JEV_MODEL,
        "state": [
            "Extracted text layer of this page:\n" + (sample or "(empty)"),
            {"type": "image_url", "image_url": {"url": _jpeg_url(image)}},
        ],
        "questions": {
            "needs_ocr": {
                "type": "noul",
                "instructions": (
                    "Must this page be read by OCR from the image, rather than "
                    "from the extracted text?"
                ),
                "criteria": {
                    "true": (
                        "The page is a scan or photograph, handwriting or a "
                        "filled blank must be read, or the extracted text is "
                        "not the words visible on the page."
                    ),
                    "false": (
                        "The extracted text is already the printed words. A "
                        "page number, stamp, or signature scribble alone does "
                        "not count."
                    ),
                },
            }
        },
    }


def _fit_jpeg(image: bytes) -> bytes:
    """Jev accepts JPEG sides from 280 to 1568 pixels."""
    picture = pymupdf.open(stream=image, filetype="jpeg")
    try:
        page = picture[0]
        longest = max(float(page.rect.width), float(page.rect.height))
        scale = 1.0 if longest <= 1568 else 1568 / longest
        if longest * scale < 280:
            scale = 280 / longest
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        return pixmap.tobytes("jpeg", jpg_quality=82)
    finally:
        picture.close()


async def _post_decision(
    body: dict,
    *,
    client: httpx.AsyncClient | None = None,
) -> tuple[dict, LlmUsage]:
    base_url = os.getenv("OPENROUTER_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=60)
    last_error: Exception | None = None
    try:
        for attempt in range(1, openrouter_max_attempts() + 1):
            response = await http.post(
                f"{base_url}/decisions",
                headers=_headers(),
                json=body,
            )
            status_code = response.status_code
            if status_code in {408, 409, 429} or status_code >= 500:
                last_error = LLMError(f"OpenRouter {status_code}")
                if attempt < openrouter_max_attempts():
                    continue
                raise last_error
            if status_code in {401, 402, 403}:
                raise LLMFatalError(f"OpenRouter {status_code}")
            if status_code >= 400:
                raise LLMError(f"OpenRouter {status_code}: {response.text[:240]}")
            payload = response.json()
            if not isinstance(payload, dict):
                raise LLMError("OpenRouter returned a non-object body")
            usage = parse_openrouter_usage(payload, model=JEV_MODEL)
            return payload, usage
        raise LLMError("OpenRouter request failed") from last_error
    finally:
        if owns_client:
            await http.aclose()


def _jpeg_url(image: bytes) -> str:
    import base64

    return "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii")
