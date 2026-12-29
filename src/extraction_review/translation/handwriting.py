"""Handwritten fills on a scanned form, read by agreement.

One call finds the fills on the page image. All of a page's 400 DPI crops are
then read together, twice, and the fills whose reads differ once more. A word
is kept when two reads agree on it; the rest becomes [illegible] instead of a
guess.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import re
from collections import Counter

import httpx
import pymupdf
from pydantic import BaseModel

from extraction_review.llm import LLMError, LLMFatalError, LlmUsage

from .models import LAYOUT_MODEL
from .translate import call_openrouter_structured

logger = logging.getLogger(__name__)

ILLEGIBLE = "[illegible]"
CROP_DPI = 400
MAX_FILLS_PER_PAGE = 16
# A fill bigger than this is running handwriting, which the layout pass reads.
_MAX_FILL_AREA = 0.25
_PAD_X = 0.03
_PAD_Y = 0.012
_TOKEN = re.compile(r"[^\s/]+|/")
_NO_PUNCT = re.compile(r"[\"'“”‘’.,;:()\[\]\-–]")
_VOWEL_FOLD = str.maketrans({"ू": "ु", "ी": "ि", "ॉ": "ो", "ऑ": "ओ", "ॅ": "", "़": ""})

LOCATE_PROMPT = """List every handwritten fill-in on this scanned page: words written by hand on a blank or between printed lines, such as a name, number, date, place, or classification. Skip signature scribbles, stamps, and seals.
For each fill, give the printed words just before it as label ("" when there are none), and its box as [ymin, xmin, ymax, xmax] on a 0-1000 scale covering all of its lines.
Return JSON only."""

READ_PROMPT = """Each image is a crop of a scanned Indian legal form. For each crop, transcribe only the handwritten words after the printed label named for it, exactly as written and in the script they are written in. Do not translate, and do not add words that are not written. Return JSON only."""


class FillBox(BaseModel):
    label: str
    box: list[int]


class LocatedFills(BaseModel):
    fills: list[FillBox]


class FillReads(BaseModel):
    reads: list[str]


class Fill(BaseModel):
    label: str
    text: str
    reads: list[str]
    agreed: bool


def _norm(token: str) -> str:
    """A spelling key: handwriting does not separate short and long vowel signs."""
    return _NO_PUNCT.sub("", token.translate(_VOWEL_FOLD)).lower()


def _join(tokens: list[str]) -> str:
    out = ""
    for token in tokens:
        if token == "/" or out.endswith("/") or not out:
            out += token
        else:
            out += " " + token
    return out


def consensus(reads: list[str]) -> tuple[str, bool]:
    """Words two reads agree on; the rest collapses to [illegible]."""
    cleaned = [" ".join(read.split()) for read in reads if read and read.strip()]
    if not cleaned:
        return "", True
    token_lists = [_TOKEN.findall(read) for read in cleaned]
    squashed = ["".join(_norm(token) for token in tokens) for tokens in token_lists]
    whole = Counter(squashed)
    best, count = whole.most_common(1)[0]
    if count >= 2:
        return cleaned[squashed.index(best)], True
    keys = [{_norm(token) for token in tokens} for tokens in token_lists]

    def supported(token: str) -> bool:
        key = _norm(token)
        if not key:
            return True
        # A word written joined in one read and split in another still agrees.
        votes = sum(
            key in token_keys or (len(key) >= 3 and key in joined)
            for token_keys, joined in zip(keys, squashed, strict=True)
        )
        return votes >= 2

    def score(tokens: list[str]) -> int:
        return sum(supported(token) for token in tokens if token != "/")

    base = max(token_lists, key=score)
    kept: list[str] = []
    for token in base:
        if token == "/" or supported(token):
            kept.append(token)
        elif not kept or kept[-1] != ILLEGIBLE:
            kept.append(ILLEGIBLE)
    while kept and kept[0] == "/":
        kept.pop(0)
    while kept and kept[-1] == "/":
        kept.pop()
    return _join(kept), ILLEGIBLE not in kept


def _crop(page: pymupdf.Page, box: list[int]) -> bytes | None:
    if len(box) != 4:
        return None
    y0, x0, y1, x1 = (max(0.0, min(1.0, value / 1000)) for value in box)
    if y1 <= y0 or x1 <= x0 or (y1 - y0) * (x1 - x0) > _MAX_FILL_AREA:
        return None
    rect = page.rect
    clip = pymupdf.Rect(
        max(0.0, x0 - _PAD_X) * rect.width,
        max(0.0, y0 - _PAD_Y) * rect.height,
        min(1.0, x1 + _PAD_X) * rect.width,
        min(1.0, y1 + _PAD_Y) * rect.height,
    )
    return page.get_pixmap(dpi=CROP_DPI, clip=clip).tobytes("png")


def _image_part(data: bytes, mime: str) -> dict:
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64," + base64.b64encode(data).decode()}}


async def _read_batch(
    items: list[tuple[str, bytes]],
    *,
    model: str,
    client: httpx.AsyncClient | None,
) -> tuple[list[str], LlmUsage]:
    """One read of every crop in a single call, in order."""
    content: list[dict] = [
        {
            "type": "text",
            "text": f"{len(items)} crops follow, numbered from 1. Return one read per crop, in order.",
        }
    ]
    for number, (label, crop) in enumerate(items, start=1):
        content.append({"type": "text", "text": f'Crop {number}: the handwriting after "{label}".'})
        content.append(_image_part(crop, "image/png"))
    out, usage, _payload = await call_openrouter_structured(
        model=model,
        system_prompt=READ_PROMPT,
        user_content=content,
        response_model=FillReads,
        client=client,
        max_tokens=6000,
    )
    reads = [str(text) for text in out.reads]  # type: ignore[attr-defined]
    return (reads + [""] * len(items))[: len(items)], usage


async def page_fills(
    page: pymupdf.Page,
    image_jpeg: bytes,
    *,
    model: str = LAYOUT_MODEL,
    client: httpx.AsyncClient | None = None,
) -> tuple[list[Fill], LlmUsage]:
    """The handwritten fills on one page. Empty when the model calls fail."""
    usage = LlmUsage(model=model)
    try:
        located, call_usage, _payload = await call_openrouter_structured(
            model=model,
            system_prompt=LOCATE_PROMPT,
            user_content=[{"type": "text", "text": "Find the handwritten fills."}, _image_part(image_jpeg, "image/jpeg")],
            response_model=LocatedFills,
            client=client,
            max_tokens=4000,
        )
    except LLMFatalError:
        raise
    except LLMError as exc:
        logger.warning("handwriting pass failed on page %s: %s", page.number + 1, exc)
        return [], usage
    usage = usage.plus(call_usage)
    items: list[tuple[str, bytes]] = []
    for item in located.fills[:MAX_FILLS_PER_PAGE]:  # type: ignore[attr-defined]
        crop = _crop(page, item.box)
        if crop is not None:
            items.append((item.label, crop))
    if not items:
        return [], usage
    try:
        batches = await asyncio.gather(*(_read_batch(items, model=model, client=client) for _ in range(2)))
        reads = [[batch[0][index] for batch in batches] for index in range(len(items))]
        for _texts, batch_usage in batches:
            usage = usage.plus(batch_usage)
        open_items = [index for index, texts in enumerate(reads) if not consensus(texts)[1]]
        if open_items:
            third, third_usage = await _read_batch(
                [items[index] for index in open_items], model=model, client=client
            )
            usage = usage.plus(third_usage)
            for index, text in zip(open_items, third, strict=True):
                reads[index].append(text)
    except LLMFatalError:
        raise
    except LLMError as exc:
        logger.warning("handwriting reads failed on page %s: %s", page.number + 1, exc)
        return [], usage
    fills: list[Fill] = []
    for (label, _crop_png), texts in zip(items, reads, strict=True):
        text, agreed = consensus(texts)
        if text:
            fills.append(Fill(label=label, text=text, reads=texts, agreed=agreed))
    return fills, usage


def fills_note(fills: list[Fill]) -> str:
    """The layout prompt section that makes the agreed reads authoritative."""
    if not fills:
        return ""
    lines = [f'- after "{fill.label}": {fill.text}' if fill.label else f"- {fill.text}" for fill in fills]
    return (
        "Handwritten fills, read from zoomed crops by agreement. Use these words exactly for the "
        f"handwriting, in place of your own reading; keep {ILLEGIBLE} where it appears:\n"
        + "\n".join(lines)
    )


def unagreed(fills: list[Fill]) -> list[str]:
    """Review entries for fills whose reads did not agree."""
    return [
        f"handwriting after {fill.label!r}: {' | '.join(fill.reads)}"
        for fill in fills
        if not fill.agreed
    ]
