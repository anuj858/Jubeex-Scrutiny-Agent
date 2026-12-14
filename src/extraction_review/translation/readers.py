"""Scan readers. Low uses OpenRouter Mistral OCR. High uses Sarvam Parse.

Each request is one page group, never an unbounded PDF. The words that come
back stay in the source language and use the same block schema as typed pages.
"""

from __future__ import annotations

import asyncio
import base64
import html
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import httpx
import pymupdf
from pydantic import ValidationError

from extraction_review.llm import LlmUsage

from .blocks import open_pdf, placed_block
from .models import (
    MISTRAL_OCR_ENGINE,
    MISTRAL_OCR_FALLBACK_MODEL,
    MISTRAL_OCR_FORMAT_MODEL,
    MISTRAL_PAGE_GROUP,
    SARVAM_PAGE_GROUP,
    Block,
    BlockType,
    SourceBatch,
    assign_block_ids,
    rows_text,
)
from .translate import post_openrouter

SARVAM_PARSE_URL = "https://api.sarvam.ai/doc-ai/v1/job/parse"
SARVAM_API = "https://api.sarvam.ai"
_SARVAM_TERMINAL = {"completed", "partially_completed", "failed", "rejected"}
_SARVAM_LANGUAGES = {
    "hi": "hi-IN",
    "hindi": "hi-IN",
    "pa": "pa-IN",
    "punjabi": "pa-IN",
    "kn": "kn-IN",
    "kannada": "kn-IN",
    "ta": "ta-IN",
    "tamil": "ta-IN",
    "gu": "gu-IN",
    "gujarati": "gu-IN",
    "mr": "mr-IN",
    "marathi": "mr-IN",
    "te": "te-IN",
    "telugu": "te-IN",
    "ml": "ml-IN",
    "malayalam": "ml-IN",
    "or": "od-IN",
    "od": "od-IN",
    "odia": "od-IN",
    "oriya": "od-IN",
    "bn": "bn-IN",
    "bengali": "bn-IN",
    "as": "as-IN",
    "assamese": "as-IN",
    "ne": "ne-IN",
    "nepali": "ne-IN",
    "ur": "ur-IN",
    "urdu": "ur-IN",
    "sa": "sa-IN",
    "sanskrit": "sa-IN",
    "kok": "kok-IN",
    "konkani": "kok-IN",
    "mai": "mai-IN",
    "maithili": "mai-IN",
    "sd": "sd-IN",
    "sindhi": "sd-IN",
    "brx": "brx-IN",
    "bodo": "brx-IN",
    "doi": "doi-IN",
    "dogri": "doi-IN",
    "ks": "ks-IN",
    "kashmiri": "ks-IN",
    "mni": "mni-IN",
    "manipuri": "mni-IN",
    "meitei": "mni-IN",
    "sat": "sat-IN",
    "santali": "sat-IN",
    "en": "en-IN",
    "english": "en-IN",
}
_TAG_TYPES = {
    "title": "heading",
    "heading": "heading",
    "header": "heading",
    "section-header": "heading",
    "section_header": "heading",
    "h1": "heading",
    "h2": "heading",
    "h3": "heading",
    "list": "list_item",
    "list-item": "list_item",
    "list_item": "list_item",
    "table": "table",
    "paragraph": "paragraph",
    "text": "paragraph",
}
_HEADING = re.compile(r"^(#{1,6})\s+(\S.*)$")
_MD_ORDERED = re.compile(r"^(\d{1,3})[.)]\s+(\S.*)$")
_MD_BULLET = re.compile(r"^[-*•]\s+(\S.*)$")
_MD_RULE = re.compile(r"^:?-{3,}:?$")
_TR = re.compile(r"<tr[^>]*>(.*?)</tr>", re.IGNORECASE | re.DOTALL)
_TD = re.compile(r"<t[dh][^>]*>(.*?)</t[dh]>", re.IGNORECASE | re.DOTALL)
_HTML_TAG = re.compile(r"<[^>]+>")


def page_groups(page_count: int, group_size: int) -> list[tuple[int, int]]:
    groups: list[tuple[int, int]] = []
    start = 0
    size = max(1, group_size)
    while start < page_count:
        groups.append((start, min(page_count, start + size)))
        start += size
    return groups


def slice_pdf(pdf: bytes, start: int, end: int) -> bytes:
    source = open_pdf(pdf)
    output = pymupdf.open()
    try:
        output.insert_pdf(source, from_page=start, to_page=end - 1)
        return output.tobytes()
    finally:
        source.close()
        output.close()


def sarvam_language(source_language: str | None) -> str | None:
    if not source_language:
        return None
    token = source_language.strip().replace("_", "-")
    mapped = _SARVAM_LANGUAGES.get(token.lower())
    if mapped:
        return mapped
    if re.fullmatch(r"[a-z]{2,3}-[A-Za-z]{2}", token):
        return token
    return None


def sarvam_form(source_language: str | None) -> dict[str, str]:
    form = {"output_format": "json", "content_type": "mixed"}
    language = sarvam_language(source_language)
    if language:
        form["language"] = language
    return form


def mistral_ocr_body(
    pdf: bytes,
    *,
    source_language: str | None,
) -> dict[str, Any]:
    encoded = base64.b64encode(pdf).decode("ascii")
    hint = f" The document may be in {source_language}." if source_language else ""
    prompt = (
        "Read this scanned legal PDF with OCR. Return JSON blocks in the source "
        "language. Do not translate. Do not invent case numbers, dates, or amounts. "
        'Schema: {"blocks":[{"page":1,"type":"heading|paragraph|list_item|table",'
        '"level":1,"ordered":true,"source":"source text","rows":[["cell"]]}]}. '
        "page starts at 1 for this file. Copy the OCR words into source."
        f"{hint}"
    )
    return {
        "model": MISTRAL_OCR_FORMAT_MODEL,
        "models": [MISTRAL_OCR_FORMAT_MODEL, MISTRAL_OCR_FALLBACK_MODEL],
        "temperature": 0,
        "max_tokens": 8000,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "file",
                        "file": {
                            "filename": "pages.pdf",
                            "file_data": f"data:application/pdf;base64,{encoded}",
                        },
                    },
                ],
            }
        ],
        "plugins": [
            {"id": "file-parser", "pdf": {"engine": MISTRAL_OCR_ENGINE}},
        ],
    }


def annotation_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    message = (choices[0].get("message") if choices else {}) or {}
    texts: list[str] = []
    for annotation in message.get("annotations") or []:
        if not isinstance(annotation, dict):
            continue
        content = (annotation.get("file") or {}).get("content")
        if isinstance(content, str) and content.strip():
            texts.append(content)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict) or part.get("type") != "text":
                    continue
                text = str(part.get("text") or "")
                if text.startswith(("<file", "</file")):
                    continue
                texts.append(text)
    return html.unescape("\n".join(texts)).strip()


def blocks_from_markdown(text: str, *, page: int) -> list[Block]:
    blocks: list[Block] = []
    paragraph: list[str] = []
    lines = text.replace("\r\n", "\n").split("\n")

    def flush() -> None:
        source = " ".join(paragraph).strip()
        paragraph.clear()
        if source:
            blocks.append(Block(id="", page=page, type="paragraph", source=source))

    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if not line:
            flush()
            index += 1
            continue
        if line.startswith("|") and line.count("|") >= 2:
            flush()
            table_lines: list[str] = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index].strip())
                index += 1
            rows = _markdown_rows(table_lines)
            if rows:
                blocks.append(
                    Block(
                        id="",
                        page=page,
                        type="table",
                        source=rows_text(rows),
                        rows=rows,
                    )
                )
            continue
        heading = _HEADING.match(line)
        if heading:
            flush()
            blocks.append(
                Block(
                    id="",
                    page=page,
                    type="heading",
                    level=min(len(heading.group(1)), 3),
                    source=html.unescape(heading.group(2).strip()),
                )
            )
            index += 1
            continue
        ordered = _MD_ORDERED.match(line)
        bullet = _MD_BULLET.match(line)
        if ordered or bullet:
            flush()
            blocks.append(
                Block(
                    id="",
                    page=page,
                    type="list_item",
                    ordered=ordered is not None,
                    source=html.unescape(line),
                )
            )
            index += 1
            continue
        paragraph.append(html.unescape(line))
        index += 1
    flush()
    return [block for block in blocks if block.source.strip() or block.rows]


def _markdown_rows(lines: list[str]) -> list[list[str]]:
    rows: list[list[str]] = []
    for line in lines:
        cells = [html.unescape(cell.strip()) for cell in line.strip("|").split("|")]
        if cells and all(_MD_RULE.fullmatch(cell.replace(" ", "")) for cell in cells):
            continue
        if any(cell for cell in cells):
            rows.append(cells)
    return rows


def blocks_from_mistral_payload(payload: dict[str, Any], *, page: int) -> list[Block]:
    """Prefer the OCR annotation. Fall back to JSON only when OCR text is absent."""
    text = annotation_text(payload)
    if text:
        return blocks_from_markdown(text, page=page)
    choices = payload.get("choices") or []
    message = (choices[0].get("message") if choices else {}) or {}
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    if not isinstance(content, str) or len(content.strip()) < 20:
        return []
    try:
        from .translate import load_json_content

        data = load_json_content(content)
    except (ValueError, TypeError):
        return blocks_from_markdown(content, page=page)
    return blocks_from_schema(
        data if isinstance(data, dict) else {}, page_offset=page - 1
    )


def blocks_from_schema(payload: dict[str, Any], *, page_offset: int) -> list[Block]:
    try:
        batch = SourceBatch.model_validate(payload)
    except ValidationError:
        return []
    blocks: list[Block] = []
    for item in batch.blocks:
        page = page_offset + max(int(item.page or 1), 1)
        rows = item.rows
        source = item.source.strip() or rows_text(rows)
        if not source and not rows:
            continue
        block_type: BlockType = item.type
        ordered = item.ordered
        if block_type == "list_item" and ordered is None:
            ordered = bool(_MD_ORDERED.match(source))
        blocks.append(
            Block(
                id="",
                page=page,
                type=block_type,
                level=item.level,
                ordered=ordered if block_type == "list_item" else None,
                source=source,
                rows=rows if block_type == "table" else None,
            )
        )
    return blocks


def blocks_from_sarvam_payload(payload: Any, *, page_offset: int) -> list[Block]:
    found: list[dict[str, Any]] = []
    _walk_sarvam(payload, 1, found)
    blocks: list[Block] = []
    for item in found:
        block_type = _TAG_TYPES.get(str(item.get("tag") or "").strip().lower())
        if block_type is None:
            continue
        reported = int(item.get("page") or 1)
        page = page_offset + max(reported, 1)
        rows = _coerce_rows(item.get("rows"))
        text = str(item.get("text") or "").strip()
        if block_type == "table" and not rows:
            rows = _html_rows(text)
        if block_type == "list_item" and item.get("ordered") is None:
            ordered = bool(_MD_ORDERED.match(text))
        else:
            ordered = item.get("ordered")
        source = text or rows_text(rows)
        if block_type == "table":
            source = rows_text(rows) or _HTML_TAG.sub(" ", text)
            source = " ".join(source.split())
        if not source and not rows:
            continue
        level = 1 if str(item.get("tag") or "").lower() in {"title", "h1"} else 2
        blocks.append(
            Block(
                id="",
                page=page,
                type=block_type,
                level=level if block_type == "heading" else None,
                ordered=bool(ordered) if block_type == "list_item" else None,
                source=source,
                rows=rows if block_type == "table" else None,
            )
        )
    return blocks


def _walk_sarvam(node: Any, page: int, found: list[dict[str, Any]]) -> None:
    if isinstance(node, list):
        for item in node:
            _walk_sarvam(item, page, found)
        return
    if not isinstance(node, dict):
        return
    page_no = node.get("page_number", node.get("page", page))
    try:
        page_no = int(page_no)
    except (TypeError, ValueError):
        page_no = page
    tag = (
        node.get("tag")
        or node.get("block_type")
        or node.get("label")
        or node.get("type")
    )
    text = node.get("text")
    if text is None:
        text = node.get("content") if isinstance(node.get("content"), str) else None
    children = any(
        isinstance(node.get(key), (dict, list))
        for key in ("blocks", "elements", "children")
    )
    if (
        isinstance(tag, str)
        and _TAG_TYPES.get(tag.strip().lower())
        and text is not None
        and not children
    ):
        found.append(
            {
                "tag": tag,
                "text": text,
                "page": page_no,
                "rows": node.get("rows") or node.get("cells"),
                "ordered": node.get("ordered"),
            }
        )
        return
    for value in node.values():
        if isinstance(value, (dict, list)):
            _walk_sarvam(value, page_no, found)


def _coerce_rows(value: Any) -> list[list[str]] | None:
    if not isinstance(value, list) or not value:
        return None
    rows: list[list[str]] = []
    for row in value:
        if isinstance(row, list):
            rows.append([str(cell or "").strip() for cell in row])
        elif isinstance(row, dict):
            cells = row.get("cells") or row.get("columns") or []
            if isinstance(cells, list):
                rows.append(
                    [
                        str(
                            cell.get("text") if isinstance(cell, dict) else cell or ""
                        ).strip()
                        for cell in cells
                    ]
                )
    return rows or None


def _html_rows(text: str) -> list[list[str]] | None:
    rows: list[list[str]] = []
    for row_html in _TR.findall(text or ""):
        cells = [
            " ".join(_HTML_TAG.sub(" ", cell).split()) for cell in _TD.findall(row_html)
        ]
        if any(cells):
            rows.append(cells)
    return rows or None


async def read_scanned_blocks(
    pdf: bytes,
    *,
    model_tier: str,
    source_language: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> tuple[list[Block], int, LlmUsage]:
    document = open_pdf(pdf)
    try:
        page_count = int(document.page_count)
    finally:
        document.close()
    if model_tier == "low":
        return await _read_mistral(
            pdf,
            page_count=page_count,
            source_language=source_language,
            client=client,
        )
    if model_tier == "high":
        blocks, pages = await _read_sarvam(
            pdf,
            page_count=page_count,
            source_language=source_language,
            client=client,
        )
        return blocks, pages, LlmUsage(model=SARVAM_PARSE_URL)
    raise ValueError("model_tier must be high or low")


async def _read_mistral(
    pdf: bytes,
    *,
    page_count: int,
    source_language: str | None,
    client: httpx.AsyncClient | None,
) -> tuple[list[Block], int, LlmUsage]:
    blocks: list[Block] = []
    usage = LlmUsage(model=MISTRAL_OCR_FORMAT_MODEL)
    for start, end in page_groups(page_count, MISTRAL_PAGE_GROUP):
        part = slice_pdf(pdf, start, end)
        payload, call_usage = await post_openrouter(
            mistral_ocr_body(part, source_language=source_language),
            client=client,
        )
        usage = usage.plus(call_usage)
        page_blocks = blocks_from_mistral_payload(payload, page=start + 1)
        if not page_blocks:
            raise RuntimeError(
                f"Mistral OCR returned no text for pages {start + 1}-{end}."
            )
        blocks.extend(page_blocks)
    return assign_block_ids(blocks), page_count, usage


async def _read_sarvam(
    pdf: bytes,
    *,
    page_count: int,
    source_language: str | None,
    client: httpx.AsyncClient | None,
) -> tuple[list[Block], int]:
    key = (os.getenv("SARVAM_API_KEY") or "").strip()
    if not key:
        raise RuntimeError("SARVAM_API_KEY is not set")
    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=180)
    blocks: list[Block] = []
    pages = 0
    try:
        for start, end in page_groups(page_count, SARVAM_PAGE_GROUP):
            part = slice_pdf(pdf, start, end)
            part_blocks, part_pages = await _sarvam_group(
                http,
                part,
                api_key=key,
                source_language=source_language,
                page_offset=start,
            )
            blocks.extend(part_blocks)
            pages += part_pages
    finally:
        if owns_client:
            await http.aclose()
    if not blocks:
        raise RuntimeError("Sarvam Parse returned no text blocks.")
    return assign_block_ids(blocks), pages or page_count


async def _sarvam_group(
    client: httpx.AsyncClient,
    pdf: bytes,
    *,
    api_key: str,
    source_language: str | None,
    page_offset: int,
) -> tuple[list[Block], int]:
    headers = {"api-subscription-key": api_key}
    response = await client.post(
        SARVAM_PARSE_URL,
        headers=headers,
        data=sarvam_form(source_language),
        files={"file": ("pages.pdf", pdf, "application/pdf")},
    )
    if response.status_code >= 400:
        raise RuntimeError(f"Sarvam Parse failed ({response.status_code})")
    job_id = str((response.json() or {}).get("job_id") or "").strip()
    if not job_id:
        raise RuntimeError("Sarvam Parse did not return a job id")
    pages = 0
    for _poll in range(90):
        status_response = await client.get(
            f"{SARVAM_API}/doc-ai/v1/job/{job_id}/status",
            headers=headers,
        )
        if status_response.status_code >= 400:
            raise RuntimeError(f"Sarvam Parse failed ({status_response.status_code})")
        body = status_response.json() or {}
        status = str(body.get("status") or "").lower()
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        pages = int(usage.get("pages_processed") or pages)
        if status in {"completed", "partially_completed"}:
            results = await client.get(
                f"{SARVAM_API}/doc-ai/v1/job/{job_id}/results",
                headers=headers,
            )
            if results.status_code >= 400:
                raise RuntimeError(f"Sarvam Parse failed ({results.status_code})")
            return (
                blocks_from_sarvam_payload(results.json(), page_offset=page_offset),
                pages,
            )
        if status in _SARVAM_TERMINAL:
            raise RuntimeError(f"Sarvam Parse {status}")
        await asyncio.sleep(2)
    raise RuntimeError("Sarvam Parse timed out")


_OCR_LANGS = (
    "eng",
    "hin",
    "mar",
    "san",
    "nep",
    "urd",
    "pan",
    "guj",
    "ben",
    "tam",
    "tel",
    "kan",
    "mal",
    "ori",
)
# Tesseract OSD script name -> the language models for that script.
_SCRIPT_LANGS: dict[str, tuple[str, ...]] = {
    "Devanagari": ("hin", "mar"),
    "Bengali": ("ben", "asm"),
    "Gurmukhi": ("pan",),
    "Gujarati": ("guj",),
    "Oriya": ("ori",),
    "Tamil": ("tam",),
    "Telugu": ("tel",),
    "Kannada": ("kan",),
    "Malayalam": ("mal",),
    "Arabic": ("urd", "snd"),
    "Georgian": ("kat",),
    "Latin": (),
}
_OSD_SCRIPT = re.compile(
    r"^Script:\s*(\S+)\s+Script confidence:\s*([\d.]+)", re.MULTILINE
)
# Clean printed pages score 7 and up; handwriting and stamps score under 2.5
# and are often given the wrong script.
_MIN_SCRIPT_CONFIDENCE = 3.0
_COLUMN_SPLIT = 12.0
_SHORT_LATIN = {"no", "id", "of", "mr", "vs", "afr"}
_ocr_language_cache: str | None = None


def read_positioned_blocks(
    pdf: bytes, *, extra_langs: tuple[str, ...] = ()
) -> list[Block]:
    """Lines from Tesseract, joined into the paragraphs of a new document."""
    if not _tesseract_bin():
        return []
    # One script family per pass. Mixing every Indic model in one pass
    # invents letters on the logo and the stamp.
    passes = [
        _joined_langs(("eng", *_SCRIPT_LANGS.get(_pdf_script(pdf), ("hin", "mar"))))
    ]
    if extra_langs:
        passes.append(_joined_langs(("eng", *extra_langs)))
    best: list[Block] = []
    best_length = 0
    seen: set[str] = set()
    for languages in passes:
        if not languages or languages in seen:
            continue
        seen.add(languages)
        blocks = _read_with_languages(pdf, languages)
        length = sum(len(block.source) for block in blocks)
        if length > best_length:
            best = blocks
            best_length = length
    if best_length >= 40:
        return best
    fallback = _joined_langs(_OCR_LANGS)
    if not fallback or fallback in seen:
        return best
    return _read_with_languages(pdf, fallback) or best


def blocks_from_ocr_tsv(
    tsv: str,
    *,
    page: int,
    page_width: float,
    scale: float = 1.0,
) -> list[Block]:
    segments = _unstack(_segments_from_tsv(tsv, scale=scale))
    if not segments:
        return []
    groups: list[list[dict[str, Any]]] = []
    for segment in segments:
        group = _column_group(groups, segment)
        if group is None:
            groups.append([segment])
        else:
            group.append(segment)
    blocks: list[Block] = []
    for group in groups:
        block = placed_block(
            group,
            page_number=page,
            page_width=page_width,
        )
        block.source = _reading_text(group)
        if block.align == "center" and len(group) == 1 and len(block.source) <= 80:
            block.bold = True
        if block.source:
            blocks.append(block)
    return _flow_blocks(_without_duplicates(blocks), page_width)


def _reading_text(lines: list[dict[str, Any]]) -> str:
    """Short lines keep their breaks. A long line joins the paragraph."""
    pieces: list[str] = []
    for line in lines:
        text = " ".join(str(line.get("text") or "").split())
        if not text:
            continue
        if not pieces:
            pieces.append(text)
            continue
        if len(pieces[-1].split("\n")[-1]) <= 70 and len(text) <= 70:
            pieces[-1] = pieces[-1] + "\n" + text
        else:
            pieces[-1] = pieces[-1] + " " + text
    return pieces[0] if pieces else ""


def _flow_blocks(blocks: list[Block], page_width: float) -> list[Block]:
    """One reading of the page: fill-in words join the sentence they sit in."""
    pages: dict[int, list[Block]] = {}
    for block in blocks:
        pages.setdefault(block.page, []).append(block)
    flowed: list[Block] = []
    for page in sorted(pages):
        flowed.extend(_flow_page(pages[page], page_width))
    return flowed


def _flow_page(blocks: list[Block], page_width: float) -> list[Block]:
    kept = [
        block for block in blocks if not _edge_noise(block) and not _mark(block.source)
    ]
    kept = _absorb_fragments(kept)
    kept = _join_baseline(kept)
    kept = _join_paragraphs(kept)
    for block in kept:
        _mark_signoff(block, page_width)
    return kept


def _edge_noise(block: Block) -> bool:
    if not block.bbox or float(block.bbox[1]) > 18:
        return False
    letters = [char for char in block.source if char.isalpha()]
    digits = [char for char in block.source if char.isdigit()]
    return len(letters) < 6 and len(digits) < 2


def _mark(text: str) -> bool:
    if any(symbol in text for symbol in ("^", "�")):
        return True
    letters = [char for char in text if char.isalpha()]
    pipes = text.count("|") + text.count("I")
    return bool(letters) and pipes > len(text) * 0.55 and len(letters) < 8


def _absorb_fragments(blocks: list[Block]) -> list[Block]:
    ordered = sorted(blocks, key=_top_left)
    hosts = [block for block in ordered if not _fragment(block)]
    used: set[int] = set()
    for fragment in ordered:
        if not _fragment(fragment):
            continue
        host = _host_for(fragment, hosts)
        if host is None:
            continue
        host.source = f"{host.source.rstrip()} {fragment.source.strip()}".strip()
        host.bbox = _union(host.bbox, fragment.bbox)
        used.add(id(fragment))
    return [block for block in ordered if id(block) not in used]


def _fragment(block: Block) -> bool:
    if not block.bbox:
        return False
    width = float(block.bbox[2]) - float(block.bbox[0])
    if width >= 140 or len(block.source) >= 48:
        return False
    # A centered title is wide. A short word in the middle of a line is not.
    return not (block.align == "center" and width >= 130)


def _host_for(fragment: Block, hosts: list[Block]) -> Block | None:
    box = fragment.bbox
    if not box:
        return None
    best: Block | None = None
    best_score = 0.0
    for host in hosts:
        other = host.bbox
        if host.page != fragment.page or not other:
            continue
        if float(box[0]) < float(other[0]) - 4 or float(box[2]) > float(other[2]) + 8:
            continue
        overlap = min(float(box[3]), float(other[3])) - max(
            float(box[1]), float(other[1])
        )
        height = max(float(box[3]) - float(box[1]), 1)
        if overlap > height * 0.2:
            score = overlap
        elif 0 <= float(box[1]) - float(other[3]) <= 16:
            score = 8.0
        else:
            continue
        if score > best_score:
            best = host
            best_score = score
    return best


def _join_baseline(blocks: list[Block]) -> list[Block]:
    ordered = sorted(blocks, key=_top_left)
    bands: list[list[Block]] = []
    for block in ordered:
        if bands and _same_band(bands[-1][-1], block):
            bands[-1].append(block)
        else:
            bands.append([block])
    merged: list[Block] = []
    for band in bands:
        band.sort(key=lambda item: float((item.bbox or [0])[0]))
        current = band[0]
        for nxt in band[1:]:
            if _adjacent(current, nxt):
                current.source = (
                    f"{current.source.rstrip()} {nxt.source.strip()}".strip()
                )
                current.bbox = _union(current.bbox, nxt.bbox)
                continue
            merged.append(current)
            current = nxt
        merged.append(current)
    return merged


def _same_band(previous: Block, block: Block) -> bool:
    before = previous.bbox
    after = block.bbox
    if not before or not after or previous.page != block.page:
        return False
    before_mid = (float(before[1]) + float(before[3])) / 2
    after_mid = (float(after[1]) + float(after[3])) / 2
    return abs(before_mid - after_mid) <= 9


def _adjacent(previous: Block, block: Block) -> bool:
    before = previous.bbox
    after = block.bbox
    if not before or not after:
        return False
    before_width = float(before[2]) - float(before[0])
    after_width = float(after[2]) - float(after[0])
    if before_width > 150 and after_width > 150:
        return False
    gap = float(after[0]) - float(before[2])
    return -4 <= gap <= 100


def _join_paragraphs(blocks: list[Block]) -> list[Block]:
    merged: list[Block] = []
    for block in sorted(blocks, key=_top_left):
        if not merged or not _continues_paragraph(merged[-1], block):
            merged.append(block)
            continue
        previous = merged[-1]
        last = previous.source.split("\n")[-1]
        separator = "\n" if len(last) <= 70 else " "
        previous.source = f"{previous.source.rstrip()}{separator}{block.source.strip()}"
        previous.bbox = _union(previous.bbox, block.bbox)
    return merged


def _continues_paragraph(previous: Block, block: Block) -> bool:
    before = previous.bbox
    after = block.bbox
    if not before or not after or previous.page != block.page:
        return False
    if float(after[1]) < float(before[3]) - 4:
        return False
    if float(after[1]) - float(before[3]) > 11:
        return False
    if _title(previous) or _title(block):
        return False
    return _horizontal_overlap(before, after) >= 0.25


def _title(block: Block) -> bool:
    return block.align == "center" and len(block.source) < 80


def _mark_signoff(block: Block, page_width: float) -> None:
    if not block.bbox:
        return
    if "---" in block.source or "——" in block.source:
        block.align = "center"
        return
    if float(block.bbox[0]) > page_width * 0.55 and len(block.source) < 180:
        block.align = "right"


def _horizontal_overlap(left: list[float], right: list[float]) -> float:
    overlap = min(float(left[2]), float(right[2])) - max(
        float(left[0]), float(right[0])
    )
    if overlap <= 0:
        return 0.0
    width = min(float(left[2]) - float(left[0]), float(right[2]) - float(right[0]))
    if width <= 0:
        return 0.0
    return overlap / width


def _union(left: list[float] | None, right: list[float] | None) -> list[float] | None:
    if not left:
        return right
    if not right:
        return left
    return [
        min(float(left[0]), float(right[0])),
        min(float(left[1]), float(right[1])),
        max(float(left[2]), float(right[2])),
        max(float(left[3]), float(right[3])),
    ]


def _top_left(block: Block) -> tuple[float, float]:
    box = block.bbox or [0, 0]
    return (float(box[1]), float(box[0]))


def _without_duplicates(blocks: list[Block]) -> list[Block]:
    kept: list[Block] = []
    for block in blocks:
        if block.bbox and (_inside_larger(block, blocks) or _digit_speck(block)):
            continue
        kept.append(block)
    return kept


def _inside_larger(block: Block, blocks: list[Block]) -> bool:
    box = block.bbox or [0, 0, 0, 0]
    area = max((box[2] - box[0]) * (box[3] - box[1]), 1)
    for other in blocks:
        other_box = other.bbox
        if other is block or other_box is None:
            continue
        other_area = (other_box[2] - other_box[0]) * (other_box[3] - other_box[1])
        if other_area <= area * 1.2:
            continue
        left = max(box[0], other_box[0])
        top = max(box[1], other_box[1])
        right = min(box[2], other_box[2])
        bottom = min(box[3], other_box[3])
        if right <= left or bottom <= top:
            continue
        if (right - left) * (bottom - top) / area > 0.65:
            return True
    return False


def _digit_speck(block: Block) -> bool:
    """A two-digit speck low on a scan is usually the stamp, not the page number."""
    if any(char.isalpha() for char in block.source):
        return False
    digits = [char for char in block.source if char.isdigit()]
    return len(digits) <= 3 and bool(block.bbox) and float(block.bbox[1]) > 80


def _column_group(
    groups: list[list[dict[str, Any]]], segment: dict[str, Any]
) -> list[dict[str, Any]] | None:
    chosen: list[dict[str, Any]] | None = None
    chosen_gap: float | None = None
    after = segment["bbox"]
    for group in groups:
        before = group[-1]["bbox"]
        if not _same_column(before, after):
            continue
        gap = float(after[1]) - float(before[3])
        if chosen_gap is None or gap < chosen_gap:
            chosen = group
            chosen_gap = gap
    return chosen


def _same_column(before: tuple[float, ...], after: tuple[float, ...]) -> bool:
    gap = float(after[1]) - float(before[3])
    height = max(float(before[3]) - float(before[1]), 8)
    if gap > max(6.0, height * 0.65):
        return False
    previous_width = float(before[2]) - float(before[0])
    next_width = float(after[2]) - float(after[0])
    # A wide line starts a new region. A short last line may continue.
    if previous_width > 0 and next_width > previous_width * 2.2 + 30:
        return False
    return _overlap_ratio(before, after) >= 0.35


def _overlap_ratio(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    overlap = min(float(left[2]), float(right[2])) - max(
        float(left[0]), float(right[0])
    )
    if overlap <= 0:
        return 0.0
    width = min(float(left[2]) - float(left[0]), float(right[2]) - float(right[0]))
    if width <= 0:
        return 0.0
    return overlap / width


def _segments_from_tsv(tsv: str, *, scale: float) -> list[dict[str, Any]]:
    rows = [row for row in tsv.splitlines() if row.strip()]
    if len(rows) < 2 or scale <= 0:
        return []
    words_by_line: dict[tuple[str, str, str], list[tuple[float, ...]]] = {}
    for row in rows[1:]:
        parts = row.split("\t")
        if len(parts) < 12 or parts[0] != "5" or not parts[11].strip():
            continue
        try:
            left, top, width, height = (
                int(float(parts[index])) for index in range(6, 10)
            )
            confidence = float(parts[10])
        except ValueError:
            continue
        if not _keep_word(parts[11].strip(), confidence):
            continue
        key = (parts[2], parts[3], parts[4])
        words_by_line.setdefault(key, []).append(
            (
                left / scale,
                top / scale,
                (left + width) / scale,
                (top + height) / scale,
                parts[11].strip(),
            )
        )
    segments: list[dict[str, Any]] = []
    for words in words_by_line.values():
        ordered = sorted(words, key=lambda word: float(word[0]))
        current = [ordered[0]]
        for word in ordered[1:]:
            if float(word[0]) - float(current[-1][2]) > _COLUMN_SPLIT:
                segments.append(_segment(current))
                current = [word]
            else:
                current.append(word)
        segments.append(_segment(current))
    kept = [segment for segment in segments if _keep_segment(str(segment["text"]))]
    kept.sort(
        key=lambda segment: (float(segment["bbox"][1]), float(segment["bbox"][0]))
    )
    return kept


def _segment(words: list[tuple[float, ...]]) -> dict[str, Any]:
    text = " ".join(str(word[4]) for word in words)
    bbox = (
        min(float(word[0]) for word in words),
        min(float(word[1]) for word in words),
        max(float(word[2]) for word in words),
        max(float(word[3]) for word in words),
    )
    return {
        "text": " ".join(text.split()),
        "bbox": bbox,
        "size": max(bbox[3] - bbox[1], 8) * 0.75,
        "bold": False,
        "spans": [],
    }


def _keep_word(text: str, confidence: float) -> bool:
    has_digit = any(char.isdigit() for char in text)
    if has_digit:
        return confidence >= 40
    if confidence < 60:
        return False
    letters = [char for char in text if char.isalpha()]
    if letters and all(char.isascii() for char in letters):
        token = "".join(char for char in letters if char.isascii()).lower()
        if len(token) <= 3 and token not in _SHORT_LATIN and confidence < 90:
            return False
    readable = [char for char in text if _readable(char)]
    return len(readable) > 2 or confidence >= 90


def _unstack(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Give overlapping line boxes their own vertical band."""
    ordered = sorted(
        segments, key=lambda segment: (segment["bbox"][1], segment["bbox"][0])
    )
    boxes = [list(segment["bbox"]) for segment in ordered]
    for index, box in enumerate(boxes):
        for other in boxes[index + 1 :]:
            if other[1] >= box[3] - 0.5:
                break
            if box[2] <= other[0] + 2 or other[2] <= box[0] + 2:
                continue
            overlap = min(box[2], other[2]) - max(box[0], other[0])
            if overlap < 8:
                continue
            mid = (max(box[1], other[1]) + min(box[3], other[3])) / 2
            if box[1] <= other[1]:
                box[3] = min(box[3], mid)
                other[1] = max(other[1], mid)
            else:
                other[3] = min(other[3], mid)
                box[1] = max(box[1], mid)
    kept: list[dict[str, Any]] = []
    for segment, box in zip(ordered, boxes, strict=True):
        if box[3] - box[1] < 6 or box[2] - box[0] < 8:
            continue
        segment["bbox"] = tuple(box)
        segment["size"] = max(box[3] - box[1], 8) * 0.75
        kept.append(segment)
    return kept


def _keep_segment(text: str) -> bool:
    readable = [char for char in text if _readable(char)]
    if len(readable) < 2:
        return False
    useful = sum(1 for char in text if char.isspace() or _readable(char))
    if useful / len(text) < 0.75:
        return False
    # Two Latin letters are usually a stamp or a logo, not a line.
    # Vowel signs count, so a short Marathi word still stays.
    ascii_only = all(char.isascii() for char in readable)
    short_latin = (
        ascii_only and len(readable) < 4 and not any(char.isdigit() for char in text)
    )
    return not short_latin


# Devanagari through Malayalam, Arabic (Urdu, Sindhi, Kashmiri), Georgian,
# Ol Chiki, Meetei Mayek, and the zero-width joiners Indic words use.
_READABLE_RANGES = (
    ("\u0600", "\u06ff"),
    ("\u0750", "\u077f"),
    ("\u0900", "\u0dff"),
    ("\u10a0", "\u10ff"),
    ("\u1c50", "\u1c7f"),
    ("\u200c", "\u200d"),
    ("\uabc0", "\uabff"),
)


def _readable(char: str) -> bool:
    if char.isascii() and (char.isalnum() or char in "@./:+-_"):
        return True
    return any(low <= char <= high for low, high in _READABLE_RANGES)


def _read_with_languages(pdf: bytes, languages: str) -> list[Block]:
    if not languages:
        return []
    document = open_pdf(pdf)
    blocks: list[Block] = []
    try:
        for index, page in enumerate(document, start=1):
            tsv = _ocr_page(page, languages)
            if not tsv:
                continue
            blocks.extend(
                blocks_from_ocr_tsv(
                    tsv,
                    page=index,
                    page_width=float(page.rect.width),
                    scale=2.0,
                )
            )
    finally:
        document.close()
    if sum(len(block.source) for block in blocks) < 40:
        return []
    return assign_block_ids(blocks)


def _pdf_script(pdf: bytes) -> str:
    """The most confident script on the first pages, from Tesseract OSD, or ""."""
    if "osd" not in _installed_langs():
        return ""
    found: list[tuple[float, str]] = []
    document = open_pdf(pdf)
    try:
        for page in list(document)[:2]:
            for script, confidence in _OSD_SCRIPT.findall(
                _ocr_page(page, "osd", psm="0", output=())
            ):
                found.append((float(confidence), script))
    finally:
        document.close()
    best = max(found, default=(0.0, ""))
    return best[1] if best[0] >= _MIN_SCRIPT_CONFIDENCE else ""


def _ocr_page(
    page: pymupdf.Page,
    languages: str,
    *,
    psm: str = "6",
    output: tuple[str, ...] = ("tsv",),
) -> str:
    binary = _tesseract_bin()
    if not binary or not languages:
        return ""
    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
    with tempfile.TemporaryDirectory() as tmp:
        image = Path(tmp) / "page.png"
        pixmap.save(str(image))
        try:
            completed = subprocess.run(
                [binary, str(image), "stdout", "-l", languages, "--psm", psm, *output],
                check=False,
                capture_output=True,
                env=_tesseract_env(),
                timeout=180,
            )
        except (OSError, subprocess.TimeoutExpired):
            return ""
    if completed.returncode != 0:
        return ""
    return completed.stdout.decode("utf-8", errors="replace")


def _tesseract_bin() -> str | None:
    found = shutil.which("tesseract")
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / "tesseract"
    if candidate.is_file():
        return str(candidate)
    return None


def _tesseract_env() -> dict[str, str]:
    env = os.environ.copy()
    if env.get("TESSDATA_PREFIX"):
        return env
    candidate = (
        Path.home() / ".local" / "share" / "tesseract-env" / "share" / "tessdata"
    )
    if candidate.is_dir():
        env["TESSDATA_PREFIX"] = str(candidate)
    return env


def _joined_langs(wanted: tuple[str, ...]) -> str:
    installed = _installed_langs()
    chosen = [lang for lang in wanted if lang in installed]
    if "eng" not in chosen:
        return ""
    return "+".join(chosen)


def _installed_langs() -> set[str]:
    global _ocr_language_cache
    if _ocr_language_cache is not None:
        return set(_ocr_language_cache.split("+")) if _ocr_language_cache else set()
    binary = _tesseract_bin()
    installed: set[str] = set()
    if binary:
        try:
            completed = subprocess.run(
                [binary, "--list-langs"],
                check=False,
                capture_output=True,
                env=_tesseract_env(),
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired):
            completed = None
        if completed is not None and completed.returncode == 0:
            text = completed.stdout.decode("utf-8", errors="replace")
            installed = {line.strip() for line in text.splitlines() if line.strip()}
    _ocr_language_cache = "+".join(sorted(installed))
    return installed
