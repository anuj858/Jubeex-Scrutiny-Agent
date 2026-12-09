"""OpenRouter translation and the checks that run before the English PDF.

Translation stays on OpenRouter even when filing scrutiny uses Vertex.
call_structured follows LLM_PROVIDER and cannot be used here.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from extraction_review.llm import (
    DEFAULT_BASE_URL,
    LLMError,
    LLMFatalError,
    LlmUsage,
    _extract_content,
    _headers,
    openrouter_max_attempts,
    parse_openrouter_usage,
    strict_json_schema,
)

from .models import Block, FlaggedBlock, TranslatedBatch, rows_text

_INDIC_DIGIT_BASES = (
    0x0660,
    0x06F0,
    0x0966,
    0x09E6,
    0x0A66,
    0x0AE6,
    0x0B66,
    0x0BE6,
    0x0C66,
    0x0CE6,
    0x0D66,
)
_DIGIT_MAP = {
    base + offset: str(offset) for base in _INDIC_DIGIT_BASES for offset in range(10)
}
_NUMBER = re.compile(r"\d{2,}")
_WESTERN_GROUP = re.compile(r"(?<!\d)\d{1,3}(?:,\d{3})+(?!\d|,)")
_INDIAN_GROUP = re.compile(r"(?<!\d)\d{1,3}(?:,\d{2})+,\d{3}(?!\d|,)")
_FENCE = re.compile(r"^```[a-zA-Z]*\n?|\n?```$")
_IMAGE_PLACEHOLDER = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MARKDOWN = re.compile(r"\*\*|__|`+")


def clean_english(text: str) -> str:
    """Western digits, and no markdown image leftovers from the scan reader."""
    cleaned = _IMAGE_PLACEHOLDER.sub(" ", text or "")
    cleaned = _MARKDOWN.sub("", cleaned)
    cleaned = cleaned.translate(_DIGIT_MAP)
    lines = [" ".join(line.split()) for line in cleaned.splitlines()]
    return "\n".join(line for line in lines if line)


def number_tokens(text: str) -> set[str]:
    """Digit runs of length two or more, after Indic digits.

    A thousands separator (1,000 or 1,00,000) is the same number either way.
    A list such as 420, 406, 34 stays as those separate numbers.
    """
    normalized = re.sub(r"\s*,\s*", ",", (text or "").translate(_DIGIT_MAP))
    tokens = set(_NUMBER.findall(normalized))
    for pattern in (_WESTERN_GROUP, _INDIAN_GROUP):
        for match in pattern.finditer(normalized):
            glued = match.group(0).replace(",", "")
            if len(glued) >= 2:
                tokens.add(glued)
    return tokens


def review_block(block: Block) -> str | None:
    """Return why this block must stay out of the PDF, or None when it can ship."""
    if block.type == "table":
        source_rows = block.rows or []
        english_rows = block.english_rows or []
        if not english_rows or len(source_rows) != len(english_rows):
            return "table shape changed"
        for source_row, english_row in zip(source_rows, english_rows, strict=True):
            if len(source_row) != len(english_row):
                return "table shape changed"
        english_text = rows_text(english_rows)
        source_text = block.source or rows_text(source_rows)
    else:
        english_text = (block.english or "").strip()
        source_text = block.source or ""
        if not english_text:
            return "missing English"
        if block.type == "list_item" and block.ordered is None:
            return "list shape changed"
    extra = number_tokens(english_text) - number_tokens(source_text)
    if extra:
        sample = ", ".join(sorted(extra)[:6])
        return f"English introduces numbers that are not in the source: {sample}"
    return None


def review_blocks(blocks: list[Block]) -> list[FlaggedBlock]:
    flagged: list[FlaggedBlock] = []
    for block in blocks:
        reason = review_block(block)
        if not reason:
            continue
        flagged.append(
            FlaggedBlock(
                id=block.id,
                page=block.page,
                type=block.type,
                reason=reason,
                source=block.source,
                english=block.english,
            )
        )
    return flagged


def apply_translation(blocks: list[Block], batch: TranslatedBatch) -> None:
    by_id = {item.id: item for item in batch.blocks}
    for block in blocks:
        item = by_id.get(block.id)
        if item is None:
            block.english = None
            block.english_rows = None
            continue
        block.english = clean_english(item.english or "")
        if block.type == "table":
            block.english_rows = [
                [clean_english(cell) for cell in row] for row in (item.rows or [])
            ] or None
            if block.english_rows:
                block.english = rows_text(block.english_rows)


def _public_blocks(blocks: list[Block]) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for block in blocks:
        item: dict[str, Any] = {
            "id": block.id,
            "type": block.type,
            "source": block.source,
        }
        if block.type == "table":
            item["rows"] = block.rows or []
        payload.append(item)
    return payload


def translation_user_prompt(blocks: list[Block]) -> str:
    return (
        "Translate every block into English. Return the same ids. "
        "Write every numeral with Western digits 0-9, keeping the same value, "
        "including Hindi and Marathi digits. "
        "Do not add case numbers, dates, or amounts. Do not describe the page. "
        "Keep a line break that is already in the block. "
        "Do not copy markdown or image placeholders. "
        "For a table, return rows with the same number of rows and cells.\n"
        + json.dumps({"blocks": _public_blocks(blocks)}, ensure_ascii=False)
    )


_SYSTEM_PROMPT = (
    "You translate Indian legal text into English. "
    "Write every numeral as Western digits 0-9 with the same value. "
    "Hindi, Marathi, and other Indian digits are numbers: "
    "a phone number, date, pin code, case number, time, or amount "
    "must appear in English digits, not in the source digits. "
    "Keep party names and the numeric value of case numbers, dates, and amounts. "
    "Use the usual English name of a statute: भादवि is the Indian Penal Code, "
    "and a समजपत्र under the Criminal Procedure Code is a summons. "
    "Do not leave markdown image placeholders in the English. Return JSON only."
)


async def translate_blocks(
    blocks: list[Block],
    *,
    model: str,
    client: httpx.AsyncClient | None = None,
) -> tuple[list[Block], list[FlaggedBlock], dict[str, Any]]:
    usage = LlmUsage(model=model)
    if not blocks:
        return blocks, [], _usage_payload(usage)
    for start in range(0, len(blocks), 12):
        chunk = blocks[start : start + 12]
        batch, call_usage, _payload = await call_openrouter_structured(
            model=model,
            system_prompt=_SYSTEM_PROMPT,
            user_content=translation_user_prompt(chunk),
            response_model=TranslatedBatch,
            client=client,
        )
        usage = usage.plus(call_usage)
        apply_translation(chunk, batch)
    flagged = review_blocks(blocks)
    return blocks, flagged, _usage_payload(usage)


def _usage_payload(usage: LlmUsage, *, reader_pages: int = 0) -> dict[str, Any]:
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "cost_usd": usage.cost_usd,
        "calls": usage.calls,
        "model": usage.model,
        "reader_pages": reader_pages,
    }


def load_json_content(content: str) -> Any:
    text = _FENCE.sub("", (content or "").strip()).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise


class OpenRouterStatusError(LLMError):
    def __init__(self, message: str, *, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


async def post_openrouter(
    body: dict[str, Any],
    *,
    client: httpx.AsyncClient | None = None,
    timeout: float = 180,
) -> tuple[dict[str, Any], LlmUsage]:
    """POST /chat/completions on OpenRouter. Ignores LLM_PROVIDER."""
    base_url = os.getenv("OPENROUTER_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=timeout)
    last_error: Exception | None = None
    try:
        for attempt in range(1, openrouter_max_attempts() + 1):
            response = await http.post(
                f"{base_url}/chat/completions",
                headers=_headers(),
                json=body,
            )
            status_code = response.status_code
            if status_code in {408, 409, 429} or status_code >= 500:
                last_error = OpenRouterStatusError(
                    f"OpenRouter {status_code}",
                    status_code=status_code,
                )
                if attempt < openrouter_max_attempts():
                    continue
                raise last_error
            if status_code in {401, 402, 403}:
                raise LLMFatalError(f"OpenRouter {status_code}")
            if status_code >= 400:
                raise OpenRouterStatusError(
                    f"OpenRouter {status_code}",
                    status_code=status_code,
                )
            payload = response.json()
            if not isinstance(payload, dict):
                raise LLMError("OpenRouter returned a non-object body")
            usage = parse_openrouter_usage(payload, model=str(body.get("model") or ""))
            return payload, usage
        raise LLMError("OpenRouter request failed") from last_error
    finally:
        if owns_client:
            await http.aclose()


async def call_openrouter_structured(
    *,
    model: str,
    system_prompt: str,
    user_content: str | list[dict[str, Any]],
    response_model: type[BaseModel],
    plugins: list[dict[str, Any]] | None = None,
    client: httpx.AsyncClient | None = None,
    max_tokens: int = 8000,
) -> tuple[BaseModel, LlmUsage, dict[str, Any]]:
    schema = strict_json_schema(response_model)
    use_schema = True
    usage = LlmUsage(model=model)
    last_error: Exception | None = None
    for _attempt in range(1, openrouter_max_attempts() + 1):
        body: dict[str, Any] = {
            "model": model,
            "temperature": 0,
            "max_tokens": max_tokens,
            # Reasoning models otherwise spend the whole budget and return
            # an empty message, which drops the JSON.
            "reasoning": {"effort": "none"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "response_format": (
                {
                    "type": "json_schema",
                    "json_schema": {
                        "name": response_model.__name__,
                        "strict": True,
                        "schema": schema,
                    },
                }
                if use_schema
                else {"type": "json_object"}
            ),
        }
        if plugins:
            body["plugins"] = plugins
        try:
            payload, call_usage = await post_openrouter(body, client=client)
        except OpenRouterStatusError as exc:
            last_error = exc
            if exc.status_code == 400 and use_schema:
                use_schema = False
                continue
            raise
        usage = usage.plus(call_usage)
        try:
            parsed = response_model.model_validate(
                load_json_content(_extract_content(payload))
            )
        except (ValidationError, json.JSONDecodeError, LLMError) as exc:
            last_error = exc
            continue
        return parsed, usage, payload
    raise LLMError("OpenRouter did not return the requested JSON") from last_error
