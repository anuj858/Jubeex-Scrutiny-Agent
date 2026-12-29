"""Stable excerpt identities independent of request order and batch boundaries."""

from __future__ import annotations

import hashlib
import html
import json
import re
import unicodedata
from typing import Any


def citation_id(chunk: dict[str, Any]) -> str:
    identity = {
        key: chunk.get(key)
        for key in (
            "record_id",
            "slot_id",
            "page",
            "chunk_index",
            "complete_page_slice",
        )
    }
    if not chunk.get("record_id"):
        identity["text"] = " ".join(str(chunk.get("text") or "").split())
    digest = hashlib.blake2b(
        json.dumps(identity, sort_keys=True, default=str).encode(), digest_size=8
    ).hexdigest()
    return f"c{int(digest, 16)}"


def excerpt_label(chunk: dict[str, Any]) -> str:
    return str(
        chunk.get("source_excerpt_id") or chunk.get("excerpt_id") or citation_id(chunk)
    ).strip()


def source_quote_in_text(quote: str, text: str) -> bool:
    """Source attribution requires the whole quote, not a five-word box match."""

    def words(value):
        value = html.unescape(unicodedata.normalize("NFKC", value or "")).casefold()
        value = re.sub(r"</?(?:sup|sub|b|strong|u|i|em|span)(?:\s[^>]*)?>", "", value)
        value = re.sub(r"<[^>]+>", " ", value)
        value = re.sub(r"(?<=\d)(?:st|nd|rd|th)\b", "", value)
        return " ".join(re.findall(r"\w+", value.replace("_", " ")))

    needle, haystack = words(quote), words(text)
    return bool(
        needle and re.search(r"(?<!\w)" + re.escape(needle) + r"(?!\w)", haystack)
    )
