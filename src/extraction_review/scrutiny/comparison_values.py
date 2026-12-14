"""Conservative comparison of explicit values quoted from filing evidence."""

from __future__ import annotations

import re
import unicodedata
from datetime import UTC, datetime
from typing import Any


def plain_value(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def value_is_quoted(value: str, quote: str) -> bool:
    value, quote = plain_value(value), plain_value(quote)
    return bool(value and re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", quote))


def normalize_value(value: str, kind: str) -> Any:
    text = plain_value(value)
    if not text:
        return None
    if kind == "party_name":
        text = re.sub(r"^(?:(?:mr|mrs|ms|dr|col|colonel|shri|smt)\.?\s+)+", "", text)
        return "".join(character for character in text if character.isalnum()) or None
    if kind in {"integer", "page_number"}:
        return int(text) if re.fullmatch(r"[+-]?\d+", text) else None
    if kind == "legal_date":
        text = re.sub(r"(?<=\d)(?:st|nd|rd|th)\b", "", text).replace(",", "")
        for fmt in (
            "%d.%m.%Y",
            "%d/%m/%Y",
            "%d-%m-%Y",
            "%Y-%m-%d",
            "%d %B %Y",
            "%d %b %Y",
        ):
            try:
                return datetime.strptime(text, fmt).replace(tzinfo=UTC).date()
            except ValueError:
                continue
        return None
    if kind == "normalized_text":
        return text
    # Complex case identities/sequences require semantic interpretation. Do
    # not approximate them by comparing numbers or sorting names.
    return None


def compare_values(values: list[str], kind: str, operator: str) -> bool | None:
    normalized = [normalize_value(value, kind) for value in values]
    if len(normalized) < 2 or any(value is None for value in normalized):
        return None
    if operator in {"equals", "all_equal"}:
        return all(value == normalized[0] for value in normalized[1:])
    if kind in {"legal_date", "integer", "page_number"} and len(normalized) == 2:
        if operator == "same_or_after":
            return normalized[0] >= normalized[1]
        if operator == "same_or_before":
            return normalized[0] <= normalized[1]
    return None
