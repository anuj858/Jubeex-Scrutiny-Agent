"""Word-bank entries for the text on one page.

Public terms live on S3 at wordbank/public. An organization can keep its own
terms at org/{organization_id}/wordbank. A page is sent only the entries whose
source wording it contains. When both banks have the same source word, the
organization English is used.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any

from extraction_review.s3_artifacts import (
    artifact_bucket,
    download_json_object,
    put_object_bytes,
)

_SPACE = re.compile(r"\s+")
_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]+$")


def _safe_segment(value: str | None) -> str:
    text = (value or "").strip()
    return text if text and _SAFE_ID.match(text) else ""


def refresh_wordbank() -> None:
    """Reload the bank from S3 before a translation job."""
    clear_wordbank_cache()


def _read_json(s3_key: str) -> dict[str, Any]:
    remote = download_json_object(s3_key)
    return remote if isinstance(remote, dict) else {}


@lru_cache(maxsize=1)
def _court() -> dict[str, list[dict[str, Any]]]:
    data = _read_json("wordbank/public/court.json")
    return {"terms": data.get("terms", []), "examples": data.get("examples", [])}


def _official_entries(data: dict[str, Any]) -> list[dict[str, Any]]:
    terms = data.get("terms", [])
    kept: list[dict[str, Any]] = []
    for entry in terms:
        if not isinstance(entry, dict):
            continue
        source = str(entry.get("source") or "").strip()
        match = entry.get("match")
        if source and entry.get("english"):
            kept.append(entry)
        elif isinstance(match, list) and entry.get("english"):
            kept.append(
                {
                    "source": str(match[0]),
                    "english": entry["english"],
                    "match": match,
                }
            )
    return kept


@lru_cache(maxsize=64)
def _public_official(language: str) -> tuple[dict[str, Any], ...]:
    name = language.casefold()
    data = _read_json(f"wordbank/public/{name}.json")
    return tuple(_official_entries(data))


@lru_cache(maxsize=64)
def _org_official(organization_id: str, language: str) -> tuple[dict[str, Any], ...]:
    org = _safe_segment(organization_id)
    name = language.casefold()
    if not org or not name:
        return ()
    data = _read_json(f"org/{org}/wordbank/{name}.json")
    return tuple(_official_entries(data))


@lru_cache(maxsize=64)
def _merged_official(language: str, organization_id: str) -> tuple[dict[str, Any], ...]:
    merged: dict[str, dict[str, Any]] = {}
    for entry in _public_official(language):
        merged[_norm(str(entry["source"]))] = entry
    for entry in _org_official(organization_id, language):
        merged[_norm(str(entry["source"]))] = entry
    return tuple(merged.values())


def _languages_of(entry: dict[str, Any]) -> set[str]:
    raw = entry.get("language")
    if isinstance(raw, list):
        return {str(item).strip() for item in raw if str(item).strip()}
    text = str(raw or "").strip()
    return {text} if text else set()


def _for_language(entries: list[dict[str, Any]], language: str | None) -> list[dict[str, Any]]:
    if not language:
        return entries
    kept: list[dict[str, Any]] = []
    for entry in entries:
        langs = _languages_of(entry)
        if not langs or language in langs:
            kept.append(entry)
    return kept


def _hits(entries: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    return [entry for entry in entries if any(match and match in text for match in entry.get("match", []))]


def _norm(text: str) -> str:
    folded = _SPACE.sub(" ", text or "").strip()
    return re.sub(r"(?<=[\u0900-\u097F]):(?=[\u0900-\u097F])", "ः", folded)


def _mark_all(haystack: str, candidate: str, taken: list[tuple[int, int]]) -> bool:
    found = False
    start = 0
    while True:
        index = haystack.find(candidate, start)
        if index < 0:
            break
        end = index + len(candidate)
        if not any(index < stop and end > begin for begin, stop in taken):
            taken.append((index, end))
            found = True
        start = index + 1
    return found


def official_hits(
    text: str,
    language: str | None,
    organization_id: str | None = None,
) -> list[dict[str, Any]]:
    """Official terms of this language that appear on the page, longest first."""
    if not language:
        return []
    haystack = _norm(text)
    if not haystack:
        return []
    ranked = sorted(
        _merged_official(language, _safe_segment(organization_id)),
        key=lambda entry: len(str(entry["source"])),
        reverse=True,
    )
    taken: list[tuple[int, int]] = []
    hits: list[dict[str, Any]] = []
    for entry in ranked:
        source = _norm(str(entry["source"]))
        candidates = [source]
        short = re.sub(r"[,\s]*[0-9०-९iIl|]{2,}.*$", "", source).strip(" ,;")
        if short and short != source and len(short) >= 8:
            candidates.append(short)
        found = False
        for candidate in candidates:
            if len(candidate) < 2:
                continue
            if _mark_all(haystack, candidate, taken):
                found = True
                break
        if found:
            hits.append(entry)
    return hits


def _english_list(entry: dict[str, Any]) -> list[str]:
    english = entry.get("english")
    if isinstance(english, list):
        return [str(item).strip() for item in english if str(item).strip()]
    text = str(english or "").strip()
    return [text] if text else []


def glossary_note(
    source_texts: list[str],
    language: str | None = None,
    organization_id: str | None = None,
) -> str:
    """The glossary section for a page, or "" when nothing on it matches."""
    refresh_wordbank()
    text = " ".join(" ".join(part.split()) for part in source_texts)
    if not text.strip():
        return ""
    glossary = _court()
    terms = _hits(_for_language(glossary["terms"], language), text)
    examples = _hits(_for_language(glossary["examples"], language), text)
    official = official_hits(text, language, organization_id)
    lines: list[str] = []
    if official:
        lines.append("Official glossary for this page (use only these English terms):")
        for entry in official:
            english = " ; ".join(_english_list(entry))
            lines.append(f"- {entry['source']} = {english}")
    if terms:
        lines.append("Glossary for this page (use these English terms):")
        lines.extend(f"- {', '.join(entry['match'])} = {entry['english']}" for entry in terms)
    if examples:
        lines.append("Examples of this wording:")
        lines.extend(f"- {entry['source']} = {entry['english']}" for entry in examples)
    return "\n".join(lines)


def _page_english(page: Any) -> str:
    parts: list[str] = []
    for element in page.elements:
        if element.kind in {"label_value", "table"} and element.english_rows:
            parts.extend(cell for row in element.english_rows for cell in row)
        elif element.english:
            parts.append(element.english)
    return " ".join(parts)


def _has_official_english(english: str, readings: list[str]) -> bool:
    folded = english.casefold()
    return any(reading.casefold() in folded for reading in readings)


def apply_official_english(
    pages: list[Any],
    language: str | None,
    organization_id: str | None = None,
) -> None:
    """Keep the official English when the source used an official term."""
    if not language:
        return
    for page in pages:
        source = " ".join(element.source_text() for element in page.elements)
        hits = official_hits(source, language, organization_id)
        if not hits:
            continue
        page_english = _page_english(page)
        for entry in hits:
            readings = _english_list(entry)
            if not readings or _has_official_english(page_english, readings):
                continue
            source_term = str(entry["source"])
            primary = readings[0]
            for element in page.elements:
                if source_term not in element.source_text():
                    continue
                if element.kind in {"label_value", "table"} and element.english_rows:
                    new_rows = []
                    changed = False
                    source_rows = element.rows or []
                    for row_index, row in enumerate(element.english_rows):
                        source_row = source_rows[row_index] if row_index < len(source_rows) else []
                        new_row = []
                        for cell_index, cell in enumerate(row):
                            source_cell = source_row[cell_index] if cell_index < len(source_row) else ""
                            if source_term in source_cell and not _has_official_english(cell, readings):
                                new_row.append(primary if _norm(source_cell) == source_term else cell)
                                changed = changed or new_row[-1] != cell
                            else:
                                new_row.append(cell)
                        new_rows.append(new_row)
                    if changed:
                        element.english_rows = new_rows
                elif element.english and not _has_official_english(element.english, readings):
                    source_text = _norm(element.source_text())
                    if source_text == source_term or (
                        source_term in element.source_text()
                        and len(source_text) <= len(source_term) + 12
                    ):
                        element.english = primary


def _bank_key(language: str, organization_id: str | None) -> str:
    name = language.casefold()
    org = _safe_segment(organization_id)
    if org:
        return f"org/{org}/wordbank/{name}.json"
    return f"wordbank/public/{name}.json"


def save_wordbank_term(
    source: str,
    english: str | list[str],
    *,
    language: str,
    organization_id: str | None = None,
) -> dict[str, Any]:
    """Change one source word in the public or organization bank on S3."""
    term = _norm(source)
    if not term or not language.strip():
        raise ValueError("source and language are required")
    readings = _english_list({"english": english})
    if not readings:
        raise ValueError("english is required")
    if not artifact_bucket():
        raise RuntimeError("S3 bucket is not set")
    s3_key = _bank_key(language, organization_id)
    data = _read_json(s3_key)
    if not data:
        data = {"language": language, "terms": []}
    terms = list(data.get("terms") or [])
    updated = False
    for entry in terms:
        if isinstance(entry, dict) and _norm(str(entry.get("source") or "")) == term:
            entry["english"] = readings
            updated = True
            break
    if not updated:
        terms.append({"source": term, "english": readings})
    data["terms"] = terms
    data["language"] = data.get("language") or language
    payload = json.dumps(data, ensure_ascii=False, indent=2)
    uploaded = put_object_bytes(
        s3_key,
        payload.encode("utf-8"),
        content_type="application/json",
        download_name=s3_key.rsplit("/", 1)[-1],
    )
    if not uploaded:
        raise RuntimeError("word bank was not saved to S3")
    clear_wordbank_cache()
    return data


def clear_wordbank_cache() -> None:
    """Drop cached JSON after a word-bank file changes."""
    _court.cache_clear()
    _public_official.cache_clear()
    _org_official.cache_clear()
    _merged_official.cache_clear()
