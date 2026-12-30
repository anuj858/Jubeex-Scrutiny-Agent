"""Word-bank entries for the text on one page.

Public terms live in data/wordbank/public. An organization can keep its own
terms in data/wordbank/org/{organization_id}. A page is sent only the entries
whose source wording it contains. When both banks have the same source word,
the organization English is used.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from extraction_review.s3_artifacts import download_json_object


def _wordbank_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "data" / "wordbank"
        if candidate.is_dir():
            return candidate
    return here.parents[3] / "data" / "wordbank"


WORDBANK_ROOT = _wordbank_root()
_SPACE = re.compile(r"\s+")
_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]+$")


def _safe_segment(value: str | None) -> str:
    text = (value or "").strip()
    return text if text and _SAFE_ID.match(text) else ""


def _read_json(local: Path, s3_key: str) -> dict[str, Any]:
    if local.is_file():
        data = json.loads(local.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    remote = download_json_object(s3_key)
    return remote if isinstance(remote, dict) else {}


@lru_cache(maxsize=1)
def _court() -> dict[str, list[dict[str, Any]]]:
    data = _read_json(WORDBANK_ROOT / "public" / "court.json", "wordbank/public/court.json")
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
    data = _read_json(
        WORDBANK_ROOT / "public" / f"{name}.json",
        f"wordbank/public/{name}.json",
    )
    return tuple(_official_entries(data))


@lru_cache(maxsize=64)
def _org_official(organization_id: str, language: str) -> tuple[dict[str, Any], ...]:
    org = _safe_segment(organization_id)
    name = language.casefold()
    if not org or not name:
        return ()
    data = _read_json(
        WORDBANK_ROOT / "org" / org / f"{name}.json",
        f"org/{org}/wordbank/{name}.json",
    )
    return tuple(_official_entries(data))


@lru_cache(maxsize=64)
def _merged_official(language: str, organization_id: str) -> tuple[dict[str, Any], ...]:
    merged: dict[str, dict[str, Any]] = {}
    for entry in _public_official(language):
        merged[_norm(str(entry["source"]))] = entry
    for entry in _org_official(organization_id, language):
        merged[_norm(str(entry["source"]))] = entry
    return tuple(merged.values())


def _hits(entries: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    return [entry for entry in entries if any(match and match in text for match in entry.get("match", []))]


def _norm(text: str) -> str:
    folded = _SPACE.sub(" ", text or "").strip()
    return re.sub(r"(?<=[\u0900-\u097F]):(?=[\u0900-\u097F])", "ः", folded)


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
            start = 0
            while True:
                index = haystack.find(candidate, start)
                if index < 0:
                    break
                end = index + len(candidate)
                if not any(index < stop and end > begin for begin, stop in taken):
                    taken.append((index, end))
                    found = True
                    break
                start = index + 1
            if found:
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
    text = " ".join(" ".join(part.split()) for part in source_texts)
    if not text.strip():
        return ""
    glossary = _court()
    terms = _hits(glossary["terms"], text)
    examples = _hits(glossary["examples"], text)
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


def clear_wordbank_cache() -> None:
    """Drop cached JSON after a word-bank file changes."""
    _court.cache_clear()
    _public_official.cache_clear()
    _org_official.cache_clear()
    _merged_official.cache_clear()
