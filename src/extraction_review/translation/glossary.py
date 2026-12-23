"""Glossary entries for the text on one page, from glossary.json.

The translation prompt stays the same for every document. Domain terms live in
glossary.json, and a page is sent only the entries whose source wording it
contains, so the list can grow without making every request longer.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

GLOSSARY_PATH = Path(__file__).with_name("glossary.json")


@lru_cache(maxsize=1)
def _glossary() -> dict[str, list[dict[str, Any]]]:
    data = json.loads(GLOSSARY_PATH.read_text(encoding="utf-8"))
    return {"terms": data.get("terms", []), "examples": data.get("examples", [])}


def _hits(entries: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    return [entry for entry in entries if any(match and match in text for match in entry.get("match", []))]


def glossary_note(source_texts: list[str]) -> str:
    """The glossary section for a page, or "" when nothing on it matches."""
    text = " ".join(" ".join(part.split()) for part in source_texts)
    if not text.strip():
        return ""
    glossary = _glossary()
    terms = _hits(glossary["terms"], text)
    examples = _hits(glossary["examples"], text)
    lines: list[str] = []
    if terms:
        lines.append("Glossary for this page (use these English terms):")
        lines.extend(f"- {', '.join(entry['match'])} = {entry['english']}" for entry in terms)
    if examples:
        lines.append("Examples of this wording:")
        lines.extend(f"- {entry['source']} = {entry['english']}" for entry in examples)
    return "\n".join(lines)
