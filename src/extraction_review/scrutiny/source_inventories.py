"""Source-linked reading aids for multirow Index entries and volume triggers."""

import re

from ..document_parts import parts_on_page
from .citations import excerpt_label


def index_entries(chunks):
    entries = []
    for chunk in chunks:
        if "Index" not in parts_on_page(chunk.get("document_part")):
            continue
        current = None
        for line in str(chunk.get("text") or "").splitlines():
            if not line.lstrip().startswith("|"):
                current = None
                continue
            cells = [
                re.sub(r"<[^>]+>|[*_]", "", c).strip()
                for c in line.strip().strip("|").split("|")
            ]
            if not cells or all(re.fullmatch(r"[-: ]*", c) for c in cells):
                continue
            joined = " ".join(c for c in cells if c)
            mark = re.search(r"\b([PA])\s*[-–]\s*(\d+)\b", joined, re.IGNORECASE)
            if mark and re.search(r"annexure", joined, re.IGNORECASE):
                current = {
                    "mark": f"{mark[1].upper()}-{mark[2]}",
                    "page": chunk.get("page"),
                    "source": excerpt_label(chunk),
                    "text": joined,
                }
                entries.append(current)
            elif current is not None and not cells[0]:
                current["text"] += " " + joined
            elif cells[0]:
                current = None
    return entries


def format_index_inventory(chunks, max_chars=12_000):
    entries = index_entries(chunks)
    if not entries:
        return ""
    lines = [
        "INDEX TABLE READING AID (not a complete inventory): blank-serial continuation rows belong to the preceding entry. Reconstructions are derived; quote the original excerpts, not this aid."
    ]
    used = len(lines[0])
    for entry in entries:
        line = f"{entry['mark']} [source {entry['source']}, physical page {entry['page']}]: {entry['text']}"
        used += len(line) + 1
        if used > min(12_000, max_chars):
            break
        lines.append(line)
    return "\n".join(lines) if len(lines) > 1 else ""


def volume_refs(layout):
    """Volume evidence from filing Covers/Indexes, not volumes in annexed records."""
    found = []
    for number, page in (layout or {}).items():
        if not {"Index", "Cover Page"}.intersection(
            parts_on_page(page.get("document_part"))
        ):
            continue
        text = str(page.get("markdown") or page.get("text") or "")
        for line in text.splitlines():
            clean = re.sub(r"<[^>]+>|[*_#]", "", line).strip()
            if re.search(
                r"\b(?:INDEX\s+)?VOLUME\s*[-.:]?\s*(?:II|III|IV|V|[2-9]|\d{2,})\b",
                clean,
                re.IGNORECASE,
            ):
                found.append((number, line))
                break
    return found


def matches_matter_title(text, layout):
    """Require both candidate parties in the opening Main Petition pages."""
    opening = [
        p
        for _, p in sorted((layout or {}).items())
        if "Main Petition" in parts_on_page(p.get("document_part"))
    ][:3]
    corpus = re.sub(
        r"\W+",
        "",
        " ".join(
            str(p.get("markdown") or p.get("text") or "") for p in opening
        ).casefold(),
    )
    parties = []
    for line in text.splitlines():
        clean = re.sub(r"<[^>]+>|[*_#]", "", line).strip()
        match = re.match(
            r"(.+?)\s*(?:\.{2,}|…|–|—)\s*(?:Petitioner|Appellant|Respondent)s?\b",
            clean,
            re.IGNORECASE,
        )
        if match:
            name = re.sub(r"^versus\s+", "", match[1], flags=re.IGNORECASE)
            name = re.sub(
                r"\s*(?:&|and)?\s*\b(?:ors|others)\.?\s*$",
                "",
                name,
                flags=re.IGNORECASE,
            )
            parties.append(re.sub(r"\W+", "", name.casefold()))
    return len(parties) >= 2 and all(
        len(name) >= 5 and name in corpus for name in parties
    )
