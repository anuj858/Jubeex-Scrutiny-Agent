"""Content-based filing presence and complete-page pagination verification."""

from __future__ import annotations

import math
import re
from typing import Any

from ..document_parts import parts_on_page, required_parts_for_defect
from .schema import DefectResponse, ElementFinding, EvidenceRef


def _text(page: dict[str, Any]) -> str:
    return str(page.get("markdown") or page.get("text") or "")


def filing_presence_check(defect: Any) -> bool:
    return (
        required_parts_for_defect(defect) == ["Filing Memo"]
        and bool(getattr(defect, "manifest_absence_proves_defect", False))
        and bool(
            re.search(
                r"\b(?:filed|filing|present)\b", defect.requirement, re.IGNORECASE
            )
        )
        and not re.search(
            r"\b(?:signed|signature|execution|date)\b",
            defect.requirement,
            re.IGNORECASE,
        )
    )


def filing_index_pages(
    defect: Any,
    layout: dict[int, dict[str, Any]] | None,
    *,
    require_matter_match: bool = True,
) -> list[int]:
    """Find actual filing inventories for this matter, never index references."""
    if not filing_presence_check(defect) or not layout:
        return []
    petition = " ".join(
        _text(page)
        for page in layout.values()
        if "Main Petition" in parts_on_page(page.get("document_part"))
    )
    petition_key = re.sub(r"\W+", "", petition.casefold())
    found = []
    for number, page in layout.items():
        text = _text(page)
        if not re.search(r"\bSUPREME\s+COURT\s+OF\s+INDIA\b", text, re.IGNORECASE):
            continue
        if not re.search(
            r"(?im)^\s*#*\s*(?:INDEX|FILING\s+INDEX|MEMO\s+OF\s+FILING|FILING\s+MEMO)\s*$",
            re.sub(r"</?u>|\*", "", text),
        ):
            continue
        if not re.search(r"\bFILED\s+BY\b", text, re.IGNORECASE):
            continue
        if not re.search(r"\bPARTICULARS\b", text, re.IGNORECASE) or not re.search(
            r"\b(?:COPIES|COURT\s+FEES|NO\.?\s+OF\s+PAGES)\b", text, re.IGNORECASE
        ):
            continue
        if (
            len(
                re.findall(
                    r"\b(?:Synopsis|SLP|Affidavit|Annexures?|V/A|Vakalatnama)\b",
                    text,
                    re.IGNORECASE,
                )
            )
            < 2
        ):
            continue
        # Both sides of this candidate's cause title must occur in the Main
        # Petition. A filing index of another matter cannot satisfy presence.
        parties = []
        for line in text.splitlines():
            match = re.match(
                r"\s*(.+?)\s*(?:\.{2,}|…|–|—)\s*(?:Petitioner|Respondent)s?\b",
                line,
                re.IGNORECASE,
            )
            if match:
                name = re.sub(r"^\s*versus\s+", "", match[1], flags=re.IGNORECASE)
                name = re.sub(
                    r"\s*(?:&|and)?\s*\b(?:ors|others)\.?\s*$",
                    "",
                    name,
                    flags=re.IGNORECASE,
                )
                parties.append(re.sub(r"\W+", "", name.casefold().strip("* _")))
        if not require_matter_match or (
            len(parties) >= 2
            and all(len(name) >= 5 and name in petition_key for name in parties)
        ):
            found.append(number)
    return found


def pagination_check(defect: Any) -> bool:
    wording = defect.requirement.casefold()
    return (
        "Annexures" in required_parts_for_defect(defect)
        and bool(re.search(r"\b(?:each|every)\b", wording))
        and bool(re.search(r"\b(?:page numbers?|paginated|pagination)\b", wording))
        and not re.search(r"\b(?:compare|match|correspond|reference|index)\b", wording)
    )


def _page_number_box(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    try:
        x, y = float(value["x"]), float(value["y"])
        width = float(value.get("w", value.get("width")))
        height = float(value.get("h", value.get("height")))
    except (KeyError, ValueError, TypeError):
        return False
    return (
        all(math.isfinite(n) for n in (x, y, width, height))
        and 0 <= x < 1
        and 0 <= y < 1
        and 0 < width <= 1 - x
        and 0 < height <= 1 - y
    )


def _refs(
    pages: list[int], layout: dict[int, dict[str, Any]], chunks: list[dict[str, Any]]
) -> list[EvidenceRef]:
    refs = []
    for number in pages[:6]:
        chunk = next((c for c in chunks if c.get("page") == number), {})
        text = _text(layout[number])
        # Quote source text only. The visual absence observation is recorded
        # separately in the explanation, never fabricated as a PDF quotation.
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if lines:
            refs.append(
                EvidenceRef(
                    page=number,
                    chunk_id=chunk.get("excerpt_id"),
                    quote="\n".join(lines[:2]),
                )
            )
    return refs


def apply_page_evidence_policy(
    defect: Any,
    response: DefectResponse,
    layout: dict[int, dict[str, Any]] | None,
    chunks: list[dict[str, Any]],
    visual_index: dict[str, Any] | None,
) -> DefectResponse:
    """Decide these content/visual checks from explicit evidence, not samples."""
    if not layout or response.status == "not_applicable":
        return response
    decision_confidence = 0.95
    candidates = filing_index_pages(defect, layout)
    if candidates:
        number = candidates[0]
        response.status = "compliant"
        response.summary = "A filing index for this matter is present."
        response.observed = (
            f"Physical page {number}, headed INDEX or Filing Memo/Index, identifies this matter "
            "and lists the papers being filed, with filing-table details and a Filed by endorsement."
        )
        response.conclusion = "The document's filing purpose is established by its contents; the heading alone does not make it a paper-book index."
        response.evidence = _refs([number], layout, chunks)
    elif pagination_check(defect):
        required = sorted(
            n
            for n, page in layout.items()
            if any(
                part.casefold().startswith("annexure")
                for part in parts_on_page(page.get("document_part"))
            )
        )
        if not required:
            return response
        index = visual_index or {}
        failed_pages = {
            f.get("page") for f in index.get("failures", []) if isinstance(f, dict)
        }
        seen_pages = set(index.get("pages") or [])
        by_page = {}
        duplicates = set()
        for item in index.get("quality_assessments") or []:
            if isinstance(item, dict) and item.get("page") in required:
                number = item["page"]
                if number in by_page:
                    duplicates.add(number)
                by_page[number] = item
        absent, unresolved = [], []
        for number in required:
            item = by_page.get(number, {})
            assessment = item.get("pagination") or {}
            if not isinstance(assessment, dict):
                assessment = {}
            try:
                confidence = float(assessment.get("confidence") or 0)
            except (TypeError, ValueError):
                confidence = 0.0
            if (
                number not in seen_pages
                or number in failed_pages
                or number in duplicates
                or item.get("readable") is not True
                or not math.isfinite(confidence)
                or confidence < 0.85
            ):
                unresolved.append(number)
            elif (
                assessment.get("state") == "absent"
                and str(assessment.get("reason") or "").strip()
                and not (
                    assessment.get("number_kind") == "filing"
                    and assessment.get("number")
                )
            ):
                absent.append(number)
            elif not (
                assessment.get("state") == "present"
                and assessment.get("number_kind") == "filing"
                and str(assessment.get("number") or "").strip()
                and _page_number_box(assessment.get("bbox"))
            ):
                unresolved.append(number)
        if absent:
            decision_confidence = min(
                float(by_page[n]["pagination"]["confidence"]) for n in absent
            )
            number = absent[0]
            page = layout[number]
            label = ", ".join(parts_on_page(page.get("document_part")))
            response.status = "defect_found"
            response.summary = (
                f"Filing pagination is missing on {label}, physical page {number}."
            )
            response.observed = (
                f"The complete readable page was visually inspected. "
                f"{by_page[number]['pagination']['reason']}"
            )
            response.conclusion = "This specific page has no filing page number; the finding does not rely on a compliant sample."
            response.evidence = _refs(absent, layout, chunks)
        elif unresolved:
            response.status = "needs_review"
            response.confidence = min(response.confidence, 0.5)
            shown = ", ".join(map(str, unresolved[:3]))
            response.summary = (
                "Filing pagination could not be verified on specific Annexure pages."
            )
            response.observed = (
                "No inspected page has been established as missing its filing number."
            )
            response.conclusion = ""
            response.gap = "ambiguous"
            response.gap_detail = response.review_reason = (
                f"Filing page-number evidence is missing, unclear or conflicting on physical "
                f"page(s) {shown} ({len(unresolved)} page(s) unresolved)."
            )
            response.elements = [
                ElementFinding(
                    name="Annexure pagination",
                    state="not_visible",
                    detail=response.review_reason,
                )
            ]
            response.evidence = _refs(unresolved, layout, chunks)
            return response
        else:
            decision_confidence = min(
                float(by_page[n]["pagination"]["confidence"]) for n in required
            )
            response.status = "compliant"
            response.summary = f"Filing page numbers are confirmed on all {len(required)} Annexure pages."
            response.observed = "Every required Annexure page has its own readable filing page-number assessment."
            response.conclusion = "The conclusion uses the complete page inventory, not only the displayed citations."
            response.evidence = _refs(required, layout, chunks)
    else:
        return response
    response.confidence = decision_confidence
    response.gap = None
    response.gap_detail = response.review_reason = ""
    response.elements = [
        ElementFinding(
            name="Filing index presence" if candidates else "Annexure pagination",
            state="missing" if response.status == "defect_found" else "present",
            detail=response.observed,
        )
    ]
    response.evidence_request = None
    return response
