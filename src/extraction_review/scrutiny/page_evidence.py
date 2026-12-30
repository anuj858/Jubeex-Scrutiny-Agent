"""Content-based filing presence and complete-page pagination verification."""

from __future__ import annotations

import math
import re
from typing import Any

from ..document_parts import parts_on_page, required_parts_for_defect
from ..layout_index import page_text_with_layout
from .rules import check_requirement
from .schema import DefectResponse, ElementFinding, EvidenceRef, _set_accuracy_outcome
from .source_inventories import positioned_party_status_rows


def _text(page: dict[str, Any]) -> str:
    return page_text_with_layout(page)


def apply_affidavit_blank_policy(defect, response, layout, visual_index):
    """Parser placeholders cannot substitute for an inspected unfilled field."""
    wording = check_requirement(defect).casefold()
    if (
        required_parts_for_defect(defect) != ["Affidavit"]
        or not ("blank" in wording and "body" in wording)
        or not layout
        or response.status == "not_applicable"
    ):
        return response
    pages = {
        n: p
        for n, p in layout.items()
        if "Affidavit" in parts_on_page(p.get("document_part"))
    }
    index = visual_index or {}
    quality = {
        q.get("page"): q
        for q in index.get("quality_assessments") or []
        if isinstance(q, dict)
    }
    failed_pages = {
        f.get("page") for f in index.get("failures") or [] if isinstance(f, dict)
    }
    blanks = []
    for n in pages:
        q = quality.get(n, {})
        if (
            n not in set(index.get("pages") or [])
            or n in failed_pages
            or q.get("readable") is not True
        ):
            continue
        for item in q.get("blank_fields") or []:
            if (
                isinstance(item, dict)
                and item.get("region") in {"body", "verification"}
                and item.get("state") == "blank"
                and item.get("label")
                and _page_number_box(item.get("bbox"))
                and isinstance(item.get("confidence"), (int, float))
                and item["confidence"] >= 0.85
            ):
                blanks.append((n, item))
    if blanks:
        details = [
            f"Physical page {n}, {f['label']}: {f.get('reason') or 'the imaged field is unfilled'}"
            for n, f in blanks
        ]
        refs = []
        for n, f in blanks[:6]:
            words = {
                w for w in re.findall(r"[a-z]+", f["label"].casefold()) if len(w) > 3
            }
            lines = [s.strip() for s in _text(pages[n]).splitlines() if s.strip()]
            line = max(
                lines,
                key=lambda s: len(
                    words.intersection(re.findall(r"[a-z]+", s.casefold()))
                ),
                default="",
            )
            line = re.sub(r":\s*(?:\*\*)?\s*\[_+\]\s*$", "", line).rstrip("* ")
            refs.append(EvidenceRef(page=n, quote=line))
        response.status = "defect_found"
        response.confidence = min(f["confidence"] for _, f in blanks)
        response.summary = "The Affidavit has unfilled body or verification fields."
        response.observed = "; ".join(details)
        response.conclusion = "Only the identified image-confirmed fields are unfilled; parser-added placeholders are not additional defects."
        response.elements = [
            ElementFinding(name=f["label"], state="incomplete", detail=detail)
            for (_, f), detail in zip(blanks, details, strict=True)
        ]
        response.evidence = refs
        response.gap = None
        response.review_reason = response.gap_detail = ""
        response.evidence_request = None
        return response
    complete = (
        bool(pages)
        and index.get("status") == "ok"
        and set(pages).issubset(set(index.get("pages") or []))
        and not failed_pages.intersection(pages)
        and all(
            quality.get(n, {}).get("readable") is True
            and quality.get(n, {}).get("blank_fields_inspected") is True
            and isinstance(quality.get(n, {}).get("confidence"), (int, float))
            and quality[n]["confidence"] >= 0.85
            and not any(
                f.get("state") in {"blank", "uncertain"}
                and f.get("region") in {"body", "verification"}
                for f in quality[n].get("blank_fields") or []
            )
            for n in pages
        )
    )
    if complete:
        return _set_accuracy_outcome(
            response,
            status="compliant",
            conclusive=True,
            summary="The Affidavit body and verification contain no unfilled fields.",
            observed="The complete rendered Affidavit was inspected. No body/verification blank was found; any unallotted case number is in the cause title.",
            conclusion="The body/verification blank-field requirement is satisfied.",
        )
    if response.status == "defect_found":
        response.status = "needs_review"
        response.gap = "ambiguous"
        response.confidence = min(response.confidence, 0.59)
        response.review_reason = response.gap_detail = (
            "The proposed unfilled body/verification field was not confirmed by the "
            "rendered-page field assessment on physical page(s) "
            + ", ".join(map(str, sorted(pages)))
            + "."
        )
        response.observed = "The extracted text suggests an unfilled field, but no exact body/verification blank was confirmed in the image assessment."
        response.conclusion = ""
    return response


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
    explicit_index_route = bool(
        re.search(
            r"filing\s+memo\s*/\s*index", check_requirement(defect), re.IGNORECASE
        )
    )
    primary = {"Main Petition"}
    if not any(
        "Main Petition" in parts_on_page(p.get("document_part"))
        for p in layout.values()
    ):
        primary = {"Cover Page", "Application"}
    petition = " ".join(
        _text(page)
        for page in layout.values()
        if any(
            name in primary
            or ("Application" in primary and name.startswith("Application "))
            for name in parts_on_page(page.get("document_part"))
        )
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
        if not re.search(r"\bPARTICU\s*LARS\b", text, re.IGNORECASE) or (
            not explicit_index_route
            and not re.search(
                r"\b(?:COPIES|COURT\s+FEES|NO\.?\s+OF\s+PAGES)\b", text, re.IGNORECASE
            )
        ):
            continue
        if (
            len(
                re.findall(
                    r"\b(?:Synopsis|SLP|Affidavit|Annexures?|Application|V/A|Vakalatnama)\b",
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
    wording = check_requirement(defect).casefold()
    failed = [
        e
        for e in response.elements
        if e.state in {"missing", "incomplete", "not_visible"}
    ]
    if (
        "cause title" in wording
        and "status" in wording
        and failed
        and all(
            re.search(
                r"blank|empty|missing|not (?:stated|shown)", e.detail, re.IGNORECASE
            )
            for e in failed
        )
    ):
        title_pages = [
            (n, p)
            for n, p in layout.items()
            if "Main Petition" in parts_on_page(p.get("document_part"))
            and re.search(r"position\s+of\s+parties", _text(p), re.IGNORECASE)
        ]
        if len(title_pages) == 1:
            number, page = title_pages[0]
            # A continuation party page requires a separate full-table read.
            continuation = any(
                n != number
                and "Main Petition" in parts_on_page(p.get("document_part"))
                and re.search(
                    r"\|[^\n]*(?:before.{0,40}court|respondent|petitioner)[^\n]*\|",
                    _text(p),
                    re.IGNORECASE,
                )
                for n, p in layout.items()
            )
            rows = positioned_party_status_rows(page) if not continuation else []
            if rows:
                response.evidence = [
                    EvidenceRef(page=number, quote=value)
                    for _, values in rows
                    for value in values
                ][:6]
                return _set_accuracy_outcome(
                    response,
                    status="compliant",
                    conclusive=True,
                    summary="The cause-title table states every party's status in the applicable court columns.",
                    observed=f"Physical page {number}: "
                    + "; ".join(
                        name + ": " + " / ".join(values) for name, values in rows
                    ),
                    conclusion="Original word positions confirm the nonempty role cells; the Markdown table split is not a missing status.",
                )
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
