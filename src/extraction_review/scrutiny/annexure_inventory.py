"""Verify first-page filing marks across the complete annexure inventory."""

import re

from ..document_parts import parts_on_page, required_parts_for_defect
from .page_evidence import _page_number_box, _refs
from .rules import check_requirement
from .schema import ElementFinding


def apply_annexure_mark_policy(defect, response, layout, chunks, visual_index):
    requirement = check_requirement(defect)
    if (
        not layout
        or "Annexures" not in required_parts_for_defect(defect)
        or not re.search(
            r"\bmust be marked\b|\bmarked\s+(?:P|A)[-–]1", requirement, re.IGNORECASE
        )
    ):
        return response
    first = {}
    for number, page in sorted(layout.items()):
        for part in parts_on_page(page.get("document_part")):
            if part.casefold().startswith("annexure"):
                first.setdefault((page.get("slot_id") or part, part), number)
    if not first:
        return response
    index = visual_index or {}
    by_page = {}
    duplicates = set()
    for item in index.get("quality_assessments") or []:
        if not isinstance(item, dict):
            continue
        if item.get("page") in by_page:
            duplicates.add(item["page"])
        by_page[item.get("page")] = item
    failures = {
        f.get("page") for f in index.get("failures") or [] if isinstance(f, dict)
    }
    unresolved, absent, found = [], [], {}
    for number in first.values():
        item = by_page.get(number, {})
        mark = item.get("annexure_mark") or {}
        try:
            confident = float(mark.get("confidence", 0)) >= 0.85
        except (ValueError, TypeError, AttributeError):
            confident = False
        if (
            number not in (index.get("pages") or [])
            or number in failures
            or number in duplicates
            or item.get("readable") is not True
            or not confident
        ):
            unresolved.append(number)
        elif mark.get("state") == "absent" and mark.get("reason"):
            absent.append(number)
        elif mark.get("state") == "present" and _page_number_box(mark.get("bbox")):
            value = re.sub(r"[\s–—]", "", str(mark.get("visible_text") or "").upper())
            matched = re.fullmatch(r"(?:ANNEXURE)?([PA][-]?\d+|R[-]?[IVX]+/\d+)", value)
            if matched:
                found[number] = matched[1]
            else:
                unresolved.append(number)
        else:
            unresolved.append(number)
    if absent:
        response.status = "defect_found"
        response.summary = f"The filing mark is missing on the Annexure beginning at physical page {absent[0]}."
        response.observed = by_page[absent[0]]["annexure_mark"]["reason"]
        selected = absent
    elif unresolved:
        response.status = "needs_review"
        response.confidence = min(response.confidence, 0.5)
        response.summary = "Specific Annexure first-page markings remain unverified."
        response.observed = (
            f"Filing marks were confirmed for {len(found)} of {len(first)} Annexures."
        )
        response.review_reason = response.gap_detail = (
            "The actual first-page filing mark was not verified on physical page(s) "
            + ", ".join(map(str, unresolved[:4]))
            + f" ({len(unresolved)} Annexure(s) unresolved)."
        )
        response.gap = "ambiguous"
        response.elements = [
            ElementFinding(
                name="Annexure filing marks",
                state="not_visible",
                detail=response.review_reason,
            )
        ]
        response.evidence = _refs(unresolved, layout, chunks)
        response.conclusion = ""
        return response
    else:
        # Repeated marks and representation-series conflicts need semantic
        # comparison with the Index/party role; do not silently certify them.
        duplicate_marks = len(set(found.values())) != len(found)
        expected_petitioner_series = all(
            re.search(r"Annexure\s+[PA][ -]?\d+", part, re.IGNORECASE)
            for _, part in first
        )
        conflicting_series = expected_petitioner_series and any(
            value.startswith("R") for value in found.values()
        )
        if duplicate_marks or conflicting_series:
            response.status = "needs_review"
            response.confidence = min(response.confidence, 0.5)
            response.observed = "; ".join(
                f"physical page {n}: {value}" for n, value in found.items()
            )
            response.summary = (
                "The inspected Annexure marks require a source-specific comparison."
            )
            response.review_reason = response.gap_detail = (
                "The first-page marks contain a repeated identifier across distinct Annexures."
                if duplicate_marks
                else "A respondent-series mark appears on a petitioner-labelled Annexure; the filing party and series must be established from the source documents."
            )
            response.gap = "conflict"
            response.elements = [
                ElementFinding(
                    name="Annexure filing series",
                    state="not_visible",
                    detail=response.review_reason,
                )
            ]
            response.evidence = _refs(list(found), layout, chunks)
            return response
        response.status = "compliant"
        response.summary = (
            f"The filing marks are confirmed on all {len(first)} Annexure first pages."
        )
        response.observed = "Every filed Annexure has an individually inspected first-page filing mark; Index references were not substituted for those marks."
        selected = list(first.values())
    response.confidence = 0.9
    response.gap = None
    response.gap_detail = response.review_reason = ""
    response.conclusion = response.summary
    response.elements = [
        ElementFinding(
            name="Annexure filing marks",
            state="present" if response.status == "compliant" else "missing",
            detail=response.observed,
        )
    ]
    response.evidence = _refs(selected, layout, chunks)
    return response
