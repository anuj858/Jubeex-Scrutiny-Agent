"""Reconcile public review blockers with the evidence actually available."""

from __future__ import annotations

import re
from typing import Any

from ..document_parts import required_parts_for_defect
from .rules import check_requirement
from .schema import (
    Coverage,
    DefectResponse,
    _ref_matches_document,
    review_confidence_threshold,
)
from .source_inventories import cause_title_pages, volume_refs

_GENERIC = re.compile(
    r"^(?:the document can be read in more than one way|the fact needed to decide this check could not be verified on the reviewed pages|at least one required element was not completely inspected|manual verification is required|compliance cannot be determined)[.! ]*$",
    re.IGNORECASE,
)


def reconcile_review_explanation(
    defect: Any,
    response: DefectResponse,
    coverage: Coverage,
    layout: dict | None,
    chunks: list[dict],
    visual_index: dict | None,
) -> DefectResponse:
    if response.status != "needs_review":
        return response
    response.confidence = min(response.confidence, review_confidence_threshold() - 0.01)
    reason = str(response.review_reason or response.gap_detail or "").strip()
    wording = check_requirement(defect)
    claim = f"{reason} {response.observed}"
    title_pages = (
        cause_title_pages(layout) if "cause title" in wording.casefold() else []
    )
    if (
        coverage.scope_complete
        and title_pages
        and re.search(
            r"cause title.{0,100}(?:not available|not shown|unavailable)",
            claim,
            re.IGNORECASE | re.DOTALL,
        )
    ):
        where = ", ".join(str(n) for n in title_pages)
        response.observed = (
            f"The Impugned Order contains cause-title text on physical pages {where}."
        )
        response.review_reason = response.gap_detail = (
            "The challenged judgment's case identity was not conclusively compared "
            "with the filing's references in this run. The cause-title text is present "
            f"on physical pages {where}; no specific conflicting party entry was established."
        )
        return response
    volumes = (
        volume_refs(layout)
        if getattr(defect, "decision_profile", None) == "volume_cover_requirement"
        else []
    )
    if volumes and re.search(
        r"no grounded passage establishes a second|later volume.+not available",
        claim,
        re.IGNORECASE,
    ):
        number, heading = volumes[0]
        response.observed = f"A later volume is established by the filing heading {heading.strip()} on physical page {number}."
        target = (
            "separate volume-wise Index and its position after the cover"
            if "index" in wording.casefold()
            else "separate cover and its placement at the beginning of that volume"
        )
        response.review_reason = response.gap_detail = (
            f"Multiple volumes are established, but the {target} was not verified for the identified later volume."
        )
        return response
    if coverage.visual_complete and re.search(
        r"(?:page images?|rendered pages?).{0,50}(?:not available|unavailable|not shown)",
        claim,
        re.IGNORECASE,
    ):
        assessments = (visual_index or {}).get("quality_assessments") or []
        confirmed_readable = bool(assessments) and all(
            item.get("readable") is True for item in assessments
        )
        known = f"The {len(coverage.visual_pages_reviewed)} required page images were inspected"
        if confirmed_readable:
            known += " and their recorded readability assessments are positive"
        # Do not replace an unrelated, precise text/comparison blocker with
        # a generic 'visual feature' explanation merely because the model also
        # made a stale image-availability claim.
        unresolved_text = [
            e
            for e in response.elements
            if e.state == "not_visible"
            and e.detail.strip()
            and not re.search(
                r"(?:images?|rendered pages?).{0,70}(?:unavailable|not available|not shown)",
                e.detail,
                re.IGNORECASE,
            )
        ]
        if unresolved_text:
            response.observed = known + "."
            response.review_reason = response.gap_detail = "; ".join(
                f"{e.name}: {e.detail}" for e in unresolved_text
            )
            return response
        response.observed = known + "."
        unresolved = []
        if re.search(r"\bA4\b|paper size|dimensions", wording, re.IGNORECASE):
            unresolved.append("A4 sheet dimensions")
        if re.search(r"\bmargins?\b", wording, re.IGNORECASE):
            unresolved.append("the required margin measurements")
        if re.search(r"one side|one-sided|single-sided", wording, re.IGNORECASE):
            unresolved.append("physical one-sided printing")
        if not unresolved:
            unresolved = [e.name for e in response.elements if e.state == "not_visible"]
        response.review_reason = response.gap_detail = (
            "The page images were inspected, but "
            + ", ".join(unresolved or ["the decisive visual feature"])
            + " was not established by the recorded field-specific assessments."
        )
        return response

    # Retain a concrete blocker. Do not replace it with a generic policy label.
    internal_generic = bool(
        re.search(
            r"proposed finding.+decisive fact could not be established|"
            r"cited evidence does not establish the proposed failure",
            reason,
            re.IGNORECASE,
        )
    )
    if reason and not _GENERIC.fullmatch(reason) and not internal_generic:
        return response
    unresolved = [e for e in response.elements if e.state == "not_visible"]
    if unresolved:
        response.review_reason = response.gap_detail = "; ".join(
            f"{e.name}: {e.detail}"
            if e.detail.strip()
            else f"{e.name} was not verified"
            for e in unresolved
        )
        return response
    comparison = (getattr(defect, "evaluation_config", None) or {}).get(
        "comparison"
    ) or {}
    missing = []
    for operand in comparison.get("operands") or []:
        if not isinstance(operand, dict) or not operand.get("required", True):
            continue
        refs = [ref for ref in response.evidence if ref.operand_id == operand.get("id")]
        if not any(
            _ref_matches_document(
                ref, operand.get("source_document", ""), layout, chunks
            )
            for ref in refs
        ):
            missing.append(
                f"{str(operand.get('field') or 'value').replace('_', ' ')} in {operand.get('source_document')}"
            )
    if missing:
        response.review_reason = response.gap_detail = (
            "The comparison has not verified " + "; ".join(missing) + "."
        )
    else:
        parts = ", ".join(required_parts_for_defect(defect)) or "the filing"
        response.review_reason = response.gap_detail = (
            f"This run inspected {parts}, but did not identify a specific unresolved requirement "
            "or conflicting passage to substantiate its review outcome."
        )
    return response
