"""Identify explanations needing a bounded, evidence-backed second reading."""

from __future__ import annotations

import re
from typing import Any

from ..document_parts import parts_on_page
from .comparison_values import normalize_value
from .rules import check_requirement

_UNEXPLAINED_COMPARISON = re.compile(
    r"cited evidence does not establish the proposed failure|"
    r"(?:available material|evidence).{0,60}(?:does not permit|cannot).{0,40}compar|"
    r"(?:cause title|party title).{0,90}(?:not available|not shown|cannot be determined)|"
    r"(?:not all|all listed|every).{0,60}annexures.{0,60}(?:not verified|cannot|compar)",
    re.IGNORECASE | re.DOTALL,
)

_VAGUE = re.compile(
    r"\b(?:the cited entr(?:y|ies)\s+(?:does|do|has|have|gives?|contains?|is|are|lacks?|omits?|fails?)\b|the (?:required )?element is (?:not shown|missing)|"
    r"the fact needed to decide|at least one required element|the document can be read in more than one way)\b",
    re.IGNORECASE,
)
_QUOTED = re.compile(r"[“\"]([^”\"\n]{2,160})[”\"]")


def no_prior_petition_proof(defect: Any, layout: dict | None) -> tuple[int, str] | None:
    """Recognise an affirmative equivalent declaration, never absence by search."""
    requirement = check_requirement(defect).casefold()
    if not all(
        term in requirement
        for term in ("declaration", "no other petition", "leave to appeal")
    ):
        return None
    heading = re.compile(
        r"declaration\s+in\s+terms\s+of\s+rule\s*3\s*\(\s*2\s*\)", re.IGNORECASE
    )
    statement = re.compile(
        r"\b(?:the\s+)?(?:petitioner|appellant)s?\s+(?:has|have)\s+not\s+filed\s+"
        r"(?:any|any\s+other|another|other)\s+petition\s+(?:before|in)\s+"
        r"(?:this\s+hon[’']?ble\s+court|this\s+court|the\s+supreme\s+court)\s+"
        r"against\s+the\s+impugned\s+(?:final\s+)?(?:judg(?:e)?ment|order)\b",
        re.IGNORECASE,
    )
    for number, page in (layout or {}).items():
        if not isinstance(page, dict) or "Main Petition" not in parts_on_page(
            page.get("document_part")
        ):
            continue
        raw = str(page.get("markdown") or page.get("text") or "")
        clean = re.sub(r"<[^>]+>|[*_#]", " ", raw)
        found = heading.search(clean)
        if not found:
            continue
        clause = re.split(
            r"\n\s*4[.)]|declaration\s+in\s+terms\s+of\s+rule\s*5",
            clean[found.end() :],
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        clause = " ".join(clause.split())
        if len(clause) > 1800 or re.search(
            r"\b(?:except|however|withdrawn|pending|incorrect|untrue|false)\b|\bnot\s+(?:true|correct)\b",
            clause,
            re.IGNORECASE,
        ):
            continue
        if statement.search(clause):
            source_heading = heading.search(raw)
            if source_heading is None:
                continue
            source_clause = re.split(
                r"\n\s*4[.)]|declaration\s+in\s+terms\s+of\s+rule\s*5",
                raw[source_heading.start() :],
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            return int(number), source_clause.strip()
    return None


def reasoning_repair_reasons(response: Any, defect: Any) -> list[str]:
    reasons: list[str] = []
    if response.status not in {"defect_found", "needs_review"}:
        return reasons
    details = " ".join(
        [response.observed, response.conclusion, response.review_reason]
        + [element.detail for element in response.elements]
    )
    if _VAGUE.search(details):
        reasons.append(
            "Identify the actual party, signature block, provision or field; generic references do not explain a filing defect."
        )
    if response.status == "needs_review" and _UNEXPLAINED_COMPARISON.search(details):
        reasons.append(
            "Recheck the actual comparison sources together. A missing quoted value is not "
            "a missing document. Inspect cause-title continuations and identify the exact "
            "annexure or field still unresolved. Do not describe available evidence as unavailable."
        )
    if (
        response.status == "needs_review"
        and response.gap == "ambiguous"
        and not str(response.review_reason or response.gap_detail or "").strip()
    ):
        reasons.append(
            "Name the exact unresolved requirement and the conflicting or unreadable source passage; an ambiguity label alone does not substantiate review."
        )
    if response.status == "defect_found":
        for element in response.elements:
            if element.state not in {"missing", "incomplete"}:
                continue
            if re.search(r"\b(?:name|cause title)\b", element.name, re.IGNORECASE):
                values = _QUOTED.findall(element.detail)
                if len(values) == 2 and normalize_value(
                    values[0], "party_name"
                ) == normalize_value(values[1], "party_name"):
                    # This only requests a fresh reading of the full filing.
                    # An incomplete first quotation is not proof of compliance.
                    reasons.append(
                        "The quoted names are equivalent after typographic normalisation. Recheck the remaining matter identity fields independently."
                    )
            if "declaration" in str(defect.requirement).casefold():
                reasons.append(
                    "Compare the meaning of the declaration, its filer and challenged order; do not demand an exact phrase when an equivalent declaration is present."
                )
    return list(dict.fromkeys(reasons))


def enforce_comparison_inventory(response, expected_items):
    """An assertion about a sample cannot settle the rest of the collection."""
    from .schema import ElementFinding, review_confidence_threshold

    if not expected_items:
        return response
    names = {re.sub(r"\W", "", e.name).casefold(): e for e in response.elements}
    missing = [
        mark for mark in expected_items if "annexure" + mark.casefold() not in names
    ]
    if not missing and response.status != "not_applicable":
        return response
    for mark in missing:
        response.elements.append(
            ElementFinding(
                name=f"Annexure {mark}",
                state="not_visible",
                detail=f"Annexure {mark}: the marking, document description and filing page range were not individually verified by this run.",
            )
        )
    # A specifically grounded mismatch may already prove the filing objection.
    # Missing other rows must not suppress that genuine defect.
    if response.status != "defect_found":
        response.status = "needs_review"
        response.confidence = min(
            response.confidence, review_confidence_threshold() - 0.01
        )
        response.gap = "ambiguous"
        response.review_reason = response.gap_detail = (
            "The comparison remains incomplete for "
            + ", ".join(f"Annexure {mark}" for mark in (missing or expected_items))
            + ": their markings, descriptions and filing page ranges were not individually verified."
        )
    return response


def vague_failed_fields(response: Any) -> list[str]:
    return [
        element.name
        for element in response.elements
        if element.state in {"missing", "incomplete"} and _VAGUE.search(element.detail)
    ]
