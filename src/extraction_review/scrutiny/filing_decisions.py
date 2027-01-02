"""Conservative applicability and scope checks against saved requirements."""

import re

from ..document_parts import is_base_filing_timeliness
from .comparison_values import normalize_value
from .rules import check_requirement
from .schema import (
    _CERTIFICATION_EXEMPTION,
    _application_proof,
    _move_to_review,
    _set_accuracy_outcome,
)
from .source_inventories import volume_refs


def _review(response, detail):
    response = _move_to_review(response, gap="ambiguous", detail=detail)
    response.review_reason = response.gap_detail
    return response


def apply_filing_evidence_policy(defect, response, layout, *, scope_complete=False):
    wording = check_requirement(defect)
    policy = wording + "\n" + (getattr(defect, "ai_note", None) or "")
    if is_base_filing_timeliness(defect):
        proof = any(
            ref.page is not None
            and re.search(
                r"registry|filing\s+receipt|diary\s+(?:date|number)|e-?filing\s+receipt",
                ref.quote,
                re.IGNORECASE,
            )
            and any(
                normalize_value(m.group(1), "legal_date") is not None
                for m in re.finditer(
                    r"(?:date\s+of\s+(?:filing|presentation)|(?:filed|presented)\s+on|filing\s+date)\s*[:=-]?\s*(\d{1,4}[./-]\d{1,2}[./-]\d{2,4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})\b",
                    ref.quote,
                    re.IGNORECASE,
                )
            )
            for ref in response.evidence
        )
        if not proof:
            return _review(
                response,
                "The authoritative Registry filing date is unavailable. The scrutiny date and drafting date cannot substitute for it. Absence of a condonation application does not make base filing timeliness inapplicable.",
            )
        return response
    failures = [e for e in response.elements if e.state in {"missing", "incomplete"}]
    all_forums = r"\b(?:each|every|all)\s+(?:(?:earlier|previous|historical|lower)\s+)?(?:courts?|forums?|tribunals?)\b"
    if response.status == "defect_found" and failures:
        if (
            re.search(r"status|position", wording, re.IGNORECASE)
            and re.search(
                r"courts?\s+below|lower\s+courts?|forums?\s+below",
                wording,
                re.IGNORECASE,
            )
            and not re.search(all_forums, policy, re.IGNORECASE)
            and all(re.search(all_forums, e.detail, re.IGNORECASE) for e in failures)
        ):
            return _review(
                response,
                "The allegation requires party status in every historical forum, but the saved instructions do not resolve that scope. Confirm whether the requirement concerns the immediately challenged court or all earlier forums before finding a defect.",
            )
        components = r"\bPIN\b|postal\s+code|\bstate\b|union\s+territory"
        if (
            "address" in wording.casefold()
            and not re.search(components, policy, re.IGNORECASE)
            and all(re.search(components, e.detail, re.IGNORECASE) for e in failures)
        ):
            return _review(
                response,
                "The proposed address defect adds mandatory state/PIN components that the saved requirement does not specify. Confirm the applicable address completeness standard before finding a defect.",
            )
    if not layout or not scope_complete:
        return response
    if re.search(
        r"more\s+than\s+one\s+volume|multiple\s+volumes", wording, re.IGNORECASE
    ) and not volume_refs(layout):
        return _set_accuracy_outcome(
            response,
            status="not_applicable",
            conclusive=True,
            summary="No second volume activates this requirement.",
            observed="The complete filing has no separately identified later volume; Part-I/Part-II Index columns are not volume divisions.",
            conclusion="The multiple-volume requirement is not activated.",
        )
    if all(
        t in wording.casefold() for t in ("application", "certified copy", "exemption")
    ) and not re.search(
        r"signature|signed|endorsement|true\s+(?:typed\s+)?copy|certification",
        policy,
        re.IGNORECASE,
    ):
        proof = _application_proof(layout, _CERTIFICATION_EXEMPTION)
        if proof:
            response.evidence = proof
            return _set_accuracy_outcome(
                response,
                status="compliant",
                conclusive=True,
                summary="The certified-copy exemption application is filed.",
                observed="The application expressly seeks exemption from filing the certified copy of the challenged order.",
                conclusion="The application-presence requirement is satisfied; signature and endorsement checks remain separate.",
            )
    return response
