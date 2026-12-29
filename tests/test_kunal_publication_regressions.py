"""Decision and reuse regressions from SCR-2026-000077; no live calls."""

from types import SimpleNamespace

import pytest

from extraction_review.document_parts import dependency_parts_for_defect
from extraction_review.scrutiny.schema import (
    DefectResponse,
    ElementFinding,
    EvidenceRef,
    apply_accuracy_policy,
    apply_element_status_contract_policy,
    apply_publication_decision_policy,
)


@pytest.mark.parametrize(
    "detail",
    [
        "The authoritative filing date needed for comparison is unavailable.",
        "Whether a permission application is required cannot be decided.",
        "The chronology comparison cannot be completed.",
    ],
)
def test_uncertainty_cannot_be_promoted_into_open_defect(detail):
    response = DefectResponse(
        check_id="test",
        status="needs_review",
        confidence=0.9,
        summary=detail,
        elements=[
            ElementFinding(name="Required comparison", state="missing", detail=detail)
        ],
        evidence=[EvidenceRef(page=1, quote="Order dated 03.08.2026")],
    )
    result = apply_element_status_contract_policy(response, scope_complete=True)
    assert result.status == "needs_review"
    assert apply_publication_decision_policy(result).status == "needs_review"


def test_publication_guard_preserves_independently_proven_failure():
    response = DefectResponse(
        check_id="test",
        status="defect_found",
        confidence=0.9,
        summary="One date is unclear; the required signature is missing.",
        elements=[
            ElementFinding(
                name="Signature",
                state="missing",
                detail="The complete execution block is blank.",
            ),
            ElementFinding(name="Date", state="not_visible", detail="Date is unclear."),
        ],
        evidence=[EvidenceRef(page=1, quote="Signature: ______")],
    )
    assert apply_publication_decision_policy(response).status == "defect_found"


def test_publication_guard_withholds_only_unresolved_elements():
    response = DefectResponse(
        check_id="test",
        status="defect_found",
        confidence=0.9,
        summary="The date remains unverified.",
        evidence=[],
        elements=[
            ElementFinding(name="Date", state="not_visible", detail="Date is obscured.")
        ],
    )
    assert apply_publication_decision_policy(response).status == "needs_review"


@pytest.mark.parametrize("target", ["Custody Certificate", "Appendix"])
def test_required_target_never_reappears_as_fallback_dependency(target):
    defect = SimpleNamespace(
        evaluation_config={"conditional": {"target_documents": [target]}},
        dependency_parts=[target],
        inspect_parts=[target],
        defect=f"{target} not filed",
        requirement=f"{target} must be filed",
        manifest_absence_proves_defect=False,
    )
    assert dependency_parts_for_defect(defect) == []


def test_other_accused_in_charge_sheet_prevent_sole_accused_na():
    defect = SimpleNamespace(
        decision_profile="coaccused_disclosure",
        evaluation_config={},
        defect="Co-accused disclosure missing",
        requirement="Disclose co-accused bail history",
    )
    response = DefectResponse(
        check_id="test",
        status="not_applicable",
        confidence=0.95,
        summary="The petition party table names one accused.",
        evidence=[],
    )
    result = apply_accuracy_policy(
        defect,
        response,
        {
            68: {
                "document_part": "Annexure P-3",
                "text": "Other accused persons Vikas Kumar and Ravi Sahni were arrested.",
            }
        },
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )
    assert result.status == "needs_review"
    assert "other accused" in result.gap_detail


def test_translation_exemption_does_not_activate_bail_application_history():
    defect = SimpleNamespace(
        decision_profile="current_bail_application_history",
        evaluation_config={},
        defect="Earlier bail application details missing",
        requirement="Disclose prior application particulars",
    )
    response = DefectResponse(
        check_id="test",
        status="defect_found",
        confidence=0.95,
        summary="Bench and earlier filing date are omitted.",
        evidence=[],
    )
    result = apply_accuracy_policy(
        defect,
        response,
        {
            70: {
                "document_part": "Application 1",
                "text": "APPLICATION FOR EXEMPTION FROM TRANSLATIONS\nThe High Court dismissed regular bail.",
            }
        },
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )
    assert result.status == "not_applicable"
