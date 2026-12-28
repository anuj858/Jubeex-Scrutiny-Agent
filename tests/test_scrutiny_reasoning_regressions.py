"""Regressions from the dev Kunal Yadav reasoning audit."""

from types import SimpleNamespace

import pytest

from extraction_review.scrutiny.prompts import compose_reasoning
from extraction_review.scrutiny.schema import (
    DefectResponse,
    ElementFinding,
    apply_comparison_operand_policy,
    apply_conclusive_decision_profile_policy,
    apply_element_status_contract_policy,
    review_reason_for_response,
)


@pytest.mark.parametrize(
    ("profile", "text"),
    [
        (
            "official_translation_exemption",
            "APPLICATION FOR EXEMPTION FROM FILING OFFICIAL TRANSLATION",
        ),
        (
            "certified_copy_endorsement",
            "APPLICATION SEEKING EXEMPTION FROM FILING CERTIFIED COPY OF THE IMPUGNED ORDER",
        ),
    ],
)
def test_evidenced_alternative_survives_stale_elements_and_operands(profile, text):
    defect = SimpleNamespace(
        decision_profile=profile,
        evaluation_config={
            "comparison": {
                "operands": [
                    {
                        "id": "original",
                        "source_document": "Impugned Order",
                        "field": "copy",
                    }
                ]
            }
        },
    )
    response = DefectResponse(
        check_id="configured-row",
        status="needs_review",
        confidence=0.6,
        summary="The original was not verified.",
        evidence=[],
        elements=[ElementFinding(name="original copy", state="not_visible")],
    )
    layout = {17: {"document_part": "Application", "text": text}}
    response = apply_conclusive_decision_profile_policy(
        defect,
        response,
        layout,
        scope_complete=False,
    )
    response = apply_comparison_operand_policy(defect, response, layout, [])
    response = apply_element_status_contract_policy(
        response,
        scope_complete=False,
        visual_required=True,
        visual_complete=False,
    )
    assert response.status == "compliant"
    assert response.gap is None
    assert all(e.state == "present" for e in response.elements)
    assert "_conclusive_profile" not in response.model_dump()
    assert "_conclusive_profile" not in DefectResponse.model_json_schema()["properties"]


def test_model_compliance_cannot_bypass_missing_visual_evidence():
    response = DefectResponse(
        check_id="visual-row",
        status="compliant",
        confidence=0.9,
        summary="Signed",
        evidence=[],
        elements=[ElementFinding(name="signature", state="present")],
    )
    response = apply_element_status_contract_policy(
        response,
        scope_complete=True,
        visual_required=True,
        visual_complete=False,
        visual_gap_detail="Vakalatnama physical page 93 could not be rendered.",
    )
    assert response.status == "needs_review"
    assert "93" in response.gap_detail


@pytest.mark.parametrize("part", ["Index", "Main Petition", "Annexures"])
def test_application_reference_does_not_prove_a_filed_alternative(part):
    defect = SimpleNamespace(decision_profile="official_translation_exemption")
    response = DefectResponse(
        check_id="translation-row",
        status="needs_review",
        confidence=0.6,
        summary="The actual application has not been inspected.",
        evidence=[],
    )
    decided = apply_conclusive_decision_profile_policy(
        defect,
        response,
        {
            1: {
                "document_part": part,
                "text": "APPLICATION FOR EXEMPTION FROM FILING OFFICIAL TRANSLATIONS",
            }
        },
        scope_complete=True,
    )
    assert decided.status == "needs_review"
    assert not decided._conclusive_profile


def test_conflict_does_not_invent_a_visible_mark():
    response = DefectResponse(
        check_id="date-row",
        status="needs_review",
        confidence=0.7,
        summary="Date unresolved",
        observed="The date field is blank.",
        gap="conflict",
        evidence=[],
    )
    reason = review_reason_for_response(response)
    assert "visible mark" not in reason
    assert "not been identified" in reason


def test_visual_gap_keeps_document_and_page_in_public_reasoning():
    response = DefectResponse(
        check_id="signature-row",
        status="needs_review",
        confidence=0.7,
        summary="Signature unresolved",
        gap="unreadable",
        evidence=[],
        review_reason="Rendered-page inspection is missing for Vakalatnama page 93 (renderer failed).",
    )
    reason = review_reason_for_response(response)
    assert "Vakalatnama page 93" in reason
    assert "renderer failed" not in reason


def test_reasoning_lists_all_inspected_documents_and_never_edits_order():
    defect = SimpleNamespace(
        inspect_parts=["Impugned Order"],
        requirement="A COD application is required.",
        applicable_rule=None,
    )
    response = DefectResponse(
        check_id="delay-row",
        status="defect_found",
        confidence=0.9,
        summary="COD absent",
        observed="No COD is attached.",
        evidence=[],
        elements=[ElementFinding(name="COD application", state="missing")],
    )
    layout = {
        1: {"document_part": "Impugned Order", "local_page": 1},
        2: {"document_part": "Office Report on Limitation", "local_page": 1},
    }
    chunks = [
        {"page": n, "document_part": meta["document_part"], "text": "evidence"}
        for n, meta in layout.items()
    ]
    reasoning = compose_reasoning(defect, response, chunks=chunks, layout=layout)
    assert "Office Report on Limitation" in reasoning
    assert "attach an application for condonation" in reasoning
    assert "in The Impugned Order, then" not in reasoning


def test_split_excerpt_label_is_not_replaced_by_unrelated_layout_page():
    defect = SimpleNamespace(
        inspect_parts=["Application"], requirement="Disclosure", applicable_rule=None
    )
    response = DefectResponse(
        check_id="application-row",
        status="needs_review",
        confidence=0.6,
        summary="Disclosure unresolved",
        review_reason="The application date is unreadable.",
        evidence=[],
    )
    reasoning = compose_reasoning(
        defect,
        response,
        chunks=[
            {"page": 1, "local_page": 3, "document_part": "Application", "text": "date"}
        ],
        layout={1: {"document_part": "Index", "local_page": 1}},
    )
    assert "Application was inspected at page 3" in reasoning
    assert "Index" not in reasoning
