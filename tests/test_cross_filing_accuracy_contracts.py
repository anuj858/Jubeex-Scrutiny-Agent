"""Reusable evidence contracts tested without case names or catalogue ids."""

from types import SimpleNamespace

import pytest

from extraction_review.document_parts import (
    chunks_cover_part,
    reconcile_document_ownership,
)
from extraction_review.scrutiny.schema import (
    DefectResponse,
    ElementFinding,
    EvidenceRef,
    apply_accuracy_policy,
    apply_conclusive_decision_profile_policy,
    apply_evidence_capability_policy,
    missing_parts_in_layout,
)
from extraction_review.scrutiny.source_inventories import record_declaration_proof


def row(**kwargs):
    return SimpleNamespace(
        check_id="independent-catalogue-row",
        defect="Required document missing",
        requirement=kwargs.pop("requirement", "Required document must be filed"),
        inspect_parts=kwargs.pop(
            "inspect_parts", ["Synopsis", "List of Dates & Events"]
        ),
        evaluation_config={},
        decision_profile=kwargs.pop("decision_profile", None),
        **kwargs,
    )


def response(**kwargs):
    return DefectResponse(
        check_id="independent-catalogue-row",
        status="defect_found",
        confidence=0.95,
        summary="The requirement was not met.",
        evidence=[],
        **kwargs,
    )


@pytest.mark.parametrize(
    "label", ["Synopsis / List of Dates & Events", "Synopsis & List of Dates & Events"]
)
def test_combined_labels_cover_both_documents(label):
    assert chunks_cover_part([{"document_part": label}], "Synopsis")
    assert chunks_cover_part([{"document_part": label}], "List of Dates & Events")


def test_real_headings_repair_absence_without_mutating_shared_ownership():
    layout = {
        1: {
            "document_part": "Unidentified",
            "text": "SYNOPSIS\nThe present petition concerns the challenged order.",
        },
        2: {
            "document_part": "Unidentified",
            "text": "LIST OF DATES AND EVENTS\n01.01.2024 Event",
        },
    }
    assert missing_parts_in_layout(row(), layout) == []
    assert layout[1]["document_part"] == "Unidentified"


@pytest.mark.parametrize("part", ["Index", "Annexure P-8"])
def test_index_or_annexed_headings_do_not_prove_current_filing_documents(part):
    layout = {1: {"document_part": part, "text": "SYNOPSIS\nLIST OF DATES AND EVENTS"}}
    assert missing_parts_in_layout(row(), layout) == [
        "Synopsis",
        "List of Dates & Events",
    ]


def declaration_layout(ending="and records of the case in the High Court below."):
    return {
        10: {
            "document_part": "Main Petition",
            "slot_id": "petition",
            "text": "4. DECLARATION IN TERMS OF RULE 5\nThe annexures are true copies of their originals and were part of pleadings",
        },
        11: {
            "document_part": "Main Petition",
            "slot_id": "petition",
            "text": ending + "\n5. GROUNDS\nIndependent grounds follow.",
        },
    }


def test_record_declaration_is_read_across_contiguous_pages():
    layout = declaration_layout()
    decided = apply_conclusive_decision_profile_policy(
        row(
            requirement="A declaration must state annexures are true copies of the record below"
        ),
        response(),
        layout,
        scope_complete=True,
    )
    assert decided.status == "compliant"
    assert {ref.page for ref in decided.evidence} == {10, 11}
    assert all(ref.quote in layout[ref.page]["text"] for ref in decided.evidence)


@pytest.mark.parametrize(
    "ending",
    [
        "not part of records of the High Court below.",
        "except for additional records of the High Court below.",
        "and relevant documents necessary to decide the case.",
    ],
)
def test_partial_or_qualified_declarations_never_become_compliance(ending):
    assert record_declaration_proof(declaration_layout(ending)) == []


def test_declaration_never_joins_different_documents():
    layout = declaration_layout()
    layout[11]["slot_id"] = "different-petition"
    assert record_declaration_proof(layout) == []


def test_exemption_under_wrong_non_annexure_label_still_resolves_copy_requirement():
    layout = reconcile_document_ownership(
        {
            7: {
                "document_part": "Unidentified",
                "text": "APPLICATION FOR EXEMPTION FROM FILING CERTIFIED COPY\nThe applicant seeks permission to file without the certified copy.",
            }
        }
    )
    decided = apply_conclusive_decision_profile_policy(
        row(decision_profile="certified_copy_endorsement"),
        response(),
        layout,
        scope_complete=True,
    )
    assert decided.status == "compliant"


def test_index_exemption_reference_does_not_satisfy_copy_requirement():
    layout = {
        1: {
            "document_part": "Index",
            "text": "APPLICATION FOR EXEMPTION FROM FILING CERTIFIED COPY",
        }
    }
    decided = apply_conclusive_decision_profile_policy(
        row(decision_profile="certified_copy_endorsement"),
        response(),
        layout,
        scope_complete=True,
    )
    assert decided.status == "defect_found"


def test_stay_order_does_not_activate_new_high_court_award_fields():
    decided = apply_accuracy_policy(
        row(decision_profile="high_court_award_particulars"),
        response(),
        {
            1: {
                "document_part": "Impugned Order",
                "text": "The appeal is admitted. Realization of the Tribunal award is stayed subject to deposit.",
            }
        },
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )
    assert decided.status == "needs_review"


def test_genuine_award_failure_is_preserved():
    decided = apply_accuracy_policy(
        row(decision_profile="high_court_award_particulars"),
        response(
            elements=[
                ElementFinding(
                    name="Award particulars",
                    state="missing",
                    detail="The required multiplier is omitted from the petition.",
                )
            ]
        ),
        {
            1: {
                "document_part": "Impugned Order",
                "text": "Compensation is enhanced to Rs. 900000.",
            }
        },
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )
    assert decided.status == "defect_found"


def test_unrequested_alternative_prayers_are_not_automatic_failures():
    decided = apply_accuracy_policy(
        row(decision_profile="appeal_relief_particulars"),
        response(
            elements=[
                ElementFinding(
                    name="Insurer exoneration",
                    state="missing",
                    detail="The prayer does not seek insurer exoneration.",
                )
            ]
        ),
        {
            1: {
                "document_part": "Main Petition",
                "text": "7. MAIN PRAYER\nGrant leave against the conditional stay order.\n8. PRAYER FOR INTERIM RELIEF\nNA",
            }
        },
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )
    assert decided.status == "needs_review"


def test_requested_interest_with_missing_rate_remains_a_genuine_failure():
    decided = apply_accuracy_policy(
        row(decision_profile="appeal_relief_particulars"),
        response(
            elements=[
                ElementFinding(
                    name="Interest rate",
                    state="missing",
                    detail="The prayer requests interest but leaves its rate blank.",
                )
            ]
        ),
        {
            1: {
                "document_part": "Main Petition",
                "text": "7. MAIN PRAYER\nAward interest at ____ percent.\n8. PRAYER FOR INTERIM RELIEF\nNA",
            }
        },
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )
    assert decided.status == "defect_found"


@pytest.mark.parametrize(
    "requirement",
    [
        "Clear/legible copy of annexures must be filed",
        "Clear and legible copies of annexures must be filed",
    ],
)
def test_legibility_uses_page_images_not_corrupted_extracted_words(requirement):
    visual = {
        "status": "ok",
        "targets": [{"page": 8}],
        "pages": [8],
        "failures": [],
        "quality_assessments": [
            {"page": 8, "readable": True, "issue": "", "confidence": 0.97}
        ],
    }
    decided = apply_evidence_capability_policy(
        row(requirement=requirement), response(), visual
    )
    assert decided.status == "compliant"


def test_unreadable_different_page_does_not_validate_cited_legibility_claim():
    visual = {
        "status": "ok",
        "targets": [{"page": 8}, {"page": 9}],
        "pages": [8, 9],
        "failures": [],
        "quality_assessments": [
            {"page": 8, "readable": True, "issue": "", "confidence": 0.97},
            {"page": 9, "readable": False, "issue": "Blurred", "confidence": 0.97},
        ],
    }
    proposed = response()
    proposed.evidence = [EvidenceRef(page=8, quote="The tenancy description")]
    decided = apply_evidence_capability_policy(
        row(requirement="Clear and legible copies must be filed"), proposed, visual
    )
    assert decided.status == "needs_review"


def test_incomplete_visual_coverage_does_not_certify_readability():
    visual = {
        "status": "ok",
        "targets": [{"page": 8}, {"page": 9}],
        "pages": [8],
        "failures": [],
        "quality_assessments": [
            {"page": 8, "readable": True, "issue": "", "confidence": 0.97}
        ],
    }
    proposed = response()
    proposed.status = "compliant"
    decided = apply_evidence_capability_policy(
        row(requirement="Clear and legible copies must be filed"), proposed, visual
    )
    assert decided.status == "needs_review"
