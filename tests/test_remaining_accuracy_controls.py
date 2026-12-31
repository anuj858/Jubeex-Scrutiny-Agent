"""Regression controls for false Open findings; no production text or verdicts."""

from types import SimpleNamespace

import pytest

from extraction_review.scrutiny.form_assertions import asserted_represented_sides
from extraction_review.scrutiny.reading_contracts import reading_contracts
from extraction_review.scrutiny.reasoning_quality import reasoning_repair_reasons
from extraction_review.scrutiny.schema import (
    DefectResponse,
    ElementFinding,
    EvidenceRef,
    apply_accuracy_policy,
    apply_conclusive_decision_profile_policy,
    apply_configured_applicability_policy,
    apply_element_status_contract_policy,
    apply_internal_contradiction_policy,
    apply_manifest_annexure_inventory_policy,
    apply_publication_decision_policy,
)

MEMO_REQUIREMENT = (
    "The Memo of Appearance must specify whether the Advocate is appearing for the "
    "Petitioner(s), Appellant(s), Respondent(s), or Intervenor(s)."
)


def rule(requirement=MEMO_REQUIREMENT, profile="memo_side_representation"):
    return SimpleNamespace(
        check_id="synthetic",
        defect="Memo does not correctly specify the represented side",
        requirement=requirement,
        decision_profile=profile,
        evaluation_config={},
    )


def conflict(*quotes):
    return DefectResponse(
        check_id="synthetic",
        status="needs_review",
        confidence=0.9,
        summary="The entries appear inconsistent.",
        observed="The quoted entries appear to contradict each other.",
        gap="conflict",
        evidence=[EvidenceRef(page=n, quote=q) for n, q in enumerate(quotes, 1)],
    )


@pytest.mark.parametrize(
    "text",
    [
        "on behalf of the Petitioner/Respondent",
        "on behalf of the Petitioner(s)/Appellant(s)/Respondent(s)",
        "on behalf of the Petitioner[s]/Appellant[s]/Respondent[s]",
        "Advocate for the Petitioner or Respondent",
        "Advocate for the Petitioner(s) / Respondent(s)",
        "First Person PETITIONER versus Other Person RESPONDENT",
    ],
)
def test_printed_role_choices_are_not_completed_assertions(text):
    assert asserted_represented_sides(text) == set()
    result = apply_internal_contradiction_policy(
        rule(), conflict(text, "Advocate for the Appellant")
    )
    assert result.status == "needs_review"


def test_actual_incompatible_designations_remain_a_defect():
    result = apply_internal_contradiction_policy(
        rule(),
        conflict("Advocate for the Appellant", "on behalf of the Respondent"),
    )
    assert result.status == "defect_found"


@pytest.mark.parametrize("separator", [".", ")"])
@pytest.mark.parametrize(
    ("document", "within"),
    [("Special Leave Petition", "time"), ("Appeal", "limitation")],
)
def test_printed_office_report_branches_cannot_be_promoted_to_a_conflict(
    separator, document, within
):
    d = rule(
        "Complete Office Report of Limitation must be filed", "office_report_delay"
    )
    result = apply_internal_contradiction_policy(
        d,
        conflict(
            f"1{separator} The {document} is/are within {within}.",
            f"2{separator} The {document} is barred by time and delay is ___ days.",
        ),
    )
    assert result.status == "needs_review"


def test_ordinary_grounded_field_conflicts_are_still_detected():
    d = rule("The court in the Main Petition must match the Impugned Order.", None)
    d.defect = "Incorrect court particulars"
    result = apply_internal_contradiction_policy(
        d, conflict("High Court of First State", "High Court of Second State")
    )
    assert result.status == "defect_found"


def memo_layout():
    return {
        1: {
            "document_part": "Vakalatnama, Memo of Appearance",
            "text": "Counsel Name\nAdvocate for the Appellant",
        },
        2: {
            "document_part": "Vakalatnama, Memo of Appearance",
            "text": "Please enter my appearance on behalf of the Petitioner(s)/Respondent(s)",
        },
    }


def test_combined_memo_positive_designation_is_conclusive_with_its_own_source():
    result = apply_conclusive_decision_profile_policy(
        rule(),
        conflict("Printed Petitioner/Respondent options"),
        memo_layout(),
        scope_complete=True,
    )
    assert result.status == "compliant" and result._conclusive_profile
    assert result.evidence[0].page == 1
    assert result.evidence[0].quote == memo_layout()[1]["text"]


def test_combined_instrument_can_establish_the_side_through_actual_appointment():
    layout = memo_layout()
    layout[1]["text"] = (
        "I, First Person, the above-named Appellant and authorised holder for the "
        "other Appellants, do hereby appoint Counsel Name, Advocate of the Supreme "
        "Court, to act, appear and plead for me in this case."
    )
    result = apply_conclusive_decision_profile_policy(
        rule(), conflict(), layout, scope_complete=True
    )
    assert result.status == "compliant"
    assert result.evidence[0].page == 1


@pytest.mark.parametrize(
    "text",
    [
        "The above-named Petitioner/Respondent hereby appoint Counsel Name, Advocate.",
        "The above-named Appellant does not appoint Counsel Name, Advocate.",
        "The above-named Appellant formerly appointed Counsel Name, Advocate.",
    ],
)
def test_unselected_or_negative_appointment_is_not_positive_side_proof(text):
    assert asserted_represented_sides(text) == set()


@pytest.mark.parametrize(
    "change", ["conflict", "other_document", "incomplete", "extra_requirement"]
)
def test_memo_shortcut_does_not_waive_conflicts_scope_or_added_obligations(change):
    d = rule()
    layout = memo_layout()
    if change == "conflict":
        layout[2]["text"] = "Advocate for the Respondent"
    elif change == "other_document":
        layout[1]["document_part"] = "AOR's Certificate"
    elif change == "extra_requirement":
        d.requirement += " The execution date must also be stated."
    result = apply_conclusive_decision_profile_policy(
        d, conflict(), layout, scope_complete=change != "incomplete"
    )
    assert result.status == "needs_review" and not result._conclusive_profile


def test_late_memo_policy_does_not_erase_an_independent_execution_failure():
    response = conflict()
    response.status = "defect_found"
    response.elements = [
        ElementFinding(
            name="Execution date",
            state="missing",
            detail="The date field is visibly blank.",
        )
    ]
    result = apply_accuracy_policy(
        rule(),
        response,
        memo_layout(),
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )
    assert result.status == "defect_found"


@pytest.mark.parametrize(
    ("requirement", "profile", "expected"),
    [
        (
            "Complete Office Report of Limitation must be filed",
            "office_report_delay",
            "fresh filing",
        ),
        (
            "Columns Nos. 6 and 7 of the Listing Proforma must be duly filled in.",
            None,
            "subfield",
        ),
        (MEMO_REQUIREMENT, "memo_side_representation", "closing"),
        ("The date of drafting must precede the filing date.", None, "unlabelled"),
        ("A vernacular document requires a translation.", None, "substantive body"),
        (
            "A certified copy of the impugned order or exemption must be filed.",
            "certified_copy_endorsement",
            "QR code",
        ),
        (
            "The certificate must address additional facts and documents.",
            None,
            "clause by clause",
        ),
        (
            "Where a party has died a substitution application must be filed.",
            None,
            "trigger",
        ),
        (
            "An impleadment or intervention application requires a Memo of Parties.",
            None,
            "LR substitution",
        ),
        ("Each application must contain a prayer.", None, "continuations"),
    ],
)
def test_failed_or_reviewed_checks_receive_their_source_specific_second_reading(
    requirement, profile, expected
):
    d = rule(requirement, profile)
    contracts = reading_contracts(d)
    assert expected in " ".join(contracts)
    for status in ("defect_found", "needs_review"):
        response = conflict()
        response.status = status
        assert set(contracts).issubset(reasoning_repair_reasons(response, d))


def test_an_unestablished_order_date_is_uncertainty_not_proven_late_filing():
    response = conflict("Order dated 3 February 2026")
    response.status = "defect_found"
    response.elements = [
        ElementFinding(
            name="Order date",
            state="incomplete",
            detail="The cited dates have not been independently established from the orders.",
        )
    ]
    result = apply_element_status_contract_policy(response, scope_complete=True)
    assert result.status == "needs_review"
    assert result.elements[0].state == "not_visible"


def test_counsel_description_reading_does_not_require_a_physical_signature():
    d = rule(
        "Main Petition and each application must state the description of Counsel at the foot.",
        None,
    )
    contract = " ".join(reading_contracts(d))
    assert "every current Application" in contract
    assert "separate from physical signature verification" in contract
    assert "erases a readable one" in contract


def test_unresolved_alternative_copies_cannot_publish_a_confirmed_defect():
    response = conflict()
    response.status = "defect_found"
    response.gap = None
    response.conclusion = (
        "The affected pages and corresponding certified copies require verification."
    )
    response.elements = [
        ElementFinding(
            name="Legibility",
            state="incomplete",
            detail="Some original text is clipped.",
        )
    ]
    assert apply_publication_decision_policy(response).status == "needs_review"


def test_signature_reading_does_not_invent_an_original_paper_certificate():
    d = rule(
        "The petition and applications in the original set must bear signatures.", None
    )
    contract = " ".join(reading_contracts(d))
    assert "each application's prescribed execution block" in contract
    assert "unless the pinned rule requires one" in contract
    assert "multiple sets or a copy-only packet" in contract
    assert "does not impose a new signature obligation" in contract


@pytest.mark.parametrize("status", ["compliant", "defect_found", "needs_review"])
def test_target_presence_cannot_overwrite_its_substantive_content_evaluation(status):
    d = rule("The Appendix must reproduce each relied-on provision in English.", None)
    d.evaluation_config = {
        "modes": ["conditional"],
        "conditional": {
            "target_documents": ["Appendix"],
            "on_target_present": "needs_review",
        },
    }
    response = conflict("Appendix: Section 10")
    response.status = status
    response.summary = "Source-based content assessment"
    response.elements = [
        ElementFinding(
            name="Section 12",
            state="missing",
            detail="Section 12 is absent from the complete Appendix.",
        )
    ]
    result = apply_configured_applicability_policy(
        d, response, {1: {"document_part": "Appendix", "text": "Section 10"}}
    )
    assert result.status == status
    assert result.summary == "Source-based content assessment"
    assert (
        result.elements[0].detail == "Section 12 is absent from the complete Appendix."
    )


@pytest.mark.parametrize(
    "complete,main,filing,expected",
    [
        (True, False, "MISCELLANEOUS_APPLICATION", "not_applicable"),
        (False, False, "MISCELLANEOUS_APPLICATION", "needs_review"),
        (True, True, "MISCELLANEOUS_APPLICATION", "needs_review"),
        (True, False, "SLP_CIVIL", "needs_review"),
    ],
)
def test_main_petition_annexure_rule_does_not_transfer_to_standalone_application(
    complete, main, filing, expected
):
    d = rule(
        "Each Annexure referred to in the Main Petition must be a true copy of the document it reproduces.",
        None,
    )
    layout = {
        1: {
            "document_part": "Application 1",
            "text": "Current miscellaneous application",
        }
    }
    if main:
        layout[2] = {"document_part": "Main Petition", "text": "Main Petition"}
    result = apply_conclusive_decision_profile_policy(
        d, conflict(), layout, scope_complete=complete, filing_type=filing
    )
    assert result.status == expected


def inventory_layout():
    return {
        1: {
            "document_part": "Index",
            "text": "| Annexure A-1 order | 1-2 |\n| Annexure A-2 later order | 3-4 |",
        },
        2: {"document_part": "Annexure A-2", "text": "ANNEXURE A-2\nLater order"},
    }


@pytest.mark.parametrize("complete", [True, False])
def test_missing_attachment_proof_depends_on_manifest_not_model_prompt_length(complete):
    d = rule("The Annexures listed in the Index must match the filed documents.", None)
    result = apply_manifest_annexure_inventory_policy(
        d, conflict(), inventory_layout(), manifest_complete=complete
    )
    assert result.status == ("defect_found" if complete else "needs_review")
    if complete:
        assert result._conclusive_profile and result.evidence[0].page == 1
        assert "A-1" in result.summary


def test_unknown_document_ownership_prevents_a_manifest_absence_shortcut():
    d = rule("The Annexures listed in the Index must match the filed documents.", None)
    pages = inventory_layout()
    pages[3] = {"document_part": "Unidentified", "text": "Unrouted source page"}
    result = apply_manifest_annexure_inventory_policy(
        d, conflict(), pages, manifest_complete=True
    )
    assert result.status == "needs_review" and not result._conclusive_profile


def test_missing_annexure_does_not_waive_a_separate_proven_order_failure():
    d = rule(
        "Each Annexure must be filed in chronological order matching the Index.", None
    )
    pages = inventory_layout()
    pages[3] = {"document_part": "Annexure A-3", "text": "ANNEXURE A-3\nEarlier order"}
    response = conflict()
    response.status = "defect_found"
    response.summary = "The two actual orders are out of sequence."
    result = apply_manifest_annexure_inventory_policy(
        d, response, pages, manifest_complete=True
    )
    assert result.status == "defect_found" and not result._conclusive_profile
    assert result.summary == response.summary


def test_unrelated_rules_do_not_receive_a_guessed_form_contract():
    assert reading_contracts(rule("The Index must be filed.", None)) == []


def test_permission_check_enumerates_added_rows_before_accepting_first_party_match():
    contract = " ".join(
        reading_contracts(
            rule(
                "Where the petitioner was not a party in the court below, permission to file is required.",
                None,
            )
        )
    )
    assert "every named candidate petitioner" in contract
    assert "not an exhaustive party list" in contract
    assert "do not silently omit the row" in contract


def test_a_date_source_below_the_prayer_is_not_a_prayer_completeness_rule():
    assert (
        reading_contracts(
            rule(
                "The Vakalatnama execution date must precede the date of drafting "
                "shown below the prayer in the Main Petition.",
                None,
            )
        )
        == []
    )
