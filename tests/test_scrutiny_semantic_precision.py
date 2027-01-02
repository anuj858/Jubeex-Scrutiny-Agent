"""Semantic false-positive regressions; no live model or server is required."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from extraction_review.scrutiny.comparison_values import compare_values, value_is_quoted
from extraction_review.scrutiny.reasoning_quality import (
    no_prior_petition_proof,
    reasoning_repair_reasons,
)
from extraction_review.scrutiny.rules import get_catalogue
from extraction_review.scrutiny.schema import (
    DefectResponse,
    ElementFinding,
    EvidenceRef,
    LlmUsage,
    apply_comparison_operand_policy,
    apply_conclusive_decision_profile_policy,
    apply_evidence_pages,
)


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ("Col. Pawan Kumar Gopinath Sharma", "COL. PAWANKUMAR GOPINATH SHARMA", True),
        ("Anne-Marie Smith", "Anne Marie Smith", True),
        ("Pawan Kumar Sharma", "Pawan Kumar Verma", False),
        ("P. K. Sharma", "Pawan Kumar Sharma", False),
        ("Kumar Pawan Sharma", "Pawan Kumar Sharma", False),
    ],
)
def test_party_names_normalise_typography_without_fuzzy_identity(left, right, expected):
    assert compare_values([left, right], "party_name", "equals") is expected


def test_literal_values_must_be_grounded_not_substrings_of_other_numbers():
    assert value_is_quoted("30", "Executed on 30 December 2026")
    assert not value_is_quoted("30", "Number 130")
    assert not value_is_quoted("Pawan", "Pawankumar")
    assert compare_values(["03.08.2026", "3 August 2026"], "legal_date", "equals")
    assert compare_values(["30/12/2026", "29/12/2026"], "legal_date", "same_or_after")
    assert compare_values(["unclear", "3 August 2026"], "legal_date", "equals") is None


def test_explicit_party_name_operands_override_spurious_model_mismatch():
    operands = [
        {
            "id": "petition_name",
            "field": "party_name",
            "source_document": "Main Petition",
        },
        {"id": "affidavit_name", "field": "party_name", "source_document": "Affidavit"},
    ]
    defect = SimpleNamespace(
        evaluation_config={
            "comparison": {
                "operands": operands,
                "normalization": "party_name",
                "operator": "equals",
            }
        }
    )
    response = DefectResponse(
        check_id="configured-name-row",
        status="defect_found",
        confidence=0.9,
        summary="Names differ",
        comparison_result="failed",
        evidence=[
            EvidenceRef(
                page=1,
                quote="Col. Pawan Kumar Sharma",
                value="Col. Pawan Kumar Sharma",
                operand_id="petition_name",
            ),
            EvidenceRef(
                page=2,
                quote="COL. PAWANKUMAR SHARMA",
                value="COL. PAWANKUMAR SHARMA",
                operand_id="affidavit_name",
            ),
        ],
    )
    layout = {1: {"document_part": "Main Petition", "text": "Col. Pawan Kumar Sharma"}, 2: {"document_part": "Affidavit", "text": "COL. PAWANKUMAR SHARMA"}}
    decided = apply_comparison_operand_policy(defect, response, layout)
    assert decided.status == "compliant"
    assert decided.comparison_result == "passed"
    assert "differ" not in decided.summary


def test_grounding_keeps_the_value_for_deterministic_comparison():
    response = DefectResponse(
        check_id="name",
        status="compliant",
        confidence=0.9,
        summary="Matches",
        evidence=[
            EvidenceRef(
                chunk_id="c1",
                quote="Party: Pawan Kumar",
                value="Pawan Kumar",
                operand_id="party",
            )
        ],
    )
    result = apply_evidence_pages(
        response,
        [
            {
                "page": 12,
                "chunk_kind": "page",
                "text": "Party: Pawan Kumar",
                "excerpt_id": "c1",
            }
        ],
    )
    assert result.evidence[0].value == "Pawan Kumar"
    assert result.evidence[0].page == 12


_REQUIREMENT = "Paragraph 3 must contain a declaration that the filer has filed no other petition seeking leave to appeal."
_HEADING = "3. DECLARATION IN TERMS OF RULE 3(2)\n"
_EQUIVALENT = "That the Petitioner has not filed any Petition before this Hon’ble Court against the impugned final Judgment and Order."


@pytest.mark.parametrize(
    "clause",
    [
        "The petitioner has not filed any review petition before the High Court.",
        "The petitioner will not file any petition before this Court against the impugned order.",
        "The petitioner has filed a petition before this Court against the impugned order.",
        _EQUIVALENT + " However, an earlier petition is pending.",
        "The annexures are true copies of the record below.",
    ],
)
def test_declaration_policy_rejects_narrow_future_positive_and_conflicting_statements(
    clause,
):
    assert (
        no_prior_petition_proof(
            SimpleNamespace(requirement=_REQUIREMENT),
            {
                83: {"document_part": "Main Petition", "markdown": _HEADING + clause},
            },
        )
        is None
    )


def test_equivalent_declaration_is_conclusive_without_changing_rule_5_or_other_documents():
    defect = SimpleNamespace(requirement=_REQUIREMENT, decision_profile=None)
    response = DefectResponse(
        check_id="declaration",
        status="defect_found",
        confidence=0.9,
        summary="The literal words are absent",
        evidence=[],
    )
    layout = {
        83: {"document_part": "Main Petition", "markdown": _HEADING + _EQUIVALENT}
    }
    assert (
        apply_conclusive_decision_profile_policy(
            defect, response, layout, scope_complete=True
        ).status
        == "compliant"
    )
    assert response.evidence[0].page == 83
    assert (
        no_prior_petition_proof(
            defect,
            {83: {"document_part": "Annexures", "markdown": _HEADING + _EQUIVALENT}},
        )
        is None
    )
    assert (
        no_prior_petition_proof(
            defect,
            {
                83: {
                    "document_part": "Main Petition",
                    "markdown": "DECLARATION IN TERMS OF RULE 5\n" + _EQUIVALENT,
                }
            },
        )
        is None
    )


def test_typographic_name_only_failure_requests_full_identity_recheck():
    response = DefectResponse(
        check_id="identity",
        status="defect_found",
        confidence=0.9,
        summary="Names differ",
        evidence=[
            EvidenceRef(page=1, quote="Pawan Kumar"),
            EvidenceRef(page=2, quote="Pawankumar"),
        ],
        elements=[
            ElementFinding(
                name="Cause title",
                state="incomplete",
                detail="The petition says “Pawan Kumar” while the affidavit says “Pawankumar”.",
            )
        ],
    )
    reasons = reasoning_repair_reasons(
        response, SimpleNamespace(requirement="Matter identity must correspond")
    )
    assert any("equivalent" in reason for reason in reasons)


def test_identified_party_is_not_mistaken_for_generic_cited_entry():
    response = DefectResponse(
        check_id="address",
        status="defect_found",
        confidence=0.9,
        summary="Applicant A's PIN code is absent.",
        observed="Applicant A's address is incomplete.",
        elements=[
            ElementFinding(
                name="PIN code",
                state="missing",
                detail="The cited entry for Applicant A lacks a PIN code.",
            )
        ],
        evidence=[],
    )
    assert (
        reasoning_repair_reasons(
            response,
            SimpleNamespace(requirement="Each address needs its required particulars"),
        )
        == []
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("repair_specific", [True, False])
async def test_vague_finding_gets_one_evidence_recheck(monkeypatch, repair_specific):
    import extraction_review.scrutiny_workflow as workflow

    catalogue = get_catalogue()
    defect = catalogue.defect("D-63").model_copy(
        update={
            "decision_profile": None,
            "evaluation_config": {},
            "inspect_parts": ["Main Petition"],
            "ai_note": None,
            "requirement_ai": "Every applicant's residential address must include a PIN code.",
        }
    )
    vague = DefectResponse(
        check_id=defect.check_id,
        status="defect_found",
        confidence=0.9,
        summary="Address incomplete",
        observed="The cited entry lacks the address.",
        evidence=[EvidenceRef(page=1, quote="Applicant A, resident at City")],
        elements=[
            ElementFinding(
                name="Address",
                state="incomplete",
                detail="The cited entry has no complete address.",
            )
        ],
    )
    specific = DefectResponse(
        check_id=defect.check_id,
        status="defect_found",
        confidence=0.9,
        summary="Applicant A's address lacks the required PIN code.",
        observed="Applicant A is listed as resident at City without a PIN code.",
        evidence=[EvidenceRef(page=1, quote="Applicant A, resident at City")],
        elements=[
            ElementFinding(
                name="PIN code",
                state="missing",
                detail="Applicant A's entry contains no PIN code.",
            )
        ],
    )
    labels = []

    async def call(**kwargs):
        labels.append(kwargs["request_label"])
        return (
            specific if repair_specific and "reasoning-recheck" in labels[-1] else vague
        ).model_copy(deep=True), LlmUsage(calls=1)

    monkeypatch.setattr(workflow, "call_structured", call)
    monkeypatch.setattr(
        workflow, "serve_context_followup", AsyncMock(return_value=None)
    )
    result = await workflow._run_defect(
        defect,
        catalogue=catalogue,
        record={},
        chunks=[],
        filing_type="SLP_CIVIL",
        model="test",
        layout={
            1: {
                "document_part": "Main Petition",
                "text": "Applicant A, resident at City",
            }
        },
    )
    assert len(labels) == 2
    assert labels[-1].endswith(":reasoning-recheck")
    if repair_specific:
        assert "Applicant A" in result.reasoning
        assert "cited entry" not in result.reasoning
        assert result.status == "defect_found"
    else:
        assert result.status == "needs_review"
        assert "was not identified" in result.reasoning


def test_conditional_mode_does_not_disable_required_signature_images():
    from extraction_review.scrutiny_workflow import _defect_requires_visual_evidence
    from extraction_review.visual.defect_scope import defect_needs_ink

    defect = get_catalogue().defect("D-73")
    assert defect.evaluation_config["modes"] == ["conditional"]
    assert _defect_requires_visual_evidence(defect)
    assert defect_needs_ink(defect)


@pytest.mark.asyncio
async def test_quality_recheck_includes_the_address_continuation(monkeypatch):
    import extraction_review.scrutiny_workflow as workflow

    catalogue = get_catalogue()
    defect = catalogue.defect("D-63").model_copy(
        update={
            "decision_profile": None,
            "evaluation_config": {},
            "ai_note": None,
            "inspect_parts": ["Main Petition"],
        }
    )
    prompts = []

    async def call(**kwargs):
        prompts.append(kwargs["user_prompt"])
        repaired = "reasoning-recheck" in kwargs["request_label"]
        return DefectResponse(
            check_id=defect.check_id,
            status="compliant" if repaired else "defect_found",
            confidence=0.95,
            summary="Party A's address continues on the next page."
            if repaired
            else "Address missing",
            observed="Party A's address is complete on the following page."
            if repaired
            else "The cited entry gives a name and no address.",
            elements=[
                ElementFinding(
                    name="Party A's address",
                    state="present" if repaired else "missing",
                    detail="The address continues on page 2."
                    if repaired
                    else "The cited entry has no address.",
                )
            ],
            evidence=[
                EvidenceRef(
                    page=2 if repaired else 1,
                    quote="12 Example Road, New Delhi, Delhi, PIN 110001"
                    if repaired
                    else "Party A",
                )
            ],
        ), LlmUsage(calls=1)

    monkeypatch.setattr(workflow, "call_structured", call)
    monkeypatch.setattr(
        workflow, "serve_context_followup", AsyncMock(return_value=None)
    )
    result = await workflow._run_defect(
        defect,
        catalogue=catalogue,
        record={},
        chunks=[],
        filing_type="SLP_CIVIL",
        model="test",
        layout={
            1: {"document_part": "Main Petition", "text": "Party A", "local_page": 1},
            2: {
                "document_part": "Main Petition",
                "text": "12 Example Road, New Delhi, Delhi, PIN 110001",
                "local_page": 2,
            },
        },
    )
    assert len(prompts) == 2
    assert "PIN 110001" in prompts[-1]
    assert result.status == "compliant"
