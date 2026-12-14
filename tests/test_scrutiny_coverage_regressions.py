"""Coverage failures observed in the two December 14 dev scrutiny runs."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from extraction_review.scrutiny.prompts import compose_reasoning
from extraction_review.scrutiny.rules import get_catalogue
from extraction_review.scrutiny.schema import (
    Coverage,
    DefectResponse,
    ElementFinding,
    EvidenceRef,
    LlmUsage,
    review_reason_for_response,
)
from extraction_review.scrutiny_workflow import (
    _complete_batch_outcomes_conflict,
    _visual_evidence_complete,
    _visual_index_for_defect,
)
from extraction_review.visual.defect_scope import (
    plan_defect_images,
    visual_targets_for_plans,
    with_slot_files,
)


def test_more_than_four_visual_pages_are_submitted_and_not_sampled():
    defect = (
        get_catalogue()
        .defect("D-81")
        .model_copy(
            update={
                "requirement": "Every annexure page must be readable.",
                "inspect_parts": ["Annexures"],
            }
        )
    )
    layout = {
        n: {
            "slot_id": "p1",
            "local_page": n,
            "document_part": "Annexure P-1",
            "markdown": f"Annexure page {n}",
        }
        for n in range(1, 10)
    }
    plans = with_slot_files(
        plan_defect_images([defect], layout),
        {"documents": [{"slot_id": "p1", "file_id": "uploaded-pdf"}]},
    )
    assert len(plans[0].pages) == 4
    assert len(plans[0].leftover_pages) == 5
    targets = visual_targets_for_plans(plans)
    assert [target.page for target in targets] == list(range(1, 10))
    assert all(target.file_id == "uploaded-pdf" for target in targets)
    assert all(target.markdown == f"Annexure page {target.page}" for target in targets)


def test_check_coverage_uses_own_targets_and_failures():
    defect = get_catalogue().defect("D-171")
    index = {
        "status": "ok",
        "incomplete_check_ids": ["D-171"],
        "check_target_pages": {"D-171": [10, 11, 104]},
        "targets": [
            {"page": n, "document_types": ["Main Petition"]} for n in [10, 11, 77, 104]
        ],
        "pages": [10, 11, 104],
        "marks": [],
        "field_assessments": [],
        "quality_assessments": [
            {"page": 104, "readable": True},
            {"page": 77, "readable": False},
        ],
        "failures": [{"page": 77, "reason": "render_failed"}],
    }
    scoped = _visual_index_for_defect(defect, index)
    assert _visual_evidence_complete("D-171", scoped)
    assert scoped["quality_assessments"] == [{"page": 104, "readable": True}]
    index["failures"].append({"page": 104, "reason": "render_failed"})
    assert not _visual_evidence_complete(
        "D-171", _visual_index_for_defect(defect, index)
    )


def test_missing_detector_target_cannot_become_complete():
    defect = get_catalogue().defect("D-171")
    scoped = _visual_index_for_defect(
        defect,
        {
            "status": "ok",
            "check_target_pages": {"D-171": [104, 105]},
            "targets": [{"page": 104, "document_types": ["Main Petition"]}],
            "pages": [104],
            "failures": [],
        },
    )
    assert not _visual_evidence_complete("D-171", scoped)


@pytest.mark.parametrize("status", ["needs_review", "defect_found"])
def test_unresolved_batches_need_combined_operand_adjudication(status):
    responses = [
        DefectResponse(
            check_id="comparison",
            status=status,
            confidence=0.8,
            summary="The other document is in another batch.",
            evidence=[],
        )
        for _ in range(2)
    ]
    assert _complete_batch_outcomes_conflict(responses)


def test_public_reasoning_is_bounded_and_does_not_claim_full_inspection():
    defect = SimpleNamespace(
        inspect_parts=["Annexures"], requirement="Readable pages", applicable_rule=None
    )
    response = DefectResponse(
        check_id="readability",
        status="needs_review",
        confidence=0.8,
        summary="Unreadable page",
        observed="Annexure P-2 has an obscured passage.",
        review_reason="The passage on Annexure P-2 page 4 is unreadable.",
        evidence=[],
    )
    layout = {
        n: {"document_part": f"Annexure P-{n}", "local_page": 1} for n in range(1, 40)
    }
    chunks = [
        {"page": n, "document_part": row["document_part"]} for n, row in layout.items()
    ]
    reasoning = compose_reasoning(
        defect,
        response,
        chunks=chunks,
        layout=layout,
        coverage=Coverage(scope_complete=False, prompt_truncated=True),
    )
    assert len(reasoning) < 900
    assert "inspected in full" not in reasoning
    assert "Annexure P-39" not in reasoning
    assert "page 4 is unreadable" in reasoning
    assert "Next step:" not in reasoning


@pytest.mark.asyncio
async def test_identical_complete_document_is_batched_when_initial_prompt_truncates(
    monkeypatch,
):
    import extraction_review.scrutiny_workflow as workflow

    catalogue = get_catalogue()
    defect = catalogue.defect("D-98").model_copy(
        update={
            "defect": "The required information is omitted",
            "requirement": "The Application must state the required information.",
            "ai_note": None,
            "inspect_parts": ["Application"],
            "context_parts": [],
            "evaluation_config": {},
            "decision_profile": None,
        }
    )
    labels = []

    async def call(**kwargs):
        labels.append(kwargs["request_label"])
        return DefectResponse(
            check_id=defect.check_id,
            status="compliant",
            confidence=0.95,
            summary="The required information is stated.",
            observed="The required information is present.",
            elements=[ElementFinding(name="required information", state="present")],
            evidence=[],
        ), LlmUsage(calls=1)

    monkeypatch.setattr(workflow, "call_structured", call)
    monkeypatch.setattr(
        workflow, "serve_context_followup", AsyncMock(return_value=None)
    )
    layout = {
        n: {
            "document_part": "Application",
            "local_page": n,
            "markdown": f"required information {n} " + "x" * 40_000,
        }
        for n in [1, 2]
    }
    finding = await workflow._run_defect(
        defect,
        catalogue=catalogue,
        record={},
        chunks=[],
        filing_type="SLP_CIVIL",
        layout=layout,
        model="test-model",
    )
    assert len(labels) == 3
    assert sum("complete-evidence-retry" in label for label in labels) == 2
    assert finding.coverage.scope_complete
    assert not finding.coverage.prompt_truncated
    assert finding.status == "compliant"
    assert finding.coverage.pages_retrieved == [1, 2]
    assert finding.coverage.text_pages_evaluated == [1, 2]


def test_generic_model_review_names_the_actual_unresolved_field():
    response = DefectResponse(
        check_id="signed-proforma",
        status="needs_review",
        confidence=0.8,
        summary="Verification incomplete",
        evidence=[],
        review_reason="The fact needed to decide this check could not be verified on the reviewed pages.",
        elements=[
            ElementFinding(
                name="AOR signature on Listing Proforma",
                state="not_visible",
                detail="The signature block on page 2 is obscured.",
            )
        ],
    )
    reason = review_reason_for_response(response)
    assert "AOR signature on Listing Proforma" in reason
    assert "page 2 is obscured" in reason
    assert "fact needed" not in reason


def test_comparison_reasoning_does_not_cut_off_the_compared_name():
    defect = SimpleNamespace(
        inspect_parts=["Main Petition"],
        requirement="The party names must match.",
        applicable_rule=None,
        evaluation_config={
            "comparison": {
                "operands": [
                    {
                        "id": "petitioner",
                        "field": "party_name",
                        "source_document": "Main Petition",
                    }
                ]
            }
        },
    )
    quote = "Court heading " * 20 + "Col. Pawan Kumar Gopinath Sharma"
    response = DefectResponse(
        check_id="names",
        status="defect_found",
        confidence=0.9,
        summary="The names differ.",
        evidence=[EvidenceRef(quote=quote, operand_id="petitioner")],
    )
    assert "Col. Pawan Kumar Gopinath Sharma”" in compose_reasoning(defect, response)
