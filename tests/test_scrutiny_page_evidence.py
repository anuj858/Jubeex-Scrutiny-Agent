"""Regression coverage for filing-index headings and non-sampled pagination."""

from unittest.mock import AsyncMock

import pytest

from extraction_review.scrutiny.page_evidence import (
    apply_page_evidence_policy,
    filing_index_pages,
)
from extraction_review.scrutiny.prompts import _format_visual_observations
from extraction_review.scrutiny.rules import get_catalogue
from extraction_review.scrutiny.schema import (
    DefectResponse,
    ElementFinding,
    EvidenceRef,
    LlmUsage,
    apply_accuracy_policy,
    apply_element_status_contract_policy,
)
from extraction_review.scrutiny_workflow import (
    _prepare_defect_evaluation,
    _PreparedDefectEvaluation,
)
from extraction_review.visual.detect import parse_vision_quality
from extraction_review.visual.prompt import VISION_SYSTEM_PROMPT
from extraction_review.visual.schema import VisualPageTarget
from extraction_review.visual.store import coerce_visual_index

FILING_INDEX = """IN THE SUPREME COURT OF INDIA
Aditya Birla Finance Ltd. …Petitioner
Versus Shashikant Gangar & Ors. …Respondents
# INDEX
S.NO. PARTICULARS COPIES COURT FEES
1. Synopsis and List of dates 1
2. SLP with Affidavit 1
3. Annexures P-1 to P-39 1
ALL COPIES ARE CORRECT NEW DELHI FILED ON: 02.11.2024
FILED BY
SALVADOR SANTOSH REBELLO ADVOCATE FOR THE PETITIONER
"""


def proposed_response(code):
    return DefectResponse(
        check_id=code,
        status="defect_found",
        confidence=0.91,
        summary="The required item is not established.",
        observed="The evidence does not establish every required element.",
        conclusion="The requirement is not met.",
        evidence=[],
        elements=[
            ElementFinding(
                name="Requirement", state="missing", detail="Not established."
            )
        ],
    )


def filing_layout(label="Filing Memo", text=FILING_INDEX):
    return {
        77: {
            "document_part": "Main Petition",
            "markdown": "Aditya Birla Finance Ltd. Versus Shashikant Gangar",
        },
        648: {
            "document_part": label,
            "markdown": text,
            "local_page": 1,
            "slot_id": "filing_memo",
        },
    }


@pytest.mark.parametrize("label", ["Filing Memo", "Index", "Application 1"])
def test_actual_filing_index_is_recognized_without_exact_heading(label):
    defect = get_catalogue().defect("D-326")
    layout = filing_layout(label)
    assert filing_index_pages(defect, layout) == [648]
    prepared = _prepare_defect_evaluation(
        defect,
        catalogue=get_catalogue(),
        record={},
        chunks=[],
        filing_type="SLP_CIVIL",
        layout=layout,
        model="test-model",
    )
    assert isinstance(prepared, _PreparedDefectEvaluation)
    assert prepared.coverage.document_found
    assert [chunk["page"] for chunk in prepared.chunks] == [648]
    result = apply_page_evidence_policy(
        defect, proposed_response("D-326"), layout, prepared.chunks, None
    )
    assert result.status == "compliant"
    assert result.evidence[0].page == 648
    assert all(e.state == "present" for e in result.elements)
    assert layout[648]["document_part"] == label


@pytest.mark.parametrize(
    "text",
    [
        FILING_INDEX.replace("FILED BY", "REFERENCED BY"),
        FILING_INDEX.replace("Aditya Birla Finance Ltd.", "Another Company Ltd."),
        FILING_INDEX.replace("# INDEX", "# APPENDIX"),
        "# MASTER INDEX\nS.No. Particulars of Documents Page No.\n1. Filing Memo 603\n2. Vakalatnama 604",
        "# INDEX\nA reference to a filing index is made in paragraph 7.",
    ],
)
def test_master_index_or_reference_or_different_matter_does_not_prove_filing_index(
    text,
):
    defect = get_catalogue().defect("D-326")
    layout = filing_layout(text=text)
    assert filing_index_pages(defect, layout) == []
    result = proposed_response("D-326")
    assert (
        apply_page_evidence_policy(defect, result, layout, [], None).status
        == "defect_found"
    )


def pagination_case(count=13):
    layout, quality, chunks = {}, [], []
    for number in range(108, 108 + count):
        folio = str(number - 41)
        layout[number] = {
            "document_part": "Annexure P-1",
            "markdown": f"{folio}\n# ANNEXURE P-1",
            "local_page": number - 107,
        }
        chunks.append(
            {
                "page": number,
                "excerpt_id": f"c{number}",
                "text": layout[number]["markdown"],
            }
        )
        quality.append(
            {
                "page": number,
                "document_type": "Annexure P-1",
                "readable": True,
                "pagination": {
                    "state": "present",
                    "number": folio,
                    "number_kind": "filing",
                    "position": "top",
                    "confidence": 0.96,
                    "bbox": {"x": 0.4, "y": 0.01, "w": 0.1, "h": 0.03},
                },
            }
        )
    return (
        layout,
        chunks,
        {"pages": list(layout), "failures": [], "quality_assessments": quality},
    )


def test_complete_inventory_survives_more_than_four_pages_and_six_citations():
    layout, chunks, visual = pagination_case(536)
    result = apply_page_evidence_policy(
        get_catalogue().defect("D-173"),
        proposed_response("D-173"),
        layout,
        chunks,
        visual,
    )
    assert result.status == "compliant"
    assert "536" in result.summary
    assert len(result.evidence) == 6
    assert "536 pages assessed" in _format_visual_observations(
        get_catalogue().defect("D-173"), visual
    )


def test_specific_visually_absent_number_is_a_defect_even_with_other_unclear_pages():
    layout, chunks, visual = pagination_case()
    visual["quality_assessments"][-1]["pagination"] = {
        "state": "absent",
        "number": None,
        "number_kind": "uncertain",
        "confidence": 0.96,
        "reason": "The full top and bottom margins are readable and contain no filing page number.",
    }
    visual["quality_assessments"][0]["pagination"] = None
    result = apply_page_evidence_policy(
        get_catalogue().defect("D-173"),
        proposed_response("D-173"),
        layout,
        chunks,
        visual,
    )
    assert result.status == "defect_found"
    assert "physical page 120" in result.summary
    assert result.evidence[0].page == 120


@pytest.mark.parametrize(
    "problem",
    [
        "missing_assessment",
        "old_index",
        "unreadable",
        "original_number",
        "ambiguous_kind",
        "failed_render",
        "not_sent",
        "low_confidence",
        "duplicate",
    ],
)
def test_uncertain_pagination_never_becomes_missing_pagination(problem):
    layout, chunks, visual = pagination_case()
    item = visual["quality_assessments"][-1]
    if problem == "missing_assessment":
        item["pagination"] = None
    elif problem == "old_index":
        visual["quality_assessments"] = []
    elif problem == "unreadable":
        item["readable"] = False
    elif problem == "original_number":
        item["pagination"]["number_kind"] = "original"
    elif problem == "ambiguous_kind":
        item["pagination"]["number_kind"] = "uncertain"
    elif problem == "failed_render":
        visual["failures"] = [{"page": 120, "reason": "render_failed"}]
    elif problem == "not_sent":
        visual["pages"].remove(120)
    elif problem == "low_confidence":
        item["pagination"]["confidence"] = 0.5
    elif problem == "duplicate":
        visual["quality_assessments"].append(dict(item))
    result = apply_page_evidence_policy(
        get_catalogue().defect("D-173"),
        proposed_response("D-173"),
        layout,
        chunks,
        visual,
    )
    assert result.status == "needs_review"
    assert "120" in result.review_reason or problem == "old_index"
    assert all(e.state == "not_visible" for e in result.elements)


@pytest.mark.parametrize(
    "pagination",
    [
        None,
        {"state": "invalid"},
        {"state": "present", "number": "67", "number_kind": "filing"},
    ],
)
def test_incomplete_visual_response_cannot_claim_pagination(pagination):
    target = VisualPageTarget(
        page=108, slot_id="p1", local_page=1, document_types=["Annexure P-1"]
    )
    result = parse_vision_quality(
        {"page_quality": {"readable": True, "pagination": pagination}}, target=target
    )
    assert result.readable
    assert result.pagination is None or result.pagination.state == "uncertain"


def test_handwritten_page_number_assessment_is_preserved_in_storage():
    target = VisualPageTarget(
        page=108, slot_id="p1", local_page=1, document_types=["Annexure P-1"]
    )
    raw = {
        "state": "present",
        "number": "67",
        "number_kind": "filing",
        "position": "top",
        "reason": "Handwritten filing number in the top margin",
        "confidence": 0.96,
        "bbox": {"x": 0.4, "y": 0.01, "width": 0.1, "height": 0.03},
    }
    result = parse_vision_quality(
        {"page_quality": {"readable": True, "pagination": raw}}, target=target
    )
    assert result.pagination.number == "67"
    stored = coerce_visual_index(
        {"pages": [108], "quality_assessments": [result.model_dump()]}
    )
    assert stored["quality_assessments"][0]["pagination"]["number"] == "67"
    assert "printed AND handwritten" in VISION_SYSTEM_PROMPT


@pytest.mark.parametrize(
    "problem", ["bad_box", "bad_confidence", "contradictory_absence"]
)
def test_malformed_or_contradictory_pagination_stays_unresolved(problem):
    layout, chunks, visual = pagination_case()
    assessment = visual["quality_assessments"][-1]["pagination"]
    if problem == "bad_box":
        assessment["bbox"] = {"x": -1, "y": 2}
    elif problem == "bad_confidence":
        assessment["confidence"] = "invalid"
    else:
        assessment["state"] = "absent"
        assessment["reason"] = (
            "No number found despite a filing number in the same assessment."
        )
    result = apply_page_evidence_policy(
        get_catalogue().defect("D-173"),
        proposed_response("D-173"),
        layout,
        chunks,
        visual,
    )
    assert result.status == "needs_review"
    assert "120" in result.review_reason


def test_uncertainty_only_failed_elements_are_not_promoted_by_complete_coverage():
    response = proposed_response("D-173")
    response.elements[
        0
    ].detail = "The findings do not establish whether every Annexure page is numbered."
    response.evidence = [EvidenceRef(page=108, quote="67 ANNEXURE P-1")]
    result = apply_element_status_contract_policy(
        response, scope_complete=True, visual_required=True, visual_complete=True
    )
    assert result.status == "needs_review"
    assert result.elements[0].state == "not_visible"


def test_positive_failure_is_retained_when_another_element_is_uncertain():
    response = proposed_response("D-173")
    response.elements = [
        ElementFinding(
            name="Pagination",
            state="missing",
            detail="Physical page 120 has no filing number in either inspected margin.",
        ),
        ElementFinding(
            name="Other page",
            state="incomplete",
            detail="The evidence does not establish whether page 121 is numbered.",
        ),
    ]
    response.evidence = [EvidenceRef(page=120, quote="ANNEXURE P-1")]
    result = apply_element_status_contract_policy(
        response, scope_complete=True, visual_required=True, visual_complete=True
    )
    assert result.status == "defect_found"
    result = apply_accuracy_policy(
        get_catalogue().defect("D-173"),
        result,
        {},
        [],
        scope_complete=True,
        visual_required=True,
        visual_complete=True,
    )
    assert result.status == "defect_found"


@pytest.mark.asyncio
@pytest.mark.parametrize("code", ["D-326", "D-173"])
async def test_full_workflow_overrides_the_disputed_unsupported_finding(
    monkeypatch, code
):
    import extraction_review.scrutiny_workflow as workflow

    if code == "D-326":
        layout, chunks, visual = filing_layout(), [], None
        defect = (
            get_catalogue()
            .defect(code)
            .model_copy(
                update={
                    "ai_note": "The main paper-book Index is not the Filing Memo unless headed FILING INDEX.",
                }
            )
        )
    else:
        layout, chunks, visual = pagination_case()
        visual["targets"] = [
            {"page": number, "document_types": ["Annexure P-1"]} for number in layout
        ]
        visual["status"] = "ok"
        visual["check_target_pages"] = {code: list(layout)}
        defect = get_catalogue().defect(code)
    call = AsyncMock(return_value=(proposed_response(code), LlmUsage(calls=1)))
    monkeypatch.setattr(workflow, "call_structured", call)
    result = await workflow._run_defect(
        defect,
        catalogue=get_catalogue(),
        record={},
        chunks=chunks,
        filing_type="SLP_CIVIL",
        layout=layout,
        visual_index=visual,
        model="test-model",
    )
    assert result.status == "compliant"
    assert "requirement elements are not met" not in result.reasoning
    assert "Next step" not in result.reasoning


def test_possible_filing_index_is_retrieved_even_when_party_match_is_not_conclusive():
    defect = get_catalogue().defect("D-326")
    layout = filing_layout(
        "Application 1",
        FILING_INDEX.replace("Aditya Birla Finance Ltd.", "Another Company Ltd."),
    )
    prepared = _prepare_defect_evaluation(
        defect,
        catalogue=get_catalogue(),
        record={},
        chunks=[],
        filing_type="SLP_CIVIL",
        layout=layout,
        model="test-model",
    )
    assert isinstance(prepared, _PreparedDefectEvaluation)
    assert [c["page"] for c in prepared.chunks] == [648]
    # Candidate discovery is intentionally broader than proof of compliance.
    assert not filing_index_pages(defect, layout)
