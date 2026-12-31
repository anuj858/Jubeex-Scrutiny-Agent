"""Live-run regressions: inspected pages must supply the requested assessments."""

import pytest

from extraction_review.llm import LLMError
from extraction_review.scrutiny.annexure_inventory import apply_annexure_mark_policy
from extraction_review.scrutiny.prompts import _format_visual_observations
from extraction_review.scrutiny.rules import Defect
from extraction_review.scrutiny.schema import DefectResponse, ElementFinding
from extraction_review.visual.defect_scope import (
    plan_defect_images,
    visual_targets_for_plans,
)
from extraction_review.visual.detect import (
    parse_vision_quality,
    require_requested_quality,
)
from extraction_review.visual.schema import VisualPageTarget


def target(*features):
    return VisualPageTarget(
        page=7,
        local_page=1,
        slot_id="annexure_a2",
        document_types=["Annexure A-2"],
        inspection_features=list(features),
    )


@pytest.mark.parametrize(
    "feature",
    ["pagination", "annexure_mark", "typography", "source_text", "affidavit_blanks"],
)
def test_readability_alone_does_not_complete_a_requested_field_inspection(feature):
    t = target(feature)
    raw = {"page_quality": {"readable": True, "confidence": 0.99}}
    quality = parse_vision_quality(raw, target=t)
    assert quality is not None and quality.readable
    with pytest.raises(LLMError, match="omitted requested assessment"):
        require_requested_quality(raw, target=t, quality=quality)


@pytest.mark.parametrize("feature", ["pagination", "annexure_mark"])
def test_explicit_uncertainty_is_retained_instead_of_retrying_or_inventing(feature):
    t = target(feature)
    value = {
        "state": "uncertain",
        "reason": "The margin is obscured.",
        "confidence": 0.9,
    }
    raw = {"page_quality": {"readable": True, "confidence": 0.99, feature: value}}
    quality = parse_vision_quality(raw, target=t)
    require_requested_quality(raw, target=t, quality=quality)
    assert getattr(quality, feature).state == "uncertain"


def test_source_transcription_may_return_an_explicit_empty_array_for_a_blank_page():
    t = target("source_text")
    raw = {"page_quality": {"readable": True, "confidence": 0.99, "recovered_text": []}}
    require_requested_quality(
        raw, target=t, quality=parse_vision_quality(raw, target=t)
    )


def test_general_readability_does_not_require_unrequested_fields():
    t = target()
    raw = {"page_quality": {"readable": True, "confidence": 0.99}}
    require_requested_quality(
        raw, target=t, quality=parse_vision_quality(raw, target=t)
    )


@pytest.mark.parametrize("field", ["pagination", "annexure_mark"])
@pytest.mark.parametrize("bbox_key", ["bbox", "bbox_normalized"])
def test_coordinate_arrays_are_normalized_before_assessment_validation(field, bbox_key):
    t = target(field)
    assessment = {
        "state": "present",
        "confidence": 0.99,
        bbox_key: [0.7, 0.05, 0.15, 0.05],
    }
    assessment.update(
        {"number": "55", "number_kind": "filing"}
        if field == "pagination"
        else {"visible_text": "ANNEXURE A-2"}
    )
    raw = {"page_quality": {"readable": True, "confidence": 0.99, field: assessment}}
    quality = parse_vision_quality(raw, target=t)
    require_requested_quality(raw, target=t, quality=quality)
    assert getattr(quality, field).state == "present"
    assert getattr(quality, field).bbox == {
        "x": 0.7,
        "y": 0.05,
        "w": 0.15,
        "h": 0.05,
    }


def make_rule(requirement, parts):
    return Defect(
        check_id="synthetic",
        main_category="General/Global",
        defect="Visual filing check",
        requirement=requirement,
        location_source="",
        where_to_look=[],
        how_to_cure=[],
        inspect_parts=parts,
        evaluation_config={"modes": ["visual"]},
    )


def layout():
    return {
        1: {
            "slot_id": "index",
            "local_page": 1,
            "document_part": "Index",
            "text": "INDEX",
        },
        2: {
            "slot_id": "app",
            "local_page": 1,
            "document_part": "Application 1",
            "text": "Application",
        },
        3: {
            "slot_id": "annexure",
            "local_page": 1,
            "document_part": "Annexure A-2",
            "text": "ANNEXURE A-2",
        },
        4: {
            "slot_id": "annexure",
            "local_page": 2,
            "document_part": "Annexure A-2",
            "text": "Continuation",
        },
    }


def test_index_comparison_requests_actual_document_folios_as_well_as_index_image():
    d = make_rule(
        "The common Index must have running pagination corresponding to its actual documents.",
        ["Index"],
    )
    targets = visual_targets_for_plans(plan_defect_images([d], layout()))
    assert {t.page for t in targets} == {1, 2, 3, 4}
    assert all("pagination" in t.inspection_features for t in targets)


def test_annexure_mark_assessment_is_requested_on_each_actual_first_page():
    d = make_rule("Annexures must be marked A-1, A-2 and so on.", ["Annexures"])
    targets = visual_targets_for_plans(plan_defect_images([d], layout()))
    by_page = {t.page: t for t in targets}
    assert "annexure_mark" in by_page[3].inspection_features
    assert "annexure_mark" not in by_page[4].inspection_features


def test_visible_mark_does_not_erase_an_independent_respondent_series_failure():
    d = make_rule(
        "Annexures must be marked A-1, A-2 or in the required respondent series.",
        ["Annexures"],
    )
    response = DefectResponse(
        check_id=d.check_id,
        status="defect_found",
        confidence=0.99,
        summary="The actual mark uses the wrong filing-party series.",
        evidence=[],
        elements=[
            ElementFinding(
                name="Respondent series",
                state="incomplete",
                detail="The current respondent filing uses A-2 instead of its required respondent series.",
            )
        ],
    )
    visual = {
        "pages": [3],
        "quality_assessments": [
            {
                "page": 3,
                "readable": True,
                "annexure_mark": {
                    "state": "present",
                    "visible_text": "ANNEXURE A-2",
                    "confidence": 0.99,
                    "bbox": {"x": 0.7, "y": 0.05, "w": 0.15, "h": 0.05},
                },
            }
        ],
    }
    result = apply_annexure_mark_policy(d, response, {3: layout()[3]}, [], visual)
    assert result.status == "defect_found"
    assert result.elements[0].name == "Respondent series"


def test_single_respondent_application_uses_its_current_filing_party_for_series():
    d = make_rule(
        "Annexures must be marked A-1, A-2; Respondent No. 1 uses R-I/1 and Respondent No. 2 uses R-II/1 and so on.",
        ["Annexures"],
    )
    pages = {
        3: layout()[3],
        2: {
            "document_part": "Application 1",
            "slot_id": "current_app",
            "text": "FILED BY:\nCounsel Name\nADVOCATE FOR THE RESPONDNET NO. 3",
        },
    }
    raw = {
        "page_quality": {
            "readable": True,
            "confidence": 0.99,
            "annexure_mark": {
                "state": "present",
                "visible_text": "Annexure-A2",
                "bbox": [0.1, 0.1, 0.2, 0.05],
                "confidence": 0.99,
            },
        }
    }
    assessment = parse_vision_quality(raw, target=target("annexure_mark")).model_copy(
        update={"page": 3}
    )
    response = DefectResponse(
        check_id=d.check_id,
        status="compliant",
        confidence=0.99,
        summary="The mark exists.",
        evidence=[],
    )
    result = apply_annexure_mark_policy(
        d,
        response,
        pages,
        [],
        {"pages": [3], "quality_assessments": [assessment.model_dump()]},
    )
    assert result.status == "defect_found"
    assert "R-III/" in result.summary
    assert result.evidence[-1].page == 2


def test_index_prompt_keeps_context_document_folios_and_late_range_endpoints():
    d = make_rule(
        "The common Index must have running pagination corresponding to its actual documents.",
        ["Index"],
    )
    d = d.model_copy(update={"context_parts": ["Annexures"]})
    quality = [
        {
            "page": n + 3,
            "local_page": n + 1,
            "slot_id": "a2",
            "document_type": "Annexure A-2",
            "readable": True,
            "pagination": {
                "state": "present",
                "number": str(n + 55),
                "number_kind": "filing",
                "confidence": 0.99,
                "bbox": {"x": 0.7, "y": 0.05, "w": 0.1, "h": 0.05},
            },
        }
        for n in range(14)
    ]
    prompt = _format_visual_observations(d, {"quality_assessments": quality})
    assert "Observed filing folios for Annexure A-2" in prompt
    assert "physical 3/local 1: '55'" in prompt
    assert "physical 16/local 14: '68'" in prompt


def test_legibility_prompt_identifies_each_recorded_page_concern_and_scope():
    d = make_rule("Every Annexure must be clear, sharp and legible.", ["Annexures"])
    quality = [
        {
            "page": page,
            "local_page": page - 120,
            "document_type": "Annexure P-8",
            "readable": False,
            "issue": f"Body line clipped on physical page {page}.",
        }
        for page in range(121, 139)
    ]
    quality.append(
        {
            "page": 3,
            "document_type": "Index",
            "readable": False,
            "issue": "Unrelated Index concern",
        }
    )
    prompt = _format_visual_observations(d, {"quality_assessments": quality})
    assert "18 pages inspected; 0 readable" in prompt
    assert "Physical page 121" in prompt
    assert "Body line clipped on physical page 138" in prompt
    assert "Unrelated Index concern" not in prompt
    assert "does not by itself establish an illegible document" in prompt


def test_signature_inventory_keeps_late_application_execution_observations():
    d = make_rule("Each Application must be signed by its Advocate.", ["Application"])
    marks = [
        {
            "page": n,
            "local_page": 1,
            "document_type": f"Application {n}",
            "marking_type": "signature_like_mark",
            "signature_role": "advocate",
            "associated_label": "AOR for Appellant",
        }
        for n in range(1, 26)
    ]
    prompt = _format_visual_observations(d, {"marks": marks})
    assert "Application 1, page 1" in prompt
    assert "Application 25, page 1" in prompt
    assert prompt.count("signature like mark") == 25


def test_counsel_description_recovery_reads_incomplete_closing_blocks_only():
    d = make_rule(
        "The Main Petition and each Application must disclose below counsel's name whether counsel is representing the Petitioner or Respondent.",
        ["Main Petition", "Application"],
    )
    d = d.model_copy(update={"evaluation_config": {"modes": ["standard"]}})
    pages = {
        1: {
            "slot_id": "a1",
            "local_page": 1,
            "document_part": "Application 1",
            "text": "PRAYER",
        },
        2: {
            "slot_id": "a1",
            "local_page": 2,
            "document_part": "Application 1",
            "text": "08.05.2026",
        },
        3: {
            "slot_id": "a2",
            "local_page": 1,
            "document_part": "Application 2",
            "text": "FILED BY: Advocate for the Appellant",
        },
    }
    targets = visual_targets_for_plans(plan_defect_images([d], pages))
    assert {t.page for t in targets} == {1, 2}
    assert all("source_text" in t.inspection_features for t in targets)
