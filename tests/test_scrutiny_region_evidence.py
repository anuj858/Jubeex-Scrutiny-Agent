"""Region evidence must prove the actual requirement, not an adjacent one."""

from copy import deepcopy
from unittest.mock import AsyncMock

import pymupdf
import pytest

from extraction_review.document_parts import (
    dependency_parts_for_defect,
    reconcile_document_ownership,
)
from extraction_review.scrutiny.annexure_inventory import apply_annexure_mark_policy
from extraction_review.scrutiny.filing_decisions import apply_filing_evidence_policy
from extraction_review.scrutiny.prompts import _format_visual_observations
from extraction_review.scrutiny.rules import Defect, get_catalogue
from extraction_review.scrutiny.schema import (
    DECISION_POLICY_VERSION,
    DefectResponse,
    ElementFinding,
    EvidenceRef,
    LlmUsage,
    scrutiny_report_is_current,
)
from extraction_review.scrutiny.source_inventories import comparison_recheck_batches
from extraction_review.scrutiny.visual_decisions import (
    apply_identified_visual_failure_policy,
)
from extraction_review.visual.detect import parse_vision_quality
from extraction_review.visual.render import native_typography
from extraction_review.visual.schema import VisualPageTarget
from extraction_review.visual.store import coerce_visual_index


def rule(wording, parts, **kwargs):
    return Defect(
        check_id="D-999",
        main_category="General/Global",
        defect=wording,
        requirement=wording,
        where_to_look=parts,
        inspect_parts=parts,
        how_to_cure=[],
        location_source="test",
        **kwargs,
    )


def response(status="needs_review"):
    return DefectResponse(
        check_id="D-999",
        status=status,
        confidence=0.9,
        summary="Uncertain",
        evidence=[],
    )


def page(
    part="Impugned Order", text="The actual source text of this court order.", **kwargs
):
    return {
        "document_part": part,
        "text": text,
        "slot_id": "source",
        "local_page": 1,
        **kwargs,
    }


def visual(part="Impugned Order", readable=False):
    return {
        "status": "ok",
        "pages": [8],
        "targets": [
            {"page": 8, "document_types": [part], "slot_id": "source", "local_page": 1}
        ],
        "failures": [],
        "marks": [],
        "quality_assessments": [
            {
                "page": 8,
                "document_type": part,
                "readable": readable,
                "issue": "The material body text is blurred.",
                "confidence": 0.96,
            }
        ],
    }


def decide(defect, result=None, *, layout=None, index=None, complete=True):
    return apply_identified_visual_failure_policy(
        defect,
        result or response(),
        layout or {8: page()},
        [],
        index or visual(),
        scope_complete=complete,
    )


@pytest.mark.parametrize("status", ["compliant", "needs_review", "defect_found"])
def test_identified_illegible_body_resolves_page_specific_failure(status):
    defect = rule("The order must be legible.", ["Impugned Order"])
    result = decide(defect, response(status))
    assert result.status == "defect_found"
    assert "Physical page 8" in result.observed and "blurred" in result.observed
    assert result.evidence[0].page == 8
    assert not result.review_reason and result.gap is None


@pytest.mark.parametrize(
    "scenario",
    [
        "wrong_scope",
        "uninspected",
        "failed",
        "duplicate",
        "low_confidence",
        "nan",
        "no_issue",
        "incidental",
    ],
)
def test_weak_or_unrelated_quality_does_not_manufacture_failure(scenario):
    defect = rule("The order must be legible.", ["Impugned Order"])
    v, layout = visual(), {8: page()}
    item = v["quality_assessments"][0]
    if scenario == "wrong_scope":
        layout = {8: page("Annexure P-1")}
    elif scenario == "uninspected":
        v["pages"] = []
    elif scenario == "failed":
        v["failures"] = [{"page": 8}]
    elif scenario == "duplicate":
        v["quality_assessments"].append(deepcopy(item))
    elif scenario in {"low_confidence", "nan"}:
        item["confidence"] = 0.7 if scenario == "low_confidence" else float("nan")
    elif scenario == "no_issue":
        item["issue"] = ""
    else:
        item["issue"] = "The seal is faint."
    assert decide(defect, layout=layout, index=v).status == "needs_review"


@pytest.mark.parametrize("complete,candidate", [(False, False), (True, True)])
def test_possible_replacement_does_not_become_an_asserted_missing_copy(
    complete, candidate
):
    defect = rule(
        "An illegible order must be accompanied by a typed copy.", ["Impugned Order"]
    )
    layout = {8: page()}
    if candidate:
        layout[9] = page("Other", "TRUE TYPED COPY\nPotential replacement text.")
    assert decide(defect, layout=layout, complete=complete).status == "needs_review"


def test_complete_scope_without_replacement_proves_failed_copy_condition():
    defect = rule(
        "An illegible order must be accompanied by a typed copy.", ["Impugned Order"]
    )
    assert decide(defect).status == "defect_found"


def test_unreadable_body_does_not_decide_spacing_or_signature():
    for wording in [
        "The order must use double spacing.",
        "The order must bear an advocate signature.",
    ]:
        assert decide(rule(wording, ["Impugned Order"])).status == "needs_review"


def test_annexure_mark_is_independent_from_unreadable_body():
    defect = rule("Annexures must be marked P-1, P-2 and so on.", ["Annexures"])
    v = visual("Annexure P-1")
    q = v["quality_assessments"][0]
    q["annexure_mark"] = {
        "state": "present",
        "visible_text": "P-1",
        "confidence": 0.97,
        "bbox": {"x": 0.7, "y": 0.05, "w": 0.2, "h": 0.05},
    }
    layout = {8: page("Annexure P-1", "ANNEXURE P-1\nThe body is blurred.")}
    assert (
        apply_annexure_mark_policy(defect, response(), layout, [], v).status
        == "compliant"
    )
    q["annexure_mark"].update(state="absent", reason="No mark found.")
    assert (
        apply_annexure_mark_policy(defect, response(), layout, [], v).status
        == "needs_review"
    )


def test_combined_filename_is_not_proof_that_both_instruments_exist():
    layout = {
        8: page(
            "Memo of Appearance + Vakalatnama",
            "VAKALATNAMA\nWe hereby appoint and retain counsel in this matter for all proceedings.",
        )
    }
    original = deepcopy(layout)
    fixed = reconcile_document_ownership(layout)
    assert fixed[8]["document_part"] == ["Vakalatnama"]
    assert layout == original
    layout[9] = page(
        "Memo of Appearance + Vakalatnama",
        "MEMO OF APPEARANCE\nI enter my appearance for the petitioners in this court.",
    )
    assert (
        "Memo of Appearance" in reconcile_document_ownership(layout)[8]["document_part"]
    )


def test_unreadable_combined_slot_does_not_prove_memo_absence():
    layout = {
        8: page(
            "Memo of Appearance + Vakalatnama",
            "VAKALATNAMA\nWe hereby appoint and retain counsel for these petitioners.",
        ),
        9: page("Memo of Appearance + Vakalatnama", "[unreadable image]"),
    }
    assert (
        "Memo of Appearance" in reconcile_document_ownership(layout)[8]["document_part"]
    )


def test_order_opening_misrouted_to_synopsis_keeps_page_provenance():
    layout = {
        8: page("Synopsis", "HIGH COURT OF DELHI\nCORAM: JUDGE\nCM-718/2025\nJUDGMENT"),
        9: page(
            "Synopsis",
            "CM-718/2025\nThe court considered the submissions.",
            local_page=2,
        ),
        10: page(
            "Impugned Order", "CM-718/2025\nThe operative order.", slot_id="order"
        ),
    }
    fixed = reconcile_document_ownership(layout)
    assert fixed[8]["document_part"] == ["Impugned Order"]
    assert fixed[9]["local_page"] == 2 and fixed[9]["slot_id"] == "source"
    layout[8]["document_part"] = "Annexure P-1"
    assert reconcile_document_ownership(layout)[8]["document_part"] == "Annexure P-1"


def test_native_body_spacing_excludes_interleaved_headings():
    with pymupdf.open() as doc:
        p = doc.new_page()
        p.insert_text((90, 180), "APPLICATION HEADING", fontsize=14)
        p.insert_text((90, 204), "SECOND HEADING", fontsize=14)
        for i in range(4):
            p.insert_text(
                (90, 240 + i * 32),
                "This paragraph body has enough actual text to measure.",
                fontsize=14,
            )
        result = native_typography(doc.tobytes(), 1)
    assert result["median_baseline_gap_pt"] == 32
    assert result["measurement_scope"] == "paragraph_body_lines"
    assert result["paragraphs"][0]["line_count"] == 4


def test_signing_region_parser_roundtrip_and_conflicting_ink():
    target = VisualPageTarget(
        page=8,
        slot_id="source",
        local_page=1,
        document_types=["Application"],
        inspection_features=["signature_fields"],
    )
    q = parse_vision_quality(
        {
            "page_quality": {
                "readable": False,
                "issue": "Body blurred",
                "confidence": 0.97,
                "signature_fields": [
                    {
                        "role": "advocate",
                        "state": "absent",
                        "readable": True,
                        "label": "Filed by",
                        "reason": "The clear footer is unsigned.",
                        "bbox": {"x": 0.2, "y": 0.8, "width": 0.5, "height": 0.1},
                        "confidence": 0.96,
                    }
                ],
            }
        },
        target=target,
    )
    v = visual("Application")
    v["quality_assessments"] = [q.model_dump()]
    v = coerce_visual_index(v)
    defect = rule("The application must bear the Advocate signature.", ["Application"])
    assert (
        decide(defect, layout={8: page("Application")}, index=v).status
        == "defect_found"
    )
    assert "Filed by" in _format_visual_observations(defect, v)
    v["marks"] = [
        {
            "page": 8,
            "marking_type": "signature_like_mark",
            "confidence": 0.98,
            "bbox": {"x": 0.3, "y": 0.82, "w": 0.2, "h": 0.04},
        }
    ]
    assert (
        decide(defect, layout={8: page("Application")}, index=v).status
        == "needs_review"
    )
    v["marks"] = []
    v["quality_assessments"][0]["signature_fields"][0]["readable"] = False
    assert (
        decide(defect, layout={8: page("Application")}, index=v).status
        == "needs_review"
    )


def test_printed_name_satisfies_name_or_signature_alternative():
    v = visual("Application")
    v["quality_assessments"][0]["signature_fields"] = [
        {
            "role": "advocate",
            "state": "absent",
            "name_state": "present",
            "readable": True,
            "label": "Filed by",
            "reason": "Name is printed without ink.",
            "bbox": {"x": 0.2, "y": 0.8, "w": 0.5, "h": 0.1},
            "confidence": 0.97,
        }
    ]
    defect = rule(
        "The application must contain the Advocate name/signature.", ["Application"]
    )
    assert (
        decide(defect, layout={8: page("Application")}, index=v).status
        == "needs_review"
    )


def test_duplicate_executant_observations_do_not_establish_multiple_marks():
    v = visual("Vakalatnama", True)
    field = {
        "role": "executant",
        "state": "present",
        "identifier_state": "absent",
        "label": "Executant",
        "reason": "No bracketed name beside mark.",
        "readable": True,
        "confidence": 0.98,
        "bbox": {"x": 0.1, "y": 0.8, "w": 0.2, "h": 0.05},
    }
    v["quality_assessments"][0]["signature_fields"] = [field, deepcopy(field)]
    defect = rule(
        "Executants must sign seriatim with names in brackets.", ["Vakalatnama"]
    )
    assert (
        decide(defect, layout={8: page("Vakalatnama")}, index=v).status
        == "needs_review"
    )
    v["quality_assessments"][0]["signature_fields"][1]["bbox"]["x"] = 0.6
    assert (
        decide(defect, layout={8: page("Vakalatnama")}, index=v).status
        == "defect_found"
    )


@pytest.mark.parametrize(
    "quote",
    [
        "Registry filing date is unavailable.",
        "Registry: filing date 31.02.2026",
        "Drafted on 12.03.2026",
        "Registry diary number 130",
    ],
)
def test_base_timeliness_needs_an_actual_filing_date(quote):
    defect = rule(
        "The petition must be filed within ninety days.",
        ["Application"],
        dependency_parts=["Application"],
    )
    assert dependency_parts_for_defect(defect) == []
    result = response("not_applicable")
    result.evidence = [EvidenceRef(page=8, quote=quote)]
    assert (
        apply_filing_evidence_policy(defect, result, {8: page()}).status
        == "needs_review"
    )


def test_actual_registry_date_is_not_replaced_with_review():
    defect = rule("The petition must be filed within ninety days.", ["Main Petition"])
    result = response("compliant")
    result.evidence = [
        EvidenceRef(page=8, quote="Registry receipt: filing date 12.03.2026")
    ]
    assert (
        apply_filing_evidence_policy(defect, result, {8: page()}).status == "compliant"
    )


def test_policy_scope_guards_respect_explicit_hub_ai_notes():
    for requirement, detail, note in [
        (
            "Every petition must contain complete residential addresses.",
            "The state and PIN code are not stated.",
            "The address must include state and PIN code.",
        ),
        (
            "The petition must state party status in courts below.",
            "Status is not given in every earlier forum.",
            "Include party status in every earlier forum.",
        ),
    ]:
        defect = rule(requirement, ["Main Petition"])
        result = response("defect_found")
        result.elements = [
            ElementFinding(name="Particulars", state="incomplete", detail=detail)
        ]
        assert (
            apply_filing_evidence_policy(defect, deepcopy(result), {}).status
            == "needs_review"
        )
        explicit = defect.model_copy(update={"ai_note": note})
        assert (
            apply_filing_evidence_policy(explicit, deepcopy(result), {}).status
            == "defect_found"
        )


def test_synopsis_lod_is_in_annexure_comparison_packet():
    defect = rule(
        "Annexure description and page numbers must match the Index and List of Dates.",
        ["Index", "Synopsis", "Annexures"],
    )
    chunks = [
        {
            "page": n,
            "record_id": str(n),
            "chunk_kind": "page",
            "document_part": part,
            "text": text,
        }
        for n, part, text in [
            (1, "Index", "ANNEXURE P-2 description"),
            (2, "Synopsis", "LIST OF DATES\nANNEXURE P-2 description"),
            (3, "Annexure P-2", "ANNEXURE P-2 actual document"),
        ]
    ]
    batches = comparison_recheck_batches(defect, chunks, {})
    assert batches and {c["page"] for c in batches[0][1]} == {1, 2, 3}


def test_conditional_application_presence_does_not_erase_endorsement_rule():
    wording = "Where the certified copy is not filed, an application seeking exemption from filing the certified copy must be filed."
    defect = rule(wording, ["Application", "Impugned Order"])
    layout = {
        8: page(
            "Application",
            "APPLICATION FOR EXEMPTION FROM FILING CERTIFIED COPY\nThe petitioner seeks exemption from filing the certified copy of the impugned order.",
        )
    }
    assert (
        apply_filing_evidence_policy(
            defect, response(), layout, scope_complete=True
        ).status
        == "compliant"
    )
    assert (
        apply_filing_evidence_policy(
            defect, response(), layout, scope_complete=False
        ).status
        == "needs_review"
    )
    index_only = {8: page("Index", layout[8]["text"])}
    assert (
        apply_filing_evidence_policy(
            defect, response(), index_only, scope_complete=True
        ).status
        == "needs_review"
    )
    stricter = defect.model_copy(
        update={
            "ai_note": "The true copy endorsement remains mandatory even if this application is filed."
        }
    )
    assert (
        apply_filing_evidence_policy(
            stricter, response(), layout, scope_complete=True
        ).status
        == "needs_review"
    )


def test_volume_condition_is_resolved_only_with_complete_scope():
    defect = rule(
        "Where a matter runs into more than one volume, a separate index must be filed in each volume.",
        ["Index"],
    )
    layout = {8: page("Index", "INDEX\nPart I / Part II\nList of documents.")}
    assert (
        apply_filing_evidence_policy(
            defect, response(), layout, scope_complete=True
        ).status
        == "not_applicable"
    )
    assert (
        apply_filing_evidence_policy(
            defect, response(), layout, scope_complete=False
        ).status
        == "needs_review"
    )
    layout[9] = page("Cover Page", "VOLUME II\nFurther filed papers.")
    assert (
        apply_filing_evidence_policy(
            defect, response(), layout, scope_complete=True
        ).status
        == "needs_review"
    )


def test_explicit_old_decision_version_cannot_reuse_current_verdict():
    data = {
        "file_hash": "same",
        "index_generation": "same",
        "decision_policy_version": "scrutiny-accuracy-2026-12-30-v5",
    }
    assert not scrutiny_report_is_current(
        data, file_hash="same", index_generation="same"
    )
    data["decision_policy_version"] = DECISION_POLICY_VERSION
    assert scrutiny_report_is_current(data, file_hash="same", index_generation="same")
    del data["decision_policy_version"]
    assert not scrutiny_report_is_current(
        data, file_hash="same", index_generation="same"
    )


@pytest.mark.asyncio
async def test_missing_memo_and_dependents_finalize_without_model(monkeypatch):
    import extraction_review.scrutiny_workflow as workflow

    llm = AsyncMock(
        side_effect=AssertionError("Proven absence does not need model inference")
    )
    monkeypatch.setattr(workflow, "call_structured", llm)
    layout = {
        8: page(
            "Memo of Appearance + Vakalatnama",
            "VAKALATNAMA\nWe hereby appoint and retain counsel for all proceedings before this court.",
        )
    }
    for wording, expected in [
        ("A Memo of Appearance must be filed.", "defect_found"),
        ("The Memo of Appearance must contain the AOR name.", "not_applicable"),
    ]:
        defect = rule(wording, ["Memo of Appearance", "Vakalatnama"])
        result = await workflow._run_defect(
            defect,
            catalogue=get_catalogue(),
            record={},
            chunks=[],
            filing_type="SLP_CIVIL",
            model="test",
            layout=layout,
        )
        assert result.status == expected
    llm.assert_not_called()


@pytest.mark.asyncio
async def test_identified_illegible_page_survives_full_finalization(monkeypatch):
    import extraction_review.scrutiny_workflow as workflow

    async def call(**kwargs):
        return response(), LlmUsage(calls=1)

    monkeypatch.setattr(workflow, "call_structured", call)
    monkeypatch.setattr(
        workflow, "serve_context_followup", AsyncMock(return_value=None)
    )
    result = await workflow._run_defect(
        rule("The order must be legible.", ["Impugned Order"]),
        catalogue=get_catalogue(),
        record={},
        chunks=[],
        filing_type="SLP_CIVIL",
        model="test",
        layout={8: page()},
        visual_index=visual(),
    )
    assert result.status == "defect_found", result.reasoning
    assert "blurred" in result.reasoning
