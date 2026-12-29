"""Combined catalogue and filing names must share presence and evidence semantics."""

import pytest

from extraction_review.document_parts import (
    chunks_cover_part,
    parts_on_page,
    required_parts_for_defect,
)
from extraction_review.scrutiny.rules import get_catalogue
from extraction_review.scrutiny.schema import (
    manifest_absence_proven,
    missing_parts_in_layout,
)
from extraction_review.scrutiny_workflow import (
    EvidenceWorkspace,
    _prepare_defect_evaluation,
    _PreparedDefectEvaluation,
)
from extraction_review.visual.defect_scope import plan_defect_images

LABELS = (
    "Memo of Appearance & Vakalatnama",
    "Memo of Appearance + Vakalatnama",
    "Memo of Appearance, Vakalatnama",
)


def combined_defect(label):
    return (
        get_catalogue()
        .defect("D-73")
        .model_copy(
            update={
                "inspect_parts": [label],
                "manifest_absence_proves_defect": True,
                "evaluation_config": {"version": 1, "modes": ["visual"]},
            }
        )
    )


@pytest.mark.parametrize("expected", LABELS)
@pytest.mark.parametrize("observed", LABELS)
def test_combined_target_matches_combined_filing_without_renaming(expected, observed):
    defect = combined_defect(expected)
    layout = {
        649: {
            "document_part": observed,
            "local_page": 1,
            "slot_id": "vakalatnama",
            "markdown": "VAKALATNAMA\nSatisfied, certified, identified and accepted",
        }
    }
    assert required_parts_for_defect(defect) == ["Memo of Appearance", "Vakalatnama"]
    assert missing_parts_in_layout(defect, layout) == []
    assert not manifest_absence_proven(defect, layout)
    workspace = EvidenceWorkspace.from_layout(layout)
    prepared = _prepare_defect_evaluation(
        defect,
        catalogue=get_catalogue(),
        record={},
        chunks=[],
        filing_type="SLP_CIVIL",
        layout=layout,
        evidence_workspace=workspace,
        absence_defect_parts=[expected, "Vakalatnama"],
        model="test-model",
    )
    # Presence must lead to evaluation, never immediate compliance or a
    # deterministic missing-document finding. No LLM/network call is made.
    assert isinstance(prepared, _PreparedDefectEvaluation)
    assert prepared.coverage.document_found
    assert prepared.coverage.visual_required
    assert [chunk["page"] for chunk in prepared.chunks] == [649]
    assert "Satisfied, certified, identified and accepted" in prepared.user_prompt
    plan = plan_defect_images([defect], layout)[0]
    assert [page.page for page in (*plan.pages, *plan.leftover_pages)] == [649]
    assert defect.inspect_parts == [expected]
    assert layout[649]["document_part"] == observed


@pytest.mark.parametrize(
    "observed,missing",
    [
        ("Memo of Appearance", ["Vakalatnama"]),
        ("Vakalatnama", ["Memo of Appearance"]),
        ("Main Petition", ["Memo of Appearance", "Vakalatnama"]),
    ],
)
def test_one_component_does_not_prove_the_whole_combined_target(observed, missing):
    defect = combined_defect(LABELS[0])
    assert missing_parts_in_layout(defect, {1: {"document_part": observed}}) == missing
    assert not chunks_cover_part([{"document_part": observed}], LABELS[0])


def test_combined_target_collects_both_separately_labelled_components():
    defect = combined_defect(LABELS[0])
    layout = {
        648: {"document_part": "Memo of Appearance", "markdown": "MEMO OF APPEARANCE"},
        649: {"document_part": "Vakalatnama", "markdown": "VAKALATNAMA"},
    }
    assert missing_parts_in_layout(defect, layout) == []
    assert [
        c["page"] for c in EvidenceWorkspace.from_layout(layout).complete_chunks(defect)
    ] == [648, 649]
    assert chunks_cover_part(list(layout.values()), LABELS[0])
    assert not chunks_cover_part(
        [{"chunk_kind": "summary", "document_part": LABELS[0]}], LABELS[0]
    )


def test_synopsis_combined_target_uses_the_same_normalization():
    label = "Synopsis & List of Dates & Events"
    defect = combined_defect(label)
    layout = {12: {"document_part": parts_on_page(label)}}
    assert missing_parts_in_layout(defect, layout) == []
    assert chunks_cover_part(list(layout.values()), label)
