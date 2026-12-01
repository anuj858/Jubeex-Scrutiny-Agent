"""Synthetic tests for the single Split call and its page-ownership checks."""

from pathlib import Path

import pytest

from extraction_review.config import Config
from extraction_review.process_file import (
    _boundary_proposals_from_exchange,
    _classification_call_evidence,
    _combined_split_configuration,
    _split_page_review_reasons,
    _segment_classification_report,
)
from extraction_review.structure_split import PageUnit, classify_complete_segments


def test_combined_split_request_uses_canonical_categories_once() -> None:
    units = [
        PageUnit(
            pdf_page=1,
            text="Authority in favour of the advocate on record",
        ),
        PageUnit(
            pdf_page=2,
            text="ANNEXURE P-9",
            headings=("ANNEXURE P-9",),
            annexure_labels=("Annexure P-9",),
        ),
    ]
    config = Config.model_validate_json(
        (Path(__file__).resolve().parents[1] / "configs/config.json").read_text()
    ).split

    configuration, status, _complete = _combined_split_configuration(
        config, units, page_count=2
    )

    assert configuration is not None
    names = [item["name"] for item in configuration["categories"]]
    assert "Document Segment" not in names
    assert "Main Petition" in names
    assert "Vakalatnama" in names
    instructions = configuration["splitting_strategy"]["custom_instructions"]
    assert len(instructions) <= 5000
    assert status in {
        "single_call_with_page_cues",
        "single_call_canonical_instructions",
    }
    if status == "single_call_with_page_cues":
        assert "PDF page 2:" in instructions
        assert "Annexure P-9" in instructions


def test_combined_split_request_omits_cues_instead_of_truncating_rules() -> None:
    config = Config.model_validate_json(
        (Path(__file__).resolve().parents[1] / "configs/config.json").read_text()
    ).split
    config = config.model_copy(
        update={
            "splitting_strategy": config.splitting_strategy.model_copy(
                update={"custom_instructions": "X" * 4900}
            )
        }
    )
    units = [
        PageUnit(pdf_page=page, text=f"heading {page}", headings=(f"HEAD {page}",))
        for page in range(1, 30)
    ]

    configuration, status, complete = _combined_split_configuration(
        config, units, page_count=29
    )

    assert configuration is not None
    instructions = configuration["splitting_strategy"]["custom_instructions"]
    assert instructions == "X" * 4900
    assert status == "single_call_canonical_instructions"
    assert complete is False
    assert len(instructions) <= 5000


def test_remote_split_configuration_stays_one_unmodified_call() -> None:
    config = Config.model_validate_json(
        (Path(__file__).resolve().parents[1] / "configs/config.json").read_text()
    ).split.model_copy(update={"configuration_id": "remote-split-config"})

    configuration, status, complete = _combined_split_configuration(
        config, [PageUnit(pdf_page=1, text="INDEX")], page_count=1
    )

    assert configuration is None
    assert status == "remote_configuration"
    assert complete is False


def test_boundary_response_proposes_exact_physical_spans_and_gaps_for_review() -> None:
    exchange = {
        "returned": {
            "result": {
                "segments": [
                    {"category": "Document Segment", "pages": [1, 2]},
                    {"category": "Document Segment", "pages": [4, 5]},
                ]
            }
        }
    }

    validation = _boundary_proposals_from_exchange(exchange, page_count=5)
    proposals = validation["proposals"]

    assert [(item["start_page"], item["end_page"]) for item in proposals] == [
        (1, 2),
        (4, 5),
    ]
    assert validation["missing_pages"] == [3]
    assert "boundary_pages_missing" in {issue["code"] for issue in validation["issues"]}
    assert all(item["final"] is False for item in proposals)


@pytest.mark.parametrize(
    ("segments", "page_count", "expected_issue"),
    [
        ([{"pages": [1, 1, 2]}], 2, "duplicate_page_within_segment"),
        ([{"pages": [1, 3]}], 3, "segment_pages_not_contiguous"),
        ([{"pages": [0, 1]}], 2, "page_out_of_range"),
        ([{"pages": [1, 2], "start_page": 2, "end_page": 1}], 2, "segment_range_invalid"),
        ([{"pages": [1, "2"]}], 2, "invalid_page_number"),
        ([{"pages": [2, 1]}], 2, "pages_out_of_order"),
    ],
)
def test_boundary_proposals_reject_malformed_original_page_lists(
    segments, page_count, expected_issue
):
    validation = _boundary_proposals_from_exchange(
        {"returned": {"result": {"segments": segments}}},
        page_count=page_count,
    )

    assert validation["proposals"] == []
    assert expected_issue in {issue["code"] for issue in validation["issues"]}
    assert validation["status"] == "needs_review"


def test_boundary_proposals_report_missing_pages_and_contradictory_overlap():
    validation = _boundary_proposals_from_exchange(
        {
            "returned": {
                "result": {"segments": [{"pages": [1, 2, 3]}, {"pages": [2, 3, 4]}]}
            }
        },
        page_count=5,
    )

    issue_codes = {issue["code"] for issue in validation["issues"]}
    assert validation["missing_pages"] == [5]
    assert "contradictory_boundary_overlap" in issue_codes
    assert validation["shared_boundary_pages"] == []
    assert validation["status"] == "needs_review"


def test_adjacent_shared_boundary_is_explicit_and_reviewable():
    validation = _boundary_proposals_from_exchange(
        {
            "returned": {
                "result": {"segments": [{"pages": [1, 2]}, {"pages": [2, 3]}]}
            }
        },
        page_count=3,
    )

    assert validation["shared_boundary_pages"] == [2]
    assert validation["status"] == "needs_review"


def test_split_audit_records_the_single_call_configuration() -> None:
    remote = _classification_call_evidence(
        {"sent": {"configuration_id": "remote-split-config"}},
        boundary_guidance_status="remote_configuration",
    )
    inline = _classification_call_evidence(
        {
            "sent": {
                "configuration": {
                    "splitting_strategy": {"custom_instructions": "rules"}
                }
            }
        },
        boundary_guidance_status="single_call_with_page_cues",
    )

    assert remote == {
        "kind": "remote_configuration_id",
        "configuration_id": "remote-split-config",
        "boundary_guidance_sent": False,
        "boundary_guidance_status": "remote_configuration",
    }
    assert inline["kind"] == "inline_configuration"
    assert inline["configuration_id"] is None
    assert inline["boundary_guidance_sent"] is True


def test_boundary_and_classification_uncertainty_maps_to_physical_pages():
    reasons = _split_page_review_reasons(
        {
            "missing_pages": [4],
            "issues": [
                {"code": "shared_boundary_page", "source_page": 2},
                {"code": "segment_pages_not_contiguous", "pages": [6, 8]},
            ],
        },
        {
            "missing_pages": [5],
            "overlapping_pages": [3],
            "out_of_range_pages": [12],
        },
    )

    assert set(reasons) == {2, 3, 4, 5, 6, 8, 12}
    assert "boundary:shared_boundary_page" in reasons[2]
    assert "boundary_page_missing" in reasons[4]
    assert "classification_page_overlap" in reasons[3]


def test_segment_classifier_keeps_complete_contiguous_physical_ranges() -> None:
    page_parts = {
        1: ["Main Petition"],
        2: ["Main Petition"],
        3: ["Annexure P-9"],
        4: ["Annexure P-9"],
    }
    units = [
        PageUnit(pdf_page=1, text="FORM 28\nPetition opening"),
        PageUnit(pdf_page=2, text="Prayer and verification"),
        PageUnit(pdf_page=3, text="ANNEXURE P-9\nOrder starts"),
        PageUnit(pdf_page=4, text="Order continuation"),
    ]

    classified = classify_complete_segments(page_parts, units)

    assert [(item.start_page, item.end_page) for item in classified] == [(1, 2), (3, 4)]
    assert [item.document_type for item in classified] == [
        "Main Petition",
        "Annexure P-9",
    ]


def test_llama_complete_segment_classification_validates_exact_page_ownership() -> None:
    report = _segment_classification_report(
        {
            "returned": {
                "result": {
                    "segments": [
                        {"category": "Main Petition", "pages": [1, 2]},
                        {"category": "Annexure P-9", "pages": [3, 4]},
                    ]
                }
            }
        },
        page_count=4,
    )

    assert report["status"] == "clear"
    assert [(s["document_type"], s["source_pages"]) for s in report["segments"]] == [
        ("Main Petition", [1, 2]),
        ("Annexure P-9", [3, 4]),
    ]


def test_llama_complete_segment_classification_flags_omission_and_overlap() -> None:
    report = _segment_classification_report(
        {
            "returned": {
                "result": {
                    "segments": [
                        {"category": "Main Petition", "pages": [1, 2]},
                        {"category": "Annexure P-9", "pages": [2, 4]},
                    ]
                }
            }
        },
        page_count=4,
    )

    assert report["status"] == "needs_review"
    assert report["missing_pages"] == [3]
    assert report["overlapping_pages"] == [2]
    assert "segment_pages_not_contiguous" in report["issues"]


def test_classification_report_rejects_duplicate_and_out_of_range_pages():
    report = _segment_classification_report(
        {
            "returned": {
                "result": {
                    "segments": [
                        {"category": "Main Petition", "pages": [1, 1]},
                        {"category": "Annexure P-9", "pages": [3, 8]},
                    ]
                }
            }
        },
        page_count=3,
    )

    assert "duplicate_page_within_segment" in report["issues"]
    assert "page_out_of_range" in report["issues"]
    assert report["missing_pages"] == [2]
