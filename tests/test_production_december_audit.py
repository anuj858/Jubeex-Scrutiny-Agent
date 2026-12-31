"""Synthetic regressions for production audit failures; no private filings/API calls."""

from types import SimpleNamespace

import pytest

from extraction_review.document_parts import assert_document_boundaries
from extraction_review.layout_index import page_text_with_layout
from extraction_review.llm import LLMFatalError, is_fatal_llm_error
from extraction_review.scrutiny.prompts import _format_evidence
from extraction_review.scrutiny.schema import (
    DefectResponse,
    ElementFinding,
    EvidenceRef,
    apply_accuracy_policy,
    apply_conclusive_decision_profile_policy,
    apply_configured_applicability_policy,
    apply_publication_decision_policy,
    summarize,
)
from extraction_review.scrutiny_workflow import (
    collect_defect_findings,
    require_successful_checks,
)


def row(profile=None, config=None):
    return SimpleNamespace(
        check_id="synthetic",
        defect="Required document",
        requirement="Required document",
        decision_profile=profile,
        evaluation_config=config or {},
        inspect_parts=[],
    )


def reply(status="needs_review", **kwargs):
    return DefectResponse(
        check_id="synthetic",
        status=status,
        confidence=0.8,
        summary="Source requires assessment.",
        evidence=[],
        **kwargs,
    )


def page():
    return {
        "slot_id": "index",
        "local_page": 2,
        "document_part": "Index",
        "markdown": "| Document | Pages |\n| Petition | |",
        "words": [{"t": "29-31", "line": 8, "x": 0.7, "y": 0.4, "w": 0.1, "h": 0.02}],
    }


def test_missing_form_value_keeps_position_and_page():
    result = page_text_with_layout(page())
    assert "29-31" in result and "0.700000,0.400000,0.800000,0.420000" in result
    assert "do not establish cell ownership" in result
    assert page_text_with_layout(page(), result) == result


def test_partial_excerpt_only_receives_actual_parser_omissions():
    source = page()
    source["markdown"] += "\n29-31"
    assert page_text_with_layout(source, "Petition excerpt") == "Petition excerpt"


def test_words_only_page_preserves_legacy_text():
    source = page()
    source.pop("markdown")
    assert page_text_with_layout(source) == "29-31"


def test_prompt_receives_missing_value_with_local_source_identity():
    chunks = [
        {
            "chunk_kind": "page",
            "page": 20,
            "slot_id": "index",
            "document_part": "Index",
            "text": page()["markdown"],
        }
    ]
    result = _format_evidence(chunks, {20: page()})
    assert "29-31" in result and "Index, page 2" in result
    assert "29-31" in _format_evidence(chunks, {20: page()})


@pytest.mark.parametrize(
    "heading",
    [
        "AN APPLICATION FOR EXEMPTION FROM FILING CERTIFIED COPY",
        "A APPLICATION FOR EXEMPTION FROM FILING CERTIFIED COPY",
        "# <u>AN APPLICATION FOR EXEMPTION FROM FILING CERTIFIED COPY</u>",
    ],
)
def test_exemption_heading_article_is_accepted(heading):
    result = apply_conclusive_decision_profile_policy(
        row("certified_copy_endorsement"),
        reply(),
        {42: {"document_part": "Application 2", "markdown": heading}},
        scope_complete=True,
    )
    assert result.status == "compliant"
    assert result.evidence[0].page == 42


def test_exemption_index_mention_never_counts_as_filed_application():
    result = apply_conclusive_decision_profile_policy(
        row("certified_copy_endorsement"),
        reply(),
        {
            42: {
                "document_part": "Index",
                "markdown": "AN APPLICATION FOR EXEMPTION FROM FILING CERTIFIED COPY",
            }
        },
        scope_complete=True,
    )
    assert result.status == "needs_review"


@pytest.mark.parametrize("status", ["needs_review", "compliant"])
def test_absent_regex_match_does_not_manufacture_missing_certification(status):
    result = apply_accuracy_policy(
        row("certified_copy_endorsement"),
        reply(status),
        {
            1: {
                "document_part": "Impugned Order",
                "text": "Copy certified under the court endorsement.",
            }
        },
        scope_complete=True,
        visual_required=True,
        visual_complete=True,
    )
    assert result.status == status


def test_target_presence_does_not_override_content_failure():
    initial = reply(
        "defect_found",
        elements=[
            ElementFinding(
                name="Required provision",
                state="missing",
                detail="The required provision is not reproduced.",
            )
        ],
        conclusion="The required provision is missing.",
    )
    result = apply_configured_applicability_policy(
        row(
            config={
                "modes": ["conditional"],
                "conditional": {
                    "target_documents": ["Appendix"],
                    "on_target_present": "compliant",
                },
            }
        ),
        initial,
        {2: {"document_part": "Appendix", "text": "Other provisions"}},
    )
    assert (
        result.status == "defect_found"
        and result.conclusion == "The required provision is missing."
    )


def test_printed_office_report_alternatives_are_not_conflicting_answers():
    initial = reply("defect_found", observed="The clauses contradict each other.")
    initial.evidence = [
        EvidenceRef(page=1, quote="1. The Petition is/are within time."),
        EvidenceRef(
            page=1,
            quote="2. The Petition is barred by time and there is delay of ___ days.",
        ),
    ]
    result = apply_accuracy_policy(
        row("office_report_delay"),
        initial,
        {},
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )
    assert (
        result.status == "needs_review"
        and "selected or completed" in result.review_reason
    )


def test_unidentified_alteration_does_not_prove_failed_initialling():
    result = apply_publication_decision_policy(
        reply(
            "defect_found",
            elements=[
                ElementFinding(
                    name="Initials",
                    state="missing",
                    detail="The mark is not clearly identifiable as an alteration or initials.",
                )
            ],
        )
    )
    assert result.status == "needs_review"


def mixed_layout():
    return {
        20: {
            "slot_id": "affidavit",
            "document_part": "Affidavit",
            "markdown": "IN THE SUPREME COURT OF INDIA\nWRIT PETITION",
        },
        21: {
            "slot_id": "affidavit",
            "document_part": "Affidavit",
            "markdown": "# GROUNDS\nSubstantive grounds",
        },
        22: {
            "slot_id": "affidavit",
            "document_part": "Affidavit",
            "markdown": "# PRAYER\nRelief sought",
        },
        23: {
            "slot_id": "affidavit",
            "document_part": "Affidavit",
            "markdown": "# AFFIDAVIT\nI affirm",
        },
    }


def test_merged_petition_affidavit_fails_boundary_check():
    with pytest.raises(ValueError, match="Split boundary conflict"):
        assert_document_boundaries(mixed_layout())


def test_annexed_and_separate_documents_do_not_trigger_boundary_check():
    layout = mixed_layout()
    for p in layout.values():
        p["document_part"] = "Annexure P-2"
    assert_document_boundaries(layout)
    layout = mixed_layout()
    for n in [20, 21, 22]:
        layout[n]["slot_id"] = "petition"
        layout[n]["document_part"] = "Main Petition"
    assert_document_boundaries(layout)


@pytest.mark.asyncio
async def test_fatal_account_error_stops_queue_even_when_transient_errors_continue():
    started = []

    async def run(defect):
        started.append(defect.check_id)
        return SimpleNamespace(
            check_id=defect.check_id,
            error="OpenRouter 402 (auth/billing — not retried): Insufficient credits",
        )

    findings, stopped = await collect_defect_findings(
        [SimpleNamespace(check_id=str(i)) for i in range(20)],
        run,
        concurrency=1,
        stop_on_error=False,
    )
    assert stopped and len(started) == 1 and len(findings) == 1


def test_manifest_only_results_cannot_mask_provider_failure():
    with pytest.raises(RuntimeError, match="credit balance prevented evaluation"):
        require_successful_checks(
            [
                SimpleNamespace(error=None),
                SimpleNamespace(
                    error="OpenRouter 402 (auth/billing — not retried): Insufficient credits"
                ),
            ],
            planned=2,
        )


def test_execution_failures_are_not_counted_as_legal_review():
    result = summarize(
        [
            SimpleNamespace(
                status="needs_review", confidence=0, error="OpenRouter 402"
            ),
            SimpleNamespace(status="compliant", confidence=1, error=None),
        ]
    )
    assert (
        result.needs_review == 0 and result.failed_checks == 1 and result.compliant == 1
    )


@pytest.mark.parametrize(
    "error",
    [
        LLMFatalError("Insufficient credits"),
        "OpenRouter 401: bad key",
        "Vertex auth/billing: denied",
        "Gemini Developer API auth/billing: denied",
    ],
)
def test_fatal_error_recognizes_live_and_serialized_forms(error):
    assert is_fatal_llm_error(error)


@pytest.mark.parametrize(
    "error", ["OpenRouter 429 rate limit", "Request timed out", None]
)
def test_transient_failures_remain_local_to_check(error):
    assert not is_fatal_llm_error(error)


def test_certified_copy_stamp_is_an_endorsement_without_assuming_its_date():
    result = apply_accuracy_policy(
        row("certified_copy_endorsement"),
        reply(),
        {
            1: {
                "document_part": "Impugned Order",
                "markdown": "[seal: Court copying section: Certified Copy of Order Dated illegible]",
            }
        },
        scope_complete=True,
        visual_required=True,
        visual_complete=True,
    )
    assert result.status == "compliant"


def test_not_within_time_cannot_clear_a_missing_delay():
    initial = reply(
        "defect_found",
        elements=[
            ElementFinding(
                name="Delay", state="missing", detail="The filing delay is blank."
            )
        ],
    )
    initial.evidence = [EvidenceRef(page=1, quote="The petition is not within time")]
    result = apply_accuracy_policy(
        row("office_report_delay"),
        initial,
        {},
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )
    assert result.status != "compliant"


def test_translation_exemption_heading_does_not_require_word_filing():
    result = apply_conclusive_decision_profile_policy(
        row("official_translation_exemption"),
        reply(),
        {
            52: {
                "document_part": "Application 1",
                "markdown": "APPLICATION FOR EXEMPTION FROM OFFICIAL\n\n# TRANSLATION ON ANNEXURES",
            }
        },
        scope_complete=True,
    )
    assert result.status == "compliant" and result.evidence[0].page == 52


@pytest.mark.parametrize(
    "conclusion",
    [
        "Whether additional grounds require permission remains undetermined.",
        "The Index ranges cannot be confirmed from the available evidence.",
        "The evidence does not establish whether vernacular material requires a translation.",
    ],
)
def test_unresolved_final_conclusion_cannot_publish_an_open_defect(conclusion):
    initial = reply(
        "defect_found",
        conclusion=conclusion,
        elements=[
            ElementFinding(
                name="Conditional document",
                state="missing",
                detail="The application is absent.",
            )
        ],
    )
    assert apply_publication_decision_policy(initial).status == "needs_review"


def test_independent_missing_signature_survives_uncertain_date_in_conclusion():
    initial = reply(
        "defect_found",
        conclusion="The signature is missing; its date cannot be determined.",
        elements=[
            ElementFinding(
                name="Signature",
                state="missing",
                detail="The complete signature block is blank.",
            )
        ],
    )
    assert apply_publication_decision_policy(initial).status == "defect_found"
