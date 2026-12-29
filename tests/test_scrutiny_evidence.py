"""Shared Pinecone pool, record slicing, and petition-type system prompts."""

import re
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from extraction_review.document_parts import (
    documents_from_page_parts,
    explode_repeating_split_parts,
    keep_nearby_scores,
    max_chunks_for_defect,
    overlay_split_documents,
    page_parts_from_split,
    parts_named_in_text,
    parts_on_page,
    pool_search_queries,
    select_chunks_for_defect,
)
from extraction_review.process_file import _split_page_parts
from extraction_review.scrutiny.prompts import (
    compose_reasoning,
    filing_location,
    validated_reasoning,
    validated_summary,
)
from extraction_review.scrutiny.schema import (
    BoundingBox,
    DefectResponse,
    ElementFinding,
    EvidenceRef,
    FindingEvidence,
    _display_evidence_quote,
    _one_published_evidence,
    apply_accuracy_policy,
    apply_affidavit_reference_policy,
    apply_catalogue_gap_policy,
    apply_checklist_response_policy,
    apply_comparison_operand_policy,
    apply_conclusive_decision_profile_policy,
    apply_conditional_manifest_policy,
    apply_configured_applicability_policy,
    apply_deterministic_postclassification_policy,
    apply_element_status_contract_policy,
    apply_evidence_capability_policy,
    apply_evidence_pages,
    apply_final_evidence_contract_policy,
    apply_grounded_defect_policy,
    apply_internal_contradiction_policy,
    apply_legal_verification_policy,
    apply_manifest_absence_policy,
    apply_margin_layout_policy,
    apply_presence_only_policy,
    apply_retrieval_policy,
    apply_review_reason_consistency_policy,
    apply_scope_coverage_policy,
    apply_status_policy,
    apply_supported_evidence_policy,
    apply_unreviewed_handwriting_policy,
    apply_visual_conflict_policy,
    apply_visual_field_policy,
    manifest_absence_proven,
    missing_dependency_finding,
    missing_document_finding,
    missing_parts_in_layout,
    review_reason_for_response,
)
from extraction_review.scrutiny_workflow import (
    _absence_owner_check_ids,
    _add_layout_fallback_chunks,
    _aggregate_complete_batch_responses,
    _complete_batch_adjudication_prompt,
    _complete_batch_outcomes_conflict,
    _complete_evidence_batches,
    _complete_layout_chunks_for_defect,
    _defect_requires_visual_evidence,
    _retrieval_evidence_complete,
    _usable_visual_detection,
    _visual_evidence_complete,
    _visual_index_for_defect,
)
from extraction_review.vector_store import build_page_records


def test_pool_queries_are_captions_not_legal_sentences() -> None:
    queries = pool_search_queries()
    assert "Listing Proforma" in queries
    assert any("QUESTIONS OF LAW" in q for q in queries)
    for query in queries:
        assert "does not follow" not in query.lower()
        assert len(query) < 120


@pytest.mark.parametrize(
    "label, expected",
    [
        (
            "Synopsis, List of Dates & Events",
            ["Synopsis", "List of Dates & Events"],
        ),
        (
            "Memo of Appearance + Vakalatnama",
            ["Memo of Appearance", "Vakalatnama"],
        ),
    ],
)
def test_combined_display_labels_expand_to_atomic_parts(label, expected) -> None:
    assert parts_on_page(label) == expected


def test_page_parts_from_split_maps_pages() -> None:
    job = SimpleNamespace(
        result=SimpleNamespace(
            segments=[
                SimpleNamespace(category="Listing Proforma", pages=[3, 4]),
                SimpleNamespace(category="Main Petition", pages=[10]),
            ]
        )
    )
    assert page_parts_from_split(job) == {
        3: ["Listing Proforma"],
        4: ["Listing Proforma"],
        10: ["Main Petition"],
    }


def test_split_keeps_each_document_once_when_paper_book_is_duplicated() -> None:
    job = SimpleNamespace(
        result=SimpleNamespace(
            segments=[
                SimpleNamespace(category="Advocate's Checklist", pages=[1, 2, 51, 52]),
                SimpleNamespace(category="Cover Page", pages=[3, 53]),
                SimpleNamespace(category="Index", pages=[5, 6, 7, 55, 56, 57]),
                SimpleNamespace(category="Office Report on Limitation", pages=[8, 58]),
                SimpleNamespace(category="Listing Proforma", pages=[9, 10, 59, 60]),
                SimpleNamespace(category="Main Petition", pages=[17, 25, 26, 35]),
                SimpleNamespace(
                    category="Record of Proceedings", pages=[4, 20, 21, 23, 54]
                ),
            ]
        )
    )
    mapping = explode_repeating_split_parts(page_parts_from_split(job))
    docs = documents_from_page_parts(mapping)
    assert "Index (pp. 5–7, 55–57)" in docs["items"]
    assert mapping[1] == ["Advocate's Checklist"]
    assert 51 not in mapping
    # First contiguous outer run wins (not the longest): page 17 is kept;
    # later Main Petition islands at 25–26 and 35 are dropped.
    assert mapping[17] == ["Main Petition"]
    assert 25 not in mapping
    assert 26 not in mapping
    assert 35 not in mapping
    assert 4 not in mapping
    assert 54 not in mapping
    assert mapping[20] == ["Record of Proceedings"]
    assert mapping[21] == ["Record of Proceedings"]
    assert 23 not in mapping  # singleton RoP island dropped (longest-run wins)


def test_distinct_index_runs_are_preserved() -> None:
    job = SimpleNamespace(
        result=SimpleNamespace(
            segments=[
                SimpleNamespace(category="Index", pages=[5, 6, 7, 55, 56, 57]),
                SimpleNamespace(category="Main Petition", pages=[10]),
            ]
        )
    )
    mapping = explode_repeating_split_parts(page_parts_from_split(job))
    assert mapping == {
        5: ["Index"],
        6: ["Index"],
        7: ["Index"],
        10: ["Main Petition"],
        55: ["Index"],
        56: ["Index"],
        57: ["Index"],
    }


def test_one_page_can_carry_two_document_parts() -> None:
    job = SimpleNamespace(
        result=SimpleNamespace(
            segments=[
                SimpleNamespace(category="Affidavit", pages=[50]),
                SimpleNamespace(category="Vakalatnama", pages=[50]),
            ]
        )
    )
    mapping = page_parts_from_split(job)
    assert mapping[50] == ["Affidavit", "Vakalatnama"]
    docs = documents_from_page_parts(mapping)
    assert "Affidavit (p. 50)" in docs["items"]
    assert "Memo of Appearance + Vakalatnama (p. 50)" in docs["items"]
    records = build_page_records(
        base_id="abc",
        page_markdown={50: "affidavit then vakalatnama on the same leaf"},
        page_parts=mapping,
    )
    assert records[0]["metadata"]["document_part"] == [
        "Affidavit",
        "Vakalatnama",
    ]


def test_legacy_combined_vakalatnama_expands_to_separate_parts() -> None:
    job = SimpleNamespace(
        result=SimpleNamespace(
            segments=[
                SimpleNamespace(category="Vakalatnama + PoA/BR", pages=[50]),
            ]
        )
    )
    mapping = page_parts_from_split(job)
    assert mapping[50] == ["Vakalatnama", "PoA/BR"]
    docs = documents_from_page_parts(mapping)
    assert docs["items"] == [
        "Memo of Appearance + Vakalatnama (p. 50)",
        "PoA/BR (p. 50)",
    ]


@pytest.mark.asyncio
async def test_split_hard_fails_without_config() -> None:
    with pytest.raises(RuntimeError, match="Split config is missing"):
        await _split_page_parts(
            SimpleNamespace(split=object()),
            file_id="file-1",
            split_config=None,
            filename="petition.pdf",
        )


@pytest.mark.asyncio
async def test_split_sends_file_uuid_not_parse_job_id() -> None:
    created = SimpleNamespace(id="split-job-1")
    completed = SimpleNamespace(
        status="COMPLETED",
        result=SimpleNamespace(
            segments=[SimpleNamespace(category="Main Petition", pages=[1])]
        ),
    )
    split_api = SimpleNamespace(
        create=AsyncMock(return_value=created),
        get=AsyncMock(return_value=completed),
    )
    split_config = SimpleNamespace(
        configuration_id=None,
        categories=[SimpleNamespace(name="Main Petition")],
        model_dump=lambda **_kwargs: {"categories": [{"name": "Main Petition"}]},
    )
    mapping, split_job_id, exchange = await _split_page_parts(
        SimpleNamespace(split=split_api),
        file_id="aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
        split_config=split_config,
        filename="petition.pdf",
    )
    split_api.create.assert_awaited_once()
    kwargs = split_api.create.await_args.kwargs
    assert kwargs["file_input"] == "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    assert mapping == {1: ["Main Petition"]}
    assert split_job_id == "split-job-1"


def test_build_page_records_stamps_document_part() -> None:
    records = build_page_records(
        base_id="abc",
        page_markdown={1: "cover text", 3: "listing proforma columns 6 and 7"},
        metadata={"file_hash": "abc"},
        page_parts={3: "Listing Proforma"},
    )
    by_page = {r["metadata"]["page_start"]: r["metadata"] for r in records}
    assert "document_part" not in by_page[1]
    assert by_page[3]["document_part"] == "Listing Proforma"
    assert "--- from page" not in records[0]["chunk_text"]
    assert "--- from page" not in records[1]["chunk_text"]


def test_page_records_borrow_same_part_neighbours_only() -> None:
    listing_3 = "L3 " + ("a" * 40)
    listing_4 = "L4 " + ("b" * 40)
    petition = "Petition body " + ("c" * 40)
    records = build_page_records(
        base_id="abc",
        page_markdown={
            2: "Cover page heading",
            3: listing_3,
            4: listing_4,
            5: petition,
        },
        page_parts={
            2: "Cover Page",
            3: "Listing Proforma",
            4: "Listing Proforma",
            5: "Main Petition",
        },
    )
    by_page = {r["metadata"]["page_start"]: r for r in records}

    cover = by_page[2]["chunk_text"]
    assert cover == "Cover page heading"
    assert "--- from page" not in cover
    assert by_page[2]["metadata"]["page_end"] == 2

    page3 = by_page[3]["chunk_text"]
    assert page3.startswith(listing_3) or listing_3 in page3
    assert "--- page 4 (overlap) ---" in page3
    assert listing_4[:20] in page3
    assert "Cover page" not in page3
    assert "Petition body" not in page3
    assert by_page[3]["metadata"]["page_start"] == 3
    assert by_page[3]["metadata"]["page_end"] == 4
    assert by_page[3]["metadata"]["pages"] == "3-4"

    page4 = by_page[4]["chunk_text"]
    assert "--- page 3 (overlap) ---" in page4
    assert listing_3[-20:] in page4
    assert "--- page 5 (overlap) ---" not in page4
    assert "Petition body" not in page4
    assert by_page[4]["metadata"]["page_end"] == 4

    page5 = by_page[5]["chunk_text"]
    assert page5 == petition
    assert "--- from page" not in page5


def test_unlabelled_pages_do_not_borrow_neighbours() -> None:
    records = build_page_records(
        base_id="abc",
        page_markdown={1: "first page text", 2: "second page text"},
        page_parts={},
    )
    texts = [r["chunk_text"] for r in records]
    assert texts == ["first page text", "second page text"]


def test_documents_from_split_include_page_spans() -> None:
    docs = documents_from_page_parts(
        {
            3: "Office Report on Limitation",
            4: "Office Report on Limitation",
            50: "Vakalatnama",
        }
    )
    assert docs["count"] == 2
    assert docs["items"][0] == "Office Report on Limitation (pp. 3–4)"
    assert docs["items"][1] == "Memo of Appearance + Vakalatnama (p. 50)"


def test_overlay_split_documents_replaces_index_slang() -> None:
    payload = {
        "data": {
            "petition_type": "SLP_CIVIL",
            "filing_summary": {
                "documents": {"count": 1, "items": ["V/A"]},
            },
        }
    }
    overlay_split_documents(payload, {50: "Vakalatnama"})
    assert "filing_summary" not in payload["data"]
    assert payload["data"]["documents"] == [
        {"name": "Memo of Appearance + Vakalatnama", "start_page": 50, "end_page": 50},
    ]


def test_keep_nearby_scores_drops_far_neighbours() -> None:
    chunks = [
        {"record_id": "a", "score": 0.90},
        {"record_id": "b", "score": 0.88},
        {"record_id": "c", "score": 0.85},
        {"record_id": "d", "score": 0.40},
        {"record_id": "e", "score": 0.12},
    ]
    kept = keep_nearby_scores(chunks, max_n=8)
    assert [c["record_id"] for c in kept] == ["a", "b", "c"]


def test_each_annexure_check_uses_full_budget_and_distinct_annexures() -> None:
    defect = SimpleNamespace(
        defect="Annexures are not true copies",
        requirement="Each Annexure must be a true copy",
        where_to_look=["Check each Annexure for a true copy endorsement."],
        inspect_parts=["Annexures"],
        context_parts=[],
        exclude_parts=None,
        trigger_words="ANNEXURE P; TRUE COPY",
        parent_check_id=None,
    )
    pool = [
        {
            "record_id": f"p{number}",
            "score": 0.99 - number / 100,
            "chunk_kind": "page",
            "page": number,
            "document_part": f"Annexure P-{number}",
            "text": "TRUE COPY" if number != 2 else "ANNEXURE P-2 order",
        }
        for number in range(1, 7)
    ]

    assert max_chunks_for_defect(defect, ceiling=12) == 12
    chosen = select_chunks_for_defect(pool, defect, max_chunks=12)
    assert {chunk["document_part"] for chunk in chosen} == {
        f"Annexure P-{number}" for number in range(1, 7)
    }


def test_vernacular_annexure_check_uses_collection_budget() -> None:
    defect = SimpleNamespace(
        defect="Translations of vernacular documents are not filed",
        requirement="If there are any vernacular documents, translations must be filed",
        where_to_look=["Check the Annexures for any vernacular document."],
        inspect_parts=["Annexures"],
        context_parts=["Index"],
        exclude_parts=None,
        trigger_words=None,
        parent_check_id=None,
    )

    assert max_chunks_for_defect(defect, ceiling=12) == 12


def test_single_annexure_check_keeps_narrow_budget() -> None:
    defect = SimpleNamespace(
        defect="Annexure P-1 heading is missing",
        requirement="Annexure P-1 must have a heading",
        where_to_look=["Check Annexures for the heading."],
        inspect_parts=["Annexures"],
        context_parts=[],
        exclude_parts=None,
        trigger_words=None,
        parent_check_id=None,
    )

    assert max_chunks_for_defect(defect, ceiling=12) == 3


def test_chronology_check_reads_every_available_list_of_dates_page() -> None:
    defect = SimpleNamespace(
        defect="List of dates is not in chronological order",
        requirement="The List of Dates & Events must be in chronological order",
        where_to_look=[
            "List of Dates & Events: inspect every date and event in chronological order."
        ],
        inspect_parts=["List of Dates & Events"],
        context_parts=[],
        exclude_parts=None,
        trigger_words="DATES; EVENTS",
        parent_check_id=None,
    )
    pool = [
        {
            "record_id": f"dates-{page}",
            "score": score,
            "chunk_kind": "page",
            "page": page,
            "document_part": "List of Dates & Events",
            "text": text,
        }
        for page, score, text in (
            (4, 0.99, "DATES EVENTS 01.01.2020 First event"),
            (5, 0.08, "02.01.2020 Second event"),
            (6, 0.07, "03.01.2020 Third event"),
            (7, 0.06, "04.01.2020 Hence the present petition"),
        )
    ]

    assert max_chunks_for_defect(defect, ceiling=12) == 12
    chosen = select_chunks_for_defect(pool, defect, max_chunks=12)

    assert [chunk["page"] for chunk in chosen] == [4, 5, 6, 7]


def test_layout_fallback_supplies_scanned_vakalatnama_when_retrieval_misses_it() -> (
    None
):
    defect = SimpleNamespace(
        inspect_parts=["Vakalatnama"],
        context_parts=[],
        exclude_parts=None,
        where_to_look=["Check the Vakalatnama execution date and signatures."],
    )
    layout = {
        88: {
            "document_part": "Memo of Appearance, Vakalatnama",
            "local_page": 1,
            "words": [
                {"t": "VAKALATNAMA", "line": 1},
                {"t": "Dated", "line": 2},
                {"t": "9", "line": 2},
                {"t": "June", "line": 2},
                {"t": "2024", "line": 2},
            ],
        }
    }

    chunks = _add_layout_fallback_chunks(defect, [], layout=layout, max_chunks=3)

    assert len(chunks) == 1
    assert chunks[0]["page"] == 88
    assert chunks[0]["document_part"] == ["Memo of Appearance", "Vakalatnama"]
    assert "Dated 9 June 2024" in chunks[0]["text"]


def test_complete_retry_uses_all_required_and_context_pages() -> None:
    defect = SimpleNamespace(
        inspect_parts=["Main Petition"],
        context_parts=["Memo of Parties"],
        exclude_parts=None,
        where_to_look=[],
    )
    layout = {
        1: {"document_part": "Main Petition", "markdown": "petition one"},
        2: {"document_part": "Main Petition", "markdown": "petition two"},
        3: {"document_part": "Memo of Parties", "markdown": "party list"},
        4: {"document_part": "Annexure P-1", "markdown": "not required"},
    }

    chunks = _complete_layout_chunks_for_defect(defect, [], layout)

    assert [chunk["page"] for chunk in chunks] == [1, 2, 3]
    assert all(chunk["complete_part_retry"] for chunk in chunks)


def test_complete_evidence_batches_never_drop_oversized_page_text() -> None:
    text = "x" * 130_000
    batches = _complete_evidence_batches(
        [{"page": 7, "document_part": ["Annexures"], "text": text}]
    )
    reconstructed = "".join(
        str(chunk.get("text") or "")
        for batch in batches
        for chunk in batch
        if chunk.get("chunk_kind") != "summary"
    )
    assert reconstructed == text
    assert len(batches) >= 3


def test_complete_batch_aggregation_does_not_publish_a_partial_view() -> None:
    compliant = DefectResponse(
        check_id="D-68",
        status="compliant",
        confidence=0.9,
        summary="This batch complies.",
        observed="This batch complies.",
        conclusion="",
        evidence=[EvidenceRef(page=1, quote="Translated")],
    )
    defect = DefectResponse(
        check_id="D-68",
        status="defect_found",
        confidence=0.95,
        summary="A vernacular passage has no translation.",
        observed="A vernacular passage has no translation.",
        conclusion="The translation is missing.",
        evidence=[EvidenceRef(page=9, quote="मराठी")],
    )
    responses = [compliant, defect]
    assert _complete_batch_outcomes_conflict(responses)
    result = _aggregate_complete_batch_responses(responses)
    assert result.status == "needs_review"

    prompt = _complete_batch_adjudication_prompt(
        SimpleNamespace(
            check_id="D-68",
            requirement="Every vernacular passage must have a translation.",
            ai_note="Compare the complete Annexure collection.",
            where_to_look=[],
        ),
        responses,
    )
    assert "BATCH 1" in prompt
    assert "BATCH 2" in prompt
    assert "does not prove it is absent from the filing" in prompt


def test_complete_batch_aggregation_does_not_publish_legal_gate_status() -> None:
    compliant = DefectResponse(
        check_id="D-324",
        status="compliant",
        confidence=0.9,
        summary="The certificate is present.",
        observed="Certificate inspected.",
        conclusion="The filing satisfies the requirement.",
        evidence=[EvidenceRef(page=35, quote="CERTIFICATE")],
    )
    governed = compliant.model_copy(
        update={
            "status": "rule_verification_pending",
            "summary": "Catalogue authority is pending.",
        }
    )
    result = _aggregate_complete_batch_responses([compliant, governed])
    assert result.status == "needs_review"
    assert result.status != "rule_verification_pending"


def test_layout_fallback_keeps_first_and_last_pages_of_missing_part() -> None:
    defect = SimpleNamespace(
        inspect_parts=["Main Petition"],
        context_parts=[],
        exclude_parts=None,
        where_to_look=["Check the opening cause title and drafting date at the end."],
    )
    layout = {
        page: {
            "document_part": "Main Petition",
            "words": [{"t": text, "line": 1}],
        }
        for page, text in ((12, "CAUSE TITLE"), (13, "BODY"), (28, "DATED PRAYER"))
    }

    chunks = _add_layout_fallback_chunks(defect, [], layout=layout, max_chunks=3)

    assert [chunk["page"] for chunk in chunks] == [12, 28]


def test_certificate_after_the_petition_is_not_replaced_by_the_checklist() -> None:
    defect = SimpleNamespace(
        inspect_parts=["AOR's Certificate"],
        context_parts=[],
        exclude_parts=None,
        where_to_look=["AOR's Certificate: the certificate after the Main Petition."],
        defect="AOR Certificate has not been filed",
        requirement="The AOR Certificate must be filed.",
    )
    layout = {
        1: {
            "document_part": "Advocate's Checklist",
            "text": (
                "ADVOCATE'S CHECK LIST\n"
                "1. Whether the petition is within time YES\n"
                "I hereby declare that I have personally verified the petition\n"
                "Aslam Ahmed\nAdvocate-on-record\nCode 3381"
            ),
        },
        8: {
            "document_part": "Main Petition",
            "text": "MOST RESPECTFULLY SHOWETH\nMAIN PRAYER\nGrant special leave",
        },
        9: {
            "document_part": "Main Petition",
            "text": (
                "IN THE SUPREME COURT OF INDIA\n"
                "CERTIFICATE\n"
                "Certified that the Special Leave Petition is confined only "
                "to the pleadings\nAdvocate-on-Record"
            ),
        },
    }
    checklist = {
        "record_id": "checklist",
        "chunk_kind": "page",
        "page": 1,
        "document_part": "Advocate's Checklist",
        "text": layout[1]["text"],
    }

    chunks = _add_layout_fallback_chunks(
        defect, [checklist], layout=layout, max_chunks=4
    )

    assert [chunk["page"] for chunk in chunks] == [9]
    assert chunks[0]["document_part"] == ["AOR's Certificate"]
    assert "Certified that the Special Leave Petition" in chunks[0]["text"]
    assert "CHECK LIST" not in chunks[0]["text"]


@pytest.mark.asyncio
async def test_missing_aor_certificate_is_a_defect_not_a_checklist_review(
    monkeypatch,
) -> None:
    import extraction_review.scrutiny_workflow as workflow
    from extraction_review.scrutiny.rules import get_catalogue

    async def fail_if_called(**_kwargs: object) -> tuple[DefectResponse, object]:
        raise AssertionError("the model must not review the checklist")

    monkeypatch.setattr(workflow, "call_structured", fail_if_called)
    catalogue = get_catalogue()
    defect = catalogue.defect("D-324")
    layout = {
        1: {
            "document_part": "Advocate's Checklist",
            "text": (
                "ADVOCATE'S CHECK LIST\n1. Whether the petition is within time YES\n"
                "Aslam Ahmed Advocate-on-record Code 3381"
            ),
        },
        2: {
            "document_part": "Main Petition",
            "text": "MOST RESPECTFULLY SHOWETH\nMAIN PRAYER",
        },
        3: {
            "document_part": None,
            "text": "A later note that is not a certificate.",
        },
    }

    finding = await workflow._run_defect(
        defect,
        catalogue=catalogue,
        record={},
        chunks=[],
        filing_type="SLP_CRIMINAL",
        layout=layout,
        model="google/gemini-test",
    )

    assert finding.status == "defect_found"
    assert finding.summary == "The AOR's Certificate is missing from the case file."


@pytest.mark.asyncio
async def test_certificate_page_after_the_petition_is_sent_to_the_check(
    monkeypatch,
) -> None:
    import extraction_review.scrutiny_workflow as workflow
    from extraction_review.scrutiny.rules import get_catalogue
    from extraction_review.scrutiny.schema import LlmUsage

    catalogue = get_catalogue()
    defect = catalogue.defect("D-324")
    layout = {
        1: {
            "document_part": "Advocate's Checklist",
            "text": (
                "ADVOCATE'S CHECK LIST\n1. Whether the petition is within time YES\n"
                "Aslam Ahmed Advocate-on-record Code 3381"
            ),
        },
        8: {
            "document_part": "Main Petition",
            "text": "MOST RESPECTFULLY SHOWETH\nMAIN PRAYER\nGrant special leave",
        },
        9: {
            "document_part": "Main Petition",
            "text": (
                "IN THE SUPREME COURT OF INDIA\nCERTIFICATE\n"
                "Certified that the Special Leave Petition is confined only "
                "to the pleadings\nAdvocate-on-Record"
            ),
        },
    }
    chunks = workflow._add_layout_fallback_chunks(
        defect,
        [
            {
                "record_id": "checklist",
                "chunk_kind": "page",
                "page": 1,
                "document_part": "Advocate's Checklist",
                "text": layout[1]["text"],
            }
        ],
        layout=layout,
        max_chunks=4,
    )
    prompts: list[str] = []

    async def call(**kwargs: object) -> tuple[DefectResponse, LlmUsage]:
        prompts.append(str(kwargs["user_prompt"]))
        return (
            DefectResponse(
                check_id="D-324",
                status="compliant",
                confidence=0.9,
                summary="The certificate is filed.",
                observed="The certificate says the petition is confined to the pleadings.",
                conclusion="The certificate is filed.",
                evidence=[
                    EvidenceRef(
                        chunk_id="c1",
                        quote="Certified that the Special Leave Petition is confined only to the pleadings",
                    )
                ],
                evidence_request={"action": "none"},
            ),
            LlmUsage(calls=1),
        )

    monkeypatch.setattr(workflow, "call_structured", call)
    finding = await workflow._run_defect(
        defect,
        catalogue=catalogue,
        record={},
        chunks=chunks,
        filing_type="SLP_CRIMINAL",
        layout=layout,
        model="google/gemini-test",
    )

    assert prompts
    assert "Certified that the Special Leave Petition is confined" in prompts[0]
    assert "CHECK LIST" not in prompts[0]
    assert finding.summary != "The AOR's Certificate is missing from the case file."


def test_layout_fallback_reserves_explicit_petition_paragraph_page() -> None:
    defect = SimpleNamespace(
        defect="Paragraph 3 declaration is missing",
        requirement=(
            "Paragraph 3 must contain a declaration in terms of Rule 3(2) "
            "about an earlier petition"
        ),
        inspect_parts=["Main Petition"],
        context_parts=[],
        exclude_parts=None,
        where_to_look=[
            "Check Paragraph 3, 'DECLARATION IN TERMS OF RULE 3(2)' of the SLP."
        ],
    )
    layout = {
        page: {
            "document_part": "Main Petition",
            "words": [{"t": text, "line": 1}],
        }
        for page, text in (
            (74, "SPECIAL LEAVE PETITION"),
            (80, "3. DECLARATION IN TERMS OF RULE 3(2) no earlier petition filed"),
            (82, "DRAWN ON 23.10.2024"),
        )
    }

    chunks = _add_layout_fallback_chunks(defect, [], layout=layout, max_chunks=3)

    assert [chunk["page"] for chunk in chunks] == [74, 80, 82]
    assert "no earlier petition filed" in chunks[1]["text"]


def test_layout_fallback_reads_paragraph_one_after_showeth_page() -> None:
    defect = SimpleNamespace(
        defect="Paragraph 1 omits impugned-order particulars",
        requirement="Paragraph 1 must identify the order under challenge",
        inspect_parts=["Main Petition"],
        context_parts=[],
        exclude_parts=None,
        where_to_look=[
            'Paragraph 1 below "MOST RESPECTFULLY SHOWETH" in the Main Petition.'
        ],
    )
    layout = {
        page: {
            "document_part": "Main Petition",
            "words": [
                {"t": token, "line": line}
                for line, token in enumerate(text.split("\n"), start=1)
            ],
        }
        for page, text in (
            (10, "PETITIONERS\n1. A party named in the cause title"),
            (11, "MOST RESPECTFULLY SHOWETH"),
            (
                12,
                (
                    "1. This petition challenges the order dated 01.01.2024 "
                    "passed by the High Court in W.P. No. 10 of 2024 dismissing the case"
                ),
            ),
            (15, "MAIN PRAYER"),
        )
    }

    chunks = _add_layout_fallback_chunks(defect, [], layout=layout, max_chunks=3)

    assert 12 in {chunk["page"] for chunk in chunks}
    paragraph = next(chunk for chunk in chunks if chunk["page"] == 12)
    assert "challenges the order" in paragraph["text"]


def test_layout_fallback_reads_all_list_of_dates_pages() -> None:
    defect = SimpleNamespace(
        defect="List of dates is not in chronological order",
        requirement="The List of Dates & Events must be in chronological order",
        inspect_parts=["List of Dates & Events"],
        context_parts=[],
        exclude_parts=None,
        where_to_look=[
            "List of Dates & Events: inspect every date and event in chronological order."
        ],
    )
    layout = {
        page: {
            "document_part": "List of Dates & Events",
            "words": [{"t": f"DATE PAGE {page}", "line": 1}],
        }
        for page in range(4, 8)
    }

    chunks = _add_layout_fallback_chunks(defect, [], layout=layout, max_chunks=12)

    assert [chunk["page"] for chunk in chunks] == [4, 5, 6, 7]


def test_exhaustive_check_is_complete_only_after_every_target_page_is_reviewed() -> (
    None
):
    defect = SimpleNamespace(
        defect="List of dates is not in chronological order",
        requirement="Every date must be reviewed in chronological order",
        inspect_parts=["List of Dates & Events"],
        context_parts=[],
        exclude_parts=None,
        where_to_look=["Inspect every date in the List of Dates & Events."],
        trigger_words="DATES; EVENTS",
    )
    layout = {
        page: {
            "document_part": "List of Dates & Events",
            "words": [{"t": f"DATE {page}", "line": 1}],
        }
        for page in (4, 5, 6)
    }
    partial = [
        {
            "chunk_kind": "page",
            "page": page,
            "document_part": "List of Dates & Events",
            "text": f"DATE {page}",
        }
        for page in (4, 6)
    ]
    complete = [
        *partial,
        {
            "chunk_kind": "page",
            "page": 5,
            "document_part": "List of Dates & Events",
            "text": "DATE 5",
        },
    ]

    assert not _retrieval_evidence_complete(defect, partial, layout)
    assert _retrieval_evidence_complete(defect, complete, layout)


def test_absent_optional_inspect_target_is_not_an_incomplete_retrieval() -> None:
    defect = _scrutiny_row(
        check_id="D-180",
        defect="Certified copy or matching exemption route is not filed",
        requirement=(
            "The Impugned Order must be certified, or an Application for "
            "exemption must accompany its true copy."
        ),
        inspect_parts=["Impugned Order", "Application"],
    )
    layout = {
        10: {"document_part": "Impugned Order", "words": [{"t": "CERTIFIED"}]},
        11: {"document_part": "Impugned Order", "words": [{"t": "SEAL"}]},
    }
    chunks = [
        {
            "chunk_kind": "page",
            "page": page,
            "document_part": "Impugned Order",
            "text": text,
        }
        for page, text in ((10, "CERTIFIED"), (11, "SEAL"))
    ]

    assert _retrieval_evidence_complete(defect, chunks, layout)
    response = DefectResponse(
        check_id="D-180",
        status="defect_found",
        confidence=0.98,
        summary="The available order fails the requirement.",
        observed="The order lacks the required endorsement.",
        conclusion="The filing is defective.",
        evidence=[EvidenceRef(page=10, quote="CERTIFIED")],
    )
    assert apply_retrieval_policy(defect, response, chunks, layout).status == (
        "defect_found"
    )


def test_exact_signature_anchor_adds_same_part_neighbors_without_crossing_boundary() -> (
    None
):
    defect = SimpleNamespace(
        defect="The execution date is missing",
        requirement="The Vakalatnama must contain the execution date and signature",
        inspect_parts=["Vakalatnama"],
        context_parts=[],
        exclude_parts=None,
        where_to_look=["Check the signing block at the end of the Vakalatnama."],
        trigger_words="Dated this; Sd/-",
    )
    layout = {
        10: {
            "document_part": "Vakalatnama",
            "words": [{"t": "AUTHORIZATION", "line": 1}],
        },
        11: {
            "document_part": "Vakalatnama",
            "words": [{"t": "Dated this 9 June 2024", "line": 1}],
        },
        12: {
            "document_part": "Vakalatnama",
            "words": [{"t": "Sd/- PETITIONER", "line": 1}],
        },
        13: {
            "document_part": "Filing Memo",
            "words": [{"t": "Dated this 10 June 2024", "line": 1}],
        },
    }

    chunks = _add_layout_fallback_chunks(defect, [], layout=layout, max_chunks=3)

    assert [chunk["page"] for chunk in chunks] == [10, 11, 12]
    assert all(chunk["document_part"] == ["Vakalatnama"] for chunk in chunks)


def test_layout_fallback_reserves_main_prayer_page() -> None:
    defect = SimpleNamespace(
        defect="Main prayer is missing",
        requirement="Paragraph 7 must clearly set out the main prayer",
        inspect_parts=["Main Petition"],
        context_parts=[],
        exclude_parts=None,
        where_to_look=["Check Paragraph 7, Main Prayer of the SLP."],
    )
    layout = {
        page: {
            "document_part": "Main Petition",
            "words": [{"t": text, "line": 1}],
        }
        for page, text in (
            (74, "SPECIAL LEAVE PETITION"),
            (81, "7. MAIN PRAYER grant special leave to appeal"),
            (82, "DRAWN ON 23.10.2024"),
        )
    }

    chunks = _add_layout_fallback_chunks(defect, [], layout=layout, max_chunks=3)

    assert [chunk["page"] for chunk in chunks] == [74, 81, 82]


def test_layout_fallback_finds_misnumbered_declaration_heading() -> None:
    defect = SimpleNamespace(
        defect="Paragraph 4 true-copy declaration is missing",
        requirement="Paragraph 4 must contain a declaration in terms of Rule 5",
        inspect_parts=["Main Petition"],
        context_parts=[],
        exclude_parts=None,
        where_to_look=["Check Paragraph 4, Declaration in terms of Rule 5."],
    )
    layout = {
        page: {
            "document_part": "Main Petition",
            "words": [{"t": text, "line": 1}],
        }
        for page, text in (
            (74, "4. Respondent No. 4"),
            (80, "4. DECLARATION IN TERMS OF RULE 105 annexures chronological"),
            (82, "DRAWN ON 23.10.2024"),
        )
    }

    chunks = _add_layout_fallback_chunks(defect, [], layout=layout, max_chunks=3)

    assert 80 in {chunk["page"] for chunk in chunks}


def test_layout_fallback_covers_each_annexure_and_its_last_page() -> None:
    defect = SimpleNamespace(
        defect="Annexures are not true copies",
        requirement="Each Annexure must be a true copy",
        inspect_parts=["Annexures"],
        context_parts=[],
        exclude_parts=None,
        where_to_look=["Check each Annexure for a true copy certification."],
    )
    layout = {
        page: {
            "document_part": label,
            "words": [{"t": text, "line": 1}],
        }
        for page, label, text in (
            (10, "Annexure P-1", "P1 OPEN"),
            (11, "Annexure P-1", "P1 END"),
            (20, "Annexure P-2", "P2 OPEN"),
            (21, "Annexure P-2", "P2 TRUE COPY"),
            (30, "Annexure P-3", "P3 OPEN"),
            (31, "Annexure P-3", "P3 TRUE COPY"),
        )
    }

    chunks = _add_layout_fallback_chunks(defect, [], layout=layout, max_chunks=6)

    assert [chunk["page"] for chunk in chunks] == [10, 11, 20, 21, 30, 31]
    # Certification checks must see the end of every Annexure, not only the
    # first caption page selected by semantic search.
    assert {11, 21, 31}.issubset({chunk["page"] for chunk in chunks})


def test_layout_boundaries_replace_incomplete_semantic_excerpt_set() -> None:
    defect = SimpleNamespace(
        defect="The drafting date is missing",
        requirement="The drafting date must appear at the end of the petition",
        inspect_parts=["Main Petition"],
        context_parts=[],
        exclude_parts=None,
        where_to_look=["Check the date of drafting below the prayer."],
    )
    retrieved = [
        {
            "record_id": "semantic-middle",
            "chunk_kind": "page",
            "page": 18,
            "document_part": "Main Petition",
            "text": "A middle ground paragraph",
        }
    ]
    layout = {
        page: {
            "document_part": "Main Petition",
            "words": [{"t": text, "line": 1}],
        }
        for page, text in ((12, "CAUSE TITLE"), (18, "BODY"), (28, "DATED PRAYER"))
    }

    chunks = _add_layout_fallback_chunks(defect, retrieved, layout=layout, max_chunks=3)

    assert [chunk["page"] for chunk in chunks] == [12, 18, 28]
    assert any(chunk["text"] == "DATED PRAYER" for chunk in chunks)


def test_main_petition_check_uses_petition_affidavit_not_application_affidavit() -> (
    None
):
    defect = SimpleNamespace(
        defect="The petition affidavit omits required particulars",
        requirement="The affidavit supporting the Main Petition must be complete",
        inspect_parts=["Main Petition", "Affidavit"],
        context_parts=[],
        exclude_parts=None,
        where_to_look=["Check the Affidavit filed after the Main Petition."],
    )
    layout = {
        12: {"document_part": "Main Petition", "words": [{"t": "OPEN", "line": 1}]},
        28: {"document_part": "Main Petition", "words": [{"t": "PRAYER", "line": 1}]},
        29: {"document_part": "Affidavit", "words": [{"t": "PETITION", "line": 1}]},
        30: {"document_part": "Affidavit", "words": [{"t": "VERIFY", "line": 1}]},
        82: {"document_part": "Application 1", "words": [{"t": "I.A.", "line": 1}]},
        85: {"document_part": "Affidavit", "words": [{"t": "APPLICATION", "line": 1}]},
        86: {"document_part": "Affidavit", "words": [{"t": "VERIFY", "line": 1}]},
    }

    chunks = _add_layout_fallback_chunks(defect, [], layout=layout, max_chunks=6)
    affidavit_pages = [
        chunk["page"] for chunk in chunks if "Affidavit" in chunk["document_part"]
    ]

    assert affidavit_pages == [29, 30]


def test_common_index_pagination_check_reads_all_index_pages() -> None:
    defect = SimpleNamespace(
        defect="The common index lacks running pagination",
        requirement="The paper book shall have one common index with pagination",
        where_to_look=["Check the Index and its page numbers."],
        inspect_parts=["Index"],
        context_parts=["Application"],
        exclude_parts=None,
        trigger_words=None,
        parent_check_id=None,
    )
    pool = [
        {
            "record_id": f"index-{page}",
            "score": score,
            "chunk_kind": "page",
            "page": page,
            "document_part": "Index",
            "text": text,
        }
        for page, score, text in (
            (3, 0.99, "INDEX PART I PAGE NO"),
            (4, 0.20, "ANNEXURE P-1 32-81"),
            (5, 0.10, "FILING MEMO 304 VAKALATNAMA 305-306"),
        )
    ]

    assert max_chunks_for_defect(defect, ceiling=12) == 12
    chosen = select_chunks_for_defect(pool, defect, max_chunks=12)
    assert [chunk["page"] for chunk in chosen] == [3, 4, 5]


def test_split_nicknames_come_from_config_not_a_python_map() -> None:
    assert "Vakalatnama" in parts_named_in_text("Go to the V/A")
    assert "Office Report on Limitation" in parts_named_in_text(
        "Go to the O/R on Limitation"
    )
    assert "Listing Proforma" in parts_named_in_text(
        "Check the Proforma for First Listing"
    )


def test_visual_requirement_ignores_generic_need_review_boilerplate() -> None:
    defect = SimpleNamespace(
        defect="A required paragraph is absent",
        requirement="The paragraph must be present.",
        requirement_ai=None,
        ai_note=(
            "SCOPE\nApply globally.\n\n"
            "TEST\nCheck whether paragraph 1A exists.\n\n"
            "EVIDENCE\nRead the complete petition text.\n\n"
            "DECISION\nNEED REVIEW: use only when genuinely illegible after visual inspection.\n\n"
            "GUARDRAILS\nDo not infer absence from a failed search.\n\n"
            "RECORD\nRecord the decisive quotation."
        ),
    )

    assert not _defect_requires_visual_evidence(defect)


def test_visual_requirement_uses_substantive_signature_instruction() -> None:
    defect = SimpleNamespace(
        defect="The affidavit is unsigned",
        requirement="The affidavit must bear the deponent's signature.",
        requirement_ai=None,
        ai_note=(
            "SCOPE\nApply globally.\n\n"
            "TEST\nInspect the deponent signature.\n\n"
            "EVIDENCE\nUse the rendered signature block.\n\n"
            "DECISION\nReturn Defect when absent.\n\n"
            "GUARDRAILS\nOCR silence is not absence.\n\n"
            "RECORD\nRecord the visual region."
        ),
    )

    assert _defect_requires_visual_evidence(defect)


def test_configured_nonvisual_mode_overrides_visual_wording() -> None:
    defect = SimpleNamespace(
        defect="Compare two dates",
        requirement="Compare the visibly printed dates.",
        requirement_ai=None,
        ai_note="TEST\nInspect both visible dates on the rendered pages.",
        evaluation_config={"modes": ["comparison"]},
    )

    assert not _defect_requires_visual_evidence(defect)


def test_explicit_standard_mode_overrides_visual_wording() -> None:
    defect = SimpleNamespace(
        defect="The affidavit is unsigned",
        requirement="The affidavit must bear the visibly printed deponent name.",
        requirement_ai=None,
        ai_note="TEST\nRead the rendered signature wording.",
        evaluation_config={"modes": ["standard"]},
    )

    assert not _defect_requires_visual_evidence(defect)


def test_empty_legacy_modes_keep_visual_inference_until_rule_is_configured() -> None:
    defect = SimpleNamespace(
        defect="The affidavit is unsigned",
        requirement="The affidavit must bear the deponent's signature.",
        requirement_ai=None,
        ai_note="TEST\nInspect the deponent signature on the rendered page.",
        evaluation_config={"modes": []},
    )

    assert _defect_requires_visual_evidence(defect)


def test_visual_page_quality_is_kept_without_an_ink_mark() -> None:
    assert _usable_visual_detection(
        {
            "status": "ok",
            "pages": [12],
            "marks": [],
            "quality_assessments": [{"page": 12, "readable": True, "confidence": 0.98}],
        }
    )
    assert _usable_visual_detection(
        {
            "status": "ok",
            "field_assessments": [
                {"page": 12, "field": "execution_date", "value_present": False}
            ],
        }
    )
    assert not _usable_visual_detection({"status": "ok", "marks": []})
    assert not _usable_visual_detection({"status": "error", "pages": [12]})


def test_visual_coverage_rejects_a_capped_page_plan() -> None:
    visual = {
        "status": "ok",
        "pages": [12, 13, 14, 15],
        "targets": [{"page": page} for page in (12, 13, 14, 15)],
        "incomplete_check_ids": ["D-81"],
        "failures": [],
    }
    assert not _visual_evidence_complete("D-81", visual)
    assert _visual_evidence_complete("D-83", visual)


def test_low_confidence_defect_becomes_needs_review() -> None:
    weak = DefectResponse(
        check_id="D003",
        status="defect_found",
        confidence=0.4,
        summary="Looks missing but the quote is thin.",
        reasoning="Partial match only.",
        evidence=[],
    )
    gated = apply_status_policy(weak)
    assert gated.status == "needs_review"
    assert gated.gap == "low_confidence"
    assert review_reason_for_response(gated) == (
        "The document reading is only 40% certain, below the 60% needed to decide."
    )


def test_low_confidence_grounded_failed_element_stays_defect() -> None:
    response = DefectResponse(
        check_id="D003",
        status="defect_found",
        confidence=0.4,
        summary="The verification day is blank.",
        observed="The verification clause shows an empty day field.",
        elements=[
            ElementFinding(
                name="verification day",
                state="missing",
                detail="The day field is blank.",
            )
        ],
        evidence=[EvidenceRef(page=2, quote="Verified on this ___ day of March")],
    )

    assert apply_status_policy(response).status == "defect_found"


def test_element_contract_promotes_decisive_review_to_defect() -> None:
    response = DefectResponse(
        check_id="D119",
        status="needs_review",
        confidence=0.55,
        summary="The verification date requires review.",
        gap="low_confidence",
        elements=[
            ElementFinding(
                name="verification day",
                state="missing",
                detail="The complete clause leaves the day blank.",
            )
        ],
        evidence=[EvidenceRef(page=2, quote="Verified on this ___ day of March")],
    )

    decided = apply_element_status_contract_policy(
        response,
        scope_complete=True,
    )

    assert decided.status == "defect_found"
    assert decided.gap is None
    assert decided.review_reason == ""


def test_element_contract_keeps_real_visual_uncertainty_in_review() -> None:
    response = DefectResponse(
        check_id="D119",
        status="needs_review",
        confidence=0.7,
        summary="The handwritten day cannot be read.",
        gap="unreadable",
        elements=[
            ElementFinding(
                name="verification day",
                state="incomplete",
                detail="Ink obscures the day.",
            )
        ],
        evidence=[EvidenceRef(page=2, quote="Verified on this [ink] day of March")],
    )

    decided = apply_element_status_contract_policy(
        response,
        scope_complete=True,
        visual_required=True,
        visual_complete=False,
    )

    assert decided.status == "needs_review"
    assert decided.gap == "unreadable"


def test_element_contract_rejects_compliance_with_failed_element() -> None:
    response = DefectResponse(
        check_id="D077",
        status="compliant",
        confidence=0.9,
        summary="The affidavit complies.",
        elements=[
            ElementFinding(
                name="source of knowledge",
                state="incomplete",
                detail="The statement relies on another petitioner's belief.",
            )
        ],
        evidence=[
            EvidenceRef(
                page=2,
                quote="authorised to affirm this affidavit on behalf of petitioner No. 2",
            )
        ],
    )

    decided = apply_element_status_contract_policy(
        response,
        scope_complete=True,
    )

    assert decided.status == "defect_found"


def test_element_contract_does_not_promote_ocr_failure_without_required_visual() -> (
    None
):
    response = DefectResponse(
        check_id="D058",
        status="compliant",
        confidence=0.9,
        summary="The index complies.",
        elements=[
            ElementFinding(
                name="running pagination",
                state="incomplete",
                detail="OCR reads the folio as 11 rather than 111.",
            )
        ],
        evidence=[EvidenceRef(page=4, quote="11")],
    )

    decided = apply_element_status_contract_policy(
        response,
        scope_complete=True,
        visual_required=True,
        visual_complete=False,
    )

    assert decided.status == "needs_review"
    assert decided.gap == "unreadable"


def test_high_score_review_does_not_claim_score_is_below_threshold() -> None:
    response = DefectResponse(
        check_id="D077",
        status="needs_review",
        confidence=0.9,
        summary="The evidence requires manual review.",
        observed="The relevant affidavit page was not available.",
        gap="low_confidence",
        evidence=[],
    )

    reason = review_reason_for_response(response)

    assert reason == "The result is too uncertain to mark Defect or Compliant."


def test_review_reason_states_only_the_core_problem() -> None:
    response = DefectResponse(
        check_id="D068",
        status="needs_review",
        confidence=0.8,
        summary="The signature needs review.",
        gap="unreadable",
        gap_detail="OCR excerpt for the signature field is unclear",
        evidence=[],
    )

    reason = review_reason_for_response(response)

    assert reason == "Extracted text for the signature field is unclear."


def test_specific_model_review_reason_is_used_without_a_second_llm_call() -> None:
    response = DefectResponse(
        check_id="D068",
        status="needs_review",
        confidence=0.82,
        summary="The signature area is obscured.",
        gap="unreadable",
        gap_detail="A dark stamp covers the executant signature area",
        review_reason=(
            "A dark stamp covers the executant signature area in the Vakalatnama, "
            "so it is unclear whether a signature is present underneath it. This "
            "prevents a safe Defect or Compliant decision; please inspect the "
            "original signature area."
        ),
        evidence=[],
    )

    reason = review_reason_for_response(response)

    assert reason == (
        "A dark stamp covers the executant signature area in the Vakalatnama, "
        "so it is unclear whether a signature is present underneath it."
    )


def test_verbose_model_review_reason_keeps_only_the_core_sentence() -> None:
    response = DefectResponse(
        check_id="D068",
        status="needs_review",
        confidence=0.82,
        summary="The signature area is obscured.",
        gap="unreadable",
        review_reason=(
            "A dark stamp covers the signature area in the Vakalatnama. "
            "The extracted text does not resolve whether a signature is underneath. "
            "This uncertainty prevents a reliable decision. "
            "Please inspect the original signature area."
        ),
        evidence=[],
    )

    reason = review_reason_for_response(response)

    assert reason == (
        "The extracted text does not resolve whether a signature is underneath."
    )
    assert len(reason.split()) <= 25


def test_review_reason_drops_inventory_and_keeps_the_missing_source() -> None:
    response = DefectResponse(
        check_id="D-64",
        status="needs_review",
        confidence=0.91,
        summary="Affidavit compliance cannot be determined.",
        gap="ambiguous",
        review_reason=(
            "The Affidavit contains verification, a notary seal, an identifier, "
            "and references to dates, annexures, and applications, but the "
            "governing current Rule or Registry direction is not available. "
            "Check the current source for this proceeding and filing mode to "
            "determine which details are mandatory and whether."
        ),
        evidence=[],
    )

    assert review_reason_for_response(response) == (
        "The governing current Rule or Registry direction is not available."
    )


def test_conflict_review_reason_states_the_fact_not_the_mark_label() -> None:
    response = DefectResponse(
        check_id="D-116",
        status="needs_review",
        confidence=0.59,
        summary="Needs review because the available evidence does not safely prove this defect.",
        observed=(
            "The Memo of Appearance bears the Advocate’s signature, but the "
            '"Dated" line is blank. It therefore does not state the date of '
            "execution or signing."
        ),
        gap="conflict",
        gap_detail="Vakalatnama: Petitioner(s); Vakalatnama: Yours faithfully",
        review_reason="Vakalatnama: Petitioner(s); Vakalatnama: Yours faithfully.",
        evidence=[],
    )

    assert review_reason_for_response(response) == (
        'The "Dated" line is blank. The conflicting readings have not been '
        "identified precisely; confirm the disputed field on the original page."
    )


def test_clear_court_name_mismatch_is_defect_not_need_review() -> None:
    defect = _scrutiny_row(
        defect="The cause title does not correctly identify the challenged court",
        requirement=(
            "The court named in the Main Petition must match the court that passed "
            "the Impugned Order."
        ),
    )
    response = DefectResponse(
        check_id=defect.check_id,
        status="needs_review",
        confidence=0.85,
        summary="The court names require review.",
        observed=(
            "The Main Petition names the High Court of Maharashtra, while the "
            "Impugned Order names the Delhi High Court."
        ),
        gap="conflict",
        gap_detail="The court name in the Main Petition does not match the order",
        review_reason=(
            "The Main Petition names Maharashtra while the Impugned Order names "
            "Delhi. Please compare the two court names."
        ),
        evidence=[
            EvidenceRef(page=1, quote="High Court of Maharashtra at Aurangabad"),
            EvidenceRef(page=9, quote="IN THE HIGH COURT OF DELHI AT NEW DELHI"),
        ],
    )

    decided = apply_internal_contradiction_policy(defect, response)

    assert decided.status == "defect_found"
    assert decided.gap is None
    assert decided.review_reason == ""


def test_generic_model_review_reason_uses_the_safe_specific_fallback() -> None:
    response = DefectResponse(
        check_id="D068",
        status="needs_review",
        confidence=0.8,
        summary="The signature needs review.",
        gap="unreadable",
        gap_detail="The executant signature is faint",
        review_reason="Manual verification is required.",
        evidence=[],
    )

    reason = review_reason_for_response(response)

    assert reason == "The executant signature is faint."


def test_confident_defect_stays_defect_found() -> None:
    strong = DefectResponse(
        check_id="D003",
        status="defect_found",
        confidence=0.9,
        summary="The required declaration is not in the filing.",
        reasoning="Searched the affidavit excerpts; it is not there.",
        evidence=[],
    )
    assert apply_status_policy(strong).status == "defect_found"


def test_ungrounded_defect_is_not_published() -> None:
    response = DefectResponse(
        check_id="D003",
        status="defect_found",
        confidence=0.95,
        summary="The required endorsement is missing.",
        reasoning="Search did not find it.",
        evidence=[],
    )
    gated = apply_grounded_defect_policy(response)
    assert gated.status == "needs_review"
    assert gated.gap == "element_page_not_in_excerpts"
    assert "No filing-page quotation was grounded" in gated.gap_detail


def test_grounded_blank_field_can_remain_a_defect() -> None:
    response = DefectResponse(
        check_id="D003",
        status="defect_found",
        confidence=0.95,
        summary="The filing date field is blank.",
        reasoning="The filing date label is followed by an empty line.",
        evidence=[EvidenceRef(page=12, quote="Filed on: __________")],
    )
    assert apply_grounded_defect_policy(response).status == "defect_found"


def test_comparison_operands_require_exact_grounded_sources() -> None:
    defect = SimpleNamespace(
        evaluation_config={
            "modes": ["comparison"],
            "comparison": {
                "operands": [
                    {
                        "id": "order_date",
                        "source_document": "Impugned Order",
                        "field": "order_date",
                        "required": True,
                    },
                    {
                        "id": "petition_order_date",
                        "source_document": "Main Petition",
                        "field": "order_date",
                        "required": True,
                    },
                ]
            },
        }
    )
    response = DefectResponse(
        check_id="D-94",
        status="defect_found",
        confidence=0.93,
        summary="The two order dates differ.",
        observed="The two order dates differ.",
        conclusion="The particulars do not match.",
        comparison_result="failed",
        evidence=[
            EvidenceRef(
                chunk_id="c1",
                page=2,
                quote="Order dated 01.01.2026",
                operand_id="order_date",
            )
        ],
    )
    gated = apply_comparison_operand_policy(
        defect,
        response,
        {
            2: {"document_part": "Impugned Order"},
            8: {"document_part": "Main Petition"},
        },
        [{"excerpt_id": "c1", "document_part": "Impugned Order"}],
    )

    assert gated.status == "needs_review"
    assert gated.observed == "The two order dates differ."
    assert "order date from Main Petition" in (gated.review_reason or "")


def test_comparison_operands_accept_each_configured_source() -> None:
    defect = SimpleNamespace(
        evaluation_config={
            "modes": ["comparison"],
            "comparison": {
                "operands": [
                    {
                        "id": "order_date",
                        "source_document": "Impugned Order",
                        "field": "order_date",
                        "required": True,
                    },
                    {
                        "id": "petition_order_date",
                        "source_document": "Main Petition",
                        "field": "order_date",
                        "required": True,
                    },
                ]
            },
        }
    )
    response = DefectResponse(
        check_id="D-94",
        status="compliant",
        confidence=0.9,
        summary="The two order dates match.",
        comparison_result="passed",
        evidence=[
            EvidenceRef(
                chunk_id="c1",
                page=2,
                quote="Order dated 01.01.2026",
                operand_id="order_date",
            ),
            EvidenceRef(
                chunk_id="c2",
                page=8,
                quote="Impugned order dated 01.01.2026",
                operand_id="petition_order_date",
            ),
        ],
    )
    gated = apply_comparison_operand_policy(
        defect,
        response,
        {
            2: {"document_part": "Impugned Order"},
            8: {"document_part": "Main Petition"},
        },
        [
            {
                "excerpt_id": "c1",
                "document_part": "Impugned Order",
                "page": 2,
                "text": "Order dated 01.01.2026",
            },
            {
                "excerpt_id": "c2",
                "document_part": "Main Petition",
                "page": 8,
                "text": "Impugned order dated 01.01.2026",
            },
        ],
    )

    assert gated.status == "compliant"


def test_comparison_result_enforces_configured_outcome() -> None:
    defect = SimpleNamespace(
        evaluation_config={
            "modes": ["comparison"],
            "comparison": {
                "operands": [
                    {
                        "id": "left_value",
                        "source_document": "Main Petition",
                        "field": "case_number",
                    },
                    {
                        "id": "right_value",
                        "source_document": "Affidavit",
                        "field": "case_number",
                    },
                ],
                "outcomes": {
                    "on_missing": "needs_review",
                    "on_pass": "compliant",
                    "on_fail": "defect_found",
                },
            },
        }
    )
    response = DefectResponse(
        check_id="D-125",
        status="compliant",
        confidence=0.9,
        summary="The case numbers differ.",
        comparison_result="failed",
        evidence=[
            EvidenceRef(
                chunk_id="c1",
                page=1,
                quote="SLP (C) 10/2026",
                operand_id="left_value",
            ),
            EvidenceRef(
                chunk_id="c2",
                page=2,
                quote="SLP (C) 11/2026",
                operand_id="right_value",
            ),
        ],
    )

    gated = apply_comparison_operand_policy(
        defect,
        response,
        {
            1: {"document_part": "Main Petition"},
            2: {"document_part": "Affidavit"},
        },
        [
            {
                "excerpt_id": "c1",
                "document_part": "Main Petition",
                "page": 1,
                "text": "SLP (C) 10/2026",
            },
            {
                "excerpt_id": "c2",
                "document_part": "Affidavit",
                "page": 2,
                "text": "SLP (C) 11/2026",
            },
        ],
    )

    assert gated.status == "defect_found"


def test_positive_visual_mark_routes_ocr_absence_to_review() -> None:
    defect = SimpleNamespace(
        defect="The affidavit contains a blank date",
        requirement="The affidavit date must be filled",
        inspect_parts=["Affidavit"],
    )
    response = DefectResponse(
        check_id="D-119",
        status="defect_found",
        confidence=0.95,
        summary="The date is blank.",
        reasoning="OCR shows a blank verification date.",
        evidence=[EvidenceRef(page=20, quote="Verified on this ___ day")],
    )
    gated = apply_visual_conflict_policy(
        defect,
        response,
        {
            "marks": [
                {
                    "document_type": "Affidavit",
                    "marking_type": "handwritten_field_value",
                    "associated_label": "verification date",
                    "visible_text": "05 JUN 2026",
                }
            ]
        },
    )
    assert gated.status == "needs_review"
    assert gated.gap == "conflict"
    assert "05 JUN 2026" in gated.gap_detail


def test_d81_legibility_is_not_published_without_page_quality_evidence() -> None:
    defect = SimpleNamespace(check_id="D-81")
    response = DefectResponse(
        check_id="D-81",
        status="defect_found",
        confidence=0.95,
        summary="Annexure P-5 is dim.",
        reasoning="The OCR text appears incomplete.",
        evidence=[EvidenceRef(page=84, quote="Annexure P-5")],
    )

    gated = apply_evidence_capability_policy(defect, response, {"marks": []})

    assert gated.status == "needs_review"
    assert gated.confidence < 0.6
    assert gated.evidence == []
    assert "no page-quality assessment" in gated.reasoning


def test_d93_present_party_section_cannot_be_reported_as_not_filed() -> None:
    defect = SimpleNamespace(check_id="D-93")
    response = DefectResponse(
        check_id="D-93",
        status="defect_found",
        confidence=0.95,
        summary="Memo of parties not filed.",
        reasoning="The petitioner address is incomplete.",
        evidence=[EvidenceRef(page=3, quote="Col. Pawan Kumar ... Petitioner")],
    )
    chunks = [
        {
            "chunk_kind": "page",
            "page": 3,
            "document_part": "Main Petition",
            "text": "IN THE MATTER OF Col. Pawan Kumar ... Petitioner Versus State ... Respondent",
        }
    ]

    decided = apply_presence_only_policy(defect, response, chunks, None)

    assert decided.status == "compliant"
    assert decided.confidence == 0.95
    assert "assessed separately under D-63" in decided.reasoning


def test_d74_filed_memo_cannot_fail_for_cause_title_or_case_number() -> None:
    defect = SimpleNamespace(check_id="D-74")
    response = DefectResponse(
        check_id="D-74",
        status="defect_found",
        confidence=0.97,
        summary="Memo of Appearance has the wrong cause title.",
        reasoning="The case number does not match the Main Petition.",
        evidence=[EvidenceRef(page=42, quote="MEMO OF APPEARANCE")],
    )
    layout = {
        42: {
            "document_part": "Memo of Appearance + Vakalatnama",
            "words": [{"t": "MEMO"}, {"t": "OF"}, {"t": "APPEARANCE"}],
        }
    }

    decided = apply_presence_only_policy(defect, response, [], layout)

    assert decided.status == "compliant"
    assert decided.confidence == 0.97
    assert decided.gap is None
    assert "cause-title, case-number, format and content" in decided.reasoning


def test_d74_vakalatnama_alone_does_not_prove_memo_is_filed() -> None:
    defect = SimpleNamespace(check_id="D-74")
    response = DefectResponse(
        check_id="D-74",
        status="defect_found",
        confidence=1.0,
        summary="Memo of Appearance is not filed.",
        reasoning="The complete manifest contains only a Vakalatnama.",
        evidence=[],
    )
    layout = {42: {"document_part": "Vakalatnama", "words": []}}

    decided = apply_presence_only_policy(defect, response, [], layout)

    assert decided.status == "defect_found"
    assert decided.summary == "Memo of Appearance is not filed."


def test_d56_repairs_dropped_paragraph_start_but_preserves_other_defects() -> None:
    defect = SimpleNamespace(check_id="D-56")
    response = DefectResponse(
        check_id="D-56",
        status="defect_found",
        confidence=0.99,
        summary="The Affidavit leaves its date, paragraph and page references incomplete.",
        observed=(
            "The verification day is blank, the Affidavit says SLP from para to "
            "8, and the page range has no ending value."
        ),
        elements=[
            ElementFinding(
                name="Date on the Affidavit",
                state="incomplete",
                detail="The verification day is blank.",
            ),
            ElementFinding(
                name="Number or range of the petition's paragraphs",
                state="incomplete",
                detail="The starting paragraph number is blank.",
            ),
            ElementFinding(
                name="Number or range of the petition's pages",
                state="incomplete",
                detail="The ending page value is blank.",
            ),
        ],
        conclusion="All three references are incomplete.",
        evidence=[EvidenceRef(page=38, quote="SLP from para to 8")],
    )
    layout = {
        38: {
            "document_part": "Affidavit",
            "markdown": (
                "I say that the contents of the Synopsis & List of Dates from "
                "page B to [___] and SLP from para 1 to 8 are true.\n\n"
                "Verified at New Delhi of this [___] day of October, 2026."
            ),
            "words": [
                {"t": "SLP", "x": 0.2, "y": 0.6},
                {"t": "from", "x": 0.25, "y": 0.6},
                {"t": "para", "x": 0.3, "y": 0.6},
                {"t": "to", "x": 0.38, "y": 0.6},
                {"t": "8", "x": 0.41, "y": 0.6},
            ],
        }
    }

    decided = apply_affidavit_reference_policy(
        defect, response, layout, scope_complete=True
    )

    assert decided.status == "defect_found"
    assert decided.elements[1].state == "present"
    assert "paragraph range 1 to 8" in decided.elements[1].detail
    assert decided.elements[0].state == "incomplete"
    assert decided.elements[2].state == "incomplete"
    assert "paragraph range 1 to 8" in decided.reasoning
    assert "starting paragraph number is blank" not in decided.reasoning
    assert any(item.quote == "SLP from para 1 to 8" for item in decided.evidence)


def test_d56_complete_paragraph_range_can_clear_only_false_failure() -> None:
    defect = SimpleNamespace(check_id="D-56")
    response = DefectResponse(
        check_id="D-56",
        status="defect_found",
        confidence=0.96,
        summary="The paragraph range is incomplete.",
        observed="The Affidavit says SLP from para to 8.",
        elements=[
            ElementFinding(name="Affidavit date", state="present"),
            ElementFinding(
                name="Petition paragraph range",
                state="incomplete",
                detail="The starting paragraph number is blank.",
            ),
            ElementFinding(name="Petition page range", state="present"),
        ],
        conclusion="The paragraph reference is incomplete.",
        evidence=[EvidenceRef(page=38, quote="SLP from para to 8")],
    )
    layout = {
        38: {
            "document_part": "Affidavit",
            "markdown": "SLP from para 1 to 8",
            "words": [],
        }
    }

    decided = apply_affidavit_reference_policy(
        defect, response, layout, scope_complete=True
    )

    assert decided.status == "compliant"
    assert all(item.state == "present" for item in decided.elements)
    assert "paragraph range 1 to 8" in decided.reasoning


def test_defect_reasoning_removes_internal_chunk_and_uses_document_page() -> None:
    defect = SimpleNamespace(
        defect="Paper Book does not have one common index or proper pagination",
        requirement="Paper Book must have one common index with proper pagination",
        location_source="",
    )

    reasoning = validated_reasoning(
        defect,
        (
            "The Index was inspected at pages 92–94 (chunk c1). "
            "Under item 7, the pagination field for Note Sheet is blank"
        ),
        "defect_found",
        evidence_pages=[1],
        document_parts=["Index"],
    )

    assert "chunk c1" not in reasoning
    assert "92" not in reasoning
    assert reasoning.startswith("Observed:")
    assert "Required:" in reasoning
    assert "Conclusion:" in reasoning
    assert "Index, page 1" in reasoning


def test_published_quote_removes_overlap_and_html_noise() -> None:
    quote = (
        "Note Sheet | | --- from page 93 --- <table><tr><td>APPENDIX</td></tr></table>"
    )
    assert _display_evidence_quote(quote) == "Note Sheet"


def test_fallback_reasoning_explains_observed_required_and_conclusion() -> None:
    defect = SimpleNamespace(
        requirement="The AOR code must be stated in the AOR Certificate",
        applicable_rule="",
        defect="AOR code missing",
        inspect_parts=["AOR's Certificate"],
    )
    response = SimpleNamespace(
        status="defect_found",
        observed="The certificate names the advocate and leaves the code blank.",
        conclusion="the Advocate-on-Record code has not been stated",
        gap=None,
        gap_detail="",
        elements=[
            SimpleNamespace(name="AOR code", state="missing", detail=""),
        ],
    )
    evidence = [
        SimpleNamespace(page=18, document_part="AOR's Certificate", quote="Filed by"),
    ]
    reasoning = compose_reasoning(defect, response, evidence=evidence)
    assert "AOR's Certificate" in reasoning
    assert "page 18" in reasoning
    assert "AOR code" in reasoning
    assert "c1" not in reasoning
    assert "excerpt" not in reasoning.casefold()


def test_complete_manifest_can_prove_explicit_missing_document_check() -> None:
    defect = SimpleNamespace(
        check_id="D-61",
        manifest_absence_proves_defect=True,
        inspect_parts=["Advocate's Checklist"],
        context_parts=[],
        where_to_look=[],
        requirement="An Advocate's Checklist must be filed.",
    )
    layout = {
        1: {"document_part": "Cover Page"},
        2: {"document_part": "Index"},
        3: {"document_part": "Main Petition"},
    }
    assert manifest_absence_proven(defect, layout)
    response = DefectResponse(
        check_id="D-61",
        status="needs_review",
        confidence=0.4,
        summary="Checklist was not retrieved.",
        reasoning="Retrieval was inconclusive.",
        evidence=[],
    )
    decided = apply_manifest_absence_policy(defect, response, layout)
    assert decided.status == "defect_found"
    assert decided.confidence == 1.0
    assert decided.summary == "The Advocate's Checklist is missing from the case file."


def test_partial_manifest_does_not_prove_document_absence() -> None:
    defect = SimpleNamespace(
        manifest_absence_proves_defect=True,
        inspect_parts=["Advocate's Checklist"],
        context_parts=[],
        where_to_look=[],
    )
    assert not manifest_absence_proven(
        defect,
        {1: {"document_part": "Cover Page"}, 2: {"document_part": None}},
    )


def test_evidence_pages_snap_to_excerpt_not_rulebook() -> None:
    chunks = [
        {
            "record_id": "cl1",
            "chunk_kind": "page",
            "page": 2,
            "page_end": 2,
            "document_part": "Advocate's Checklist",
            "text": "ADVOCATE'S CHECK LIST\n1. Whether the petition is in Form 28  YES",
        }
    ]
    response = DefectResponse(
        check_id="D003",
        status="defect_found",
        confidence=0.9,
        summary="Checklist format is incomplete.",
        reasoning="Quoted the checklist excerpt.",
        evidence=[
            EvidenceRef(
                page=5,
                quote="Whether the petition is in Form 28  YES",
            )
        ],
    )
    grounded = apply_evidence_pages(response, chunks)
    assert grounded.evidence[0].page == 2


def test_evidence_page_grounding_preserves_comparison_operand_id() -> None:
    chunks = [
        {
            "record_id": "petition-title",
            "excerpt_id": "c1",
            "chunk_kind": "page",
            "page": 24,
            "document_part": "Main Petition",
            "text": "Kunal Yadav versus State of Madhya Pradesh",
        }
    ]
    response = DefectResponse(
        check_id="D-94",
        status="compliant",
        confidence=0.95,
        summary="The cause titles correspond.",
        evidence=[
            EvidenceRef(
                chunk_id="c1",
                page=None,
                quote="Kunal Yadav versus State of Madhya Pradesh",
                operand_id="petition_cause_title",
            )
        ],
    )

    grounded = apply_evidence_pages(response, chunks)

    assert grounded.evidence[0].page == 24
    assert grounded.evidence[0].operand_id == "petition_cause_title"


def test_invented_evidence_page_becomes_null() -> None:
    chunks = [
        {
            "record_id": "cl1",
            "chunk_kind": "page",
            "page": 2,
            "document_part": "Advocate's Checklist",
            "text": "ADVOCATE'S CHECK LIST",
        }
    ]
    response = DefectResponse(
        check_id="D003",
        status="needs_review",
        confidence=0.7,
        summary="Unclear.",
        reasoning="The quote is not in the excerpts.",
        evidence=[EvidenceRef(page=19, quote="something that was never retrieved")],
    )
    grounded = apply_evidence_pages(response, chunks)
    assert grounded.evidence[0].page is None
    assert grounded.evidence[0].quote == "something that was never retrieved"


def test_unmatched_quote_is_not_grounded_by_a_retrieved_page_alone() -> None:
    chunks = [
        {
            "record_id": "aff1",
            "chunk_kind": "page",
            "page": 26,
            "document_part": "Affidavit",
            "text": "AFFIDAVIT truncated pinecone excerpt",
        }
    ]
    response = DefectResponse(
        check_id="D077",
        status="defect_found",
        confidence=0.9,
        summary="Affidavit date cannot be compared.",
        reasoning="The affidavit verification is on filing page 26.",
        evidence=[
            EvidenceRef(
                page=26,
                quote="Verified at Una on 17/4 day of April, 2026",
            )
        ],
    )
    grounded = apply_evidence_pages(response, chunks)
    assert grounded.evidence[0].page is None


def test_filing_location_states_page_or_page_missing() -> None:
    assert (
        filing_location(
            evidence_pages=[2],
            reviewed_pages=[2],
            document_parts=["Advocate's Checklist"],
        )
        == "Advocate's Checklist — page 2."
    )
    assert (
        filing_location(evidence_pages=[], reviewed_pages=[3, 4], document_parts=[])
        == "Pages 3–4."
    )
    assert (
        filing_location(evidence_pages=[], reviewed_pages=[], document_parts=[])
        == "No page was identified in the pages reviewed."
    )
    assert (
        filing_location(document_parts=["['Main Petition']"], evidence_pages=[1])
        == "Main Petition — page 1."
    )


def test_published_finding_keeps_one_evidence_item() -> None:
    matched = FindingEvidence(
        page=1,
        quote="the line with a box",
        bounding_boxes=[BoundingBox(page=1, x=0.1, y=0.2, w=0.3, h=0.04)],
        boxes_status="matched",
        document_part="Annexure P-4",
    )
    page_only = FindingEvidence(
        page=1,
        quote="a sentence the page never boxed",
        boxes_status="page_only",
        document_part="Annexure P-4",
    )
    kept = _one_published_evidence([page_only, matched])
    assert len(kept) == 1
    assert kept[0].quote == "the line with a box"
    assert kept[0].boxes_status == "matched"


def _scrutiny_row(**overrides: object) -> SimpleNamespace:
    fields: dict[str, object] = {
        "check_id": "D-179",
        "defect": "paragraph 1A is missing",
        "requirement": (
            "Paragraph 1A must state whether a Letters Patent Appeal lies "
            "(Order XXI Rule 3(5), Supreme Court Rules, 2013)."
        ),
        "applicable_rule": "Order XXI Rule 3(5)",
        "inspect_parts": ["Main Petition"],
        "context_parts": [],
        "where_to_look": [],
        "how_to_cure": [],
        "remediation_config": {},
        "evaluation_config": {
            "version": 1,
            "modes": [],
            "require_complete_scope": False,
            "comparison": {
                "minimum_grounded_values": 2,
                "require_distinct_sources": True,
            },
            "visual": {"require_rendered_pages": True},
        },
        "decision_profile": None,
        "main_category": "SLP (Civil)",
        "special_category": None,
        "location_source": "",
        "location_text": "",
        "defect_version": 1,
        "manifest_absence_proves_defect": False,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def test_accuracy_policy_never_publishes_admitted_uncertainty() -> None:
    defect = _scrutiny_row()
    response = DefectResponse(
        check_id=defect.check_id,
        status="defect_found",
        confidence=0.91,
        summary="The filing date mismatch cannot be determined.",
        observed="The second date is not available.",
        evidence=[EvidenceRef(page=4, quote="Date: 12 January 2026")],
    )

    decided = apply_accuracy_policy(
        defect,
        response,
        {4: {"document_part": "Main Petition", "text": "Date: 12 January 2026"}},
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )

    assert decided.status == "needs_review"
    assert decided.gap == "ambiguous"
    assert "decisive fact" in decided.review_reason


def test_comparison_policy_requires_two_distinct_filing_sources() -> None:
    defect = _scrutiny_row(
        evaluation_config={
            "version": 1,
            "modes": ["comparison"],
            "require_complete_scope": False,
            "comparison": {
                "minimum_grounded_values": 2,
                "require_distinct_sources": True,
            },
            "visual": {"require_rendered_pages": True},
        }
    )
    response = DefectResponse(
        check_id=defect.check_id,
        status="defect_found",
        confidence=0.95,
        summary="The dates mismatch.",
        observed="Two dates on the same page differ.",
        evidence=[
            EvidenceRef(page=4, quote="Order date 12 January 2026"),
            EvidenceRef(page=4, quote="Typed date 13 January 2026"),
        ],
    )

    decided = apply_accuracy_policy(
        defect,
        response,
        {4: {"document_part": "Main Petition", "text": "two dates"}},
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )

    assert decided.status == "needs_review"
    assert decided.gap == "ambiguous"


def test_comparison_policy_keeps_grounded_cross_document_mismatch() -> None:
    defect = _scrutiny_row(
        evaluation_config={
            "version": 1,
            "modes": ["comparison"],
            "require_complete_scope": False,
            "comparison": {
                "minimum_grounded_values": 2,
                "require_distinct_sources": True,
            },
            "visual": {"require_rendered_pages": True},
        }
    )
    response = DefectResponse(
        check_id=defect.check_id,
        status="defect_found",
        confidence=0.95,
        summary="The dates mismatch.",
        observed="The petition and order show different dates.",
        evidence=[
            EvidenceRef(page=4, quote="Order dated 12 January 2026"),
            EvidenceRef(page=10, quote="Order dated 13 January 2026"),
        ],
    )
    layout = {
        4: {"document_part": "Impugned Order", "text": "12 January 2026"},
        10: {"document_part": "Main Petition", "text": "13 January 2026"},
    }

    decided = apply_accuracy_policy(
        defect,
        response,
        layout,
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )

    assert decided.status == "defect_found"


def test_comparison_policy_uses_split_document_subtypes_as_sources() -> None:
    defect = _scrutiny_row(
        evaluation_config={
            "version": 1,
            "modes": ["comparison"],
            "require_complete_scope": False,
            "comparison": {
                "minimum_grounded_values": 2,
                "require_distinct_sources": True,
            },
            "visual": {"require_rendered_pages": True},
        }
    )
    response = DefectResponse(
        check_id=defect.check_id,
        status="defect_found",
        confidence=0.95,
        summary="The annexure dates mismatch.",
        observed="Two separately filed annexures show different dates.",
        evidence=[
            EvidenceRef(chunk_id="c1", page=1, quote="Order dated 12 January 2026"),
            EvidenceRef(chunk_id="c2", page=1, quote="Order dated 13 January 2026"),
        ],
    )
    chunks = [
        {
            "excerpt_id": "c1",
            "page": 1,
            "document_part": "Annexure P-1",
            "document_subtype_id": "annexure_p1",
        },
        {
            "excerpt_id": "c2",
            "page": 1,
            "document_part": "Annexure P-2",
            "document_subtype_id": "annexure_p2",
        },
    ]

    decided = apply_accuracy_policy(
        defect,
        response,
        {1: {"document_part": "Annexure P-1"}},
        chunks,
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )

    assert decided.status == "defect_found"


def test_volume_profile_is_not_applicable_for_complete_single_volume() -> None:
    defect = _scrutiny_row(
        decision_profile="volume_cover_requirement",
        evaluation_config={
            "version": 1,
            "modes": ["conditional"],
            "require_complete_scope": False,
            "comparison": {
                "minimum_grounded_values": 2,
                "require_distinct_sources": True,
            },
            "visual": {"require_rendered_pages": True},
        },
    )
    response = DefectResponse(
        check_id=defect.check_id,
        status="defect_found",
        confidence=0.9,
        summary="A later-volume cover is missing.",
        observed="No second cover was found.",
        evidence=[EvidenceRef(page=1, quote="SPECIAL LEAVE PETITION")],
    )

    decided = apply_accuracy_policy(
        defect,
        response,
        {
            1: {"document_part": "Cover Page", "text": "SPECIAL LEAVE PETITION"},
            2: {"document_part": "Index", "text": "INDEX"},
        },
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )

    assert decided.status == "not_applicable"


def test_condonation_profile_suppresses_no_cod_defect_when_application_exists() -> None:
    defect = _scrutiny_row(decision_profile="condonation_application")
    response = DefectResponse(
        check_id=defect.check_id,
        status="defect_found",
        confidence=0.92,
        summary="Delay exists and no COD application is attached.",
        observed="The order predates the filing.",
        evidence=[EvidenceRef(page=8, quote="Delay: 43 days")],
    )

    decided = apply_accuracy_policy(
        defect,
        response,
        {
            8: {
                "document_part": "Office Report on Limitation",
                "text": "Delay: 43 days",
            },
            19: {
                "document_part": "Application",
                "text": "APPLICATION FOR CONDONATION OF DELAY IN FILING",
            },
        },
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )

    assert decided.status == "compliant"


def test_surrender_profile_honours_granted_exemption() -> None:
    defect = _scrutiny_row(decision_profile="surrender_exemption")
    response = DefectResponse(
        check_id=defect.check_id,
        status="defect_found",
        confidence=0.9,
        summary="Proof of surrender is missing.",
        evidence=[EvidenceRef(page=20, quote="No surrender certificate")],
    )
    layout = {
        18: {
            "document_part": "Application",
            "text": "Application for exemption from surrender",
        },
        21: {
            "document_part": "Record of Proceedings",
            "text": "Exemption from surrender is granted and shall continue.",
        },
    }

    decided = apply_accuracy_policy(
        defect,
        response,
        layout,
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )

    assert decided.status == "compliant"


def test_official_translation_profile_honours_filed_exemption_application() -> None:
    defect = _scrutiny_row(decision_profile="official_translation_exemption")
    response = DefectResponse(
        check_id=defect.check_id,
        status="defect_found",
        confidence=0.98,
        summary="Official translations are absent.",
        elements=[
            ElementFinding(
                name="Official translation",
                state="missing",
                detail="Only private translations are attached.",
            )
        ],
        evidence=[
            EvidenceRef(
                page=2,
                quote=(
                    "exempt the Petitioner from filing official English translations "
                    "of Annexures P-1, P-2 and P-3"
                ),
            )
        ],
    )
    layout = {
        1: {
            "document_part": "Application 2",
            "text": "APPLICATION FOR EXEMPTION FROM FILING OFFICIAL ENGLISH TRANSLATIONS",
        },
        2: {
            "document_part": "Application 2",
            "text": (
                "It is prayed that this Court exempt the Petitioner from filing "
                "official English translations of Annexures P-1, P-2 and P-3."
            ),
        },
    }

    decided = apply_accuracy_policy(
        defect,
        response,
        layout,
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )

    assert decided.status == "compliant"


def test_translation_profile_resolves_before_generic_uncertainty_guard() -> None:
    defect = _scrutiny_row(decision_profile="official_translation_exemption")
    response = DefectResponse(
        check_id=defect.check_id,
        status="defect_found",
        confidence=0.8,
        summary="The official translation could not be established.",
        evidence=[
            EvidenceRef(
                page=2,
                quote="exempt the Petitioner from filing official English translations",
            )
        ],
    )
    layout = {
        2: {
            "document_part": "Application",
            "text": "Application seeking exemption from filing official English translations",
        }
    }

    decided = apply_accuracy_policy(
        defect,
        response,
        layout,
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )

    assert decided.status == "compliant"


def test_government_service_address_does_not_invent_street_requirement() -> None:
    defect = _scrutiny_row(decision_profile="government_service_address")
    response = DefectResponse(
        check_id=defect.check_id,
        status="defect_found",
        confidence=0.98,
        summary="The State entry has an incomplete address.",
        elements=[
            ElementFinding(
                name="Complete address",
                state="incomplete",
                detail="No building, street or locality is specified.",
            )
        ],
        evidence=[
            EvidenceRef(
                page=1,
                quote=(
                    "State of Madhya Pradesh through Police Station Cyber and "
                    "High-Tech Crime, Bhopal (M.P.) Pin code 462003"
                ),
            )
        ],
    )

    decided = apply_accuracy_policy(
        defect,
        response,
        {1: {"document_part": "Main Petition", "text": response.evidence[0].quote}},
        scope_complete=True,
        visual_required=True,
        visual_complete=True,
    )

    assert decided.status == "compliant"


def test_government_service_profile_does_not_hide_private_party_gap() -> None:
    defect = _scrutiny_row(decision_profile="government_service_address")
    response = DefectResponse(
        check_id=defect.check_id,
        status="defect_found",
        confidence=0.98,
        summary="A private party entry has no address.",
        elements=[
            ElementFinding(
                name="Complete address",
                state="missing",
                detail="The private party entry gives only a name.",
            )
        ],
        evidence=[
            EvidenceRef(
                page=1,
                quote=(
                    "State through Police Station Cyber Crime, Bhopal, "
                    "Madhya Pradesh, PIN 462003"
                ),
            ),
            EvidenceRef(page=1, quote="Ravi Sahni, Respondent No. 2"),
        ],
    )

    decided = apply_accuracy_policy(
        defect,
        response,
        {1: {"document_part": "Main Petition", "text": "Cause title"}},
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )

    assert decided.status == "defect_found"


def test_memo_side_profile_accepts_closing_designation_on_combined_document() -> None:
    defect = _scrutiny_row(decision_profile="memo_side_representation")
    response = DefectResponse(
        check_id=defect.check_id,
        status="defect_found",
        confidence=0.98,
        summary="The printed list of represented sides is unselected.",
        elements=[
            ElementFinding(
                name="Side represented by the Advocate",
                state="missing",
                detail="No side is selected in the printed list.",
            )
        ],
        evidence=[
            EvidenceRef(
                page=2,
                quote=(
                    "Please enter my appearance for the above named "
                    "Petitioner(s)/Appellant(s)/Respondent(s)."
                ),
            )
        ],
    )
    layout = {
        1: {
            "document_part": "Memo of Appearance, Vakalatnama",
            "text": "VISHAL ARUN MISHRA (Advocate for the Petitioner)",
        },
        2: {
            "document_part": "Memo of Appearance, Vakalatnama",
            "text": response.evidence[0].quote,
        },
    }

    decided = apply_accuracy_policy(
        defect,
        response,
        layout,
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )

    assert decided.status == "compliant"
    assert "side represented" in decided.summary


def test_memo_side_profile_does_not_use_designation_from_unrelated_document() -> None:
    defect = _scrutiny_row(decision_profile="memo_side_representation")
    response = DefectResponse(
        check_id=defect.check_id,
        status="defect_found",
        confidence=0.98,
        summary="The Memo leaves the represented side blank.",
        elements=[
            ElementFinding(
                name="Side represented by the Advocate",
                state="missing",
                detail="No side is identified.",
            )
        ],
        evidence=[EvidenceRef(page=2, quote="Petitioner(s)/Respondent(s)")],
    )
    layout = {
        1: {
            "document_part": "AOR's Certificate",
            "text": "Advocate for the Petitioner",
        },
        2: {
            "document_part": "Memo of Appearance",
            "text": "Petitioner(s)/Appellant(s)/Respondent(s)",
        },
    }

    decided = apply_accuracy_policy(
        defect,
        response,
        layout,
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )

    assert decided.status == "defect_found"


def test_vakalatnama_profile_accepts_signed_certified_and_satisfied_wording() -> None:
    defect = _scrutiny_row(decision_profile="vakalatnama_execution")
    response = DefectResponse(
        check_id=defect.check_id,
        status="defect_found",
        confidence=0.91,
        summary="The Advocate did not identify the executant.",
        elements=[
            ElementFinding(
                name="Advocate identification of executant",
                state="missing",
                detail="The endorsement does not use the word identified.",
            )
        ],
        evidence=[
            EvidenceRef(page=1, quote="Accepted, Certified and Satisfied by:"),
            EvidenceRef(
                page=1,
                quote="[signature:handwritten signature] (Advocate for the Petitioner)",
            ),
        ],
    )
    layout = {
        1: {
            "document_part": "Vakalatnama",
            "text": (
                "Accepted, Certified and Satisfied by: "
                "[signature:handwritten signature] Advocate for the Petitioner"
            ),
        }
    }

    decided = apply_accuracy_policy(
        defect,
        response,
        layout,
        scope_complete=True,
        visual_required=True,
        visual_complete=True,
    )

    assert decided.status == "compliant"


def test_authority_gated_profile_withholds_unsupported_document_requirement() -> None:
    defect = _scrutiny_row(decision_profile="authority_gated_document_requirement")
    response = DefectResponse(
        check_id=defect.check_id,
        status="defect_found",
        confidence=0.9,
        summary="The FIR or quashing order is required but missing.",
        evidence=[
            EvidenceRef(
                page=2,
                quote="The second application for regular bail under Section 483 BNSS was dismissed.",
            )
        ],
    )

    decided = apply_accuracy_policy(
        defect,
        response,
        {2: {"document_part": "Main Petition", "text": response.evidence[0].quote}},
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )

    assert decided.status == "needs_review"
    assert decided.gap == "legal_rule_unverified"


def test_accuracy_policy_recognises_standalone_not_established_uncertainty() -> None:
    defect = _scrutiny_row()
    response = DefectResponse(
        check_id=defect.check_id,
        status="defect_found",
        confidence=0.9,
        summary="The governing statutory regime is not established.",
        evidence=[EvidenceRef(page=2, quote="Regular bail under Section 483 BNSS")],
    )

    decided = apply_accuracy_policy(
        defect,
        response,
        {2: {"document_part": "Main Petition", "text": "Section 483 BNSS"}},
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )

    assert decided.status == "needs_review"
    assert decided.gap == "ambiguous"


def test_office_report_profile_accepts_within_limitation_branch() -> None:
    defect = _scrutiny_row(decision_profile="office_report_delay")
    response = DefectResponse(
        check_id=defect.check_id,
        status="defect_found",
        confidence=0.92,
        summary="The delay field is missing.",
        elements=[
            ElementFinding(
                name="Delay in filing",
                state="missing",
                detail="No numeric delay is stated.",
            )
        ],
        evidence=[EvidenceRef(page=8, quote="The petition is within limitation")],
    )

    decided = apply_accuracy_policy(
        defect,
        response,
        {
            8: {
                "document_part": "Office Report on Limitation",
                "text": "within limitation",
            }
        },
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )

    assert decided.status == "compliant"


def test_affidavit_profile_does_not_treat_na_occupation_as_missing() -> None:
    defect = _scrutiny_row(decision_profile="affidavit_particulars")
    response = DefectResponse(
        check_id=defect.check_id,
        status="defect_found",
        confidence=0.93,
        summary="Occupation is missing.",
        elements=[
            ElementFinding(
                name="Occupation",
                state="missing",
                detail="Occupation was not completed.",
            )
        ],
        evidence=[EvidenceRef(page=32, quote="Occupation: N/A")],
    )

    decided = apply_accuracy_policy(
        defect,
        response,
        {32: {"document_part": "Affidavit", "text": "Occupation: N/A"}},
        scope_complete=True,
        visual_required=True,
        visual_complete=True,
    )

    assert decided.status == "compliant"


def test_petitioner_in_person_profile_skips_counsel_only_requirement() -> None:
    defect = _scrutiny_row(decision_profile="petitioner_in_person_representation")
    response = DefectResponse(
        check_id=defect.check_id,
        status="defect_found",
        confidence=0.9,
        summary="The AOR representation document is absent.",
        evidence=[EvidenceRef(page=1, quote="PETITIONER-IN-PERSON")],
    )

    decided = apply_accuracy_policy(
        defect,
        response,
        {1: {"document_part": "Main Petition", "text": "PETITIONER-IN-PERSON"}},
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )

    assert decided.status == "not_applicable"


def test_certified_copy_profile_honours_endorsement_in_impugned_order() -> None:
    defect = _scrutiny_row(decision_profile="certified_copy_endorsement")
    response = DefectResponse(
        check_id=defect.check_id,
        status="defect_found",
        confidence=0.91,
        summary="No certified copy endorsement was found.",
        evidence=[EvidenceRef(page=14, quote="HIGH COURT ORDER")],
    )

    decided = apply_accuracy_policy(
        defect,
        response,
        {
            14: {
                "document_part": "Impugned Order",
                "text": "Certified to be a true copy by the Certifying Officer",
            }
        },
        scope_complete=True,
        visual_required=True,
        visual_complete=True,
    )

    assert decided.status == "compliant"


def test_paper_book_sequence_profile_requires_complete_ordered_evidence() -> None:
    defect = _scrutiny_row(decision_profile="paper_book_sequence")
    response = DefectResponse(
        check_id=defect.check_id,
        status="defect_found",
        confidence=0.9,
        summary="The paper-book sequence is incorrect.",
        evidence=[EvidenceRef(page=2, quote="INDEX")],
    )

    decided = apply_accuracy_policy(
        defect,
        response,
        {2: {"document_part": "Index", "text": "INDEX"}},
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )

    assert decided.status == "needs_review"
    assert decided.gap == "ambiguous"


def test_visual_policy_suppresses_defect_when_rendering_is_incomplete() -> None:
    defect = _scrutiny_row(
        evaluation_config={
            "version": 1,
            "modes": ["visual"],
            "require_complete_scope": False,
            "comparison": {
                "minimum_grounded_values": 2,
                "require_distinct_sources": True,
            },
            "visual": {"require_rendered_pages": True},
        }
    )
    response = DefectResponse(
        check_id=defect.check_id,
        status="defect_found",
        confidence=0.9,
        summary="The signature is absent.",
        evidence=[EvidenceRef(page=4, quote="Signature")],
    )

    decided = apply_accuracy_policy(
        defect,
        response,
        {4: {"document_part": "Affidavit", "text": "Signature"}},
        scope_complete=True,
        visual_required=True,
        visual_complete=False,
    )

    assert decided.status == "needs_review"
    assert decided.gap == "unreadable"


def test_needs_review_names_the_unshown_paragraph_without_excerpt_ids() -> None:
    defect = _scrutiny_row()
    response = SimpleNamespace(
        status="needs_review",
        observed="The shown pages contain the heading and the prayers.",
        conclusion="compliance cannot be determined",
        gap="element_page_not_in_excerpts",
        gap_detail="paragraph 1A",
        elements=[],
    )
    chunks = [
        {
            "chunk_kind": "page",
            "page": 12,
            "document_part": "Main Petition",
            "text": "heading",
        },
        {
            "chunk_kind": "page",
            "page": 19,
            "document_part": "Main Petition",
            "text": "prayer",
        },
    ]
    layout = {
        12: {"document_part": "Main Petition", "local_page": 1},
        19: {"document_part": "Main Petition", "local_page": 8},
        20: {"document_part": "Main Petition", "local_page": 9},
    }
    reasoning = compose_reasoning(defect, response, chunks=chunks, layout=layout)
    assert "Main Petition" in reasoning
    assert "pages 1 and 8" in reasoning
    assert "paragraph 1A" in reasoning
    assert "Order XXI Rule 3(5)" in reasoning
    assert "cannot be determined" in reasoning
    assert not re.search(r"\bc\d+\b", reasoning)


def test_second_pass_does_not_call_a_reviewed_document_missing() -> None:
    from extraction_review.scrutiny.schema import (
        apply_reviewed_document_policy,
        review_reason_for_response,
    )

    defect = _scrutiny_row(inspect_parts=["Application"])
    response = DefectResponse(
        check_id="D-98",
        status="needs_review",
        confidence=0.4,
        summary="The application was not in the excerpts.",
        observed="The application was not shown.",
        conclusion="The document type was not found.",
        gap="part_not_in_excerpts",
        gap_detail="Application",
        evidence=[],
    )
    chunks = [
        {
            "chunk_kind": "page",
            "page": 4,
            "document_part": "Application",
            "text": "APPLICATION FOR SUBSTITUTION. The petitioner expired on.",
        }
    ]

    decided = apply_reviewed_document_policy(defect, response, chunks)

    assert decided.gap == "element_page_not_in_excerpts"
    reason = review_reason_for_response(decided)
    assert reason is not None
    assert "required document was not available" not in reason
    reasoning = compose_reasoning(defect, decided, chunks=chunks)
    assert "was not among the pages reviewed" not in reasoning
    assert "Application" in reasoning


def test_missing_part_reasoning_does_not_repeat_the_article() -> None:
    defect = _scrutiny_row(inspect_parts=["Affidavit"])
    response = SimpleNamespace(
        status="needs_review",
        observed="",
        conclusion="",
        gap="part_not_in_excerpts",
        gap_detail="The Affidavit accompanying the Special Leave Petition",
        elements=[],
    )

    reasoning = compose_reasoning(defect, response)

    assert reasoning.startswith(
        "The Affidavit accompanying the Special Leave Petition was not among"
    )
    assert "The The" not in reasoning


def test_inspected_reasoning_normalizes_leading_articles() -> None:
    defect = _scrutiny_row(inspect_parts=["The Affidavit"])
    response = SimpleNamespace(
        status="needs_review",
        observed="",
        conclusion="",
        gap="element_page_not_in_excerpts",
        gap_detail="The signing block",
        elements=[],
    )

    reasoning = compose_reasoning(defect, response)

    assert reasoning.startswith("The Affidavit was inspected")
    assert "include the signing block" in reasoning
    assert "The The" not in reasoning


def test_defect_found_lists_the_missing_provisions() -> None:
    defect = _scrutiny_row(
        check_id="D-226",
        defect="Appendix incomplete",
        requirement='The English version of the relevant provisions must be filed as an "Appendix".',
        applicable_rule="",
        inspect_parts=["Appendix", "Impugned Order"],
    )
    response = SimpleNamespace(
        status="defect_found",
        observed="The Appendix is headed APPENDIX.",
        conclusion="the Appendix is incomplete",
        gap=None,
        gap_detail="",
        elements=[
            SimpleNamespace(
                name="English text of Section 2",
                state="missing",
                detail="the Act referred to in the impugned order",
            )
        ],
    )
    evidence = [SimpleNamespace(page=2, document_part="Appendix", quote="APPENDIX")]
    reasoning = compose_reasoning(defect, response, evidence=evidence)
    assert "Appendix" in reasoning
    assert "page 2" in reasoning
    assert "Section 2" in reasoning
    assert "incomplete" in reasoning
    assert "Order XXI" not in reasoning


def test_defect_reasoning_renumbers_internal_element_labels_for_display() -> None:
    defect = _scrutiny_row(
        defect="Party addresses are incomplete",
        requirement="Every party must have a complete residential or office address.",
        inspect_parts=["Main Petition"],
    )
    response = SimpleNamespace(
        status="defect_found",
        observed="The parties are listed in the Main Petition.",
        conclusion="the party addresses are incomplete",
        gap=None,
        gap_detail="",
        elements=[
            SimpleNamespace(
                name="(b) complete residential or office address for each party",
                state="incomplete",
                detail="The PIN code is missing from the listed addresses.",
            ),
            SimpleNamespace(
                name="(c) email address",
                state="missing",
                detail="No email address is stated.",
            ),
        ],
    )
    evidence = [
        SimpleNamespace(page=1, document_part="Main Petition", quote="Petitioner")
    ]

    reasoning = compose_reasoning(defect, response, evidence=evidence)

    assert "requirement as to" not in reasoning
    assert "(b)" not in reasoning
    assert "(c)" not in reasoning
    assert "not met:." not in reasoning
    assert (
        "not met:\n\n1) complete residential or office address for each party"
        in reasoning
    )
    assert "\n2) email address" in reasoning


def test_single_unmet_element_starts_at_one_not_its_internal_label() -> None:
    defect = _scrutiny_row(
        defect="Party address is incomplete",
        requirement="Every party must have a complete address.",
        inspect_parts=["Main Petition"],
    )
    response = SimpleNamespace(
        status="defect_found",
        observed="",
        conclusion="the party address is incomplete",
        gap=None,
        gap_detail="",
        elements=[
            SimpleNamespace(
                name="b. complete residential or office address for each party",
                state="incomplete",
                detail="The PIN code is missing.",
            )
        ],
    )

    reasoning = compose_reasoning(defect, response)

    assert "not met:." not in reasoning
    assert "not met:\n\n1) complete residential or office address" in reasoning
    assert "\nb." not in reasoning


def test_full_range_is_used_only_when_every_page_was_sent() -> None:
    defect = _scrutiny_row()
    response = SimpleNamespace(
        status="compliant",
        observed="Paragraph 1A states that no Letters Patent Appeal lies.",
        conclusion="",
        gap=None,
        gap_detail="",
        elements=[],
    )
    layout = {
        1: {"document_part": "Main Petition", "local_page": 1},
        2: {"document_part": "Main Petition", "local_page": 2},
    }
    partial = compose_reasoning(
        defect,
        response,
        chunks=[{"chunk_kind": "page", "page": 1, "document_part": "Main Petition"}],
        layout=layout,
    )
    complete = compose_reasoning(
        defect,
        response,
        chunks=[
            {"chunk_kind": "page", "page": 1, "document_part": "Main Petition"},
            {"chunk_kind": "page", "page": 2, "document_part": "Main Petition"},
        ],
        layout=layout,
    )
    assert "in full" not in partial
    assert "inspected in full (pages 1–2)" in complete


def test_missing_appendix_skips_the_model_wording() -> None:
    defect = _scrutiny_row(
        check_id="D-226",
        inspect_parts=["Appendix"],
        manifest_absence_proves_defect=False,
    )
    layout = {
        1: {"document_part": "Main Petition", "local_page": 1},
        2: {"document_part": "Impugned Order", "local_page": 1},
    }
    assert missing_parts_in_layout(defect, layout) == ["Appendix"]
    finding = missing_document_finding(defect, ["Appendix"])
    assert finding.status == "defect_found"
    assert finding.confidence == 1.0
    assert finding.reasoning == "The Appendix is missing from the case file."
    assert finding.evidence == []


def test_numbered_annexures_and_application_count_as_present() -> None:
    annexures = _scrutiny_row(check_id="D-68", inspect_parts=["Annexures"])
    labelled = {
        index: {"document_part": f"Annexure P-{index}"} for index in range(1, 7)
    }
    assert missing_parts_in_layout(annexures, labelled) == []

    application = _scrutiny_row(
        check_id="D-112",
        inspect_parts=["Main Petition", "Application"],
    )
    present = {
        1: {"document_part": "Main Petition"},
        2: {"document_part": "Application 1"},
    }
    assert missing_parts_in_layout(application, present) == []


def test_missing_annexures_are_a_defect() -> None:
    defect = _scrutiny_row(check_id="D-68", inspect_parts=["Annexures"])
    layout = {1: {"document_part": "Main Petition"}}
    assert missing_parts_in_layout(defect, layout) == ["Annexures"]
    finding = missing_document_finding(defect, ["Annexures"])
    assert finding.status == "defect_found"
    assert finding.confidence == 1.0
    assert finding.reasoning == "The Annexures are missing from the case file."


def test_missing_vakalatnama_with_the_switch_on_is_only_that_sentence() -> None:
    defect = _scrutiny_row(
        check_id="D-61",
        inspect_parts=["Vakalatnama"],
        manifest_absence_proves_defect=True,
        requirement="A Vakalatnama must be filed.",
    )
    layout = {1: {"document_part": "Main Petition", "local_page": 1}}
    assert missing_parts_in_layout(defect, layout) == ["Vakalatnama"]
    finding = missing_document_finding(defect, ["Vakalatnama"])
    assert finding.status == "defect_found"
    assert finding.confidence == 1.0
    assert finding.reasoning == "The Vakalatnama is missing from the case file."
    assert finding.location == "Not found in the case file."
    assert finding.evidence == []


def test_missing_document_has_one_presence_owner_and_dependents_are_na() -> None:
    presence = _scrutiny_row(
        check_id="D-74",
        defect="Memo of Appearance is not filed",
        requirement="A Memo of Appearance must be filed.",
        inspect_parts=["Memo of Appearance"],
        manifest_absence_proves_defect=True,
    )
    signature = _scrutiny_row(
        check_id="D-114",
        defect="Memo of Appearance is not signed by the AOR",
        requirement="The Memo of Appearance must be signed.",
        inspect_parts=["Memo of Appearance"],
    )
    layout = {1: {"document_part": "Main Petition"}}

    owners = _absence_owner_check_ids([signature, presence], layout)

    assert owners == {"D-74": ["Memo of Appearance"]}
    skipped = missing_dependency_finding(signature, ["Memo of Appearance"])
    assert skipped.status == "not_applicable"
    assert "dependent check was skipped" in skipped.summary


def test_filing_specific_missing_document_check_owns_global_fallback() -> None:
    global_affidavit = _scrutiny_row(
        check_id="D-64",
        inspect_parts=["Affidavit"],
        manifest_absence_proves_defect=True,
        agent_filing_types=["slp_civil", "slp_criminal", "civil_appeal"],
    )
    slp_civil_affidavit = _scrutiny_row(
        check_id="D-181",
        inspect_parts=["Affidavit"],
        manifest_absence_proves_defect=True,
        agent_filing_types=["slp_civil"],
    )
    layout = {1: {"document_part": "Main Petition"}}

    owners = _absence_owner_check_ids([global_affidavit, slp_civil_affidavit], layout)

    assert owners == {"D-181": ["Affidavit"]}


def test_missing_document_without_explicit_presence_owner_is_only_skipped() -> None:
    conditional_presence = _scrutiny_row(
        check_id="D-65",
        defect="A respondent Vakalatnama is not accompanied by a caveat",
        requirement="A caveat must accompany the respondent Vakalatnama.",
        inspect_parts=["Vakalatnama"],
    )
    execution = _scrutiny_row(
        check_id="D-75",
        defect="The Vakalatnama lacks the AOR execution endorsement",
        requirement="The AOR must endorse execution.",
        inspect_parts=["Vakalatnama"],
    )
    layout = {1: {"document_part": "Main Petition"}}

    assert _absence_owner_check_ids([conditional_presence, execution], layout) == {}
    for defect in (conditional_presence, execution):
        finding = missing_dependency_finding(defect, ["Vakalatnama"])
        assert finding.status == "not_applicable"


def test_explicit_multi_part_presence_owner_only_owns_declared_part() -> None:
    impugned_order = _scrutiny_row(
        check_id="D-325",
        defect="The impugned order is not filed",
        requirement="The impugned order must be filed with the petition.",
        inspect_parts=["Impugned Order"],
        context_parts=["Main Petition"],
        manifest_absence_proves_defect=True,
    )

    only_order_missing = {1: {"document_part": "Main Petition"}}
    assert _absence_owner_check_ids([impugned_order], only_order_missing) == {
        "D-325": ["Impugned Order"]
    }

    only_petition_missing = {1: {"document_part": "Impugned Order"}}
    assert _absence_owner_check_ids([impugned_order], only_petition_missing) == {}


def test_layout_fallback_uses_llamaparse_markdown_without_word_boxes() -> None:
    defect = _scrutiny_row(inspect_parts=["Vakalatnama"])
    layout = {
        105: {
            "document_part": "Vakalatnama",
            "markdown": "VAKALATNAMA\nAccepted by the Advocate-on-Record",
        }
    }

    chunks = _add_layout_fallback_chunks(defect, [], layout=layout, max_chunks=2)

    assert len(chunks) == 1
    assert chunks[0]["page"] == 105
    assert chunks[0]["layout_fallback"] is True
    assert "Accepted by" in chunks[0]["text"]


def test_visual_index_is_filtered_to_the_required_document_part() -> None:
    defect = _scrutiny_row(inspect_parts=["Vakalatnama"])
    visual = {
        "status": "ok",
        "pages": [20, 105],
        "targets": [
            {"page": 20, "document_types": ["Main Petition"]},
            {"page": 105, "document_types": ["Vakalatnama"]},
        ],
        "marks": [
            {"page": 20, "marking_type": "signature_like_mark"},
            {"page": 105, "marking_type": "signature_like_mark"},
        ],
        "failures": [{"page": 20, "error": "unrelated page timeout"}],
    }

    filtered = _visual_index_for_defect(defect, visual)

    assert filtered is not None
    assert filtered["pages"] == [105]
    assert [item["page"] for item in filtered["targets"]] == [105]
    assert [item["page"] for item in filtered["marks"]] == [105]
    assert filtered["failures"] == []


def test_one_of_two_documents_missing_reports_only_that_document() -> None:
    defect = _scrutiny_row(
        check_id="D-57",
        inspect_parts=["Vakalatnama", "Main Petition"],
        manifest_absence_proves_defect=False,
    )
    layout = {
        1: {"document_part": "Main Petition", "local_page": 1},
        2: {"document_part": "Index", "local_page": 1},
    }
    missing = missing_parts_in_layout(defect, layout)
    assert missing == ["Vakalatnama"]
    finding = missing_document_finding(defect, missing or [])
    assert finding.status == "defect_found"
    assert finding.confidence == 1.0
    assert finding.reasoning == "The Vakalatnama is missing from the case file."
    assert "Main Petition" not in finding.reasoning


def test_unlabelled_page_does_not_prove_a_document_is_missing() -> None:
    defect = _scrutiny_row(inspect_parts=["Vakalatnama"])
    layout = {
        1: {"document_part": "Main Petition"},
        2: {"document_part": None},
    }
    assert missing_parts_in_layout(defect, layout) is None


def test_partial_addresses_do_not_disprove_specific_missing_components() -> None:
    defect = _scrutiny_row(
        check_id="D-63",
        defect=(
            "The Petition, etc., does not contain the complete residential/"
            " office addresses of the parties."
        ),
        requirement=(
            "The Main Petition must give the complete residential or office "
            "address of every party in its array of parties."
        ),
        ai_note="",
    )
    kept = (
        "Column 1: 1.Col. Pawan Kumar Gopinath Sharma, s/o Gopinath Sharma, "
        "Indian Jew\nColumn 2: Respondent No.\nColumn 3: Petitioner"
    )
    response = DefectResponse(
        check_id="D-63",
        status="defect_found",
        confidence=0.95,
        summary="Respondents No. 1 to 9 omit the PIN code.",
        observed="Respondents No. 1 to 9 omit the PIN code.",
        conclusion=(
            "The Main Petition lacks complete address elements such as "
            "locality, state, and PIN codes for the Respondents."
        ),
        elements=[
            ElementFinding(
                name="for each, a complete residential or office address",
                state="missing",
                detail=(
                    "The Petitioner's entry omits the entire address; "
                    "Respondent No. 10's entry omits house, street, locality, "
                    "and state; and Respondents No. 1 to 9 omit the PIN code."
                ),
            )
        ],
        evidence=[
            EvidenceRef(quote=kept, page=1),
            EvidenceRef(
                quote=(
                    "Column 1: 1. K.D.R. Farms Co. op Housing Society Ltd., "
                    "Gut No. 79, Sharnaur, Aurangabad, District Aurangabad, "
                    "through its Chairman\nColumn 2: Petitioner No.\n"
                    "Column 3: Respondent No.\n\n"
                    "Column 1: 2. Rajendra Madhukarrao Kulkarni, age 52 years, "
                    "occupation Business, r/o K.D.R. Farms Co. op. Housing "
                    "Society Ltd. Gut No. 79, Sharnuar, Aurangabad"
                ),
                page=1,
            ),
            EvidenceRef(
                quote=(
                    "Column 1: 6. The Taluka Registrar, Cooperative Societies, "
                    "Aurangabad, Taluka and District Aurangabad\n"
                    "Column 2: Dy.\nColumn 3: Respondent No.\n"
                    "Column 4: Respondent No."
                ),
                page=2,
            ),
            EvidenceRef(quote="Column 1: Aurangabad – 431\n210", page=4),
        ],
    )

    original = list(response.evidence)
    decided = apply_supported_evidence_policy(defect, response)

    assert [item.quote for item in decided.evidence] == [
        kept,
        original[1].quote,
        original[2].quote,
    ]
    assert "Pawan Kumar Gopinath Sharma" in decided.evidence[0].quote
    assert "PIN" in decided.conclusion
    assert "PIN" in decided.elements[0].detail
    assert decided.status == "defect_found"

    address_only = DefectResponse(
        check_id="D-63",
        status="defect_found",
        confidence=0.95,
        summary="Respondents No. 1 to 9 omit the PIN code.",
        observed="Respondents No. 1 to 9 omit the PIN code.",
        conclusion="The respondents omit the PIN code.",
        elements=[
            ElementFinding(
                name="for each, a complete residential or office address",
                state="missing",
                detail="Respondents No. 1 to 9 omit the PIN code.",
            )
        ],
        evidence=[
            EvidenceRef(quote=item.quote, page=item.page)
            for item in original
            if "Pawan Kumar" not in (item.quote or "")
        ],
    )
    dropped = apply_supported_evidence_policy(defect, address_only)
    reviewed = apply_grounded_defect_policy(dropped)
    assert [item.quote for item in dropped.evidence] == [
        original[1].quote,
        original[2].quote,
    ]
    assert reviewed.status == "defect_found"


def test_reasoning_drops_a_citation_the_requirement_does_not_contain() -> None:
    defect = _scrutiny_row(
        requirement="Paragraph 1A must state whether a Letters Patent Appeal lies.",
        applicable_rule="",
    )
    response = SimpleNamespace(
        status="needs_review",
        observed="Shown pages omit paragraph 1A, contrary to Order XXI Rule 9.",
        conclusion="",
        gap="element_page_not_in_excerpts",
        gap_detail="paragraph 1A",
        elements=[],
    )
    reasoning = compose_reasoning(defect, response)
    assert "Order XXI Rule 9" not in reasoning
    assert "this requirement" in reasoning


def test_legal_verification_metadata_does_not_replace_filing_outcome() -> None:
    defect = _scrutiny_row(legal_verification_status="needs_verification")
    response = DefectResponse(
        check_id=defect.check_id,
        status="defect_found",
        confidence=0.95,
        summary="The field is blank.",
        observed="The field is blank.",
        conclusion="The requirement is not met.",
        evidence=[EvidenceRef(page=1, quote="Date:")],
    )
    gated = apply_legal_verification_policy(defect, response)
    assert gated.status == "defect_found"
    assert gated.gap is None


def test_high_confidence_review_cannot_use_low_confidence_reason() -> None:
    response = DefectResponse(
        check_id="D-89",
        status="needs_review",
        confidence=0.91,
        summary="The margin evidence is inconclusive.",
        observed="The margin evidence is inconclusive.",
        conclusion="Review is required.",
        gap="low_confidence",
        evidence=[EvidenceRef(page=1, quote="SYNOPSIS")],
    )
    checked = apply_review_reason_consistency_policy(response)
    assert checked.status == "needs_review"
    assert checked.gap == "ambiguous"
    assert checked.confidence == 0.91


def test_d89_uses_page_geometry_instead_of_low_confidence_review() -> None:
    defect = _scrutiny_row(
        check_id="D-89",
        defect="Margin of 4 cm on left and right and 2 cm top and bottom not used",
        requirement="Use 4 cm horizontal and 2 cm vertical margins.",
        inspect_parts=["Main Petition"],
    )
    response = DefectResponse(
        check_id="D-89",
        status="needs_review",
        confidence=0.91,
        summary="Margins require review.",
        observed="Margins require review.",
        conclusion="",
        gap="ambiguous",
        evidence=[EvidenceRef(page=1, quote="MOST RESPECTFULLY SHOWETH")],
    )
    layout = {
        1: {
            "width": 595.0,
            "height": 842.0,
            "document_part": ["Main Petition"],
            "words": [
                {"x": 0.10, "y": 0.08, "w": 0.30, "h": 0.03, "text": "MOST"},
                {"x": 0.55, "y": 0.80, "w": 0.30, "h": 0.03, "text": "PRAYER"},
            ],
        }
    }
    decided = apply_margin_layout_policy(defect, response, layout)
    assert decided.status == "defect_found"
    assert decided.gap is None
    assert decided.confidence >= 0.95


def test_incomplete_scope_cannot_publish_compliance() -> None:
    response = DefectResponse(
        check_id="D-1",
        status="compliant",
        confidence=0.95,
        summary="The sampled page complies.",
        observed="The sampled page complies.",
        conclusion="The requirement is satisfied.",
        evidence=[EvidenceRef(page=1, quote="Present")],
    )
    gated = apply_scope_coverage_policy(
        response,
        scope_complete=False,
        prompt_truncated=True,
    )
    assert gated.status == "needs_review"
    assert gated.gap == "element_page_not_in_excerpts"
    assert "evidence limit" in gated.gap_detail


@pytest.mark.parametrize(
    "gap",
    ["part_not_in_excerpts", "element_page_not_in_excerpts"],
)
def test_exhausted_retrieval_gap_remains_visible_for_manual_review(gap: str) -> None:
    response = DefectResponse(
        check_id="D-63",
        status="needs_review",
        confidence=0.72,
        summary="The complete party array was not shown.",
        observed="Only one page was available.",
        conclusion="The address requirement cannot be determined.",
        gap=gap,
        gap_detail="Main Petition continuation page",
        evidence=[EvidenceRef(page=1, quote="POSITION OF PARTIES")],
    )

    decided = apply_final_evidence_contract_policy(response)

    assert decided.status == "needs_review"
    assert decided.gap == gap
    assert decided.confidence < 0.6
    assert "retrieval contract" in decided.observed
    assert "Main Petition continuation page" in decided.observed


def test_missing_page_stays_needs_review_when_retry_did_not_run() -> None:
    response = DefectResponse(
        check_id="D-55",
        status="needs_review",
        confidence=0.64,
        summary="The decisive dates were not in the supplied pages.",
        observed="The affidavit verification and the petition drawing date were not shown.",
        conclusion="The date comparison cannot be completed from the pages supplied.",
        gap="element_page_not_in_excerpts",
        gap_detail=(
            "The decisive date lines from the Affidavit and the Main Petition "
            "are not shown."
        ),
        evidence=[EvidenceRef(page=1, quote="NOTARY")],
    )

    decided = apply_final_evidence_contract_policy(
        response,
        complete_document_retried=False,
    )

    assert decided.status == "needs_review"
    assert decided.gap == "element_page_not_in_excerpts"
    assert decided.confidence == 0.64
    assert "are not shown" in decided.gap_detail


def test_genuine_visual_uncertainty_remains_manual_review() -> None:
    response = DefectResponse(
        check_id="D-176",
        status="needs_review",
        confidence=0.88,
        summary="The affidavit paragraph is obscured by a seal.",
        observed="The decisive words cannot be read beneath the seal.",
        conclusion="Manual inspection of the original is required.",
        gap="unreadable",
        gap_detail="Affidavit paragraph 2",
        evidence=[EvidenceRef(page=1, quote="That the contents...")],
    )

    decided = apply_final_evidence_contract_policy(response)

    assert decided.status == "needs_review"
    assert decided.gap == "unreadable"


def test_complete_visual_blank_date_is_a_defect() -> None:
    defect = _scrutiny_row(
        defect="Memo does not mention the date of execution",
        requirement="The Memo must mention the date on which it is signed.",
        inspect_parts=["Memo of Appearance"],
    )
    response = DefectResponse(
        check_id=defect.check_id,
        status="needs_review",
        confidence=0.59,
        summary="The date may be handwritten.",
        observed="The field shows Dated:",
        conclusion="The date cannot be determined.",
        gap="unreadable",
        evidence=[EvidenceRef(page=1, quote="Dated:")],
    )
    decided = apply_visual_field_policy(
        defect,
        response,
        {
            "field_assessments": [
                {
                    "page": 1,
                    "document_type": "Memo of Appearance",
                    "field": "execution_date",
                    "label_found": True,
                    "value_present": False,
                    "readable": True,
                    "confidence": 0.94,
                }
            ]
        },
    )
    assert decided.status == "defect_found"
    assert decided.gap is None


def test_d57_owns_blank_vakalatnama_execution_date() -> None:
    defect = _scrutiny_row(
        check_id="D-57",
        defect="Vakalatnama is not of the same or prior date to drafting",
        requirement=(
            "The Vakalatnama execution date must be the same as or earlier "
            "than the Main Petition drafting date."
        ),
        inspect_parts=["Vakalatnama", "Main Petition"],
    )
    response = DefectResponse(
        check_id="D-57",
        status="not_applicable",
        confidence=0.8,
        summary="The comparison dates are incomplete.",
        observed="The Vakalatnama date field is blank.",
        conclusion="The dates cannot be compared.",
        evidence=[],
    )

    decided = apply_visual_field_policy(
        defect,
        response,
        {
            "field_assessments": [
                {
                    "page": 105,
                    "document_type": "Vakalatnama",
                    "field": "execution_date",
                    "label_found": True,
                    "value_present": False,
                    "readable": True,
                    "confidence": 0.96,
                },
                {
                    "page": 80,
                    "document_type": "Main Petition",
                    "field": "execution_date",
                    "label_found": True,
                    "value_present": False,
                    "readable": True,
                    "confidence": 0.96,
                },
            ]
        },
    )

    assert decided.status == "defect_found"
    assert decided.confidence >= 0.9
    assert decided.gap is None


def test_blank_affidavit_day_stays_a_defect_when_no_page_image_was_stored() -> None:
    defect = _scrutiny_row(
        check_id="DATE-1",
        defect="The document is not of the same or subsequent date",
        requirement="The document must bear a date that is the same as, or later than, the other date.",
        inspect_parts=["Affidavit"],
    )
    response = DefectResponse(
        check_id=defect.check_id,
        status="defect_found",
        confidence=0.9,
        summary="The date on the document is blank.",
        observed="The date line is blank.",
        conclusion="The required date is incomplete.",
        evidence=[
            EvidenceRef(page=2, quote="on this day of the stated month and year")
        ],
    )
    gated = apply_visual_conflict_policy(
        defect,
        response,
        {
            "status": "skipped",
            "error": "missing",
            "pages": [],
            "targets": [],
            "marks": [],
            "failures": [],
        },
    )
    assert gated.status == "defect_found"
    assert "incomplete page coverage" not in (gated.gap_detail or "")


def test_blank_date_is_not_conflicted_by_present_advocate_signature() -> None:
    defect = _scrutiny_row(
        defect="Memo of Appearance does not mention the date of execution",
        requirement="The Memo must mention the date on which it is signed.",
        inspect_parts=["Memo of Appearance"],
    )
    response = DefectResponse(
        check_id=defect.check_id,
        status="defect_found",
        confidence=0.94,
        summary="The execution-date field is blank.",
        observed="The Advocate signature is present and the Dated field is blank.",
        conclusion="The required execution date is missing.",
        evidence=[
            EvidenceRef(
                page=1,
                quote="(AJIT SHARMA) Advocate for the Petitioner\n\nDated:",
            )
        ],
    )
    visual = {
        "status": "ok",
        "pages": [105],
        "targets": [{"page": 105, "document_types": ["Memo of Appearance"]}],
        "failures": [],
        "marks": [
            {
                "page": 105,
                "document_type": "Memo of Appearance",
                "marking_type": "advocate_on_record_signature",
                "signature_role": "advocate",
                "associated_label": "Yours faithfully",
            }
        ],
    }
    conflict_checked = apply_visual_conflict_policy(defect, response, visual)
    assert conflict_checked.status == "defect_found"
    decided = apply_visual_field_policy(defect, conflict_checked, visual)
    assert decided.status == "defect_found"
    assert decided.gap is None


def test_blank_dated_line_is_a_defect_when_nearby_marks_are_not_dates() -> None:
    defect = _scrutiny_row(
        check_id="D-116",
        defect="Memo of Appearance does not mention the date of execution/filing.",
        requirement=(
            "The Memo of Appearance must mention the date on which it is "
            "executed/signed."
        ),
        inspect_parts=["Vakalatnama"],
    )
    response = DefectResponse(
        check_id="D-116",
        status="defect_found",
        confidence=0.91,
        summary="The Dated line is blank.",
        observed=(
            "The Memo of Appearance bears the Advocate's signature, but the "
            '"Dated" line is blank.'
        ),
        conclusion="The required execution date is missing.",
        evidence=[
            EvidenceRef(
                page=1,
                quote="Dated:\nYours faithfully\nAdvocate for the Petitioner(s)",
            )
        ],
    )
    visual = {
        "status": "ok",
        "pages": [1],
        "targets": [{"page": 1, "document_types": ["Vakalatnama"]}],
        "failures": [],
        "marks": [
            {
                "page": 1,
                "document_type": "Vakalatnama",
                "marking_type": "signature_like_mark",
                "signature_role": "executant",
                "associated_label": "Petitioner(s)",
                "visible_text": "Petitioner(s)",
            },
            {
                "page": 1,
                "document_type": "Vakalatnama",
                "marking_type": "advocate_on_record_signature",
                "signature_role": "advocate",
                "associated_label": "Yours faithfully",
            },
        ],
    }

    decided = apply_visual_conflict_policy(defect, response, visual)

    assert decided.status == "defect_found"
    assert decided.gap is None


def test_complete_d75_endorsement_scope_becomes_defect_not_conflict() -> None:
    defect = _scrutiny_row(
        check_id="D-75",
        defect="AOR has not certified or endorsed due execution",
        requirement=(
            "The AOR must certify execution in his presence or endorse that he "
            "has satisfied himself about due execution."
        ),
        inspect_parts=["Vakalatnama"],
    )
    response = DefectResponse(
        check_id="D-75",
        status="needs_review",
        confidence=0.59,
        summary="A signature-like mark creates a conflict.",
        observed="No endorsement was found.",
        conclusion="Review is required.",
        gap="conflict",
        evidence=[EvidenceRef(page=1, quote="Dated this the 5TH (AJIT SHARMA)")],
    )
    visual = {
        "status": "ok",
        "pages": [1],
        "targets": [{"page": 1, "document_types": ["Vakalatnama"]}],
        "failures": [],
        "marks": [
            {
                "page": 1,
                "document_type": "Vakalatnama",
                "marking_type": "advocate_on_record_signature",
                "signature_role": "advocate",
            }
        ],
    }
    decided = apply_deterministic_postclassification_policy(
        defect,
        response,
        [{"page": 1, "document_part": ["Vakalatnama"], "text": "Dated this the 5TH"}],
        visual,
        scope_complete=True,
    )
    assert decided.status == "defect_found"
    assert decided.gap is None


def _d61_layout(answer: str | None) -> dict[int, dict[str, object]]:
    words: list[dict[str, object]] = [
        {"t": "11.", "x": 0.11, "y": 0.07, "w": 0.03, "h": 0.02},
        {"t": "Whether", "x": 0.17, "y": 0.07, "w": 0.08, "h": 0.02},
        {"t": "particulars", "x": 0.26, "y": 0.07, "w": 0.09, "h": 0.02},
        {"t": "are", "x": 0.36, "y": 0.07, "w": 0.04, "h": 0.02},
        {"t": "uniform", "x": 0.41, "y": 0.07, "w": 0.08, "h": 0.02},
        {"t": "12.", "x": 0.11, "y": 0.13, "w": 0.03, "h": 0.02},
    ]
    if answer is not None:
        words.append({"t": answer, "x": 0.81, "y": 0.07, "w": 0.04, "h": 0.02})
    return {
        2: {
            "document_part": "Advocate's Checklist",
            "local_page": 2,
            "slot_id": "advocates_checklist",
            "words": words,
        }
    }


def _d61_unanswered_response() -> DefectResponse:
    return DefectResponse(
        check_id="D-61",
        status="defect_found",
        confidence=0.97,
        summary="The Advocate's Checklist leaves numbered item 11 unanswered.",
        observed="Numbered item 11 has no answer.",
        conclusion="The Checklist is incomplete because item 11 is unanswered.",
        elements=[
            ElementFinding(
                name="Numbered items answered YES, NO or N.A.",
                state="missing",
                detail="Numbered item 11 has no answer.",
            )
        ],
        evidence=[EvidenceRef(page=2, quote="11. Whether particulars are uniform")],
    )


@pytest.mark.parametrize("answer", ["NA", "N.A.", "N/A", "/NA", "Yes", "NO"])
def test_d61_visible_response_cannot_be_published_as_unanswered(answer: str) -> None:
    defect = _scrutiny_row(
        check_id="D-61",
        defect="AoR has not filed the requisite checklist in the prescribed format.",
        requirement="Every numbered checklist item must have a response.",
        inspect_parts=["Advocate's Checklist"],
    )

    decided = apply_checklist_response_policy(
        defect,
        _d61_unanswered_response(),
        _d61_layout(answer),
        scope_complete=True,
    )

    assert decided.status == "compliant"
    assert decided.confidence == 0.97
    assert decided.elements[0].state == "present"
    assert decided.evidence[0].quote in {"YES", "NO", "NA"}
    assert "11=" in decided.observed


def test_d61_genuinely_blank_response_remains_defect() -> None:
    defect = _scrutiny_row(
        check_id="D-61",
        defect="AoR has not filed the requisite checklist in the prescribed format.",
        requirement="Every numbered checklist item must have a response.",
        inspect_parts=["Advocate's Checklist"],
    )
    response = _d61_unanswered_response()

    decided = apply_checklist_response_policy(
        defect,
        response,
        _d61_layout(None),
        scope_complete=True,
    )

    assert decided.status == "defect_found"
    assert decided.elements[0].state == "missing"


def test_d61_unreadable_review_is_not_overridden() -> None:
    defect = _scrutiny_row(
        check_id="D-61",
        defect="AoR has not filed the requisite checklist in the prescribed format.",
        requirement="Every numbered checklist item must have a response.",
        inspect_parts=["Advocate's Checklist"],
    )
    response = _d61_unanswered_response().model_copy(
        update={
            "status": "needs_review",
            "gap": "unreadable",
            "gap_detail": "The item 11 response cell is unreadable.",
        }
    )

    decided = apply_checklist_response_policy(
        defect,
        response,
        _d61_layout("NA"),
        scope_complete=True,
    )

    assert decided.status == "needs_review"
    assert decided.gap == "unreadable"


def test_complete_manifest_without_conditional_trigger_becomes_not_applicable() -> None:
    defect = _scrutiny_row(
        check_id="D-96",
        defect="Substitution application not filed",
        requirement=(
            "Where a party in the court below has died, an Application for "
            "Substitution must be filed."
        ),
        trigger_words="since deceased; through LRs; legal representatives; bringing on record",
        inspect_parts=["Main Petition", "Application"],
    )
    response = DefectResponse(
        check_id="D-96",
        status="needs_review",
        confidence=0.79,
        summary="The death trigger is unresolved.",
        observed="The death trigger is unresolved.",
        conclusion="",
        gap="ambiguous",
        evidence=[EvidenceRef(page=1, quote="APPLICATION FOR INTERIM RELIEF")],
    )
    layout = {
        1: {
            "document_part": ["Main Petition"],
            "text": "The petitioner challenges the final order.",
            "words": [],
        },
        2: {
            "document_part": ["Application"],
            "text": "APPLICATION FOR INTERIM RELIEF",
            "words": [],
        },
    }
    decided = apply_conditional_manifest_policy(defect, response, layout)
    assert decided.status == "not_applicable"
    assert decided.confidence == 1.0


def test_configured_document_prerequisite_resolves_before_comparison() -> None:
    defect = SimpleNamespace(
        evaluation_config={
            "modes": ["comparison", "conditional"],
            "conditional": {
                "required_documents": [
                    "Office Report on Limitation",
                    "Application for Condonation of Delay",
                ],
                "on_missing": "not_applicable",
            },
        }
    )
    response = DefectResponse(
        check_id="D-363",
        status="needs_review",
        confidence=0.6,
        summary="The COD operand was not found.",
        evidence=[],
    )
    layout = {
        1: {
            "document_part": ["Office Report on Limitation"],
            "text": "The petition is within limitation.",
        },
        2: {"document_part": ["Main Petition"], "text": "Petition"},
    }

    decided = apply_configured_applicability_policy(defect, response, layout)

    assert decided.status == "not_applicable"
    assert "Application for Condonation of Delay" in decided.summary
    assert "conditional comparison" in decided.observed


def test_certified_copy_exemption_resolves_existing_review() -> None:
    defect = SimpleNamespace(decision_profile="certified_copy_endorsement")
    response = DefectResponse(
        check_id="D-266",
        status="needs_review",
        confidence=0.6,
        summary="The certification could not be determined.",
        evidence=[],
    )
    layout = {
        1: {
            "document_part": ["Impugned Order"],
            "text": "HIGH COURT ORDER",
        },
        2: {
            "document_part": ["Application"],
            "text": (
                "APPLICATION SEEKING EXEMPTION FROM FILING CERTIFIED COPY "
                "OF THE IMPUGNED ORDER"
            ),
        },
    }

    decided = apply_conclusive_decision_profile_policy(
        defect, response, layout, scope_complete=True
    )

    assert decided.status == "compliant"
    assert "exemption" in decided.summary.casefold()


def test_single_volume_profile_resolves_existing_review() -> None:
    defect = SimpleNamespace(decision_profile="volume_cover_requirement")
    response = DefectResponse(
        check_id="D-366",
        status="needs_review",
        confidence=0.6,
        summary="The volume count could not be determined.",
        evidence=[],
    )
    layout = {
        1: {"document_part": ["Cover Page"], "text": "COVER PAGE"},
        2: {"document_part": ["Index"], "text": "PART I - INDEX\nPART II"},
    }

    decided = apply_conclusive_decision_profile_policy(
        defect, response, layout, scope_complete=True
    )

    assert decided.status == "not_applicable"
    assert "no second or later volume" in decided.summary.casefold()


def test_internal_party_side_contradiction_is_defect() -> None:
    defect = _scrutiny_row(
        defect="Memo does not correctly specify the represented side",
        requirement="The Memo must specify whether counsel appears for the Petitioner or Respondent.",
    )
    response = DefectResponse(
        check_id=defect.check_id,
        status="needs_review",
        confidence=0.8,
        summary="The descriptions conflict.",
        observed="The descriptions conflict.",
        conclusion="Review is required.",
        gap="conflict",
        evidence=[
            EvidenceRef(page=1, quote="on behalf of the Respondent"),
            EvidenceRef(page=1, quote="Advocate for the Petitioner"),
        ],
    )
    decided = apply_internal_contradiction_policy(defect, response)
    assert decided.status == "defect_found"
    assert decided.gap is None


def test_unreviewed_signature_date_is_not_published() -> None:
    response = DefectResponse(
        check_id="D-64",
        status="needs_review",
        confidence=0.78,
        summary="The July 2025 verification conflicts with the signature date 3-11-22.",
        observed="Verified in July 2025 but the signature reads 3-11-22.",
        review_reason="The signature date 3-11-22 does not match July 2025.",
        conclusion="The affidavit date 3-11-22 is inconsistent.",
        gap="conflict",
        evidence=[EvidenceRef(page=34, quote="[signature:3-11-22]")],
    )
    decided = apply_unreviewed_handwriting_policy(
        response,
        {"status": "ok", "pages": [], "marks": []},
    )
    published = " ".join(
        (
            decided.summary,
            decided.observed,
            decided.review_reason,
            decided.conclusion,
            decided.gap_detail,
        )
    )
    assert decided.status == "needs_review"
    assert decided.gap == "unreadable"
    assert "3-11-22" not in published
    assert "July 2025" in decided.observed


def test_legal_rule_gap_keeps_the_filing_observation() -> None:
    response = DefectResponse(
        check_id="D-64",
        status="needs_review",
        confidence=0.7,
        summary="The verification date needs a source check.",
        observed="The verification says July 2025.",
        review_reason="Check the verification against the applicable rule.",
        gap="legal_rule_unverified",
        evidence=[EvidenceRef(page=2, quote="July, 2025")],
    )
    decided = apply_catalogue_gap_policy(response)
    assert decided.gap == "ambiguous"
    assert decided.observed == "The verification says July 2025."
    assert (
        decided.review_reason == "Check the verification against the applicable rule."
    )
    reasoning = compose_reasoning(
        _scrutiny_row(check_id="D-64"),
        decided,
        chunks=[
            {
                "chunk_kind": "page",
                "page": 2,
                "document_part": "Affidavit",
                "text": "July, 2025",
            }
        ],
    )
    assert "July 2025" in reasoning
    assert "not published as a dispositive result" not in reasoning


def test_reasoning_uses_published_specific_blocker_not_generic_model_text() -> None:
    response = DefectResponse(
        check_id="D-109",
        status="needs_review",
        confidence=0.75,
        summary="The comparison could not be completed.",
        observed="The Index identifies Annexure P-2.",
        review_reason="Manual verification is required.",
        gap="ambiguous",
        gap_detail="No grounded value was found for annexure reference from List of Dates & Events.",
        evidence=[EvidenceRef(page=2, quote="Annexure P-2")],
    )
    published = review_reason_for_response(response)
    reasoning = compose_reasoning(
        _scrutiny_row(check_id="D-109", inspect_parts=["Index"]),
        response,
        review_reason=published,
    )

    assert "Index identifies Annexure P-2" in reasoning
    assert "annexure reference from List of Dates & Events" in reasoning
    assert "Manual verification is required" not in reasoning
    assert "grounded value" not in reasoning
    assert "configured source" not in reasoning
    assert "What was checked:" in reasoning
    assert "What was found:" in reasoning
    assert "Why review is required:" in reasoning
    assert "Next step:" not in reasoning


def test_review_reason_translates_internal_visual_target_language() -> None:
    response = DefectResponse(
        check_id="D-279",
        status="needs_review",
        confidence=0.75,
        summary="The pages appear legible.",
        observed="The Synopsis and List of Dates are readable.",
        gap="unreadable",
        gap_detail="The configured rendered-page targets were not completely inspected.",
        review_reason="The configured rendered-page targets were not completely inspected.",
        evidence=[EvidenceRef(page=1, quote="SYNOPSIS")],
    )

    reason = review_reason_for_response(response)

    assert reason == (
        "Visual inspection was not completed for every required PDF page."
    )
    assert "configured" not in reason.casefold()
    assert "target" not in reason.casefold()


def test_needs_review_reasoning_hides_internal_retry_observation() -> None:
    defect = _scrutiny_row(check_id="D-108", inspect_parts=["Main Petition"])
    response = DefectResponse(
        check_id="D-108",
        status="needs_review",
        confidence=0.75,
        summary="The cause title comparison needs review.",
        observed=(
            "The evidence-retrieval contract remained incomplete after the "
            "complete-document retry. Technical detail: The Main Petition cause "
            "title is not shown."
        ),
        gap="element_page_not_in_excerpts",
        gap_detail="The Main Petition cause title is not shown.",
        review_reason="The Main Petition cause title is not shown.",
        evidence=[EvidenceRef(page=1, quote="Kunal Yadav")],
    )

    reasoning = compose_reasoning(
        defect,
        response,
        evidence=response.evidence,
        review_reason=review_reason_for_response(response),
    )

    assert "evidence-retrieval" not in reasoning.casefold()
    assert "complete-document retry" not in reasoning.casefold()
    assert "Technical detail" not in reasoning
    assert "cause title was not available on the reviewed pages" in reasoning


def test_review_reason_translates_wrong_operand_source_for_filing_user() -> None:
    response = DefectResponse(
        check_id="D-127",
        status="needs_review",
        confidence=0.75,
        summary="The chronology needs review.",
        observed="P-1, P-2 and P-3 appear in date order.",
        gap="ambiguous",
        gap_detail=(
            "The cited value did not come from the configured source for "
            "annexure chronology from List of Dates & Events."
        ),
        review_reason=(
            "The cited value did not come from the configured source for "
            "annexure chronology from List of Dates & Events."
        ),
        evidence=[EvidenceRef(page=1, quote="P-1, P-2, P-3")],
    )

    reason = review_reason_for_response(response)

    assert reason == (
        "The required annexure chronology from List of Dates & Events was not "
        "verified in its specified document."
    )
    assert "configured source" not in reason.casefold()


def test_weak_review_summary_uses_user_facing_reason_not_full_requirement() -> None:
    defect = _scrutiny_row(
        requirement=(
            "Every annexure in every volume must be compared against every Index "
            "entry and every List of Dates reference."
        )
    )

    summary = validated_summary(
        defect,
        "Needs review.",
        "needs_review",
        review_reason="The Annexure P-3 marking could not be verified.",
    )

    assert summary == (
        "Review required: the Annexure P-3 marking could not be verified."
    )
    assert "Every annexure" not in summary


def test_defect_reasoning_includes_plain_correction_step() -> None:
    defect = _scrutiny_row(
        check_id="D-116",
        inspect_parts=["Memo of Appearance"],
    )
    response = DefectResponse(
        check_id="D-116",
        status="defect_found",
        confidence=0.95,
        summary="The execution date is blank.",
        observed="The dated line is blank.",
        conclusion="The execution date is missing.",
        elements=[
            ElementFinding(
                name="date of execution or signing",
                state="missing",
                detail="The date field is blank.",
            )
        ],
        evidence=[EvidenceRef(page=2, quote="Dated: ______")],
    )

    reasoning = compose_reasoning(defect, response, evidence=response.evidence)

    assert "Next step:" not in reasoning
    assert "date of execution or signing" in reasoning
    assert "Option for Jubeex" not in reasoning


def test_comparison_defect_reasoning_lists_each_value_and_source() -> None:
    defect = _scrutiny_row(
        check_id="D-270",
        inspect_parts=["Vakalatnama"],
        evaluation_config={
            "version": 2,
            "modes": ["comparison"],
            "comparison": {
                "operands": [
                    {
                        "id": "accused_execution_date",
                        "source_document": "Vakalatnama",
                        "field": "accused_execution_date",
                    },
                    {
                        "id": "jail_attestation_date",
                        "source_document": "Vakalatnama",
                        "field": "jail_superintendent_attestation_date",
                    },
                ]
            },
        },
    )
    response = DefectResponse(
        check_id="D-270",
        status="defect_found",
        confidence=0.95,
        summary="The attestation predates execution.",
        observed="The attestation date is earlier than the execution date.",
        conclusion="The dates are inconsistent.",
        comparison_result="failed",
        elements=[
            ElementFinding(
                name="attestation date",
                state="incomplete",
                detail="The attestation predates execution.",
            )
        ],
        evidence=[
            EvidenceRef(
                page=1,
                quote="Executed on 30 December 2026",
                operand_id="accused_execution_date",
            ),
            EvidenceRef(
                page=1,
                quote="Attested on 29 December 2026",
                operand_id="jail_attestation_date",
            ),
        ],
    )

    reasoning = compose_reasoning(defect, response, evidence=response.evidence)

    assert "Compared values:" in reasoning
    assert "accused execution date from Vakalatnama" in reasoning
    assert "Executed on 30 December 2026" in reasoning
    assert "jail superintendent attestation date from Vakalatnama" in reasoning
    assert "Attested on 29 December 2026" in reasoning


def _followup_response(**overrides: object) -> DefectResponse:
    from extraction_review.scrutiny.schema import EvidenceRequest

    payload: dict[str, object] = {
        "check_id": "D-98",
        "status": "needs_review",
        "confidence": 0.4,
        "summary": "The age may be on the next chunk.",
        "observed": "The shown application text does not state the age.",
        "conclusion": "The age is not shown.",
        "gap": "ambiguous",
        "gap_detail": "age",
        "evidence": [],
        "evidence_request": EvidenceRequest(
            action="adjacent",
            direction="next",
            count=2,
            anchor_chunk_id="c1",
            document_part="Application",
        ),
    }
    payload.update(overrides)
    return DefectResponse.model_validate(payload)


def _application_chunk() -> dict[str, object]:
    return {
        "record_id": "abc:page:4:0",
        "chunk_kind": "page",
        "page": 4,
        "chunk_index": 0,
        "document_part": "Application",
        "text": "APPLICATION FOR SUBSTITUTION. The petitioner expired on.",
    }


async def _run_followup(monkeypatch, first: DefectResponse, **kwargs: object):
    import extraction_review.scrutiny_workflow as workflow
    from extraction_review.scrutiny.rules import get_catalogue
    from extraction_review.scrutiny.schema import LlmUsage

    calls: list[dict[str, object]] = []

    async def call(**call_kwargs: object) -> tuple[DefectResponse, LlmUsage]:
        calls.append(call_kwargs)
        label = str(call_kwargs["request_label"])
        labels = re.findall(r"\[(c\d+)\s*\|", str(call_kwargs.get("user_prompt") or ""))

        def bind_labels(response):
            response = response.model_copy(deep=True)
            request = response.evidence_request
            if request is not None and request.anchor_chunk_id == "c1" and labels:
                request.anchor_chunk_id = labels[0]
            for ref in response.evidence:
                if ref.chunk_id in {"c1", "c2"}:
                    number = int(ref.chunk_id[1:]) - 1
                    if number < len(labels):
                        ref.chunk_id = labels[number]
            return response

        if label.endswith(":context-followup"):
            second = kwargs.get("second")
            if not isinstance(second, DefectResponse):
                raise AssertionError("second response was not provided")
            return bind_labels(second), LlmUsage(calls=1)
        return bind_labels(first), LlmUsage(calls=1)

    from extraction_review.scrutiny import context_followup

    monkeypatch.setattr(workflow, "call_structured", call)
    monkeypatch.setattr(context_followup, "call_structured", call)
    catalogue = get_catalogue()
    defect = catalogue.defect("D-98")
    chunks = kwargs.get("chunks") or [_application_chunk()]
    layout = kwargs.get("layout")
    result = await workflow._run_defect(
        defect,
        catalogue=catalogue,
        record={},
        chunks=list(chunks),  # type: ignore[arg-type]
        filing_type="SLP_CIVIL",
        layout=layout if isinstance(layout, dict) or layout is None else None,
        model="google/gemini-test",
        file_hash=kwargs.get("file_hash")
        if isinstance(kwargs.get("file_hash"), str)
        else None,
        use_pinecone=bool(kwargs.get("use_pinecone")),
    )
    return result, calls


def test_indexed_chunk_prompt_names_storage_and_inspect_parts() -> None:
    from extraction_review.scrutiny.prompts import (
        build_defect_prompt,
        build_system_prompt,
    )
    from extraction_review.scrutiny.rules import Catalogue, get_catalogue

    catalogue = get_catalogue()
    defect = catalogue.defect("D-98")
    prompt = build_defect_prompt(
        defect,
        record=None,
        chunks=[
            {
                "chunk_kind": "page",
                "page": 4,
                "chunk_index": 1,
                "document_part": "Application",
                "text": "expired on 1 January 2020",
            }
        ],
        catalogue=catalogue,
    )
    system = build_system_prompt(
        Catalogue(
            catalogue_id="test",
            schema_version="1",
            catalogue_version="1",
            jurisdiction="Supreme Court of India",
        )
    )

    assert "normalized_text" in prompt
    assert "document_part" in prompt
    assert "chunk 1" in prompt
    assert "Application" in prompt
    assert "embedded" in prompt.casefold()
    assert "keyword" in prompt.casefold()
    assert "normalized_text" in system
    assert "evidence_request" in system


def test_malformed_context_request_becomes_none() -> None:
    from extraction_review.scrutiny.schema import EvidenceRequest

    request = EvidenceRequest.model_validate(
        {
            "action": "adjacent",
            "direction": "next",
            "count": 3,
            "anchor_chunk_id": "c1",
        }
    )
    assert request.action == "none"


@pytest.mark.asyncio
async def test_decided_and_confident_rows_are_not_called_twice(monkeypatch) -> None:
    from extraction_review.scrutiny import context_followup

    fetched: list[list[str]] = []

    def fake_fetch(ids: list[str]) -> dict[str, dict[str, object]]:
        fetched.append(list(ids))
        return {}

    monkeypatch.setattr(context_followup, "fetch_chunks_by_id", fake_fetch)
    quote = "The petitioner expired on."
    decided = [
        _followup_response(
            status="defect_found",
            confidence=0.95,
            evidence=[EvidenceRef(chunk_id="c1", quote=quote)],
            evidence_request=None,
        ),
        _followup_response(
            status="compliant",
            confidence=0.95,
            evidence=[EvidenceRef(chunk_id="c1", quote=quote)],
            evidence_request=None,
        ),
        _followup_response(
            status="not_applicable",
            confidence=0.95,
            gap=None,
            evidence_request=None,
        ),
        _followup_response(confidence=0.6),
        _followup_response(evidence_request={"action": "none"}),
        _followup_response(gap="unreadable"),
        _followup_response(gap="conflict"),
        _followup_response(
            status="defect_found",
            confidence=0.4,
            evidence=[EvidenceRef(chunk_id="c1", quote=quote)],
        ),
    ]
    for first in decided:
        fetched.clear()
        result, calls = await _run_followup(
            monkeypatch,
            first,
            layout={
                4: {
                    "document_part": "Application",
                    "text": _application_chunk()["text"],
                }
            },
        )
        assert len(calls) == 1
        assert fetched == []
        if first.status in {"defect_found", "compliant"} and first.confidence >= 0.6:
            assert result.status == first.status
        if first.status == "defect_found" and first.confidence < 0.6:
            assert result.status == "needs_review"


@pytest.mark.asyncio
async def test_next_two_chunks_are_same_part_records_and_stop_at_two_calls(
    monkeypatch,
) -> None:
    from extraction_review.scrutiny import context_followup

    asked: list[str] = []

    def fake_fetch(ids: list[str]) -> dict[str, dict[str, object]]:
        asked.extend(ids)
        return {
            "abc:page:4:1": {
                "record_id": "abc:page:4:1",
                "chunk_kind": "page",
                "page": 4,
                "chunk_index": 1,
                "document_part": "Application",
                "text": "aged about 42",
            },
            "abc:page:4:2": {
                "record_id": "abc:page:4:2",
                "chunk_kind": "page",
                "page": 4,
                "chunk_index": 2,
                "document_part": "Application",
                "text": "son of the deceased",
            },
        }

    monkeypatch.setattr(context_followup, "fetch_chunks_by_id", fake_fetch)
    second = _followup_response(
        status="defect_found",
        confidence=0.92,
        gap=None,
        summary="The application states an age and does not state the relationship.",
        observed="The application states an age and does not state the relationship.",
        conclusion="The relationship is missing.",
        evidence=[EvidenceRef(chunk_id="c2", quote="aged about 42")],
        evidence_request={"action": "none"},
    )
    result, calls = await _run_followup(
        monkeypatch,
        _followup_response(),
        second=second,
        layout={
            4: {
                "document_part": "Application",
                "text": "APPLICATION FOR SUBSTITUTION. The petitioner expired on.",
            },
            5: {
                "document_part": "Affidavit",
                "text": "AFFIDAVIT ONLY this page is a different document.",
            },
        },
    )

    assert [call["request_label"] for call in calls] == [
        "scrutiny:D-98",
        "scrutiny:D-98:context-followup",
    ]
    assert asked == ["abc:page:4:1", "abc:page:4:2"]
    follow_prompt = str(calls[1]["user_prompt"])
    assert "aged about 42" in follow_prompt
    assert "son of the deceased" in follow_prompt
    assert "AFFIDAVIT ONLY" not in follow_prompt
    assert "Previous call id: scrutiny:D-98" in follow_prompt
    assert "The age may be on the next chunk." in follow_prompt
    assert "It is not text from the filing." in follow_prompt
    assert result.status == "defect_found"
    assert any("aged about 42" in item.quote for item in result.evidence)
    assert result.coverage.context_followup is True
    assert result.coverage.context_followup_action == "adjacent"
    assert result.coverage.context_followup_pages == [4]


@pytest.mark.asyncio
async def test_followup_drops_pages_outside_the_inspect_parts(monkeypatch) -> None:
    from extraction_review.scrutiny import context_followup

    def fake_fetch(ids: list[str]) -> dict[str, dict[str, object]]:
        return {
            "abc:page:4:1": {
                "record_id": "abc:page:4:1",
                "chunk_kind": "page",
                "page": 4,
                "chunk_index": 1,
                "document_part": "Application",
                "text": "aged about 42",
            }
        }

    monkeypatch.setattr(context_followup, "fetch_chunks_by_id", fake_fetch)
    second = _followup_response(
        status="defect_found",
        confidence=0.92,
        gap=None,
        summary="The application states an age and does not state the relationship.",
        observed="The application states an age.",
        conclusion="The relationship is missing.",
        evidence=[EvidenceRef(chunk_id="c2", quote="aged about 42")],
        evidence_request={"action": "none"},
    )
    _result, calls = await _run_followup(
        monkeypatch,
        _followup_response(
            evidence_request={
                "action": "adjacent",
                "direction": "next",
                "count": 1,
                "anchor_chunk_id": "c1",
            }
        ),
        second=second,
        chunks=[
            _application_chunk(),
            {
                "record_id": "affidavit-page",
                "chunk_kind": "page",
                "page": 20,
                "chunk_index": 0,
                "document_part": "Affidavit",
                "text": "AFFIDAVIT ONLY this page is not the application.",
            },
        ],
        layout={
            4: {
                "document_part": "Application",
                "text": "APPLICATION FOR SUBSTITUTION. The petitioner expired on.",
            }
        },
    )

    assert [call["request_label"] for call in calls] == [
        "scrutiny:D-98",
        "scrutiny:D-98:context-followup",
    ]
    assert "AFFIDAVIT ONLY" not in str(calls[0]["user_prompt"])
    follow_prompt = str(calls[1]["user_prompt"])
    assert "aged about 42" in follow_prompt
    assert "expired on" in follow_prompt
    assert "AFFIDAVIT ONLY" not in follow_prompt


@pytest.mark.asyncio
async def test_second_call_keeps_the_document_type_that_was_already_checked(
    monkeypatch,
) -> None:
    from extraction_review.scrutiny import context_followup

    monkeypatch.setattr(
        context_followup,
        "fetch_chunks_by_id",
        lambda _ids: {
            "abc:page:4:1": {
                "record_id": "abc:page:4:1",
                "chunk_kind": "page",
                "page": 4,
                "chunk_index": 1,
                "document_part": "Application",
                "text": "aged about 42",
            }
        },
    )
    second = _followup_response(
        status="needs_review",
        confidence=0.45,
        gap="part_not_in_excerpts",
        gap_detail="Application",
        summary="The application was not found.",
        observed="The document type was not in the excerpts.",
        conclusion="The document type was not found.",
        evidence=[],
        evidence_request={"action": "none"},
    )
    result, calls = await _run_followup(
        monkeypatch,
        _followup_response(
            evidence_request={
                "action": "adjacent",
                "direction": "next",
                "count": 1,
                "anchor_chunk_id": "c1",
            }
        ),
        second=second,
        layout={
            4: {
                "document_part": "Application",
                "text": "APPLICATION FOR SUBSTITUTION. The petitioner expired on.",
            }
        },
    )

    assert len(calls) == 2
    assert result.status == "needs_review"
    assert "was not among the pages reviewed" not in result.reasoning
    assert "required document was not available" not in (result.review_reason or "")
    assert "Application" in result.reasoning


@pytest.mark.asyncio
async def test_cross_part_neighbor_and_empty_fetch_do_not_call_again(
    monkeypatch,
) -> None:
    from extraction_review.scrutiny import context_followup

    def fake_fetch(ids: list[str]) -> dict[str, dict[str, object]]:
        assert all(":page:4:" in item for item in ids)
        return {
            "abc:page:5:0": {
                "record_id": "abc:page:5:0",
                "chunk_kind": "page",
                "page": 5,
                "chunk_index": 0,
                "document_part": "Affidavit",
                "text": "AFFIDAVIT ONLY",
            }
        }

    monkeypatch.setattr(context_followup, "fetch_chunks_by_id", fake_fetch)
    result, calls = await _run_followup(
        monkeypatch,
        _followup_response(),
        layout={
            4: {
                "document_part": "Application",
                "text": "APPLICATION FOR SUBSTITUTION. The petitioner expired on.",
            },
            5: {"document_part": "Affidavit", "text": "AFFIDAVIT ONLY"},
        },
    )

    assert len(calls) == 1
    assert result.status == "needs_review"
    assert result.coverage.context_followup is False


def test_previous_followup_reads_the_last_chunk_of_the_previous_page(
    monkeypatch,
) -> None:
    from extraction_review.scrutiny.context_followup import load_adjacent_chunks
    from extraction_review.scrutiny.schema import EvidenceRequest

    asked: list[str] = []

    def fake_fetch(ids: list[str]) -> dict[str, dict[str, object]]:
        asked.extend(ids)
        return {
            "abc:page:3:7": {
                "record_id": "abc:page:3:7",
                "chunk_kind": "page",
                "page": 3,
                "chunk_index": 7,
                "document_part": "Application",
                "text": "last words of the previous page",
            },
            "abc:page:3:2": {
                "record_id": "abc:page:3:2",
                "chunk_kind": "page",
                "page": 3,
                "chunk_index": 2,
                "document_part": "Application",
                "text": "an earlier chunk that is not adjacent",
            },
        }

    monkeypatch.setattr(
        "extraction_review.scrutiny.context_followup.fetch_chunks_by_id",
        fake_fetch,
    )
    selected = load_adjacent_chunks(
        EvidenceRequest(
            action="adjacent",
            direction="previous",
            count=1,
            anchor_chunk_id="c1",
            document_part="Application",
        ),
        chunks=[
            {
                **_application_chunk(),
                "excerpt_id": "c1",
            }
        ],
        layout={
            3: {
                "document_part": "Application",
                "text": "earlier application page",
            },
            4: {
                "document_part": "Application",
                "text": "APPLICATION FOR SUBSTITUTION. The petitioner expired on.",
            },
        },
        base_id="abc",
    )

    assert "abc:page:3:7" in asked
    assert [chunk["record_id"] for chunk in selected] == ["abc:page:3:7"]
    assert selected[0]["text"] == "last words of the previous page"


def test_search_phrase_keeps_printed_words_and_adds_form_language() -> None:
    from extraction_review.scrutiny.context_followup import search_phrase_for_followup
    from extraction_review.scrutiny.rules import check_requirement, get_catalogue

    defect = get_catalogue().defect("D-98")
    phrase = search_phrase_for_followup(defect, "expired on 12 January 2020")
    assert phrase.startswith("expired on 12 January 2020")
    assert "date of death" in phrase
    assert "legal representatives" in phrase
    assert len(phrase) <= 200

    copied = search_phrase_for_followup(defect, check_requirement(defect))
    assert copied.startswith("date of death")
    assert "expired on" in copied
    assert "where an application" not in copied.casefold()


@pytest.mark.asyncio
async def test_search_embeds_the_phrase_inside_inspect_parts(monkeypatch) -> None:
    from extraction_review.scrutiny import context_followup

    captured: list[tuple[str, dict[str, object]]] = []

    def fake_search(query: str, **kwargs: object) -> list[dict[str, object]]:
        captured.append((query, kwargs))
        return [
            {
                "record_id": "abc:page:9:0",
                "chunk_kind": "page",
                "page": 9,
                "chunk_index": 0,
                "document_part": "Application",
                "text": "expired on 12 January 2020 aged about 42",
            }
        ]

    monkeypatch.setattr(context_followup, "search_filing_chunks", fake_search)
    second = _followup_response(
        status="defect_found",
        confidence=0.91,
        gap=None,
        summary="The application omits the address.",
        observed="The application says expired on 12 January 2020.",
        conclusion="The address is missing.",
        evidence=[
            EvidenceRef(chunk_id="c2", quote="expired on 12 January 2020 aged about 42")
        ],
        evidence_request={"action": "none"},
    )
    result, calls = await _run_followup(
        monkeypatch,
        _followup_response(
            evidence_request={
                "action": "search",
                "search_text": "expired on 12 January 2020",
                "document_part": "Affidavit",
            }
        ),
        second=second,
        file_hash="abc",
        use_pinecone=True,
        layout={
            4: {
                "document_part": "Application",
                "text": "APPLICATION FOR SUBSTITUTION expired on",
            }
        },
    )

    assert len(calls) == 2
    assert captured[0][0].startswith("expired on 12 January 2020")
    assert "date of death" in captured[0][0]
    assert "legal representatives" in captured[0][0]
    assert len(captured[0][0]) <= 200
    assert captured[0][1]["document_part"] == "Application"
    assert captured[0][1]["chunk_kind"] == "page"
    assert "Affidavit" not in str(captured[0][1].get("part_labels"))
    assert result.status == "defect_found"


@pytest.mark.asyncio
async def test_context_hop_does_not_also_run_the_full_part_retry(monkeypatch) -> None:
    from extraction_review.scrutiny import context_followup

    monkeypatch.setattr(
        context_followup,
        "fetch_chunks_by_id",
        lambda ids: {
            "abc:page:4:1": {
                "record_id": "abc:page:4:1",
                "chunk_kind": "page",
                "page": 4,
                "chunk_index": 1,
                "document_part": "Application",
                "text": "aged about 42 resident of Delhi",
            }
        },
    )
    second = _followup_response(
        status="needs_review",
        confidence=0.45,
        gap="element_page_not_in_excerpts",
        gap_detail="address",
        evidence_request={"action": "none"},
    )
    _result, calls = await _run_followup(
        monkeypatch,
        _followup_response(
            gap="element_page_not_in_excerpts",
            evidence_request={
                "action": "adjacent",
                "direction": "next",
                "count": 1,
                "anchor_chunk_id": "c1",
            },
        ),
        second=second,
        layout={
            4: {
                "document_part": "Application",
                "text": "APPLICATION FOR SUBSTITUTION expired on",
            },
            6: {
                "document_part": "Application",
                "text": "A later application page that the full retry would load.",
            },
        },
    )

    labels = [str(call["request_label"]) for call in calls]
    assert labels == ["scrutiny:D-98", "scrutiny:D-98:context-followup"]
    assert all("complete-evidence-retry" not in label for label in labels)


@pytest.mark.asyncio
async def test_none_request_sends_the_rest_of_the_part_on_the_first_call(
    monkeypatch,
) -> None:
    import extraction_review.scrutiny_workflow as workflow
    from extraction_review.scrutiny.rules import get_catalogue
    from extraction_review.scrutiny.schema import LlmUsage

    labels: list[str] = []
    prompts: list[str] = []

    async def call(**kwargs: object) -> tuple[DefectResponse, LlmUsage]:
        labels.append(str(kwargs["request_label"]))
        prompts.append(str(kwargs["user_prompt"]))
        return (
            _followup_response(
                gap="element_page_not_in_excerpts",
                evidence_request={"action": "none"},
            ),
            LlmUsage(calls=1),
        )

    monkeypatch.setattr(workflow, "call_structured", call)
    catalogue = get_catalogue()
    await workflow._run_defect(
        catalogue.defect("D-98"),
        catalogue=catalogue,
        record={},
        chunks=[_application_chunk()],
        filing_type="SLP_CIVIL",
        layout={
            4: {
                "document_part": "Application",
                "text": "APPLICATION FOR SUBSTITUTION expired on",
            },
            6: {
                "document_part": "Application",
                "text": "Later page of the same application.",
            },
        },
        model="google/gemini-test",
    )

    assert labels == ["scrutiny:D-98"]
    assert "Later page of the same application." in prompts[0]


@pytest.mark.asyncio
async def test_exhaustive_followup_cannot_become_compliant(monkeypatch) -> None:
    import extraction_review.scrutiny_workflow as workflow
    from extraction_review.scrutiny import context_followup

    monkeypatch.setattr(
        context_followup,
        "fetch_chunks_by_id",
        lambda _ids: {
            "abc:page:4:1": {
                "record_id": "abc:page:4:1",
                "chunk_kind": "page",
                "page": 4,
                "chunk_index": 1,
                "document_part": "Application",
                "text": "aged about 42 resident of Delhi",
            }
        },
    )
    plan = SimpleNamespace(strategy="exhaustive_part")
    monkeypatch.setattr(
        workflow, "retrieval_plan_for_defect", lambda *_args, **_kwargs: plan
    )
    monkeypatch.setattr(
        workflow, "_retrieval_evidence_complete", lambda *_args, **_kwargs: False
    )
    second = _followup_response(
        status="compliant",
        confidence=0.93,
        gap=None,
        summary="The shown chunks contain the particulars.",
        observed="The application states the age.",
        conclusion="The requirement is met on the shown chunks.",
        evidence=[EvidenceRef(chunk_id="c2", quote="aged about 42 resident of Delhi")],
        evidence_request={"action": "none"},
    )
    result, calls = await _run_followup(
        monkeypatch,
        _followup_response(),
        second=second,
        layout={
            4: {
                "document_part": "Application",
                "text": "APPLICATION FOR SUBSTITUTION expired on",
            },
            8: {
                "document_part": "Application",
                "text": "A further application page was not part of this follow-up.",
            },
        },
    )

    assert len(calls) == 2
    assert result.status == "needs_review"


@pytest.mark.asyncio
async def test_followup_can_confirm_compliance_when_every_part_page_is_shown(
    monkeypatch,
) -> None:
    from extraction_review.scrutiny import context_followup

    monkeypatch.setattr(
        context_followup,
        "fetch_chunks_by_id",
        lambda _ids: {
            "abc:page:4:1": {
                "record_id": "abc:page:4:1",
                "chunk_kind": "page",
                "page": 4,
                "chunk_index": 1,
                "document_part": "Application",
                "text": "aged about 42",
            }
        },
    )
    second = _followup_response(
        status="compliant",
        confidence=0.93,
        gap=None,
        summary="The shown chunks contain the particulars.",
        observed="The application states the age.",
        conclusion="The requirement is met on the shown chunks.",
        evidence=[EvidenceRef(chunk_id="c2", quote="aged about 42")],
        evidence_request={"action": "none"},
    )
    result, calls = await _run_followup(
        monkeypatch,
        _followup_response(),
        second=second,
        layout={
            4: {
                "document_part": "Application",
                "text": "APPLICATION FOR SUBSTITUTION. The petitioner expired on.",
            },
            8: {
                "document_part": "Application",
                "text": "A further application page supplied with the layout.",
            },
        },
    )

    assert len(calls) == 2
    assert result.status == "compliant"
    assert result.coverage.scope_complete is True


@pytest.mark.asyncio
async def test_low_confidence_followup_defect_stays_in_review(monkeypatch) -> None:
    from extraction_review.scrutiny import context_followup

    monkeypatch.setattr(
        context_followup,
        "fetch_chunks_by_id",
        lambda _ids: {
            "abc:page:4:1": {
                "record_id": "abc:page:4:1",
                "chunk_kind": "page",
                "page": 4,
                "chunk_index": 1,
                "document_part": "Application",
                "text": "aged about 42 resident of Delhi",
            }
        },
    )
    second = _followup_response(
        status="defect_found",
        confidence=0.4,
        gap=None,
        evidence=[EvidenceRef(chunk_id="c2", quote="aged about 42 resident of Delhi")],
        evidence_request={"action": "none"},
    )
    result, calls = await _run_followup(
        monkeypatch, _followup_response(), second=second
    )

    assert len(calls) == 2
    assert result.status == "needs_review"


def test_conditional_target_absence_is_a_defect_for_regular_bail() -> None:
    defect = _scrutiny_row(
        evaluation_config={
            "modes": ["conditional"],
            "conditional": {
                "activation": {
                    "document_parts": ["Main Petition", "Impugned Order"],
                    "any_terms": ["regular bail", "section 483"],
                    "none_terms": ["anticipatory bail"],
                },
                "target_documents": ["Custody Certificate"],
                "on_target_missing": "defect_found",
            },
        },
    )
    response = DefectResponse(
        check_id=defect.check_id,
        status="needs_review",
        confidence=0.8,
        summary="The custody certificate was not evaluated.",
        evidence=[EvidenceRef(page=2, quote="regular bail under Section 483")],
    )
    layout = {
        2: {
            "document_part": "Main Petition",
            "text": "The second application for regular bail under Section 483 was dismissed.",
        }
    }

    decided = apply_configured_applicability_policy(defect, response, layout)

    assert decided.status == "defect_found"
    assert "Custody Certificate" in decided.summary


def test_conditional_activation_false_is_not_applicable() -> None:
    defect = _scrutiny_row(
        evaluation_config={
            "modes": ["conditional"],
            "conditional": {
                "activation": {
                    "document_parts": ["Main Petition"],
                    "any_terms": ["section 528", "quashing"],
                },
                "target_documents": ["Annexures"],
                "target_any_terms": ["fir no"],
            },
        },
    )
    response = DefectResponse(
        check_id=defect.check_id,
        status="needs_review",
        confidence=0.7,
        summary="Applicability was uncertain.",
        evidence=[],
    )
    layout = {
        2: {
            "document_part": "Main Petition",
            "text": "The second application for regular bail under Section 483 was dismissed.",
        }
    }

    decided = apply_configured_applicability_policy(defect, response, layout)

    assert decided.status == "not_applicable"


def test_indexed_but_unfiled_annexure_is_promoted_from_review() -> None:
    defect = _scrutiny_row(
        defect="Annexures referred in Index / List of Dates do not match actual annexures",
        requirement="Annexures in the Index must match the Annexures actually filed.",
    )
    response = DefectResponse(
        check_id=defect.check_id,
        status="needs_review",
        confidence=0.7,
        summary="The comparison was incomplete.",
        evidence=[],
    )
    layout = {
        1: {
            "document_part": "Index",
            "text": "ANNEXURE P-1 FIR\nANNEXURE P-2 bail order\nANNEXURE P-3 charge sheet",
        },
        2: {"document_part": "Annexure P-1", "text": "ANNEXURE P-1\nFIR"},
        3: {
            "document_part": "Annexure P-3",
            "text": "ANNEXURE P-3\nCharge Sheet",
        },
    }

    decided = apply_accuracy_policy(
        defect,
        response,
        layout,
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )

    assert decided.status == "defect_found"
    assert "P-2" in decided.summary


def test_authoritative_filing_date_profile_rejects_scrutiny_date_proxy() -> None:
    defect = _scrutiny_row(decision_profile="authoritative_filing_date")
    response = DefectResponse(
        check_id=defect.check_id,
        status="defect_found",
        confidence=0.95,
        summary="The filing is delayed as of the scrutiny date.",
        elements=[
            ElementFinding(
                name="Condonation application",
                state="missing",
                detail="No condonation application is filed.",
            )
        ],
        evidence=[EvidenceRef(page=1, quote="Order dated 03.08.2026")],
    )

    decided = apply_accuracy_policy(
        defect,
        response,
        {1: {"document_part": "Impugned Order", "text": "Order dated 03.08.2026"}},
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )

    assert decided.status == "needs_review"
    assert "filing or refiling date" in decided.review_reason


def test_authoritative_filing_date_profile_keeps_registry_grounded_defect() -> None:
    defect = _scrutiny_row(decision_profile="authoritative_filing_date")
    response = DefectResponse(
        check_id=defect.check_id,
        status="defect_found",
        confidence=0.95,
        summary="The filing was beyond limitation.",
        elements=[
            ElementFinding(
                name="Condonation application",
                state="missing",
                detail="No condonation application is filed.",
            )
        ],
        evidence=[EvidenceRef(page=1, quote="Registry filing date: 18.12.2026")],
    )

    decided = apply_accuracy_policy(
        defect,
        response,
        {
            1: {
                "document_part": "Cover Page",
                "text": "Registry filing date: 18.12.2026",
            }
        },
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )

    assert decided.status == "defect_found"


def test_missing_annexure_does_not_create_independent_chronology_review() -> None:
    defect = _scrutiny_row(
        defect="Annexures are not filed in chronological order as per list of dates/index",
        requirement="Each Annexure must follow the List of Dates and the Index.",
    )
    response = DefectResponse(
        check_id=defect.check_id,
        status="needs_review",
        confidence=0.7,
        summary="Chronology could not be confirmed.",
        evidence=[],
    )
    layout = {
        1: {
            "document_part": "Index",
            "text": "ANNEXURE P-1 FIR\nANNEXURE P-2 bail order",
        },
        2: {"document_part": "Annexure P-1", "text": "ANNEXURE P-1\nFIR"},
    }

    decided = apply_accuracy_policy(
        defect,
        response,
        layout,
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )

    assert decided.status == "not_applicable"
    assert "P-2" in decided.summary


def test_notarial_seal_resolves_appropriate_authority_check() -> None:
    defect = _scrutiny_row(
        defect="Affidavit not sworn before the appropriate authority.",
        decision_profile="notarial_authority",
    )
    response = DefectResponse(
        check_id=defect.check_id,
        status="defect_found",
        confidence=0.91,
        summary="The verification place is blank.",
        evidence=[],
    )
    layout = {
        5: {
            "document_part": "Affidavit",
            "text": "Sworn before me\n[seal: NOTARY PUBLIC, DELHI]",
        }
    }

    decided = apply_accuracy_policy(
        defect,
        response,
        layout,
        scope_complete=True,
        visual_required=True,
        visual_complete=True,
    )

    assert decided.status == "compliant"
    assert "notarial authority" in decided.summary
