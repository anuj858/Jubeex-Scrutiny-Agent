"""Evidence and explanation failures from SCR-2026-000070."""

from copy import deepcopy

import pytest

from extraction_review.document_parts import (
    catalogue_context_parts,
    required_parts_for_defect,
)
from extraction_review.scrutiny.annexure_inventory import apply_annexure_mark_policy
from extraction_review.scrutiny.prompts import (
    _format_evidence,
    _format_visual_observations,
)
from extraction_review.scrutiny.review_explanations import reconcile_review_explanation
from extraction_review.scrutiny.rules import get_catalogue
from extraction_review.scrutiny.schema import (
    Coverage,
    DefectResponse,
    ElementFinding,
    EvidenceRef,
    apply_accuracy_policy,
    apply_element_status_contract_policy,
    apply_evidence_capability_policy,
    apply_evidence_pages,
    attach_evidence_boxes,
    review_reason_for_response,
)
from extraction_review.scrutiny.source_inventories import index_entries, volume_refs
from extraction_review.scrutiny.supporting_documents import (
    apply_supporting_affidavit_policy,
)
from extraction_review.scrutiny_workflow import (
    EvidenceWorkspace,
    _complete_evidence_batches,
)
from extraction_review.visual.detect import parse_vision_quality
from extraction_review.visual.schema import VisualPageTarget


def response(code="D-108", **kw):
    values = {
        "check_id": code,
        "status": "needs_review",
        "confidence": 0.99,
        "summary": "Review required",
        "observed": "",
        "conclusion": "",
        "evidence": [],
        "gap": "ambiguous",
        "review_reason": "The document can be read in more than one way.",
    }
    values.update(kw)
    return DefectResponse(**values)


def chunk(page, part, text):
    return {
        "record_id": f"layout-complete:{page}",
        "chunk_kind": "page",
        "page": page,
        "document_part": part,
        "text": text,
        "chunk_index": 0,
    }


def test_citations_do_not_restart_in_each_request_or_change_when_reordered():
    chunks = [
        chunk(2, "Index", "Index P-1 description"),
        chunk(108, "Annexure P-1", "Facility Agreement"),
    ]
    _format_evidence(chunks)
    labels = [c["excerpt_id"] for c in chunks]
    for original in chunks:
        copied = deepcopy(original)
        _format_evidence([copied])
        assert copied["excerpt_id"] == original["excerpt_id"]
    _format_evidence(list(reversed(chunks)))
    assert [c["excerpt_id"] for c in chunks] == labels
    assert len(set(labels)) == 2


def test_quote_repairs_stale_identity_instead_of_becoming_an_index_citation():
    chunks = [
        chunk(2, "Index", "P-1 A true copy"),
        chunk(108, "Annexure P-1", "Copy of Facility Agreement dated 29.11.2020"),
    ]
    _format_evidence(chunks)
    item = response(
        evidence=[
            EvidenceRef(chunk_id=chunks[0]["excerpt_id"], quote=chunks[1]["text"])
        ]
    )
    fixed = apply_evidence_pages(item, chunks)
    assert fixed.evidence[0].page == 108
    assert fixed.evidence[0].chunk_id == chunks[1]["excerpt_id"]
    layout = {
        2: {
            "document_part": "Index",
            "slot_id": "index",
            "local_page": 1,
            "text": chunks[0]["text"],
        },
        108: {
            "document_part": "Annexure P-1",
            "slot_id": "annexure_p1",
            "local_page": 1,
            "text": chunks[1]["text"],
        },
    }
    published = attach_evidence_boxes(fixed.evidence, chunks=chunks, layout=layout)
    assert published[0].slot_id == "annexure_p1"
    assert published[0].document_part == "Annexure P-1"


def test_unmatched_or_ambiguous_quotes_are_not_attached_to_arbitrary_sources():
    chunks = [
        chunk(1, "Cover Page", "Common words"),
        chunk(42, "Impugned Order", "Common words"),
    ]
    _format_evidence(chunks)
    item = response(
        evidence=[
            EvidenceRef(chunk_id=chunks[0]["excerpt_id"], quote="Invented words"),
            EvidenceRef(quote="Common words"),
        ]
    )
    fixed = apply_evidence_pages(item, chunks)
    assert all(ref.page is None and ref.chunk_id is None for ref in fixed.evidence)


@pytest.mark.parametrize(
    "quote,expected",
    [
        (
            "# IN THE HIGH COURT OF BOMBAY AT GOA\n\n## WRIT PETITION NO.1230 OF 2024-F",
            42,
        ),
        (
            "**67**\n\n# ANNEXURE P-1\n\nCopy of the Facility Agreement dated 29.11.2020",
            108,
        ),
    ],
)
def test_similar_words_on_other_pages_do_not_establish_source_ownership(
    quote, expected
):
    chunks = [
        chunk(
            1,
            "Cover Page",
            "Arising out of the impugned final Judgment and Order passed by the High Court of Bombay at Goa in Writ Petition No.1230 of 2024-F",
        ),
        chunk(
            2,
            "Index",
            "ANNEXURE P-1: A true copy of the Facility Agreement dated 29.11.2020 67 159",
        ),
        chunk(
            42,
            "Impugned Order",
            "# IN THE HIGH COURT OF BOMBAY AT GOA\n\n## WRIT PETITION NO.1230 OF 2024-F",
        ),
        chunk(
            108,
            "Annexure P-1",
            "**67**\n\n# ANNEXURE P-1\n\nCopy of the Facility Agreement dated 29.11.2020",
        ),
    ]
    _format_evidence(chunks)
    item = response(
        evidence=[EvidenceRef(chunk_id=chunks[0]["excerpt_id"], quote=quote)]
    )
    fixed = apply_evidence_pages(item, chunks)
    assert fixed.evidence[0].page == expected


def test_visually_read_date_remains_source_grounded_when_ocr_omits_it():
    from extraction_review.scrutiny.schema import _ref_matches_document

    chunks = [chunk(107, "Affidavit", "Verification date: [handwritten]")]
    _format_evidence(chunks)
    visual = {
        "pages": [107],
        "field_assessments": [
            {
                "page": 107,
                "readable": True,
                "value_present": True,
                "visible_text": "23 October 2024",
                "confidence": 0.96,
            }
        ],
    }
    item = response(
        evidence=[
            EvidenceRef(
                chunk_id=chunks[0]["excerpt_id"],
                quote="23 October 2024",
                operand_id="affidavit_date",
            )
        ]
    )
    fixed = apply_evidence_pages(item, chunks, visual_index=visual)
    assert fixed.evidence[0].page == 107
    assert _ref_matches_document(fixed.evidence[0], "Affidavit", {}, chunks)
    assert "_verified_source" not in fixed.evidence[0].model_dump()
    failed = deepcopy(visual)
    failed["failures"] = [{"page": 107}]
    assert (
        apply_evidence_pages(item.model_copy(deep=True), chunks, visual_index=failed)
        .evidence[0]
        .page
        is None
    )


def test_ordinal_date_html_is_not_mistaken_for_a_different_source_quote():
    from extraction_review.scrutiny.citations import source_quote_in_text

    assert source_quote_in_text(
        "PRONOUNCED ON: 15th OCTOBER 2024",
        "**PRONOUNCED ON:** **15<sup>th</sup> OCTOBER 2024.**",
    )


def test_index_continuation_is_part_of_the_same_entry():
    text = "| 12. | ANNEXURE P-1: A true copy | 67 159 |\n| | of the Facility Agreement dated 29.11.2020 | |\n| 13. | ANNEXURE P-2: Letter | 160 181 |"
    chunks = [chunk(2, "Index", text)]
    prompt = _format_evidence(chunks)
    entries = index_entries(chunks)
    assert len(entries) == 2
    assert "Facility Agreement dated 29.11.2020" in entries[0]["text"]
    assert "Facility Agreement" not in entries[1]["text"]
    assert "INDEX TABLE READING AID" in prompt
    assert chunks[0]["excerpt_id"] in prompt


def test_long_page_slices_have_distinct_stable_citations():
    batches = _complete_evidence_batches([chunk(108, "Annexure P-1", "X" * 100_000)])
    labels = []
    for batch in batches:
        _format_evidence(batch)
        labels.extend(c["excerpt_id"] for c in batch if c.get("excerpt_id"))
    assert len(labels) >= 2 and len(set(labels)) == len(labels)


def test_readability_correction_clears_the_untriggered_typed_copy_branch():
    defect = get_catalogue().defect("D-81")
    visual = {
        "status": "ok",
        "targets": [{"page": 108}],
        "pages": [108],
        "failures": [],
        "quality_assessments": [{"page": 108, "readable": True}],
    }
    item = response(
        "D-81",
        review_reason="A typed copy of the dim page could not be verified.",
        elements=[
            ElementFinding(
                name="Typed copy",
                state="not_visible",
                detail="A typed copy was not verified.",
            )
        ],
    )
    item = apply_evidence_capability_policy(defect, item, visual)
    item = apply_element_status_contract_policy(
        item, scope_complete=True, visual_required=True, visual_complete=True
    )
    item = apply_accuracy_policy(
        defect,
        item,
        {},
        [],
        scope_complete=True,
        visual_required=True,
        visual_complete=True,
    )
    assert item.status == "compliant"
    assert item.review_reason == "" and item.gap_detail == ""
    assert all(e.state == "present" for e in item.elements)
    assert "No dim page" in item.observed


def test_a_genuinely_dim_page_is_not_declared_compliant():
    visual = {
        "status": "ok",
        "targets": [{"page": 108}],
        "pages": [108],
        "failures": [],
        "quality_assessments": [{"page": 108, "readable": False}],
    }
    item = response(
        "D-81",
        status="defect_found",
        observed="Physical page 108 is dim and no matching typed copy was found.",
    )
    assert (
        apply_evidence_capability_policy(
            get_catalogue().defect("D-81"), item, visual
        ).status
        == "defect_found"
    )


def test_review_sentence_is_not_cut_mid_clause_at_twenty_five_words():
    reason = "The Main Petition’s impugned-judgment cause title and the Impugned Order’s opening cause-title region are not shown; the corresponding cause-title particulars in the Cover Page and other documents remain unverified."
    item = response(review_reason=reason)
    assert review_reason_for_response(item).endswith(
        "other documents remain unverified."
    )


def test_review_reconciles_image_availability_with_field_level_limits():
    item = response(
        "D-71",
        observed="The Main Petition page images are not available.",
        review_reason="The Main Petition page images are unavailable to establish A4 dimensions and margins.",
    )
    coverage = Coverage(
        visual_complete=True, visual_pages_reviewed=list(range(77, 105))
    )
    visual = {
        "quality_assessments": [{"page": n, "readable": True} for n in range(77, 105)]
    }
    item = reconcile_review_explanation(
        get_catalogue().defect("D-71"), item, coverage, {}, [], visual
    )
    assert "28" in item.observed
    assert "unavailable" not in item.review_reason
    assert (
        "A4" in item.review_reason
        and "margin" in item.review_reason
        and "one-sided" in item.review_reason
    )
    assert item.confidence < 0.6
    prompt = _format_visual_observations(
        get_catalogue().defect("D-71"),
        {
            "quality_assessments": [
                {"page": 77, "document_type": "Main Petition", "readable": True}
            ]
        },
    )
    assert "1 pages inspected; 1 readable" in prompt


def test_ambiguity_must_name_the_unresolved_field():
    item = response(
        "D-64",
        elements=[
            ElementFinding(
                name="Verification date",
                state="not_visible",
                detail="The handwritten day in the Affidavit verification on physical page 107 cannot be read.",
            )
        ],
    )
    item = reconcile_review_explanation(
        get_catalogue().defect("D-64"), item, Coverage(), {}, [], None
    )
    assert "physical page 107" in item.review_reason
    assert "Verification date" in item.review_reason


def test_unknown_ambiguity_is_reported_as_a_run_limitation_not_a_document_fault():
    item = reconcile_review_explanation(
        get_catalogue().defect("D-64"), response("D-64"), Coverage(), {}, [], None
    )
    assert "did not identify a specific unresolved requirement" in item.review_reason
    assert "Affidavit" in item.review_reason


def test_scopes_include_their_operands_authority_and_volume_context():
    catalogue = get_catalogue()
    defect = catalogue.defect("D-362").model_copy(
        update={"inspect_parts": ["Impugned Order"]}
    )
    assert "Office Report on Limitation" in required_parts_for_defect(defect)
    assert "PoA/BR" in catalogue_context_parts(catalogue.defect("D-123"))
    assert "Index" in catalogue_context_parts(catalogue.defect("D-365"))
    assert "Cover Page" in catalogue_context_parts(catalogue.defect("D-366"))
    layout = {
        1: {"document_part": "Cover Page", "text": "VOLUME I"},
        343: {"document_part": "Index", "text": "# INDEX VOLUME-II"},
    }
    chunks = EvidenceWorkspace.from_layout(layout).complete_chunks(
        catalogue.defect("D-365")
    )
    assert {c["page"] for c in chunks} == {1, 343}
    assert volume_refs(layout) == [(343, "# INDEX VOLUME-II")]
    assert (
        volume_refs({2: {"document_part": "Annexure P-1", "text": "VOLUME II"}}) == []
    )


def test_later_volume_trigger_is_not_lost_when_only_the_cover_was_cited():
    layout = {343: {"document_part": "Index", "text": "# INDEX VOLUME-II"}}
    item = response(
        "D-365",
        review_reason="No grounded passage establishes a second or later volume.",
    )
    item = reconcile_review_explanation(
        get_catalogue().defect("D-365"), item, Coverage(), layout, [], None
    )
    assert "343" in item.observed
    assert "Multiple volumes are established" in item.review_reason


def annexure_case():
    layout, quality = {}, []
    for n, code in [(474, 31), (480, 32), (608, 39)]:
        layout[n] = {
            "document_part": f"Annexure P-{code}",
            "slot_id": f"annexure_p{code}",
            "local_page": 1,
            "text": f"ANNEXURE P-{code}",
        }
        quality.append(
            {
                "page": n,
                "readable": True,
                "annexure_mark": {
                    "state": "present",
                    "visible_text": f"ANNEXURE P-{code}",
                    "confidence": 0.95,
                    "bbox": {"x": 0.5, "y": 0.1, "w": 0.2, "h": 0.05},
                },
            }
        )
    return layout, {"pages": list(layout), "quality_assessments": quality}


def test_actual_first_page_marks_resolve_late_annexures_without_index_citations():
    layout, visual = annexure_case()
    item = apply_annexure_mark_policy(
        get_catalogue().defect("D-82"), response("D-82"), layout, [], visual
    )
    assert item.status == "compliant"
    assert {ref.page for ref in item.evidence} == {474, 480, 608}


@pytest.mark.parametrize("state", ["absent", "uncertain", "missing"])
def test_missing_mark_and_unverified_mark_are_distinct(state):
    layout, visual = annexure_case()
    mark = visual["quality_assessments"][-1]["annexure_mark"]
    if state == "missing":
        visual["quality_assessments"][-1].pop("annexure_mark")
    else:
        mark.update(
            state=state,
            visible_text="",
            bbox=None,
            reason="Inspected the whole first page and found no filing mark.",
        )
    item = apply_annexure_mark_policy(
        get_catalogue().defect("D-82"), response("D-82"), layout, [], visual
    )
    assert item.status == ("defect_found" if state == "absent" else "needs_review")
    assert "608" in (item.summary + item.review_reason)


def test_visual_mark_assessment_is_parsed_without_ink_objects():
    _, visual = annexure_case()
    target = VisualPageTarget(
        page=474, slot_id="annexure_p31", local_page=1, document_types=["Annexure P-31"]
    )
    result = parse_vision_quality(
        {"page_quality": visual["quality_assessments"][0]}, target=target
    )
    assert result.annexure_mark.visible_text == "ANNEXURE P-31"


def test_blanket_affidavit_affirmation_resolves_the_alternative_without_each_copy_stamp():
    text = "I state that the copies of the documents annexed to the SLP are true copies of their respective originals and form part of the record of the Courts below."
    layout = {
        77: {
            "document_part": "Main Petition",
            "text": "Aditya Birla Finance Ltd. Versus Shashikant Gangar",
        },
        107: {
            "document_part": "Affidavit",
            "text": "Aditya Birla Finance Ltd. ...Petitioner\nShashikant Gangar & Ors. ...Respondents\n\n"
            + text,
        },
        108: {"document_part": "Annexure P-1", "text": "FACILITY AGREEMENT"},
    }
    visual = {
        "pages": [107],
        "quality_assessments": [{"page": 107, "readable": True}],
        "marks": [
            {
                "page": 107,
                "marking_type": "signature_like_mark",
                "signature_role": "deponent",
                "confidence": 0.96,
            },
            {"page": 107, "marking_type": "notary_seal", "confidence": 0.96},
        ],
    }
    item = apply_supporting_affidavit_policy(
        get_catalogue().defect("D-182"), response("D-182"), layout, [], visual
    )
    assert item.status == "compliant"
    assert "alternative" in item.conclusion
    assert item.evidence[0].page == 107
    unsigned = deepcopy(visual)
    unsigned["marks"] = []
    assert (
        apply_supporting_affidavit_policy(
            get_catalogue().defect("D-182"), response("D-182"), layout, [], unsigned
        ).status
        == "needs_review"
    )
    other_case = deepcopy(layout)
    other_case[107]["text"] = other_case[107]["text"].replace(
        "Aditya Birla Finance Ltd.", "Another Finance Company"
    )
    assert (
        apply_supporting_affidavit_policy(
            get_catalogue().defect("D-182"), response("D-182"), other_case, [], visual
        ).status
        == "needs_review"
    )


def test_available_document_is_not_reported_absent_because_an_optional_target_is_missing():
    from extraction_review.scrutiny_workflow import _prepare_defect_evaluation

    defect = (
        get_catalogue()
        .defect("D-108")
        .model_copy(
            update={
                "inspect_parts": ["Main Petition", "Cover Page"],
                "evaluation_config": {"modes": []},
                "manifest_absence_proves_defect": False,
            }
        )
    )
    prepared = _prepare_defect_evaluation(
        defect,
        catalogue=get_catalogue(),
        record={},
        chunks=[],
        filing_type="SLP_CIVIL",
        layout={
            77: {
                "document_part": "Main Petition",
                "text": "Main Petition cause title and impugned order particulars",
            }
        },
        model="test-model",
    )
    assert prepared.coverage.document_found


# SCR-2026-000109: comparison operands must meet in the same request.
def test_comparison_packets_cover_every_annexure_with_its_reference_sources():
    from extraction_review.scrutiny.source_inventories import comparison_recheck_batches

    chunks = []
    layout = {}
    for n in range(1, 40):
        for page, part, text, slot in (
            (
                n,
                "Index",
                f"ANNEXURE P-{n}: Agreement dated 29.11.2020, pages {n * 10}-{n * 10 + 2}",
                "index",
            ),
            (
                100 + n,
                "Synopsis, List of Dates & Events",
                f"Agreement annexed as ANNEXURE P-{n}.",
                "synopsis_lod",
            ),
            (
                200 + n * 3,
                f"Annexure P-{n}",
                f"{n * 10}\nANNEXURE P-{n}\nAgreement dated 29.11.2020",
                f"annexure_p{n}",
            ),
            (201 + n * 3, f"Annexure P-{n}", "Continued description", f"annexure_p{n}"),
            (
                202 + n * 3,
                f"Annexure P-{n}",
                f"{n * 10 + 2}\nClosing page",
                f"annexure_p{n}",
            ),
        ):
            item = chunk(page, part, text)
            chunks.append(item)
            layout[page] = {"document_part": part, "slot_id": slot, "text": text}
    batches = comparison_recheck_batches(
        get_catalogue().defect("D-109"), chunks, layout, max_chars=6500
    )
    names = [name for names, _ in batches for name in names]
    assert len(names) == 39 and set(names) == {f"P{n}" for n in range(1, 40)}
    for names, batch in batches:
        assert sum(len(c["text"]) + 300 for c in batch) <= 6500
        for name in names:
            n = int(name[1:])
            assert {n, 100 + n, 200 + n * 3, 201 + n * 3, 202 + n * 3} <= {
                c["page"] for c in batch
            }


def test_judgment_packets_repeat_actual_cause_title_continuation():
    from extraction_review.scrutiny.source_inventories import comparison_recheck_batches

    chunks = [
        chunk(
            42,
            "Impugned Order",
            "Mr Shashikant Gangar ... Petitioner. Versus Aditya Birla Finance Ltd.",
        ),
        chunk(
            43,
            "Impugned Order",
            "6. Corporation ... Respondents. PRONOUNCED ON: 15 OCTOBER 2024",
        ),
        chunk(77, "Main Petition", "Arising out of Writ Petition 1230/2024-F"),
    ]
    for n in range(10):
        chunks.append(
            chunk(100 + n, "Application", "impugned judgment " + "context " * 100)
        )
    layout = {
        c["page"]: {"document_part": c["document_part"], "text": c["text"]}
        for c in chunks
    }
    batches = comparison_recheck_batches(
        get_catalogue().defect("D-108"), chunks, layout, max_chars=4200
    )
    assert len(batches) > 1
    assert all({42, 43, 77} <= {c["page"] for c in batch} for _, batch in batches)
    assert {100 + n for n in range(10)} <= {
        c["page"] for _, batch in batches for c in batch
    }


def test_oversize_comparison_packet_is_not_silently_clipped():
    from extraction_review.scrutiny.source_inventories import comparison_recheck_batches

    chunks = [
        chunk(1, "Index", "ANNEXURE P-1 " + "long " * 2000),
        chunk(2, "Annexure P-1", "ANNEXURE P-1"),
    ]
    assert (
        comparison_recheck_batches(
            get_catalogue().defect("D-109"), chunks, {}, max_chars=1000
        )
        == []
    )


@pytest.mark.parametrize(
    "mark", ["ANNEXURE P-1", "Annexure-P/1", "ANNEXURE P.1", "ANNEXURE P1"]
)
def test_annexure_packet_reference_normalization(mark):
    from extraction_review.scrutiny.source_inventories import annexure_references

    assert annexure_references(mark) == {"P1"}
    assert annexure_references("Agreement dated 29.11.2020 at pages 67-159") == set()


def test_same_label_in_two_slots_keeps_both_documents_opening_pages():
    from extraction_review.scrutiny.source_inventories import comparison_recheck_batches

    chunks = [chunk(1, "Index", "ANNEXURE P-1")]
    layout = {}
    for slot, start in (("first", 10), ("second", 20)):
        for offset in range(4):
            c = chunk(
                start + offset, "Annexure P-1", f"ANNEXURE P-1 {slot} page {offset}"
            )
            chunks.append(c)
            layout[c["page"]] = {"slot_id": slot, "document_part": c["document_part"]}
    batches = comparison_recheck_batches(
        get_catalogue().defect("D-109"), chunks, layout
    )
    assert {10, 11, 13, 20, 21, 23} <= {
        c["page"] for _, batch in batches for c in batch
    }


@pytest.mark.parametrize(
    "code,reason",
    [
        (
            "D-108",
            "The cause title of the impugned judgment in the Impugned Order is not shown.",
        ),
        (
            "D-109",
            "The cited evidence does not establish the proposed failure for Annexure markings, Annexure descriptions, Annexure page numbers.",
        ),
    ],
)
def test_saved_scr109_blockers_trigger_actual_evidence_recheck(code, reason):
    from extraction_review.scrutiny.reasoning_quality import reasoning_repair_reasons

    assert reasoning_repair_reasons(
        response(code, review_reason=reason), get_catalogue().defect(code)
    )


def test_omitted_annexure_result_cannot_be_published_as_collection_compliance():
    from extraction_review.scrutiny.reasoning_quality import (
        enforce_comparison_inventory,
    )

    item = response(
        "D-109",
        status="compliant",
        elements=[
            ElementFinding(
                name="Annexure P1",
                state="present",
                detail="Marks, description and filing page range match.",
            )
        ],
    )
    item = enforce_comparison_inventory(item, ["P1", "P2"])
    assert item.status == "needs_review"
    assert "Annexure P2" in item.review_reason
    assert "unavailable" not in item.review_reason


def test_inventory_guard_preserves_real_mismatch_and_genuine_unreadable_item():
    from extraction_review.scrutiny.reasoning_quality import (
        enforce_comparison_inventory,
    )

    defect = response(
        "D-109",
        status="defect_found",
        elements=[
            ElementFinding(
                name="Annexure P1",
                state="incomplete",
                detail="Index describes agreement; filed P-1 is a sale deed.",
            )
        ],
    )
    assert enforce_comparison_inventory(defect, ["P1", "P2"]).status == "defect_found"
    review = response(
        "D-109",
        review_reason="Annexure P2's filing page number is unreadable on physical page 12.",
        elements=[
            ElementFinding(
                name="Annexure P2",
                state="not_visible",
                detail="Filing page number unreadable on physical page 12.",
            )
        ],
    )
    assert (
        enforce_comparison_inventory(review, ["P2"]).review_reason
        == review.review_reason
    )


def test_review_explanation_does_not_claim_available_cause_title_is_missing():
    layout = {
        42: {
            "document_part": "Impugned Order",
            "slot_id": "order",
            "text": "Shashikant Gangar ... Petitioner. Versus Aditya Birla Finance Limited",
        },
        43: {
            "document_part": "Impugned Order",
            "slot_id": "order",
            "text": "6. Corporation ... Respondents. PRONOUNCED ON: 15 OCTOBER 2024",
        },
    }
    item = response(
        "D-108",
        review_reason="The cause title of the impugned judgment in the Impugned Order is not shown.",
    )
    item = reconcile_review_explanation(
        get_catalogue().defect("D-108"),
        item,
        Coverage(scope_complete=True),
        layout,
        [],
        None,
    )
    assert (
        item.status == "needs_review"
    )  # Available does not automatically mean matching.
    assert "42, 43" in item.review_reason
    assert "text is present" in item.review_reason
    assert "not shown" not in item.review_reason


@pytest.mark.asyncio
async def test_large_comparison_recheck_runs_even_when_full_document_exceeds_prompt(
    monkeypatch,
):
    from unittest.mock import AsyncMock

    import extraction_review.scrutiny_workflow as workflow
    from extraction_review.scrutiny.schema import LlmUsage

    catalogue = get_catalogue()
    defect = catalogue.defect("D-108").model_copy(
        update={
            "evaluation_config": {},
            "ai_note": None,
            "inspect_parts": ["Main Petition", "Impugned Order"],
            "dependency_parts": [],
        }
    )
    layout = {
        1: {
            "document_part": "Main Petition",
            "slot_id": "petition",
            "text": "Arising out of Writ Petition No.1230 of 2024-F, Bombay High Court at Goa, dated 15.10.2024.",
        },
        42: {
            "document_part": "Impugned Order",
            "slot_id": "order",
            "text": "Shashikant Gangar ... Petitioner. Versus Aditya Birla Finance Limited",
        },
        43: {
            "document_part": "Impugned Order",
            "slot_id": "order",
            "text": "Corporation ... Respondents. PRONOUNCED ON: 15 OCTOBER 2024",
        },
    }
    for n in range(44, 85):
        layout[n] = {
            "document_part": "Impugned Order",
            "slot_id": "order",
            "text": "Ordinary reasons. " * 150,
        }
    chunks = [chunk(n, p["document_part"], p["text"]) for n, p in layout.items()]
    assert workflow._prompt_evidence_truncated(chunks)
    calls = []

    async def call(**kwargs):
        calls.append(kwargs)
        if not kwargs["request_label"].endswith(":reasoning-recheck"):
            return response(
                "D-108",
                review_reason="The cause title of the impugned judgment is not shown.",
            ), LlmUsage(calls=1)
        assert "Shashikant Gangar" in kwargs["user_prompt"]
        assert "Corporation ... Respondents" in kwargs["user_prompt"]
        assert "FOCUSED SECOND READING" in kwargs["user_prompt"]
        assert (
            "Every parsed page of each required document part is supplied"
            not in kwargs["user_prompt"]
        )
        return response(
            "D-108",
            review_reason="The case number on the Main Petition is smudged and cannot be read.",
            gap="unreadable",
            elements=[
                ElementFinding(
                    name="case number",
                    state="not_visible",
                    detail="Main Petition's case number is unreadable.",
                )
            ],
        ), LlmUsage(calls=1)

    monkeypatch.setattr(workflow, "call_structured", call)
    monkeypatch.setattr(
        workflow, "serve_context_followup", AsyncMock(return_value=None)
    )
    prepared = workflow._PreparedDefectEvaluation(
        defect=defect,
        catalogue=catalogue,
        record={},
        chunks=chunks,
        layout=layout,
        check_visual_index=None,
        model="test",
        coverage=Coverage(
            scope_complete=True,
            evidence_complete=True,
            required_scope_found=True,
            document_found=True,
        ),
        system_prompt="test",
        user_prompt="test",
    )
    result = await workflow._finalize_defect_evaluation(
        prepared,
        response(
            "D-108",
            review_reason="The cause title of the impugned judgment is not shown.",
        ),
        LlmUsage(),
    )
    assert any(c["request_label"].endswith(":reasoning-recheck") for c in calls)
    assert result.status == "needs_review"  # Do not force a desired outcome.
    assert "smudged" in result.reasoning or "unreadable" in result.reasoning


@pytest.mark.asyncio
@pytest.mark.parametrize("mismatch", [False, True])
async def test_annexure_recheck_resolves_readable_matches_and_preserves_mismatch(
    monkeypatch, mismatch
):
    from unittest.mock import AsyncMock

    import extraction_review.scrutiny_workflow as workflow
    from extraction_review.scrutiny.schema import LlmUsage

    catalogue = get_catalogue()
    defect = catalogue.defect("D-109").model_copy(
        update={"evaluation_config": {}, "ai_note": None}
    )
    title = "Sale deed" if not mismatch else "Demand letter"
    chunks = [
        chunk(
            1,
            "Index",
            "ANNEXURE P-1: Agreement, pages 67-68. ANNEXURE P-2: Sale deed, pages 69-70.",
        ),
        chunk(
            2,
            "Synopsis, List of Dates & Events",
            "Agreement ANNEXURE P-1; Sale deed ANNEXURE P-2.",
        ),
        chunk(108, "Annexure P-1", "67\nANNEXURE P-1\nAgreement"),
        chunk(109, "Annexure P-1", "68\nClosing page"),
        chunk(110, "Annexure P-2", f"69\nANNEXURE P-2\n{title}"),
        chunk(111, "Annexure P-2", "70\nClosing page"),
    ]
    layout = {
        c["page"]: {"document_part": c["document_part"], "text": c["text"]}
        for c in chunks
    }
    calls = []

    async def call(**kwargs):
        calls.append(kwargs)
        assert "ANNEXURE COMPARISON PACKET" in kwargs["user_prompt"]
        assert "P1, P2" in kwargs["user_prompt"]
        assert "67-68" in kwargs["user_prompt"] and title in kwargs["user_prompt"]
        elements = [
            ElementFinding(
                name="Annexure P1",
                state="present",
                detail="P-1 is the Agreement in the Index and filed annexure; filing pages 67-68 match.",
            )
        ]
        elements.append(
            ElementFinding(
                name="Annexure P2",
                state="incomplete" if mismatch else "present",
                detail="Index P-2 is a Sale deed; filed P-2 is a Demand letter."
                if mismatch
                else "P-2 is the Sale deed in both sources; filing pages 69-70 match.",
            )
        )
        return response(
            "D-109",
            status="defect_found" if mismatch else "compliant",
            confidence=0.95,
            summary="Annexure P2's document description differs."
            if mismatch
            else "Both annexures match their references.",
            observed=elements[-1].detail,
            review_reason="",
            gap=None,
            elements=elements,
            evidence=[
                EvidenceRef(page=c["page"], quote=c["text"])
                for c in chunks
                if c["page"] in (1, 108, 110)
            ],
        ), LlmUsage(calls=1)

    monkeypatch.setattr(workflow, "call_structured", call)
    monkeypatch.setattr(
        workflow, "serve_context_followup", AsyncMock(return_value=None)
    )
    prepared = workflow._PreparedDefectEvaluation(
        defect=defect,
        catalogue=catalogue,
        record={},
        chunks=chunks,
        layout=layout,
        check_visual_index=None,
        model="test",
        system_prompt="test",
        user_prompt="test",
        coverage=Coverage(
            scope_complete=True,
            evidence_complete=True,
            required_scope_found=True,
            document_found=True,
        ),
    )
    result = await workflow._finalize_defect_evaluation(
        prepared,
        response(
            "D-109",
            review_reason="The cited evidence does not establish the proposed failure for Annexure descriptions.",
        ),
        LlmUsage(),
    )
    assert len(calls) == 1
    assert result.status == ("defect_found" if mismatch else "compliant")
    if mismatch:
        assert "Sale deed" in result.reasoning and "Demand letter" in result.reasoning


# SCR-2026-000071: shared failure paths, with genuine-failure counterexamples.
def _readable_visual(pages, signature_page=None):
    marks = (
        []
        if signature_page is None
        else [
            {
                "page": signature_page,
                "marking_type": "signature_like_mark",
                "signature_role": "petitioner",
                "confidence": 0.98,
            },
            {"page": signature_page, "marking_type": "notary_seal", "confidence": 0.98},
        ]
    )
    return {
        "status": "ok",
        "pages": pages,
        "targets": [{"page": n} for n in pages],
        "failures": [],
        "marks": marks,
        "quality_assessments": [
            {"page": n, "readable": True, "confidence": 0.98} for n in pages
        ],
    }


@pytest.mark.parametrize("code", ["D-266", "D-267"])
def test_formatted_application_heading_resolves_certified_copy_alternative(code):
    from extraction_review.scrutiny.schema import (
        apply_conclusive_decision_profile_policy,
    )

    defect = (
        get_catalogue()
        .defect(code)
        .model_copy(update={"decision_profile": "certified_copy_endorsement"})
    )
    layout = {
        91: {
            "document_part": "Application 1",
            "markdown": "# <u>APPLICATION FOR EXEMPTION ON FILING</u> <u>CERTIFIED COPY OF THE IMPUGNED ORDER</u>\n\nThe impugned order is dated 26.06.2025.",
        }
    }
    item = response(
        code,
        status="defect_found",
        elements=[
            ElementFinding(
                name="Certified copy",
                state="missing",
                detail="A website copy was filed.",
            )
        ],
    )
    item = apply_conclusive_decision_profile_policy(
        defect, item, layout, scope_complete=True
    )
    item = apply_element_status_contract_policy(
        item, scope_complete=True, visual_required=True, visual_complete=True
    )
    assert item.status == "compliant"
    assert all(e.state == "present" for e in item.elements)
    assert item.evidence[0].page == 91
    assert "</u>" in item.evidence[0].quote  # Keep the original source quotation.


def test_application_proof_does_not_accept_incidental_or_index_exemption_mentions():
    from extraction_review.scrutiny.schema import (
        _CERTIFICATION_EXEMPTION,
        _application_proof,
    )

    wrong = {
        1: {
            "document_part": "Application 1",
            "text": "APPLICATION FOR BAIL\n\nNo application for exemption from filing certified copy is attached.",
        },
        2: {
            "document_part": "Index",
            "text": "APPLICATION FOR EXEMPTION FROM FILING CERTIFIED COPY",
        },
    }
    assert _application_proof(wrong, _CERTIFICATION_EXEMPTION) == []


@pytest.mark.parametrize(
    "left,right,equivalent",
    [
        (
            "High Court of Madhya Pradesh at Indore",
            "High Court of Judicature at Madhya Pradesh",
            True,
        ),
        ("High Court of MP at Indore", "High Court of Madhya Pradesh", True),
        (
            "High Court of Madhya Pradesh at Indore",
            "High Court of Madhya Pradesh at Jabalpur",
            False,
        ),
        (
            "High Court of Madhya Pradesh, Indore Bench",
            "High Court of Madhya Pradesh, Gwalior Bench",
            False,
        ),
        ("High Court of Madhya Pradesh", "High Court of Gujarat", False),
    ],
)
def test_court_identity_preserves_real_court_and_bench_conflicts(
    left, right, equivalent
):
    from extraction_review.scrutiny.comparison_values import equivalent_court_references

    assert equivalent_court_references([left, right]) is equivalent


def test_unrecognized_third_bench_is_not_discarded_as_if_unspecified():
    from extraction_review.scrutiny.comparison_values import equivalent_court_references

    assert not equivalent_court_references(
        [
            "High Court of Madhya Pradesh at Indore",
            "High Court of Madhya Pradesh",
            "High Court of Madhya Pradesh at Unknownplace",
        ]
    )


@pytest.mark.parametrize("code", ["D-72", "D-108", "D-325"])
def test_court_wording_correction_does_not_suppress_independent_failures(code):
    from extraction_review.scrutiny.comparison_values import apply_court_identity_policy

    defect = get_catalogue().defect(code)
    evidence = [
        EvidenceRef(page=1, quote="High Court of Madhya Pradesh at Indore"),
        EvidenceRef(page=2, quote="High Court of Judicature at Madhya Pradesh"),
    ]
    item = response(
        code,
        status="defect_found",
        evidence=evidence,
        elements=[
            ElementFinding(
                name="Court", state="incomplete", detail="The cited court names differ."
            ),
            ElementFinding(name="Other required particulars", state="present"),
        ],
    )
    assert (
        apply_court_identity_policy(defect, item, scope_complete=True).status
        == "compliant"
    )
    item = response(
        code,
        status="defect_found",
        evidence=evidence,
        elements=[
            ElementFinding(
                name="Court", state="incomplete", detail="The court names differ."
            ),
            ElementFinding(
                name="Case number",
                state="incomplete",
                detail="The order has case 123; the petition challenges case 456.",
            ),
        ],
    )
    assert (
        apply_court_identity_policy(defect, item, scope_complete=True).status
        == "defect_found"
    )


def _pip_layout():
    return {
        24: {
            "document_part": "Main Petition",
            "text": "Applicant A ... Petitioner\nVersus\nState ... Respondent\nPetitioner-in-Person",
        },
        23: {
            "document_part": "Impugned Order",
            "text": "Applicant A versus State. The bail application is dismissed.",
        },
    }


def test_pip_listing_signature_is_accepted_without_waiving_an_empty_column():
    from extraction_review.scrutiny.supporting_documents import (
        apply_representation_declaration_policy,
    )

    layout = _pip_layout()
    layout[10] = {
        "document_part": "Listing Proforma",
        "text": "Dated: 06 August 2025\n(Applicant A)\nPetitioner-in-Person",
    }
    visual = _readable_visual([10], 10)
    item = response(
        "D-128",
        status="defect_found",
        elements=[
            ElementFinding(name="Numbered response cells", state="present"),
            ElementFinding(
                name="Advocate-on-Record signature and date",
                state="missing",
                detail="The signature block identifies Petitioner-in-Person, not the AOR.",
            ),
        ],
    )
    assert (
        apply_representation_declaration_policy(
            get_catalogue().defect("D-128"), item, layout, visual, scope_complete=True
        ).status
        == "compliant"
    )
    item = response(
        "D-128",
        status="defect_found",
        elements=[
            ElementFinding(
                name="Column 7",
                state="missing",
                detail="The response cell is visibly blank.",
            ),
            ElementFinding(
                name="AOR signature",
                state="missing",
                detail="The signer is Petitioner-in-Person, not the AOR.",
            ),
        ],
    )
    result = apply_representation_declaration_policy(
        get_catalogue().defect("D-128"), item, layout, visual, scope_complete=True
    )
    assert result.status == "defect_found"
    assert result.elements[0].state == "missing"


def test_pip_typed_name_or_missing_date_is_not_accepted_as_execution_proof():
    from extraction_review.scrutiny.supporting_documents import (
        apply_representation_declaration_policy,
    )

    for text, visual in [
        ("Dated: 06 August 2025\nPetitioner-in-Person", _readable_visual([10])),
        ("Dated: ____\nPetitioner-in-Person", _readable_visual([10], 10)),
    ]:
        layout = _pip_layout()
        layout[10] = {"document_part": "Listing Proforma", "text": text}
        item = response(
            "D-128",
            status="defect_found",
            elements=[
                ElementFinding(
                    name="AOR signature/date",
                    state="missing",
                    detail="The form is signed as Petitioner-in-Person, not AOR.",
                ),
                ElementFinding(name="Columns", state="present"),
            ],
        )
        assert (
            apply_representation_declaration_policy(
                get_catalogue().defect("D-128"),
                item,
                layout,
                visual,
                scope_complete=True,
            ).status
            == "defect_found"
        )


def test_refiling_cure_only_declaration_is_not_material_change_admission():
    from extraction_review.scrutiny.supporting_documents import (
        apply_representation_declaration_policy,
    )

    layout = _pip_layout()
    layout[1] = {
        "document_part": "AOR's Declaration",
        "text": "All defects have been duly cured. Whatever has been added/modified is the result of curing defects. Except curing the defects, nothing has been done.\nDated: 05.09.2025\nPetitioner-in-Person",
    }
    visual = _readable_visual([1], 1)
    item = response(
        "D-151",
        status="defect_found",
        elements=[
            ElementFinding(name="Defects cured statement", state="present"),
            ElementFinding(
                name="No addition or alteration",
                state="incomplete",
                detail="The declaration says added/modified.",
            ),
            ElementFinding(
                name="AOR signature",
                state="incomplete",
                detail="The signer is Petitioner-in-Person, not the AOR.",
            ),
        ],
    )
    assert (
        apply_representation_declaration_policy(
            get_catalogue().defect("D-151"), item, layout, visual, scope_complete=True
        ).status
        == "compliant"
    )
    item = response(
        "D-151",
        status="defect_found",
        elements=[
            ElementFinding(name="Defects cured statement", state="present"),
            ElementFinding(
                name="Fresh affidavit",
                state="missing",
                detail="A new ground was added to the petition and no fresh affidavit was filed.",
            ),
        ],
    )
    assert (
        apply_representation_declaration_policy(
            get_catalogue().defect("D-151"), item, layout, visual, scope_complete=True
        ).status
        == "defect_found"
    )


def _exemption_application_layout():
    layout = _pip_layout()
    layout.update(
        {
            91: {
                "slot_id": "application_1",
                "document_part": "Application 1",
                "text": "APPLICATION FOR EXEMPTION FROM FILING CERTIFIED COPY\n\nMOST RESPECTFULLY SHOWETH: The order copy was obtained from the High Court website.",
            },
            92: {
                "slot_id": "application_1",
                "document_part": "Application 1",
                "text": "The applicant could not await the certified copy.",
            },
            93: {
                "slot_id": "application_1",
                "document_part": "Application 1",
                "text": "PRAYER\nGrant exemption from filing certified copy. Filed on: 06.08.2025",
            },
        }
    )
    return layout


@pytest.mark.parametrize("code", ["D-101", "D-203"])
def test_unrelated_application_does_not_activate_substitution_or_own_annexure_checks(
    code,
):
    from extraction_review.scrutiny.supporting_documents import (
        apply_application_scope_policy,
    )

    layout = _exemption_application_layout()
    layout[36] = {"document_part": "Annexure P-1", "text": "A Main Petition annexure."}
    item = apply_application_scope_policy(
        get_catalogue().defect(code), response(code), layout, scope_complete=True
    )
    assert item.status == "not_applicable"
    assert {r.page for r in item.evidence} == {91, 92, 93}


@pytest.mark.parametrize(
    "code,change",
    [
        ("D-101", "A respondent in the court below died."),
        ("D-203", "ANNEXURE A-1 is attached to this Application."),
        ("D-203", "[unreadable application body]"),
    ],
)
def test_real_or_unreadable_application_trigger_is_not_classified_na(code, change):
    from extraction_review.scrutiny.supporting_documents import (
        apply_application_scope_policy,
    )

    layout = _exemption_application_layout()
    layout[92]["text"] = change
    assert (
        apply_application_scope_policy(
            get_catalogue().defect(code), response(code), layout, scope_complete=True
        ).status
        == "needs_review"
    )


def test_application_cover_alone_does_not_prove_no_attachments():
    from extraction_review.scrutiny.supporting_documents import (
        apply_application_scope_policy,
    )

    layout = _pip_layout()
    layout[91] = {
        "document_part": "Application 1",
        "text": "APPLICATION FOR EXEMPTION FROM FILING CERTIFIED COPY",
    }
    assert (
        apply_application_scope_policy(
            get_catalogue().defect("D-203"),
            response("D-203"),
            layout,
            scope_complete=True,
        ).status
        == "needs_review"
    )


def test_true_and_correct_originals_affirmation_uses_record_certificate_as_separate_proof():
    layout = _pip_layout()
    layout.update(
        {
            33: {
                "document_part": "Affidavit",
                "text": "Applicant A ... Petitioner\nVersus\nState ... Respondent\n\nThat the annexures filed with the Special Leave Petition are true & correct copies of their respective originals.",
            },
            34: {"document_part": "Affidavit", "text": "Verification and execution."},
            35: {
                "document_part": "AOR's Certificate",
                "text": "Applicant A ... Petitioner\nVersus\nState ... Respondent\nCertified that the Special Leave Petition is confined only to the pleadings before the Court whose order is challenged and the documents relied upon in those proceedings.",
            },
            36: {"document_part": "Annexure P-1", "text": "The annexed document."},
        }
    )
    visual = _readable_visual([33, 34], 34)
    item = apply_supporting_affidavit_policy(
        get_catalogue().defect("D-268"), response("D-268"), layout, [], visual
    )
    assert item.status == "compliant"
    assert "true & correct copies" in item.evidence[0].quote
    layout.pop(35)
    assert (
        apply_supporting_affidavit_policy(
            get_catalogue().defect("D-268"), response("D-268"), layout, [], visual
        ).status
        == "needs_review"
    )


def test_readable_rendered_lod_is_not_unreadable_because_markdown_cells_interleave():
    item = response(
        "D-279", review_reason="The extracted date and event text is interleaved."
    )
    visual = _readable_visual([18, 19, 20, 21, 22])
    result = apply_evidence_capability_policy(
        get_catalogue().defect("D-279"), item, visual
    )
    assert result.status == "compliant"
    visual["quality_assessments"][1]["confidence"] = 0.4
    assert (
        apply_evidence_capability_policy(
            get_catalogue().defect("D-279"), response("D-279"), visual
        ).status
        == "needs_review"
    )
    visual["quality_assessments"][1]["confidence"] = 0.98
    visual["quality_assessments"][1].update(
        readable=False, issue="The page is badly blurred."
    )
    assert (
        apply_evidence_capability_policy(
            get_catalogue().defect("D-279"),
            response("D-279", status="defect_found"),
            visual,
        ).status
        == "defect_found"
    )


def test_lakhan_identity_source_binding_failure_requests_a_contiguous_quote_recheck():
    from extraction_review.scrutiny.reasoning_quality import reasoning_repair_reasons

    item = response(
        "D-125",
        observed="The cause titles match.",
        review_reason="The required matter identity from Main Petition, matter identity from Affidavit could not be verified on the reviewed pages.",
    )
    assert any(
        "contiguous" in reason
        for reason in reasoning_repair_reasons(item, get_catalogue().defect("D-125"))
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mismatch", [False, True])
async def test_identity_recheck_binds_contiguous_quotes_and_preserves_real_mismatch(
    monkeypatch, mismatch
):
    from unittest.mock import AsyncMock

    import extraction_review.scrutiny_workflow as workflow
    from extraction_review.scrutiny.schema import LlmUsage

    catalogue = get_catalogue()
    defect = catalogue.defect("D-125").model_copy(
        update={
            "evaluation_config": {
                "version": 2,
                "modes": ["comparison"],
                "comparison": {
                    "operands": [
                        {
                            "id": "petition_matter_identity",
                            "source_document": "Main Petition",
                            "field": "matter_identity",
                        },
                        {
                            "id": "affidavit_matter_identity",
                            "source_document": "Affidavit",
                            "field": "matter_identity",
                        },
                    ],
                    "require_distinct_sources": True,
                    "minimum_grounded_values": 2,
                },
            }
        }
    )
    party = "Another Petitioner" if mismatch else "Lakhan Mucchal"
    chunks = [
        chunk(24, "Main Petition", "Lakhan Mucchal versus State of Madhya Pradesh"),
        chunk(33, "Affidavit", f"{party} versus State of Madhya Pradesh"),
    ]
    layout = {
        c["page"]: {"document_part": c["document_part"], "text": c["text"]}
        for c in chunks
    }
    calls = []

    async def call(**kwargs):
        calls.append(kwargs)
        assert "short, contiguous source passages" in kwargs["user_prompt"]
        assert chunks[0]["text"] in kwargs["user_prompt"]
        assert chunks[1]["text"] in kwargs["user_prompt"]
        return response(
            "D-125",
            status="defect_found" if mismatch else "compliant",
            comparison_result="failed" if mismatch else "passed",
            review_reason="",
            gap=None,
            summary="The affidavit names a different petitioner."
            if mismatch
            else "The matter identities match.",
            observed=f"The petition names Lakhan Mucchal; the affidavit names {party}.",
            elements=[
                ElementFinding(
                    name="Matter identity",
                    state="incomplete" if mismatch else "present",
                    detail=f"Main Petition names Lakhan Mucchal; Affidavit names {party}.",
                )
            ],
            evidence=[
                EvidenceRef(
                    page=c["page"], quote=c["text"], value=c["text"], operand_id=operand
                )
                for c, operand in zip(
                    chunks,
                    ("petition_matter_identity", "affidavit_matter_identity"),
                    strict=True,
                )
            ],
        ), LlmUsage(calls=1)

    monkeypatch.setattr(workflow, "call_structured", call)
    monkeypatch.setattr(
        workflow, "serve_context_followup", AsyncMock(return_value=None)
    )
    prepared = workflow._PreparedDefectEvaluation(
        defect=defect,
        catalogue=catalogue,
        record={},
        chunks=chunks,
        layout=layout,
        check_visual_index=None,
        model="test",
        system_prompt="test",
        user_prompt="test",
        coverage=Coverage(
            scope_complete=True,
            evidence_complete=True,
            required_scope_found=True,
            document_found=True,
        ),
    )
    result = await workflow._finalize_defect_evaluation(
        prepared,
        response(
            "D-125",
            review_reason="The required matter identity from Main Petition, matter identity from Affidavit could not be verified on the reviewed pages.",
        ),
        LlmUsage(),
    )
    assert len(calls) == 1
    assert result.status == ("defect_found" if mismatch else "compliant")


def test_signed_listing_and_court_fixes_do_not_disable_index_placement_check():
    from extraction_review.scrutiny.comparison_values import apply_court_identity_policy
    from extraction_review.scrutiny.supporting_documents import (
        apply_application_scope_policy,
        apply_representation_declaration_policy,
    )

    item = response(
        "D-58",
        status="defect_found",
        elements=[
            ElementFinding(
                name="First-seven-entry placement",
                state="incomplete",
                detail="Entries 2 and 3 are under Part I.",
            )
        ],
    )
    layout = {
        4: {
            "document_part": "Index",
            "text": "Part I | Part II\nOffice Report | A |\nListing Proforma | A1-A3 |",
        }
    }
    item = apply_application_scope_policy(
        get_catalogue().defect("D-58"), item, layout, scope_complete=True
    )
    item = apply_representation_declaration_policy(
        get_catalogue().defect("D-58"),
        item,
        layout,
        _readable_visual([4]),
        scope_complete=True,
    )
    item = apply_court_identity_policy(
        get_catalogue().defect("D-58"), item, scope_complete=True
    )
    assert item.status == "defect_found"


# SCR-2026-000073: formatting, parser blanks and application ownership.
@pytest.mark.parametrize(
    "title",
    [
        "Lakhan Mucchal ... Petitioner\nVersus\nState of Madhya Pradesh ... Respondent",
        "Lakhan Mucchal.\n\n…Petitioner\nVersus\nState of Madhya Pradesh\n…Respondents",
        "- **...Petitioner:** Lakhan Mucchal\n- **... Respondent:** The State of Madhya Pradesh",
    ],
)
def test_matter_title_accepts_inline_split_and_label_before_name(title):
    from extraction_review.scrutiny.source_inventories import matches_matter_title

    layout = {
        24: {
            "document_part": "Main Petition",
            "text": "Lakhan Mucchal S/o Baje Singh versus State of Madhya Pradesh",
        }
    }
    assert matches_matter_title(title, layout)
    assert not matches_matter_title(
        title.replace("Lakhan Mucchal", "Another Person"), layout
    )
    assert not matches_matter_title(
        "Lakhan Mucchal ... Petitioner\nLakhan Mucchal ... Petitioner", layout
    )


def test_parser_affidavit_blanks_require_specific_image_fields():
    from extraction_review.scrutiny.page_evidence import apply_affidavit_blank_policy

    defect = get_catalogue().defect("D-119")
    layout = {
        33: {
            "document_part": "Affidavit",
            "text": "Paragraph one is complete: [___]\nList of dates from pages to and Petition paragraphs to: [___]",
        },
        34: {"document_part": "Affidavit", "text": "Verified on 17 July 2025."},
    }
    visual = _readable_visual([33, 34])
    for q in visual["quality_assessments"]:
        q.update(blank_fields_inspected=True, blank_fields=[])
    # Image confirms only the real page/paragraph references, not the suffixes.
    visual["quality_assessments"][0]["blank_fields"] = [
        {
            "state": "blank",
            "region": "body",
            "label": "List of dates page references",
            "reason": "The spaces after pages and to have no written numbers.",
            "bbox": {"x": 0.2, "y": 0.7, "w": 0.6, "h": 0.1},
            "confidence": 0.98,
        }
    ]
    r = apply_affidavit_blank_policy(
        defect, response("D-119", status="defect_found"), layout, visual
    )
    assert r.status == "defect_found" and len(r.elements) == 1
    assert "List of dates" in r.elements[0].name
    assert "[___]" not in r.evidence[0].quote
    # A cause-title number is outside this rule's blank-field scope.
    visual["quality_assessments"][0]["blank_fields"][0]["region"] = "cause_title"
    r = apply_affidavit_blank_policy(
        defect, response("D-119", status="defect_found"), layout, visual
    )
    assert r.status == "compliant"
    visual["quality_assessments"][1]["blank_fields_inspected"] = False
    r = apply_affidavit_blank_policy(
        defect,
        response(
            "D-119",
            status="defect_found",
            evidence=[EvidenceRef(page=33, quote="Paragraph one is complete: [___]")],
        ),
        layout,
        visual,
    )
    assert r.status == "needs_review"
    assert "physical page" in r.review_reason


def test_application_annexure_scope_is_conservative_and_shared_with_vision():
    from extraction_review.scrutiny.source_inventories import application_annexure_scope
    from extraction_review.visual.defect_scope import plan_defect_images

    defect = get_catalogue().defect("D-204")
    layout = {
        36: {
            "document_part": "Annexure P-1",
            "slot_id": "p1",
            "text": "Main Petition attachment.",
        },
        91: {
            "document_part": "Application 1",
            "slot_id": "application_1",
            "text": "APPLICATION FOR EXEMPTION\nFacts and reasons.\nPRAYER\nGrant exemption.",
        },
    }
    assert application_annexure_scope(defect, layout) == set()
    plans = plan_defect_images([defect], layout)
    assert {p.page for p in (*plans[0].pages, *plans[0].leftover_pages)} == {91}
    layout[91]["text"] += "\nAnnexure P-1 is attached."
    assert application_annexure_scope(defect, layout) is None
    # Positive parent metadata resolves attachment ownership.
    layout[36]["parent_slot_id"] = "application_1"
    assert application_annexure_scope(defect, layout) == {36}
    layout[91]["text"] = "APPLICATION FOR EXEMPTION (cover only)"
    assert application_annexure_scope(defect, layout) is None


def test_prepared_application_check_excludes_unrelated_annexures_without_global_mutation():
    import extraction_review.scrutiny_workflow as workflow

    catalogue = get_catalogue()
    defect = catalogue.defect("D-204")
    layout = {
        36: {"document_part": "Annexure P-1", "text": "Other attachment."},
        91: {
            "document_part": "Application 1",
            "text": "APPLICATION FOR EXEMPTION\nPRAYER\nGrant exemption.",
        },
    }
    chunks = [chunk(n, p["document_part"], p["text"]) for n, p in layout.items()]
    visual = _readable_visual([36, 91])
    visual["check_target_pages"] = {"D-204": [36, 91]}
    p = workflow._prepare_defect_evaluation(
        defect,
        catalogue=catalogue,
        record={},
        chunks=chunks,
        filing_type="SLP (Criminal)",
        layout=layout,
        visual_index=visual,
        model="test",
    )
    assert isinstance(p, workflow._PreparedDefectEvaluation)
    assert {c["page"] for c in p.chunks} == {91}
    assert p.coverage.scope_complete and not p.coverage.prompt_truncated
    assert p.check_visual_index["pages"] == [91]
    assert defect.inspect_parts == ["Annexures", "Application"]
    assert 36 in layout and visual["check_target_pages"]["D-204"] == [36, 91]


def test_visual_parser_preserves_blank_and_layout_assessments_without_inventing_font_size():
    target = VisualPageTarget(
        page=33, local_page=1, slot_id="affidavit", document_types=["Affidavit"]
    )
    raw = {
        "page_quality": {
            "readable": True,
            "confidence": 0.98,
            "blank_fields_inspected": True,
            "blank_fields": [
                {
                    "region": "body",
                    "state": "blank",
                    "label": "Page references",
                    "bbox": {"x": 0.1, "y": 0.5, "width": 0.5, "height": 0.1},
                    "confidence": 0.98,
                }
            ],
            "typography": {
                "body_font_size_pt": 14,
                "line_spacing": "double",
                "confidence": 0.97,
            },
        }
    }
    q = parse_vision_quality(raw, target=target)
    assert q.blank_fields_inspected and q.blank_fields[0].state == "blank"
    assert q.typography.body_font_size_pt is None
    target.native_typography = {"body_font_size_pt": 14}
    assert parse_vision_quality(raw, target=target).typography.body_font_size_pt == 14
    raw["page_quality"]["blank_fields"].append({"region": "invalid"})
    assert not parse_vision_quality(raw, target=target).blank_fields_inspected


def test_native_typography_ignores_hidden_ocr_text():
    import pymupdf

    from extraction_review.visual.render import native_typography

    for hidden in [False, True]:
        with pymupdf.open() as doc:
            p = doc.new_page()
            for i in range(5):
                p.insert_text(
                    (90, 200 + i * 32),
                    "This is a paragraph body with enough text to measure.",
                    fontsize=14,
                    render_mode=3 if hidden else 0,
                )
            measured = native_typography(doc.tobytes(), 1)
            if hidden:
                assert measured is None
            else:
                assert measured["body_font_size_pt"] == 14
                assert measured["median_baseline_gap_pt"] == 32
    assert native_typography(b"not a pdf", 1) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_pin", [False, True])
async def test_rejected_address_quote_gets_one_source_specific_recheck(
    monkeypatch, missing_pin
):
    from unittest.mock import AsyncMock

    import extraction_review.scrutiny_workflow as workflow
    from extraction_review.scrutiny.schema import LlmUsage

    catalogue = get_catalogue()
    defect = catalogue.defect("D-63").model_copy(
        update={"evaluation_config": {}, "decision_profile": None}
    )
    address = "Arun Kumar, Village Rampur, Dhar, Madhya Pradesh" + (
        "" if missing_pin else ", PIN 454001"
    )
    chunks = [
        chunk(
            24,
            "Main Petition",
            address
            + "\nState respondent: Police Station, Dhar, Madhya Pradesh, PIN 454001.",
        )
    ]
    layout = {24: {"document_part": "Main Petition", "text": chunks[0]["text"]}}
    calls = []

    async def call(**kw):
        calls.append(kw)
        assert "exact block" in kw["user_prompt"]
        return response(
            "D-63",
            status="defect_found" if missing_pin else "compliant",
            confidence=0.98,
            summary="The petitioner address lacks a PIN."
            if missing_pin
            else "The party address is complete.",
            observed=address,
            gap=None,
            review_reason="",
            elements=[
                ElementFinding(
                    name="Petitioner PIN",
                    state="missing" if missing_pin else "present",
                    detail=address,
                )
            ],
            evidence=[EvidenceRef(page=24, quote=address)],
        ), LlmUsage(calls=1)

    monkeypatch.setattr(workflow, "call_structured", call)
    monkeypatch.setattr(
        workflow, "serve_context_followup", AsyncMock(return_value=None)
    )
    prepared = workflow._PreparedDefectEvaluation(
        defect=defect,
        catalogue=catalogue,
        record={},
        chunks=chunks,
        layout=layout,
        check_visual_index=None,
        model="test",
        system_prompt="test",
        user_prompt="test",
        coverage=Coverage(
            scope_complete=True,
            evidence_complete=True,
            document_found=True,
            required_scope_found=True,
        ),
    )
    r = await workflow._finalize_defect_evaluation(
        prepared,
        response(
            "D-63",
            review_reason="No filing-page quotation was grounded as proof of the defect.",
        ),
        LlmUsage(),
    )
    assert len(calls) == 1 and r.status == (
        "defect_found" if missing_pin else "compliant"
    )


@pytest.mark.parametrize("record_exclusion", [False, True])
def test_true_copy_route_reads_split_title_certificate_and_preserves_actual_record_exclusion(
    record_exclusion,
):
    layout = {
        24: {
            "document_part": "Main Petition",
            "text": "Lakhan Mucchal versus State of Madhya Pradesh",
        },
        33: {
            "document_part": "Affidavit",
            "text": "- **...Petitioner:** Lakhan Mucchal\n- **...Respondent:** The State of Madhya Pradesh\nThe annexures filed with the SLP are true & correct copies of their respective originals.",
        },
        34: {"document_part": "Affidavit", "text": "Verification and execution."},
        35: {
            "document_part": "AOR's Certificate",
            "text": "Lakhan Mucchal\n…Petitioner\nState of Madhya Pradesh\n…Respondent\nCertified that the SLP is confined only to the pleadings before the Court whose order is challenged and the documents relied upon in those proceedings.",
        },
        37: {"document_part": "Annexure P-1", "text": "Dated 12/11/2024"},
        62: {
            "document_part": "Annexure P-5",
            "text": "An application dated 21.11.2024 was referred to in testimony.",
        },
    }
    visual = _readable_visual([33, 34], 34)
    item = response(
        "D-268",
        review_reason="The two document dates differ.",
        elements=[
            ElementFinding(
                name="Record membership",
                state="not_visible",
                detail="Two dates do not establish whether P-1 was in the record.",
            )
        ],
    )
    if record_exclusion:
        layout[62]["text"] = "Annexure P-1 was not filed before the court below."
        item.evidence = [EvidenceRef(page=62, quote=layout[62]["text"])]
    r = apply_supporting_affidavit_policy(
        get_catalogue().defect("D-268"), item, layout, [], visual
    )
    assert r.status == ("needs_review" if record_exclusion else "compliant")


@pytest.mark.asyncio
async def test_low_confidence_with_truncated_text_retries_all_pages(monkeypatch):
    from unittest.mock import AsyncMock

    import extraction_review.scrutiny_workflow as workflow
    from extraction_review.scrutiny.rules import Defect
    from extraction_review.scrutiny.schema import LlmUsage

    defect = Defect(
        check_id="D-900",
        main_category="General/Global",
        defect="A declaration is missing.",
        requirement="Every petition page must contain a declaration.",
        inspect_parts=["Main Petition"],
        where_to_look=["Main Petition"],
        how_to_cure=[],
        location_source="Test",
    )
    text = "The declaration is present. " + ("relevant filing text " * 1800)
    chunks = [chunk(n, "Main Petition", text) for n in [24, 25]]
    layout = {
        c["page"]: {"document_part": "Main Petition", "text": c["text"]} for c in chunks
    }
    calls = []

    async def call(**kwargs):
        calls.append(kwargs)
        return response(
            "D-900",
            status="compliant",
            confidence=0.98,
            summary="The declaration is present.",
            review_reason="",
            gap=None,
            elements=[
                ElementFinding(
                    name="Declaration",
                    state="present",
                    detail="The declaration is present.",
                )
            ],
            evidence=[EvidenceRef(quote="The declaration is present.")],
        ), LlmUsage(calls=1)

    monkeypatch.setattr(workflow, "call_structured", call)
    monkeypatch.setattr(
        workflow, "serve_context_followup", AsyncMock(return_value=None)
    )
    prepared = workflow._PreparedDefectEvaluation(
        defect=defect,
        catalogue=get_catalogue(),
        record={},
        chunks=chunks,
        layout=layout,
        check_visual_index=None,
        model="test",
        system_prompt="test",
        user_prompt="test",
        coverage=Coverage(
            scope_complete=False, prompt_truncated=True, document_found=True
        ),
    )
    r = await workflow._finalize_defect_evaluation(
        prepared,
        response(
            "D-900",
            gap="low_confidence",
            review_reason="The remaining text has not been read.",
        ),
        LlmUsage(),
    )
    assert len(calls) >= 2 and all(
        "complete-evidence-retry" in c["request_label"] for c in calls
    )
    assert r.coverage.scope_complete and not r.coverage.prompt_truncated


def test_field_features_cover_middle_affidavit_pages_without_expanding_other_checks():
    from extraction_review.visual.defect_scope import (
        plan_defect_images,
        visual_targets_for_plans,
    )

    catalogue = get_catalogue()
    layout = {
        n: {
            "document_part": "Affidavit",
            "slot_id": "aff",
            "local_page": n - 32,
            "text": "Affidavit body paragraph. Verification.",
        }
        for n in range(33, 39)
    }
    plans = plan_defect_images([catalogue.defect("D-119")], layout)
    targets = visual_targets_for_plans(plans)
    assert {t.page for t in targets} == set(range(33, 39))
    assert all(t.inspection_features == ["affidavit_blanks"] for t in targets)
    application = {
        91: {
            "document_part": "Application",
            "slot_id": "app",
            "local_page": 1,
            "text": "APPLICATION FOR EXEMPTION\nPRAYER\nIt is prayed that exemption be granted.",
        }
    }
    targets = visual_targets_for_plans(
        plan_defect_images([catalogue.defect("D-204")], application)
    )
    assert targets and all(t.inspection_features == ["typography"] for t in targets)
    unrelated = visual_targets_for_plans(
        plan_defect_images([catalogue.defect("D-268")], layout)
    )
    assert all(not t.inspection_features for t in unrelated)


@pytest.mark.parametrize(
    "detail",
    [
        "A 14-point measurement is recorded on page 91, but no measurement is supplied for pages 92–93.",
        "Whether the alterations were initialled is unresolved.",
        "The spacing observations do not establish an authored double-line spacing setting.",
    ],
)
def test_unverified_measurements_and_unresolved_observations_are_not_failures(detail):
    item = response(
        status="needs_review",
        elements=[ElementFinding(name="Typography", state="incomplete", detail=detail)],
        evidence=[EvidenceRef(page=91, quote="APPLICATION")],
    )
    result = apply_element_status_contract_policy(
        item, scope_complete=True, visual_required=True, visual_complete=True
    )
    assert result.status == "needs_review"
    assert result.elements[0].state == "not_visible"


def test_uncertain_element_does_not_erase_a_separate_proved_failure():
    item = response(
        elements=[
            ElementFinding(
                name="Spacing", state="incomplete", detail="The spacing is unresolved."
            ),
            ElementFinding(
                name="Legibility",
                state="incomplete",
                detail="The paragraph is visibly obscured by a black rectangle.",
            ),
        ],
        evidence=[EvidenceRef(page=92, quote="PRAYER")],
    )
    result = apply_element_status_contract_policy(
        item, scope_complete=True, visual_required=True, visual_complete=True
    )
    assert result.status == "defect_found" and result.elements[0].state == "not_visible"


@pytest.mark.parametrize(
    "complete,expected", [(False, "needs_review"), (True, "defect_found")]
)
def test_missing_order_requires_complete_scope(complete, expected):
    from extraction_review.scrutiny.schema import apply_scope_coverage_policy

    item = response(
        "D-300",
        status="defect_found",
        summary="The copy of the Sessions Court order is not included in the current filing.",
    )
    result = apply_scope_coverage_policy(
        item, scope_complete=complete, prompt_truncated=not complete
    )
    assert result.status == expected
    if not complete:
        assert result.gap == "element_page_not_in_excerpts"


def test_positive_local_blank_is_not_withheld_for_unrelated_incomplete_scope():
    from extraction_review.scrutiny.schema import apply_scope_coverage_policy

    item = response(
        "D-119",
        status="defect_found",
        summary="The affidavit paragraph range is visibly blank.",
    )
    assert (
        apply_scope_coverage_policy(item, scope_complete=False).status == "defect_found"
    )


def _filing_context_fixture():
    return {
        24: {
            "document_part": "Main Petition",
            "text": "SPECIAL LEAVE PETITION (CRIMINAL)\nLakhan Mucchal ...Petitioner\nState of Madhya Pradesh ...Respondent\nThe Annexures Numbers “P-1” to “P-13” are true copies of the documents which formed part of the records of the case in the Court below.",
        },
        35: {
            "document_part": "AOR's Certificate",
            "text": "Lakhan Mucchal ...Petitioner\nState of Madhya Pradesh ...Respondent\nNo additional facts, documents or grounds have been taken or relied upon in the Special Leave Petition.",
        },
        76: {
            "document_part": "Annexure P-9",
            "text": "MCRC No. 18029 of 2025. TRUE COPY.",
        },
        83: {
            "document_part": "Annexure P-11",
            "text": "SECOND BAIL APPLICATION UNDER SECTION 483 OF BNSS\nAnnexure-A/4 is annexed herewith.",
        },
        91: {
            "document_part": "Application 1",
            "slot_id": "app",
            "text": "APPLICATION FOR EXEMPTION ON FILING CERTIFIED COPY\nMOST RESPECTFULLY SHOWETH:\nThe High Court considered Section 483 BNSS.\nPRAYER\nGrant exemption.",
        },
    }


@pytest.mark.parametrize("code", ["D-228", "D-300"])
def test_historical_application_does_not_activate_current_application_requirement(code):
    from extraction_review.scrutiny.supporting_documents import (
        apply_application_scope_policy,
    )

    layout = _filing_context_fixture()
    item = response(
        code,
        status="defect_found",
        summary="ANNEXURE-A/4 or the earlier order is absent.",
    )
    result = apply_application_scope_policy(
        get_catalogue().defect(code), item, layout, scope_complete=True
    )
    assert result.status == "not_applicable"


@pytest.mark.parametrize(
    "variation",
    ["current_additional", "outside_range", "no_certificate", "unknown_page"],
)
def test_additional_material_scope_preserves_genuine_or_unresolved_exceptions(
    variation,
):
    from extraction_review.scrutiny.supporting_documents import (
        apply_application_scope_policy,
    )

    layout = _filing_context_fixture()
    if variation == "current_additional":
        layout[24]["text"] += (
            "\nAdditional documents not on the record are relied upon."
        )
    if variation == "outside_range":
        layout[100] = {"document_part": "Annexure P-14", "text": "New document."}
    if variation == "no_certificate":
        del layout[35]
    if variation == "unknown_page":
        layout[101] = {"text": "Unidentified page."}
    item = response("D-228", status="defect_found")
    result = apply_application_scope_policy(
        get_catalogue().defect("D-228"), item, layout, scope_complete=True
    )
    assert result.status == "defect_found"


@pytest.mark.parametrize(
    "variation", ["current_bail", "incomplete_application", "partial_scope"]
)
def test_actual_subsequent_application_or_incomplete_scope_is_not_waived(variation):
    from extraction_review.scrutiny.supporting_documents import (
        apply_application_scope_policy,
    )

    layout = _filing_context_fixture()
    if variation == "current_bail":
        layout[91]["text"] = (
            "APPLICATION FOR BAIL UNDER SECTION 483 BNSS\nPRAYER\nGrant bail on this second application."
        )
    if variation == "incomplete_application":
        layout[91]["text"] = "APPLICATION FOR EXEMPTION"
    item = response("D-300", status="defect_found")
    result = apply_application_scope_policy(
        get_catalogue().defect("D-300"),
        item,
        layout,
        scope_complete=variation != "partial_scope",
    )
    assert result.status == "defect_found"


def test_cause_title_position_aid_reads_roles_without_inventing_a_missing_role():
    from extraction_review.scrutiny.source_inventories import (
        party_status_position_context,
    )

    layout = {
        24: {
            "document_part": "Main Petition",
            "markdown": "Position of parties\n| State of Madhya Pradesh | | |",
            "words": [
                {"t": "Respondent", "x": 0.52, "y": 0.63},
                {"t": "Respondent", "x": 0.72, "y": 0.63},
            ],
        }
    }
    result = party_status_position_context(get_catalogue().defect("D-223"), layout)
    assert "x=0.52 Respondent | x=0.72 Respondent" in result
    assert "not proof of a blank PDF cell" in result
    assert not party_status_position_context(get_catalogue().defect("D-204"), layout)
    layout[24]["words"] = []
    assert not party_status_position_context(get_catalogue().defect("D-223"), layout)


def test_historical_excerpt_headers_keep_their_proceeding_ownership():
    text = _format_evidence(
        [chunk(87, "Annexure P-11", "Annexure-A/4 is annexed herewith.")]
    )
    assert "belong to its own proceeding" in text
    assert "Annexure-A/4 is annexed herewith." in text


@pytest.mark.parametrize("dots", ["...", "…"])
def test_title_matching_handles_a_role_alone_before_inline_matching(dots):
    from extraction_review.scrutiny.source_inventories import matches_matter_title

    layout = _filing_context_fixture()
    text = f"Lakhan Mucchal\n\n{dots}Petitioner\nVersus\nThe State of Madhya Pradesh\n\n{dots} Respondent"
    assert matches_matter_title(text, layout)
    assert not matches_matter_title(
        text.replace("Lakhan Mucchal", "Another Person"), layout
    )


def test_review_reason_keeps_number_after_legal_case_abbreviation():
    from extraction_review.scrutiny.schema import _compact_review_reason

    text = "The record relationship cannot be decided: MCRC No. 26089/2025 differs from MCRC No. 18029/2025."
    result = _compact_review_reason(text)
    assert "26089/2025" in result and "18029/2025" in result


def test_reviewed_index_and_refiling_notes_do_not_repeat_a_disproved_obligation():
    index = get_catalogue().defect("D-58")
    assert "first seven entries" not in index.requirement.casefold()
    assert not any("respectively" in v and "A1, A2" in v for v in index.where_to_look)
    assert "Excluding Notesheet" in index.ai_note
    assert any("AA, AB" in step and "B–B7" in step for step in index.where_to_look)
    assert any("Supreme Court cause title" in step for step in index.where_to_look)
    refiling = get_catalogue().defect("D-153")
    assert "material changes" in refiling.requirement
    assert "Equal dates satisfy" in refiling.ai_note
    assert any(
        '"VERIFICATION"' in step and '"DRAWN ON"' in step
        for step in refiling.where_to_look
    )
    assert (
        "unknown filing history" not in refiling.ai_note or "alone" in refiling.ai_note
    )


def _positioned_title_fixture():
    return {
        24: {
            "document_part": "Main Petition",
            "markdown": "Position of parties\n| | Before High Court | Before this Court |\n| Lakhan Mucchal | Petitioner | Petitioner |\n\n| | Respondent | Respondent |\n| State of Madhya Pradesh | | |",
            "words": [
                {"t": "Before", "x": 0.52, "y": 0.36},
                {"t": "Before", "x": 0.72, "y": 0.36},
                {"t": "Lakhan", "x": 0.16, "y": 0.42},
                {"t": "Mucchal", "x": 0.24, "y": 0.42},
                {"t": "Petitioner", "x": 0.52, "y": 0.46},
                {"t": "Petitioner", "x": 0.72, "y": 0.46},
                {"t": "State", "x": 0.16, "y": 0.59},
                {"t": "of", "x": 0.23, "y": 0.59},
                {"t": "Madhya", "x": 0.25, "y": 0.59},
                {"t": "Pradesh", "x": 0.34, "y": 0.59},
                {"t": "Respondent", "x": 0.52, "y": 0.63},
                {"t": "Respondent", "x": 0.72, "y": 0.63},
            ],
        }
    }


@pytest.mark.parametrize(
    "variation,expected",
    [
        ("fragmented", "compliant"),
        ("missing_role", "defect_found"),
        ("wrong_row", "defect_found"),
        ("continuation", "defect_found"),
        ("real_mismatch", "defect_found"),
    ],
)
def test_original_status_cells_repair_only_proved_markdown_blank_errors(
    variation, expected
):
    from extraction_review.scrutiny.page_evidence import apply_page_evidence_policy

    layout = _positioned_title_fixture()
    if variation == "missing_role":
        layout[24]["words"].pop()
    if variation == "wrong_row":
        layout[24]["words"][-1]["y"] = 0.9
    if variation == "continuation":
        layout[25] = {
            "document_part": "Main Petition",
            "text": "| Another Respondent | | |",
        }
    item = response(
        "D-223",
        status="defect_found",
        elements=[
            ElementFinding(
                name="Status",
                state="missing",
                detail="State respondent status cells are blank."
                if variation != "real_mismatch"
                else "The stated role contradicts the actual status below.",
            )
        ],
    )
    result = apply_page_evidence_policy(
        get_catalogue().defect("D-223"), item, layout, [], None
    )
    assert result.status == expected
    if expected == "compliant":
        assert "State of Madhya Pradesh: Respondent / Respondent" in result.observed


@pytest.mark.asyncio
@pytest.mark.parametrize("stale", [False, True])
async def test_refiling_history_recheck_resolves_current_dates_without_waiving_stale_affidavit(
    monkeypatch, stale
):
    from unittest.mock import AsyncMock

    import extraction_review.scrutiny_workflow as workflow
    from extraction_review.scrutiny.schema import LlmUsage

    layout = {
        32: {
            "document_part": "Main Petition",
            "text": "Lakhan Mucchal ...Petitioner\nState of Madhya Pradesh ...Respondent\nDrawn on: 17.07.2025",
        },
        33: {
            "document_part": "Affidavit",
            "text": "The accompanying petition facts are true and correct. Verified on "
            + ("16" if stale else "17")
            + " July 2025.",
        },
    }
    chunks = [chunk(n, p["document_part"], p["text"]) for n, p in layout.items()]
    calls = []

    async def call(**kwargs):
        calls.append(kwargs)
        return response(
            "D-153",
            status="defect_found" if stale else "compliant",
            confidence=0.99,
            summary="The affidavit predates the current draft."
            if stale
            else "The current affidavit satisfies the date and support requirements.",
            gap=None,
            review_reason="",
            elements=[
                ElementFinding(
                    name="Date",
                    state="incomplete" if stale else "present",
                    detail="Affidavit dated 16 July precedes draft 17 July."
                    if stale
                    else "Both dates are 17 July 2025.",
                ),
                ElementFinding(
                    name="Support",
                    state="present",
                    detail="The current affidavit supports the petition facts.",
                ),
            ],
            evidence=[
                EvidenceRef(page=32, quote="Drawn on: 17.07.2025"),
                EvidenceRef(page=33, quote=layout[33]["text"]),
            ],
        ), LlmUsage(calls=1)

    monkeypatch.setattr(workflow, "call_structured", call)
    monkeypatch.setattr(
        workflow, "serve_context_followup", AsyncMock(return_value=None)
    )
    prepared = workflow._PreparedDefectEvaluation(
        defect=get_catalogue().defect("D-153"),
        catalogue=get_catalogue(),
        record={},
        chunks=chunks,
        layout=layout,
        check_visual_index=None,
        model="test",
        system_prompt="test",
        user_prompt="test",
        coverage=Coverage(
            scope_complete=True,
            evidence_complete=True,
            document_found=True,
            required_scope_found=True,
        ),
    )
    result = await workflow._finalize_defect_evaluation(
        prepared,
        response("D-153", review_reason="The refiling history was not supplied."),
        LlmUsage(),
    )
    assert len(calls) == 1 and ":reasoning-recheck" in calls[0]["request_label"]
    assert result.status == ("defect_found" if stale else "compliant")


@pytest.mark.parametrize("stale", [False, True])
def test_signed_cure_only_declaration_resolves_refiling_history_without_waiving_date_failure(
    stale,
):
    from extraction_review.scrutiny.supporting_documents import (
        apply_representation_declaration_policy,
    )

    layout = _pip_layout()
    layout[1] = {
        "document_part": "AOR's Declaration",
        "text": "All defects have been duly cured. Whatever has been added/modified is the result of curing defects. Except curing the defects, nothing has been done.\nDated: 07.09.2025\nPetitioner-in-Person",
    }
    item = response(
        "D-153",
        elements=[
            ElementFinding(
                name="Current affidavit date",
                state="incomplete" if stale else "present",
                detail="The affidavit predates the draft."
                if stale
                else "Both dates are 17 July 2025.",
            ),
            ElementFinding(
                name="Supporting facts",
                state="present",
                detail="The current affidavit supports the current facts.",
            ),
            ElementFinding(
                name="Refiling status",
                state="not_visible",
                detail="The filing history is not shown, so a fresh affidavit cannot be verified.",
            ),
        ],
    )
    result = apply_representation_declaration_policy(
        get_catalogue().defect("D-153"),
        item,
        layout,
        _readable_visual([1], 1),
        scope_complete=True,
    )
    assert result.status == ("needs_review" if stale else "compliant")
    assert result.elements[-1].state == "present"
    if stale:
        assert result.elements[0].state == "incomplete"


def test_refiling_declaration_context_is_retrieved_and_rendered_but_is_not_a_dependency():
    from extraction_review.scrutiny_workflow import (
        _complete_layout_chunks_for_defect,
        _visual_index_for_defect,
    )
    from extraction_review.visual.defect_scope import (
        plan_defect_images,
        visual_targets_for_plans,
    )

    d = get_catalogue().defect("D-153")
    assert (
        "AOR's Declaration" in d.context_parts
        and "AOR's Declaration" not in d.dependency_parts
    )
    layout = {
        1: {
            "document_part": "AOR's Declaration",
            "slot_id": "decl",
            "local_page": 1,
            "text": "DECLARATION\nExcept curing the defects, nothing has been done.\nDated: 07.09.2025",
        },
        32: {
            "document_part": "Main Petition",
            "slot_id": "petition",
            "local_page": 1,
            "text": "Drawn on: 17.07.2025",
        },
        33: {
            "document_part": "Affidavit",
            "slot_id": "aff",
            "local_page": 1,
            "text": "Verified on 17 July 2025.",
        },
    }
    assert 1 in {c["page"] for c in _complete_layout_chunks_for_defect(d, [], layout)}
    targets = visual_targets_for_plans(plan_defect_images([d], layout))
    assert {t.page for t in targets} == {1, 32, 33}
    index = {
        "pages": [1, 32, 33],
        "targets": [t.model_dump() for t in targets],
        "check_target_pages": {"D-153": [1, 32, 33]},
        "marks": [],
    }
    assert 1 in _visual_index_for_defect(d, index)["pages"]


@pytest.mark.parametrize("code", ["D-73", "D-74"])
def test_current_pip_exception_precedes_manifest_absence(code):
    from extraction_review.scrutiny_workflow import _prepare_defect_evaluation

    catalogue = get_catalogue()
    layout = {
        24: {
            "document_part": "Main Petition",
            "text": "MAIN PETITION\nQuestions of law",
        },
        32: {
            "document_part": "Main Petition",
            "slot_id": "petition",
            "local_page": 9,
            "text": "Filed by Lakhan\nPETITIONER-IN-PERSON",
        },
        35: {
            "document_part": "AOR's Certificate",
            "text": "CERTIFICATE\nPETITIONER-IN-PERSON",
        },
        51: {
            "document_part": "Annexure P-4",
            "text": "Historic Advocate-on-record Code 3381",
        },
    }
    result = _prepare_defect_evaluation(
        catalogue.defect(code),
        catalogue=catalogue,
        record={},
        chunks=[],
        filing_type="SLP_CRIMINAL",
        layout=layout,
        absence_defect_parts=["Memo of Appearance", "Vakalatnama"],
        model="unused",
    )
    assert result.status == "not_applicable"
    assert result.evidence[0].document_part == "Main Petition"
    assert result.evidence[0].page == 9
    assert result.coverage.chunks_reviewed == 1


def test_historical_pip_or_conflicting_current_appointment_is_not_an_exception():
    from extraction_review.scrutiny.source_inventories import (
        current_petitioner_in_person_proof,
    )

    assert (
        current_petitioner_in_person_proof(
            {
                1: {"document_part": "Main Petition", "text": "Filed by counsel"},
                20: {"document_part": "Annexure P-1", "text": "PETITIONER-IN-PERSON"},
            }
        )
        is None
    )
    assert (
        current_petitioner_in_person_proof(
            {
                1: {"document_part": "Main Petition", "text": "PETITIONER-IN-PERSON"},
                2: {"document_part": "Vakalatnama", "text": "I appoint Advocate X"},
            }
        )
        is None
    )


@pytest.mark.parametrize(
    "detail",
    [
        "Font size is unmeasured for pages 92–93.",
        "The filed annexure was unavailable for comparison.",
        "The authority was not fully established.",
    ],
)
def test_unmeasured_or_unavailable_is_not_a_proven_failed_element(detail):
    item = response(
        status="defect_found",
        elements=[
            ElementFinding(name="Decisive field", state="incomplete", detail=detail),
        ],
        evidence=[EvidenceRef(page=92, quote="APPLICATION")],
    )
    result = apply_element_status_contract_policy(item, scope_complete=True)
    assert result.status == "needs_review"
    assert result.elements[0].state == "not_visible"


def test_specific_proven_failure_survives_an_independent_unmeasured_feature():
    item = response(
        status="defect_found",
        elements=[
            ElementFinding(
                name="Typography", state="incomplete", detail="Font size is unmeasured."
            ),
            ElementFinding(
                name="Required signature",
                state="missing",
                detail="The rendered signature field is blank.",
            ),
        ],
        evidence=[EvidenceRef(page=92, quote="Signature: ______")],
    )
    result = apply_element_status_contract_policy(item, scope_complete=True)
    assert result.status == "defect_found"
    assert [e.state for e in result.elements] == ["not_visible", "missing"]


@pytest.mark.parametrize(
    "filed_identity,entity,expected",
    [
        ("P6", "P6", "needs_review"),
        ("P6", "P11", "needs_review"),
        ("P11", "P11", "defect_found"),
    ],
)
def test_collection_comparisons_join_the_same_item_not_just_three_sources(
    filed_identity, entity, expected
):
    from extraction_review.scrutiny.schema import apply_comparison_operand_policy
    from extraction_review.scrutiny.reasoning_quality import reasoning_repair_reasons

    defect = get_catalogue().defect("D-109")
    layout = {
        5: {"document_part": "Index", "text": "ANNEXURE P-11: application dated 2025"},
        83: {
            "document_part": "Annexure " + filed_identity,
            "text": "ANNEXURE " + filed_identity + ": application dated 2024",
        },
    }
    item = response(
        status="defect_found",
        comparison_result="failed",
        elements=[
            ElementFinding(
                name="Annexure P11",
                state="incomplete",
                detail="The document date differs: 2025 versus 2024.",
            ),
        ],
        evidence=[
            EvidenceRef(
                page=5,
                quote=layout[5]["text"],
                operand_id="indexed_annexure_reference",
                entity_id="P11",
            ),
            EvidenceRef(
                page=83,
                quote=layout[83]["text"],
                operand_id="filed_annexure_reference",
                entity_id=entity,
            ),
        ],
    )
    result = apply_comparison_operand_policy(defect, item, layout)
    result = apply_element_status_contract_policy(result, scope_complete=True)
    assert result.status == expected
    if expected == "needs_review":
        assert reasoning_repair_reasons(result, defect)
        assert "different annexures" in result.review_reason


def test_completed_images_do_not_hide_a_specific_comparison_blocker():
    item = response(
        observed="The rendered pages were unavailable.",
        elements=[
            ElementFinding(
                name="Registry delay endpoint",
                state="not_visible",
                detail="The Office Report does not identify the endpoint used for its 150-day figure.",
            )
        ],
    )
    result = reconcile_review_explanation(
        get_catalogue().defect("D-362"),
        item,
        Coverage(
            scope_complete=True, visual_complete=True, visual_pages_reviewed=[7, 23]
        ),
        {},
        [],
        {"pages": [7, 23]},
    )
    assert "150-day figure" in result.review_reason
    assert "decisive visual feature" not in result.review_reason
    assert "inspected" in result.observed


@pytest.mark.parametrize(
    "filing_type,expect_annexures",
    [("SLP_CRIMINAL", False), ("ARBITRATION_PETITION", True)],
)
def test_limitation_evidence_scope_excludes_only_irrelevant_filing_type_sources(
    filing_type, expect_annexures
):
    from extraction_review.scrutiny_workflow import (
        _prepare_defect_evaluation,
        _PreparedDefectEvaluation,
    )

    catalogue = get_catalogue()
    defect = catalogue.defect("D-362")
    layout = {
        7: {"document_part": "Office Report on Limitation", "text": "Delay 150 days"},
        23: {"document_part": "Impugned Order", "text": "Order dated 26.06.2025"},
        24: {"document_part": "Main Petition", "text": "Special Leave Petition"},
        38: {"document_part": "Annexure P-1", "text": "Notice invoking arbitration"},
    }
    result = _prepare_defect_evaluation(
        defect,
        catalogue=catalogue,
        record={},
        chunks=[],
        filing_type=filing_type,
        layout=layout,
        model="unused",
    )
    assert isinstance(result, _PreparedDefectEvaluation)
    assert (38 in {c["page"] for c in result.chunks}) == expect_annexures
    assert "Annexures" in defect.inspect_parts  # shared catalogue is immutable


def test_all_batch_inventory_is_retained_without_mutating_first_pass_results():
    from extraction_review.scrutiny_workflow import _aggregate_complete_batch_responses

    batches = [
        response(
            status="compliant",
            confidence=0.9 if n == 1 else 0.8,
            evidence=[
                EvidenceRef(
                    page=n,
                    quote=f"ANNEXURE P-{n}",
                    entity_id=f"P{n}",
                    operand_id="filed_annexure_reference",
                )
            ],
            elements=[
                ElementFinding(
                    name=f"Annexure P{n}", state="present", detail="Own sources match."
                )
            ],
        )
        for n in range(1, 12)
    ]
    result = _aggregate_complete_batch_responses(batches)
    assert len(result.evidence) == len(result.elements) == 11
    assert {ref.entity_id for ref in result.evidence} == {f"P{n}" for n in range(1, 12)}
    assert len(batches[0].evidence) == 1


def test_one_matched_annexure_cannot_prove_the_entire_index_matches():
    from extraction_review.scrutiny.schema import apply_comparison_operand_policy

    layout = {
        5: {
            "document_part": "Index",
            "text": "ANNEXURE P-1: first order\nANNEXURE P-2: second order",
        },
        50: {"document_part": "Annexure P-1", "text": "ANNEXURE P-1: first order"},
    }
    item = response(
        status="compliant",
        comparison_result="passed",
        evidence=[
            EvidenceRef(
                page=5,
                quote="ANNEXURE P-1: first order",
                entity_id="P1",
                operand_id="indexed_annexure_reference",
            ),
            EvidenceRef(
                page=50,
                quote=layout[50]["text"],
                entity_id="P1",
                operand_id="filed_annexure_reference",
            ),
        ],
    )
    result = apply_comparison_operand_policy(
        get_catalogue().defect("D-109"), item, layout
    )
    assert result.status == "needs_review"
    assert "P2" in result.review_reason


def test_current_named_aor_conflicts_with_pip_route_but_historical_counsel_does_not():
    from extraction_review.scrutiny.source_inventories import (
        current_petitioner_in_person_proof,
    )

    layout = {
        1: {"document_part": "Main Petition", "text": "PETITIONER-IN-PERSON"},
        2: {
            "document_part": "Advocate's Checklist",
            "text": "Aslam Ahmed Advocate-on-record Code 3381",
        },
    }
    assert current_petitioner_in_person_proof(layout) is None
    layout[2]["document_part"] = "Annexure P-1"
    assert current_petitioner_in_person_proof(layout)[0] == 1
