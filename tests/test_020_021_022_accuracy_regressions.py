"""Cross-filing regressions using synthetic documents and pinned requirements."""

import pytest

from extraction_review.document_parts import (
    required_parts_for_defect,
    scope_current_filing_defect,
)
from extraction_review.scrutiny.page_evidence import filing_index_pages
from extraction_review.scrutiny.reasoning_quality import reasoning_repair_reasons
from extraction_review.scrutiny.rules import get_catalogue
from extraction_review.scrutiny.schema import (
    DefectResponse,
    apply_accuracy_policy,
    apply_conclusive_decision_profile_policy,
)
from extraction_review.scrutiny.source_inventories import (
    annexure_inventory_delta,
    comparison_recheck_batches,
    current_advocate_proof,
    display_annexure_reference,
)
from extraction_review.scrutiny_workflow import (
    _prepare_defect_evaluation,
    run_selection_audit,
)


def reply(status="needs_review"):
    return DefectResponse(
        check_id="synthetic",
        status=status,
        confidence=0.8,
        summary="The source needs assessment.",
        evidence=[],
    )


def mixed_series():
    return {
        1: {
            "document_part": "Index",
            "text": "| Annexure-A1 first order | 13-54 |\n| Annexure-A2 second order | 55-105 |",
        },
        2: {"document_part": "Annexure A-2", "text": "ANNEXURE A-2\nSecond order"},
    }


def test_missing_application_series_attachment_is_not_hidden_by_p_series_only_parser():
    delta = annexure_inventory_delta(mixed_series())
    assert delta["missing"] == ["A1"] and delta["filed"] == {"A2"}
    assert delta["expected"]["A1"][0][0] == 1


def test_unknown_or_conflicting_ownership_cannot_prove_attachment_absence():
    layout = mixed_series()
    layout[3] = {"document_part": "Unidentified", "text": "Unclassified document"}
    assert annexure_inventory_delta(layout) is None
    layout[3] = {
        "document_part": "Annexure P-3",
        "text": "ANNEXURE A-1\nAn earlier proceeding's exhibit",
    }
    assert annexure_inventory_delta(layout) is None


def test_narrative_reference_is_not_an_actual_attachment():
    layout = mixed_series()
    layout[3] = {
        "document_part": "Application 1",
        "text": "The applicant refers to Annexure A-1, which is not enclosed.",
    }
    assert annexure_inventory_delta(layout)["missing"] == ["A1"]


@pytest.mark.parametrize(
    ("mark", "shown"), [("A2", "A-2"), ("P12", "P-12"), ("RII3", "R-II/3")]
)
def test_series_identity_is_retained(mark, shown):
    assert display_annexure_reference(mark) == shown


def test_missing_attachment_has_its_own_index_proof():
    defect = get_catalogue().defect("D-109")
    result = apply_accuracy_policy(
        defect,
        reply(),
        mixed_series(),
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )
    assert result.status == "defect_found" and "A-1" in result.summary
    assert result.evidence[0].page == 1 and "Annexure-A1" in result.evidence[0].quote


def application_packet():
    return {
        1: {
            "slot_id": "index",
            "local_page": 1,
            "document_part": "Index",
            "text": "IN THE SUPREME COURT OF INDIA\nFirst Person …PETITIONER\nVERSUS\nOther Person …RESPONDENT\nINDEX\n| Particulars | Page No. |\n| Application | 1-4 |\n| Annexure A-2 | 5-9 |\nFILED BY:\nCounsel Name\nAdvocate for Respondent No. 3",
        },
        2: {
            "slot_id": "application_1",
            "local_page": 1,
            "document_part": "Application 1",
            "text": "IN THE SUPREME COURT OF INDIA\nFirst Person …PETITIONER\nVERSUS\nOther Person …RESPONDENT\nAPPLICATION SEEKING CLARIFICATION\nPRAYER\nClarify the prior directions.\nFILED BY:\nCounsel Name\nADVOCATE FOR THE RESPONDNET NO. 3",
        },
    }


def test_explicit_filing_memo_index_alternative_accepts_standalone_application_index():
    defect = get_catalogue().defect("D-326")
    assert filing_index_pages(defect, application_packet()) == [1]


def test_index_for_other_matter_does_not_satisfy_alternative():
    layout = application_packet()
    layout[1]["text"] = layout[1]["text"].replace("First Person", "Unrelated Person")
    assert filing_index_pages(get_catalogue().defect("D-326"), layout) == []


def test_office_report_has_current_filing_context_for_its_refiling_branch():
    original = get_catalogue().defect("D-62")
    layout = {
        1: {"document_part": "Cover Page", "text": "Registry return annotation"},
        2: {"document_part": "Filing Memo", "text": "Current filing memo"},
        3: {"document_part": "Index", "text": "Current Index"},
        4: {"document_part": "Office Report on Limitation", "text": "Office Report"},
        5: {"document_part": "Annexure P-1", "text": "Historical return"},
    }
    scoped = scope_current_filing_defect(original, "SLP_CIVIL", layout)
    assert {"Cover Page", "Filing Memo", "Index"}.issubset(scoped.context_parts)
    assert "Annexure P-1" not in scoped.context_parts
    assert scoped.requirement == original.requirement


def test_joint_execution_check_uses_application_in_a_standalone_ma():
    original = get_catalogue().defect("D-112")
    scoped = scope_current_filing_defect(
        original, "MISCELLANEOUS_APPLICATION", application_packet()
    )
    assert "Main Petition" not in required_parts_for_defect(scoped)
    assert "Application" in required_parts_for_defect(scoped)
    assert "Main Petition" in required_parts_for_defect(original)
    prepared = _prepare_defect_evaluation(
        original,
        catalogue=get_catalogue(),
        record={},
        chunks=[],
        layout=application_packet(),
        filing_type="MISCELLANEOUS_APPLICATION",
        model="unused-no-inference",
    )
    assert "## Current filing scope" in prepared.user_prompt
    assert "every current Application" in prepared.user_prompt
    assert scoped.requirement == original.requirement
    assert (
        scope_current_filing_defect(original, "SLP_CIVIL", application_packet())
        is original
    )


def test_petition_only_rule_is_not_transferred_to_an_application():
    original = get_catalogue().defect("D-162")
    assert (
        scope_current_filing_defect(
            original, "MISCELLANEOUS_APPLICATION", application_packet()
        )
        is original
    )


def test_current_counsel_route_does_not_need_a_new_main_petition_or_invented_code():
    layout = application_packet()
    proof = current_advocate_proof({2: layout[2]})
    assert proof and proof[0] == 2
    result = apply_conclusive_decision_profile_policy(
        get_catalogue().defect("D-103"),
        reply(),
        layout,
        scope_complete=True,
        filing_type="MISCELLANEOUS_APPLICATION",
    )
    assert result.status == "not_applicable" and result.evidence[0].page == 2


def test_in_person_permission_shortcut_requires_current_ma_not_annexed_counsel():
    layout = application_packet()
    layout[2]["document_part"] = "Annexure P-1"
    result = apply_conclusive_decision_profile_policy(
        get_catalogue().defect("D-103"),
        reply(),
        layout,
        scope_complete=True,
        filing_type="MISCELLANEOUS_APPLICATION",
    )
    assert result.status == "needs_review"
    layout = application_packet()
    layout[2]["text"] += "\nPetitioner-in-person"
    result = apply_conclusive_decision_profile_policy(
        get_catalogue().defect("D-103"),
        reply(),
        layout,
        scope_complete=True,
        filing_type="MISCELLANEOUS_APPLICATION",
    )
    assert result.status == "needs_review"


def test_counsel_ma_resolves_before_missing_main_petition_shortcut():
    defect = get_catalogue().defect("D-103")
    result = _prepare_defect_evaluation(
        defect,
        catalogue=get_catalogue(),
        record={},
        chunks=[],
        filing_type="MISCELLANEOUS_APPLICATION",
        layout=application_packet(),
        model="unused-no-inference",
    )
    assert (
        result.status == "not_applicable" and result.evidence[0].page == 1
    )  # application-local page


@pytest.mark.parametrize("status", ["compliant", "not_applicable", "needs_review"])
def test_all_petitioners_are_rechecked_even_after_a_first_party_match(status):
    reasons = reasoning_repair_reasons(reply(status), get_catalogue().defect("D-287"))
    assert any("every current petitioner row" in r for r in reasons)


def test_party_recheck_keeps_continuations_with_the_order():
    defect = get_catalogue().defect("D-287")
    chunks = [
        {
            "chunk_kind": "page",
            "page": n,
            "slot_id": "petition",
            "document_part": "Main Petition",
            "text": (
                "| Additional Person | Petitioner |"
                if n == 4
                else "First Person and cause-title continuation"
            ),
        }
        for n in range(1, 5)
    ]
    chunks.append(
        {
            "chunk_kind": "page",
            "page": 5,
            "slot_id": "order",
            "document_part": "Impugned Order",
            "text": "First Person versus Other Person",
        }
    )
    batches = comparison_recheck_batches(defect, chunks, {})
    assert batches and any({4, 5}.issubset({c["page"] for c in b}) for _, b in batches)


def test_affirmation_route_packet_includes_the_record_declaration():
    defect = get_catalogue().defect("D-268")
    chunks = [
        {
            "chunk_kind": "page",
            "page": 1,
            "slot_id": "petition",
            "document_part": "Main Petition",
            "text": "DECLARATION IN TERMS OF RULE 5\nThe annexures formed part of the record of the court below.",
        },
        {
            "chunk_kind": "page",
            "page": 2,
            "slot_id": "affidavit",
            "document_part": "Affidavit",
            "text": "The annexures are true copies of their originals.",
        },
    ]
    batches = comparison_recheck_batches(defect, chunks, {})
    assert batches and {1, 2}.issubset(
        {c["page"] for _, batch in batches for c in batch}
    )
    assert any(
        "affirmation route" in r for r in reasoning_repair_reasons(reply(), defect)
    )


def test_every_loaded_catalogue_row_has_a_selection_disposition(monkeypatch):
    monkeypatch.setenv("SCRUTINY_DEFECTS", "all")
    base = get_catalogue().defect("D-55")
    excluded = base.model_copy(update={"check_id": "D-56"})
    disabled = base.model_copy(update={"check_id": "D-57", "is_enabled": False})
    catalogue = get_catalogue().model_copy(
        update={"defects": [base, excluded, disabled]}
    )
    audit = run_selection_audit(catalogue, [base], ["D-56"])
    assert set(audit) == {"D-55", "D-56", "D-57"}
    assert audit["D-55"]["selection"] == "selected"
    assert audit["D-56"]["selection"] == "excluded_by_request"
    assert audit["D-57"]["selection"] == "disabled_in_catalogue"


def prayer_gap_layout():
    return {
        30: {
            "slot_id": "application_1",
            "local_page": 3,
            "document_part": "Application 1",
            "markdown": "PRAYER\nIt is most respectfully prayed that this Hon'ble Court be pleased to:",
        },
        31: {
            "slot_id": "application_1",
            "local_page": 4,
            "document_part": "Application 1",
            "markdown": "419\n08.05.2026",
        },
    }


def test_ocr_empty_prayer_continuation_is_selected_for_source_transcription():
    from extraction_review.visual.defect_scope import (
        plan_defect_images,
        visual_targets_for_plans,
    )

    plans = plan_defect_images([get_catalogue().defect("D-206")], prayer_gap_layout())
    targets = visual_targets_for_plans(plans)
    assert {p.page for p in targets} == {30, 31}
    assert all("source_text" in p.inspection_features for p in targets)


def test_prayer_recovery_cannot_join_another_application_or_another_local_page():
    from extraction_review.visual.defect_scope import plan_defect_images

    for key, value in [("slot_id", "application_2"), ("local_page", 7)]:
        layout = prayer_gap_layout()
        layout[31][key] = value
        assert plan_defect_images([get_catalogue().defect("D-206")], layout) == []


def test_normal_prayer_text_does_not_request_extra_images():
    from extraction_review.visual.defect_scope import plan_defect_images

    layout = prayer_gap_layout()
    layout[31]["markdown"] = (
        "Grant leave to file the accompanying petition against the challenged judgment and pass such other orders as are appropriate."
    )
    assert plan_defect_images([get_catalogue().defect("D-206")], layout) == []


def recovered_quality():
    return {
        "pages": [31],
        "quality_assessments": [
            {
                "page": 31,
                "slot_id": "application_1",
                "local_page": 4,
                "readable": True,
                "recovered_text": [
                    {
                        "text": "Grant leave to file the accompanying petition.",
                        "bbox": {"x": 0.1, "y": 0.2, "w": 0.7, "h": 0.15},
                        "confidence": 0.96,
                    }
                ],
            }
        ],
    }


def test_visual_recovery_is_bound_to_source_and_reaches_prompt_without_mutating_parse():
    from extraction_review.layout_index import (
        merge_visual_page_text,
        page_text_with_layout,
    )
    from extraction_review.scrutiny.prompts import _format_evidence

    original = prayer_gap_layout()
    merged = merge_visual_page_text(original, recovered_quality())
    assert "visual_text" not in original[31]
    text = page_text_with_layout(merged[31])
    assert "Grant leave to file" in text and "same page image" in text
    chunks = [
        {
            "chunk_kind": "page",
            "page": 31,
            "document_part": "Application 1",
            "text": original[31]["markdown"],
        }
    ]
    assert "Grant leave to file" in _format_evidence(chunks, merged)
    assert page_text_with_layout(merged[31], text) == text


@pytest.mark.parametrize(
    ("key", "value"),
    [("slot_id", "another-source"), ("local_page", 9), ("readable", False)],
)
def test_visual_recovery_rejects_mismatched_or_unreadable_source(key, value):
    from extraction_review.layout_index import merge_visual_page_text

    quality = recovered_quality()
    quality["quality_assessments"][0][key] = value
    assert "visual_text" not in merge_visual_page_text(prayer_gap_layout(), quality)[31]


def test_visual_recovery_rejects_low_confidence_or_out_of_bounds_span():
    from extraction_review.layout_index import merge_visual_page_text

    for confidence, bbox in [
        (0.5, {"x": 0.1, "y": 0.2, "w": 0.7, "h": 0.15}),
        (0.96, {"x": 0.9, "y": 0.2, "w": 0.7, "h": 0.15}),
    ]:
        quality = recovered_quality()
        span = quality["quality_assessments"][0]["recovered_text"][0]
        span.update(confidence=confidence, bbox=bbox)
        assert (
            "visual_text"
            not in merge_visual_page_text(prayer_gap_layout(), quality)[31]
        )


def test_transcription_is_accepted_only_for_requested_feature():
    from extraction_review.visual.detect import parse_vision_quality
    from extraction_review.visual.schema import VisualPageTarget

    target = VisualPageTarget(
        page=31,
        slot_id="application_1",
        local_page=4,
        document_types=["Application 1"],
        inspection_features=["source_text"],
    )
    raw = {"page_quality": recovered_quality()["quality_assessments"][0]}
    assert (
        parse_vision_quality(raw, target=target)
        .recovered_text[0]
        .text.startswith("Grant leave")
    )
    assert (
        parse_vision_quality(
            raw, target=target.model_copy(update={"inspection_features": []})
        ).recovered_text
        == []
    )


def test_lr_application_presence_reads_the_continued_prayer():
    layout = {
        1: {
            "slot_id": "application_1",
            "local_page": 1,
            "document_part": "Application 1",
            "markdown": "APPLICATION FOR BRINGING ON RECORD THE LEGAL REPRESENTATIVES\nPRAYER\nIt is prayed that the Court may:",
        },
        2: {
            "slot_id": "application_1",
            "local_page": 2,
            "document_part": "Application 1",
            "markdown": "a) Bring on record the legal heirs of the deceased party; and\nFILED BY\nCounsel",
        },
    }
    result = apply_conclusive_decision_profile_policy(
        get_catalogue().defect("D-96"), reply(), layout, scope_complete=True
    )
    assert result.status == "compliant" and {r.page for r in result.evidence} == {1, 2}
    # A header alone or a prayer inside an annexed record cannot satisfy it.
    layout[2]["document_part"] = "Annexure P-1"
    result = apply_conclusive_decision_profile_policy(
        get_catalogue().defect("D-96"), reply(), layout, scope_complete=True
    )
    assert result.status == "needs_review"


def test_fresh_slp_relief_does_not_activate_a_historical_restoration_clock():
    layout = {
        1: {
            "slot_id": "petition",
            "local_page": 1,
            "document_part": "Main Petition",
            "markdown": "The court below earlier dismissed a restoration application.\nMAIN PRAYER\nGrant special leave to appeal against the challenged judgment.\nINTERIM RELIEF\nStay operation of the judgment.",
        }
    }
    result = apply_conclusive_decision_profile_policy(
        get_catalogue().defect("D-2"),
        reply(),
        layout,
        scope_complete=True,
        filing_type="SLP_CIVIL",
    )
    assert result.status == "not_applicable"
    layout[1]["markdown"] = "MAIN PRAYER\nRestore the dismissed petition."
    result = apply_conclusive_decision_profile_policy(
        get_catalogue().defect("D-2"),
        reply(),
        layout,
        scope_complete=True,
        filing_type="SLP_CIVIL",
    )
    assert result.status == "needs_review"


def code_layout(other="3387"):
    return {
        1: {
            "document_part": "AOR's Certificate",
            "text": "CERTIFICATE\nFILED BY\nCounsel Name\nAOR for Appellant\nCode No. 3387",
        },
        2: {
            "document_part": "Memo of Appearance, Vakalatnama",
            "text": "Yours Faithfully\nCounsel Name\nAdvocate-on-Record\nAOR Code-"
            + other,
        },
    }


@pytest.mark.parametrize(
    ("code", "expected"), [("3387", "compliant"), ("1144", "defect_found")]
)
def test_explicit_aor_code_comparison_uses_the_complete_combined_instrument(
    code, expected
):
    result = apply_conclusive_decision_profile_policy(
        get_catalogue().defect("D-60"), reply(), code_layout(code), scope_complete=True
    )
    assert result.status == expected and {e.page for e in result.evidence} == {1, 2}


def test_aor_comparison_does_not_waive_an_added_requirement_or_guess_ambiguous_codes():
    defect = get_catalogue().defect("D-60")
    extended = defect.model_copy(
        update={
            "requirement": defect.requirement + " The certificate must also be dated.",
            "requirement_ai": None,
        }
    )
    assert (
        apply_conclusive_decision_profile_policy(
            extended, reply(), code_layout(), scope_complete=True
        ).status
        == "needs_review"
    )
    layout = code_layout()
    layout[2]["text"] += "\nOther AOR Code-1144"
    assert (
        apply_conclusive_decision_profile_policy(
            defect, reply(), layout, scope_complete=True
        ).status
        == "needs_review"
    )


def test_non_bail_exemption_does_not_activate_a_bail_history_rule():
    defect = get_catalogue().defect("D-299")
    layout = {
        1: {
            "slot_id": "application_1",
            "local_page": 1,
            "document_part": "Application 1",
            "text": "APPLICATION FOR EXEMPTION FROM FILING OFFICIAL TRANSLATION\nThe earlier bail application was rejected.",
        }
    }
    result = apply_accuracy_policy(
        defect,
        reply(),
        layout,
        scope_complete=True,
        visual_required=False,
        visual_complete=False,
    )
    assert result.status == "not_applicable"


def test_restoring_lower_court_writ_is_not_restoring_a_supreme_court_appeal():
    layout = {
        1: {
            "slot_id": "petition",
            "local_page": 1,
            "document_part": "Main Petition",
            "markdown": "MAIN PRAYER\n(a) Grant Special Leave to Appeal against the impugned High Court order;\n(b) Restore WRIT-B before the High Court and direct adjudication on merits;",
        }
    }
    result = apply_conclusive_decision_profile_policy(
        get_catalogue().defect("D-2"),
        reply(),
        layout,
        scope_complete=True,
        filing_type="SLP_CIVIL",
    )
    assert result.status == "not_applicable"
    layout[1]["markdown"] = (
        "MAIN PRAYER\nGrant Special Leave to Appeal;\nRestore the appeal dismissed for default by this Supreme Court;"
    )
    assert (
        apply_conclusive_decision_profile_policy(
            get_catalogue().defect("D-2"),
            reply(),
            layout,
            scope_complete=True,
            filing_type="SLP_CIVIL",
        ).status
        == "needs_review"
    )


def test_unknown_second_application_does_not_become_exemption_by_default():
    layout = {
        1: {
            "slot_id": "application_1",
            "local_page": 1,
            "document_part": "Application 1",
            "text": "APPLICATION FOR EXEMPTION FROM FILING OFFICIAL TRANSLATION",
        },
        2: {
            "slot_id": "application_2",
            "local_page": 1,
            "document_part": "Application 2",
            "text": "",
        },
    }
    assert (
        apply_accuracy_policy(
            get_catalogue().defect("D-299"),
            reply(),
            layout,
            scope_complete=True,
            visual_required=False,
            visual_complete=False,
        ).status
        == "needs_review"
    )


def test_scrambled_translation_exemption_title_uses_the_actual_covering_prayer():
    layout = {
        1: {
            "slot_id": "application_1",
            "local_page": 1,
            "document_part": "Application 1",
            "markdown": "APPLICATION FOR EXEMPTION FROM TRANSLATIONS\n\nFILING OFFICIAL",
        },
        2: {
            "slot_id": "application_1",
            "local_page": 2,
            "document_part": "Application 1",
            "markdown": "PRAYER\nExempt the Petitioner from filing official English translations of Annexures P-1, P-2 and P-3.",
        },
        3: {
            "slot_id": "p1",
            "local_page": 1,
            "document_part": "Annexure P-1",
            "markdown": "Document",
        },
        4: {
            "slot_id": "p3",
            "local_page": 1,
            "document_part": "Annexure P-3",
            "markdown": "Document",
        },
    }
    result = apply_conclusive_decision_profile_policy(
        get_catalogue().defect("D-69"), reply(), layout, scope_complete=True
    )
    assert result.status == "compliant" and result.evidence[0].page == 2
    layout[2]["markdown"] = (
        "PRAYER\nExempt the Petitioner from filing official English translations of Annexure P1."
    )
    assert (
        apply_conclusive_decision_profile_policy(
            get_catalogue().defect("D-69"), reply(), layout, scope_complete=True
        ).status
        == "needs_review"
    )


def test_index_folio_comparison_receives_actual_documents_not_only_index():
    from extraction_review.scrutiny_workflow import _PreparedDefectEvaluation

    defect = get_catalogue().defect("D-58")
    layout = {
        1: {
            "slot_id": "index",
            "local_page": 1,
            "document_part": "Index",
            "text": "INDEX\nApplication pages 1-12; Annexure A2 pages 55-105",
        },
        2: {
            "slot_id": "application_1",
            "local_page": 8,
            "document_part": "Application 1",
            "text": "8\nLast submitted application body page",
        },
        3: {
            "slot_id": "affidavit",
            "local_page": 1,
            "document_part": "Affidavit",
            "text": "11\nAFFIDAVIT",
        },
        4: {
            "slot_id": "annexure_a2",
            "local_page": 1,
            "document_part": "Annexure A-2",
            "text": "55\nANNEXURE A-2",
        },
    }
    scoped = scope_current_filing_defect(defect, "MISCELLANEOUS_APPLICATION", layout)
    assert {"Application 1", "Affidavit", "Annexure A-2"}.issubset(scoped.context_parts)
    prepared = _prepare_defect_evaluation(
        defect,
        catalogue=get_catalogue(),
        record={},
        chunks=[],
        filing_type="MISCELLANEOUS_APPLICATION",
        layout=layout,
        model="unused-no-inference",
    )
    assert isinstance(prepared, _PreparedDefectEvaluation)
    assert {c["page"] for c in prepared.chunks} == {1, 2, 3, 4}
    assert "Last submitted application body page" in prepared.user_prompt


@pytest.mark.parametrize("code", ["D-162", "D-165"])
def test_substantive_sections_are_reread_even_when_first_answer_was_compliant(code):
    reasons = reasoning_repair_reasons(reply("compliant"), get_catalogue().defect(code))
    assert any("section" in reason for reason in reasons)


def test_true_copy_check_can_read_the_current_supporting_affirmation():
    defect = get_catalogue().defect("D-126")
    layout = {
        1: {"document_part": "Annexure A-2", "text": "Current attachment"},
        2: {
            "document_part": "Affidavit",
            "text": "The annexures are true copies of their originals.",
        },
    }
    scoped = scope_current_filing_defect(defect, "MISCELLANEOUS_APPLICATION", layout)
    assert "Affidavit" in scoped.context_parts


def test_correct_translation_title_does_not_waive_uncovered_annexures():
    layout = {
        1: {
            "slot_id": "application_1",
            "local_page": 1,
            "document_part": "Application 1",
            "markdown": "APPLICATION FOR EXEMPTION FROM FILING OFFICIAL TRANSLATION\n\nPRAYER\nExempt the Petitioner from filing official English translations of Annexure P1.",
        },
        2: {"document_part": "Annexure P-1", "text": "Document"},
        3: {"document_part": "Annexure P-3", "text": "Another document"},
    }
    assert (
        apply_conclusive_decision_profile_policy(
            get_catalogue().defect("D-69"), reply(), layout, scope_complete=True
        ).status
        == "needs_review"
    )


def test_exemption_heading_cannot_hide_an_actual_bail_prayer():
    layout = {
        1: {
            "slot_id": "application_1",
            "local_page": 1,
            "document_part": "Application 1",
            "text": "APPLICATION FOR EXEMPTION FROM FILING OFFICIAL TRANSLATION\n\nPRAYER\nRelease the applicant on interim bail.",
        }
    }
    assert (
        apply_accuracy_policy(
            get_catalogue().defect("D-299"),
            reply(),
            layout,
            scope_complete=True,
            visual_required=False,
            visual_complete=False,
        ).status
        == "needs_review"
    )
