"""Deterministic transactional tests for bounded page-map reconciliation."""

from extraction_review.structure_split import (
    PageClassification,
    PageUnit,
    _preserve_repeated_poa_packet,
    classify_page,
    reconcile_compiled_split,
    validate_reconciliation_page_map,
)


def test_repeated_indexes_remain_nested_in_poa_packet() -> None:
    baseline = {page: ["PoA/BR"] for page in range(469, 489)}
    proposed = {
        page: (["Index"] if (page - 470) % 4 == 0 else ["Undefined"])
        for page in range(469, 489)
    }
    texts = {
        page: (
            "INDEX\nParticulars\nPage No."
            if proposed[page] == ["Index"]
            else "CERTIFIED TRUE COPY OF BOARD RESOLUTION authorising the attorney holder"
        )
        for page in range(469, 489)
    }

    result = _preserve_repeated_poa_packet(
        baseline,
        proposed,
        texts,
        page_count=488,
    )

    assert all(result[page] == ["PoA/BR"] for page in range(469, 489))


def test_poa_packet_does_not_absorb_real_outer_application() -> None:
    baseline = {page: ["PoA/BR"] for page in range(1, 7)}
    proposed = {
        1: ["Index"],
        2: ["Undefined"],
        3: ["Index"],
        4: ["Undefined"],
        5: ["Application 1"],
        6: ["Application 1"],
    }
    texts = {
        1: "INDEX\nParticulars\nPage No.",
        2: "BOARD RESOLUTION authorising a director",
        3: "INDEX\nParticulars\nPage No.",
        4: "POWER OF ATTORNEY",
        5: "IN THE SUPREME COURT OF INDIA\nAPPLICATION FOR EXEMPTION",
        6: "application continuation",
    }

    assert _preserve_repeated_poa_packet(
        baseline,
        proposed,
        texts,
        page_count=6,
    ) == proposed


def _strong(page: int, document_type: str, signal: str) -> PageClassification:
    return PageClassification(
        page=page,
        document_type=document_type,
        confidence=0.97,
        signals=(signal,),
    )


def test_merges_adjacent_same_document_segments_and_audits_operation() -> None:
    operations = []
    result, changes = reconcile_compiled_split(
        {1: ["Main Petition"], 2: ["Application 1"]},
        {1: ["Main Petition"], 2: ["Main Petition"]},
        [_strong(2, "Main Petition", "form28_lookalike")],
        {1: "FORM 28", 2: "continuation of petition"},
        page_count=2,
        operation_log=operations,
        page_units=[
            PageUnit(pdf_page=1, text="FORM 28"),
            PageUnit(pdf_page=2, text="continuation of petition"),
        ],
    )

    assert result == {1: ["Main Petition"], 2: ["Main Petition"]}
    assert [change.page for change in changes] == [2]
    operation = next(item for item in operations if item.status == "accepted")
    assert operation.operation_type == "merge_segments"
    assert operation.validation["structural"]["single_physical_owner"] is True


def test_splits_merged_segment_at_explicit_outer_annexure_boundary() -> None:
    operations = []
    result, _ = reconcile_compiled_split(
        {1: ["Main Petition"], 2: ["Main Petition"], 3: ["Main Petition"]},
        {1: ["Main Petition"], 2: ["Main Petition"], 3: ["Annexure P-9"]},
        [_strong(3, "Annexure P-9", "annexure_stamp")],
        {1: "FORM 28", 2: "petition continuation", 3: "ANNEXURE P-9"},
        page_count=3,
        operation_log=operations,
        page_units=[
            PageUnit(pdf_page=1, text="FORM 28"),
            PageUnit(pdf_page=2, text="petition continuation"),
            PageUnit(pdf_page=3, text="ANNEXURE P-9"),
        ],
    )

    assert result[3] == ["Annexure P-9"]
    assert any(item.operation_type == "split_segment" for item in operations)


def test_relabels_unidentified_complete_segment_from_outer_boundary() -> None:
    operations = []
    result, _ = reconcile_compiled_split(
        {1: ["Unidentified"], 2: ["Unidentified"]},
        {1: ["Annexure P-9"], 2: ["Annexure P-9"]},
        [_strong(1, "Annexure P-9", "annexure_stamp")],
        {1: "ANNEXURE P-9", 2: "order continuation"},
        page_count=2,
        operation_log=operations,
        page_units=[
            PageUnit(pdf_page=1, text="ANNEXURE P-9"),
            PageUnit(pdf_page=2, text="order continuation"),
        ],
    )

    assert result == {1: ["Annexure P-9"], 2: ["Annexure P-9"]}
    assert any(item.operation_type == "relabel_segment" for item in operations)


def test_moves_captionless_signature_continuation_to_anchored_segment() -> None:
    operations = []
    result, _ = reconcile_compiled_split(
        {1: ["Main Petition"], 2: ["Affidavit"]},
        {1: ["Main Petition"], 2: ["Main Petition"]},
        [_strong(1, "Main Petition", "form28_lookalike")],
        {1: "FORM 28", 2: "Signed by petitioner"},
        page_count=2,
        operation_log=operations,
        page_units=[
            PageUnit(pdf_page=1, text="FORM 28"),
            PageUnit(
                pdf_page=2,
                text="Signed by petitioner",
                signature_detected=True,
                paragraph_continues_previous=True,
            ),
        ],
    )

    assert result[2] == ["Main Petition"]
    assert any(item.operation_type == "boundary_adjustment" for item in operations)


def test_directly_opened_volume_cover_is_not_absorbed_into_prior_annexure() -> None:
    operations = []
    baseline = {
        1: ["Annexure P-2"],
        2: ["Cover Page"],
        3: ["Index"],
    }
    proposed = {
        1: ["Annexure P-2"],
        2: ["Annexure P-2"],
        3: ["Index"],
    }

    result, changes = reconcile_compiled_split(
        baseline,
        proposed,
        [
            _strong(2, "Cover Page", "outer_anchor"),
            _strong(3, "Index", "outer_anchor"),
        ],
        {
            1: "ANNEXURE P-2 continuation",
            2: "IN THE SUPREME COURT OF INDIA\nPAPER BOOK\nVOL-II",
            3: "INDEX\nS.No. Particulars Page No.",
        },
        page_count=3,
        operation_log=operations,
        authoritative_boundary_pages=[2, 3],
    )

    assert result == baseline
    assert changes == []
    rejected = next(item for item in operations if item.proposed_pages == (2,))
    assert rejected.status in {"dismissed", "left_for_review"}


def test_historical_order_heading_inside_annexure_is_not_split() -> None:
    operations = []
    baseline = {1: ["Annexure P-9"], 2: ["Annexure P-9"]}
    result, _ = reconcile_compiled_split(
        baseline,
        baseline,
        [_strong(2, "Impugned Order", "centered_title")],
        {1: "ANNEXURE P-9", 2: "JUDGMENT OF THE HIGH COURT"},
        page_count=2,
        operation_log=operations,
        page_units=[
            PageUnit(pdf_page=1, text="ANNEXURE P-9"),
            PageUnit(pdf_page=2, text="JUDGMENT OF THE HIGH COURT"),
        ],
    )

    assert result == baseline
    assert not [item for item in operations if item.status == "accepted"]


def test_indexed_annexure_range_encloses_protected_nested_application() -> None:
    operations = []
    baseline = {
        1: ["Annexure P-7"],
        2: ["Application"],
        3: ["Application"],
    }
    proposed = {page: ["Annexure P-7"] for page in range(1, 4)}
    result, _ = reconcile_compiled_split(
        baseline,
        proposed,
        [],
        {
            1: "ANNEXURE P-7\nLower-court application packet",
            2: "APPLICATION UNDER SECTION 10 CPC",
            3: "AFFIDAVIT IN SUPPORT OF THE SECTION 10 APPLICATION",
        },
        page_count=3,
        operation_log=operations,
        proposal_evidence_by_page={
            2: ["master_index_and_folio"],
            3: ["master_index_and_folio"],
        },
        protected_segments=[
            {
                "category": "Application",
                "start_page": 2,
                "end_page": 3,
                "protected": True,
            }
        ],
    )

    assert result == proposed
    assert not any(
        item.status == "dismissed" and "protected_llama_segment" in item.evidence
        for item in operations
    )


def test_consecutive_outer_annexure_envelope_contains_nested_documents() -> None:
    operations = []
    baseline = {
        1: ["Annexure A-15"],
        2: ["Index"],
        3: ["Memo of Parties"],
        4: ["Annexures"],
        5: ["uncategorized"],
        6: ["uncategorized"],
        7: ["Annexure A-16"],
    }
    proposed = {
        **{page: ["Annexure A-15"] for page in range(1, 7)},
        7: ["Annexure A-16"],
    }
    texts = {
        1: "303\nANNEXURE A-15\nBEFORE THE NCLAT",
        2: "304\nBEFORE THE NCLAT\nINDEX\nS.NO PARTICULARS PAGE NO",
        3: "305\nBEFORE THE NCLAT\nMEMO OF PARTIES",
        4: "306\nMEMORANDUM OF APPEAL UNDER SECTION 61 IBC",
        5: "307\nBEFORE THE NCLAT\nAFFIDAVIT",
        6: "308\nVERIFICATION\nDEPONENT",
        7: "309\nANNEXURE A-16\nRECORD OF PROCEEDINGS",
    }

    result, _ = reconcile_compiled_split(
        baseline,
        proposed,
        [
            _strong(2, "Index", "outer_anchor"),
            _strong(3, "Memo of Parties", "outer_anchor"),
        ],
        texts,
        page_count=7,
        operation_log=operations,
        authoritative_boundary_pages=[1, 2, 3, 4, 5, 7],
        page_units=[PageUnit(pdf_page=page, text=texts[page]) for page in texts],
        protected_segments=[
            {"category": "Index", "start_page": 2, "end_page": 2, "protected": True},
            {
                "category": "Memo of Parties",
                "start_page": 3,
                "end_page": 3,
                "protected": True,
            },
        ],
    )

    assert result == proposed
    assert any(
        "consecutive_outer_annexure_envelope" in item.evidence
        and item.status == "accepted"
        for item in operations
    )


def test_numbered_applications_keep_protected_two_page_segments() -> None:
    """Number a generic Llama application without dropping its continuation."""
    operations = []
    baseline = {page: ["Application"] for page in range(88, 92)}
    proposed = {
        88: ["Application 1"],
        89: ["Application 1"],
        90: ["Application 2"],
        91: ["Application 2"],
    }
    texts = {
        88: (
            "IN THE SUPREME COURT OF INDIA\nI.A. NO. OF 2026\n"
            "APPLICATION FOR EXEMPTION FROM FILING CERTIFIED COPY"
        ),
        89: "PRAYER\nFiled by Advocate for the Petitioner",
        90: (
            "IN THE SUPREME COURT OF INDIA\nI.A. NO. OF 2026\n"
            "APPLICATION FOR EXEMPTION FROM FILING OFFICIAL TRANSLATION"
        ),
        91: "PRAYER\nFiled by Advocate for the Petitioner",
    }

    result, _ = reconcile_compiled_split(
        baseline,
        proposed,
        [
            _strong(88, "Application 1", "outer_anchor"),
            _strong(90, "Application 1", "outer_anchor"),
        ],
        texts,
        page_count=91,
        operation_log=operations,
        authoritative_boundary_pages=[88, 90],
        protected_segments=[
            {
                "category": "Application",
                "start_page": 88,
                "end_page": 89,
                "protected": True,
            },
            {
                "category": "Application",
                "start_page": 90,
                "end_page": 91,
                "protected": True,
            },
        ],
    )

    assert all(result[page] == proposed[page] for page in range(88, 92))
    assert not any(
        item.status == "dismissed"
        and "protected_llama_segment" in item.evidence
        and any(page in {89, 91} for page in item.original_pages)
        for item in operations
    )


def test_application_reference_cannot_split_protected_main_petition() -> None:
    operations = []
    text = (
        "9\n3. DECLARATION IN TERMS OF RULE 2(2)\n"
        "A separate application seeking exemption from filing the certified "
        "copy is being filed herewith."
    )

    result, _ = reconcile_compiled_split(
        {page: ["Main Petition"] for page in range(24, 29)},
        {
            24: ["Main Petition"],
            25: ["Main Petition"],
            26: ["Main Petition"],
            27: ["Application 1"],
            28: ["Main Petition"],
        },
        [_strong(27, "Application 1", "outer_anchor")],
        {27: text},
        page_count=28,
        operation_log=operations,
        authoritative_boundary_pages=[24],
        protected_segments=[
            {
                "category": "Main Petition",
                "start_page": 24,
                "end_page": 28,
                "protected": True,
            }
        ],
    )

    assert result[27] == ["Main Petition"]
    assert any(
        item.status in {"dismissed", "left_for_review"}
        and item.original_pages == (27,)
        for item in operations
    )


def test_reproduced_affidavit_cannot_split_protected_impugned_order() -> None:
    operations = []
    text = (
        "IN THE HIGH COURT OF MADHYA PRADESH\n"
        "AFFIDAVIT OF THE INVESTIGATING OFFICER\n"
        "This affidavit forms part of the record considered in the judgment."
    )

    result, _ = reconcile_compiled_split(
        {page: ["Impugned Order"] for page in range(19, 24)},
        {
            19: ["Impugned Order"],
            20: ["Impugned Order"],
            21: ["Affidavit"],
            22: ["Impugned Order"],
            23: ["Impugned Order"],
        },
        [_strong(21, "Affidavit", "outer_anchor")],
        {21: text},
        page_count=23,
        operation_log=operations,
        authoritative_boundary_pages=[19],
        protected_segments=[
            {
                "category": "Impugned Order",
                "start_page": 19,
                "end_page": 23,
                "protected": True,
            }
        ],
    )

    assert result[21] == ["Impugned Order"]
    assert any(
        item.status in {"dismissed", "left_for_review"}
        and item.original_pages == (21,)
        for item in operations
    )


def test_exact_filing_index_overrides_protected_generic_index() -> None:
    text = (
        "365\nIN THE HON'BLE SUPREME COURT OF INDIA\n"
        "CIVIL APPELLATE JURISDICTION\nFILING INDEX\n"
        "S.No. Particulars Court Fee\n1. Appeal with affidavit 5000\n"
        "2. Stay Application 120\nTotal 5120"
    )
    direct = classify_page(PageUnit(pdf_page=1, text=text), llama_hint="Index")
    operations = []

    result, _ = reconcile_compiled_split(
        {1: ["Index"]},
        {1: ["Filing Memo"]},
        [direct],
        {1: text},
        page_count=1,
        operation_log=operations,
        authoritative_boundary_pages=[1],
        protected_segments=[
            {"category": "Index", "start_page": 1, "end_page": 1, "protected": True}
        ],
        page_units=[PageUnit(pdf_page=1, text=text)],
    )

    assert direct.document_type == "Filing Memo"
    assert "outer_anchor" in direct.signals
    assert result == {1: ["Filing Memo"]}
    assert any(item.status == "accepted" for item in operations)


def test_short_markdown_filing_index_overrides_protected_generic_index() -> None:
    text = (
        "603\nIN THE SUPREME COURT OF INDIA\n"
        "CIVIL APPELLATE JURISDICTION\n"
        "SPECIAL LEAVE PETITION (C) NO. OF 2024\n"
        "INDEX\n"
        "| S.NO. | PARTICULARS | COPIES | COURT FEES |\n"
        "| 1. | Synopsis and List of dates | 1 | |\n"
        "| 2. | SLP with Affidavit | 1 | |\n"
        "| 3. | Annexures P-1 to P-39 | 1 | |\n"
        "| 6. | V/A | 1 | |\n"
        "ALL COPIES ARE CORRECT\n"
        "FILED ON: 02.11.2024\nFILED BY\n"
        "ADVOCATE FOR THE PETITIONER"
    )
    unit = PageUnit(pdf_page=627, text=text, layout_fingerprint=("table",))
    direct = classify_page(unit, llama_hint="Index")
    operations = []

    result, _ = reconcile_compiled_split(
        {627: ["Index"]},
        {627: ["Filing Memo"]},
        [direct],
        {627: text},
        page_count=627,
        operation_log=operations,
        authoritative_boundary_pages=[627],
        protected_segments=[
            {
                "category": "Index",
                "start_page": 627,
                "end_page": 627,
                "protected": True,
            }
        ],
        page_units=[unit],
    )

    assert direct.document_type == "Filing Memo"
    assert "outer_anchor" in direct.signals
    assert result[627] == ["Filing Memo"]
    assert any(item.status == "accepted" for item in operations)


def test_page_map_validator_routes_missing_pages_and_rejects_overlap_or_range_errors() -> None:
    missing = validate_reconciliation_page_map({1: ["Index"]}, page_count=2)
    assert missing["valid"] is True
    assert missing["unlabelled_pages_routed_to_unidentified"] == [2]

    overlap = validate_reconciliation_page_map(
        {1: ["Main Petition", "Affidavit"]}, page_count=1
    )
    # Combined category labels are a supported single-page alias; output-slot
    # ownership is enforced separately after actual slicing.
    assert overlap["valid"] is True
    assert overlap["combined_labels_require_slot_validation"] is True
    assert overlap["multiple_label_pages"] == [1]

    outside = validate_reconciliation_page_map({0: ["Index"]}, page_count=2)
    assert outside["valid"] is False
    assert outside["invalid_pages"] == [0]


def test_out_of_range_candidate_is_rejected_before_mutation() -> None:
    operations = []
    baseline = {1: ["Main Petition"]}
    result, changes = reconcile_compiled_split(
        baseline,
        {1: ["Main Petition"], 4: ["Annexure P-9"]},
        [],
        {},
        page_count=2,
        operation_log=operations,
    )

    assert result == baseline
    assert changes == []
    assert operations[0].status == "rejected"
    assert operations[0].validation["proposed"]["invalid_pages"] == [4]


def test_failed_semantic_revalidation_rolls_back_and_iteration_is_bounded(monkeypatch) -> None:
    import extraction_review.structure_split as module

    monkeypatch.setattr(
        module,
        "_index_supported_map",
        lambda *_args: {1: ["Annexure P-9"]},
    )
    operations = []
    baseline = {1: ["Main Petition"]}
    result, changes = reconcile_compiled_split(
        baseline,
        baseline,
        [_strong(1, "Impugned Order", "outer_anchor")],
        {1: "IN THE SUPREME COURT OF INDIA"},
        page_count=1,
        operation_log=operations,
        max_iterations=99,
        page_units=[PageUnit(pdf_page=1, text="Impugned order")],
    )

    assert result == baseline
    assert changes == []
    assert any(item.status == "left_for_review" for item in operations)
    stop = operations[-1]
    assert stop.status == "stopped"
    assert "max_iterations=3" in stop.reason


def test_repeated_state_guard_detects_repeated_page_map() -> None:
    from extraction_review.structure_split import _record_reconciliation_state

    seen = {"page-map-A"}
    assert _record_reconciliation_state("page-map-B", seen) is True
    assert _record_reconciliation_state("page-map-A", seen) is False


def test_fresh_second_pass_corrects_issue_exposed_by_first_mutation() -> None:
    baseline = {
        1: ["Main Petition"],
        2: ["Application 1"],
        3: ["Unidentified"],
    }
    first_proposal = {
        1: ["Main Petition"],
        2: ["Main Petition"],
        3: ["Unidentified"],
    }
    second_proposals = []

    def reassess(current, pass_index):
        second_proposals.append((pass_index, {page: list(labels) for page, labels in current.items()}))
        return {
            **current,
            3: ["Annexure P-9"],
        }

    operations = []
    result, changes = reconcile_compiled_split(
        baseline,
        first_proposal,
        [
            _strong(2, "Main Petition", "form28_lookalike"),
            _strong(3, "Annexure P-9", "annexure_stamp"),
        ],
        {1: "FORM 28", 2: "petition continuation", 3: "ANNEXURE P-9"},
        page_count=3,
        operation_log=operations,
        proposal_generator=reassess,
        page_units=[
            PageUnit(pdf_page=1, text="FORM 28"),
            PageUnit(pdf_page=2, text="petition continuation"),
            PageUnit(pdf_page=3, text="ANNEXURE P-9"),
        ],
    )

    assert result == {
        1: ["Main Petition"],
        2: ["Main Petition"],
        3: ["Annexure P-9"],
    }
    assert [change.page for change in changes] == [2, 3]
    assert second_proposals[0][0] == 2
    assert second_proposals[0][1][2] == ["Main Petition"]
    assert [item.pass_index for item in operations if item.status == "accepted"] == [1, 2]
    assert [item.pass_index for item in operations if item.operation_type == "reconciliation_pass"] == [1, 2]


def test_no_fresh_proposal_pass_when_no_actionable_change_exists() -> None:
    baseline = {1: ["Main Petition"]}
    generator_calls = []
    result, changes = reconcile_compiled_split(
        baseline,
        baseline,
        [],
        {1: "FORM 28"},
        page_count=1,
        proposal_generator=lambda current, index: generator_calls.append(index) or current,
        page_units=[PageUnit(pdf_page=1, text="FORM 28")],
    )

    assert result == baseline
    assert changes == []
    assert generator_calls == []


def test_fresh_reassessment_stops_when_updated_map_has_no_actionable_issues() -> None:
    baseline = {1: ["Main Petition"], 2: ["Unidentified"]}
    proposals = []

    def reassess(current, pass_index):
        proposals.append(pass_index)
        # Recompute returns the already accepted state: no further mutation.
        return current

    result, changes = reconcile_compiled_split(
        baseline,
        {1: ["Main Petition"], 2: ["Annexure P-9"]},
        [_strong(2, "Annexure P-9", "annexure_stamp")],
        {1: "FORM 28", 2: "ANNEXURE P-9"},
        page_count=2,
        proposal_generator=reassess,
        page_units=[
            PageUnit(pdf_page=1, text="FORM 28"),
            PageUnit(pdf_page=2, text="ANNEXURE P-9"),
        ],
    )

    assert result[2] == ["Annexure P-9"]
    assert [change.page for change in changes] == [2]
    assert proposals == [2]


def test_fresh_passes_obey_iteration_and_zero_model_call_budgets() -> None:
    baseline = {1: ["Main Petition"], 2: ["Unidentified"], 3: ["Unidentified"]}
    proposals = []

    def reassess(current, pass_index):
        proposals.append(pass_index)
        return {**current, 3: ["Annexure P-9"]}

    operations = []
    result, changes = reconcile_compiled_split(
        baseline,
        {1: ["Main Petition"], 2: ["Annexure P-8"], 3: ["Unidentified"]},
        [
            _strong(2, "Annexure P-8", "annexure_stamp"),
            _strong(3, "Annexure P-9", "annexure_stamp"),
        ],
        {1: "FORM 28", 2: "ANNEXURE P-8", 3: "ANNEXURE P-9"},
        page_count=3,
        operation_log=operations,
        max_iterations=2,
        max_model_calls=0,
        proposal_generator=reassess,
        page_units=[
            PageUnit(pdf_page=1, text="FORM 28"),
            PageUnit(pdf_page=2, text="ANNEXURE P-8"),
            PageUnit(pdf_page=3, text="ANNEXURE P-9"),
        ],
    )

    assert result[2] == ["Annexure P-8"]
    assert result[3] == ["Annexure P-9"]
    assert len(changes) == 2
    assert proposals == [2]
    assert sum(item.operation_type == "reconciliation_pass" for item in operations) == 2
    stop = operations[-1]
    assert stop.status == "stopped"
    assert "max_iterations=2" in stop.reason
    assert "model_calls=0/0" in operations[-2].reason


def test_repeated_followup_state_is_rejected_and_current_map_is_preserved() -> None:
    baseline = {1: ["Main Petition"], 2: ["Unidentified"]}
    result, changes = reconcile_compiled_split(
        baseline,
        {1: ["Main Petition"], 2: ["Annexure P-9"]},
        [_strong(2, "Annexure P-9", "annexure_stamp")],
        {1: "FORM 28", 2: "ANNEXURE P-9"},
        page_count=2,
        operation_log=(operations := []),
        proposal_generator=lambda _current, _index: baseline,
        page_units=[
            PageUnit(pdf_page=1, text="FORM 28"),
            PageUnit(pdf_page=2, text="ANNEXURE P-9"),
        ],
    )

    assert result == {1: ["Main Petition"], 2: ["Annexure P-9"]}
    assert len(changes) == 1
    assert any(item.status == "rejected" and item.pass_index == 2 for item in operations)
    assert "repeated_state_oscillation_guard" in operations[-1].reason


def test_invalid_fresh_proposal_is_rejected_without_corrupting_page_ownership() -> None:
    baseline = {1: ["Main Petition"], 2: ["Unidentified"]}
    operations = []
    result, changes = reconcile_compiled_split(
        baseline,
        {1: ["Main Petition"], 2: ["Annexure P-9"]},
        [_strong(2, "Annexure P-9", "annexure_stamp")],
        {1: "FORM 28", 2: "ANNEXURE P-9"},
        page_count=2,
        operation_log=operations,
        proposal_generator=lambda current, _index: {**current, 3: ["Affidavit"]},
        page_units=[
            PageUnit(pdf_page=1, text="FORM 28"),
            PageUnit(pdf_page=2, text="ANNEXURE P-9"),
        ],
    )

    assert result == {1: ["Main Petition"], 2: ["Annexure P-9"]}
    assert [change.page for change in changes] == [2]
    rejected = next(
        item
        for item in operations
        if item.status == "rejected" and item.pass_index == 2
    )
    assert rejected.validation["proposed"]["invalid_pages"] == [3]
    assert operations[-1].status == "stopped"
    assert validate_reconciliation_page_map(result, page_count=2)["valid"] is True
