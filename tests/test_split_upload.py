"""Already-split upload catalog, validation, extract pack, and document_part stamps."""

from __future__ import annotations

import asyncio
import inspect
import json
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pypdf import PdfReader, PdfWriter
from workflows.events import StartEvent

from extraction_review.bundle_slicer import (
    SlotSlice,
    _pages_needing_family_text,
    extract_pdf_pages,
    leftover_pages,
    map_slot_pages,
    slice_bundle_pdf,
    validate_page_manifest_output,
)
from extraction_review.config import (
    JUBEEX_UPLOAD_FILING_TYPES,
    Config,
    dump_api_configuration,
)
from extraction_review.document_parts import (
    _split_categories,
    annexure_mark_in_heading,
    collapse_repeated_split_pages,
    complete_split_page_coverage,
    explode_repeating_split_parts,
    filing_type_label,
    format_page_span,
    normalize_part_name,
    overlay_split_documents,
    page_parts_from_split,
    page_ranges,
    parts_named_in_text,
)
from extraction_review.extract_record import (
    apply_extract_envelope,
    build_formatted_title,
    clean_petition_date,
    clean_relief_sort,
    confidence_percent_string,
    format_side_title,
    is_extra_party_caption_mismatch,
    is_organization_name,
    is_party_role_label_mismatch,
    names_are_spelling_variants,
    petition_date_from_closing,
    stamp_review_status,
    stamp_source_pages,
    strip_party_role_label,
)
from extraction_review.metadata_workflow import workflow as metadata_workflow
from extraction_review.process_file import ProcessFileWorkflow
from extraction_review.process_split_files import (
    ProcessSplitFilesWorkflow,
    SplitFilesState,
    SplitPartEvent,
    _ingest_labeled_parts,
    _original_page_for_local,
    extract_input_file_id,
    fast_parse_tier,
    ingest_concurrency,
    parse_concurrency,
    parse_create_kwargs,
)
from extraction_review.split_upload import (
    PETITION_PACK_FIRST_PAGES,
    PETITION_PACK_LAST_PAGES,
    UNDEFINED_SLOT_ID,
    FieldSources,
    SplitPartInput,
    SplitUploadError,
    build_extract_pack_markdown,
    build_extract_system_prompt,
    bundle_file_hash,
    coerce_page_markdown,
    coerce_page_parts,
    compiled_parse_reuse,
    display_filename,
    dump_parse_artifact,
    extract_source_parts,
    inject_where_to_look,
    load_parse_artifact,
    ordered_parts,
    pages_have_reusable_text,
    parse_action_for_slot,
    slot_is_extract_source,
    slot_needs_precise_parse,
    stitch_parsed_parts,
    stitch_parsed_parts_in_order,
    type_catalog,
    ui_catalog,
    validate_parts,
)
from extraction_review.vector_store import build_page_records


def _required_parts(
    filing_type: str,
    *,
    extra: list[dict] | None = None,
    omit: set[str] | None = None,
) -> list[dict]:
    catalog = type_catalog(filing_type)
    skip = {UNDEFINED_SLOT_ID, "annexures", "applications"}
    skip.update(omit or ())
    parts = [
        {
            "slot_id": slot.id,
            "file_id": f"file-{slot.id}",
            "file_hash": f"hash-{slot.id}",
            "filename": f"{slot.id}.pdf",
        }
        for slot in catalog.slots
        if slot.id not in skip
    ]
    if extra:
        parts.extend(extra)
    return parts


def test_split_local_page_maps_back_to_compiled_page_span() -> None:
    spans = [{"start": 2, "end": 3}, {"start": 105, "end": 106}]
    assert _original_page_for_local(spans, 1) == 2
    assert _original_page_for_local(spans, 2) == 3
    assert _original_page_for_local(spans, 3) == 105
    assert _original_page_for_local(spans, 4) == 106
    assert _original_page_for_local(spans, 5) is None


def test_config_json_has_versioning() -> None:
    from extraction_review.config import (
        JUBEEX_FILING_TYPES,
        JUBEEX_UPLOAD_FILING_TYPES,
        config_identity,
        dump_api_configuration,
        load_config_payload,
    )
    from extraction_review.process_file import _split_api_configuration
    from extraction_review.split_upload import extract_configuration, type_catalog

    path = Path(__file__).resolve().parents[1] / "configs" / "config.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["config_id"] == "jubeex_parse"
    assert data["schema_version"] == "1.0"
    assert data["config_version"] == "1.0.38"
    assert data["pipeline_versions"]["classify"]["config_version"] == "1.0.0"
    assert data["pipeline_versions"]["extract"]["config_version"] == "1.0.3"
    assert data["pipeline_versions"]["split"]["config_version"] == "1.0.38"
    assert [rule["type"] for rule in data["classify"]["rules"]] == list(
        JUBEEX_FILING_TYPES
    )
    assert list(data["split_upload"]["types"]) == list(JUBEEX_UPLOAD_FILING_TYPES)
    assert "schema_version" not in data["classify"]
    assert "config_version" not in data["classify"]
    assert "schema_version" not in data["extract-jubeex"]
    assert "config_version" not in data["extract-jubeex"]
    assert "schema_version" not in data["split"]
    assert "config_version" not in data["split"]
    load_config_payload.cache_clear()
    config = Config.model_validate(data)
    assert config.config_id == "jubeex_parse"
    assert config.schema_version == "1.0"
    assert config.config_version == "1.0.38"
    assert config.pipeline_versions.classify.config_version == "1.0.0"
    assert config.pipeline_versions.extract.config_version == "1.0.3"
    assert config.pipeline_versions.split.config_version == "1.0.38"
    classify_sent = dump_api_configuration(config.classify)
    assert "schema_version" not in classify_sent
    assert "config_version" not in classify_sent
    assert classify_sent["mode"] == "FAST"
    extract_sent = extract_configuration(
        config.extract_jubeex, type_catalog("SLP_CIVIL")
    )
    assert "schema_version" not in extract_sent
    assert "config_version" not in extract_sent
    assert extract_sent["version"] == "latest"
    assert extract_sent["tier"] == "cost_effective"
    assert extract_sent["parse_tier"] == "cost_effective"
    assert config.parse.tier == "cost_effective"
    assert config.split is not None
    split_sent = _split_api_configuration(config.split)
    assert "schema_version" not in split_sent
    assert "config_version" not in split_sent
    assert split_sent["version"] == "latest"
    assert split_sent["categories"]
    annexure_rule = next(
        item["description"]
        for item in split_sent["categories"]
        if item["name"] == "Annexures"
    )
    assert "DO NOT SPLIT:" in annexure_rule
    assert "inside an ongoing Synopsis" in annexure_rule
    assert "A label or Index mention alone is insufficient" in annexure_rule
    assert "if the label is absent/unreadable" in annexure_rule
    assert (
        "matched outer Index range and the actual indexed source opening"
        in annexure_rule
    )
    strategy = split_sent.get("splitting_strategy") or {}
    instructions = strategy.get("custom_instructions") or ""
    assert strategy.get("allow_uncategorized") == "include"
    assert "Annexure P-X" in instructions
    assert len(instructions) <= 5000
    assert instructions == data["split"]["splitting_strategy"]["custom_instructions"]
    stamped = config_identity(data)
    assert stamped["classify"]["config_version"] == "1.0.0"
    assert stamped["extract"]["config_version"] == "1.0.3"
    assert stamped["split"]["config_version"] == "1.0.38"


def test_classify_dump_strips_unsupported_version_keys() -> None:
    from extraction_review.config import ClassifyConfig, dump_api_configuration

    dumped = dump_api_configuration(
        ClassifyConfig.model_validate(
            {
                "product_type": "classify_v2",
                "rules": [{"type": "SLP_CIVIL", "description": "x"}],
                "mode": "FAST",
                "schema_version": "1.0",
                "config_version": "1.0.0",
            }
        )
    )
    assert "schema_version" not in dumped
    assert "config_version" not in dumped
    assert dumped["mode"] == "FAST"


def test_ui_catalog_is_driven_by_config_types() -> None:
    catalog = ui_catalog()
    assert set(catalog) == set(JUBEEX_UPLOAD_FILING_TYPES)
    assert catalog["SLP_CIVIL"]["label"] == "SLP (Civil)"
    assert catalog["TRANSFER_PETITION_CIVIL"]["label"] == "Transfer Petition (Civil)"
    assert catalog["TRANSFER_PETITION_CRIMINAL"]["label"] == (
        "Transfer Petition (Criminal)"
    )
    civil_ids = [slot["id"] for slot in catalog["SLP_CIVIL"]["slots"]]
    criminal_ids = [slot["id"] for slot in catalog["SLP_CRIMINAL"]["slots"]]
    tp_civil_ids = [slot["id"] for slot in catalog["TRANSFER_PETITION_CIVIL"]["slots"]]
    tp_criminal_ids = [
        slot["id"] for slot in catalog["TRANSFER_PETITION_CRIMINAL"]["slots"]
    ]
    assert "court_fees" in civil_ids
    assert "court_fees" not in criminal_ids
    assert "court_fees" not in tp_civil_ids
    assert "court_fees" not in tp_criminal_ids
    assert "filing_memo" in tp_civil_ids
    assert "filing_memo" not in tp_criminal_ids
    assert "filing_memo" in civil_ids
    assert "filing_memo" in criminal_ids
    assert "annexure_p1" in civil_ids
    assert "application_1" in civil_ids
    assert "annexures" not in civil_ids
    assert "applications" not in civil_ids
    annexure_slot = next(
        slot for slot in catalog["SLP_CIVIL"]["slots"] if slot["id"] == "annexure_p1"
    )
    assert annexure_slot["repeatable"] is True
    assert annexure_slot["repeat_group"] == "annexures"
    assert annexure_slot["label"] == "Annexure P-1"
    application_slot = next(
        slot for slot in catalog["SLP_CIVIL"]["slots"] if slot["id"] == "application_1"
    )
    assert application_slot["repeatable"] is True
    assert application_slot["repeat_group"] == "applications"
    assert civil_ids[-1] == "undefined"
    assert criminal_ids[-1] == "undefined"
    assert tp_civil_ids[-1] == "undefined"
    assert tp_criminal_ids[-1] == "undefined"
    civil_required = {
        slot["id"]: slot["required"] for slot in catalog["SLP_CIVIL"]["slots"]
    }
    criminal_required = {
        slot["id"]: slot["required"] for slot in catalog["SLP_CRIMINAL"]["slots"]
    }
    assert set(civil_required.values()) == {False}
    assert set(criminal_required.values()) == {False}
    assert "memo_of_parties" in civil_required
    assert "court_fees" in civil_required
    assert "filing_memo" in civil_required
    assert "filing_memo" in criminal_required
    assert "undefined" in civil_required
    assert "petition" in civil_required
    assert "vakalatnama_appearance" in criminal_required
    assert "poa_br" in criminal_required
    assert "court_fees" not in criminal_required
    assert "vakalatnama_appearance" in civil_required
    assert "memo_of_appearance" not in civil_required
    assert "vakalatnama" not in civil_required
    assert "memo_of_appearance" not in criminal_required
    assert "vakalatnama" not in criminal_required
    assert civil_required["poa_br"] is False
    assert "poa_br" in civil_ids
    assert "poa_br" in criminal_ids
    aor_slots = {
        slot["id"]: slot
        for slot in catalog["SLP_CIVIL"]["slots"]
        if slot["id"] in {"aor_s_declaration", "aor_s_certificate"}
    }
    assert aor_slots["aor_s_declaration"]["label"] == "AOR's Declaration"
    assert aor_slots["aor_s_declaration"]["parts"] == ["AOR's Declaration"]
    assert aor_slots["aor_s_certificate"]["label"] == "AOR's Certificate"
    assert aor_slots["aor_s_certificate"]["parts"] == ["AOR's Certificate"]
    appearance = [
        slot
        for slot in catalog["SLP_CIVIL"]["slots"]
        if slot["id"] == "vakalatnama_appearance"
    ]
    assert appearance
    assert appearance[0]["label"] == "Memo of Appearance + Vakalatnama"
    assert appearance[0]["parts"] == ["Memo of Appearance", "Vakalatnama"]
    assert filing_type_label("TRANSFER_PETITION_CIVIL") == "Transfer Petition (Civil)"
    assert filing_type_label("TRANSFER_PETITION_CRIMINAL") == (
        "Transfer Petition (Criminal)"
    )
    assert filing_type_label("CIVIL_APPEAL") == "Civil Appeal"
    assert filing_type_label("MISCELLANEOUS_APPLICATION") == (
        "Miscellaneous Application"
    )
    assert catalog["CIVIL_APPEAL"]["label"] == "Civil Appeal"
    assert catalog["MISCELLANEOUS_APPLICATION"]["label"] == (
        "Miscellaneous Application"
    )
    assert catalog["REVIEW_PETITION_CIVIL"]["label"] == "Review Petition (Civil)"
    civil_appeal_ids = [slot["id"] for slot in catalog["CIVIL_APPEAL"]["slots"]]
    criminal_appeal_ids = [slot["id"] for slot in catalog["CRIMINAL_APPEAL"]["slots"]]
    assert "court_fees" in civil_appeal_ids
    assert "court_fees" not in criminal_appeal_ids
    tp_civil_required = {
        slot["id"]: slot["required"]
        for slot in catalog["TRANSFER_PETITION_CIVIL"]["slots"]
    }
    tp_criminal_required = {
        slot["id"]: slot["required"]
        for slot in catalog["TRANSFER_PETITION_CRIMINAL"]["slots"]
    }
    assert set(tp_civil_required.values()) == {False}
    assert tp_civil_required["filing_memo"] is False
    assert tp_civil_required["vakalatnama_appearance"] is False
    assert tp_civil_required["memo_of_parties"] is False
    assert tp_civil_required["poa_br"] is False
    assert tp_civil_required["annexure_p1"] is False
    assert tp_civil_required["application_1"] is False
    assert "court_fees" not in tp_civil_required
    assert "filing_memo" not in tp_criminal_required
    assert set(tp_criminal_required.values()) == {False}


def test_slp_civil_accepts_required_slots_without_optional_annexures() -> None:
    catalog, parts = validate_parts("SLP_CIVIL", _required_parts("SLP_CIVIL"))
    assert catalog.filing_type == "SLP_CIVIL"
    present = {item.slot_id for item in parts}
    assert "annexures" not in present
    assert "undefined" not in present
    assert "memo_of_parties" in present
    assert "court_fees" in present
    assert "filing_memo" in present
    assert "poa_br" in present
    assert "vakalatnama_appearance" in present
    assert "vakalatnama" not in present
    assert "memo_of_appearance" not in present


def test_slp_civil_allows_optional_memo_of_parties_and_court_fees() -> None:
    extra = [
        {
            "slot_id": "memo_of_parties",
            "file_id": "file-memo-of-parties",
        },
        {
            "slot_id": "court_fees",
            "file_id": "file-court-fees",
        },
        {
            "slot_id": "poa_br",
            "file_id": "file-poa-br",
        },
    ]
    _, parts = validate_parts(
        "SLP_CIVIL",
        _required_parts("SLP_CIVIL", extra=extra),
    )
    present = {item.slot_id for item in parts}
    assert "memo_of_parties" in present
    assert "court_fees" in present
    assert "poa_br" in present


def test_slp_criminal_omits_court_fees_and_rejects_it() -> None:
    _, parts = validate_parts("SLP_CRIMINAL", _required_parts("SLP_CRIMINAL"))
    present = {item.slot_id for item in parts}
    assert "court_fees" not in present
    assert "filing_memo" in present
    assert "memo_of_parties" in present
    assert "poa_br" in present
    assert "vakalatnama_appearance" in present
    with pytest.raises(SplitUploadError, match="Unknown slot"):
        validate_parts(
            "SLP_CRIMINAL",
            _required_parts(
                "SLP_CRIMINAL",
                extra=[
                    {
                        "slot_id": "court_fees",
                        "file_id": "file-court-fees",
                    }
                ],
            ),
        )


def test_transfer_petition_civil_includes_filing_memo() -> None:
    catalog, parts = validate_parts(
        "TRANSFER_PETITION_CIVIL",
        _required_parts("TRANSFER_PETITION_CIVIL"),
    )
    present = {item.slot_id for item in parts}
    assert catalog.filing_type == "TRANSFER_PETITION_CIVIL"
    assert "filing_memo" in present
    assert "court_fees" not in present
    assert "annexures" not in present
    assert "memo_of_parties" in present
    assert "poa_br" in present
    assert "vakalatnama_appearance" in present
    assert "aor_s_declaration" in present
    assert "aor_s_certificate" in present
    extra = [
        {"slot_id": "annexures", "file_id": "file-annexures"},
    ]
    _, with_optional = validate_parts(
        "TRANSFER_PETITION_CIVIL",
        _required_parts("TRANSFER_PETITION_CIVIL", extra=extra),
    )
    assert {item.slot_id for item in with_optional} >= {
        "filing_memo",
        "memo_of_parties",
        "poa_br",
        "annexures",
    }


def test_transfer_petition_criminal_omits_filing_memo_and_rejects_it() -> None:
    _, parts = validate_parts(
        "TRANSFER_PETITION_CRIMINAL",
        _required_parts("TRANSFER_PETITION_CRIMINAL"),
    )
    present = {item.slot_id for item in parts}
    assert "filing_memo" not in present
    assert "court_fees" not in present
    assert "vakalatnama_appearance" in present
    with pytest.raises(SplitUploadError, match="Unknown slot"):
        validate_parts(
            "TRANSFER_PETITION_CRIMINAL",
            _required_parts(
                "TRANSFER_PETITION_CRIMINAL",
                extra=[
                    {
                        "slot_id": "filing_memo",
                        "file_id": "file-filing-memo",
                    }
                ],
            ),
        )


def test_missing_petition_is_allowed() -> None:
    catalog, parts = validate_parts(
        "SLP_CIVIL",
        _required_parts("SLP_CIVIL", omit={"petition"}),
    )
    present = {item.slot_id for item in parts}
    assert "petition" not in present
    assert "cover_page" in present


def test_compiled_slices_skip_missing_required_slots() -> None:
    catalog, parts = validate_parts(
        "SLP_CIVIL",
        [
            {"slot_id": "cover_page", "file_id": "file-cover"},
            {"slot_id": "petition", "file_id": "file-petition"},
        ],
        require_all_slots=False,
    )
    assert catalog.filing_type == "SLP_CIVIL"
    assert {item.slot_id for item in parts} == {"cover_page", "petition"}


def test_unknown_filing_type_fails() -> None:
    with pytest.raises(SplitUploadError, match="Unknown filing type"):
        validate_parts("NOT_A_FILING_TYPE", [])


def test_repeated_index_and_cover_page_each_keep_their_own_text() -> None:
    from extraction_review.split_upload import (
        parse_action_for_slot,
        separate_repeated_slots,
        stitch_parsed_parts_in_order,
    )

    parts = [
        SplitPartInput(
            slot_id="cover_page",
            file_id="cover-1",
            filename="Cover_Page_vol_1.pdf",
            document_parts=("Cover Page",),
        ),
        SplitPartInput(
            slot_id="index",
            file_id="index-master",
            filename="index_master.pdf",
            document_parts=("Index",),
        ),
        SplitPartInput(
            slot_id="index",
            file_id="index-vol-1",
            filename="Index_vol_1.pdf",
            document_parts=("Index",),
        ),
        SplitPartInput(
            slot_id="petition",
            file_id="petition",
            filename="Petition.pdf",
            document_parts=("Main Petition",),
        ),
        SplitPartInput(
            slot_id="cover_page",
            file_id="cover-2",
            filename="Cover Page vol 2.pdf",
            document_parts=("Cover Page",),
        ),
        SplitPartInput(
            slot_id="index",
            file_id="index-vol-2",
            filename="Index vol 2.pdf",
            document_parts=("Index",),
        ),
    ]
    separated, forced = separate_repeated_slots(parts)
    assert [item.slot_id for item in separated] == [
        "cover_page",
        "index",
        "index_2",
        "petition",
        "cover_page_2",
        "index_3",
    ]
    assert forced == {
        "cover_page",
        "cover_page_2",
        "index",
        "index_2",
        "index_3",
    }
    assert all(
        item.document_parts == ("Index",)
        for item in separated
        if item.slot_id.startswith("index")
    )
    assert "petition" not in forced

    pages = {
        "cover_page": {1: "COVER I"},
        "index": {1: "MASTER INDEX", 2: "all volumes"},
        "index_2": {1: "VOLUME I INDEX"},
        "petition": {1: "PRAYER"},
        "cover_page_2": {1: "COVER II"},
        "index_3": {1: "INDEX\nVOLUME-II"},
    }
    markdown, page_parts = stitch_parsed_parts_in_order(separated, pages)
    assert list(markdown.values()) == [
        "COVER I",
        "MASTER INDEX",
        "all volumes",
        "VOLUME I INDEX",
        "PRAYER",
        "COVER II",
        "INDEX\nVOLUME-II",
    ]
    assert page_parts[2] == ["Index"]
    assert page_parts[4] == ["Index"]
    assert page_parts[7] == ["Index"]
    assert page_parts[1] == ["Cover Page"]
    assert page_parts[6] == ["Cover Page"]

    catalog = type_catalog("SLP_CIVIL")
    reused = {"cover_page", "index", "petition"}
    for item in separated:
        action = parse_action_for_slot(
            item,
            catalog=catalog,
            parse_scope="reuse_only",
            reuse_slots=reused - forced,
        )
        if item.slot_id in forced:
            assert action == "parse"
        else:
            assert action == "reuse"


def test_duplicate_slot_keeps_both_files_in_catalog_order() -> None:
    parts = _required_parts("SLP_CRIMINAL")
    parts.append({"slot_id": "petition", "file_id": "file-petition-2"})
    catalog, parsed = validate_parts("SLP_CRIMINAL", parts)
    petition_files = [item.file_id for item in parsed if item.slot_id == "petition"]
    assert petition_files == ["file-petition", "file-petition-2"]
    ordered = [item.file_id for item in ordered_parts(catalog, parsed)]
    first = ordered.index("file-petition")
    assert ordered[first + 1] == "file-petition-2"


def test_vakalatnama_and_poa_br_are_separate_slots() -> None:
    catalog, parts = validate_parts(
        "SLP_CRIMINAL",
        _required_parts("SLP_CRIMINAL"),
    )
    pages_by_slot = {item.slot_id: {1: f"text for {item.slot_id}"} for item in parts}
    _markdown, page_parts = stitch_parsed_parts(catalog, parts, pages_by_slot)
    vakalatnama_pages = [
        page
        for page, names in page_parts.items()
        if names == ["Memo of Appearance", "Vakalatnama"]
    ]
    poa_pages = [page for page, names in page_parts.items() if names == ["PoA/BR"]]
    assert len(vakalatnama_pages) == 1
    assert len(poa_pages) == 1
    assert vakalatnama_pages[0] != poa_pages[0]


def test_synopsis_slot_stamps_both_document_parts() -> None:
    catalog, parts = validate_parts("SLP_CIVIL", _required_parts("SLP_CIVIL"))
    pages_by_slot = {item.slot_id: {1: f"text for {item.slot_id}"} for item in parts}
    pages_by_slot["synopsis_lod"] = {1: "synopsis page", 2: "list of dates page"}
    page_markdown, page_parts = stitch_parsed_parts(catalog, parts, pages_by_slot)
    synopsis_pages = [page for page, names in page_parts.items() if "Synopsis" in names]
    assert len(synopsis_pages) == 2
    for page in synopsis_pages:
        assert page_parts[page] == ["Synopsis", "List of Dates & Events"]
        assert page_markdown[page]

    records = build_page_records(
        base_id="bundle",
        page_markdown={page: page_markdown[page] for page in synopsis_pages},
        page_parts=page_parts,
    )
    assert records
    assert records[0]["metadata"]["document_part"] == [
        "Synopsis",
        "List of Dates & Events",
    ]


def test_vakalatnama_slot_stamps_appearance_and_vakalatnama() -> None:
    catalog, parts = validate_parts("SLP_CIVIL", _required_parts("SLP_CIVIL"))
    pages_by_slot = {item.slot_id: {1: f"text for {item.slot_id}"} for item in parts}
    pages_by_slot["vakalatnama_appearance"] = {
        1: "memo of appearance page",
        2: "vakalatnama page",
    }
    page_markdown, page_parts = stitch_parsed_parts(catalog, parts, pages_by_slot)
    stamped = [
        page
        for page, names in page_parts.items()
        if "Vakalatnama" in names and "Memo of Appearance" in names
    ]
    assert len(stamped) == 2
    for page in stamped:
        assert page_parts[page] == ["Memo of Appearance", "Vakalatnama"]
        assert page_markdown[page]


def test_extract_pack_keeps_source_parts_and_drops_noise() -> None:
    catalog = type_catalog("SLP_CIVIL")
    page_markdown = {
        1: "cover caption",
        2: "index listing",
        3: "listing columns",
        4: "petition first page parties",
        5: "petition party page 2",
        6: "petition party page 3",
        7: "petition party page 4",
        8: "petition party page 5",
        9: "petition party page 6",
        10: "petition party page 7",
        11: "petition party page 8",
        12: "petition grounds later page",
        13: "petition grounds page two",
        14: "petition grounds page three",
        15: "petition prayer page one",
        16: "petition prayer page two",
        17: "petition prayer page three",
        18: "annexure p-1",
        19: "appendix text",
        20: "memo of parties ram lal address",
        21: "vakalatnama petitioner names for aor",
        22: "affidavit deponent",
        23: "office report limitation",
        24: "annexure p-1 body",
        25: "application 1 sheweth",
    }
    page_parts = {
        1: ["Cover Page"],
        2: ["Index"],
        3: ["Listing Proforma"],
        4: ["Main Petition"],
        5: ["Main Petition"],
        6: ["Main Petition"],
        7: ["Main Petition"],
        8: ["Main Petition"],
        9: ["Main Petition"],
        10: ["Main Petition"],
        11: ["Main Petition"],
        12: ["Main Petition"],
        13: ["Main Petition"],
        14: ["Main Petition"],
        15: ["Main Petition"],
        16: ["Main Petition"],
        17: ["Main Petition"],
        18: ["Annexures"],
        19: ["Appendix"],
        20: ["Memo of Parties"],
        21: ["Vakalatnama"],
        22: ["Affidavit"],
        23: ["Office Report on Limitation"],
        24: ["Annexure P-1"],
        25: ["Application 1"],
    }
    pack = build_extract_pack_markdown(
        page_markdown,
        page_parts,
        extract_source_parts(catalog),
        catalog=catalog,
    )
    assert "[Opening pages]" in pack
    assert "cover caption" in pack
    assert "petition first page parties" in pack
    assert "petition grounds later page" in pack
    assert "memo of parties ram lal address" in pack
    assert "affidavit deponent" in pack
    assert "office report limitation" not in pack
    assert "index listing" not in pack
    assert "[Index]" not in pack
    assert "Do not assume" in pack
    assert "and Anr." in pack
    assert "annexure p-1" not in pack
    assert "appendix text" not in pack
    assert "Annexures" not in pack
    assert "Appendix" not in pack
    assert "annexure p-1 body" not in pack
    assert "application 1 sheweth" not in pack
    assert "[Annexure P-1]" not in pack
    assert "[Application 1]" not in pack


def test_extract_pack_trims_impugned_order_and_vakalatnama() -> None:
    catalog = type_catalog("SLP_CIVIL")
    page_markdown = {
        1: "cover caption",
        2: "impugned caption page one",
        3: "impugned caption page two",
        4: "impugned judgment body page three",
        5: "impugned judgment body page four",
        6: "impugned closing page five",
        7: "impugned signature page six",
        8: "vakalatnama first page",
        9: "vakalatnama middle page",
        10: "vakalatnama last page one",
        11: "vakalatnama last page two",
        12: "checklist yes no",
        13: "synopsis of the case",
        14: "list of dates events",
        15: "filing memo index",
        16: "memo of appearance advocates",
    }
    page_parts = {
        1: ["Cover Page"],
        2: ["Impugned Order"],
        3: ["Impugned Order"],
        4: ["Impugned Order"],
        5: ["Impugned Order"],
        6: ["Impugned Order"],
        7: ["Impugned Order"],
        8: ["Vakalatnama"],
        9: ["Vakalatnama"],
        10: ["Vakalatnama"],
        11: ["Vakalatnama"],
        12: ["Advocate's Checklist"],
        13: ["Synopsis"],
        14: ["List of Dates & Events"],
        15: ["Filing Memo"],
        16: ["Memo of Appearance"],
    }
    pack = build_extract_pack_markdown(
        page_markdown,
        page_parts,
        extract_source_parts(catalog),
        catalog=catalog,
    )
    assert "cover caption" in pack
    assert "impugned caption page one" in pack
    assert "impugned judgment body page three" in pack
    assert "impugned signature page six" in pack
    assert "vakalatnama first page" in pack
    assert "vakalatnama middle page" in pack
    assert "vakalatnama last page two" in pack
    assert "checklist yes no" in pack
    assert "synopsis of the case" not in pack
    assert "list of dates events" not in pack
    assert "filing memo index" not in pack
    assert "memo of appearance advocates" in pack


def test_party_fields_use_the_opening_window() -> None:
    catalog = type_catalog("SLP_CIVIL")
    opening = FieldSources(fill=("Opening pages",), verify=("Opening pages",))
    assert catalog.extract_field_sources["petitioners"] == opening
    assert catalog.extract_field_sources["respondents"] == opening
    assert catalog.extract_field_sources["court"] == opening
    assert catalog.extract_field_sources["petition_type"] == opening
    assert catalog.extract_field_sources["cause_title"] == opening
    assert catalog.extract_field_sources["relief_sort"] == FieldSources(
        fill=("Opening pages",),
    )
    assert catalog.extract_field_sources["petition_date"] == FieldSources(
        fill=("Opening pages",),
    )
    assert catalog.extract_field_sources["advocates_on_record"] == FieldSources(
        fill=("Opening pages", "Closing pages"),
    )
    assert catalog.extract_field_sources["impugned_orders"] == FieldSources(
        fill=("Opening pages",),
    )
    assert "applications" not in catalog.extract_field_sources
    assert "classification" not in catalog.extract_field_sources


def test_extract_source_parts_include_petition_and_index() -> None:
    parts = extract_source_parts(type_catalog("SLP_CIVIL"))
    assert parts == {"Opening pages", "Closing pages"}
    assert "Memo of Parties" not in parts
    assert "Office Report on Limitation" not in parts
    assert "Undefined" not in parts
    assert "Index" not in parts
    assert normalize_part_name("AOR's Declaration") == "AOR's Declaration"
    assert normalize_part_name("AOR's Certificate") == "AOR's Certificate"
    _split_categories.cache_clear()
    declaration = dict(_split_categories())["AOR's Declaration"]
    assert "defects were cured" in declaration
    assert "DECLEARTION" in declaration
    assert "DO NOT SPLIT:" in declaration
    assert "pleadings-confined certification as AOR's Certificate" in declaration
    cert = dict(_split_categories())["AOR's Certificate"]
    assert "CERTIFICATE" in cert
    assert "OCR/letter-spaced variant" in cert
    assert "without a fixed heading position" in cert
    assert "confined to pleadings/documents" in cert
    assert "filing date, signature" in cert
    assert "Certificates inside Checklist, Listing Proforma" in cert
    instructions = json.loads(
        (Path(__file__).resolve().parents[1] / "configs" / "config.json").read_text(
            encoding="utf-8"
        )
    )["split"]["splitting_strategy"]["custom_instructions"]
    assert "AOR's Certificate" in instructions
    assert (
        "Forms retain their own closing declarations, certificates and advocate details"
        in instructions
    )
    petition = dict(_split_categories())["Main Petition"]
    assert "Form 28" in petition
    assert "CERTIFICATE" not in petition
    spaced = parts_named_in_text(
        "IN THE MATTER OF: Kailash Negi versus Smt. Shalija Shah "
        "C E R T I F I C A T E Certified that the Special Leave Petition is "
        "confined only to the pleadings before the Hon'ble High Court whose "
        "order is challenged"
    )
    plain = parts_named_in_text(
        "IN THE MATTER OF: Col. Pawan Kumar versus K.D.R. Farms "
        "CERTIFICATE CERTIFIED that the Special Leave Petition is confined "
        "only to the pleadings before the Court/Tribunal whose order is challenged"
    )
    assert "AOR's Certificate" in spaced
    assert "AOR's Certificate" in plain


def test_inject_where_to_look_appends_field_guidance() -> None:
    schema = {
        "properties": {
            "cause_title": {"description": "Cause title."},
            "court": {"description": "The court."},
            "petitioners": {"description": "Array of petitioners."},
        }
    }
    updated = inject_where_to_look(
        schema,
        {
            "cause_title": ["Cover Page", "Main Petition"],
            "petitioners": ["Main Petition", "Cover Page"],
        },
    )
    assert (
        "Fill only from Cover Page, Main Petition"
        in updated["properties"]["cause_title"]["description"]
    )
    petitioners = updated["properties"]["petitioners"]["description"]
    assert "starting pages of the Main Petition" in petitioners
    assert "3-4 pages or more" in petitioners
    assert "only one petitioner and one respondent" in petitioners
    assert "use the Cover Page" in petitioners
    assert "fill it from another" in petitioners
    assert "Cross-check Listing Proforma" in petitioners
    assert "set party names to N/A" in petitioners
    assert "Never copy party names or addresses from Vakalatnama" in petitioners
    assert "Petitioner 1 must be the same person as" in petitioners
    cause = updated["properties"]["cause_title"]["description"]
    assert "Cover Page has only one petitioner and one respondent" in cause
    assert "Cause Title petitioner must be the same person as petitioner 1" in cause
    assert "side swap" in cause
    assert "If Cover Page is missing" in cause
    assert "Look only in" not in updated["properties"]["court"]["description"]
    assert schema["properties"]["cause_title"]["description"] == "Cause title."


def test_inject_where_to_look_falls_back_to_petition_last_page_for_aor() -> None:
    schema = {
        "properties": {
            "advocates_on_record": {"description": "Advocates-on-Record."},
        }
    }
    updated = inject_where_to_look(
        schema,
        {
            "advocates_on_record": FieldSources(
                fill=(
                    "Vakalatnama",
                    "Memo of Appearance",
                    "Main Petition",
                    "Listing Proforma",
                    "AOR's Certificate",
                    "Advocate's Checklist",
                ),
            ),
        },
    )
    text = updated["properties"]["advocates_on_record"]["description"]
    assert (
        "Fill only from Vakalatnama, Memo of Appearance, Main Petition, Listing Proforma, AOR's Certificate, Advocate's Checklist"
        in text
    )
    assert "may be on any opening page or on the closing pages" in text
    assert "do not invent name, code, email, mobile, firm, chamber, or PIN" in text
    assert "Advocate's Checklist" in text


def test_inject_where_to_look_petition_type_and_impugned_fallbacks() -> None:
    schema = {
        "properties": {
            "petition_type": {"description": "Petition type."},
            "impugned_orders": {"description": "Primary impugned order only."},
        }
    }
    updated = inject_where_to_look(
        schema,
        {
            "petition_type": FieldSources(
                fill=("Main Petition", "Cover Page"),
                verify=("Cover Page", "Main Petition"),
            ),
            "impugned_orders": FieldSources(
                fill=(
                    "Impugned Order",
                    "Main Petition",
                    "Cover Page",
                    "AOR's Certificate",
                    "Affidavit",
                ),
            ),
        },
    )
    petition_type = updated["properties"]["petition_type"]["description"]
    assert "Fill only from Main Petition, Cover Page" in petition_type
    assert "Fill from the cause title of the Main Petition first" in petition_type
    assert "use the Cover Page cause title" in petition_type
    impugned = updated["properties"]["impugned_orders"]["description"]
    assert "If the Impugned Order document is in this pack, fill from it" in impugned
    assert "bracketed particulars" in impugned
    assert "AOR's Certificate, and Affidavit" in impugned


def test_extract_system_prompt_searches_the_opening_window() -> None:
    prompt = build_extract_system_prompt(type_catalog("SLP_CIVIL"))
    assert "Opening pages are the first 30 pages" in prompt
    assert (
        "Do not assume where the Cover Page, Main Petition, Vakalatnama, or any "
        "other section is" in prompt
    )
    assert "- petitioners and respondents: every numbered party" in prompt
    assert "- cause_title: the caption from whichever opening page prints it" in prompt
    assert "- petition_type: the type as printed" in prompt
    assert "Copy printed text only" in prompt
    assert "write N/A" in prompt
    assert "Do not stop after the first name" in prompt
    assert "- advocates_on_record: the printed advocate footer" in prompt
    assert "Do not invent name, code, email, mobile, firm, chamber, or PIN" in prompt
    assert "- impugned_orders: court, date, and case number" in prompt
    assert "- petition_date: after that prayer" in prompt
    assert "Date Drafted wins when both are printed" in prompt


def test_overlay_uses_stitched_document_parts() -> None:
    catalog, parts = validate_parts(
        "SLP_CIVIL",
        _required_parts("SLP_CIVIL"),
    )
    pages_by_slot = {item.slot_id: {1: item.slot_id} for item in parts}
    _markdown, page_parts = stitch_parsed_parts(catalog, parts, pages_by_slot)
    payload = {"filing_summary": {}}
    overlay_split_documents(payload, page_parts)
    assert "filing_summary" not in payload
    names = [span["name"] for span in payload["documents"]]
    assert "Main Petition" in names
    assert "Synopsis & List of Dates & Events" in names
    assert "Memo of Appearance + Vakalatnama" in names
    assert "Synopsis" not in names
    assert "List of Dates & Events" not in names
    assert "Memo of Appearance" not in names
    assert "Vakalatnama" not in names
    assert payload["document_counts"]["processed"] == len(payload["documents"])


def test_overlay_merges_combined_slots_into_one_document_row() -> None:
    payload: dict = {}
    overlay_split_documents(
        payload,
        {
            11: ["Synopsis"],
            12: ["List of Dates & Events"],
            13: ["Synopsis", "List of Dates & Events"],
            48: ["Memo of Appearance", "Vakalatnama"],
            15: ["Main Petition"],
        },
    )
    spans = {item["name"]: item for item in payload["documents"]}
    assert spans["Synopsis & List of Dates & Events"] == {
        "name": "Synopsis & List of Dates & Events",
        "start_page": 11,
        "end_page": 13,
    }
    assert spans["Memo of Appearance + Vakalatnama"] == {
        "name": "Memo of Appearance + Vakalatnama",
        "start_page": 48,
        "end_page": 48,
    }
    assert "Synopsis" not in spans
    assert "List of Dates & Events" not in spans
    assert "Memo of Appearance" not in spans
    assert "Vakalatnama" not in spans
    names = [item["name"] for item in payload["documents"]]
    assert names.index("Synopsis & List of Dates & Events") < names.index(
        "Main Petition"
    )


def test_extract_envelope_sets_null_ids_and_stitch_documents() -> None:
    record = {
        "court": "Supreme Court of India",
        "petition_type": None,
        "cause_title": {"title": "A v. B"},
        "petitioners": [{"name": "A", "source_pages": "6, 7"}],
        "filing_summary": {"documents": {"items": ["V/A"]}},
    }
    stamp_source_pages(record)
    wrapped = apply_extract_envelope(
        record,
        page_parts={1: ["Cover Page"], 2: ["Main Petition"]},
        filing_type="SLP_CIVIL",
        overall_confidence=0.91,
        generated_at="2026-09-04T12:00:00+05:30",
    )
    assert wrapped["schema_version"] == "extraction-v1"
    assert wrapped["job_type"] == "compiled_petition"
    assert wrapped["organization_id"] is None
    assert wrapped["workspace_id"] is None
    assert wrapped["user_id"] is None
    assert wrapped["primary_document_id"] is None
    assert wrapped["court"] == "Supreme Court of India"
    assert wrapped["petition_type"] == "Special Leave Petition (Civil)"
    assert wrapped["overall_confidence"] == "91%"
    assert wrapped["generated_at"] == "2026-09-04T12:00:00+05:30"
    assert wrapped["documents"] == [
        {"name": "Cover Page", "start_page": 1, "end_page": 1},
        {"name": "Main Petition", "start_page": 2, "end_page": 2},
    ]
    assert wrapped["petitioners"][0]["source_pages"] == [6, 7]
    assert "classification" not in wrapped
    assert "applications" not in wrapped
    assert "filing_summary" not in wrapped


def test_stamp_review_status_replaces_llamaextract_error() -> None:
    stamped = stamp_review_status(
        {
            "status": "error",
            "file_name": "Cover_Page.pdf",
            "data": {"petition_type": "SLP_CIVIL"},
        }
    )
    assert stamped["status"] == "pending_review"
    assert stamped["metadata"]["extract_status"] == "error"
    already = stamp_review_status({"status": "rejected", "metadata": {}})
    assert already["status"] == "rejected"


def test_envelope_restores_defect_005_parties_and_coram_bench() -> None:
    record = {
        "cause_title": {
            "main_petitioner": "Lalit Mohan Aggarwal",
            "main_respondent": "Andhra Bank",
        },
        "petitioners": [{"serial": 1, "name": "Lalit Mohan Aggarwal"}],
        "respondents": [
            {"serial": 1, "name": "Andhra Bank"},
            {
                "serial": 2,
                "name": "Sh Atul Gupta",
                "relation": "S/o",
                "guardian_name": "Sh S.R. Gupta",
                "address": "D-4 Balwant Enclave, Meerut, Uttar Pradesh",
            },
        ],
        "impugned_orders": [
            {
                "case_number": "W.P.(C) 8749/2020",
                "Forum": "IN THE HIGH COURT OF DELHI AT NEW DELHI",
                "bench": "NEW DELHI",
            }
        ],
    }
    page_markdown = {
        11: (
            "2. (a) Petitioner No.1. Lalit Mohan Aggarwal "
            "(b) Petitioner No.2. Ajay Bansal (c) Phone number: 9412071213 "
            "3. (a) Respondent No.1: Andhra Bank (now Union Bank of India) "
            "Respondent No. 2: Sh Atul Gupta, "
            "Respondent No. 3: M/s Reema Papers Pvt Ltd "
            "Respondent No. 4: Sh Ritesh Gupta (b) Mobile phone number: 011-27106869"
        ),
        17: (
            "IN THE HIGH COURT OF DELHI AT NEW DELHI\n"
            "CORAM:\n"
            "HON'BLE MR. JUSTICE VIPIN SANGHI\n"
            "HON'BLE MS. JUSTICE REKHA PALLI\n"
            "VIPIN SANGHI, J. (ORAL)"
        ),
    }
    page_parts = {
        11: ["Listing Proforma"],
        17: ["Impugned Order"],
    }

    wrapped = apply_extract_envelope(
        record,
        page_markdown=page_markdown,
        page_parts=page_parts,
        filing_type="SLP_CIVIL",
    )

    assert [party["name"] for party in wrapped["petitioners"]] == [
        "Lalit Mohan Aggarwal",
        "Ajay Bansal",
    ]
    assert [party["name"] for party in wrapped["respondents"]] == [
        "Andhra Bank",
        "Sh Atul Gupta",
        "M/s Reema Papers Pvt Ltd",
        "Sh Ritesh Gupta",
    ]
    assert wrapped["respondents"][1]["relation"] == "S/o"
    assert wrapped["respondents"][1]["guardian_name"] == "Sh S.R. Gupta"
    assert wrapped["respondents"][1]["address"] == (
        "D-4 Balwant Enclave, Meerut, Uttar Pradesh"
    )
    assert wrapped["cause_title"]["formatted_title"] == (
        "Lalit Mohan Aggarwal and Anr. VS Andhra Bank and Ors."
    )
    assert wrapped["impugned_orders"][0]["bench"] == (
        "HON'BLE MR. JUSTICE VIPIN SANGHI; HON'BLE MS. JUSTICE REKHA PALLI"
    )


def test_envelope_restores_numbered_main_petition_respondent() -> None:
    record = {
        "cause_title": {
            "main_petitioner": "Kailash Negi Alias Anmol",
            "main_respondent": "Smt. Shalija Shah And Anr.",
        },
        "petitioners": [{"name": "Kailash Negi Alias Anmol"}],
        "respondents": [{"name": "Smt. Shailja Shah"}],
    }
    page_markdown = {
        25: (
            "IN THE HON'BLE SUPREME COURT OF INDIA\n"
            "BETWEEN:\n"
            "Kailash Negi Alias Anmol\n"
            "VERSUS\n"
            "1. Smt. Shailja Shah\n"
            "W/o Shri Neeraj Sah\n"
            "R/o Ward No. 10, Sukhatal, Nainital\n"
            "2. Smt. Bandana Shah\n"
            "W/o Sh. Vivek Shah\n"
            "R/o A-901, La Lagune Apartments, Gurgaon\n"
            "SPECIAL LEAVE PETITION UNDER ARTICLE 136 OF THE CONSTITUTION OF INDIA\n"
            "1. A numbered pleading paragraph that is not a party\n"
        )
    }

    wrapped = apply_extract_envelope(
        record,
        page_markdown=page_markdown,
        page_parts={25: ["Main Petition"]},
    )

    assert [party["name"] for party in wrapped["respondents"]] == [
        "Smt. Shailja Shah",
        "Smt. Bandana Shah",
    ]
    assert wrapped["respondents"][0]["serial"] == 1
    assert wrapped["respondents"][1] == {
        "serial": 2,
        "name": "Smt. Bandana Shah",
        "kind": "INDIVIDUAL",
        "source_part": "Main Petition",
        "source_pages": [25],
        "raw_text": "Smt. Bandana Shah",
        "is_primary": False,
    }
    assert wrapped["cause_title"]["formatted_title"] == (
        "Kailash Negi Alias Anmol VS Smt. Shalija Shah and Anr."
    )


def test_envelope_restores_numbered_respondents_from_llamaparse_html_table() -> None:
    """LlamaParse emits cause-title party schedules as HTML tables."""
    record = {
        "cause_title": {
            "main_petitioner": "Kailash Negi Alias Anmol",
            "main_respondent": "Smt. Shalija Shah",
        },
        "petitioners": [{"name": "Kailash Negi Alias Anmol"}],
        "respondents": [{"name": "Smt. Shalija Shah"}],
    }
    page_markdown = {
        2: (
            "## **IN THE HON’BLE SUPREME COURT OF INDIA**\n\n"
            "**<u>BETWEEN:</u>**\n\n"
            "<table><tr><td><strong>Kailash Negi Alias Anmol</strong></td>"
            "<td>Petitioner</td></tr></table>\n\n"
            "#### **VERSUS**\n\n"
            "<table><tr><td>1. Smt. Shailja Shah</td><td>Respondent</td>"
            "<td>Respondent</td></tr>\n"
            "<tr><td>W/o Shri Neeraj Sah</td><td>No. 1</td><td>No. 1</td></tr>\n"
            "<tr><td>2. Smt. Bandana Shah</td><td>Respondent</td>"
            "<td>Respondent</td></tr>\n"
            "<tr><td>W/o Sh. Vivek Shah</td><td>No. 2</td><td>No. 2</td>"
            "</tr></table>\n\n"
            "**<u>SPECIAL LEAVE PETITION UNDER ARTICLE 136 OF THE "
            "CONSTITUTION OF INDIA</u>**\n"
        )
    }

    wrapped = apply_extract_envelope(
        record,
        page_markdown=page_markdown,
        page_parts={2: ["Main Petition"]},
    )

    assert [party["name"] for party in wrapped["respondents"]] == [
        "Smt. Shalija Shah",
        "Smt. Bandana Shah",
    ]
    assert [party["serial"] for party in wrapped["respondents"]] == [1, 2]
    assert wrapped["respondents"][1]["source_part"] == "Main Petition"
    assert wrapped["respondents"][1]["source_pages"] == [2]


def test_envelope_restores_numbered_main_petition_petitioners() -> None:
    record = {
        "cause_title": {
            "main_petitioner": "Asha Devi",
            "main_respondent": "State of Uttarakhand",
        },
        "petitioners": [{"name": "Asha Devi"}],
        "respondents": [{"name": "State of Uttarakhand"}],
    }
    page_markdown = {
        7: (
            "**BETWEEN:**\n"
            "**1. Asha Devi**\n"
            "W/o Ram Lal\n"
            "2. Mohan Lal\n"
            "S/o Ram Lal\n"
            "**VERSUS**\n"
            "1. State of Uttarakhand\n"
            "Through its Secretary\n"
            "**WRIT PETITION UNDER ARTICLE 32**\n"
        )
    }

    wrapped = apply_extract_envelope(
        record,
        page_markdown=page_markdown,
        page_parts={7: ["Main Petition"]},
    )

    assert [party["name"] for party in wrapped["petitioners"]] == [
        "Asha Devi",
        "Mohan Lal",
    ]
    assert [party["name"] for party in wrapped["respondents"]] == [
        "State of Uttarakhand"
    ]


def test_envelope_restores_party_schedule_continued_on_next_page() -> None:
    record = {
        "petitioners": [{"name": "Asha Devi"}],
        "respondents": [{"name": "Union of India"}],
    }
    page_markdown = {
        10: "BETWEEN:\n1. Asha Devi\nVERSUS\n1. Union of India\n",
        11: (
            "2. State of Uttarakhand\n"
            "3. District Magistrate, Dehradun\n"
            "SPECIAL LEAVE PETITION UNDER ARTICLE 136\n"
            "1. This is a pleading paragraph, not a party.\n"
        ),
    }

    wrapped = apply_extract_envelope(
        record,
        page_markdown=page_markdown,
        page_parts={10: ["Main Petition"], 11: ["Main Petition"]},
    )

    assert [party["name"] for party in wrapped["respondents"]] == [
        "Union of India",
        "State of Uttarakhand",
        "District Magistrate, Dehradun",
    ]
    assert wrapped["respondents"][1]["source_pages"] == [11]
    assert wrapped["respondents"][2]["source_pages"] == [11]


def test_envelope_recovers_first_party_when_model_returned_only_second() -> None:
    wrapped = apply_extract_envelope(
        {"respondents": [{"name": "Smt. Bandana Shah"}]},
        page_markdown={
            25: (
                "BETWEEN:\nKailash Negi\nVERSUS\n"
                "1. Smt. Shailja Shah\n2. Smt. Bandana Shah\n"
                "SPECIAL LEAVE PETITION UNDER ARTICLE 136\n"
            )
        },
        page_parts={25: ["Main Petition"]},
    )

    assert [party["name"] for party in wrapped["respondents"]] == [
        "Smt. Shailja Shah",
        "Smt. Bandana Shah",
    ]
    assert [party["serial"] for party in wrapped["respondents"]] == [1, 2]


def test_envelope_does_not_recover_parties_outside_main_petition() -> None:
    record = {
        "petitioners": [{"name": "Asha Devi"}],
        "respondents": [{"name": "State of Uttarakhand"}],
    }
    lower_court_text = (
        "BETWEEN:\n1. Lower Court Applicant\nVERSUS\n"
        "1. First Lower Court Party\n2. Second Lower Court Party\n"
    )

    wrapped = apply_extract_envelope(
        record,
        page_markdown={40: lower_court_text},
        page_parts={40: ["Annexure P-1"]},
    )

    assert [party["name"] for party in wrapped["respondents"]] == [
        "State of Uttarakhand"
    ]


def test_formatted_title_anr_and_ors() -> None:
    assert build_formatted_title("Meera Krishnan", 1, "Union of India", 1) == (
        "Meera Krishnan VS Union of India"
    )
    assert build_formatted_title("Meera Krishnan", 2, "Union of India", 2) == (
        "Meera Krishnan and Anr. VS Union of India and Anr."
    )
    assert build_formatted_title("Meera Krishnan", 2, "Union of India", 4) == (
        "Meera Krishnan and Anr. VS Union of India and Ors."
    )
    assert (
        build_formatted_title(
            "Kailash Negi Alias Anmol",
            1,
            "Smt. Shalija Shah And Anr",
            2,
        )
        == "Kailash Negi Alias Anmol VS Smt. Shalija Shah and Anr."
    )
    assert format_side_title("Smt. Shalija Shah And Anr ...Respondent(s)", 2) == (
        "Smt. Shalija Shah and Anr."
    )
    assert format_side_title("Meera Krishnan [And ors.]", 3) == (
        "Meera Krishnan and Ors."
    )
    assert format_side_title("Union of India [And Anr.]", 2) == (
        "Union of India and Anr."
    )
    assert (
        build_formatted_title(
            "Meera Krishnan [And ors.]",
            3,
            "Union of India [And Anr.]",
            2,
        )
        == "Meera Krishnan and Ors. VS Union of India and Anr."
    )


def test_relief_sort_drops_main_prayer_heading() -> None:
    raw = (
        "7. <u>**MAIN PRAYER**</u>:\n"
        "\n"
        "In the circumstances stated above, the Petitioners pray that this "
        "Hon’ble Court may be pleased to:\n"
        "\n"
        "(i) Pass an order granting Special Leave to Appeal against judgement "
        "dated 09.02.2026 passed by the Hon’ble High Court of Uttarakhand at "
        "Nainital in MCRC No. 08/2026 in CLR No. 67/2022;"
    )
    cleaned = clean_relief_sort(raw)
    assert cleaned is not None
    assert "MAIN PRAYER" not in cleaned
    assert "<u>" not in cleaned
    assert cleaned.startswith("In the circumstances stated above")
    wrapped = apply_extract_envelope({"relief_sort": raw})
    assert wrapped["relief_sort"] == cleaned


def test_petition_date_after_main_prayer() -> None:
    closing = (
        "7. MAIN PRAYER:\n"
        "In the circumstances stated above, grant special leave against the "
        "judgement dated 09.02.2026 passed by the High Court.\n"
        "\n"
        "Place: New Delhi\n"
        "Date: 04.09.2026\n"
        "DRAWN & FILED BY\n"
    )
    assert petition_date_from_closing(closing) == "04.09.2026"
    assert clean_petition_date("Date: 04.09.2026") == "04.09.2026"
    assert clean_petition_date("N/A") is None
    assert (
        petition_date_from_closing(
            "MAIN PRAYER:\nGrant leave against the judgement dated 09.02.2026."
        )
        is None
    )
    assert (
        petition_date_from_closing(
            "MAIN PRAYER:\nDated at New Delhi on 12th day of March, 2024"
        )
        == "12th day of March, 2024"
    )
    assert (
        petition_date_from_closing(
            "MAIN PRAYER:\nGrant leave.\nDate: 04.09.2026\nPrayer is thus submitted."
        )
        == "04.09.2026"
    )
    assert (
        petition_date_from_closing(
            "MAIN PRAYER:\n"
            "The petition was filed on 01.01.2020.\n"
            "Date Filed on: 15.03.2024\n"
            "Date Drafted: 10.03.2024\n"
        )
        == "10.03.2024"
    )


def test_petition_date_prefers_date_drafted_over_date_filed_on() -> None:
    closing = (
        "**MAIN PRAYER**\n"
        "The petitioner was constrained to file this petition.\n"
        "Date Drafted: 10th March, 2024\n"
        "Date Filed on: 15/03/2024\n"
    )
    assert petition_date_from_closing(closing) == "10th March, 2024"
    assert (
        clean_petition_date("Date Drafted: 10.03.2024\nDate Filed on: 15.03.2024")
        == "10.03.2024"
    )
    assert (
        petition_date_from_closing(
            "MAIN PRAYER:\n\nDate Filed on: 15.03.2024\nAdvocate for the Petitioner"
        )
        == "15.03.2024"
    )
    assert (
        petition_date_from_closing(
            "MAIN PRAYER:\nDate Drafted\n10.03.2024\nDate Filed on\n15.03.2024\n"
        )
        == "10.03.2024"
    )
    assert (
        petition_date_from_closing(
            "MAIN PRAYER:\nDrawn on: 10.10.2025\nFiled on: 12.12.2025\n"
        )
        == "10.10.2025"
    )


def test_envelope_petition_date_uses_main_petition_last_page() -> None:
    closing = (
        "MAIN PRAYER:\n"
        "Grant leave against the order dated 09.02.2026.\n"
        "Date Drafted: 10.03.2024\n"
        "Date Filed on: 15.03.2024\n"
    )
    wrapped = apply_extract_envelope(
        {"petition_date": "15.03.2024"},
        page_markdown={4: "cause title", 18: closing},
        page_parts={4: "Main Petition", 18: "Main Petition"},
    )
    assert wrapped["petition_date"] == "10.03.2024"


def test_envelope_strips_cover_anr_before_formatting() -> None:
    wrapped = apply_extract_envelope(
        {
            "cause_title": {
                "main_petitioner": "Kailash Negi Alias Anmol",
                "main_respondent": "Smt. Shalija Shah And Anr",
            },
            "petitioners": [{"name": "Kailash Negi Alias Anmol"}],
            "respondents": [
                {"name": "Smt. Shalija Shah"},
                {"name": "Another"},
            ],
        }
    )
    cause = wrapped["cause_title"]
    assert cause["main_respondent"] == "Smt. Shalija Shah"
    assert cause["formatted_title"] == (
        "Kailash Negi Alias Anmol VS Smt. Shalija Shah and Anr."
    )


def test_envelope_drops_brackets_around_anr_ors() -> None:
    wrapped = apply_extract_envelope(
        {
            "cause_title": {
                "main_petitioner": "Meera Krishnan [And ors.]",
                "main_respondent": "Union of India [And Anr.]",
                "formatted_title": (
                    "Meera Krishnan [And ors.] VS Union of India [And Anr.]"
                ),
            },
            "petitioners": [
                {"name": "Meera Krishnan"},
                {"name": "Ramesh"},
                {"name": "Suresh"},
            ],
            "respondents": [
                {"name": "Union of India"},
                {"name": "Ajay"},
            ],
        }
    )
    cause = wrapped["cause_title"]
    assert cause["main_petitioner"] == "Meera Krishnan"
    assert cause["main_respondent"] == "Union of India"
    assert cause["formatted_title"] == (
        "Meera Krishnan and Ors. VS Union of India and Anr."
    )
    assert "[" not in cause["formatted_title"]
    assert "]" not in cause["formatted_title"]


def test_organization_name_prefixes_and_suffixes() -> None:
    assert is_organization_name("Union of India")
    assert is_organization_name("The State of Maharashtra")
    assert is_organization_name("M/s Acme Traders")
    assert is_organization_name("Acme Pvt. Ltd.")
    assert is_organization_name("Helping Hands Foundation")
    assert not is_organization_name("Meera Krishnan")


def test_envelope_formats_title_kind_acting_through_and_confidence() -> None:
    record = {
        "court": {"name": "Supreme Court of India"},
        "cause_title": {
            "title": "Meera Krishnan v. Union of India",
            "main_petitioner": "Meera Krishnan",
            "main_respondent": "Union of India",
            "confidence": 0.95,
        },
        "petitioners": [
            {"name": "Meera Krishnan", "kind": "individual"},
            {"name": "Ramesh"},
        ],
        "respondents": [
            {
                "name": "Union of India",
                "kind": "individual",
                "source_part": "Memo of Parties",
                "source_pages": [8],
            },
            {"name": "Ajay"},
            {"name": "State of Karnataka"},
        ],
        "inconsistencies": {
            "items": [
                {"id": "1", "label": "Court spelling", "detail": "Cover vs petition"}
            ],
        },
    }
    wrapped = apply_extract_envelope(
        record,
        overall_confidence=0.65,
        field_confidence={"petitioners": [0.9, 0.8]},
    )
    assert wrapped["court"] == "Supreme Court of India"
    assert wrapped["cause_title"]["formatted_title"] == (
        "Meera Krishnan and Anr. VS Union of India and Ors."
    )
    assert wrapped["cause_title"]["confidence"] == "95%"
    assert wrapped["petitioners"][0]["kind"] == "INDIVIDUAL"
    assert wrapped["petitioners"][0]["is_primary"] is True
    assert wrapped["petitioners"][0]["confidence"] == "90%"
    assert wrapped["respondents"][0]["kind"] == "ORGANIZATION"
    assert wrapped["respondents"][0]["is_primary"] is True
    missing = wrapped["inconsistencies"]["items"]
    assert any(item.get("label") == "Missing acting through" for item in missing)
    assert missing[0]["raw_text"] == "Cover vs petition"
    assert wrapped["overall_confidence"] == "65%"
    assert confidence_percent_string(0.91) == "91%"
    assert confidence_percent_string("95%") == "95%"


def test_cover_page_petitioner_respondent_labels_are_not_inconsistencies() -> None:
    dotted = (
        'Cover Page: "Smt. Shalija Shah And Anr ...Respondent(s)" vs '
        'Main Petition/Affidavit/Vakalatnama: "Smt. Shalija Shah And Anr"'
    )
    plain = (
        'Cover Page: "Smt. Shalija Shah And Anr Petitioner" vs '
        'Main Petition: "Smt. Shalija Shah And Anr"'
    )
    assert strip_party_role_label("Smt. Shalija Shah And Anr ...Respondent(s)") == (
        "Smt. Shalija Shah And Anr"
    )
    assert strip_party_role_label("Smt. Shalija Shah And Anr Petitioner") == (
        "Smt. Shalija Shah And Anr"
    )
    assert strip_party_role_label("A .... Petitioner Respondent(s)") == "A"
    assert is_party_role_label_mismatch(dotted)
    assert is_party_role_label_mismatch(plain)
    assert not is_party_role_label_mismatch(
        'Cover Page: "Smt. Shalija Shah" vs Main Petition: "Smt. Shailja Shah"'
    )
    caps = (
        "Petitioner spelling mismatch in impugned order: Main Petition/Cover Page: "
        '"Kailash Negi Alias Anmol"; Impugned Order: "KAILASH NEGI ALIAS ANMOL"'
    )
    assert is_party_role_label_mismatch(caps)
    wrapped = apply_extract_envelope(
        {
            "inconsistencies": {
                "items": [
                    {
                        "id": "1",
                        "label": "cause title respondent capitalization",
                        "raw_text": dotted,
                    },
                    {
                        "id": "2",
                        "label": "Petitioner spelling mismatch in impugned order",
                        "raw_text": caps,
                    },
                    {
                        "id": "3",
                        "label": "Name spelling",
                        "raw_text": (
                            'Cover Page: "Smt. Shalija Shah" vs '
                            'Main Petition: "Smt. Shailja Shah"'
                        ),
                    },
                ],
                "source_part": ["Cover Page", "Main Petition"],
                "source_pages": [1, 27],
            }
        }
    )
    items = wrapped["inconsistencies"]["items"]
    assert len(items) == 1
    assert items[0]["id"] == "1"
    assert items[0]["raw_text"] == (
        'Cause Title: "Smt. Shalija Shah"; Main Petition: "Smt. Shailja Shah"'
    )
    assert "AOR" not in items[0]["raw_text"]
    assert "And Anr" not in items[0]["raw_text"]


@pytest.mark.timeout(2)
def test_role_label_cleanup_is_linear_for_ocr_dot_leaders() -> None:
    dot_leader = "." * 256
    unrelated = f"पुलिस थाना {dot_leader} पुलिस थाना गांधीनगर"

    assert strip_party_role_label(unrelated) == unrelated
    assert strip_party_role_label(f"Manoj Saini {dot_leader} Respondent(s)") == (
        "Manoj Saini"
    )


def test_duplicate_respondent_spelling_inconsistencies_are_merged() -> None:
    wrapped = apply_extract_envelope(
        {
            "inconsistencies": {
                "items": [
                    {
                        "id": "1",
                        "label": "Main respondent spelling mismatch",
                        "raw_text": (
                            'Cover Page: "Smt. Shalija Shah And Anr ...Respondent(s)"; '
                            'Main Petition: "Smt. Shailja Shah" / "1. Smt. Shailja Shah"'
                        ),
                    },
                    {
                        "id": "2",
                        "label": "Respondent name spelling mismatch",
                        "raw_text": (
                            'Cover Page: "Smt. Shalija Shah"; '
                            'Main Petition: "Smt. Shailja Shah"'
                        ),
                    },
                ]
            }
        }
    )
    items = wrapped["inconsistencies"]["items"]
    assert len(items) == 1
    assert items[0]["id"] == "1"
    assert items[0]["raw_text"] == (
        'Cause Title: "Smt. Shalija Shah"; Main Petition: "Smt. Shailja Shah"'
    )


def test_extra_respondent_is_not_cover_page_anr_spelling_error() -> None:
    respondent_1 = (
        "Cover Page / AOR's Declaration / Affidavit / Vakalatnama: "
        '"Smt. Shalija Shah And Anr"; Main Petition: "Smt. Shailja Shah"'
    )
    respondent_2 = (
        "Cover Page / AOR's Declaration / Affidavit / Vakalatnama: "
        '"Smt. Shalija Shah And Anr"; Main Petition: "Smt. Bandana Shah"'
    )
    assert names_are_spelling_variants("Smt. Shalija Shah", "Smt. Shailja Shah")
    assert not names_are_spelling_variants("Smt. Shalija Shah", "Smt. Bandana Shah")
    assert not is_extra_party_caption_mismatch(respondent_1, "Respondent 1 spelling")
    assert is_extra_party_caption_mismatch(respondent_2, "Respondent 2 spelling")
    wrapped = apply_extract_envelope(
        {
            "inconsistencies": {
                "items": [
                    {
                        "id": "1",
                        "label": "Respondent 1 spelling",
                        "raw_text": respondent_1,
                    },
                    {
                        "id": "2",
                        "label": "Respondent 2 spelling",
                        "raw_text": respondent_2,
                    },
                ]
            }
        }
    )
    items = wrapped["inconsistencies"]["items"]
    assert len(items) == 1
    assert items[0]["label"] == "Main respondent spelling"
    assert items[0]["raw_text"] == (
        'Cause Title: "Smt. Shalija Shah"; Main Petition: "Smt. Shailja Shah"'
    )
    assert "Bandana" not in items[0]["raw_text"]
    assert "AOR" not in items[0]["raw_text"]
    assert "And Anr" not in items[0]["raw_text"]


def test_main_respondent_spelling_is_kept_even_if_extract_omits_it() -> None:
    wrapped = apply_extract_envelope(
        {
            "cause_title": {
                "main_petitioner": "Kailash Negi Alias Anmol",
                "main_respondent": "Smt. Shalija Shah And Anr",
            },
            "petitioners": [{"name": "Kailash Negi Alias Anmol"}],
            "respondents": [
                {"name": "Smt. Shailja Shah"},
                {"name": "Smt. Bandana Shah"},
            ],
            "inconsistencies": {
                "items": [
                    {
                        "id": "1",
                        "label": "Respondent 2 spelling",
                        "raw_text": (
                            "Cover Page / AOR's Declaration / Affidavit / Vakalatnama: "
                            '"Smt. Shalija Shah And Anr"; Main Petition: "Smt. Bandana Shah"'
                        ),
                    }
                ]
            },
        }
    )
    items = wrapped["inconsistencies"]["items"]
    assert len(items) == 1
    assert items[0]["label"] == "Main respondent spelling"
    assert items[0]["raw_text"] == (
        'Cause Title: "Smt. Shalija Shah"; Main Petition: "Smt. Shailja Shah"'
    )
    assert "Bandana" not in items[0]["raw_text"]
    assert wrapped["respondents"][0]["is_primary"] is True
    assert wrapped["respondents"][1]["is_primary"] is False


def test_cause_title_petitioner_must_match_main_petition_first_page() -> None:
    wrapped = apply_extract_envelope(
        {
            "cause_title": {
                "main_petitioner": "Ram Kumar",
                "main_respondent": "Union of India",
            },
            "petitioners": [{"name": "Shyam Kumar"}],
            "respondents": [{"name": "Union of India"}],
        }
    )
    items = wrapped["inconsistencies"]["items"]
    assert any(
        item.get("label") == "Cause title petitioner mismatch"
        and item.get("raw_text")
        == 'Cause Title: "Ram Kumar"; Main Petition: "Shyam Kumar"'
        for item in items
    )


def test_cause_title_petitioner_listed_as_respondent_is_flagged() -> None:
    wrapped = apply_extract_envelope(
        {
            "cause_title": {
                "main_petitioner": "Ram Kumar",
                "main_respondent": "Union of India",
            },
            "petitioners": [{"name": "Shyam Kumar"}],
            "respondents": [
                {"name": "Union of India"},
                {"name": "Ram Kumar"},
            ],
        }
    )
    items = wrapped["inconsistencies"]["items"]
    assert any(
        item.get("label") == "Cause title petitioner listed as respondent"
        and 'Cause Title petitioner: "Ram Kumar"' in (item.get("raw_text") or "")
        for item in items
    )
    assert not any(
        item.get("label") == "Cause title petitioner mismatch" for item in items
    )


def test_cause_title_petitioner_missing_on_main_petition_is_flagged() -> None:
    wrapped = apply_extract_envelope(
        {
            "cause_title": {
                "main_petitioner": "Ram Kumar",
                "main_respondent": "Union of India",
            },
            "petitioners": [],
            "respondents": [{"name": "Union of India"}],
        }
    )
    items = wrapped["inconsistencies"]["items"]
    assert any(
        item.get("label") == "Cause title petitioner missing on Main Petition"
        and 'Cause Title petitioner: "Ram Kumar"' in (item.get("raw_text") or "")
        for item in items
    )


def test_matching_cause_title_and_first_page_is_not_flagged() -> None:
    wrapped = apply_extract_envelope(
        {
            "cause_title": {
                "main_petitioner": "Ram Kumar",
                "main_respondent": "Union of India",
            },
            "petitioners": [
                {"name": "Ram Kumar"},
                {"name": "Anita Kumar"},
                {"name": "Suresh Kumar"},
                {"name": "Meena Kumar"},
            ],
            "respondents": [
                {"name": "Union of India"},
                {"name": "State of Rajasthan"},
                {"name": "Collector, Jaipur"},
            ],
        }
    )
    items = (wrapped.get("inconsistencies") or {}).get("items") or []
    assert not any(
        "Cause title" in (item.get("label") or "")
        or "spelling" in (item.get("label") or "").lower()
        for item in items
    )


def test_bundle_hash_is_stable() -> None:
    parts = [
        SplitPartInput(slot_id="b", file_id="2", file_hash="h2"),
        SplitPartInput(slot_id="a", file_id="1", file_hash="h1"),
    ]
    assert bundle_file_hash(parts) == bundle_file_hash(list(reversed(parts)))
    assert bundle_file_hash(parts, preserve_order=True) != bundle_file_hash(
        list(reversed(parts)), preserve_order=True
    )


def test_display_filename_prefers_uploaded_bundle_name() -> None:
    parts = [
        SplitPartInput(
            slot_id="cover_page",
            file_id="1",
            filename="Cover Page.pdf",
        ),
        SplitPartInput(
            slot_id="petition",
            file_id="2",
            filename="Main Petition.pdf",
        ),
    ]
    assert (
        display_filename("SLP_CIVIL", parts, original="Defect_SLP_Civil.pdf")
        == "Defect_SLP_Civil.pdf"
    )


def test_empty_parse_still_stamps_document_part() -> None:
    catalog, parts = validate_parts(
        "SLP_CRIMINAL",
        [
            {
                "slot_id": "petition",
                "file_id": "file-petition",
                "filename": "petition.pdf",
            },
            *[
                item
                for item in _required_parts("SLP_CRIMINAL")
                if item["slot_id"] != "petition"
            ],
        ],
    )
    pages_by_slot = {
        item.slot_id: {} if item.slot_id == "petition" else {1: "ok"} for item in parts
    }
    page_markdown, page_parts = stitch_parsed_parts(catalog, parts, pages_by_slot)
    petition_pages = [
        page for page, names in page_parts.items() if names == ["Main Petition"]
    ]
    assert len(petition_pages) == 1
    assert "No parse text" in page_markdown[petition_pages[0]]
    pack = build_extract_pack_markdown(
        page_markdown, page_parts, extract_source_parts(catalog)
    )
    assert "No parse text" not in pack


def test_extract_pack_recovers_scanned_party_page_from_layout_words() -> None:
    catalog = type_catalog("SLP_CIVIL")
    page_markdown = {
        23: "POSITION OF PARTIES\n1. Lalit Mohan Aggarwal",
        25: "MOST RESPECTFULLY SHOWETH",
    }
    page_parts = {page: ["Main Petition"] for page in (23, 24, 25)}
    page_layout = {
        24: {
            "words": [
                {"t": "2.", "line": 1},
                {"t": "Sh.", "line": 1},
                {"t": "Atul", "line": 1},
                {"t": "Gupta,", "line": 1},
                {"t": "S/o", "line": 1},
                {"t": "Sh", "line": 1},
                {"t": "S.R.", "line": 1},
                {"t": "Gupta", "line": 1},
                {"t": "3.", "line": 2},
                {"t": "M/s", "line": 2},
                {"t": "Reema", "line": 2},
                {"t": "Papers", "line": 2},
                {"t": "Pvt.", "line": 2},
                {"t": "Ltd.", "line": 2},
            ]
        }
    }

    pack = build_extract_pack_markdown(
        page_markdown,
        page_parts,
        extract_source_parts(catalog),
        catalog=catalog,
        page_layout=page_layout,
    )

    assert "Sh. Atul Gupta, S/o Sh S.R. Gupta" in pack
    assert "M/s Reema Papers Pvt. Ltd." in pack
    assert "No parse text" not in pack


def test_page_maps_survive_string_keys() -> None:
    markdown = coerce_page_markdown({"1": "cover", "2": "petition body"})
    parts = coerce_page_parts({"1": "Cover Page", "2": ["Main Petition"]})
    assert markdown == {1: "cover", 2: "petition body"}
    assert parts == {1: ["Cover Page"], 2: ["Main Petition"]}
    assert coerce_page_parts({"3": "Petition"}) == {3: ["Main Petition"]}
    records = build_page_records(
        base_id="bundle",
        page_markdown=markdown,
        page_parts=parts,
    )
    by_page = {r["metadata"]["page_start"]: r["metadata"] for r in records}
    assert by_page[1]["document_part"] == "Cover Page"
    assert by_page[2]["document_part"] == "Main Petition"


@pytest.mark.asyncio
async def test_metadata_exposes_split_upload_types() -> None:
    result = await metadata_workflow.run(start_event=StartEvent())
    assert set(result.split_upload_types.keys()) == set(JUBEEX_UPLOAD_FILING_TYPES)
    criminal_ids = [
        slot["id"] for slot in result.split_upload_types["SLP_CRIMINAL"]["slots"]
    ]
    assert "court_fees" not in criminal_ids
    assert result.config["config_id"] == "jubeex_parse"
    assert result.config["classify"]["config_version"] == "1.0.0"
    assert result.config["extract"]["config_version"] == "1.0.3"
    assert result.config["split"]["config_version"] == "1.0.38"
    tp_civil_ids = [
        slot["id"]
        for slot in result.split_upload_types["TRANSFER_PETITION_CIVIL"]["slots"]
    ]
    tp_criminal_ids = [
        slot["id"]
        for slot in result.split_upload_types["TRANSFER_PETITION_CRIMINAL"]["slots"]
    ]
    assert "filing_memo" in tp_civil_ids
    assert "filing_memo" not in tp_criminal_ids
    civil_ids = [slot["id"] for slot in result.split_upload_types["SLP_CIVIL"]["slots"]]
    assert "filing_memo" in civil_ids
    assert "filing_memo" in criminal_ids
    assert "annexure_p1" in civil_ids
    assert "application_1" in civil_ids
    assert "annexures" not in civil_ids


def test_process_split_files_does_not_call_llama_split() -> None:
    source = inspect.getsource(ProcessSplitFilesWorkflow)
    assert "split.create" not in source
    assert "client.split" not in source
    assert "_split_page_parts" not in source
    module = inspect.getsource(
        __import__("extraction_review.process_split_files", fromlist=["workflow"])
    )
    assert "llama_cloud_client.split" not in module
    assert ".split.create" not in module


def test_process_split_files_does_not_classify() -> None:
    source = inspect.getsource(ProcessSplitFilesWorkflow)
    assert "classify.create" not in source
    assert "_wait_for_classify" not in source
    module = inspect.getsource(
        __import__("extraction_review.process_split_files", fromlist=["workflow"])
    )
    assert "classify.create" not in module
    assert "classify_file" not in source


def test_extract_input_falls_back_to_compiled_file() -> None:
    state = SplitFilesState(
        fallback_file_id="dfl-compiled-1",
        parts=[
            SplitPartEvent(slot_id="undefined", file_id="dfl-undef-1"),
        ],
    )
    assert extract_input_file_id(state) == "dfl-compiled-1"
    state.petition_file_id = "dfl-petition-1"
    assert extract_input_file_id(state) == "dfl-petition-1"


def test_process_file_prepare_does_not_extract() -> None:
    source = inspect.getsource(ProcessFileWorkflow)
    module = inspect.getsource(
        __import__("extraction_review.process_file", fromlist=["workflow"])
    )
    assert "extract.create" not in source
    assert "extract.create" not in module
    assert "InputRequired" not in source
    assert "InputRequired" not in module
    assert "agent_data.create" not in source
    assert "classify.create" in source
    assert "_split_page_parts" in source
    assert "slice_bundle_pdf" in source
    assert "_extract_sliced_parts" in module
    prepare_source = inspect.getsource(ProcessFileWorkflow.prepare_bundle)
    assert "_extract_sliced_parts" not in prepare_source
    assert "_upload_sliced_slots" in prepare_source
    assert "upload_sliced_slot_pdfs" in prepare_source


def _blank_pdf(page_count: int) -> bytes:
    writer = PdfWriter()
    for _ in range(page_count):
        writer.add_blank_page(width=72, height=72)
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_combined_vakalatnama_maps_to_vakalatnama_and_poa_slots() -> None:
    catalog = type_catalog("SLP_CIVIL")
    pages = map_slot_pages(
        catalog,
        {
            50: ["Vakalatnama + PoA/BR"],
            51: ["PoA/BR"],
        },
    )
    assert pages["vakalatnama_appearance"] == [50]
    assert pages["poa_br"] == [50, 51]


def test_vakalatnama_and_poa_are_separate_slots() -> None:
    catalog = type_catalog("SLP_CIVIL")
    slots = {slot.id: slot for slot in catalog.slots}
    assert slots["vakalatnama_appearance"].parts == (
        "Memo of Appearance",
        "Vakalatnama",
    )
    assert slots["vakalatnama_appearance"].label == ("Memo of Appearance + Vakalatnama")
    assert slots["poa_br"].parts == ("PoA/BR",)
    assert all("+" not in part for slot in catalog.slots for part in slot.parts)
    criminal = type_catalog("SLP_CRIMINAL")
    assert {slot.id for slot in criminal.slots} >= {"vakalatnama_appearance", "poa_br"}
    assert "vakalatnama" not in {slot.id for slot in catalog.slots}
    assert "memo_of_appearance" not in {slot.id for slot in catalog.slots}
    pages = map_slot_pages(
        catalog,
        {50: ["Vakalatnama"], 51: ["PoA/BR"]},
    )
    assert pages["vakalatnama_appearance"] == [50]
    assert pages["poa_br"] == [51]


def test_mixed_label_page_is_copied_into_both_slots() -> None:
    catalog = type_catalog("SLP_CIVIL")
    pages = map_slot_pages(
        catalog,
        {20: ["Affidavit", "Vakalatnama"]},
    )
    assert pages["affidavit"] == [20]
    assert pages["vakalatnama_appearance"] == [20]
    slices = {
        item.slot_id: item
        for item in slice_bundle_pdf(
            _blank_pdf(20),
            catalog,
            {20: ["Affidavit", "Vakalatnama"]},
            split_segments=[
                {"category": "Affidavit", "pages": [20]},
                {"category": "Vakalatnama", "pages": [20]},
            ],
        )
    }
    assert len(PdfReader(BytesIO(slices["affidavit"].pdf_bytes)).pages) == 1
    assert (
        len(PdfReader(BytesIO(slices["vakalatnama_appearance"].pdf_bytes)).pages) == 1
    )


def test_unmatched_labels_are_not_mapped_to_known_slots() -> None:
    catalog = type_catalog("SLP_CIVIL")
    pages = map_slot_pages(
        catalog,
        {
            1: ["Cover Page"],
            99: ["Caveat"],
            100: ["Uncategorized"],
        },
    )
    assert pages == {"cover_page": [1]}


def test_leftover_pages_go_to_undefined_slot() -> None:
    catalog = type_catalog("SLP_CIVIL")
    slices = {
        item.slot_id: item
        for item in slice_bundle_pdf(
            _blank_pdf(5),
            catalog,
            {
                1: ["Cover Page"],
                4: ["Caveat"],
                5: ["Uncategorized"],
            },
        )
    }
    assert slices["cover_page"].pages == (1,)
    assert slices["undefined"].pages == (2, 3, 4, 5)
    assert slices["undefined"].filename == "Undefined.pdf"
    assert slices["undefined"].page_span == ({"start": 2, "end": 5},)
    assert len(PdfReader(BytesIO(slices["undefined"].pdf_bytes)).pages) == 4
    assert leftover_pages(5, {"cover_page": [1]}) == [2, 3, 4, 5]


def test_no_undefined_slice_when_every_page_has_a_slot() -> None:
    catalog = type_catalog("SLP_CIVIL")
    slices = slice_bundle_pdf(
        _blank_pdf(2),
        catalog,
        {1: ["Cover Page"], 2: ["Main Petition"]},
    )
    by_id = {item.slot_id: item for item in slices}
    assert "undefined" not in by_id
    assert leftover_pages(2, {"cover_page": [1], "petition": [2]}) == []


def test_synopsis_slot_unions_synopsis_and_list_of_dates() -> None:
    catalog = type_catalog("SLP_CIVIL")
    pages = map_slot_pages(
        catalog,
        {
            10: ["Synopsis"],
            11: ["List of Dates & Events"],
            12: ["Synopsis", "List of Dates & Events"],
        },
    )
    assert pages["synopsis_lod"] == [10, 11, 12]
    assert format_page_span(pages["synopsis_lod"]) == "pp. 10–12"


def test_vakalatnama_slot_unions_appearance_and_vakalatnama() -> None:
    catalog = type_catalog("SLP_CIVIL")
    pages = map_slot_pages(
        catalog,
        {
            40: ["Memo of Appearance"],
            41: ["Vakalatnama"],
            42: ["Memo of Appearance", "Vakalatnama"],
        },
    )
    assert pages["vakalatnama_appearance"] == [40, 41, 42]
    assert format_page_span(pages["vakalatnama_appearance"]) == "pp. 40–42"


def test_filing_memo_maps_on_transfer_petition_civil() -> None:
    catalog = type_catalog("TRANSFER_PETITION_CIVIL")
    pages = map_slot_pages(catalog, {60: ["Filing Memo"]})
    assert pages["filing_memo"] == [60]
    criminal = type_catalog("TRANSFER_PETITION_CRIMINAL")
    assert "filing_memo" not in {slot.id for slot in criminal.slots}
    assert "court_fees" not in {slot.id for slot in catalog.slots}


def test_filing_memo_maps_on_slp_civil_and_criminal() -> None:
    civil = type_catalog("SLP_CIVIL")
    criminal = type_catalog("SLP_CRIMINAL")
    assert map_slot_pages(civil, {60: ["Filing Memo"]})["filing_memo"] == [60]
    assert map_slot_pages(criminal, {61: ["Filing Memo"]})["filing_memo"] == [61]
    assert "filing_memo" in {slot.id for slot in civil.slots}
    assert "filing_memo" in {slot.id for slot in criminal.slots}


def test_numbered_annexure_and_application_map_to_own_slots() -> None:
    catalog = type_catalog("SLP_CIVIL")
    pages = map_slot_pages(
        catalog,
        {
            20: ["Annexure P-1"],
            21: ["Annexure P-2"],
            22: ["Annexures"],
            30: ["Application 1"],
            31: ["Application 3"],
            32: ["Application"],
        },
    )
    assert pages["annexure_p1"] == [20]
    assert pages["annexure_p2"] == [21]
    assert pages["annexures"] == [22]
    assert pages["application_1"] == [30]
    assert pages["application_3"] == [31]
    assert pages["applications"] == [32]
    assert "20" not in str(pages.get("annexures", []))


def test_catchall_annexures_and_applications_promote_to_first_numbered_slot() -> None:
    catalog = type_catalog("SLP_CIVIL")
    pages = map_slot_pages(
        catalog,
        {
            20: ["Annexures"],
            21: ["Annexures"],
            30: ["Application"],
            31: ["Application"],
        },
    )
    assert pages["annexure_p1"] == [20, 21]
    assert pages["application_1"] == [30, 31]
    assert "annexures" not in pages
    assert "applications" not in pages
    slices = {
        item.slot_id: item
        for item in slice_bundle_pdf(
            _blank_pdf(31),
            catalog,
            {
                20: ["Annexures"],
                21: ["Annexures"],
                30: ["Application"],
                31: ["Application"],
            },
        )
    }
    assert slices["annexure_p1"].filename == "Annexure P-1.pdf"
    assert slices["annexure_p1"].pages == (20, 21)
    assert slices["application_1"].filename == "Application 1.pdf"
    assert slices["application_1"].pages == (30, 31)


def test_application_slots_group_continuations_then_number_by_physical_order() -> None:
    catalog = type_catalog("SLP_CRIMINAL")
    page_parts = {
        **{page: ["Application"] for page in range(219, 222)},
        222: ["Application 1"],
        223: ["Application 1"],
        224: ["Application"],
        225: ["Application"],
        226: ["Application 2"],
        227: ["Application 2"],
        228: ["Application"],
    }
    segments = [
        {"category": "Application", "pages": [219, 220, 221]},
        {"category": "Application", "pages": [222, 223, 224, 225]},
        {"category": "Application", "pages": [226, 227, 228]},
    ]

    slices = {
        item.slot_id: item
        for item in slice_bundle_pdf(
            _blank_pdf(228),
            catalog,
            page_parts,
            split_segments=segments,
        )
    }

    assert slices["application_1"].pages == (219, 220, 221)
    assert slices["application_2"].pages == (222, 223, 224, 225)
    assert slices["application_3"].pages == (226, 227, 228)


def test_heading_split_annexures_each_get_their_own_slot_pdf() -> None:
    catalog = type_catalog("SLP_CIVIL")
    page_parts = {
        1: ["Cover Page"],
        2: ["Annexures"],
        3: ["Annexures"],
        4: ["Annexures"],
        5: ["Application"],
        6: ["Application"],
    }
    texts = {
        2: "ANNEXURE P-1\nImpugned order",
        3: "ANNEXURE P-2\nTrial court judgment",
        4: "ANNEXURE P-3\nEvidence",
        5: "IN THE SUPREME COURT OF INDIA\nAPPLICATION\nCONDONATION",
        6: "IN THE SUPREME COURT OF INDIA\nAPPLICATION\nEXEMPTION",
    }
    exploded = explode_repeating_split_parts(page_parts, texts)
    slices = {
        item.slot_id: item
        for item in slice_bundle_pdf(_blank_pdf(6), catalog, exploded)
    }
    assert slices["annexure_p1"].pages == (2,)
    assert slices["annexure_p2"].pages == (3,)
    assert slices["annexure_p3"].pages == (4,)
    assert slices["application_1"].pages == (5,)
    assert slices["application_2"].pages == (6,)
    assert "annexures" not in slices
    assert "applications" not in slices


def test_validate_parts_accepts_dynamic_annexure_and_application_slots() -> None:
    extra = [
        {"slot_id": "annexure_p7", "file_id": "file-p7"},
        {"slot_id": "annexure_p100", "file_id": "file-p100"},
        {"slot_id": "application_7", "file_id": "file-app7"},
    ]
    _, parts = validate_parts(
        "SLP_CIVIL",
        _required_parts("SLP_CIVIL", extra=extra),
    )
    present = {item.slot_id: item for item in parts}
    assert present["annexure_p7"].document_parts == ("Annexure P-7",)
    assert present["annexure_p100"].document_parts == ("Annexure P-100",)
    assert present["application_7"].document_parts == ("Application 7",)


def test_page_parts_from_split_keeps_llamaspilt_category_names() -> None:
    from types import SimpleNamespace

    job = SimpleNamespace(
        result=SimpleNamespace(
            segments=[
                SimpleNamespace(category="Annexure P-1", pages=[20, 21]),
                SimpleNamespace(category="Annexure P-3", pages=[24]),
                SimpleNamespace(category="Application 2", pages=[30]),
            ]
        )
    )
    mapping = page_parts_from_split(job)
    assert mapping[20] == ["Annexure P-1"]
    assert mapping[21] == ["Annexure P-1"]
    assert mapping[24] == ["Annexure P-3"]
    assert mapping[30] == ["Application 2"]
    assert "Annexure P-2" not in {name for names in mapping.values() for name in names}


def test_merged_annexures_split_on_p_n_headings_through_last_number() -> None:
    page_parts = {page: ["Annexures"] for page in range(1, 8)}
    texts = {page: f"ANNEXURE P-{page}\nExhibit body" for page in range(1, 8)}
    exploded = explode_repeating_split_parts(page_parts, texts)
    for page in range(1, 8):
        assert exploded[page] == [f"Annexure P-{page}"]
    catalog = type_catalog("SLP_CIVIL")
    pages = map_slot_pages(catalog, exploded)
    assert pages["annexure_p1"] == [1]
    assert pages["annexure_p7"] == [7]
    assert "annexure_p100" not in pages


def test_consecutive_annexure_headings_keep_body_pages_with_earlier_mark() -> None:
    page_parts = {page: ["Annexures"] for page in range(20, 26)}
    page_parts[26] = ["Annexures"]
    page_parts[30] = ["Annexures"]
    texts = {
        20: "ANNEXURE P-1\nFIR",
        26: "ANNEXURE P-2\nTrial court judgment",
        27: "continuation without heading",
        28: "scan body",
        29: "scan body",
        30: "ANNEXURE P-3\nEvidence",
    }
    exploded = explode_repeating_split_parts(page_parts, texts)
    assert [exploded[page] for page in range(20, 26)] == [["Annexure P-1"]] * 6
    assert exploded[26] == ["Annexure P-2"]
    assert exploded[27] == ["Annexure P-2"]
    assert exploded[28] == ["Annexure P-2"]
    assert exploded[29] == ["Annexure P-2"]
    assert exploded[30] == ["Annexure P-3"]
    catalog = type_catalog("SLP_CIVIL")
    pages = map_slot_pages(catalog, exploded)
    assert pages["annexure_p1"] == list(range(20, 26))
    assert pages["annexure_p2"] == [26, 27, 28, 29]
    assert pages["annexure_p3"] == [30]
    payload: dict = {}
    overlay_split_documents(payload, exploded)
    spans = {item["name"]: item for item in payload["documents"]}
    assert spans["Annexure P-2"] == {
        "name": "Annexure P-2",
        "start_page": 26,
        "end_page": 29,
    }
    assert spans["Annexure P-3"]["start_page"] == 30
    slices = {
        item.slot_id: item
        for item in slice_bundle_pdf(_blank_pdf(30), catalog, exploded)
    }
    assert slices["annexure_p2"].pages == (26, 27, 28, 29)
    assert slices["annexure_p2"].page_span == ({"start": 26, "end": 29},)
    assert slices["annexure_p3"].pages == (30,)
    assert 27 not in slices["undefined"].pages
    assert 28 not in slices["undefined"].pages
    assert 29 not in slices["undefined"].pages


def test_skipped_annexure_heading_fills_gap_as_missing_p_n() -> None:
    page_parts = {page: ["Annexures"] for page in range(20, 26)}
    page_parts[26] = ["Annexures"]
    page_parts.update({page: ["Annexures"] for page in range(30, 41)})
    texts = {
        20: "ANNEXURE P-1\nFIR",
        26: "ANNEXURE P-2\nTrial court judgment",
        30: "ANNEXURE P-4\nHigh Court order",
    }
    exploded = explode_repeating_split_parts(page_parts, texts)
    assert exploded[26] == ["Annexure P-2"]
    assert exploded[27] == ["Annexure P-3"]
    assert exploded[28] == ["Annexure P-3"]
    assert exploded[29] == ["Annexure P-3"]
    assert exploded[30] == ["Annexure P-4"]
    assert exploded[40] == ["Annexure P-4"]
    catalog = type_catalog("SLP_CIVIL")
    pages = map_slot_pages(catalog, exploded)
    assert pages["annexure_p2"] == [26]
    assert pages["annexure_p3"] == [27, 28, 29]
    assert pages["annexure_p4"] == list(range(30, 41))
    payload: dict = {}
    overlay_split_documents(payload, exploded)
    spans = {item["name"]: item for item in payload["documents"]}
    assert spans["Annexure P-3"] == {
        "name": "Annexure P-3",
        "start_page": 27,
        "end_page": 29,
    }
    slices = {
        item.slot_id: item
        for item in slice_bundle_pdf(_blank_pdf(40), catalog, exploded)
    }
    assert slices["annexure_p2"].pages == (26,)
    assert slices["annexure_p3"].pages == (27, 28, 29)
    assert slices["annexure_p3"].page_span == ({"start": 27, "end": 29},)
    assert slices["annexure_p4"].pages == tuple(range(30, 41))
    assert 27 not in slices["undefined"].pages
    assert 28 not in slices["undefined"].pages
    assert 29 not in slices["undefined"].pages


def test_annexure_gap_fill_does_not_steal_other_document_parts() -> None:
    page_parts = {
        26: ["Annexures"],
        28: ["Cover Page"],
        30: ["Annexures"],
        31: ["Annexures"],
    }
    texts = {
        26: "ANNEXURE P-2\nJudgment",
        30: "ANNEXURE P-4\nOrder",
    }
    exploded = explode_repeating_split_parts(page_parts, texts)
    assert exploded[26] == ["Annexure P-2"]
    assert exploded[27] == ["Annexure P-3"]
    assert exploded[28] == ["Cover Page"]
    assert 29 not in exploded
    assert exploded[30] == ["Annexure P-4"]
    catalog = type_catalog("SLP_CIVIL")
    pages = map_slot_pages(catalog, exploded)
    assert pages["cover_page"] == [28]
    assert pages["annexure_p3"] == [27]


def test_slice_bundle_pdf_keeps_llamaspilt_annexure_numbers() -> None:
    """Printed headings must not invent or renumber Split categories."""
    page_parts = {page: ["Annexure P-1"] for page in range(20, 26)}
    page_parts[26] = ["Annexure P-2"]
    page_parts.update({page: ["Annexure P-4"] for page in range(30, 41)})
    catalog = type_catalog("SLP_CIVIL")
    slices = {
        item.slot_id: item
        for item in slice_bundle_pdf(_blank_pdf(40), catalog, page_parts)
    }
    assert slices["annexure_p1"].pages == tuple(range(20, 26))
    assert slices["annexure_p2"].pages == (26,)
    assert "annexure_p3" not in slices
    assert slices["annexure_p4"].pages == tuple(range(30, 41))


def test_application_headings_number_consecutively() -> None:
    page_parts = {
        1: ["Application"],
        2: ["Application"],
        3: ["Application"],
        4: ["Application"],
    }
    texts = {
        1: "IN THE SUPREME COURT OF INDIA\nAPPLICATION\nMOST RESPECTFULLY SHOWETH",
        2: "2. The applicant repeats the facts.",
        3: "IN THE SUPREME COURT OF INDIA\nAPPLICATION\nFOR EXEMPTION",
        4: "Prayer and AOR details.",
    }
    exploded = explode_repeating_split_parts(page_parts, texts)
    assert exploded[1] == ["Application 1"]
    assert exploded[2] == ["Application 1"]
    assert exploded[3] == ["Application 2"]
    assert exploded[4] == ["Application 2"]


def test_printed_annexure_heading_overrides_llamasplit_segment_order() -> None:
    page_parts = {page: ["Annexure P-1"] for page in range(26, 30)}
    texts = {
        26: "ANNEXURE P-2\nTrial court judgment",
        27: "continuation without a new heading",
        28: "scan body",
        29: "scan body",
    }
    exploded = explode_repeating_split_parts(page_parts, texts)
    assert exploded[26] == ["Annexure P-2"]
    assert exploded[27] == ["Annexure P-2"]
    assert exploded[28] == ["Annexure P-2"]
    assert exploded[29] == ["Annexure P-2"]
    assert exploded[26] != ["Annexure P-1"]


def test_single_printed_annexure_heading_keeps_that_p_n() -> None:
    page_parts = {page: ["Annexures"] for page in range(20, 26)}
    texts = {20: "ANNEXURE P-1\nFIR", 21: "body", 22: "body"}
    exploded = explode_repeating_split_parts(page_parts, texts)
    for page in range(20, 26):
        assert exploded[page] == ["Annexure P-1"]


def test_printed_p5_heading_is_not_renumbered_as_first_segment() -> None:
    page_parts = {page: ["Annexure P-1"] for page in range(40, 45)}
    texts = {40: "ANNEXURE-P5\nHigh Court order", 41: "order body"}
    exploded = explode_repeating_split_parts(page_parts, texts)
    assert exploded[40] == ["Annexure P-5"]
    assert exploded[41] == ["Annexure P-5"]
    assert "Annexure P-1" not in exploded[40]


def test_annexure_mark_accepts_hyphenated_single_line_headings() -> None:
    assert annexure_mark_in_heading("ANNEXURE-P2") == 2
    assert annexure_mark_in_heading("ANNEXURE-P-2") == 2
    assert annexure_mark_in_heading("ANNEXURE-P4") == 4
    assert annexure_mark_in_heading("ANNEXURE – P2") == 2
    assert annexure_mark_in_heading("ANNEXURE P-2") == 2
    assert annexure_mark_in_heading("P-2\nExhibit body") == 2
    assert annexure_mark_in_heading("ANNEXURE-P/2") == 2
    assert annexure_mark_in_heading("body OCR\nnoise\nANNEXURE-P/3\n63") == 3
    assert annexure_mark_in_heading("ANNEXURE - E-1 ANDHRA BANK notice") == 1
    assert annexure_mark_in_heading("ANNEXURE E-2\nbody") == 2
    from extraction_review.document_parts import annexure_ref_in_heading

    assert annexure_ref_in_heading("ANNEXURE - E-1 ANDHRA BANK notice").label == (
        "Annexure P-1"
    )
    assert (
        annexure_mark_in_heading(
            "LIST OF DATES\n28.11.2011 writ\nANNEXURE-P/4 (Pg 72-95).\nmore"
        )
        is None
    )


def test_complete_split_coverage_recovers_foot_stamped_annexures() -> None:
    """Llama stopping mid-annexure must not leave the rest of the PDF unlabeled."""
    page_parts = {page: ["Main Petition"] for page in range(1, 5)}
    page_parts.update({page: ["Annexure P-1"] for page in range(5, 9)})
    texts = {
        5: "ANNEXURE P-1\nChecklist",
        6: "checklist body",
        7: "checklist body",
        8: "checklist body",
        9: "garbled OCR\nbody\nANNEXURE-P/2\n55",
        10: "petition exhibit body",
        11: "more body",
        12: "stamp foot\nANNEXURE-P/3\n63",
        13: "revision body",
        14: "IN THE SUPREME COURT OF INDIA\nI.A. NO. 1 of 2025\nIN SPECIAL LEAVE PETITION",
        15: "True Translated Copy\nAnnexure-P/2\nexempt from filing translation\nprima facie case",
    }
    completed = complete_split_page_coverage(page_parts, texts, page_count=15)
    assert len(completed) == 15
    assert completed[5] == ["Annexure P-1"]
    assert completed[8] == ["Annexure P-1"]
    assert completed[9] == ["Annexure P-2"]
    assert completed[11] == ["Annexure P-2"]
    assert completed[12] == ["Annexure P-3"]
    assert completed[13] == ["Annexure P-3"]
    assert completed[14] == ["Application 1"]
    assert completed[15] == ["Application 1"]


def test_annexure_banner_retags_application_and_does_not_eat_petition() -> None:
    page_parts = {24: ["Application"]}
    page_parts.update({page: ["Main Petition"] for page in range(25, 36)})
    texts = {
        24: "ANNEXURE-P2\nApplication under Order-7 Rule 11 CPC",
        25: "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION",
        26: "Grounds and prayer",
        35: "Drawn by AOR",
    }
    exploded = explode_repeating_split_parts(page_parts, texts)
    assert exploded[24] == ["Annexure P-2"]
    assert exploded[25] == ["Main Petition"]
    assert exploded[26] == ["Main Petition"]
    assert exploded[35] == ["Main Petition"]


def test_annexure_banner_retags_main_petition_high_court_copy() -> None:
    page_parts = {page: ["Main Petition"] for page in range(25, 38)}
    page_parts[40] = ["Affidavit"]
    texts = {
        25: "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION",
        35: "Drawn by AOR",
        36: "ANNEXURE-P4\nIN THE HON'BLE HIGH COURT OF DELHI",
        37: "Revision petition body",
        40: "AFFIDAVIT\nDeponent",
    }
    exploded = explode_repeating_split_parts(page_parts, texts)
    assert exploded[25] == ["Main Petition"]
    assert exploded[35] == ["Main Petition"]
    assert exploded[36] == ["Annexure P-4"]
    assert exploded[37] == ["Annexure P-4"]
    assert exploded[40] == ["Affidavit"]


def test_numbered_annexure_drops_later_disconnected_islands() -> None:
    page_parts = {
        29: ["Annexure P-2"],
        30: ["Annexure P-2"],
        100: ["Annexure P-2"],
        101: ["Annexure P-2"],
        102: ["Annexure P-2"],
        104: ["Annexure P-2"],
    }
    collapsed = collapse_repeated_split_pages(page_parts)
    assert collapsed[29] == ["Annexure P-2"]
    assert collapsed[30] == ["Annexure P-2"]
    assert 100 not in collapsed
    assert 102 not in collapsed
    assert 104 not in collapsed
    assert format_page_span([29, 30]) == "pp. 29–30"
    assert format_page_span([29, 30, 100, 101, 102, 104]) == ("pp. 29–30, 100–102, 104")
    assert page_ranges([29, 30, 100, 101, 102, 104]) == [
        {"start": 29, "end": 30},
        {"start": 100, "end": 102},
        {"start": 104, "end": 104},
    ]
    assert page_ranges([]) == []

    labeled = {page: ["Annexures"] for page in range(20, 31)}
    labeled.update({page: ["Annexures"] for page in (100, 101, 102, 104)})
    texts = {20: "ANNEXURE P-1\nFIR", 29: "ANNEXURE P-2\nExhibit"}
    exploded = explode_repeating_split_parts(labeled, texts)
    assert exploded[29] == ["Annexure P-2"]
    assert exploded[30] == ["Annexure P-2"]
    assert exploded.get(100) != ["Annexure P-2"]
    assert exploded.get(104) != ["Annexure P-2"]


def test_main_petition_keeps_first_run_and_drops_later_island() -> None:
    page_parts = {page: ["Main Petition"] for page in range(25, 37)}
    page_parts[50] = ["Main Petition"]
    collapsed = collapse_repeated_split_pages(page_parts)
    assert collapsed[25] == ["Main Petition"]
    assert collapsed[36] == ["Main Petition"]
    assert 50 not in collapsed
    exploded = explode_repeating_split_parts(page_parts)
    assert 50 not in exploded


def test_main_petition_first_run_wins_over_longer_high_court_island() -> None:
    """SCI Form 28 (short) must beat a later longer HC writ mislabeled Main Petition."""
    page_parts = {page: ["Main Petition"] for page in range(15, 24)}
    page_parts.update({page: ["Main Petition"] for page in range(76, 100)})
    collapsed = collapse_repeated_split_pages(page_parts)
    assert collapsed[15] == ["Main Petition"]
    assert collapsed[23] == ["Main Petition"]
    assert 76 not in collapsed
    assert 99 not in collapsed


def test_remaining_split_descriptions_cover_user_cues() -> None:
    _split_categories.cache_clear()
    cats = dict(_split_categories())
    listing = cats["Listing Proforma"]
    assert "PROFORMA/PERFORMA FOR FIRST LISTING" in listing
    assert "Acts/sections" in listing
    assert "prompt/value fields" in listing
    synopsis = cats["Synopsis"]
    assert "SYNOPSIS" in synopsis
    lod = cats["List of Dates & Events"]
    assert "LIST OF DATES" in lod
    assert "Dates may be full or partial" in lod
    impugned = cats["Impugned Order"]
    assert "decision directly challenged" in impugned
    assert "LIST OF DATES" not in impugned
    petition = cats["Main Petition"]
    assert "Form 28" in petition
    assert "grounds" in petition
    assert "prayers" in petition
    assert "questions of law" in petition
    assert "lower-court pleadings" in petition
    assert "stay with that record" in petition
    assert "contiguous" not in petition
    affidavit = cats["Affidavit"]
    assert "OCR/letter-spaced variant" in affidavit
    assert "deponent" in affidavit
    assert "verification" in affidavit
    annexure = cats["Annexures"]
    assert "observed identifier" in annexure
    assert "without renumbering or imposing a maximum" in annexure
    appendix = cats["Appendix"]
    assert "APPENDIX" in appendix
    application = cats["Application"]
    assert "APPLICATION" in application
    assert "RESPECTFULLY SHOWETH" in application
    assert "Separate adjacent applications must remain separate segments" in application
    filing = cats["Filing Memo"]
    assert "FILING INDEX" in filing or "INDEX OF FILING" in filing
    parties = cats["Memo of Parties"]
    assert "MEMO OF PARTIES" in parties
    assert "VAKALATNAMA" not in parties
    vakalatnama = cats["Vakalatnama"]
    assert "VAKALATNAMA" in vakalatnama
    appearance = cats["Memo of Appearance"]
    assert "MEMO OF APPEARANCE" in appearance
    instructions = json.loads(
        (Path(__file__).resolve().parents[1] / "configs" / "config.json").read_text(
            encoding="utf-8"
        )
    )["split"]["splitting_strategy"]["custom_instructions"]
    assert len(instructions) <= 5000
    assert "Near-blank scanned pages" in instructions
    assert "CONTINUATION AND NESTING" in instructions
    # The model must use the configured category names, not numbered labels.
    assert "do not invent category names" in instructions
    assert "do not infer a missing annexure from a numbering gap" in instructions


def test_slice_uses_one_indexed_split_pages() -> None:
    pdf_bytes = _blank_pdf(3)
    sliced = extract_pdf_pages(pdf_bytes, [1, 3])
    reader = PdfReader(BytesIO(sliced))
    assert len(reader.pages) == 2
    skipped = extract_pdf_pages(pdf_bytes, [9])
    assert skipped == b""


def _unlisted_signature_pdf() -> bytes:
    import pymupdf

    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Cover page")
    signed = doc.new_page()
    signed.insert_text((72, 72), "Record of proceedings")
    stamp = doc.get_new_xref()
    doc.update_object(
        stamp,
        "<< /Type /XObject /Subtype /Form /BBox [0 0 50 40] /Resources << >> >>",
    )
    doc.update_stream(stamp, b"1 1 0 rg 0 0 50 40 re f")
    widget = doc.get_new_xref()
    doc.update_object(
        widget,
        f"<< /Type /Annot /Subtype /Widget /FT /Sig /T (Signature1) /F 4 "
        f"/Rect [50 692 100 732] /P {signed.xref} 0 R /AP << /N {stamp} 0 R >> >>",
    )
    doc.xref_set_key(signed.xref, "Annots", f"[{widget} 0 R]")
    form = doc.get_new_xref()
    doc.update_object(form, "<< /Fields [ ] >>")
    doc.xref_set_key(doc.pdf_catalog(), "AcroForm", f"{form} 0 R")
    return doc.tobytes()


def test_slice_keeps_a_signature_stamp_missing_from_the_form_field_list() -> None:
    import pymupdf

    source_pdf = _unlisted_signature_pdf()
    sliced = extract_pdf_pages(source_pdf, [1, 2])
    with pymupdf.open(stream=sliced, filetype="pdf") as doc:
        assert doc[1].first_widget is not None
    result = validate_page_manifest_output(
        [
            {"source_page": 1, "output_slots": ["cover_page"]},
            {"source_page": 2, "output_slots": ["cover_page"]},
        ],
        [
            SlotSlice(
                slot_id="cover_page",
                label="Cover Page",
                pages=(1, 2),
                page_span=({"start": 1, "end": 2},),
                pdf_bytes=sliced,
                filename="Cover Page.pdf",
                file_hash="",
            )
        ],
        page_count=2,
        source_pdf=source_pdf,
    )
    assert result == {"valid": True, "errors": []}


def test_slice_bundle_pdf_uploads_shape_passes_validate_parts() -> None:
    catalog = type_catalog("SLP_CIVIL")
    pdf_bytes = _blank_pdf(6)
    slices = slice_bundle_pdf(
        pdf_bytes,
        catalog,
        {
            1: ["Advocate's Checklist"],
            2: ["Cover Page"],
            3: ["Record of Proceedings"],
            4: ["AOR's Certificate"],
            5: ["Index"],
            6: ["Office Report on Limitation"],
        },
    )
    by_id = {item.slot_id: item for item in slices}
    assert by_id["cover_page"].filename == "Cover Page.pdf"
    assert by_id["cover_page"].page_span == ({"start": 2, "end": 2},)
    assert by_id["cover_page"].file_hash
    required = _required_parts("SLP_CIVIL")
    payload = []
    for item in required:
        slot_id = item["slot_id"]
        if slot_id in by_id:
            payload.append(
                {
                    "slot_id": slot_id,
                    "file_id": f"file-{slot_id}",
                    "file_hash": by_id[slot_id].file_hash,
                    "filename": by_id[slot_id].filename,
                }
            )
        else:
            payload.append(item)
    _, parts = validate_parts("SLP_CIVIL", payload)
    assert {item.slot_id for item in parts} >= {
        "cover_page",
        "petition",
        "vakalatnama_appearance",
    }


def test_slice_bundle_keeps_aor_declaration_and_certificate_separate() -> None:
    catalog = type_catalog("SLP_CIVIL")
    slices = slice_bundle_pdf(
        _blank_pdf(2),
        catalog,
        {1: ["AOR's Declaration"], 2: ["AOR's Certificate"]},
    )
    by_id = {item.slot_id: item for item in slices}
    assert by_id["aor_s_declaration"].filename == "AOR's Declaration.pdf"
    assert by_id["aor_s_declaration"].page_span == ({"start": 1, "end": 1},)
    assert by_id["aor_s_certificate"].filename == "AOR's Certificate.pdf"
    assert by_id["aor_s_certificate"].page_span == ({"start": 2, "end": 2},)


def test_legacy_aors_declaration_slot_remains_certificate() -> None:
    catalog, parts = validate_parts(
        "SLP_CIVIL",
        [{"slot_id": "aors_declaration", "file_id": "legacy-cert"}],
    )
    assert catalog.filing_type == "SLP_CIVIL"
    assert parts[0].slot_id == "aor_s_certificate"
    assert parts[0].document_parts == ("AOR's Certificate",)


def test_parse_and_ingest_concurrency_read_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PARSE_CONCURRENCY", raising=False)
    monkeypatch.delenv("INGEST_CONCURRENCY", raising=False)
    monkeypatch.delenv("FAST_PARSE_TIER", raising=False)
    monkeypatch.delenv("LLAMA_PARSE_TIER", raising=False)
    monkeypatch.delenv("LLAMA_CLOUD_TIER", raising=False)
    assert parse_concurrency() == 8
    assert ingest_concurrency() == 8
    assert fast_parse_tier() == "cost_effective"
    monkeypatch.setenv("PARSE_CONCURRENCY", "12")
    monkeypatch.setenv("INGEST_CONCURRENCY", "10")
    monkeypatch.setenv("FAST_PARSE_TIER", "fast")
    assert parse_concurrency() == 12
    assert ingest_concurrency() == 10
    assert fast_parse_tier() == "fast"


def test_llama_tiers_are_runtime_environment_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = json.loads(
        (Path(__file__).resolve().parents[1] / "configs/config.json").read_text()
    )
    config = Config.model_validate(data)
    assert config.parse is not None
    assert config.split is not None

    monkeypatch.setenv("LLAMA_CLOUD_TIER", "agentic")
    parse_sent = dump_api_configuration(config.parse)
    extract_sent = dump_api_configuration(config.extract_jubeex)
    split_sent = dump_api_configuration(config.split)
    assert parse_sent["tier"] == "agentic"
    assert extract_sent["tier"] == "agentic"
    assert extract_sent["parse_tier"] == "agentic"
    assert split_sent["parse_tier"] == "agentic"

    monkeypatch.setenv("LLAMA_PARSE_TIER", "fast")
    monkeypatch.setenv("LLAMA_SPLIT_PARSE_TIER", "cost_effective")
    monkeypatch.setenv("LLAMA_EXTRACT_TIER", "turbo")
    monkeypatch.setenv("LLAMA_EXTRACT_PARSE_TIER", "cost_effective")
    parse_sent = dump_api_configuration(config.parse)
    extract_sent = dump_api_configuration(config.extract_jubeex)
    split_sent = dump_api_configuration(config.split)
    assert parse_sent["tier"] == "fast"
    assert extract_sent["tier"] == "turbo"
    assert extract_sent["parse_tier"] == "cost_effective"
    assert split_sent["parse_tier"] == "cost_effective"


def test_pages_needing_family_text_skips_extract_sources() -> None:
    assert _pages_needing_family_text(
        {
            1: ["Cover Page"],
            2: ["Annexures"],
            3: ["Application"],
            4: ["Main Petition"],
            5: ["Annexure P-2"],
        }
    ) == [2, 3, 4, 5]


def test_slot_needs_precise_parse_for_extract_sources() -> None:
    catalog = type_catalog("SLP_CIVIL")
    sources = extract_source_parts(catalog)
    assert slot_needs_precise_parse(
        SplitPartInput(
            slot_id="cover_page",
            file_id="f1",
            document_parts=("Cover Page",),
        ),
        sources,
    )
    assert slot_needs_precise_parse(
        SplitPartInput(
            slot_id="petition",
            file_id="f1",
            document_parts=("Main Petition",),
        ),
        sources,
    )
    assert not slot_needs_precise_parse(
        SplitPartInput(
            slot_id="annexure_p2",
            file_id="f1",
            document_parts=("Annexure P-2",),
        ),
        sources,
    )
    assert slot_needs_precise_parse(
        SplitPartInput(
            slot_id="advocates_checklist",
            file_id="f1",
            document_parts=("Advocate's Checklist",),
        ),
        sources,
    )
    assert not slot_needs_precise_parse(
        SplitPartInput(
            slot_id="undefined", file_id="f1", document_parts=("Undefined",)
        ),
        sources,
    )
    assert slot_needs_precise_parse(
        SplitPartInput(slot_id="aors_declaration", file_id="f1"),
        sources,
    )
    assert slot_needs_precise_parse(
        SplitPartInput(slot_id="aor_s_declaration", file_id="f1"),
        sources,
    )
    assert slot_needs_precise_parse(
        SplitPartInput(slot_id="aor_s_certificate", file_id="f1"),
        sources,
    )


def test_parse_create_kwargs_overrides_tier_for_fast_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from extraction_review.config import ParseConfig

    monkeypatch.delenv("FAST_PARSE_TIER", raising=False)
    monkeypatch.delenv("LLAMA_PARSE_TIER", raising=False)
    monkeypatch.delenv("LLAMA_CLOUD_TIER", raising=False)
    config = ParseConfig.model_validate(
        {"product_type": "parse_v2", "tier": "agentic", "version": "latest"}
    )
    precise = parse_create_kwargs(config, file_id="file-cover", precise=True)
    assert precise["tier"] == "agentic"
    assert precise["file_id"] == "file-cover"
    assert precise["output_options"]["granular_bboxes"] == ["word", "line", "cell"]
    secondary = parse_create_kwargs(config, file_id="file-annexure", precise=False)
    assert secondary["tier"] == "cost_effective"
    assert secondary["version"] == "latest"
    assert secondary["output_options"]["granular_bboxes"] == ["word", "line", "cell"]
    hosted = parse_create_kwargs(
        ParseConfig.model_validate(
            {
                "product_type": "parse_v2",
                "configuration_id": "cfg-1",
                "tier": "agentic",
                "version": "latest",
            }
        ),
        file_id="file-hosted",
        precise=False,
    )
    assert hosted["configuration_id"] == "cfg-1"
    assert hosted["tier"] == "cost_effective"


def test_parse_create_kwargs_cost_optimizer_follows_effective_tier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from extraction_review.config import ParseConfig

    monkeypatch.setenv("LLAMA_PARSE_COST_OPTIMIZER", "yes")
    monkeypatch.setenv("LLAMA_PARSE_TIER", "agentic")
    monkeypatch.setenv("FAST_PARSE_TIER", "cost_effective")
    config = ParseConfig.model_validate(
        {"product_type": "parse_v2", "tier": "cost_effective", "version": "latest"}
    )
    precise = parse_create_kwargs(config, file_id="file-cover", precise=True)
    assert precise["tier"] == "agentic"
    assert precise["processing_options"]["cost_optimizer"] == {"enable": True}
    secondary = parse_create_kwargs(config, file_id="file-annexure", precise=False)
    assert secondary["tier"] == "cost_effective"
    assert "cost_optimizer" not in (secondary.get("processing_options") or {})

    monkeypatch.delenv("FAST_PARSE_TIER", raising=False)
    hosted = parse_create_kwargs(
        ParseConfig.model_validate(
            {
                "product_type": "parse_v2",
                "configuration_id": "cfg-1",
                "tier": "agentic",
                "version": "latest",
            }
        ),
        file_id="file-hosted",
        precise=True,
    )
    assert hosted["tier"] == "agentic"
    assert hosted["processing_options"]["cost_optimizer"] == {"enable": True}


@pytest.mark.asyncio
async def test_ingest_labeled_parts_runs_in_parallel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    in_flight = 0
    peak = 0

    async def _fake_ingest(
        _client,
        url,
        *,
        filename=None,
        external_file_id=None,
        **_kwargs,
    ):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.05)
        in_flight -= 1
        return f"file-{filename}", "a" * 64, filename

    monkeypatch.setattr(
        "extraction_review.process_split_files.ingest_remote_file",
        _fake_ingest,
    )
    parts = [
        SplitPartEvent(
            slot_id=f"slot_{index}",
            file_url=f"https://example.com/{index}.pdf",
            filename=f"{index}.pdf",
        )
        for index in range(4)
    ]
    ingested = await _ingest_labeled_parts(MagicMock(), parts, concurrency=4)
    assert [item.file_id for item in ingested] == [
        "file-0.pdf",
        "file-1.pdf",
        "file-2.pdf",
        "file-3.pdf",
    ]
    assert peak > 1


def test_stitch_in_request_order_not_catalog_order() -> None:
    catalog = type_catalog("SLP_CIVIL")
    parts = [
        SplitPartInput(
            slot_id="petition",
            file_id="file-petition",
            document_parts=("Main Petition",),
        ),
        SplitPartInput(
            slot_id="cover_page",
            file_id="file-cover",
            document_parts=("Cover Page",),
        ),
    ]
    pages_by_slot = {
        "petition": {1: "petition page 1", 2: "petition page 2"},
        "cover_page": {1: "cover page"},
    }
    catalog_markdown, _catalog_parts = stitch_parsed_parts(
        catalog, parts, pages_by_slot
    )
    request_markdown, request_parts = stitch_parsed_parts_in_order(parts, pages_by_slot)
    assert request_markdown[1] == "petition page 1"
    assert request_markdown[2] == "petition page 2"
    assert request_markdown[3] == "cover page"
    assert request_parts[1] == ["Main Petition"]
    assert request_parts[3] == ["Cover Page"]
    cover_first = min(
        page for page, names in _catalog_parts.items() if "Cover Page" in names
    )
    petition_first = min(
        page for page, names in _catalog_parts.items() if "Main Petition" in names
    )
    assert cover_first < petition_first
    assert catalog_markdown[cover_first] == "cover page"


def test_slot_is_extract_source_for_fill_slots_only() -> None:
    catalog = type_catalog("SLP_CIVIL")
    petition = SplitPartInput(
        slot_id="petition",
        file_id="f1",
        document_parts=("Main Petition",),
    )
    annexure = SplitPartInput(
        slot_id="annexure_p1",
        file_id="f2",
        document_parts=("Annexure P-1",),
    )
    affidavit = SplitPartInput(
        slot_id="affidavit",
        file_id="f3",
        document_parts=("Affidavit",),
    )
    assert slot_is_extract_source(petition, catalog) is True
    assert slot_is_extract_source(annexure, catalog) is False
    assert slot_is_extract_source(affidavit, catalog) is True
    assert (
        parse_action_for_slot(petition, catalog=catalog, parse_scope="extract_sources")
        == "parse"
    )
    assert (
        parse_action_for_slot(annexure, catalog=catalog, parse_scope="extract_sources")
        == "skip"
    )
    assert (
        parse_action_for_slot(affidavit, catalog=catalog, parse_scope="extract_sources")
        == "parse"
    )
    assert (
        parse_action_for_slot(
            petition,
            catalog=catalog,
            parse_scope="unparsed",
            reuse_slots={"petition"},
        )
        == "reuse"
    )
    assert (
        parse_action_for_slot(
            annexure,
            catalog=catalog,
            parse_scope="unparsed",
            reuse_slots={"petition"},
        )
        == "parse"
    )
    assert (
        parse_action_for_slot(
            petition,
            catalog=catalog,
            parse_scope="all",
            reuse_slots={"petition"},
        )
        == "reuse"
    )
    assert (
        parse_action_for_slot(
            petition,
            catalog=catalog,
            parse_scope="extract_sources",
            reuse_slots={"petition"},
        )
        == "reuse"
    )


def test_parse_artifact_round_trip_merges_new_slots() -> None:
    dumped = dump_parse_artifact(
        parsed_slots=["petition", "cover_page"],
        document_order=["petition", "cover_page"],
        pages_by_slot={
            "petition": {1: "p1"},
            "cover_page": {1: "c1"},
        },
        parse_job_ids={"petition": "job-p", "cover_page": "job-c"},
        layouts_by_slot={"cover_page": {1: {"words": [{"t": "IN"}]}}},
    )
    parsed, order, pages, jobs, layouts, structures = load_parse_artifact(dumped)
    assert parsed == ["petition", "cover_page"]
    assert order == ["petition", "cover_page"]
    assert pages["petition"][1] == "p1"
    assert jobs["cover_page"] == "job-c"
    assert layouts["cover_page"][1]["words"][0]["t"] == "IN"
    assert structures["cover_page"] == {}
    merged = dump_parse_artifact(
        parsed_slots=["petition", "cover_page", "index"],
        document_order=["petition", "index", "cover_page"],
        pages_by_slot={
            **pages,
            "index": {1: "index page"},
        },
        parse_job_ids={**jobs, "index": "job-i"},
        layouts_by_slot=layouts,
    )
    _parsed, new_order, merged_pages, _jobs, _layouts, _structures = (
        load_parse_artifact(merged)
    )
    assert new_order == ["petition", "index", "cover_page"]
    assert merged_pages["index"][1] == "index page"
    markdown, parts = stitch_parsed_parts_in_order(
        [
            SplitPartInput(
                slot_id="petition", file_id="a", document_parts=("Main Petition",)
            ),
            SplitPartInput(slot_id="index", file_id="b", document_parts=("Index",)),
            SplitPartInput(
                slot_id="cover_page", file_id="c", document_parts=("Cover Page",)
            ),
        ],
        merged_pages,
    )
    assert markdown[1] == "p1"
    assert markdown[2] == "index page"
    assert markdown[3] == "c1"
    assert parts[2] == ["Index"]


def test_extract_source_stitch_omits_unparsed_slots() -> None:
    parts = [
        SplitPartInput(
            slot_id="petition",
            file_id="a",
            document_parts=("Main Petition",),
            filename="petition.pdf",
        ),
        SplitPartInput(
            slot_id="annexure_p1",
            file_id="b",
            document_parts=("Annexure P-1",),
            filename="annexure_p1.pdf",
        ),
        SplitPartInput(
            slot_id="cover_page",
            file_id="c",
            document_parts=("Cover Page",),
            filename="cover_page.pdf",
        ),
    ]
    pages_by_slot = {
        "petition": {1: "p1", 2: "p2"},
        "cover_page": {1: "c1"},
    }
    markdown, labels = stitch_parsed_parts_in_order(
        parts, pages_by_slot, omit_empty=True
    )
    assert list(markdown) == [1, 2, 3]
    assert markdown[1] == "p1"
    assert markdown[3] == "c1"
    assert labels[3] == ["Cover Page"]
    assert all("Annexure" not in names for names in labels.values())


def test_custody_certificate_maps_to_its_own_dynamic_slot() -> None:
    catalog = type_catalog("WRIT_PETITION_CRIMINAL")

    pages = map_slot_pages(catalog, {118: ["Custody Certificate"]})

    assert pages == {"custody_certificate": [118]}


def test_slice_bundle_pdf_chronological_and_duplicate_split() -> None:
    catalog = type_catalog("SLP_CIVIL")
    # Simulate bundle with 677 pages as in user request:
    # Advocate's Checklist: 1-2, Cover Page: 3, Unassigned: 4,
    # Index: 5-11, 202, 677, Office Report: 12-13, Listing Proforma: 14-16,
    # Synopsis: 17-20, List of Dates & Events: 21-28
    page_parts = {
        1: ["Advocate's Checklist"],
        2: ["Advocate's Checklist"],
        3: ["Cover Page"],
        # Page 4 left unassigned -> Undefined
        5: ["Index"],
        6: ["Index"],
        7: ["Index"],
        8: ["Index"],
        9: ["Index"],
        10: ["Index"],
        11: ["Index"],
        12: ["Office Report on Limitation"],
        13: ["Office Report on Limitation"],
        14: ["Listing Proforma"],
        15: ["Listing Proforma"],
        16: ["Listing Proforma"],
        17: ["Synopsis"],
        18: ["Synopsis"],
        19: ["Synopsis"],
        20: ["Synopsis"],
        21: ["List of Dates & Events"],
        22: ["List of Dates & Events"],
        23: ["List of Dates & Events"],
        24: ["List of Dates & Events"],
        25: ["List of Dates & Events"],
        26: ["List of Dates & Events"],
        27: ["List of Dates & Events"],
        28: ["List of Dates & Events"],
        202: ["Index"],
        677: ["Index"],
    }
    pdf_bytes = _blank_pdf(677)
    slices = slice_bundle_pdf(pdf_bytes, catalog, page_parts)

    # 1. Slices must be strictly chronological by start_page
    start_pages = [s.start_page for s in slices]
    assert start_pages == sorted(start_pages)

    # 2. Check each slice in order
    labels = [s.label for s in slices]
    assert labels == [
        "Advocate's Checklist",
        "Cover Page",
        "Undefined",
        "Index",
        "Office Report on Limitation",
        "Listing Proforma",
        "Synopsis & List of Dates & Events",
        "Undefined",
        "Index",
        "Undefined",
        "Index",
    ]

    # 3. Advocate's Checklist (1-2) -> single span, duplicate=False
    s_advocate = slices[0]
    assert s_advocate.slot_id == "advocates_checklist"
    assert s_advocate.pages == (1, 2)
    assert s_advocate.start_page == 1
    assert s_advocate.end_page == 2
    assert s_advocate.duplicate is False

    # 4. Cover Page (3) -> single span, duplicate=False
    s_cover = slices[1]
    assert s_cover.slot_id == "cover_page"
    assert s_cover.pages == (3,)
    assert s_cover.start_page == 3
    assert s_cover.end_page == 3
    assert s_cover.duplicate is False

    # 5. Undefined spans (4, 29-201, 203-676) -> each duplicate=False
    undef_slices = [s for s in slices if s.label == "Undefined"]
    assert len(undef_slices) == 3
    assert [s.start_page for s in undef_slices] == [4, 29, 203]
    assert [s.end_page for s in undef_slices] == [4, 201, 676]
    assert all(s.duplicate is False for s in undef_slices)

    # 6. Index occurrences: 3 separate objects, all duplicate=True
    index_slices = [s for s in slices if s.label == "Index"]
    assert len(index_slices) == 3
    assert [s.slot_id for s in index_slices] == ["index_1", "index_2", "index_3"]
    assert [s.pages for s in index_slices] == [
        (5, 6, 7, 8, 9, 10, 11),
        (202,),
        (677,),
    ]
    assert [s.start_page for s in index_slices] == [5, 202, 677]
    assert [s.end_page for s in index_slices] == [11, 202, 677]
    assert all(s.duplicate is True for s in index_slices)

    # 7. Slices that appear only once must have duplicate=False
    non_index_slices = [s for s in slices if s.label not in ("Index", "Undefined")]
    assert all(s.duplicate is False for s in non_index_slices)


def test_slice_bundle_pdf_numbered_annexures_no_duplicates() -> None:
    catalog = type_catalog("SLP_CIVIL")
    page_parts = {
        1: ["Main Petition"],
        2: ["Main Petition"],
        3: ["Annexure P-1"],
        4: ["Annexure P-1"],
        5: ["Annexure P-2"],
        6: ["Annexure P-2"],
    }
    pdf_bytes = _blank_pdf(6)
    slices = slice_bundle_pdf(pdf_bytes, catalog, page_parts)

    assert len(slices) == 3
    assert [s.slot_id for s in slices] == ["petition", "annexure_p1", "annexure_p2"]
    assert [s.label for s in slices] == [
        "Main Petition",
        "Annexure P-1",
        "Annexure P-2",
    ]
    assert all(s.duplicate is False for s in slices)
    assert [s.start_page for s in slices] == [1, 3, 5]
    assert [s.end_page for s in slices] == [2, 4, 6]


def test_compiled_book_spans_become_each_documents_pages() -> None:
    from extraction_review.layout_index import stitch_slot_layouts

    book = {
        "pages": {
            30: "PRAYER",
            31: "Drawn on: 10.10.2025\nFiled on: 12.12.2025",
            33: "AFFIDAVIT",
            34: (
                "Verified at Chhattisgarh on this day of July, 2025.\n"
                "[seal: S.K. Tiwari Notary]"
            ),
        },
        "layout": {
            31: {"words": [{"t": "Drawn"}, {"t": "on:"}]},
            34: {"words": [{"t": "Verified"}]},
        },
        "structured": {},
        "parse_job_id": "job-book",
    }
    pages, layouts, _structured, _jobs, slots = compiled_parse_reuse(
        book,
        [
            ("petition", [{"start": 30, "end": 31}]),
            ("affidavit", [{"start": 33, "end": 34}]),
            ("index", None),
        ],
        edited=False,
        reusable_slots=set(),
    )
    parts = [
        SplitPartInput(
            slot_id="petition",
            file_id="petition-file",
            document_parts=("Main Petition",),
        ),
        SplitPartInput(
            slot_id="affidavit",
            file_id="affidavit-file",
            document_parts=("Affidavit",),
        ),
    ]

    markdown, _page_parts = stitch_parsed_parts_in_order(parts, pages)
    layout = stitch_slot_layouts(
        type_catalog("SLP_CIVIL"),
        parts,
        pages,
        layouts,
        part_order=parts,
    )

    assert slots == ["petition", "affidavit"]
    assert list(markdown.values()) == [
        "PRAYER",
        "Drawn on: 10.10.2025\nFiled on: 12.12.2025",
        "AFFIDAVIT",
        "Verified at Chhattisgarh on this day of July, 2025.\n"
        "[seal: S.K. Tiwari Notary]",
    ]
    assert layout[2]["words"][0]["t"] == "Drawn"
    assert layout[2]["local_page"] == 2
    assert layout[4]["words"][0]["t"] == "Verified"
    assert layout[4]["document_part"] == "Affidavit"
    assert all(page.get("words") is not None for page in layout.values())
    assert len(layout) == 4


def test_blank_or_stub_pages_are_not_reusable() -> None:
    assert pages_have_reusable_text(None) is False
    assert pages_have_reusable_text({1: "  "}) is False
    assert pages_have_reusable_text({1: "(No parse text for petition.pdf)"}) is False
    assert pages_have_reusable_text({1: "Drawn on: 10.10.2025"}) is True


def test_index_without_saved_pages_parses_instead_of_skipping() -> None:
    catalog = type_catalog("SLP_CIVIL")
    petition = SplitPartInput(
        slot_id="petition",
        file_id="petition-file",
        document_parts=("Main Petition",),
    )
    assert (
        parse_action_for_slot(
            petition,
            catalog=catalog,
            parse_scope="reuse_only",
            reuse_slots=set(),
        )
        == "parse"
    )
    assert (
        parse_action_for_slot(
            petition,
            catalog=catalog,
            parse_scope="reuse_only",
            reuse_slots={"petition"},
        )
        == "reuse"
    )


@pytest.mark.asyncio
async def test_reuse_only_keeps_compiled_text_and_parses_a_blank_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from extraction_review.process_split_files import (
        SplitFilesEvent,
        SplitPartEvent,
        _parse_labeled_files,
        _reuse_parse_maps,
    )

    actions: list[str] = []

    async def fake_parse(_client: object, **kwargs: object) -> tuple:
        part = kwargs["part"]
        action = str(kwargs["action"])
        actions.append(action)
        if action == "reuse":
            return (
                part.slot_id,
                dict(kwargs["reuse_pages"]),
                {},
                "job-book",
                dict(kwargs["reuse_layout"] or {}),
                None,
            )
        return (
            part.slot_id,
            {1: "Drawn on: 10.10.2025", 2: "Filed on: 12.12.2025"},
            {},
            "job-parsed",
            {2: {"words": [{"t": "Filed"}]}},
            None,
        )

    event = SplitFilesEvent(
        filing_type="SLP_CIVIL",
        parse_scope="reuse_only",
        parts=[SplitPartEvent(slot_id="petition"), SplitPartEvent(slot_id="affidavit")],
        reuse_pages_by_slot={
            "petition": {
                "1": "PRAYER",
                "2": "Drawn on: 10.10.2025\nFiled on: 12.12.2025",
            },
            "affidavit": {"1": "(No parse text for affidavit.pdf)"},
        },
        reuse_layouts_by_slot={"petition": {"2": {"words": [{"t": "Drawn"}]}}},
        reuse_parse_job_ids={"petition": "job-book"},
    )
    pages, layouts, _structured, jobs = _reuse_parse_maps(event, parts=[])
    assert pages["petition"][2].startswith("Drawn on: 10.10.2025")
    assert layouts["petition"][2]["words"][0]["t"] == "Drawn"
    assert jobs["petition"] == "job-book"

    monkeypatch.setattr(
        "extraction_review.process_split_files._parse_one_file",
        fake_parse,
    )
    parsed, _structured_pages, parse_jobs, parsed_layouts, _usage = (
        await _parse_labeled_files(
            None,  # type: ignore[arg-type]
            parse_config=None,  # type: ignore[arg-type]
            parts=[
                SplitPartInput(
                    slot_id="petition",
                    file_id="petition-file",
                    document_parts=("Main Petition",),
                ),
                SplitPartInput(
                    slot_id="affidavit",
                    file_id="affidavit-file",
                    document_parts=("Affidavit",),
                ),
            ],
            source_parts=set(),
            ctx=SimpleNamespace(write_event_to_stream=lambda _event: None),  # type: ignore[arg-type]
            catalog=type_catalog("SLP_CIVIL"),
            parse_scope="reuse_only",
            reuse_slots={"petition", "affidavit"},
            reuse_pages=pages,
            reuse_layouts=layouts,
            reuse_job_ids=jobs,
        )
    )

    assert actions == ["reuse", "parse"]
    assert "Drawn on: 10.10.2025" in parsed["petition"][2]
    assert parsed["affidavit"][1] == "Drawn on: 10.10.2025"
    assert parse_jobs["affidavit"] == "job-parsed"
    assert parsed_layouts["petition"][2]["words"][0]["t"] == "Drawn"
