"""Petition-type filtering: Global/General + family + civil/criminal side."""

from __future__ import annotations

import json
import re
import statistics
from datetime import datetime
from zoneinfo import ZoneInfo

import jsonschema

import extraction_review.scrutiny.rules as rules_mod
from extraction_review.document_parts import (
    application_subtype_id,
    canonical_document_part_id,
    distinctive_trigger_phrases,
    evidence_seeking_queries_for_defect,
    evidence_seeking_query_for_defect,
    pinecone_queries_for_defect,
    retrieval_plan_for_defect,
    where_to_look_guidance,
)
from extraction_review.scrutiny.prompts import (
    _filing_phrase,
    build_defect_prompt,
    build_system_prompt,
    fallback_reasoning,
    finding_title,
    parse_scrutiny_date,
    scrutiny_run_clock,
)
from extraction_review.scrutiny.rules import (
    Catalogue,
    Defect,
    _applies_to_filing,
    catalogue_schema_path,
    categories_for_filing_type,
    defects_for_filing_type,
    normalize_filing_type,
    normalize_special_category,
    rewrite_location_source,
    special_categories_for_catalog,
)
from extraction_review.scrutiny.schema import (
    Coverage,
    DefectResponse,
    build_finding,
    failed_finding,
    official_source_locations,
)
from extraction_review.scrutiny_workflow import (
    _complete_batch_adjudication_prompt,
    _defects_for_special_categories,
    _special_categories_for_filing,
)


def _defect(
    check_id: str,
    main_category: str,
    special_category: str | None = None,
    notes: str | None = None,
) -> Defect:
    return Defect(
        check_id=check_id,
        main_category=main_category,
        special_category=special_category,
        defect="The petition is missing a required form or endorsement.",
        requirement="The required form or endorsement must be filed.",
        where_to_look=["Check the Cover Page"],
        how_to_cure=["File the missing form"],
        location_source="SCI Handbook",
        notes=notes,
    )


def test_normalize_slp_aliases() -> None:
    assert normalize_filing_type("SLP_CIVIL") == "slp_civil"
    assert normalize_filing_type("SLP (Civil)") == "slp_civil"
    assert normalize_filing_type("SLP(Civil)") == "slp_civil"
    assert normalize_filing_type("Special Leave Petition (Civil)") == "slp_civil"
    assert normalize_filing_type("SLP_CRIMINAL") == "slp_criminal"
    assert normalize_filing_type("SLP (Criminal)") == "slp_criminal"
    assert normalize_filing_type("SLP") == "slp"
    assert normalize_filing_type("General/Global") == "global"
    assert normalize_filing_type("Global/General") == "global"


def test_defect_prompt_includes_relevant_stored_visual_observations() -> None:
    defect = _defect("D-57", "General/Global").model_copy(
        update={
            "inspect_parts": ["Main Petition", "Vakalatnama"],
            "where_to_look": ["Check the Vakalatnama execution date."],
        }
    )
    prompt = build_defect_prompt(
        defect,
        record={},
        chunks=[],
        visual_index={
            "marks": [
                {
                    "page": 88,
                    "local_page": 1,
                    "document_type": "Vakalatnama",
                    "marking_type": "handwritten_field_value",
                    "signature_role": "not_applicable",
                    "associated_label": "Dated this day of",
                    "visible_text": "9 June 2024",
                },
                {
                    "page": 31,
                    "document_type": "Annexure P-1",
                    "marking_type": "image",
                },
            ]
        },
    )

    assert "## Stored visual observations" in prompt
    assert "Vakalatnama, page 1" in prompt
    assert "visible text: 9 June 2024" in prompt
    assert "Annexure P-1" not in prompt


def test_scrutiny_date_is_the_live_indian_date(monkeypatch) -> None:
    frozen = datetime(2026, 11, 25, 18, 5, 12, tzinfo=ZoneInfo("Asia/Kolkata"))

    class _FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            if tz is None:
                return frozen.replace(tzinfo=None)
            return frozen.astimezone(tz)

    monkeypatch.setattr(
        "extraction_review.scrutiny.prompts.datetime",
        _FrozenDateTime,
    )

    dated = _defect("D-341", "Civil Appeal").model_copy(
        update={
            "requirement": (
                "Limitation is calculated up to the Scrutiny Date, the date "
                "on which scrutiny is actually run."
            ),
        }
    )
    prompt = build_defect_prompt(dated, record={}, chunks=[])

    assert prompt.index("## Scrutiny Date (25 November 2026) for this run") < prompt.index(
        "## Standard"
    )
    assert "Scrutiny Date: 25 November 2026" in prompt
    assert "up to the Scrutiny Date (25 November 2026)" in prompt
    assert "Fetched at" not in prompt
    assert "18:05" not in prompt

    looked_up = _defect("D-342", "Review Petition").model_copy(
        update={
            "where_to_look": [
                "The Scrutiny Date (the actual date on which scrutiny is run)."
            ],
        }
    )
    noted = _defect("D-361", "Civil Appeal").model_copy(
        update={"ai_note": "Fetch the current scrutiny date afresh for this run."}
    )
    shouted = _defect("D-362", "Civil Appeal").model_copy(
        update={"requirement": "Count delay up to the SCRUTINY DATE."}
    )
    for defect in (looked_up, noted, shouted):
        text = build_defect_prompt(defect, record={}, chunks=[])
        assert "Fetched at" not in text
    assert "Scrutiny Date (25 November 2026)" in build_defect_prompt(
        looked_up, record={}, chunks=[]
    )
    assert "scrutiny date (25 November 2026)" in build_defect_prompt(
        noted, record={}, chunks=[]
    )
    assert "SCRUTINY DATE (25 November 2026)" in build_defect_prompt(
        shouted, record={}, chunks=[]
    )

    plain = _defect("D-57", "General/Global")
    assert "## Scrutiny Date for this run" not in build_defect_prompt(
        plain, record={}, chunks=[]
    )

    reconciled = _complete_batch_adjudication_prompt(dated, [])
    assert "Scrutiny Date: 25 November 2026" in reconciled
    assert "Scrutiny Date (25 November 2026)" in reconciled
    assert "Fetched at" not in reconciled
    assert "## Scrutiny Date for this run" not in _complete_batch_adjudication_prompt(
        plain, []
    )


def test_scrutiny_run_keeps_the_start_date_past_midnight(monkeypatch) -> None:
    later = datetime(2026, 11, 26, 0, 1, tzinfo=ZoneInfo("Asia/Kolkata"))

    class _FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            if tz is None:
                return later.replace(tzinfo=None)
            return later.astimezone(tz)

    monkeypatch.setattr(
        "extraction_review.scrutiny.prompts.datetime",
        _FrozenDateTime,
    )
    dated = _defect("D-341", "Civil Appeal").model_copy(
        update={
            "requirement": (
                "Limitation is calculated up to the Scrutiny Date, the date "
                "on which scrutiny is actually run."
            ),
        }
    )
    noted = _defect("D-361", "Civil Appeal").model_copy(
        update={"ai_note": "Fetch the current Scrutiny Date afresh for this run."}
    )

    with scrutiny_run_clock(parse_scrutiny_date("2026-11-25")):
        first = build_defect_prompt(dated, record={}, chunks=[])
        second = build_defect_prompt(noted, record={}, chunks=[])
        reconciled = _complete_batch_adjudication_prompt(dated, [])

    for text in (first, second, reconciled):
        assert "Scrutiny Date (25 November 2026)" in text
        assert "26 November 2026" not in text
        assert "Fetched at" not in text
        assert "00:01" not in text


def test_unverified_catalogue_note_does_not_gate_operational_outcome() -> None:
    catalogue = rules_mod._load_file_catalogue()
    defect = catalogue.defect("D-57").model_copy(
        update={
            "ai_note": (
                "LEGAL-SOURCE GATE: This obligation is marked unverified. "
                "Until verified, return Need Review.\n\n"
                "DOCUMENTS AND PORTIONS TO INSPECT: Inspect the Vakalatnama date.\n\n"
                "DEFECT FOUND: A blank execution date is a defect. Apply this outcome "
                "only after the Legal-source gate has been satisfied; otherwise "
                "return Need Review."
            )
        }
    )

    prompt = build_defect_prompt(defect, record={}, chunks=[], catalogue=catalogue)

    assert "legal-source gate" not in prompt.casefold()
    assert "otherwise return Need Review" not in prompt
    assert "blank, missing, or visibly illegible" in prompt


def test_duplicate_global_date_checks_are_suppressed(monkeypatch) -> None:
    rows = [
        _defect("D-55", "General/Global"),
        _defect("D-84", "General/Global"),
        _defect("D-57", "General/Global"),
        _defect("D-85", "General/Global"),
    ]
    monkeypatch.setattr(
        "extraction_review.scrutiny_workflow.defects_for_filing_type",
        lambda *_args, **_kwargs: rows,
    )

    selected = _defects_for_special_categories(
        "SLP_CIVIL", special_categories=[], court=None
    )

    assert [row.check_id for row in selected] == ["D-55", "D-57"]


def test_trigger_words_are_used_for_retrieval_but_not_sent_to_model() -> None:
    defect = _defect("D-TEST", "General/Global").model_copy(
        update={
            "trigger_words": "PRIVATE RETRIEVAL CUE",
            "inspect_parts": ["Main Petition"],
        }
    )

    prompt = build_defect_prompt(defect, record={}, chunks=[])
    retrieval_queries = pinecone_queries_for_defect(defect)

    assert "PRIVATE RETRIEVAL CUE" not in prompt
    assert "Recognition cues" not in prompt
    assert any("PRIVATE RETRIEVAL CUE" in query for query in retrieval_queries)


def test_evidence_query_seeks_filing_values_not_negative_defect_wording() -> None:
    defect = _defect("D-PARTIES", "General/Global").model_copy(
        update={
            "defect": "The petition does not contain complete respondent particulars.",
            "requirement": "Every respondent must have complete particulars.",
            "where_to_look": [
                "1. Check the Memo of Parties for respondent names and addresses."
            ],
            "inspect_parts": ["Main Petition", "Memo of Parties"],
        }
    )

    query = evidence_seeking_query_for_defect(defect)

    assert query.startswith("Document part: Main Petition")
    assert "names, descriptions" in query
    assert defect.requirement in query
    assert defect.defect not in query
    assert pinecone_queries_for_defect(defect)[0] == query


def test_all_parties_produces_separate_petitioner_and_respondent_queries() -> None:
    defect = _defect("D-ALL-PARTIES", "General/Global").model_copy(
        update={
            "defect": "Party particulars are incomplete.",
            "requirement": "Complete particulars must be supplied for all parties.",
            "where_to_look": ["Check the Memo of Parties."],
            "inspect_parts": ["Main Petition", "Memo of Parties"],
        }
    )

    queries = evidence_seeking_queries_for_defect(defect)

    assert len(queries) == 2
    assert queries[0].startswith("Document part: Main Petition")
    assert queries[1].startswith("Document part: Memo of Parties")
    assert all("addresses for every party" in query for query in queries)


def test_query_plan_groups_distinctive_triggers_and_drops_generic_terms() -> None:
    defect = _defect("D-QUERY", "General/Global").model_copy(
        update={
            "inspect_parts": ["Impugned Order"],
            "trigger_words": "DATES; New Delhi; Application; TRUE COPY; Copying Section",
        }
    )

    queries = pinecone_queries_for_defect(defect)

    assert len(queries) == 1
    assert "TRUE COPY" in queries[0]
    assert "Copying Section" in queries[0]
    assert "New Delhi" not in queries[0]
    assert distinctive_trigger_phrases(defect) == ["TRUE COPY", "Copying Section"]


def test_requirement_ai_drives_the_check_and_json_keeps_requirement(
    monkeypatch,
) -> None:
    official = "The user must see this official requirement."
    ai = "The checker must apply the public injury disclosure test."
    defect = _defect("D-318", "Writ Petition (Civil)").model_copy(
        update={
            "requirement": official,
            "requirement_ai": ai,
            "inspect_parts": ["Main Petition"],
            "where_to_look": ["Check the Main Petition."],
        }
    )

    prompt = build_defect_prompt(defect, record={}, chunks=[])
    query = pinecone_queries_for_defect(defect)[0]
    reasoning = fallback_reasoning(
        defect, "defect_found", document_parts=["Main Petition"]
    )

    assert "public injury disclosure test" in prompt
    assert official not in prompt
    assert ai in query
    assert official not in query
    assert "public injury disclosure test" in reasoning
    assert official not in reasoning

    catalogue = Catalogue(
        catalogue_id="sci_registry_defects",
        schema_version="test",
        catalogue_version="test",
        jurisdiction="sci",
        defects=[defect],
    )
    monkeypatch.setattr(
        "extraction_review.scrutiny.schema.get_catalogue",
        lambda: catalogue,
    )
    response = DefectResponse(
        check_id=defect.check_id,
        status="needs_review",
        confidence=0.65,
        summary="The disclosure cannot be verified.",
        observed="The grounds were not shown.",
        conclusion="Compliance cannot be determined.",
        gap="element_page_not_in_excerpts",
        evidence=[],
    )
    finding = build_finding(
        defect,
        response,
        evidence_ids=[],
        coverage=Coverage(),
    )
    failed = failed_finding(defect, "not run")

    assert finding.requirement == official
    assert failed.requirement == official
    assert "requirement_ai" not in finding.model_dump()
    assert "requirement_ai" not in failed.model_dump()


def test_blank_requirement_ai_falls_back_to_requirement() -> None:
    official = "The required form or endorsement must be filed."
    defect = _defect("D-BLANK", "General/Global").model_copy(
        update={"requirement": official, "requirement_ai": "   "}
    )

    prompt = build_defect_prompt(defect, record={}, chunks=[])
    query = pinecone_queries_for_defect(defect)[0]

    assert "required form or endorsement must be filed" in prompt.casefold()
    assert official in query


def test_long_requirement_is_preserved_without_mid_sentence_clipping() -> None:
    requirement = (
        "The application must identify the impugned order, state the complete "
        "procedural history, reproduce the material operative direction, and "
        "include the exact date on which the certified copy was supplied to counsel."
    )
    defect = _defect("D-LONG", "General/Global").model_copy(
        update={"requirement": requirement, "inspect_parts": ["Application"]}
    )

    query = pinecone_queries_for_defect(defect)[0]

    assert requirement in query
    assert query.endswith(requirement)


def test_negative_where_to_look_is_not_promoted_to_positive_target() -> None:
    defect = _defect("D-NEGATIVE", "General/Global").model_copy(
        update={
            "inspect_parts": [],
            "context_parts": [],
            "exclude_parts": None,
            "where_to_look": [
                "Check the List of Dates & Events, but do not check the Main Petition or Impugned Order."
            ],
        }
    )

    guidance = where_to_look_guidance(defect)
    plan = retrieval_plan_for_defect(defect)

    assert guidance.include_parts == ("List of Dates & Events",)
    assert set(guidance.exclude_parts) == {"Main Petition", "Impugned Order"}
    assert plan.include_parts == ("List of Dates & Events",)
    assert all(
        "Document part: Main Petition" not in query.text for query in plan.queries
    )
    assert all(
        "Document part: Impugned Order" not in query.text for query in plan.queries
    )


def test_application_subtype_requires_distinctive_language() -> None:
    assert application_subtype_id("Application") is None
    assert (
        application_subtype_id("APPLICATION FOR EXEMPTION FROM FILING CERTIFIED COPY")
        == "application_exemption_certified_copy"
    )
    assert canonical_document_part_id("Application 3") == "application"


def test_catalogue_query_plan_stays_evidence_focused() -> None:
    catalogue = rules_mod._load_file_catalogue()
    counts = [
        len(retrieval_plan_for_defect(defect).queries) for defect in catalogue.defects
    ]

    assert len(counts) == 337
    assert statistics.median(counts) <= 2
    assert sum(count >= 5 for count in counts) == 0
    assert max(counts) <= 4


def test_catalogue_declares_dependency_parts_explicitly() -> None:
    catalogue = rules_mod._load_file_catalogue()

    assert len(catalogue.defects) == 337
    assert all(
        set(defect.dependency_parts).issubset(set(defect.inspect_parts))
        for defect in catalogue.defects
    )
    assert all(
        not defect.dependency_parts
        for defect in catalogue.defects
        if defect.manifest_absence_proves_defect
    )
    assert sum(bool(defect.dependency_parts) for defect in catalogue.defects) == 289


def test_catalogue_ai_notes_explain_evidence_and_review_boundaries() -> None:
    catalogue = rules_mod._load_file_catalogue()
    headings = ("SCOPE", "TEST", "EVIDENCE", "DECISION", "GUARDRAILS", "RECORD")
    forbidden = (
        "Defect when the supplied filing evidence positively establishes failure of a required element.",
        "Compliant only when complete relevant evidence establishes every applicable element.",
        "when the shown excerpts establish.",
        "when the excerpts establish the element.",
        "any of the three documents",
    )

    for defect in catalogue.defects:
        note = defect.ai_note or ""
        assert 0 < len(note) <= 4_000, defect.check_id
        assert all(f"{heading}\n" in note for heading in headings), defect.check_id
        assert "DEFECT:" in note
        assert "COMPLIANT:" in note
        assert "N/A:" in note
        assert "NEED REVIEW:" in note
        need_review = note.split("NEED REVIEW:", 1)[1].split("\n\nGUARDRAILS", 1)[0]
        # Validate the evidence boundary rather than requiring identical prose
        # in every rule. Optional alternatives must not inherit a blanket
        # instruction to raise a defect whenever any document is absent.
        assert re.search(
            r"complete.{0,80}(?:manifest|document|evidence)", need_review, re.IGNORECASE
        ), defect.check_id
        assert re.search(
            r"(?:unreadable|illegible).{0,80}visual inspection|"
            r"visual inspection.{0,80}(?:unreadable|illegible)",
            need_review,
            re.IGNORECASE,
        ), defect.check_id
        assert "retriev" in need_review.casefold(), defect.check_id
        assert "conflict" in need_review.casefold(), defect.check_id
        assert "missing excerpt" in need_review.casefold(), defect.check_id
        assert "ocr silence" in need_review.casefold(), defect.check_id
        assert re.search(
            r"does not justify|not sufficient|not proof", need_review, re.IGNORECASE
        ), defect.check_id
        assert "legal-source gate" not in note.casefold()
        assert "rule verification pending" not in note.casefold()
        assert not any(fragment.casefold() in note.casefold() for fragment in forbidden), (
            defect.check_id
        )


def test_catalogue_has_complete_gemini_decision_inputs() -> None:
    catalogue = rules_mod._load_file_catalogue()
    ids = [defect.check_id for defect in catalogue.defects]

    assert len(ids) == len(set(ids))
    assert all(re.fullmatch(r"D-\d+[A-Z]?", check_id) for check_id in ids)
    for defect in catalogue.defects:
        assert defect.defect.strip(), defect.check_id
        assert defect.requirement.strip(), defect.check_id
        assert any(step.strip() for step in defect.where_to_look), defect.check_id
        assert defect.inspect_parts, defect.check_id


def test_writ_pil_with_application_runs_both_special_overlays(monkeypatch) -> None:
    monkeypatch.setenv("SCRUTINY_DEFECTS", "all")
    catalogue = rules_mod._load_file_catalogue()
    monkeypatch.setattr(rules_mod, "get_catalogue", lambda: catalogue)
    layout = {
        2: {
            "document_part": "Main Petition",
            "words": [
                {"t": "WRIT PETITION", "line": 1},
                {"t": "PUBLIC INTEREST LITIGATION", "line": 2},
            ],
        },
        82: {
            "document_part": "Application 1",
            "words": [{"t": "I.A. INTERIM RELIEF", "line": 1}],
        },
    }

    categories = _special_categories_for_filing(
        supplied=None,
        metadata={},
        record={},
        layout=layout,
        filing_type="WRIT_PETITION_CIVIL",
    )
    defects = _defects_for_special_categories(
        "WRIT_PETITION_CIVIL",
        special_categories=categories,
        court=None,
    )
    check_ids = {defect.check_id for defect in defects}

    assert categories == ["Interlocutory Applications", "PIL"]
    assert {"D-206", "D-317", "D-319", "D-320", "D-322"} <= check_ids


def test_index_array_is_the_selection_and_stored_text_is_not() -> None:
    selected = _special_categories_for_filing(
        supplied="Tax Matters, PIL, Commercial",
        supplied_categories=["Tax Matters", "PIL", "Eviction Matters"],
        metadata={},
        record={"special_category": "Demolition Matters, Jail Petition"},
        layout={},
        filing_type="SLP_CRIMINAL",
    )
    empty = _special_categories_for_filing(
        supplied=None,
        supplied_categories=[],
        metadata={},
        record={"special_category": "Tax Matters, PIL"},
        layout={},
        filing_type="SLP_CRIMINAL",
    )
    stored = _special_categories_for_filing(
        supplied=None,
        metadata={},
        record={
            "special_category": "Tax Matters, PIL",
            "special_categories": ["Tax Matters", "PIL"],
        },
        layout={},
        filing_type="SLP_CRIMINAL",
    )

    assert selected == ["Tax Matters", "PIL", "Eviction Matters"]
    assert empty == []
    assert stored == ["Tax Matters", "PIL"]


def test_comma_separated_specials_run_every_listed_category(monkeypatch) -> None:
    monkeypatch.setenv("SCRUTINY_DEFECTS", "all")
    catalogue = rules_mod._load_file_catalogue()
    monkeypatch.setattr(rules_mod, "get_catalogue", lambda: catalogue)
    supplied = "Bail Applications/Bail Matters, Eviction Matters"
    categories = _special_categories_for_filing(
        supplied=supplied,
        metadata={},
        record={},
        layout={},
        filing_type="SLP_CRIMINAL",
    )
    defects = _defects_for_special_categories(
        "SLP_CRIMINAL",
        special_categories=categories,
        court=None,
    )
    check_ids = {defect.check_id for defect in defects}
    bail_only = {
        defect.check_id
        for defect in _defects_for_special_categories(
            "SLP_CRIMINAL",
            special_categories=["Bail Applications/Bail Matters"],
            court=None,
        )
    }
    eviction_only = {
        defect.check_id
        for defect in _defects_for_special_categories(
            "SLP_CRIMINAL",
            special_categories=["Eviction Matters"],
            court=None,
        )
    }

    assert categories == ["Bail Applications/Bail Matters", "Eviction Matters"]
    assert "D-273" in check_ids
    assert "D-246" in check_ids
    assert "D-273" in bail_only and "D-246" not in bail_only
    assert "D-246" in eviction_only and "D-273" not in eviction_only


def test_comma_separated_special_categories_are_split() -> None:
    categories = _special_categories_for_filing(
        supplied="Tax Matters, Eviction Matters",
        metadata={},
        record={"special_category": "Advocates Act, 1961, PIL"},
        layout={},
        filing_type="SLP_CIVIL",
    )
    assert categories == [
        "Tax Matters",
        "Eviction Matters",
        "Advocates Act, 1961",
        "PIL",
    ]


def test_slp_civil_runs_global_family_and_civil_side() -> None:
    assert categories_for_filing_type("SLP_CIVIL") == frozenset({"global", "slp_civil"})
    filing = "slp_civil"
    assert _applies_to_filing(_defect("D100", "General/Global"), filing)
    assert _applies_to_filing(_defect("D101", "Global/General"), filing)
    assert not _applies_to_filing(_defect("D102", "SLP"), filing)
    assert _applies_to_filing(_defect("D103", "SLP (Civil)"), filing)
    assert _applies_to_filing(_defect("D104", "SLP(Civil)"), filing)
    assert not _applies_to_filing(_defect("D105", "SLP (Criminal)"), filing)
    assert not _applies_to_filing(_defect("D106", "Transfer Petition (Civil)"), filing)


def test_slp_criminal_runs_global_family_and_criminal_side() -> None:
    assert categories_for_filing_type("SLP_CRIMINAL") == frozenset(
        {"global", "slp_criminal"}
    )
    filing = "slp_criminal"
    assert _applies_to_filing(_defect("D100", "General/Global"), filing)
    assert not _applies_to_filing(_defect("D101", "SLP"), filing)
    assert _applies_to_filing(_defect("D102", "SLP (Criminal)"), filing)
    assert not _applies_to_filing(_defect("D103", "SLP (Civil)"), filing)


def test_family_pattern_extends_to_later_petition_types() -> None:
    assert categories_for_filing_type("TRANSFER_PETITION_CIVIL") == frozenset(
        {"global", "transfer_petition_civil"}
    )
    assert categories_for_filing_type("WRIT_PETITION_CRIMINAL") == frozenset(
        {"global", "writ_petition", "writ_petition_criminal"}
    )
    filing = "transfer_petition_civil"
    assert not _applies_to_filing(_defect("D200", "Transfer Petition"), filing)
    assert _applies_to_filing(_defect("D201", "Transfer Petition (Civil)"), filing)
    assert not _applies_to_filing(
        _defect("D202", "Transfer Petition (Criminal)"), filing
    )
    assert not _applies_to_filing(_defect("D203", "SLP"), filing)


def test_defects_for_filing_type_selects_matching_main_categories(
    monkeypatch,
) -> None:
    catalogue = Catalogue(
        catalogue_id="test",
        schema_version="1",
        catalogue_version="1",
        jurisdiction="Supreme Court of India",
        defects=[
            _defect("D100", "General/Global"),
            _defect("D101", "SLP"),
            _defect("D102", "SLP (Civil)"),
            _defect("D103", "SLP (Criminal)"),
            _defect("D104", "Transfer Petition (Civil)"),
        ],
    )
    monkeypatch.setattr(rules_mod, "get_catalogue", lambda: catalogue)
    monkeypatch.setenv("SCRUTINY_DEFECTS", "all")

    civil = [d.check_id for d in defects_for_filing_type("SLP_CIVIL")]
    criminal = [d.check_id for d in defects_for_filing_type("SLP_CRIMINAL")]
    assert civil == ["D100", "D102"]
    assert criminal == ["D100", "D103"]


def test_extracted_petition_type_label_selects_slp_civil(monkeypatch) -> None:
    catalogue = Catalogue(
        catalogue_id="test",
        schema_version="1",
        catalogue_version="1",
        jurisdiction="Supreme Court of India",
        defects=[
            _defect("D100", "General/Global"),
            _defect("D102", "SLP (Civil)"),
            _defect("D103", "SLP (Criminal)"),
        ],
    )
    monkeypatch.setattr(rules_mod, "get_catalogue", lambda: catalogue)
    monkeypatch.setenv("SCRUTINY_DEFECTS", "all")

    ids = [
        d.check_id for d in defects_for_filing_type("Special Leave Petition (Civil)")
    ]
    assert ids == ["D100", "D102"]


def test_filing_phrase_distinguishes_global_family_and_side() -> None:
    assert "every petition type" in _filing_phrase("General/Global")
    assert "shared across civil and criminal" in _filing_phrase("SLP")
    assert _filing_phrase("SLP (Civil)") == "this SLP (Civil) filing"
    phrase = _filing_phrase(
        "SLP (Civil), SLP (Criminal), Civil Appeal, Criminal Appeal, "
        "Writ Petition (Civil), Writ Petition (Criminal), Transfer Petition (Civil)"
    )
    assert phrase.startswith("this filing (the check applies to ")
    assert "SLP (Civil)" in phrase
    assert "Civil Appeal" in phrase


def test_comma_separated_main_category_matches_any_listed_type() -> None:
    listed = (
        "SLP (Civil), SLP (Criminal), Civil Appeal, Criminal Appeal, "
        "Writ Petition (Civil),Writ Petition (Criminal), Transfer Petition (Civil)"
    )
    defect = _defect("D300", listed)
    assert defect.main_categories == (
        "SLP (Civil)",
        "SLP (Criminal)",
        "Civil Appeal",
        "Criminal Appeal",
        "Writ Petition (Civil)",
        "Writ Petition (Criminal)",
        "Transfer Petition (Civil)",
    )
    assert _applies_to_filing(defect, "slp_civil")
    assert _applies_to_filing(defect, "slp_criminal")
    assert _applies_to_filing(defect, "writ_petition_civil")
    assert _applies_to_filing(defect, "writ_petition_criminal")
    assert _applies_to_filing(defect, "transfer_petition_civil")
    assert _applies_to_filing(defect, "civil_appeal")
    assert _applies_to_filing(defect, "criminal_appeal")
    assert not _applies_to_filing(defect, "transfer_petition_criminal")
    assert not _applies_to_filing(defect, "arbitration_petition")


def test_main_category_json_array_is_accepted() -> None:
    defect = Defect(
        check_id="D301",
        main_category=["SLP (Civil)", "SLP (Criminal)"],
        defect="The petition is missing a required form or endorsement.",
        requirement="The required form or endorsement must be filed.",
        where_to_look=["Check the Cover Page"],
        how_to_cure=["File the missing form"],
        location_source="SCI Handbook",
    )
    assert defect.main_category == "SLP (Civil), SLP (Criminal)"
    assert _applies_to_filing(defect, "slp_civil")
    assert _applies_to_filing(defect, "slp_criminal")
    assert not _applies_to_filing(defect, "writ_petition_civil")


def test_defects_for_filing_type_includes_multi_category_rows(monkeypatch) -> None:
    catalogue = Catalogue(
        catalogue_id="test",
        schema_version="1",
        catalogue_version="1",
        jurisdiction="Supreme Court of India",
        defects=[
            _defect("D100", "General/Global"),
            _defect(
                "D300",
                "SLP (Civil), SLP (Criminal), Civil Appeal, Criminal Appeal, "
                "Writ Petition (Civil), Writ Petition (Criminal), "
                "Transfer Petition (Civil)",
            ),
            _defect("D301", "SLP (Criminal)"),
        ],
    )
    monkeypatch.setattr(rules_mod, "get_catalogue", lambda: catalogue)
    monkeypatch.setenv("SCRUTINY_DEFECTS", "all")

    civil = [d.check_id for d in defects_for_filing_type("SLP_CIVIL")]
    criminal = [d.check_id for d in defects_for_filing_type("SLP_CRIMINAL")]
    writ = [d.check_id for d in defects_for_filing_type("WRIT_PETITION_CIVIL")]
    tp_criminal = [
        d.check_id for d in defects_for_filing_type("TRANSFER_PETITION_CRIMINAL")
    ]
    assert civil == ["D100", "D300"]
    assert criminal == ["D100", "D300", "D301"]
    assert writ == ["D100", "D300"]
    assert tp_criminal == ["D100"]


def test_slash_separated_main_category_matches_both_slp_sides() -> None:
    defect = _defect("D231", "SLP (Civil)/SLP (Criminal)")
    assert defect.main_categories == ("SLP (Civil)", "SLP (Criminal)")
    assert _applies_to_filing(defect, "slp_civil")
    assert _applies_to_filing(defect, "slp_criminal")
    assert not _applies_to_filing(defect, "writ_petition_civil")


def test_review_contempt_and_original_suit_aliases() -> None:
    assert normalize_filing_type("Review Petition (Civil)") == "review_petition_civil"
    assert (
        normalize_filing_type("Contempt Petition (Criminal)")
        == "contempt_petition_criminal"
    )
    assert (
        normalize_filing_type("Election Petition (Civil)") == "election_petition_civil"
    )
    assert (
        normalize_filing_type("Curative Petition (Civil)") == "curative_petition_civil"
    )
    assert normalize_filing_type("Original Suit (Civil)") == "original_suit_civil"
    assert normalize_filing_type("Civil Appeal") == "civil_appeal"
    assert normalize_filing_type("Criminal Appeal") == "criminal_appeal"
    assert (
        normalize_filing_type("Miscellaneous Application")
        == "miscellaneous_application"
    )
    assert normalize_filing_type("Interlocutory Application") == (
        "interlocutory_application"
    )
    assert categories_for_filing_type("REVIEW_PETITION_CIVIL") == frozenset(
        {"global", "review_petition_civil"}
    )
    assert categories_for_filing_type("CIVIL_APPEAL") == frozenset(
        {"global", "civil_appeal", "appeals"}
    )
    assert categories_for_filing_type("CRIMINAL_APPEAL") == frozenset(
        {"global", "criminal_appeal", "appeals"}
    )
    assert categories_for_filing_type("ORIGINAL_SUIT_CIVIL") == frozenset(
        {"global", "original_suit_civil"}
    )
    assert categories_for_filing_type("MISCELLANEOUS_APPLICATION") == frozenset(
        {"global", "miscellaneous_application"}
    )
    assert categories_for_filing_type("CURATIVE_PETITION_CRIMINAL") == frozenset(
        {"global", "curative_petition", "curative_petition_criminal"}
    )
    assert _applies_to_filing(_defect("D400", "Civil Appeal"), "civil_appeal")
    assert _applies_to_filing(
        _defect("D401", "Miscellaneous Application"), "miscellaneous_application"
    )
    assert _applies_to_filing(_defect("D404", "Appeals"), "civil_appeal")
    assert not _applies_to_filing(
        _defect("D402", "Interlocutory Application"), "miscellaneous_application"
    )
    assert not _applies_to_filing(
        _defect("D403", "Civil Appeal"), "miscellaneous_application"
    )


OPAQUE_SOURCE_FILES = {
    "2024011691-1.pdf": "SCI_RULES_2013",
    "Court Processes Handbook.pdf": "SCI_COURT_PROCESSES_HANDBOOK",
    "Form 28 - SLP.pdf": "SCI_FORM_28",
    "2024011779.pdf": "SCI_FORM_28",
    "2025010980.pdf": "SCI_CHECKLIST_2025",
    "Defect List.pdf": "SCI_CHECKLIST_2025",
    "2024042371.pdf": "SCI_COMPENDIUM_CIRCULARS",
    "12032020_071455.pdf": "SCI_CIRCULAR_2020",
    "Advocate's checklist.pdf": "SCBA_ADVOCATE_CHECKLIST",
    "circular_02.06.2017.pdf": "SCI_CIRCULAR_2017_06_02",
    "2024042339.pdf": "SCI_CIRCULARS_GUIDELINES_COMPENDIUM",
    "2024021053.pdf": "SCI_CIRCULAR_2024_02_07",
    "2024042323-1.pdf": "SCI_CIRCULAR_2008_11_21",
    "Armed Forces Tribunal Act.pdf": "AFT_ACT",
    "2026032086.pdf": "SCI_CIRCULAR_2026",
    "sc-amendment-rules-2019.pdf": "SCI_AMENDMENT_RULES_2019",
    "23082023_120659.pdf": "SCI_CIRCULAR_2022_58",
    "181015150934.pdf": "SCI_CIRCULAR_2018",
    "2025010360.pdf": "SCI_CIRCULAR_2025",
}


def test_imported_csv_catalogue(monkeypatch) -> None:
    monkeypatch.setenv("SCRUTINY_DEFECTS", "all")

    catalogue = rules_mod._load_file_catalogue()
    monkeypatch.setattr(rules_mod, "get_catalogue", lambda: catalogue)
    assert catalogue.catalogue_version == "3.4.0"
    assert len(catalogue.defects) == 337
    schema = json.loads(catalogue_schema_path().read_text(encoding="utf-8"))
    jsonschema.validate(
        json.loads(rules_mod.catalogue_path().read_text(encoding="utf-8")),
        schema,
    )
    mapped = {
        alias: source.source_id
        for source in catalogue.sources
        for alias in source.filename_aliases
    }
    for filename, source_id in OPAQUE_SOURCE_FILES.items():
        assert mapped[filename] == source_id

    d061 = catalogue.defect("D-61")
    assert d061.main_category == "General/Global"
    assert "serial_no" not in Defect.model_fields
    assert "category_id" not in Defect.model_fields
    assert not finding_title(d061, catalogue).startswith("61")
    assert d061.inspect_parts == ["Advocate's Checklist"]
    assert d061.manifest_absence_proves_defect
    assert not catalogue.defect("D-59").manifest_absence_proves_defect

    document_presence_parts = {
        "D-64": ["Affidavit"],
        "D-73": ["Vakalatnama"],
        "D-74": ["Memo of Appearance"],
        "D-110": ["Synopsis", "List of Dates & Events"],
        "D-128": ["Listing Proforma"],
        "D-181": ["Affidavit"],
        "D-324": ["AOR's Certificate"],
        "D-325": ["Impugned Order"],
        "D-326": ["Filing Memo"],
    }
    for check_id, owned_parts in document_presence_parts.items():
        presence = catalogue.defect(check_id)
        assert presence.manifest_absence_proves_defect, check_id
        assert presence.inspect_parts == owned_parts, check_id
    assert "SCI_CHECKLIST_2025" in d061.location_source
    assert "Defect List.pdf" not in d061.location_source

    d160 = catalogue.defect("D-160")
    assert d160.main_category == "SLP (Civil)"
    assert "Main Petition" in d160.inspect_parts
    assert "SCI_FORM_28" in d160.location_source
    assert "SCI_RULES_2013" in d160.location_source
    assert "Form 28 - SLP.pdf" not in d160.location_source
    assert "2024011691-1.pdf" not in d160.location_source

    assert catalogue.defect("D-60").inspect_parts == [
        "AOR's Certificate",
        "Vakalatnama",
    ]
    assert catalogue.defect("D-58").inspect_parts == ["Index"]
    assert catalogue.defect("D-58").context_parts == []
    # D-88 and D-89 were deliberately retired from the active catalogue.
    assert catalogue.defect_by_id("D-88") is None
    assert catalogue.defect_by_id("D-89") is None
    d155 = catalogue.defect("D-155")
    assert d155.dependency_parts == ["Impugned Order"]
    assert "Absence of the exemption Application is not N/A" in (d155.ai_note or "")
    assert catalogue.defect("D-110").inspect_parts == [
        "Synopsis",
        "List of Dates & Events",
    ]
    assert catalogue.defect("D-57").inspect_parts == [
        "Vakalatnama",
        "Main Petition",
    ]
    assert catalogue.defect("D-55").inspect_parts == ["Affidavit", "Main Petition"]
    assert catalogue.defect("D-56").inspect_parts == ["Affidavit", "Main Petition"]
    assert catalogue.defect("D-56").legal_verification_status == "needs_verification"
    assert "Legal-source gate" not in (catalogue.defect("D-56").ai_note or "")
    assert "FILED ON" in (catalogue.defect("D-83").ai_note or "")
    assert catalogue.defect("D-102").inspect_parts == ["Application"]
    assert catalogue.defect("D-59").inspect_parts == ["Advocate's Checklist"]
    assert catalogue.defect("D-63").inspect_parts == ["Main Petition"]
    assert catalogue.defect("D-64").inspect_parts == ["Affidavit"]
    assert catalogue.defect("D-68").inspect_parts == ["Annexures"]
    assert "poor OCR does not make clearly visible vernacular text unreadable" in (
        catalogue.defect("D-68").ai_note or ""
    )
    assert catalogue.defect("D-69").inspect_parts == ["Annexures", "Application"]
    assert catalogue.defect("D-69").context_parts == ["Affidavit", "Court Fees"]
    assert catalogue.defect("D-74").inspect_parts == ["Memo of Appearance"]
    assert catalogue.defect("D-72").inspect_parts == [
        "Main Petition",
        "Cover Page",
        "Vakalatnama",
    ]
    assert catalogue.defect("D-73").inspect_parts == ["Vakalatnama"]
    d94 = catalogue.defect("D-94")
    assert d94.inspect_parts == ["Main Petition", "Impugned Order"]
    assert d94.dependency_parts == ["Main Petition", "Impugned Order"]
    assert "different court or tribunal" in (d94.ai_note or "")
    assert "High Court of Maharashtra" in (d94.ai_note or "")
    assert "confirmed conflict is Defect, not Need Review" in (d94.ai_note or "")
    assert catalogue.defect("D-103").inspect_parts == [
        "Application",
        "Main Petition",
    ]
    d111 = catalogue.defect("D-111")
    assert d111.inspect_parts == [
        "List of Dates & Events",
        "Application",
    ]
    assert d111.dependency_parts == ["List of Dates & Events"]
    assert "Primary dependency: List of Dates & Events." in (d111.ai_note or "")
    assert "Primary dependency: Application." not in (d111.ai_note or "")
    d158 = catalogue.defect("D-158")
    assert d158.dependency_parts == ["Office Report on Limitation"]
    assert "Primary dependency: Office Report on Limitation." in (
        d158.ai_note or ""
    )
    d177 = catalogue.defect("D-177")
    assert d177.inspect_parts == [
        "Index",
        "Synopsis",
        "Impugned Order",
        "Main Petition",
        "Appendix",
        "Annexures",
    ]
    assert d177.dependency_parts == ["Index"]
    assert "Do not retrieve every filing document" in (d177.ai_note or "")
    assert catalogue.defect("D-114").inspect_parts == ["Memo of Appearance"]
    assert catalogue.defect("D-115").inspect_parts == ["Memo of Appearance"]
    assert catalogue.defect("D-120").inspect_parts == ["Vakalatnama"]
    assert catalogue.defect("D-123").inspect_parts == ["Vakalatnama", "Annexures"]
    assert catalogue.defect("D-264").inspect_parts == [
        "Main Petition",
        "Affidavit",
    ]
    assert catalogue.defect("D-126").inspect_parts == ["Annexures", "Main Petition"]
    assert catalogue.defect("D-127").inspect_parts == [
        "Annexures",
        "List of Dates & Events",
        "Index",
    ]
    assert catalogue.defect("D-175").inspect_parts == [
        "Appendix",
        "Impugned Order",
    ]
    assert catalogue.defect("D-226").inspect_parts == [
        "Appendix",
        "Impugned Order",
    ]
    for check_id in (
        "D-161",
        "D-162",
        "D-164",
        "D-165",
        "D-166",
        "D-167",
        "D-168",
    ):
        assert catalogue.defect(check_id).inspect_parts == ["Main Petition"]
    assert catalogue.defect("D-179").inspect_parts == [
        "Main Petition",
        "Impugned Order",
    ]
    assert catalogue.defect("D-180").inspect_parts == [
        "Impugned Order",
        "Application",
    ]
    d180 = catalogue.defect("D-180")
    assert "TRUE COPY" in (d180.ai_note or "")
    assert "both parts of the exemption route" in (d180.ai_note or "")
    assert catalogue.defect("D-194").inspect_parts == ["Main Petition"]
    assert catalogue.defect("D-223").inspect_parts == ["Main Petition"]
    assert catalogue.defect("D-324").inspect_parts == ["AOR's Certificate"]
    assert catalogue.defect("D-325").inspect_parts == ["Impugned Order"]
    assert catalogue.defect("D-325").context_parts == ["Main Petition"]
    assert catalogue.defect("D-327").inspect_parts == ["List of Dates & Events"]
    rules_pdf = (
        "https://cdnbbsr.s3waas.gov.in/s3ec0490f1f4972d133619a60c30f3559e/"
        "uploads/2024/01/2024011691-1.pdf"
    )
    form_pdf = (
        "https://cdnbbsr.s3waas.gov.in/s3ec0490f1f4972d133619a60c30f3559e/"
        "uploads/2024/01/2024011779.pdf"
    )
    d73_sources = official_source_locations(catalogue.defect("D-73"), catalogue)
    assert [(item.url, item.page) for item in d73_sources] == [(rules_pdf, 6)]
    d160_sources = {
        item.url: item.page for item in official_source_locations(d160, catalogue)
    }
    assert d160_sources[rules_pdf] == 30
    assert d160_sources[form_pdf] is None

    d001 = catalogue.defect("D-1")
    assert d001.special_category == "Appeal (Armed Forces)"
    assert d001.main_category == "Appeals"

    assert catalogue.defect("D-56").check_id == "D-56"
    assert catalogue.defect("D-323").check_id == "D-323"
    for dropped in (
        "D001",
        "D024",
        "D055",
        "D063",
        "D116",
        "D162",
        "D182",
        "D331",
        "D-55A",
        "D-62A",
        "D-92A",
        "D-115A",
        "D-225A",
        "D-32",
        "D-52",
        "D-54",
        "D-65",
        "D-67",
        "D-70",
        "D-79",
        "D-84",
        "D-85",
        "D-86",
        "D-93",
        "D-156",
        "D-159",
        "D-178",
        "D-224",
        "D-284",
        "D-302",
    ):
        assert catalogue.defect_by_id(dropped) is None
    for category in catalogue.categories:
        dumped_category = category.model_dump()
        assert "id" not in dumped_category
        assert "category_id" not in dumped_category

    civil = {d.check_id for d in defects_for_filing_type("SLP_CIVIL")}
    criminal = {d.check_id for d in defects_for_filing_type("SLP_CRIMINAL")}
    assert "D-160" in civil
    assert "D-160" not in criminal
    assert "D-61" in civil
    assert "D-61" in criminal
    assert "D-1" not in civil
    motor = [
        d.check_id
        for d in catalogue.defects
        if d.special_category == "Motor Vehicle Act"
    ]
    assert motor
    assert not (set(motor) & civil)

    noted = next(d for d in catalogue.defects if d.notes)
    prompt = build_defect_prompt(noted, record={}, chunks=[], catalogue=catalogue)
    assert "## Notes" not in prompt
    assert "## Review comment" not in prompt
    assert "## Standard" in prompt
    with_note = noted.model_copy(update={"ai_note": "Look for the court stamp."})
    noted_prompt = build_defect_prompt(
        with_note, record={}, chunks=[], catalogue=catalogue
    )
    assert "## Note for AI" in noted_prompt
    assert "Look for the court stamp." in noted_prompt
    assert "This task is in the area" not in prompt

    for defect in catalogue.defects:
        assert ".pdf" not in defect.location_source.lower()
        assert defect.check_id.startswith("D-")
        dumped = defect.model_dump()
        assert "serial_no" not in dumped
        assert "category_id" not in dumped


def test_legal_reviewed_catalogue_guards_and_corrected_rules() -> None:
    catalogue = rules_mod._load_file_catalogue()

    unverified = [
        defect
        for defect in catalogue.defects
        if defect.legal_verification_status == "needs_verification"
    ]
    assert len(unverified) == 103
    for check_id in ("D-112", "D-113", "D-114", "D-115", "D-116", "D-127", "D-327"):
        verified = catalogue.defect(check_id)
        assert verified.legal_verification_status == "verified"
        assert "Legal-source gate" not in (verified.ai_note or "")
    for defect in unverified:
        note = defect.ai_note or ""
        assert "Legal-source gate" not in note
        assert "otherwise return Need Review" not in note

    d025 = catalogue.defect("D-25")
    assert "Section 67" in d025.requirement
    assert "fifty per cent" in d025.requirement
    assert "must not be applied" in d025.requirement

    d026 = catalogue.defect("D-26")
    assert "Section 20" in d026.requirement
    assert "routine application for condonation" in d026.requirement

    assert "one side" in catalogue.defect("D-71").requirement
    assert "Digital signing is not mandatory" in catalogue.defect("D-91").requirement
    assert "not create an automatic" in catalogue.defect("D-152").requirement
    assert (
        "Do not apply the 12 January 1996 sequence"
        in catalogue.defect("D-225").requirement
    )

    for defect in catalogue.defects:
        assert "not_applicable does not arise" not in (defect.ai_note or "")


def test_scrutiny_prompt_distinguishes_layout_context_and_conditional_checks() -> None:
    prompt = build_system_prompt(
        Catalogue(
            catalogue_id="test",
            schema_version="1",
            catalogue_version="1",
            jurisdiction="Supreme Court of India",
        )
    )

    assert "do not infer them from OCR silence" in prompt
    assert "an affidavit inside an Annexure" in prompt
    assert "return not_applicable" in prompt
    assert "one compliant Annexure is not proof" in prompt
    assert "Distinguish a missing paragraph from defective content" in prompt
    assert "endorsement wording versus" in prompt


def test_rewrite_location_source_maps_opaque_pdf_names() -> None:
    catalogue = rules_mod._load_file_catalogue()
    for filename, source_id in OPAQUE_SOURCE_FILES.items():
        rewritten = rewrite_location_source(
            f"Page 30 of the PDF {filename}",
            catalogue.sources,
        )
        assert source_id in rewritten
        assert filename not in rewritten

    both = rewrite_location_source(
        "SCR, 2013, Page 30 of the PDF      2024011691-1.pdf\n"
        "Form No. 28  Form 28 - SLP.pdf",
        catalogue.sources,
    )
    assert "SCI_RULES_2013" in both
    assert "SCI_FORM_28" in both
    assert "2024011691-1.pdf" not in both
    assert "Form 28 - SLP.pdf" not in both


def test_normalize_special_treats_na_as_empty() -> None:
    assert normalize_special_category(None) == ""
    assert normalize_special_category("") == ""
    assert normalize_special_category("N/A") == ""
    assert normalize_special_category("n.a.") == ""
    assert normalize_special_category("Motor Vehicle Act") == "motor_vehicle_act"
    assert normalize_special_category("Motor Vehical Act") == "motor_vehicle_act"
    assert (
        normalize_special_category("Bail Applications/Bail Matters") == "bail_matters"
    )
    assert normalize_special_category("APPEAL (ARMED FORCES)") == "appeal_armed_forces"
    assert normalize_special_category("Appeal Armed Forces") == "appeal_armed_forces"
    assert normalize_special_category("appeal armed forces") == "appeal_armed_forces"
    assert normalize_special_category("RE-FILING DEFECT") == "refiling_defect"
    assert normalize_special_category("re filing defect") == "refiling_defect"
    assert normalize_special_category("BAIL APPLICATIONS / BAIL MATTERS") == (
        "bail_matters"
    )
    # Partial or unknown labels must not be assigned to a real special.
    assert normalize_special_category("Appeal") == ""
    assert normalize_special_category("Armed") == ""
    assert normalize_special_category("Civil Appeal") == ""
    assert normalize_special_category("something else") == ""
    assert normalize_special_category("Armed Forces") == ""


def test_special_category_null_skips_tagged_defects(monkeypatch) -> None:
    catalogue = Catalogue(
        catalogue_id="test",
        schema_version="1",
        catalogue_version="1",
        jurisdiction="Supreme Court of India",
        defects=[
            _defect("D100", "SLP (Civil)"),
            _defect("D101", "SLP (Civil)", "Motor Vehical Act"),
            _defect("D102", "SLP (Civil)", "Eviction Matters"),
        ],
    )
    monkeypatch.setattr(rules_mod, "get_catalogue", lambda: catalogue)
    monkeypatch.setenv("SCRUTINY_DEFECTS", "all")

    none = [d.check_id for d in defects_for_filing_type("SLP_CIVIL")]
    na = [d.check_id for d in defects_for_filing_type("SLP_CIVIL", "N/A")]
    motor = [
        d.check_id for d in defects_for_filing_type("SLP_CIVIL", "Motor Vehical Act")
    ]
    assert none == ["D100"]
    assert na == ["D100"]
    assert motor == ["D100", "D101"]


def test_miscellaneous_application_overlay_from_special(monkeypatch) -> None:
    catalogue = Catalogue(
        catalogue_id="test",
        schema_version="1",
        catalogue_version="1",
        jurisdiction="Supreme Court of India",
        defects=[
            _defect("D100", "SLP (Civil)"),
            _defect("D101", "Miscellaneous Application"),
            _defect("D102", "Refiling Defects"),
        ],
    )
    monkeypatch.setattr(rules_mod, "get_catalogue", lambda: catalogue)
    monkeypatch.setenv("SCRUTINY_DEFECTS", "all")

    slp_none = [d.check_id for d in defects_for_filing_type("SLP_CIVIL")]
    slp_ma = [
        d.check_id
        for d in defects_for_filing_type("SLP_CIVIL", "Miscellaneous Application")
    ]
    slp_refile = [
        d.check_id for d in defects_for_filing_type("SLP_CIVIL", "Re-filing defect")
    ]
    ma_none = [d.check_id for d in defects_for_filing_type("MISCELLANEOUS_APPLICATION")]
    assert slp_none == ["D100"]
    assert slp_ma == ["D100", "D101"]
    assert slp_refile == ["D100", "D102"]
    assert ma_none == ["D101"]


def test_special_category_respects_case_type_allow_list(monkeypatch) -> None:
    monkeypatch.setenv("SCRUTINY_DEFECTS", "all")
    catalogue = rules_mod._load_file_catalogue()
    monkeypatch.setattr(rules_mod, "get_catalogue", lambda: catalogue)
    motor_ids = {
        d.check_id
        for d in catalogue.defects
        if d.special_category == "Motor Vehicle Act"
    }
    armed = {
        d.check_id
        for d in catalogue.defects
        if d.special_category == "Appeal (Armed Forces)"
    }
    civil_none = {d.check_id for d in defects_for_filing_type("SLP_CIVIL")}
    civil_motor = {
        d.check_id for d in defects_for_filing_type("SLP_CIVIL", "Motor Vehical Act")
    }
    criminal_motor = {
        d.check_id for d in defects_for_filing_type("SLP_CRIMINAL", "Motor Vehical Act")
    }
    appeal_none = {d.check_id for d in defects_for_filing_type("CIVIL_APPEAL")}
    appeal_armed = {
        d.check_id
        for d in defects_for_filing_type("CIVIL_APPEAL", "Appeal (Armed Forces)")
    }
    appeal_bail = {
        d.check_id
        for d in defects_for_filing_type(
            "CIVIL_APPEAL", "Bail Applications/Bail Matters"
        )
    }
    assert motor_ids
    assert motor_ids.isdisjoint(civil_none)
    assert motor_ids <= civil_motor
    assert motor_ids.isdisjoint(criminal_motor)
    assert armed
    assert armed.isdisjoint(appeal_none)
    assert armed <= appeal_armed
    assert "D-1" in appeal_armed
    assert "D-1" not in appeal_none
    bail = {
        d.check_id
        for d in catalogue.defects
        if d.special_category == "Bail Applications/Bail Matters"
    }
    assert bail.isdisjoint(appeal_bail)

    listed = special_categories_for_catalog()
    assert "Motor Vehical Act" in listed["SLP_CIVIL"]
    assert "Motor Vehical Act" not in listed["SLP_CRIMINAL"]
