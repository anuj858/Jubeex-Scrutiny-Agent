"""Front extract: the whole compiled filing, schema, and a null special category."""

from __future__ import annotations

from types import SimpleNamespace

import pymupdf
import pytest

from extraction_review.config import (
    FRONT_SPECIAL_CATEGORIES,
    ExtractConfig,
    FrontExtractRecord,
    LegalExtractRecord,
    front_special_category_description,
)
from extraction_review.extract_record import (
    application_front_record,
    finalize_front_extract,
    merge_dropped_party_schedule,
    s3_front_extract_document,
)
from extraction_review.process_file import FileEvent
from extraction_review.scrutiny.catalogue_db import special_category_names_from_rows
from extraction_review.split_upload import (
    build_extract_pack_markdown,
    build_front_extract_pack_markdown,
    build_front_extract_system_prompt,
    compiled_index_reuse,
    dump_source_book,
    front_extract_configuration,
    load_source_book,
)


@pytest.fixture(autouse=True)
def _stub_catalogue_special_categories(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "extraction_review.scrutiny.catalogue_db.fetch_special_category_names",
        lambda: list(FRONT_SPECIAL_CATEGORIES),
    )


def _pdf_bytes(page_count: int) -> bytes:
    document = pymupdf.open()
    try:
        for _ in range(page_count):
            document.new_page()
        return document.tobytes()
    finally:
        document.close()


def test_special_category_sits_beside_petition_type_on_the_front_schema_only() -> None:
    legal = list(LegalExtractRecord.model_json_schema()["properties"])
    assert "special_category" not in legal
    front = front_extract_configuration(
        ExtractConfig.model_construct(data_schema={}, product_type="extract_v2")
    )
    props = list(front["data_schema"]["properties"])
    assert props.index("special_category") == props.index("petition_type") + 1
    assert "special_category" in FrontExtractRecord.model_fields
    assert "special_category" not in LegalExtractRecord.model_fields
    prompt = build_front_extract_system_prompt()
    assert "Compiled filing" in prompt
    assert "Search every page" in prompt
    assert "petition_date" in prompt
    assert "special_category" in prompt
    assert "Look for:" in prompt
    assert "before Versus" in prompt
    assert "Do not repeat a petitioner" in prompt
    assert "substantively applicable" in prompt
    assert "up to 3" in prompt
    assert "Tax Matters" in prompt
    assert "Matters involving/pertaining to minors" in prompt
    assert "stay null" not in prompt
    description = front["data_schema"]["properties"]["special_category"]["description"]
    assert description.startswith("Identify applicable special categories")
    assert "MACT matter" in description
    assert "does not arise under the Act" in description
    assert "listing proforma" in description
    assert "Bail Applications/Bail Matters" in description
    guided = front_special_category_description(
        [*FRONT_SPECIAL_CATEGORIES, "Interlocutory Applications", "Motor Vehical Act"]
    )
    assert "separately filed application" in guided
    assert "index, checklist, or case history" in guided
    assert guided.index("Motor Vehical Act:") > 0
    assert "configuration_id" not in front
    legal_party = LegalExtractRecord.model_json_schema()["$defs"]["Party"]["properties"]
    front_party = front["data_schema"]["$defs"]["FrontParty"]["properties"]
    assert "age" not in legal_party
    assert "age" in front_party
    assert front["data_schema"]["properties"]["petitioners"]["items"]["$ref"].endswith(
        "/FrontParty"
    )


def test_front_pack_keeps_every_parsed_page() -> None:
    pages = {page: f"page {page} text" for page in range(1, 36)}
    labels = {page: ["Main Petition"] for page in range(1, 31)}
    normal = build_extract_pack_markdown(pages, labels, {"Main Petition"})
    front = build_front_extract_pack_markdown(pages)
    assert "page 20 text" not in normal
    assert "page 1 text" in front
    assert "page 20 text" in front
    assert "page 30 text" in front
    assert "## [Compiled filing] (p. 20)" in front
    assert "## [Compiled filing] (p. 31)" in front
    assert "## [Cover Page]" not in front
    assert "## [Opening pages]" not in front
    assert "page 35 text" in front
    assert "## [Closing pages]" not in front


def test_missing_special_category_stays_null_and_later_pages_stay_empty() -> None:
    payload = {
        "court": "Supreme Court of India",
        "petition_type": "Special Leave Petition (Civil)",
        "cause_title": {"formatted_title": "A VS B"},
        "special_category": "N/A",
        "petitioners": [],
        "respondents": [],
        "advocates_on_record": [{"name": "Ravi"}],
        "impugned_orders": [],
        "relief_sort": "Grant leave to appeal",
        "petition_date": "01.01.2024",
        "documents": [{"name": "Main Petition"}],
        "document_counts": {"processed": 1, "failed": 0},
    }
    done = finalize_front_extract(payload)
    keys = list(done)
    assert keys.index("special_category") == keys.index("petition_type") + 1
    assert done["special_category"] is None
    assert done["petition_type"] == "Special Leave Petition (Civil)"
    assert done["relief_sort"] == "Grant leave to appeal"
    assert done["petition_date"] == "01.01.2024"
    assert done["documents"] == []
    assert done["document_counts"] == {"processed": 0, "failed": 0}
    assert done["advocates_on_record"] == [{"name": "Ravi"}]


def test_application_record_keeps_only_the_fields_the_screen_saves() -> None:
    stored = application_front_record(
        {
            "court": "IN THE SUPREME COURT OF INDIA",
            "petition_type": "SPECIAL LEAVE PETITION (C)",
            "special_category": "Motor Vehical Act",
            "petition_date": "15.05.2025",
            "cause_title": {
                "formatted_title": "Bhoolan Chaudhary VS Soniya Devi and Ors.",
                "raw_text": "caption",
                "main_petitioner": "Bhoolan Chaudhary",
            },
            "relief_sort": "Grant leave",
            "schema_version": "1",
            "documents": [],
            "inconsistencies": {"items": []},
            "petitioners": [
                {
                    "serial": 1,
                    "kind": "INDIVIDUAL",
                    "name": "Bhoolan Chaudhary",
                    "relation": "S/o",
                    "guardian": "Rajaram",
                    "address": "Basti",
                    "is_primary": True,
                    "source_part": "Compiled filing",
                    "source_pages": [16],
                    "raw_text": "1. Bhoolan Chaudhary",
                    "confidence": "100%",
                    "city": None,
                }
            ],
            "respondents": [],
            "advocates_on_record": [
                {
                    "name": "ASWATHI M.K.",
                    "registration_number": "2498",
                    "email": "aswathimk99@gmail.com",
                    "mobile": "9650534530",
                    "raw_text": "footer",
                    "source_pages": [90],
                }
            ],
            "impugned_orders": [
                {
                    "case_number": "First Appeal from Order No.326 of 2025",
                    "order_date": "28.02.2025",
                    "Forum": "HIGH COURT OF ALLAHABAD",
                    "bench": "DINESH PATHAK, J.",
                    "raw_text": "order",
                    "source_pages": [15],
                }
            ],
        }
    )
    assert stored == {
        "court": "IN THE SUPREME COURT OF INDIA",
        "petition_type": "SPECIAL LEAVE PETITION (C)",
        "special_category": "Motor Vehical Act",
        "petition_date": "15.05.2025",
        "cause_title": {
            "formatted_title": "Bhoolan Chaudhary VS Soniya Devi and Ors.",
            "title": "Bhoolan Chaudhary VS Soniya Devi and Ors.",
            "main_petitioner": "Bhoolan Chaudhary",
        },
        "petitioners": [
            {
                "serial": 1,
                "kind": "INDIVIDUAL",
                "name": "Bhoolan Chaudhary",
                "relation": "S/o",
                "guardian": "Rajaram",
                "address": "Basti",
                "is_primary": True,
            }
        ],
        "respondents": [],
        "advocates_on_record": [
            {
                "name": "ASWATHI M.K.",
                "registration_number": "2498",
                "email": "aswathimk99@gmail.com",
                "mobile": "9650534530",
            }
        ],
        "impugned_orders": [
            {
                "case_number": "First Appeal from Order No.326 of 2025",
                "order_date": "28.02.2025",
                "Forum": "HIGH COURT OF ALLAHABAD",
                "bench": "DINESH PATHAK, J.",
            }
        ],
    }


def test_s3_extract_file_matches_the_review_record() -> None:
    stored = s3_front_extract_document(
        application_front_record(
            {
                "court": "IN THE SUPREME COURT OF INDIA",
                "petition_type": "SPECIAL LEAVE PETITION (C)",
                "cause_title": {"formatted_title": "A VS B"},
                "schema_version": "1",
                "petitioners": [{"name": "A", "source_pages": [1], "raw_text": "A"}],
                "respondents": [],
                "advocates_on_record": [],
                "impugned_orders": [],
            }
        ),
        filename="SLP (Civil) + MVA.pdf",
        filing_type="SLP_CIVIL",
    )
    assert list(stored) == [
        "filename",
        "filing_type",
        "status",
        "court",
        "petition_type",
        "cause_title",
        "petitioners",
        "respondents",
        "advocates_on_record",
        "impugned_orders",
    ]
    assert stored["filename"] == "SLP (Civil) + MVA.pdf"
    assert stored["status"] == "completed"
    assert stored["cause_title"] == {
        "formatted_title": "A VS B",
        "title": "A VS B",
        "main_petitioner": "A",
    }
    assert "formatted_title" not in stored
    assert "schema_version" not in stored
    assert "source_pages" not in stored["petitioners"][0]
    assert "config" not in stored
    assert "metadata" not in stored


@pytest.mark.timeout(2)
def test_front_extract_finishes_with_non_party_ocr_dot_leaders() -> None:
    dot_leader = "." * 256
    page = (
        "MEMO OF PARTIES\n"
        "Manoj Saini\n"
        "VERSUS\n"
        f"पुलिस थाना {dot_leader} पुलिस थाना गांधीनगर"
    )

    done = finalize_front_extract(
        {
            "petition_type": "Special Leave Petition (Civil)",
            "special_category": None,
            "petitioners": [],
            "respondents": [],
        },
        page_markdown={148: page},
    )

    assert done["petition_type"] == "Special Leave Petition (Civil)"


def test_chamber_line_phone_is_stored_on_the_advocate() -> None:
    """Ph. after the chamber PIN is the advocate's phone, not part of the place."""
    chamber = (
        "Chamber: 320, New Lawyers Chamber, C.K. Daphtary Block, "
        "Supreme Court, New Delhi -110001 Ph.: 23386175"
    )
    done = finalize_front_extract(
        {
            "advocates_on_record": [
                {"name": "Ravi", "office_address": chamber, "mobile": None}
            ]
        }
    )
    advocate = done["advocates_on_record"][0]
    assert advocate["mobile"] == "23386175"
    assert "23386175" not in advocate["office_address"]
    assert "110001" in advocate["office_address"]
    assert "320" in advocate["office_address"]


def test_vakalatnama_phone_and_address_fill_a_blank_advocate() -> None:
    done = finalize_front_extract(
        {
            "advocates_on_record": [
                {
                    "name": "IVAN",
                    "registration_number": "3232",
                    "email": "in.chambers@outlook.com",
                    "mobile": None,
                    "office_address": None,
                    "source_pages": [3, 11],
                }
            ]
        },
        page_markdown={
            131: """
            ## V A K A L A T N A M A
            I, RAJEEV RANJAN SINGH, r/o Village Piyan, Bihar 821108, appoint Mr. Ivan.
            **Ivan**
            **AOR Code: 3232**

            ## MEMO OF APPEARANCE
            To
            The Registrar,
            Supreme Court of India,
            New Delhi.
            Yours faithfully,
            **Ivan**
            **AOR Code: 3232**
            **T-19 (LGF) Green Park Extn.**
            **New Delhi 110016**
            **+91 9818155965**
            """,
        },
    )
    advocate = done["advocates_on_record"][0]
    assert advocate["mobile"] == "+91 9818155965"
    assert advocate["office_address"] == (
        "T-19 (LGF) Green Park Extn., New Delhi 110016"
    )
    assert "821108" not in advocate["office_address"]
    assert 131 in advocate["source_pages"]


def test_chamber_phone_is_read_from_the_page_when_the_address_omits_it() -> None:
    done = finalize_front_extract(
        {
            "advocates_on_record": [
                {
                    "name": "Ravi",
                    "office_address": (
                        "320, New Lawyers Chamber, C.K. Daphtary Block, "
                        "Supreme Court, New Delhi -110001"
                    ),
                }
            ]
        },
        page_markdown={
            35: (
                "Chamber: 320, New Lawyers Chamber, C.K. Daphtary Block,\n"
                "Supreme Court, New Delhi -110001 Ph.: 23386175"
            )
        },
    )
    assert done["advocates_on_record"][0]["mobile"] == "23386175"


_MEMO = """
MEMO OF PARTIES
IN THE MATTER OF:-
...Petitioner
Versus
...Respondents
Vinod Kumar Mittal
S/o Late Sh. Kanhaiya Lal Mittal
R/o -869, First Floor, New Rajinder
Nagar, Delhi-110060.
1. State NCT of Delhi
Through SHO PS Economic Offences Wing, New Delhi-110001.
2. Pawan Sachdeva
"""


def test_front_parties_come_from_the_memo_not_the_checklist() -> None:
    payload = {
        "petition_type": "SPECIAL LEAVE PETITION (CRL.)",
        "cause_title": {
            "formatted_title": "VINOD KUMAR MITTAL and Ors. VS STATE NCT OF DELHI and Ors."
        },
        "petitioners": [
            {"name": "1. VINOD KUMAR MITTAL"},
            {
                "name": (
                    "The Petition is barred by time and there is delay of days "
                    "in filing the same"
                )
            },
            {"name": "(a). Main Category classification: 14"},
            {"name": "Criminal Matters: Yes"},
            {"name": "Special Category (First Petitioner/appellant only): NA"},
        ],
        "respondents": [
            {"name": "STATE NCT OF DELHI"},
            {"name": "Learned counsel appearing on behalf of the petitioner submits that"},
            {"name": "The petition is dismissed and disposed of"},
            {"name": "Pending applications, if any, also stand disposed of"},
        ],
    }
    done = finalize_front_extract(payload, page_markdown={338: _MEMO})
    assert [party["name"] for party in done["petitioners"]] == ["Vinod Kumar Mittal"]
    assert [party["name"] for party in done["respondents"]] == [
        "State NCT of Delhi",
        "Pawan Sachdeva",
    ]
    assert done["cause_title"]["formatted_title"] == (
        "Vinod Kumar Mittal VS State NCT of Delhi and Anr."
    )


def test_front_parties_extracted_from_multipage_position_of_parties_table() -> None:
    p27 = """
    <table><tr><th></th><th colspan="3"><u>POSITION OF PARTIES</u></th></tr>
    <tr><th><u>IN THE MATTER</u><br /><u>OF</u></th><th><u>TRIAL COURT</u></th><th><u>HIGH COURT</u></th><th><u>IN THIS COURT</u></th></tr>
    <tr><td>1. Sathish<br /><br />S/o Samuthirapndi<br />South Mavadi,<br />Mavadi post<br />Tirunelveli District<br />Tamil Nadu.<br /><br /><strong>Presently residing at::</strong><br />435, Keela Mavadi,<br />Malaiadiputhur<br />Panchayat,<br />Tirunelveli, T.N.</td><td>Accused No. 1</td><td>Respondent No<br /><br />2</td><td>Appellant</td></tr>
    <tr><td></td><td><u>VERSUS</u></td><td></td><td></td></tr></table>
    """
    p28 = """
    <table><tr><td>1. The state rep by inspector of police, Eruvadi Police station, Tirunelveli District Tamilnadu state Crime No.156/2012</td><td>Complainant</td><td>1<sup>st</sup> respondent</td><td>Contesting respondent No.2</td></tr>
    <tr><td>2. Chandra W/o Ramar South Mavadi Mavadi Post Tirunelveli District Defecto THE HUMBLE APPEAL OF</td><td>Defecto Complainant</td><td>Appellant</td><td>Contesting Respondent No.1</td></tr></table>
    **TO,**
    **THE HON'BLE CHIEF JUSTICE OF INDIA**
    **MOST RESPECTFULLY SHOWETH:**
    """
    payload = {
        "petition_type": "CRIMINAL APPEAL",
        "cause_title": {"formatted_title": "Sathish VS State rep. by The Inspector of police"},
        "petitioners": [{"name": "Sathish"}],
        "respondents": [{"name": "State rep. by The Inspector of police"}],
    }
    done = finalize_front_extract(payload, page_markdown={27: p27, 28: p28})
    assert len(done["petitioners"]) == 1
    pet = done["petitioners"][0]
    assert pet["name"] == "Sathish"
    assert pet["relation"] == "S/o"
    assert pet["guardian"] == "Samuthirapndi"
    assert "South Mavadi" in pet["address"]
    assert "435" in pet["address"]

    assert len(done["respondents"]) == 2
    r1 = done["respondents"][0]
    assert "state rep" in r1["name"].lower()
    assert "inspector of police" in r1["name"].lower()
    assert "Eruvadi" in r1["address"]
    assert r1["acting_through"] == "inspector of police"

    r2 = done["respondents"][1]
    assert r2["name"] == "Chandra"
    assert r2["relation"] == "W/o"
    assert r2["guardian"] == "Ramar"
    assert "South Mavadi" in r2["address"]
    assert r2["address"].rstrip(" .").endswith("Tirunelveli District")
    assert "HUMBLE" not in r2["address"]
    assert done["cause_title"]["formatted_title"] == "Sathish VS The state rep by inspector of police and Anr."


def test_front_party_name_drops_parse_markup_and_the_list_number() -> None:
    done = finalize_front_extract(
        {
            "petition_type": "SPECIAL LEAVE PETITION (CIVIL)",
            "cause_title": {
                "formatted_title": (
                    "**2. JITENDER KUMAR PURI** VS SUNDER LAL GUPTA and Ors."
                )
            },
            "petitioners": [{"name": "**2. JITENDER KUMAR PURI**"}],
            "respondents": [
                {"name": "SUNDER LAL GUPTA"},
                {"name": "**3. ANOTHER PERSON**"},
                {"name": "4. THIRD PERSON"},
            ],
        }
    )
    assert done["petitioners"][0]["name"] == "JITENDER KUMAR PURI"
    assert [party["name"] for party in done["respondents"]] == [
        "SUNDER LAL GUPTA",
        "ANOTHER PERSON",
        "THIRD PERSON",
    ]
    assert done["cause_title"]["formatted_title"] == (
        "JITENDER KUMAR PURI VS SUNDER LAL GUPTA and Ors."
    )


def test_wrapped_party_block_keeps_the_second_petitioner_and_the_address() -> None:
    page = """
    IN THE SUPREME COURT OF INDIA
    SPECIAL LEAVE PETITION (C) NO. OF 2026
    BETWEEN:
    Anoop
    Kumar
    @
    Anup
    Kumar
    S/o Ragya Parsad
    R/o 28 behind Lawrence road
    hotel, Lawrence Road, Amritsar.
    Rajeev Lakhanpal
    S/o Naranjan Dass
    R/o 28 behind Lawrence road
    hotel, Lawrence Road, Amritsar.
    Petitioner No. 1
    Petitioner No. 2
    VERSUS
    Gautam Khanna
    Registered Address at
    IFFCO House, 2 & 3 Floor
    34, Nehru Place
    New Delhi- 110019
    Respondent No. 1
    """
    high_court = """
    IN THE HON'BLE HIGH COURT OF PUNJAB AND HARYANA AT CHANDIGARH
    MEMO OF PARTIES
    1. Anoop Kumar @ Anup Kumar, aged 56 years, son of Ragya Parsad resident of somewhere
    VERSUS
    1. Mr Gautam Khanna resident of House No. A-432 Ranjeet Avenue Amritsar.
    """
    done = finalize_front_extract(
        {
            "petition_type": "SPECIAL LEAVE PETITION (CIVIL)",
            "cause_title": {"formatted_title": "Anoop Kumar @ Anup Kumar & Anr. VS Gautam Khanna"},
            "petitioners": [{"name": "Anoop Kumar @ Anup Kumar"}],
            "respondents": [{"name": "Gautam Khanna"}],
        },
        page_markdown={1: "Anoop Kumar & Anr.\nVersus\nGautam Khanna", 20: page, 33: high_court},
    )
    assert [party["name"] for party in done["petitioners"]] == [
        "Anoop Kumar @ Anup Kumar",
        "Rajeev Lakhanpal",
    ]
    assert done["petitioners"][1]["relation"] == "S/o"
    assert "Lawrence Road" in done["petitioners"][1]["address"]
    assert 20 in done["petitioners"][1]["source_pages"]
    assert "Rajeev" not in done["petitioners"][0]["address"]
    assert "Nehru Place" in done["respondents"][0]["address"]
    assert "110019" in done["respondents"][0]["address"]
    assert 20 in done["respondents"][0]["source_pages"]


def test_same_person_spelled_two_ways_is_one_petitioner() -> None:
    done = finalize_front_extract(
        {
            "petition_type": "SPECIAL LEAVE PETITION (CIVIL)",
            "cause_title": {"main_petitioner": "Anoop Kumar @ Anup Kumar"},
            "petitioners": [
                {
                    "name": "Anoop Kumar @ Anup Kumar",
                    "relation": "S/o",
                    "guardian": "Ragya Parsad",
                },
                {
                    "name": "Rajiv Lakhanpal",
                    "relation": "son of",
                    "guardian": "Naranjan Dass",
                    "address": "a shop at Kucha Tai Khana",
                },
                {
                    "name": "Rajeev Lakhanpal",
                    "relation": "S/o",
                    "guardian": "Naranjan Dass",
                    "address": "R/o 28 behind Lawrence Road, Amritsar",
                    "source_pages": [20],
                },
            ],
            "respondents": [
                {
                    "name": "Gautam Khanna",
                    "address": "IFFCO House, 2 &x26; 3 Floor, Nehru Place THE HON'BLE THE",
                },
                {"name": "2025 passed by the", "source_pages": [3]},
            ],
        }
    )
    assert [party["name"] for party in done["petitioners"]] == [
        "Anoop Kumar @ Anup Kumar",
        "Rajeev Lakhanpal",
    ]
    assert done["petitioners"][1]["relation"] == "S/o"
    assert [party["name"] for party in done["respondents"]] == ["Gautam Khanna"]
    assert done["respondents"][0]["address"] == (
        "IFFCO House, 2 & 3 Floor, Nehru Place"
    )
    assert done["cause_title"]["formatted_title"] == (
        "Anoop Kumar @ Anup Kumar and Anr. VS Gautam Khanna"
    )


def test_petition_date_after_prayer_skips_the_page_number() -> None:
    pages = {
        5: "OFFICE REPORT ON LIMITATION\nDated: 01.01.2020",
        27: (
            "MAIN PRAYER:\n"
            "In the circumstances stated above, the Petitioners pray that this\n"
            "Hon'ble Court may be pleased to grant leave.\n"
            "Dated:\n"
            "14\n"
            "02.03.2026\n"
        ),
    }
    done = finalize_front_extract(
        {"petition_type": "SPECIAL LEAVE PETITION (CIVIL)", "petition_date": None},
        page_markdown=pages,
    )
    assert done["petition_date"] == "02.03.2026"


def test_refilling_delay_is_kept_with_the_other_categories() -> None:
    done = finalize_front_extract(
        {
            "special_category": (
                "Interlocutory Applications, Bail Applications/Bail Matters"
            )
        },
        page_markdown={
            4: (
                "INDEX\n"
                "I.A. No. of 2025 APPLICATION FOR CONDONATION OF DELAY IN RE-FILING\n"
            ),
            7: (
                "IN THE MATTER OF:\n"
                "OFFICE REPORT ON LIMITATION\n"
                "2. There is a delay of 9 days in filing the same.\n"
                "3. There is delay of 25 days in refilling the petition and application "
                "for condonation of 25 days delay in refilling has been filed.\n"
            ),
        },
    )
    assert done["special_category"] == (
        "Bail Applications/Bail Matters, Re-filing defect"
    )
    first_filing = finalize_front_extract(
        {"special_category": "Bail Applications/Bail Matters"},
        page_markdown={
            7: (
                "OFFICE REPORT ON LIMITATION\n"
                "There is a delay of 9 days in filing the same.\n"
            )
        },
    )
    assert first_filing["special_category"] == "Bail Applications/Bail Matters"


def test_printed_special_category_is_kept() -> None:
    done = finalize_front_extract(
        {
            "petition_type": "Writ Petition (Civil)",
            "special_category": "Tax Matters",
        }
    )
    assert done["special_category"] == "Tax Matters"


def test_unknown_special_category_and_blank_markers_stay_null() -> None:
    catch_all = finalize_front_extract(
        {
            "special_category": (
                "Any matter arising out of Civil suit/proceedings, "
                "which is not covered in any of the above categories"
            )
        }
    )
    blank = finalize_front_extract({"special_category": "N/A"})
    assert catch_all["special_category"] is None
    assert blank["special_category"] is None


def test_motor_vehicles_act_alias_and_three_category_cap() -> None:
    alias = finalize_front_extract(
        {"special_category": "Motor Vehicles Act, 1988"}
    )
    capped = finalize_front_extract(
        {
            "special_category": (
                "Tax Matters, Eviction Matters, PIL, "
                "Bail Applications/Bail Matters"
            )
        }
    )
    assert alias["special_category"] == "Motor Vehicle Act"
    assert capped["special_category"] == "Tax Matters, Eviction Matters, PIL"


def test_listing_proforma_tax_row_is_not_a_special_category() -> None:
    done = finalize_front_extract(
        {"special_category": None},
        page_markdown={
            3: "9. Tax Matters: State the tax effect: N.A.\n10. Special Category (Petitioner only): N.A."
        },
    )
    assert done["special_category"] is None


def test_plain_petition_has_no_special_category() -> None:
    """A review or transfer petition with no named category stays null."""
    done = finalize_front_extract(
        {
            "petition_type": "REVIEW PETITION (CIVIL)",
            "special_category": None,
        },
        page_markdown={
            8: (
                "SYNOPSIS\n"
                "The petitioners seek review of the judgment dated 09.03.2022.\n"
            ),
            17: (
                "REVIEW PETITION (CIVIL) NO. 572 OF 2022\n"
                "PETITION UNDER ARTICLE 137 OF THE CONSTITUTION OF INDIA\n"
                "MOST RESPECTFULLY SHOWETH:\n"
                "1. That the petitioners are residents of Delhi.\n"
            ),
            18: (
                "TRANSFER PETITION (CIVIL) NO. 12 OF 2024\n"
                "MAIN PETITION\n"
                "The petitioner seeks transfer of the suit.\n"
            ),
        },
    )
    assert done["special_category"] is None


def test_cause_title_table_keeps_each_person_on_one_side() -> None:
    done = finalize_front_extract(
        {
            "petition_type": "SPECIAL LEAVE PETITION (C)",
            "petitioners": [
                {"name": "| Anoop Kumar @ Anup Kumar"},
                {"name": "| Rajeev Lakhanpal"},
                {"name": "| Gautam Khanna"},
            ],
            "respondents": [
                {"name": "| Anoop Kumar @ Anup Kumar"},
                {"name": "| Rajeev Lakhanpal"},
                {"name": "| Gautam Khanna"},
            ],
        },
        page_markdown={
            20: """
            IN THE SUPREME COURT OF INDIA
            BETWEEN:
            | | IN THE HIGH COURT | IN THIS HON'BLE COURT |
            | --- | --- | --- |
            | Anoop Kumar @ Anup Kumar<br/>S/o Ragya Parsad<br/>R/o 28 behind Lawrence road hotel, Lawrence Road, Amritsar. | Petitioner No. 1 | Petitioner No. 1 |
            | Rajeev Lakhanpal<br/>S/o Naranjan Dass<br/>R/o 28 behind Lawrence road hotel, Lawrence Road, Amritsar. | Petitioner No. 2 | Petitioner No. 2 |
            | VERSUS | | |
            | Gautam Khanna<br/>Registered Address at<br/>IFFCO House, 34, Nehru Place, New Delhi- 110019 | Respondent No. 1 | Respondent No. 1 |
            MOST RESPECTFULLY SHOWETH:
            """,
        },
    )
    assert [party["name"] for party in done["petitioners"]] == [
        "Anoop Kumar @ Anup Kumar",
        "Rajeev Lakhanpal",
    ]
    assert [party["name"] for party in done["respondents"]] == ["Gautam Khanna"]
    assert done["petitioners"][0]["relation"] == "S/o"
    assert "Lawrence Road" in done["petitioners"][0]["address"]
    assert "|" not in done["petitioners"][0]["name"]
    assert done["cause_title"]["formatted_title"].startswith("Anoop Kumar @ Anup Kumar and Anr. VS")


def test_high_court_memo_does_not_replace_the_supreme_court_parties() -> None:
    done = finalize_front_extract(
        {
            "petition_type": "SPECIAL LEAVE PETITION (CIVIL)",
            "petitioners": [{"name": "Col. Pawan Kumar Gopinath Sharma"}],
            "respondents": [
                {"name": "K.D.R. Farms Co-op Housing Society Ltd"},
                {"name": "Rajendra Madhukarrao Kulkarni"},
            ],
        },
        page_markdown={
            104: """
            IN THE SUPREME COURT OF INDIA
            IN THE MATTER OF:
            COL. PAWAN KUMAR GOPINATH SHARMA ......PETITIONER
            VERSUS
            K.D.R. FARMS CO OP HOUSING SOCIETY LTD ....RESPONDENT
            """,
            107: """
            HON'BLE HIGH COURT OF JUDICATURE OF BOMBAY
            MEMO OF PARTIES BEFORE THE HIGH COURT
            1. K.D.R. Farms Co. op Housing Society Ltd., Gut No. 79, Sharnaur, Aurangabad ...PETITIONER 1
            VERSUS
            1. The State of Maharashtra, Mantralaya, Mumbai ...Respondent No. 1
            """,
        },
    )
    assert done["petitioners"][0]["name"].casefold() == "col. pawan kumar gopinath sharma"
    names = [party["name"].casefold() for party in done["respondents"]]
    assert names[0].startswith("k.d.r. farms")
    assert "rajendra madhukarrao kulkarni" in names
    assert all("state of maharashtra" not in name for name in names)


def test_fir_form_and_index_do_not_replace_the_cause_title() -> None:
    done = finalize_front_extract(
        {
            "petition_type": "SPECIAL LEAVE PETITION (CRL.)",
            "cause_title": {
                "raw_text": (
                    "VINOD KUMAR MITTAL ...PETITIONER -VERSUS- "
                    "STATE NCT OF DELHI AND ANR. ...RESPONDENTS"
                )
            },
            "petitioners": [{"name": "VINOD KUMAR MITTAL"}],
            "respondents": [{"name": "STATE NCT OF DELHI"}],
        },
        page_markdown={
            31: """
            FIR DETAILS
            1. Diary No. /2025
            2. Date of Lodgement of FIR/Complaint 13.11.2020
            3. Police Station address with State P.S Economic Offences Wing
            4. Date of filing of Charge sheet/challan NA
            """,
            32: """
            IN THE SUPREME COURT OF INDIA
            IN THE MATTER OF:-
            VINOD KUMAR MITTAL PETITIONER (S)
            VERSUS
            STATE NCT OF DELHI AND ANR. RESPONDENT (S)
            INDEX OF FILING
            1. SYNOPSIS & LIST OF DATES
            2. IMPUGNED JUDGMENT
            3. APPENDIX
            The Hon'ble High Court issued notice to Respondent No.2 in the matter.
            """,
        },
    )
    assert [party["name"] for party in done["petitioners"]] == ["VINOD KUMAR MITTAL"]
    assert [party["name"] for party in done["respondents"]] == ["STATE NCT OF DELHI"]


def test_application_sentences_are_not_party_names() -> None:
    done = finalize_front_extract(
        {"petition_type": "SPECIAL LEAVE PETITION (CIVIL)"},
        page_markdown={
            91: """
            IN THE SUPREME COURT OF INDIA
            IN THE MATTER OF: -
            BHOOLAN CHAUDHARY ...PETITIONER
            -VERSUS-
            SONIYA DEVI & ORS. ...RESPONDENTS
            I. A. NO. OF 2025
            IN
            1. The present Leave Petition under Article 136 of the Constitution of India.
            MOST RESPECTFULLY SHOWETH:
            """,
            92: "5. The present application is made bonafide in the interest of justice.\n",
        },
    )
    assert [party["name"] for party in done["petitioners"]] == ["BHOOLAN CHAUDHARY"]
    assert [party["name"] for party in done["respondents"]] == ["SONIYA DEVI"]
    assert not done["respondents"][0].get("address")
    assert done["cause_title"]["main_petitioner"] != done["cause_title"]["main_respondent"]


def test_bail_application_in_the_impugned_order_is_a_special_category() -> None:
    done = finalize_front_extract(
        {
            "petition_type": "SPECIAL LEAVE PETITION (CRL.)",
            "special_category": None,
            "impugned_orders": [
                {
                    "case_number": "Misc. Criminal case No. 28663 of 2026",
                    "raw_text": (
                        "Arising from the impugned Judgment and final order dated "
                        "03.08.2026 passed by the Hon'ble High Court of Madhya Pradesh "
                        "at Jabalpur in Bail Application No.- Misc. Criminal case No. "
                        "28663 of 2026"
                    ),
                }
            ],
        },
        page_markdown={
            4: (
                "SYNOPSIS\n"
                "The petitioner seeks leave against the order refusing bail.\n"
                "In a petition (PIL) filed under clause (d) of Rule 12(1), "
                "the petitioner has disclosed the facts in the Public Interest Litigation. | NA\n"
            ),
            9: (
                "LISTING PROFORMA\n"
                "Whether any bail application was preferred earlier and decision thereupon: N.A.\n"
            ),
        },
    )
    assert done["special_category"] == "Bail Applications/Bail Matters"


def test_public_interest_litigation_on_the_main_petition_is_pil() -> None:
    done = finalize_front_extract(
        {"petition_type": "WRIT PETITION (CIVIL)", "special_category": None},
        page_markdown={
            12: (
                "IN THE SUPREME COURT OF INDIA\n"
                "CIVIL WRIT PETITION NO. OF 2024\n"
                "(UNDER ARTICLE 32 OF THE CONSTITUTION OF INDIA)\n"
                "(PUBLIC INTEREST LITIGATION)\n"
                "IN THE MATTER OF:\n"
                "Alakh Pandey\n"
            ),
        },
    )
    assert done["special_category"] == "PIL"


def test_aadhaar_line_is_not_the_petitioner_name() -> None:
    done = finalize_front_extract(
        {
            "petition_type": "WRIT PETITION (CIVIL)",
            "special_category": None,
            "cause_title": {"formatted_title": "Aadhaar No VS National Testing Agency and Anr."},
            "petitioners": [{"name": "Aadhaar No"}],
            "respondents": [{"name": "National Testing Agency"}],
        },
        page_markdown={
            12: """
            IN THE SUPREME COURT OF INDIA
            CIVIL WRIT PETITION NO. OF 2024
            (UNDER ARTICLE 32 OF THE CONSTITUTION OF INDIA)
            (PUBLIC INTEREST LITIGATION)
            IN THE MATTER OF:
            Alakh Pandey
            Aadhaar No. 8562 7987 8438
            S/o Satish Kumar Pandey
            Aged About 32 years
            R/o R K 27, Kalindipuram, Allahabad,
            Uttar Pradesh- 211011
            Email: neet24@singhania.com
            Mob: 9891829172
            ..........Petitioner
            Versus
            1. National Testing Agency
            Through Director General
            First Floor, NSIC-MDBP Building,
            Okhla Industrial Estate, New Delhi,
            Delhi 110020.
            2. Ministry of Education
            Through Secretary,
            Dr Rajendra Prasad Rd, Rajpath Area,
            Windsor Place, New Delhi, Delhi 110001
            ..........Respondents
            """,
        },
    )
    assert [party["name"] for party in done["petitioners"]] == ["Alakh Pandey"]
    petitioner = done["petitioners"][0]
    assert petitioner["relation"] == "S/o"
    assert petitioner["guardian"] == "Satish Kumar Pandey"
    assert petitioner["age"] == "32 years"
    assert "Kalindipuram" in petitioner["address"]
    assert "Aadhaar" not in petitioner["address"]
    assert "neet24" not in petitioner["address"].lower()
    assert done["cause_title"]["formatted_title"].startswith("Alakh Pandey VS")
    assert [party["name"] for party in done["respondents"]] == [
        "National Testing Agency",
        "Ministry of Education",
    ]


def test_model_category_is_kept_and_rewritten_to_the_database_spelling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "extraction_review.scrutiny.catalogue_db.fetch_special_category_names",
        lambda: ["TAX MATTERS", "Eviction Matters"],
    )
    kept = finalize_front_extract(
        {"special_category": "Tax Matters"},
        page_markdown={
            8: "SYNOPSIS\nThe petitioners seek review of the judgment dated 09.03.2022.\n",
        },
    )
    review = finalize_front_extract({"special_category": "flag for human review"})
    assert kept["special_category"] == "TAX MATTERS"
    assert review["special_category"] is None


def test_catalogue_rows_keep_active_names_in_display_order() -> None:
    names = special_category_names_from_rows(
        [
            {
                "special_category": "Miscellaneous Application",
                "is_active": False,
                "display_order": 1,
            },
            {
                "special_category": "Tax Matters",
                "is_active": True,
                "display_order": 3,
            },
            {
                "special_category": "Tax Matters",
                "is_active": True,
                "display_order": 3,
            },
            {
                "special_category": "Eviction Matters",
                "is_active": True,
                "display_order": 2,
            },
        ],
        ["special_category", "is_active", "display_order"],
    )
    assert names == ["Eviction Matters", "Tax Matters"]


def test_tax_and_eviction_orders_map_to_the_catalogue_names() -> None:
    tax = finalize_front_extract(
        {
            "special_category": None,
            "impugned_orders": [
                {
                    "raw_text": (
                        "Arising from the impugned order dated 01.02.2024 "
                        "passed in Tax Appeal No. 18 of 2023"
                    )
                }
            ],
        }
    )
    eviction = finalize_front_extract(
        {
            "special_category": None,
            "impugned_orders": [
                {
                    "case_number": "Eviction Petition No. 44 of 2021",
                    "raw_text": "order of eviction dated 14.05.2022",
                }
            ],
        }
    )
    demolition = finalize_front_extract(
        {
            "special_category": None,
            "impugned_orders": [{"raw_text": "Demolition Order dated 11.11.2022"}],
        }
    )
    passing = finalize_front_extract(
        {"special_category": None},
        page_markdown={
            4: "SYNOPSIS\nThe tenant paid the tax and feared eviction from the shop.\n",
        },
    )
    old_act = finalize_front_extract(
        {"special_category": "Consumer Protection Act, 1986"}
    )
    assert tax["special_category"] == "Tax Matters"
    assert eviction["special_category"] == "Eviction Matters"
    assert demolition["special_category"] == "Demolition Matters"
    assert passing["special_category"] is None
    assert old_act["special_category"] is None


def test_synopsis_tax_matters_fills_an_empty_special_category() -> None:
    done = finalize_front_extract(
        {"special_category": "N/A"},
        page_markdown={
            2: "Index\nSynopsis .......... 4\nMain Petition .......... 8",
            4: "SYNOPSIS\nThis Special Leave Petition arises out of tax matters.",
        },
    )
    assert done["special_category"] == "Tax Matters"


@pytest.mark.asyncio
async def test_extract_front_parses_the_compiled_pdf_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from extraction_review.process_file import _run_extract_front

    captured: dict[str, object] = {}
    parsed: dict[str, object] = {}

    async def fake_load(*_args: object, **_kwargs: object) -> bytes:
        return _pdf_bytes(45)

    async def fake_parse(_client: object, **kwargs: object) -> tuple:
        parsed.update(kwargs)
        return (
            "pjb-book",
            {1: "page one", 45: "last page"},
            {1: {"items": []}},
            {1: {"words": []}},
            {"product": "parse", "job_id": "pjb-book", "credits": 1.0},
        )

    async def fake_extract(_ctx: object, **kwargs: object) -> str:
        captured.update(kwargs)
        return "agd-front"

    monkeypatch.setattr(
        "extraction_review.process_file._load_bundle_pdf",
        fake_load,
    )
    monkeypatch.setattr(
        "extraction_review.process_file._parse_compiled_book",
        fake_parse,
    )
    monkeypatch.setattr(
        "extraction_review.process_file._extract_sliced_parts",
        fake_extract,
    )
    event = FileEvent(
        job_type="extract_front",
        filing_type="SLP_CIVIL",
        special_category="Tax Matters",
        documents=[
            {
                "name": "compiled.pdf",
                "file_id": "dfl-full",
                "download_url": "https://example.com/compiled.pdf",
            }
        ],
    )
    result = await _run_extract_front(
        event,
        ctx=SimpleNamespace(write_event_to_stream=lambda _event: None),
        client=object(),
    )
    assert parsed["file_id"] == "dfl-full"
    assert captured["front_extract"] is True
    assert captured["skip_index"] is True
    assert captured["parse_scope"] == "supplied"
    assert captured["special_category"] is None
    assert captured["court"] is None
    assert captured["source_parse_job_id"] == "pjb-book"
    assert captured["reuse_parse_job_ids"] == {"petition": "pjb-book"}
    pages = captured["reuse_pages_by_slot"]
    assert pages["petition"]["1"] == "page one"
    assert pages["petition"]["45"] == "last page"
    parts = captured["parts"]
    assert parts[0].file_id == "dfl-full"
    assert result.agent_data_id == "agd-front"
    assert result.source_parse_job_id == "pjb-book"
    assert result.parsed_slots == ["fullpetition"]
    assert len(event.documents) == 1
    assert result.job_type == "extract_front"


def test_defect_file_001_parties_come_from_the_current_court_column() -> None:
    """Pages 15-18 are the petition opening. The High Court memo is not the party list."""
    opening = 'IN THE SUPREME COURT OF INDIA \n[ORDER XXI RULE 3(1)(A)] \nCIVIL APPELLATE JURISDICTION \n(Under Article 136 of Constitution of India) \nSPECIAL LEAVE PETITION (Civil)NO.         \n OF 2025 \nWITH PRAYER FOR INTERIM RELIEF \nIN THE \nMATTER OF \nBEFORE HIGH \nCOURT \nBEFORE \nSUPREME \nCOURT \n1.Col. \nPawan \nKumar \nGopinath \nSharma, \ns/o \nGopinath \nSharma, \nIndian Jew\nRespondent No.  \nPetitioner  \nVersus \n1. K.D.R. Farms Co.\nop Housing Society\nLtd., Gut No. 79,\nSharnaur,\nAurangabad,\nDistrict\nAurangabad,\nthrough \nits\nChairman\nPetitioner No.  \nRespondent No.  \n2. Rajendra\nMadhukarrao\nKulkarni, age 52\nyears, occupation\nBusiness, \nr/o\nK.D.R. Farms Co.\nop. \nHousing\nSociety Ltd. Gut\nNo. 79, Sharnuar,\nAurangabad\nPetitioner No.  \nRespondent No. \n13\n\n3. The \nState \nof\nMaharashtra,\nthrough \nits \nSecretary, \nDepartment \nof \nCooperation \nand \nTextile, \nMantralaya, \nMumbai \nRespondent No.  \nRespondent No. \n4. The\nHon’ble\nMinister Cooperation,\nthrough Principal\nSecretary (Cooperation\nand Marketing),\nGovernment of\nMaharashtra,\nMantralaya, Mumbai,\nRespondent No.  \nRespondent No. \n5. The \nDivisional\nJoint \nRegistrar,\nCooperative\nSocieties,\nAurangabad\nDivision, \nhaving\nOffice at Adalat\nRoad, District and\ncity Aurangabad\nRespondent No. \nRespondent No.  \n6. The Taluka Dy.\nRegistrar,\nCooperative\nSocieties,\nAurangabad,\nTaluka and District\nAurangabad\nRespondent No. \nRespondent No.  \n7. Raibham \ns/o\nMithuji \nMohade,\nage \n68 \nyears,\nRespondent No.  \nRespondent No. \n14\n\noccupation Retired, \nr/o Plot no. \n25, \nK.D.R. Farms,\nSharnaur,\nAurangabad\n8. Colonel Vitthal s/o\nPitamber \nChitte,\nAge \n55 \nyears,\noccupation\nService, r/o Plot\nNo. \n35, \nK.D.R.\nFarms, Sharnapur,\nDistrict and city\nAurangabad\nRespondent No. \nRespondent No.  \n9. Mrs. Chandrakala,\nw.o \nKisanrao\nDeshmukh, age 61\nyears, occupation\nService, r/o Plot\nNo. \n59, \nK.D.R.\nFarms, \nSharnaur,\nAurangabad,\nDistrict\nAurangabad\nRespondent No.  \nRespondent No. \n10. Mr. \nPratap, \ns/o\nHaridas \nDhopte,\nRespondent No. \nRespondent No.  \n15\n\nAurangabad – 431 \n210 \nTO, \nTHE HON’BLE THE CHIEF JUSTICE OF INDIA AND \nHIS COMPANION JUSTICES OF THE HON’BLE \nSUPREME COURT OF INDIA. \nMOST RESPECTFULLY SHOWETH:'
    high_court_memo = 'HON’BLE HIGH COURT OF JUDICATURE OF BOMBAY \nBENCH AT AURANGABAD \nWRIT PETITION NO. 12255 OF 2015 \nMEMO OF PARTIES BEFORE THE HIGH COURT \n1. K.D.R. Farms Co. op Housing Society Ltd.,\nGut No. 79, Sharnaur, Aurangabad,\nDistrict Aurangabad, through its Chairman.\n…PETITIONER 1 \n2. Rajendra Madhukarrao Kulkarni, age 52 years,\noccupation Business, r/o K.D.R. Farms\nCo. op. Housing Society Ltd.\nGut No. 79, Sharnuar, Aurangabad\n …Petitioner 2 \nVERSUS \n1. The State of Maharashtra,\nthrough its Secretary,\nDepartment of Cooperation and Textile,\nMantralaya, Mumbai\n…Respondent No. 1 \n2. The Hon’ble Minister for Cooperation,\nGovernment of Maharashtra,\nMantralaya, Mumbai\n…Respondent No.2 \n3. The Divisional Joint Registrar,\nCooperative Societies,\nAurangabad Division,\nhaving Office at Adalat Road,\nDistrict and city Aurangabad\n…Respondent No. 3 \n4. The Taluka Dy. Registrar,\nCooperative Societies, Aurangabad,\nTaluka and District Aurangabad           …Respondent No. 4 \n5. Col. Pawan Kumar Sharma,\n105\n\ns/o Gopinath Sharma,  \nr/o Plot No. 6, K.D.R. Farms, \n Sharnapur \n             …Respondent No. 5 \n6. Raibham\ns/o Mithuji Mohade, age 68 years,\noccupation Retired,\nr/o Plot no. 25, K.D.R. Farms,\nSharnaur, Aurangabad\n …Respondent No. 6 \n7. Colonel Vitthal\ns/o Pitamber Chitte,\nAge 55 years, occupation Service,\nr/o Plot No. 35, K.D.R. Farms,\nSharnapur, District and city Aurangabad       …Respondent No. 7\n8. Mrs. Chandrakala,\nw.o Kisanrao Deshmukh, age 61 years,\noccupation Service,\nr/o Plot No. 59, K.D.R. Farms,\nSharnaur, Aurangabad, District Aurangabad       …Respondent No.8\n9. Mr. Pratap,\ns/o Haridas Dhopte, age 42 years,\noccupation Service,\nc/o Excelize Software Pvt. Ltd.,\nT-25, Block C and D, M.I.D.C. Chikalthana,       …Respondent No. 9\n106\n'
    done = finalize_front_extract(
        {
            "petitioners": [
                {"serial": 1, "name": "K.D.R. Farms Co-op Housing Society Ltd"},
                {"serial": 2, "name": "Rajendra Madhukarrao Kulkarni"},
            ],
            "respondents": [{"serial": 1, "name": "Col. Pawan Kumar Sharma"}],
            "cause_title": {},
        },
        page_markdown={15: opening, 107: high_court_memo},
    )
    petitioners = done["petitioners"]
    respondents = done["respondents"]
    assert [party["name"] for party in petitioners] == ["Col. Pawan Kumar Gopinath Sharma"]
    assert petitioners[0]["relation"] == "S/o"
    assert petitioners[0]["guardian"] == "Gopinath Sharma"
    assert petitioners[0]["occupation"] == "Indian Jew"
    assert petitioners[0]["address"] is None
    assert "Plot" not in str(petitioners[0].get("address"))
    assert len(respondents) == 10
    names = [party["name"] for party in respondents]
    assert names[0].startswith("K.D.R. Farms")
    assert "Rajendra Madhukarrao Kulkarni" in names[1]
    assert respondents[1]["occupation"] == "Business"
    assert respondents[1]["age"] == "52 years"
    assert "K.D.R. Farms" in respondents[1]["address"]
    assert not respondents[1]["address"].lower().startswith("r/o")
    assert "State of Maharashtra" in names[2]
    assert "Minister" in names[3]
    assert "Divisional Joint Registrar" in names[4]
    assert "Taluka" in names[5]
    assert names[6] == "Raibham"
    assert "Vitthal" in names[7]
    assert "Chandrakala" in names[8]
    assert names[9] == "Mr. Pratap"
    for party in respondents:
        assert party.get("relation") or party.get("address")
    assert respondents[6]["relation"] == "S/o"
    assert respondents[6]["guardian"] == "Mithuji Mohade"
    assert respondents[6]["occupation"] == "Retired"
    assert respondents[6]["age"] == "68 years"
    assert respondents[7]["age"] == "55 years"
    assert "Plot" in respondents[6]["address"]
    assert "431" in respondents[9]["address"]
    assert all(15 in party["source_pages"] for party in [*petitioners, *respondents])
    assert "K.D.R. Farms" not in petitioners[0]["name"]
    assert "Rajendra" not in petitioners[0]["name"]

    filled = merge_dropped_party_schedule(
        {15: "not a party schedule " * 400, 107: high_court_memo},
        {15: opening},
    )
    assert "BEFORE" in filled[15] and "SUPREME" in filled[15]
    restored = finalize_front_extract(
        {
            "petitioners": [
                {"serial": 1, "name": "K.D.R. Farms Co-op Housing Society Ltd"}
            ],
            "respondents": [{"serial": 1, "name": "Col. Pawan Kumar Sharma"}],
            "cause_title": {},
        },
        page_markdown=filled,
    )
    assert len(restored["petitioners"]) == 1
    assert len(restored["respondents"]) == 10
    assert restored["petitioners"][0]["name"] == "Col. Pawan Kumar Gopinath Sharma"


def test_humble_petition_heading_is_not_a_second_respondent() -> None:
    """The salutation after the party table is not another respondent."""
    page = """
    Position of parties
    <table><tr><th></th><th>Before Hon’ble High Court</th><th>Before this Hon’ble Court</th></tr>
    <tr><td><strong>Mubarak Ali</strong><br /><strong>S/o Athar Hussain</strong><br /><strong>R/o Mahuadih</strong><br /><strong>Police Station-Shankargarh</strong><br /><strong>District-Balrampur-Ramanujganj</strong><br /><strong>Chhattisgarh</strong></td><td><strong>Petitioner</strong></td><td><strong>Petitioner</strong></td></tr>
    <tr><td><strong>Versus</strong></td><td></td><td></td></tr>
    <tr><td><strong>State of Chhattisgarh</strong><br /><strong>Through Station House Officer</strong><br /><strong>Police Station Shankargarh</strong><br /><strong>District-Balrampur-Ramanujganj</strong><br /><strong>Chhattisgarh</strong></td><td><strong>Respondent</strong></td><td><strong>Respondent</strong></td></tr></table>
    To,
    Hon’ble the Chief Justice of India
    and his Hon’ble Companion Justices
    of The Hon’ble Supreme Court of India
    The humble Petition of the Petitioner above named:
    """
    done = finalize_front_extract(
        {
            "petition_type": "SPECIAL LEAVE PETITION (CRIMINAL)",
            "cause_title": {
                "formatted_title": "Mubarak Ali VS State of Chhattisgarh and Anr."
            },
            "petitioners": [
                {
                    "name": "Mubarak Ali",
                    "address": (
                        "R/o Mahuadih Police Station-Shankargarh "
                        "District-Balrampur-Ramanujganj Chhattisgarh"
                    ),
                }
            ],
            "respondents": [
                {
                    "name": "State of Chhattisgarh",
                    "address": (
                        "Through Station House Officer Police Station Shankargarh "
                        "District-Balrampur-Ramanujganj Chhattisgarh Hon’ble the"
                    ),
                },
                {"name": "The humble Petition of the"},
            ],
        },
        page_markdown={22: page},
    )
    assert [party["name"] for party in done["petitioners"]] == ["Mubarak Ali"]
    petitioner_address = done["petitioners"][0]["address"]
    assert petitioner_address.startswith("Mahuadih")
    assert not petitioner_address.lower().startswith("r/o")
    assert [party["name"] for party in done["respondents"]] == ["State of Chhattisgarh"]
    address = done["respondents"][0]["address"]
    assert address.startswith("Police Station Shankargarh")
    assert "Chhattisgarh" in address
    assert "through" not in address.lower()
    assert "Hon" not in address
    assert done["respondents"][0]["acting_through"] == "Station House Officer"
    assert done["cause_title"]["formatted_title"] == (
        "Mubarak Ali VS State of Chhattisgarh"
    )


def test_between_line_and_plain_and_block_keep_both_parties() -> None:
    page = """
    # IN THE SUPREME COURT OF INDIA
    - **POSTION OF THE PARTIES:**
      - **BETWEEN:** Mahesh Bhagel, S/o Lalu Ram, Resident of Village, Etonda Thana, Savnda, District-Datia, M.P
      - **IN THE TRIAL COURT:** Accused
      - **IN THE HIGH COURT:** Appellant
      - **THIS HON'BLE COURT:** Petitioner

    AND

    State of Madhya Pradesh,

    Represented by Secretary of Home

    Madhya Pradesh, Gwalior

    - : Prosecution
    - : Respondent
    """
    done = finalize_front_extract(
        {
            "petition_type": "SPECIAL LEAVE PETITION (CRIMINAL)",
            "petitioners": [{"name": "The Hon'ble Apex Court in the case of Mohd. Ishaq"}],
            "respondents": [{"name": "State Of MP"}],
        },
        page_markdown={37: page},
    )
    petitioner = done["petitioners"][0]
    respondent = done["respondents"][0]
    assert len(done["petitioners"]) == 1
    assert petitioner["name"] == "Mahesh Bhagel"
    assert petitioner["relation"] == "S/o"
    assert petitioner["guardian"] == "Lalu Ram"
    assert petitioner["address"].endswith("M.P")
    assert respondent["name"] == "State of Madhya Pradesh"
    assert respondent["acting_through"] == "Secretary of Home Madhya Pradesh"
    assert respondent["address"] == "Gwalior"


def test_flattened_position_list_keeps_the_printed_parties() -> None:
    page = """
    IN THE SUPREME COURT OF INDIA
    SPECIAL LEAVE PETITION (CRIMINAL) NO. OF 2025
    - **POSTION OF THE PARTIES:**
      - **BETWEEN:** [___]
      - **IN THE TRIAL COURT:** Mahesh Bhagel, S/o Lalu Ram, Resident of Village, Etonda Thana, Savnda, District-Datia, M.P
      - **IN THE HIGH COURT:** [___]
      - **THIS HON'BLE COURT:** [___]
      - **Accused:** [___]
      - **Appellant:** [___]
      - **Petitioner:** [___]
      - **AND:** [___]
      - **State of Madhya Pradesh, Represented by Secretary of Home Madhya Pradesh, Gwalior:** [___]
      - **Prosecution:** [___]
      - **Respondent:** [___]
      - **Respondent:** [___]
    PETITION UNDER ARTICLE 136 OF THE CONSTITUTION OF INDIA.
    """
    done = finalize_front_extract(
        {
            "petition_type": "SPECIAL LEAVE PETITION (CRIMINAL)",
            "cause_title": {"formatted_title": "Mahesh Baghel VS State Of MP"},
            "petitioners": [{"name": "Mahesh Baghel"}],
            "respondents": [
                {"name": "State Of MP", "address": "OFFICE REPORT ON LIMITATION"}
            ],
        },
        page_markdown={37: page},
    )
    petitioner = done["petitioners"][0]
    respondent = done["respondents"][0]
    assert petitioner["name"] == "Mahesh Bhagel"
    assert petitioner["relation"] == "S/o"
    assert petitioner["guardian"] == "Lalu Ram"
    assert petitioner["address"].endswith("M.P")
    assert respondent["name"] == "State of Madhya Pradesh"
    assert respondent["acting_through"] == "Secretary of Home Madhya Pradesh"
    assert respondent["address"] == "Gwalior"
    assert done["cause_title"]["formatted_title"] == (
        "Mahesh Bhagel VS State of Madhya Pradesh"
    )
    saved = application_front_record(done)
    assert saved["cause_title"]["formatted_title"] == (
        "Mahesh Bhagel VS State of Madhya Pradesh"
    )
    assert "formatted_title" not in saved


def test_honble_court_columns_keep_the_printed_party_details() -> None:
    page = """
    IN THE SUPREME COURT OF INDIA
    | | *Position of parties* | |
    | | Before Hon'ble High Court | Before this Hon'ble Court |
    | Mubarak Ali S/o Athar Hussain R/o Mahuadih Police Station-Shankargarh District-Balrampur-Ramanujganj Chhattisgarh | Petitioner | Petitioner |
    | Versus State of Chhattisgarh Through Station House Officer Police Station Shankargarh District-Balrampur-Ramanujganj Chhattisgarh | Respondent | Respondent |
    """
    done = finalize_front_extract(
        {
            "petition_type": "SPECIAL LEAVE PETITION (CRIMINAL)",
            "cause_title": {"formatted_title": "Mubarak Ali VS State of Chhattisgarh and Anr."},
            "petitioners": [{"name": "Mubarak Ali"}],
            "respondents": [{"name": "Mubarak Ali"}],
        },
        page_markdown={22: page},
    )
    petitioner = done["petitioners"][0]
    respondent = done["respondents"][0]
    assert petitioner["name"] == "Mubarak Ali"
    assert petitioner["relation"] == "S/o"
    assert petitioner["guardian"] == "Athar Hussain"
    assert "Mahuadih" in petitioner["address"]
    assert respondent["name"] == "State of Chhattisgarh"
    assert respondent["acting_through"] == "Station House Officer"
    assert "Shankargarh" in respondent["address"]
    assert done["cause_title"]["formatted_title"] == "Mubarak Ali VS State of Chhattisgarh"
    saved = application_front_record(done)
    assert saved["cause_title"]["title"] == "Mubarak Ali VS State of Chhattisgarh"
    assert saved["cause_title"]["formatted_title"] == "Mubarak Ali VS State of Chhattisgarh"


def test_position_of_parties_table_keeps_the_current_court_names() -> None:
    page_16 = """
    IN THE SUPREME COURT OF INDIA
    IN THE MATTER OF:
    THE POSITION OF PARTIES
    | BETWEEN | In the High Court | In this Hon'ble Court |
    | Bhoolan Chaudhary S/o: Rajaram R/o:village Ticket Kanchani, P.S.:Lalganj, District:Basti (U.P) | Petitioner | Petitioner |
    | VERSUS | | |
    | 1. Soniya Devi W/o:late Krishna R/o:Village & Post Rewta, P.S. Mahuli District Sant Kabir Nagar, U. P. | Respondent No.1 | Contesting Respondent No.1 |
    | 2. Munni Devi W/o:Shivnath R/o:Village & Post Rewta, P.S. Mahuli District Sant Kabir Nagar, U. P. | Respondent No.2 | Contesting Respondent No.2 |
    """
    page_17 = """
    3. Shivnath
    S/o:Late Shyam Sunder
    R/o:Village & Post Rewta, P.S. Mahuli District Sant Kabir Nagar, U. P.
    Respondent No.3
    Contesting Respondent No.3
    MOST RESPECTFULLY SHOWETH:
    """
    done = finalize_front_extract(
        {
            "petition_type": "SPECIAL LEAVE PETITION (C)",
            "petitioners": [
                {"name": "BHOOLAN CHAUDHARY"},
                {"name": "Cover Page of Paper book A-3"},
                {"name": "Defect List A-6"},
            ],
            "respondents": [
                {"name": "SONIYA DEVI"},
                {"name": "The appeal is admitted"},
            ],
        },
        page_markdown={16: page_16, 17: page_17},
    )
    assert [party["name"] for party in done["petitioners"]] == ["Bhoolan Chaudhary"]
    assert done["petitioners"][0]["relation"] == "S/o"
    assert done["petitioners"][0]["guardian"] == "Rajaram"
    assert [party["name"] for party in done["respondents"]] == [
        "Soniya Devi",
        "Munni Devi",
        "Shivnath",
    ]
    assert done["respondents"][0]["relation"] == "W/o"
    assert done["respondents"][2]["relation"] == "S/o"
    assert done["respondents"][2]["guardian"] == "Late Shyam Sunder"
    assert done["respondents"][0]["address"].endswith("U. P")
    assert done["cause_title"]["formatted_title"] == (
        "Bhoolan Chaudhary VS Soniya Devi and Ors."
    )


def test_parvez_party_page_has_one_petitioner_and_one_respondent() -> None:
    """Page 37 is the current-court column. A signature line is not a respondent."""
    page = """
    IN THE SUPREME COURT OF INDIA
    CRIMINAL APPELLATE JURISDICTION
    SPECIAL LEAVE PETITION (CRL.) NO. OF 2026
    IN THE MATTER OF:
    BETWEEN
    POSITION OF THE PARTIES
    In the Ld. Sessions Court
    In the Hon'ble High Court
    In this Hon'ble Court
    Parwej Alam @ Parwej Alam
    S/o Nizamuddin Ansari
    R/o VPO Tikaita, PS Turkaulia, Purba Champaran, Bihar
    Applicant
    Petitioner
    Petitioner
    Versus
    STATE OF BIHAR
    Through
    SHO, P.S- Motihari Cyber, Dist. East Champaran, Bihar
    Respondent Respondent
    Respondent
    TO,
    HONBLE THE CHIEF JUSTICE OF INDIA
    AND HIS COMPANION JUDGES OF THE
    HON'BLE SUPREME COURT OF INDIA
    THE SPECIAL LEAVE PETITION OF
    """
    merged = merge_dropped_party_schedule({1: "cover"}, {37: page})
    assert "POSITION OF THE PARTIES" in merged[37]
    done = finalize_front_extract(
        {
            "petition_type": "SPECIAL LEAVE PETITION (CRL)",
            "cause_title": {
                "formatted_title": "PARWEJ ALAM @ PARWEZ ALAM VS STATE OF BIHAR and Ors.",
                "main_petitioner": "PARWEJ ALAM @ PARWEZ ALAM",
                "main_respondent": "STATE OF BIHAR",
            },
            "petitioners": [{"name": "PARWEJ ALAM @ PARWEZ ALAM", "address": None}],
            "respondents": [
                {"name": "STATE OF BIHAR"},
                {"name": "signature: AOR for the", "address": "AOR for the"},
                {"name": "PARWEJ ALAM @ PARWEZ ALAM"},
            ],
            "inconsistencies": {
                "items": [
                    {
                        "id": "1",
                        "label": "Missing acting through",
                        "raw_text": "ORGANIZATION respondent 'STATE OF BIHAR' has no acting_through.",
                    }
                ]
            },
        },
        page_markdown=merged,
    )
    assert [party["name"] for party in done["petitioners"]] == ["Parwej Alam @ Parwej Alam"]
    petitioner = done["petitioners"][0]
    assert petitioner["relation"] == "S/o"
    assert petitioner["guardian"] == "Nizamuddin Ansari"
    assert petitioner["address"] == "VPO Tikaita, PS Turkaulia, Purba Champaran, Bihar"
    assert not petitioner["address"].lower().startswith("r/o")
    assert [party["name"] for party in done["respondents"]] == ["STATE OF BIHAR"]
    respondent = done["respondents"][0]
    assert respondent["acting_through"] == "SHO"
    assert respondent["address"] == "P.S- Motihari Cyber, Dist. East Champaran, Bihar"
    assert "through" not in respondent["address"].lower()
    assert done["cause_title"]["formatted_title"] == "Parwej Alam @ Parwej Alam VS STATE OF BIHAR"
    assert done["inconsistencies"]["items"] == []


def test_review_memo_keeps_every_numbered_respondent_and_the_second_address() -> None:
    """Presently at and Second Address stay with the party. No number is skipped."""
    page_18 = """
    IN THE SUPREME COURT OF INDIA
    IN THE MATTER OF:
    1. Sh. Anang Pal Singh, S/o Shri Ram Narain,
    R/o. A-19, New Police Lines, Kingsway Camp,
    Delhi-110009.
    Presently at:
    H.No.175, Third Floor, Sharda Niketan
    Pitampura, Delhi-110034.
    2. Shri Rajinder Singh, S/o. Shri Ram Narain,
    R/o. B-1, Tehsil Road,
    Najafgarh, New Delhi-110043.
    3. Smt. Shakuntala,
    W/o. Shri Anang Pal Singh,
    R/o. A-19, New Police Lines,
    Kingsway Camp, Delhi-110034.
    Presently at:
    H.No.175, Third Floor, Sharda Niketan, Pitampura, Delhi119934.
    Versus
    1. Union of India,
    Through its Secretary,
    Ministry of Urban Development, New Delhi.
    """
    page_19 = """
    2. Govt. of N.C.T. Delhi,
    Through its Secretary,
    Land Building Department, Vikas Bhawan, New Delhi.
    3. Land Acquisition Collector,
    Delhi, Saraswati Vihar, Kanjhawala, Delhi.
    4. Director of Education, Govt. of NCT, Old secretariat,
    Delhi.
    5. General Manager, Indian Oil Corporation, World Trade Centre,
    Babar Road, New Delhi.
    6. Secretary, Ministry of Petroleum & Natural Gas, Government
    of India, New Delhi.
    7. Sh. K.S.Mahra, Commissioner of MCD, Town Hall, Chandi
    Chowk, Delhi-110006
    8. Master Azad Singh, Counsellor, MCD, S/o Sh. Meer Singh,
    R/o House No.N.S.23, Ground Floor, Mianwali Nagar, Delhi-110087;
    Second Address:
    R/o House No. 555, Vilage & Post Office Mundka, Delhi-110041
    """
    done = finalize_front_extract(
        {
            "petition_type": "REVIEW PETITION (CIVIL)",
            "cause_title": {"formatted_title": "Anang Pal Singh and Ors. VS Union of India and Ors."},
            "petitioners": [{"name": "Sh. Anang Pal Singh"}],
            "respondents": [
                {"name": "Union of India"},
                {"name": "Second Address:"},
            ],
        },
        page_markdown={18: page_18, 19: page_19},
    )
    assert [party["name"] for party in done["petitioners"]] == [
        "Sh. Anang Pal Singh",
        "Shri Rajinder Singh",
        "Smt. Shakuntala",
    ]
    first = done["petitioners"][0]
    assert first["relation"] == "S/o"
    assert first["guardian"] == "Shri Ram Narain"
    assert first["address"].startswith("A-19")
    assert "Presently at" in first["address"]
    assert not first["address"].lower().startswith("r/o")
    assert done["petitioners"][2]["relation"] == "W/o"
    assert done["petitioners"][2]["guardian"] == "Shri Anang Pal Singh"
    names = [party["name"] for party in done["respondents"]]
    assert names == [
        "Union of India",
        "Govt. of N.C.T. Delhi",
        "Land Acquisition Collector",
        "Director of Education, Govt. of NCT",
        "General Manager, Indian Oil Corporation",
        "Secretary, Ministry of Petroleum & Natural Gas, Government of India",
        "Sh. K.S.Mahra, Commissioner of MCD",
        "Master Azad Singh, Counsellor, MCD",
    ]
    assert "Saraswati" in done["respondents"][2]["address"]
    assert done["respondents"][3]["address"] == "Old secretariat, Delhi"
    assert done["respondents"][4]["address"] == (
        "World Trade Centre, Babar Road, New Delhi"
    )
    assert done["respondents"][5]["address"] == "New Delhi"
    assert done["respondents"][6]["address"] == (
        "Town Hall, Chandi Chowk, Delhi-110006"
    )
    assert "Second Address" not in names
    azad = done["respondents"][-1]
    assert "Azad Singh" in azad["name"]
    assert "N.S.23" in azad["address"]
    assert "555" in azad["address"]


def test_position_of_parties_on_later_pages_keeps_both_columns_current_court() -> None:
    """The caption versus is not the list. Column roles and the case number are not parties."""
    page_40 = """
    [Against the Impugned Order in I.A/12/2023 in WRIT-B No. 450 of 1986]
    IN THE MATTER OF:
    Suraj Singh and Ors.
    VERSUS
    Deputy Director of Consolidation, Faizabad and Ors.
    POSITION OF PARTIES
    In the Hon'ble High Court
    In this Hon'ble Court
    1. Mr. Suraj Singh
    Not a Party Appellant No.1
    """
    page_41 = """
    2. Mr. Rameshwar Dutt Singh
    R/o House No. 15, Rampur, Kharahata, P.S. Vazirganj, Tehsil Tarabganj, District Gonda-271124
    Not a Party Appellant No.2
    3. Mr. Sushil Dutt Singh
    R/o House No. 15, Rampur, Kharahata, District Gonda-271124
    Not a Party Appellant No.3
    4. Mr. Akshay Singh
    R/o House No. 15, Rampur, Kharahata, District Gonda-271124
    Not a Party Appellant No.4
    5. Ms. Beauty Singh
    R/o House No. 15, Rampur, Kharahata, District Gonda-271124
    Not a Party Appellant No.5
    6. Mrs. Krishna Kumari
    Not a Party Appellant No. 6
    R/o House No. 15, Rampur, Kharahata, District Gonda-271124
    """
    page_42 = """
    VERSUS
    1.
    Deputy Director of Consolidation, Faizabad
    (now known as Deputy Director of Consolidation, Ayodhya)
    Collectorate Compound, Civil Lines, Ayodhya -224001
    Respondent No.1 Respondent No.1
    2. Mr. Bhagwan Singh (Deceased) through his
    LR's
    Respondent No. 2 Dead
    3. Mr. Vikram Singh (Deceased) through his LR's
    Respondent No. 3 Dead
    4. Mr. Balram Singh (Deceased) through his LR's
    Respondent No. 4 Dead
    5. Mr. Harish Dutt Singh (Deceased) through his LR's
    Petitioner No. 1/2 Dead
    6. Mr. Krishan Dev Singh (Son of Late Mr. Devendra Pratap Singh and missing since last fifteen years)
    Not a Party Proforma Respondent
    """
    done = finalize_front_extract(
        {
            "petition_type": "S.L.P. (CIVIL)",
            "cause_title": {"formatted_title": "A/12/2023 in WRIT-B No. 450 of 1986]"},
            "petitioners": [{"name": "A/12/2023 in WRIT-B No. 450 of 1986]", "address": "Suraj Singh and Ors."}],
            "respondents": [{"name": "and Ors", "address": "Not a Party"}, {"name": "Mr. Suraj Singh"}],
        },
        page_markdown={40: page_40, 41: page_41, 42: page_42},
    )
    petitioners = done["petitioners"]
    respondents = done["respondents"]
    assert [party["name"] for party in petitioners] == [
        "Mr. Suraj Singh",
        "Mr. Rameshwar Dutt Singh",
        "Mr. Sushil Dutt Singh",
        "Mr. Akshay Singh",
        "Ms. Beauty Singh",
        "Mrs. Krishna Kumari",
    ]
    assert petitioners[0]["address"] is None
    assert "271124" in petitioners[1]["address"]
    assert "Not a Party" not in petitioners[1]["address"]
    assert len(respondents) == 6
    assert respondents[0]["name"] == "Deputy Director of Consolidation, Faizabad"
    assert "Ayodhya" in respondents[0]["address"]
    assert "224001" in respondents[0]["address"]
    assert "Bhagwan Singh" in respondents[1]["name"]
    assert "LR" in respondents[1]["acting_through"]
    assert "Krishan Dev Singh" in respondents[5]["name"]
    names = [party["name"] for party in [*petitioners, *respondents]]
    assert not any("A/12/2023" in name or name == "and Ors" or "Not a Party" in name for name in names)


def test_index_cuts_the_saved_book_by_source_span() -> None:
    book = {
        "pages": {1: "one", 2: "two", 3: "three"},
        "layout": {2: {"words": ["a"]}, 3: {"words": ["b"]}},
        "structured": {2: {"items": []}},
        "parse_job_id": "pjb-saved",
    }
    pages, layouts, _structured, jobs, slots = compiled_index_reuse(
        book,
        [("petition", [{"start": 2, "end": 3}]), ("annexure_p1", None)],
        edited=False,
        reusable_slots=set(),
    )
    assert slots == ["petition"]
    assert pages["petition"] == {1: "two", 2: "three"}
    assert layouts["petition"][1]["local_page"] == 1
    assert layouts["petition"][1]["slot_id"] == "petition"
    assert layouts["petition"][2]["words"] == ["b"]
    assert jobs["petition"] == "pjb-saved"


def test_edited_matching_slot_reuses_the_saved_book() -> None:
    book = {
        "pages": {1: "one", 2: "two"},
        "layout": {},
        "structured": {},
        "parse_job_id": "pjb",
    }
    pages, _layouts, _structured, jobs, slots = compiled_index_reuse(
        book,
        [("petition", [{"start": 1, "end": 2}]), ("index", [{"start": 1, "end": 1}])],
        edited=True,
        reusable_slots={"petition"},
    )
    assert slots == ["petition"]
    assert pages["petition"] == {1: "one", 2: "two"}
    assert jobs["petition"] == "pjb"


def test_edited_slot_is_parsed_again_instead_of_using_the_saved_book() -> None:
    book = {"pages": {1: "one", 2: "two"}, "layout": {}, "structured": {}, "parse_job_id": "pjb"}
    _pages, _layouts, _structured, _jobs, slots = compiled_index_reuse(
        book,
        [("petition", [{"start": 1, "end": 2}])],
        edited=True,
        reusable_slots=set(),
    )
    assert slots == []


def test_missing_source_page_is_not_reused() -> None:
    book = {"pages": {1: "one"}, "layout": {}, "structured": {}, "parse_job_id": "pjb"}
    _pages, _layouts, _structured, _jobs, slots = compiled_index_reuse(
        book,
        [("petition", [{"start": 1, "end": 2}])],
        edited=False,
        reusable_slots=set(),
    )
    assert slots == []


def test_source_book_round_trip_keeps_page_text_and_job_id() -> None:
    saved = dump_source_book(
        pages={1: "cover", 2: "petition"},
        layout={1: {"words": []}},
        structured={2: {"items": [{"type": "heading"}]}},
        parse_job_id="pjb-book",
        file_id="dfl-full",
        file_hash="abc",
    )
    loaded = load_source_book({"source_book": saved})
    assert loaded is not None
    assert loaded["pages"] == {1: "cover", 2: "petition"}
    assert loaded["parse_job_id"] == "pjb-book"
    assert loaded["file_id"] == "dfl-full"
    assert loaded["file_hash"] == "abc"
    assert loaded["structured"][2]["items"][0]["type"] == "heading"


def test_zero_refiling_days_are_not_a_defect() -> None:
    done = finalize_front_extract(
        {"special_category": None},
        page_markdown={
            3: (
                "OFFICE REPORT ON LIMITATION\n"
                "Delay in refiling 00 days.\n"
            )
        },
    )
    assert done["special_category"] is None


def test_an_index_line_and_a_care_of_line_are_not_parties() -> None:
    done = finalize_front_extract(
        {
            "petitioners": [{"name": "Rai Singh", "serial": 1}],
            "respondents": [
                {"name": "State of Haryana", "serial": 1},
                {
                    "name": "Special Leave Petition (C) along with supporting Affidavit and Certificate. 45-67",
                    "serial": 2,
                },
                {"name": "C/o Mahendra Singh", "serial": 3},
            ],
        }
    )
    names = [party["name"] for party in done["respondents"]]
    assert names == ["State of Haryana"]


def test_cover_petition_type_replaces_a_wrong_model_type() -> None:
    done = finalize_front_extract(
        {"petition_type": "Special Leave Petition (Crl.)"},
        page_markdown={
            1: (
                "IN THE SUPREME COURT OF INDIA\n"
                "CIVIL ORIGINAL JURISDICTION\n"
                "WRIT PETITION (CIVIL)\n"
                "Kajal Singh and Anr.\n"
                "Versus\n"
                "State of Haryana and Ors.\n"
            )
        },
    )
    assert done["petition_type"] == "WRIT PETITION (CIVIL)"


def test_a_name_glued_to_the_address_becomes_the_next_party() -> None:
    done = finalize_front_extract(
        {
            "petitioners": [
                {
                    "name": "Ms. Kriti Rathi",
                    "address": (
                        "House No. 427, Sec 12, Huda, Panipat, Haryana- 132 103 "
                        "Ms. Shweta Singh"
                    ),
                }
            ],
            "respondents": [{"name": "Dental Council of India"}],
        }
    )
    names = [party["name"] for party in done["petitioners"]]
    assert names == ["Ms. Kriti Rathi", "Ms. Shweta Singh"]
    assert "Shweta" not in (done["petitioners"][0].get("address") or "")


def test_secretary_with_the_council_in_the_address_is_the_council() -> None:
    done = finalize_front_extract(
        {
            "petitioners": [{"name": "Kriti Rathi"}],
            "respondents": [
                {
                    "name": "The Secretary",
                    "address": "Dental Council of India, Aiwan-E-Galib Marg, New Delhi-110002",
                }
            ],
        }
    )
    respondent = done["respondents"][0]
    assert respondent["name"] == "Dental Council of India"
    assert respondent["acting_through"] == "The Secretary"


def test_filed_on_replaces_an_unlabelled_model_date() -> None:
    done = finalize_front_extract(
        {"petition_date": "12.02.2026"},
        page_markdown={2: "IN THE SUPREME COURT OF INDIA\nFiled on: 30.12.2025\n"},
    )
    assert done["petition_date"] == "30.12.2025"


def test_an_interlocutory_application_in_the_index_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "extraction_review.scrutiny.catalogue_db.fetch_special_category_names",
        lambda: [*FRONT_SPECIAL_CATEGORIES, "Interlocutory Applications"],
    )
    done = finalize_front_extract(
        {"special_category": None},
        page_markdown={
            2: (
                "INDEX\n"
                "27. I.A. for exemption from filing the certified copy of the impugned judgment 180\n"
            )
        },
    )
    assert done["special_category"] == "Interlocutory Applications"


def test_a_later_vakalatnama_fills_the_mobile_and_office() -> None:
    done = finalize_front_extract(
        {
            "advocates_on_record": [
                {"name": "ASLAM AHMED", "registration_number": "3381", "email": "aslam.ahmed.law@gmail.com"}
            ]
        },
        page_markdown={
            9: "(Aslam Ahmed) Advocate,\nRegistration No. 3381\nE-mail ID: aslam.ahmed.law@gmail.com\n",
            100: (
                "(ASLAM AHMED) Advocate, Code- 3381\n"
                "N- 17, Pal Building, Green Park Extension,\n"
                "New Delhi- 110016\n"
                "Mob: 9891471551\n"
            ),
        },
    )
    advocate = done["advocates_on_record"][0]
    assert advocate["mobile"] == "9891471551"
    assert "Green Park" in advocate["office_address"]
    assert advocate["email"] == "aslam.ahmed.law@gmail.com"


def test_a_name_printed_before_chief_justice_is_the_bench() -> None:
    done = finalize_front_extract(
        {"impugned_orders": [{"case_number": "CWP 1528 OF 2021", "bench": None}]},
        page_markdown={
            61: (
                "CWP-1528-2021\n"
                "(ASHWANI KUMAR MISHRA)\n"
                "CHIEF JUSTICE\n"
                "(ROHIT KAPOOR)\n"
                "JUDGE\n"
            )
        },
    )
    assert done["impugned_orders"][0]["bench"] == (
        "ASHWANI KUMAR MISHRA, CHIEF JUSTICE & ROHIT KAPOOR, JUDGE"
    )


def test_a_court_column_table_keeps_every_row_across_pages() -> None:
    """The serial is its own cell. The last cell is this Court's role."""
    first = """
    IN THE SUPREME COURT OF INDIA
    POSITION OF PARTIES BEFORE
    | | | The Hon'ble High Court | This Hon'ble Court |
    | --- | --- | --- | --- |
    | 1. | Mr. Rai Singh S/o Kiran Singh, R/o A-7, New Delhi | Proposed Respondent No. 897 | Petitioner No. 1 |
    | 2. | Ms. Manju Rani, W/o Mahesh, 154 Daulat Pur, Delhi | Proposed Respondent No. | Petitioner No. 2 |
    """
    second = """
    | | Nathupur, Gurugram, Haryana | | |
    | 1. | State of Haryana through Principal Secretary, Chandigarh | Respondent No. 1 | Respondent No. 1 |
    | 2. | Director General, Town and Country Planning, Chandigarh | Respondent No. 2 | Respondent No. 2 |
    """
    done = finalize_front_extract(
        {
            "court": "Supreme Court of India",
            "petitioners": [{"name": "Rai Singh"}],
            "respondents": [{"name": "State of Haryana"}],
        },
        page_markdown={62: first, 63: second},
    )
    assert [party["name"] for party in done["petitioners"]] == ["Mr. Rai Singh", "Ms. Manju Rani"]
    assert done["petitioners"][0]["relation"] == "S/o"
    assert done["petitioners"][0]["guardian"] == "Kiran Singh"
    assert "Nathupur" in done["petitioners"][1]["address"]
    assert [party["name"] for party in done["respondents"]] == [
        "State of Haryana",
        "Director General, Town and Country Planning, Chandigarh",
    ]


def test_judgment_citation_is_not_a_party_caption() -> None:
    """A challenged order citing X vs Y is not the Supreme Court cause title."""
    done = finalize_front_extract(
        {
            "petitioners": [
                {"name": "The petition stands allowed"},
                {"name": "Kajal Singh"},
            ],
            "respondents": [{"name": "State of Haryana"}],
            "cause_title": {
                "main_petitioner": "The petition stands allowed",
                "main_respondent": "State of Haryana",
            },
        },
        page_markdown={
            12: (
                "IN THE HIGH COURT OF PUNJAB AND HARYANA\n"
                "Hon'ble Supreme Court of India in the case of Ram Narayan Popli vs.\n"
                "Central Bureau of Investigation.\n"
                "The petition stands allowed.\n"
            ),
            18: (
                "IN THE SUPREME COURT OF INDIA\n"
                "WRIT PETITION (CIVIL) NO. OF 2024\n"
                "IN THE MATTER OF:\n"
                "Kajal Singh .....PETITIONER\n"
                "VERSUS\n"
                "State of Haryana .....RESPONDENT\n"
            ),
        },
    )
    assert [party["name"] for party in done["petitioners"]] == ["Kajal Singh"]
    assert [party["name"] for party in done["respondents"]] == ["State of Haryana"]
    assert "stands allowed" not in (done["cause_title"].get("formatted_title") or "")


def test_branch_phone_does_not_replace_vakalatnama_mobile() -> None:
    done = finalize_front_extract(
        {
            "advocates_on_record": [
                {
                    "name": "IVAN",
                    "registration_number": "3232",
                    "mobile": "9771458783",
                    "office_address": "T-19 (LGF) Green Park Extn., New Delhi 110016",
                }
            ]
        },
        page_markdown={
            8: (
                "PROFORMA FOR FIRST LISTING\n"
                "Mobile Phone Number: 9818155965\n"
            ),
            46: "Branch Phone : 9771458783\nIFSC: SBIN0005989\n",
            128: (
                "MEMO OF APPEARANCE\n"
                "AOR Code: 3232\n"
                "T-19 (LGF) Green Park Extn.\n"
                "New Delhi 110016\n"
                "+91 9818155965\n"
            ),
        },
    )
    assert done["advocates_on_record"][0]["mobile"] == "+91 9818155965"


def test_challenged_order_date_wins_over_a_later_petition_date() -> None:
    done = finalize_front_extract(
        {
            "impugned_orders": [
                {
                    "case_number": "Cr.MP No. 2683/2026",
                    "order_date": "01.09.2026",
                    "Forum": "High Court of Jharkhand at Ranchi",
                }
            ]
        },
        page_markdown={
            7: (
                "IN THE SUPREME COURT OF INDIA\n"
                "SPECIAL LEAVE PETITION (Crl.) NO. OF 2026\n"
                "(Arising out of the final impugned order and Judgment dated 01.09.2026 as "
                "passed by the Hon'ble High Court of Jharkhand at Ranchi in Cr.MP No. "
                "2683/2026)\n"
                "OFFICE REPORT ON LIMITATION\n"
            ),
            25: (
                "IN THE HIGH COURT OF JHARKHAND AT RANCHI\n"
                "Cr. M.P. No.2683 of 2026\n"
                "In the result, this Cr.M.P. stands allowed.\n"
                "Dated the 01st of January,\n"
                "2026\n"
            ),
            26: (
                "IN THE SUPREME COURT OF INDIA\n"
                "(Arising out of the Final Impugned Order and Judgment dated 01.01.2026 "
                "as passed by the Hon'ble High Court of Jharkhand at Ranchi in Cr.MP "
                "No. 2683/2026)\n"
                "IN THE MATTER OF:\n"
            ),
        },
    )
    assert done["impugned_orders"][0]["order_date"] == "01.01.2026"


def test_listing_order_date_wins_over_a_stamp_or_cited_earlier_date() -> None:
    done = finalize_front_extract(
        {
            "impugned_orders": [
                {
                    "case_number": "Bail Application no. 3793/2026",
                    "order_date": "1.5.26",
                }
            ]
        },
        page_markdown={
            3: (
                "IN THE SUPREME COURT OF INDIA\n"
                "(Arising out of the Impugned Judgment dated 07.05.2026 "
                "passed by the High Court in Bail Application no. 3793/2026)\n"
            ),
            10: (
                "PROFORMA FOR FIRST LISTING\n"
                "IMPUGNED FINAL Order/decree: Dated 07.05.2026\n"
                "Names of Judges: Hon'ble Mrs. Justice Sangeeta Sharma\n"
            ),
            29: (
                "IN THE HIGH COURT OF JUDICATURE FOR RAJASTHAN\n"
                "Bail Application no. 3793/2026\n"
                "Certified Copy of Order Dated 1/5/26\n"
            ),
        },
    )
    assert done["impugned_orders"][0]["order_date"] == "07.05.2026"

    cited = finalize_front_extract(
        {
            "impugned_orders": [
                {
                    "case_number": "Writ Petition No. 1230 of 2024",
                    "order_date": "02.05.2024",
                }
            ]
        },
        page_markdown={
            1: (
                "IN THE SUPREME COURT OF INDIA\n"
                "(Arising out of the Judgment dated 15.10.2024 passed by the "
                "High Court in Writ Petition No. 1230 of 2024)\n"
            ),
            10: (
                "PROFORMA FOR FIRST LISTING\n"
                "Impugned Order dated: 15.10.2024\n"
            ),
            42: (
                "IN THE HIGH COURT OF BOMBAY\n"
                "WRIT PETITION NO. 1230 OF 2024\n"
                "The earlier appeal judgment dated 02.05.2024 is noticed.\n"
                "15th October 2024\n"
            ),
        },
    )
    assert cited["impugned_orders"][0]["order_date"] == "15.10.2024"


def test_court_column_table_uses_this_court_role() -> None:
    """A standard High Court / this Court cover table follows the this-Court role."""
    done = finalize_front_extract(
        {
            "petitioners": [{"name": "Asha Rao"}],
            "respondents": [
                {"name": "Meera Shah"},
                {"name": "State of Kerala"},
            ],
        },
        page_markdown={
            4: """
            IN THE SUPREME COURT OF INDIA
            IN THE MATTER OF:
            | | In the High Court | In this Court |
            | --- | --- | --- |
            | 1. Asha Rao | | |
            | D/o Ravi Rao | Not a Party | Petitioner |
            | VERSUS | | |
            | 2. Meera Shah | | |
            | D/o Anil Shah | Not a Party | Petitioner |
            | 1. State of Kerala | Respondent No. 1 | Respondent No. 1 |
            """
        },
    )
    assert [party["name"] for party in done["petitioners"]] == ["Asha Rao", "Meera Shah"]
    assert [party["name"] for party in done["respondents"]] == ["State of Kerala"]


def test_shared_address_row_is_not_a_party_name() -> None:
    """A residence line under numbered petitioners is an address, not a party."""
    done = finalize_front_extract(
        {
            "petitioners": [
                {
                    "name": "Both resident of Village Rampur, District Pune, Maharashtra"
                }
            ],
            "respondents": [{"name": "State of Maharashtra"}],
            "impugned_orders": [{"case_number": "SBCRA No. 219/1988"}],
        },
        page_markdown={
            8: """
            IN THE SUPREME COURT OF INDIA
            SPECIAL LEAVE PETITION (CRL) NO. OF 2018
            (From the Final Judgment dated 06.09.2018 passed by the
            High Court in S.B. Criminal Appeal No. 219 of 1988)
            IN THE MATTER OF:
            Ramesh Patil and anr. ... Petitioners
            Versus
            State of Maharashtra ... Respondent
            | | Before Trial Court | Before High Court | In this Hon'ble Court |
            | --- | --- | --- | --- |
            | 1. | Ramesh Patil son of Suresh Patil | Accused No. 1 | Appellant No. 1 | Petitioner No. 1 |
            | 2. | Suresh Patil son of Anil Patil | Accused No. 2 | Appellant No. 2 | Petitioner No. 2 |
            | | Both resident of Village Rampur, District Pune, Maharashtra | | | |
            | | Versus | | | |
            | 1. State of Maharashtra | Prosecution | Respondent | Contesting |
            | | Through Secretary | | Respondent |
            """,
            9: (
                "IN THE SUPREME COURT OF INDIA\n"
                "From the judgment in S.B. Criminal Appeal No. 219 of 1988\n"
            ),
        },
    )
    assert [party["name"] for party in done["petitioners"]] == [
        "Ramesh Patil",
        "Suresh Patil",
    ]
    assert done["respondents"][0]["name"] == "State of Maharashtra"
    assert "resident of" not in (done["cause_title"].get("formatted_title") or "").casefold()
    assert done["impugned_orders"][0]["case_number"] == "S.B. Criminal Appeal No. 219 of 1988"


def test_criminal_jurisdiction_fills_bare_slp_type() -> None:
    done = finalize_front_extract(
        {"petition_type": "SPECIAL LEAVE PETITION"},
        page_markdown={
            7: (
                "IN THE SUPREME COURT OF INDIA\n"
                "CRIMINAL APPELLATE JURISDICTION\n"
                "SPECIAL LEAVE PETITION (Crl.) NO. OF 2026\n"
            )
        },
    )
    assert done["petition_type"] == "SPECIAL LEAVE PETITION (CRIMINAL)"
