import pymupdf

from extraction_review.document_parts import annexure_label_from_text
from extraction_review.split_audit import index_rows_with_printed_pages
from extraction_review.split_repair import (
    _opening_annexure_stamp,
    carry_stamped_annexure_continuations,
)
from extraction_review.structure_split import extract_page_units


def _blank_pdf(count: int) -> bytes:
    with pymupdf.open() as doc:
        for _ in range(count):
            doc.new_page()
        return doc.tobytes()


def test_copy_banner_on_the_stamp_line_keeps_the_annexure_number() -> None:
    for banner in ("TRANSLATED COPY", "TRUE TYPED COPY", "//True Copy//"):
        text = f"26\n{banner} ANNEXURE 3\nFIRST INFORMATION REPORT"
        assert annexure_label_from_text(text) == "Annexure P-3"
    assert annexure_label_from_text("True copy of Annexure 3 is filed herewith") is None


def test_prose_citation_is_not_an_opening_stamp() -> None:
    citation = "113\n2. That the translation of annexure P1, P2 and P3 was filed."
    assert _opening_annexure_stamp(citation) is None
    letterhead = "23\nGovernment of India ANNEXURE P-2\nUDYAM REGISTRATION CERTIFICATE"
    assert _opening_annexure_stamp(letterhead) == "Annexure P-2"


def test_carry_leaves_an_application_page_that_cites_annexures() -> None:
    parts = {page: ["Application 1"] for page in (1, 2, 3)}
    texts = {
        1: "IN THE SUPREME COURT OF INDIA\nAPPLICATION FOR EXEMPTION",
        2: "2. That the Annexures P1 and P2 are in Hindi. annexure P1, P2",
        3: "a) Exempt the petitioner from filing official translation.",
    }
    assert carry_stamped_annexure_continuations(parts, texts, 3) == parts


def test_carry_keeps_a_later_annexure_and_ignores_a_nested_exhibit() -> None:
    parts = {
        1: ["Annexure P-4"],
        2: ["Annexures"],
        3: ["Annexure P-5"],
        4: ["Annexure P-5"],
        5: ["Annexure P-5"],
    }
    texts = {
        1: "ANNEXURE P-4\nStatement",
        2: "Statement continued",
        3: "MEDICAL REPORT",
        4: "ANNEXURE P-1\nReproduced exhibit",
        5: "Report continued",
    }
    carried = carry_stamped_annexure_continuations(parts, texts, 5)
    assert carried[2] == ["Annexure P-4"]
    assert all(carried[page] == ["Annexure P-5"] for page in (3, 4, 5))


def test_index_rows_naming_front_matter_stay_in_the_index() -> None:
    pages = {
        1: (
            "## **INDEX**\n"
            "| Sl. No.<br/>(i) | Particulars of Documents<br/>(ii) | Page no. |\n"
            "| --- | --- | --- |\n"
            "| 1. | Office Report on limitation | A |\n"
            "| 2. | Listing Proforma | A1-A2 |\n"
        ),
        2: (
            "| | continued | |\n| --- | --- | --- |\n"
            "| 3. | Appendix<br/>Section 64 of the BNS | **21-22**<br/>23 |\n"
            "| 4. | **Annexure 1**<br/>Translated copy of the FIR | **24-30** |\n"
        ),
        3: "A1\n## PROFORMA FOR FIRST LISTING\n| 1. | The case pertains to | 1 |\n| --- | --- | --- |\n",
    }
    units = extract_page_units(
        _blank_pdf(3), page_texts=pages, use_local_ocr=False, supplied_text_source="llamaparse"
    )
    assert "1.\tOffice Report on limitation\tA" in units[0].text
    assert "3.\tAppendix Section 64 of the BNS\t21-23" in units[1].text
    assert "4.\tAnnexure 1 Translated copy of the FIR\t24-30" in units[1].text
    assert not units[2].text.startswith("INDEX")


def test_wrapped_markdown_index_row_is_rejoined() -> None:
    rows = index_rows_with_printed_pages(
        "| 13. | Annexure 1\nTranslated copy of the FIR | 26-35 |\n"
        "| 14. | Annexure 2 | **36-38** |\n"
    )
    assert [(row.mapped_part, row.start, row.end) for row in rows] == [
        ("Annexure P-1", 26, 35),
        ("Annexure P-2", 36, 38),
    ]


def test_later_volume_index_repeating_the_master_index_stays_an_index() -> None:
    rows = "29.\tANNEXURE P-18 Order\t302-315\n30.\tANNEXURE P-19 Notice\t316-319"
    texts = {
        1: f"INDEX\nS.No. Particulars Page No.\n{rows}",
        2: "299\nANNEXURE P-17\nLetter",
        3: f"INDEX\nS.No. Particulars Page No.\n{rows}",
        4: "302\nANNEXURE P-18\nOrder",
    }
    parts = {
        1: ["Index"],
        2: ["Annexure P-17"],
        3: ["Annexure P-17"],
        4: ["Annexure P-18"],
    }
    carried = carry_stamped_annexure_continuations(parts, texts, 4)
    assert carried[3] == ["Index"]
    assert carried[4] == ["Annexure P-18"]


def test_combined_vakalatnama_row_keeps_board_resolution_pages() -> None:
    from extraction_review.split_repair import restore_combined_authority_pages

    texts = {
        1: "INDEX\nS.No. Particulars Page No.\n52.\tVakalatnama alongwith Board Resolution\t604-605",
        2: "604\nVAKALATNAMA\nI do hereby appoint and retain an advocate",
        3: "605\nCERTIFIED TRUE COPY OF THE RESOLUTION PASSED BY THE BOARD",
    }
    parts = {1: ["Index"], 2: ["Vakalatnama"], 3: ["Vakalatnama"]}
    model = {1: ["Index"], 2: ["Vakalatnama"], 3: ["PoA/BR"]}
    restored = restore_combined_authority_pages(parts, model, texts, 3)
    assert restored[2] == ["Vakalatnama"]
    assert restored[3] == ["PoA/BR"]


def test_long_blank_fill_line_is_read_quickly() -> None:
    text = "_" * 400 + " years, son of " + "_" * 400 + " at present\nANNEXURE P-1"
    assert annexure_label_from_text(text) == "Annexure P-1"


def test_misread_folios_inside_one_index_range_join_that_document() -> None:
    from extraction_review.split_repair import assign_pages_from_index_folios

    texts = {
        1: "INDEX\nS.No. Particulars Page No.\n9.\tSynopsis & List of Dates\tB-G\n10.\tImpugned order\t1-2",
        2: "SYNOPSIS\nThe petitioner challenges the order.\nB",
        3: "The facts continue.\nC",
        4: "26.06.2023 The Collector allowed the application.\nD\n302\n315",
        5: "18.08.2023 The respondent filed an application.\nE\n323\n341",
        6: "24.10.2023 The petitioner filed a reply.\nF",
        7: "Hence the present petition.\nG",
        8: "IN THE HIGH COURT OF DELHI\nORDER\n1",
        9: "The petition is dismissed.\n2",
    }
    parts = {page: ["List of Dates & Events"] for page in range(2, 8)}
    parts.update({1: ["Index"], 5: ["Impugned Order"], 8: ["Impugned Order"], 9: ["Impugned Order"]})
    placed = assign_pages_from_index_folios(parts, texts, b"", 9)
    assert placed[4] == ["Synopsis"]
    assert placed[5] == ["Synopsis"]
    assert placed[8] == ["Impugned Order"]


def test_writ_petition_index_row_with_affidavit_is_the_main_petition() -> None:
    from extraction_review.split_audit import map_index_particulars_to_part

    assert map_index_particulars_to_part("Writ Petition (c) With affidavit") == "Main Petition"
    assert map_index_particulars_to_part("W.P.(C) along with affidavit") == "Main Petition"
    assert (
        map_index_particulars_to_part("ANNEXURE P-3: Copy of the writ petition filed before the High Court")
        == "Annexure P-3"
    )
    assert map_index_particulars_to_part("Affidavit in support of the writ petition") == "Affidavit"



def test_second_jev_answer_is_kept_only_with_page_support() -> None:
    from extraction_review.split_repair import accept_jev_review

    texts = {
        1: "INDEX\nS.No. Particulars Page No.\n8.\tWrit Petition (c) With affidavit\t1-3\n9.\tANNEXURE P-1\t4-5",
        2: "IN THE SUPREME COURT OF INDIA\nWRIT PETITION\nMOST RESPECTFULLY SHOWETH\n1",
        3: "Grounds continued\n2",
        4: "3",
    }
    pipeline = {1: ["Index"], 2: ["Main Petition"], 3: ["Affidavit"], 4: ["Annexure P-1"]}
    original = {1: ["Index"], 2: ["Main Petition"], 3: ["Main Petition"], 4: ["Annexures"]}
    reviewed = {3: "Main Petition", 4: "Annexures"}
    kept = accept_jev_review(pipeline, original, reviewed, texts, 4)
    # Folio 2 is inside the petition's Index range, so Jev's answer is supported.
    assert kept[3] == ["Main Petition"]
    assert kept[4] == ["Annexure P-1"]

    texts[3] = "Continuation with no folio and no heading"
    unsupported = accept_jev_review(pipeline, original, {3: "Synopsis"}, texts, 4)
    assert unsupported[3] == ["Affidavit"]


def test_neighbouring_applications_get_separate_numbers() -> None:
    from extraction_review.split_repair import split_applications_at_new_openings

    texts = {
        1: "IN THE SUPREME COURT OF INDIA\nI.A. NO. OF 2026\nAPPLICATION FOR EXEMPTION FROM FILING CERTIFIED COPY",
        2: "3. That the order was downloaded.\nPRAYER",
        3: "IN THE SUPREME COURT OF INDIA\nI.A. NO. OF 2026\nAPPLICATION FOR EXEMPTION FROM FILING OFFICIAL TRANSLATION",
        4: "3. That the annexures were translated.\nPRAYER",
        5: "FILING MEMO",
    }
    parts = {1: ["Application 1"], 2: ["Application 1"], 3: ["Application 1"], 4: ["Application 1"], 5: ["Filing Memo"]}
    split = split_applications_at_new_openings(parts, texts, 5)
    assert split[1] == split[2] == ["Application 1"]
    assert split[3] == split[4] == ["Application 2"]
    assert split[5] == ["Filing Memo"]
