"""Hybrid compiled split repair: nesting, anchors, duplicates."""

from __future__ import annotations

from extraction_review.split_repair import (
    find_duplicate_split_parts,
    repair_compiled_split,
)


def test_trailing_index_description_is_not_an_application_start() -> None:
    from extraction_review.split_repair import _outer_anchor_label

    text = (
        "Application seeking exemption\nfrom filing the death certificate\n"
        "50.\nFiling Memo\n51.\nVakalatnama and Power of Attorney\n"
        "52.\nMemo of Parties in High Court\n53.\nLetter/Declaration\n"
        "440-442\n443-444\n445-465\n466-467\n468-469\n"
    )
    assert _outer_anchor_label(text) == "Index"


def test_defect_003_index_continuation_is_not_filing_memo() -> None:
    """A listed Filing Memo is a row, not the identity of physical page 5."""
    from extraction_review.split_repair import (
        _looks_like_filing_inventory_index,
        _outer_anchor_label,
    )

    text = (
        "INDEX\n"
        "S.No. Particulars Page No.\n"
        "20. Annexure P-8 193-202\n"
        "21. Annexure P-9 203-210\n"
        "22. Annexure P-10 211-212\n"
        "23. Application for Additional Documents 213-216\n"
        "24. Annexure P-11 217-285\n"
        "25. Annexure P-12 286-303\n"
        "26. Filing Memo 304\n"
        "27. Vakalatnama & Appearance 305-306\n"
    )

    assert not _looks_like_filing_inventory_index(text)
    assert _outer_anchor_label(text) == "Index"


def test_defect_011_honble_sci_pages_keep_their_specific_boundaries() -> None:
    """The optional HON'BLE token must not hide this filing's outer headings."""
    from extraction_review.document_parts import page_starts_application
    from extraction_review.split_repair import _outer_anchor_label

    caption = "IN THE HON’BLE SUPREME COURT OF INDIA\nCIVIL APPELLATE JURISDICTION\n"
    cover = (
        caption + "CIVIL APPEAL NO. OF 2026\nWITH I.A. APPLICATION SEEKING STAY\n"
        "PAPERBOOK\n(FOR THE INDEX, PLEASE SEE INSIDE)\n"
        "ADVOCATE FOR THE APPELLANT"
    )
    main = (
        caption + "CIVIL APPEAL NO. OF 2026\nIN THE MATTER OF:\n"
        "POSITION OF THE PARTIES\nBEFORE THE TRIBUNAL BEFORE THIS COURT"
    )
    application = (
        caption + "I.A. NO. OF 2026\nIN CIVIL APPEAL NO. OF 2026\n"
        "APPLICATION SEEKING AD-INTERIM EX-PARTE STAY\n"
        "MOST RESPECTFULLY SHOWETH"
    )
    filing = (
        caption + "CIVIL APPEAL NO. OF 2026\nFILING INDEX\n"
        "S.No. Particulars Court Fee (In Rs.)\n1. Appeal with affidavit 5000"
    )

    assert _outer_anchor_label(cover) == "Cover Page"
    assert not page_starts_application(cover)
    assert _outer_anchor_label(main) == "Main Petition"
    assert _outer_anchor_label(application) == "Application 1"
    assert _outer_anchor_label(filing) == "Filing Memo"


def test_petition_declaration_reference_does_not_start_application() -> None:
    """A Form-28 body reference cannot split the protected petition range."""
    from extraction_review.document_parts import page_starts_application
    from extraction_review.split_repair import _outer_anchor_label

    text = (
        "9\n3. DECLARATION IN TERMS OF RULE 2(2)\n"
        "The petitioner states that no other petition has been filed.\n"
        "A separate application seeking exemption from filing the certified "
        "copy of the impugned order is being filed herewith.\n"
        "4. DECLARATION IN TERMS OF RULE 4\n"
    )

    assert not page_starts_application(text)
    assert _outer_anchor_label(text) == "Main Petition"


def test_defect_011_record_form_is_not_the_removed_paperbook_index() -> None:
    from extraction_review.split_repair import _outer_anchor_label

    text = (
        "INDEX\nRECORD OF PROCEEDINGS\n"
        "S. NO. DATE OF RECORD OF PROCEEDINGS PAGE NO.\n1.\n2.\n3."
    )

    assert _outer_anchor_label(text) == "Record of Proceedings"


def test_llamaparse_markdown_record_form_is_not_master_index() -> None:
    from extraction_review.split_repair import _outer_anchor_label

    text = (
        "icon: decorative mark\n\n"
        "## <u>**INDEX**</u>\n\n"
        "### RECORD OF PROCEEDINGS\n\n"
        "| S.NO. | PARTICULARS | PAGES |\n"
        "| ----- | ----------- | ----- |\n"
        "| 1.    |             |       |\n"
        "| 2.    |             |       |"
    )

    assert _outer_anchor_label(text) == "Record of Proceedings"


def test_paperbook_index_with_court_fee_columns_is_not_record_of_proceedings() -> None:
    from extraction_review.split_repair import (
        _explicit_unmapped_document_heading,
        _outer_anchor_label,
    )

    opening = (
        "# <u>**INDEX**</u>\n"
        "| S. No<br/>(i) | PARTICULAR<br/>(ii) Court Fee: | "
        "Contents of Paper Book<br/>Part-I<br/>(iii) |\n"
        "| 1. | Listing Proforma | A1 – A |\n"
        "| 3. | Index of record of Proceedings | A |\n"
        "| 8. | Transfer Petition with Affidavit | 1 - 12 |\n"
    )
    continuation = (
        "| 11. | ***ANNEXURE P/3:***<br/>True copy of the FIR | 15 - 21 |\n"
        "| 12. | ***ANNEXURE P/4:***<br/>True copy of the Case status | 22 |\n"
    )
    stay_body = (
        "26\n"
        "2. **That**, it is prayed that, the pleadings contained in the above "
        "transfer petition may be treated as part of this pre sent application "
        "for stay.\n"
        "3. **That**, the Petitioner is a student and would face severe hardships.\n"
        "4. **That**, attending court proceedings in Delhi would obstruct her studies.\n"
    )

    assert _outer_anchor_label(opening) == "Index"
    assert _explicit_unmapped_document_heading(continuation) is None
    assert _outer_anchor_label(stay_body) != "Index"


def test_judgment_argument_page_is_not_an_index() -> None:
    from extraction_review.split_repair import _outer_anchor_label

    text = (
        "3\n"
        "CR-3658-2023 (O&M) 2025:PHHC:173517\n"
        "4. It is contended that the respondent had acquired title only on "
        "28.07.2021 and Section 20 of the Act is not fulfilled.\n"
        "5. It is accordingly prayed that the Revision Petition be allowed "
        "and the impugned order (Annexure P-4) be set aside.\n"
        "6. Per contra, learned counsel for the respondent opposes the petition.\n"
    )

    assert _outer_anchor_label(text) != "Index"


def test_true_copy_foot_stamp_names_the_next_annexure() -> None:
    from extraction_review.document_parts import annexure_ref_in_heading

    text = (
        "Chief Judicial Magistrate, TC Dehra\n"
        "Case Details\n"
        "Case Type POLICE CHALLAN\n"
        "FIR Number 75\n"
        "Year 2024\n"
        "//True Copy// | ANNEXURE-P/4 | 22\n"
    )

    mark = annexure_ref_in_heading(text)
    assert mark is not None
    assert mark.label == "Annexure P-4"


def test_master_index_row_listing_record_of_proceedings_stays_index() -> None:
    from extraction_review.split_repair import _outer_anchor_label

    text = (
        "INDEX\nS.No. Particulars Page No.\n"
        "1.\tOffice Report on Limitation\tA\n"
        "2.\tListing Proforma\tA1-A3\n"
        "3.\tCover page of Paper Book\tA-4\n"
        "4.\tIndex of Record of Proceedings\tA-5"
    )

    assert _outer_anchor_label(text) == "Index"


def test_defect_008_master_index_rows_do_not_become_office_report() -> None:
    from extraction_review.split_repair import (
        _outer_anchor_label,
        repair_compiled_split,
    )

    first_index = (
        "INDEX\n"
        "Sl. No. Particulars of Document Page no. of part to which it belongs\n"
        "1. Court Fee\n"
        "2. Office Report on Limitation A A\n"
        "3. Listing Proforma A1-A2 A1-A2\n"
        "9. Synopsis and List of Dates B-G\n"
        "10. Against the impugned judgment and final Order passed by the\n"
        "Hon'ble High Court of Punjab and Haryana at Chandigarh 1-14\n"
        "11. Special Leave Petition with affidavit 15-23\n"
        "12. Annexure P-1 order of District Judge Rohtak 24-46"
    )
    second_index = (
        "15. ANNEXURE-A death certificates 51-55\n"
        "16. I.A. application for condonation 56-57\n"
        "24. F/M 67\n25. V/A 68"
    )
    office_report = (
        "IN THE SUPREME COURT OF INDIA\n"
        "SPECIAL LEAVE PETITION (CIVIL) OF 2024\n"
        "OFFICE REPORT ON LIMITATION\n"
        "1. The petition is within time."
    )
    texts = {5: first_index, 6: second_index, 7: office_report}
    initial = {
        5: ["Office Report on Limitation"],
        6: ["Index"],
        7: ["Office Report on Limitation"],
    }

    assert _outer_anchor_label(first_index) == "Index"
    repaired, _duplicates = repair_compiled_split(initial, texts, page_count=7)
    assert repaired[5] == ["Index"]
    assert repaired[6] == ["Index"]
    assert repaired[7] == ["Office Report on Limitation"]


def test_defect_001_letter_spaced_index_and_continuations_override_cover() -> None:
    """The server's I N D E X must not become an Office Report row or Cover."""
    from extraction_review.split_repair import _outer_anchor_label

    texts = {
        1: (
            "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION\n"
            "PAPER BOOK\n{COVER PAGE}\n(FOR INDEX PLEASE SEE INSIDE)"
        ),
        2: (
            "I N D E X\n"
            "| S.No. | PARTICULARS | Page No. of part to which it belongs |\n"
            "| 1. | Office Report on Limitation | A |\n"
            "| 2. | Listing Proforma | A1-A2 |\n"
            "| 3. | Cover Page of Paper-Book | A3 |\n"
            "| 9. | Impugned final order | 1-12 |\n"
            "| 10. | Special Leave Petition with Affidavit | 13-23 |"
        ),
        3: (
            "11.\tAPPENDIX - statutory provisions\t23A-23D\n"
            "12.\tANNEXURE-P/1 Circular dated 01.01.1993\t24-54\n"
            "13.\tANNEXURE-P/2 Order dated 31.01.2011\t55-62\n"
            "14.\tANNEXURE-P/3 Order dated 23.11.2015\t63-71"
        ),
        4: (
            "15.\tANNEXURE-P/4 Writ Petition\t72-95\n"
            "16.\tANNEXURE-P/5 Order dated 09.08.2023\t96-98\n"
            "17.\tI.A. Application for certified copy exemption\t99-100\n"
            "18.\tI.A. Application for translation exemption\t101-102\n"
            "19.\tF/M\t103\n20.\tV/A\t104"
        ),
        5: (
            "IN THE SUPREME COURT OF INDIA\nOFFICE REPORT ON LIMITATION\n"
            "1. The Petition is within time."
        ),
    }
    initial = {
        1: ["Cover Page"],
        2: ["Cover Page"],
        3: ["Cover Page"],
        4: ["Cover Page"],
        5: ["Office Report on Limitation"],
    }

    assert _outer_anchor_label(texts[2]) == "Index"
    assert _outer_anchor_label(texts[5]) == "Office Report on Limitation"
    repaired, _duplicates = repair_compiled_split(initial, texts, page_count=5)
    assert repaired[1] == ["Cover Page"]
    assert all(repaired[page] == ["Index"] for page in (2, 3, 4))
    assert repaired[5] == ["Office Report on Limitation"]


def test_defect_011_outer_a_series_owns_nested_p1_and_a3_tail() -> None:
    from extraction_review.split_repair import (
        _annexure_run_bounds,
        _force_annexure_nesting,
    )

    texts = {
        1: "92\nANNEXURE A-2\nOuter exhibit begins",
        2: "ANNEXURE P-1\nInternal exhibit reproduced inside A-2",
        3: "Continuation of the internal exhibit",
        4: "162\nANNEXURE A-3\nOuter exhibit begins",
        5: "Last pages of A-3 with continuous printed folio",
        6: "205\nANNEXURE A-4\nNext outer exhibit",
    }
    bad = {
        1: ["Annexure A-2"],
        2: ["Annexure P-1"],
        3: ["Annexure P-1"],
        4: ["Annexure A-3"],
        5: ["PoA/BR"],
        6: ["Annexure A-4"],
    }

    assert _annexure_run_bounds(texts, 6)[:2] == [
        (1, 3, "Annexure A-2"),
        (4, 5, "Annexure A-3"),
    ]
    repaired = _force_annexure_nesting(bad, texts, 6)
    assert all(repaired[page] == ["Annexure A-2"] for page in range(1, 4))
    assert all(repaired[page] == ["Annexure A-3"] for page in range(4, 6))


def test_defect_011_a15_stamp_wins_over_its_nested_master_index() -> None:
    from extraction_review.document_parts import annexure_label_from_text
    from extraction_review.split_repair import _extend_explicit_memo_of_parties

    text = (
        "BEFORE THE NATIONAL COMPANY LAW APPELLATE TRIBUNAL\n"
        "PRINCIPAL BENCH AT NEW DELHI\nMASTER INDEX\n"
        "S.NO PARTICULARS PAGE NO\n1. Memo of Parties 1\n"
        "2. Synopsis and List of Dates 2-9\n"
        "ANNEXURE A-15\n1876\n303"
    )

    assert annexure_label_from_text(text) == "Annexure A-15"
    texts = {
        1: text,
        2: (
            "BEFORE THE NATIONAL COMPANY LAW APPELLATE TRIBUNAL\n"
            "PRINCIPAL BENCH AT NEW DELHI\n"
            "MEMO OF PARTIES\n1. Appellant\n2. Respondent"
        ),
        3: "359 ANNEXURE A-16\nRECORD OF PROCEEDINGS",
    }
    repaired = _extend_explicit_memo_of_parties(
        {1: ["Annexure A-15"], 2: ["Annexure A-15"], 3: ["Annexure A-16"]},
        texts,
        3,
    )
    assert repaired[2] == ["Annexure A-15"]


def test_defect_011_reported_boundaries_are_repaired_together() -> None:
    """A-2 scans, A-14/A-15, one stay IA, and final Memo stay independent."""
    texts = {
        1: "92\nANNEXURE A-2:",
        2: "93",
        3: "94",
        4: "True typed copy of ANNEXURE A-2\nEIGHTH MEETING OF CREDITORS",
        5: "288\nANNEXURE A-14:\nIN THE NATIONAL COMPANY LAW TRIBUNAL",
        6: "Order Delivered On: 14.10.2025\nContinuation of the order",
        7: (
            "BEFORE THE NATIONAL COMPANY LAW APPELLATE TRIBUNAL\n"
            "MASTER INDEX\nS.NO PARTICULARS PAGE NO\n1. Memo of Parties 1\n"
            "2. Synopsis & List of Dates 2-9\nANNEXURE A-15\n1876\n303"
        ),
        8: "Continuation of the enclosed appellate record",
        9: (
            "ITEM NO.13\nSUPREME COURT OF INDIA\nRECORD OF PROCEEDINGS\n"
            "ANNEXURE A-16\n357"
        ),
        10: (
            "IN THE HON'BLE SUPREME COURT OF INDIA\nI.A. NO. OF 2026\n"
            "APPLICATION SEEKING AD-INTERIM EX-PARTE STAY\n"
            "MOST RESPECTFULLY SHOWETH"
        ),
        11: "2. The Appellant is filing the present Application seeking stay.",
        12: "PRAYER\nThe application may kindly be allowed.",
        13: "FILED BY\nAdvocate on Record for the petitioner",
        14: "IN THE HON'BLE SUPREME COURT OF INDIA\nFILING INDEX",
        15: (
            "BEFORE THE NATIONAL COMPANY LAW APPELLATE TRIBUNAL\n"
            "AMENDED ME\nMO OF PARTIES\n1. Appellant\n1. Respondent"
        ),
        16: "2. Assets Care & Reconstruction ...Respondent No.2",
    }
    bad = {
        1: ["Annexure A-2"],
        4: ["Annexure A-2"],
        5: ["Annexure A-14"],
        6: ["Annexure A-14"],
        7: ["Annexure A-14"],
        8: ["Annexure A-14"],
        9: ["Annexure A-16"],
        10: ["Application 1"],
        11: ["Application 2"],
        12: ["Application 2"],
        13: ["Application 2"],
        14: ["Filing Memo"],
        15: ["Annexure A-15"],
        16: ["Annexure A-15"],
    }

    repaired, _ = repair_compiled_split(bad, texts, page_count=16)

    assert all(repaired[page] == ["Annexure A-2"] for page in range(1, 5))
    assert all(repaired[page] == ["Annexure A-14"] for page in range(5, 7))
    assert all(repaired[page] == ["Annexure A-15"] for page in range(7, 9))
    assert repaired[9] != ["Annexure A-15"]
    assert all(repaired[page] == ["Application 1"] for page in range(10, 14))
    assert repaired[14] == ["Filing Memo"]
    assert repaired[15] == ["Memo of Parties"]
    assert repaired[16] == ["Memo of Parties"]


def test_defect_011_split_amended_memo_heading_is_recovered() -> None:
    from extraction_review.split_repair import _outer_anchor_label

    text = (
        "BEFORE THE NATIONAL COMPANY LAW APPELLATE TRIBUNAL\n"
        "PRINCIPAL BENCH AT NEW DELHI\nCOMPANY APPEAL (AT) NO. 1876 OF 2025\n"
        "IN THE MATTER OF:\nM/S MEHAR BHOOMI BHAWAN PVT LTD. ...Appellant\n"
        "VERSUS\nMR SHASHI BHUSHAN PRASAD ...Respondent\n"
        "AMENDED ME\nMO OF PARTIES\n1. Appellant\n2. Respondent No. 1"
    )

    assert _outer_anchor_label(text) == "Memo of Parties"


def test_order_prose_with_application_references_is_not_index() -> None:
    from extraction_review.split_repair import _outer_anchor_label

    assert (
        _outer_anchor_label(
            "The case was dismissed in default.\n"
            "5. Accordingly the present application for recall was filed.\n"
            "6. A perusal of the application shows delay.\n"
            "7. The second application for recall was filed later.\n"
            "8. Objections to the application for condonation were filed.\n2"
        )
        != "Index"
    )


def test_numbered_judgment_paragraphs_are_not_index_continuation() -> None:
    from extraction_review.split_repair import _looks_like_index_continuation

    text = (
        "33\nWP1230 OF 2024-F.DOC\n"
        "80. Applying the above proposition to the matter in hand, the Court "
        "must prevent a miscarriage of justice.\n"
        "81. Plaintiff/petitioner was thrown out as having no locus to "
        "challenge the secured creditor.\n"
        "82. Application filed before the trial Court is only on the ground "
        "that the suit is barred by law.\n"
        "83. Secondly, the application was not filed on any other grounds.\n"
        "33"
    )

    assert not _looks_like_index_continuation(text)


def test_repeated_wp_document_headers_keep_judgment_pages_out_of_index() -> None:
    from extraction_review.split_repair import (
        _looks_like_index_continuation,
        _outer_anchor_label,
    )

    pages = (
        (
            "3\nWP1230 0F 2024-F.DOC\n"
            "5. Petitioner filed Commercial Suit No. 2/2023 and an application.\n"
            "6. Vide order dated 2.11.2023 the Court rejected the application.\n"
            "7. Heard learned Counsel for the Petitioner and Respondent.\n"
            "8. The petitioner would submit that the order is incorrect."
        ),
        (
            "9\nWP1230 OF 2024-F.DOC\n"
            "19. Mr Lotlikar submits that the petitioner filed an appeal.\n"
            "20. The plaintiff cannot be considered an aggrieved party.\n"
            "21. The respondent submits that allegations of fraud are absent.\n"
            "22. The application under Section 17 was filed later."
        ),
        (
            "24\nWP1230 OF 2024-F.DOC\n"
            "54. Plaint paragraph 20 refers to the pending application.\n"
            "55. Plaintiff filed an intervention application before the Court.\n"
            "56. Defendant no.1 took a different stand before the Court.\n"
            "57. Plaintiff approached the DRT by filing an application."
        ),
        (
            "32\nWP1230 OF 2024-F.DOC\n"
            "77. Submission of Mr Desai concerns an application for rejection.\n"
            "78. Application for rejection of plaint is not on locus.\n"
            "79. The Court exercises supervisory jurisdiction sparingly.\n"
            "80. The petitioner therefore cannot seek a different conclusion."
        ),
    )

    for text in pages:
        assert not _looks_like_index_continuation(text)
        assert _outer_anchor_label(text) != "Index"


def test_explicit_outer_stamp_wins_over_local_annexure_number() -> None:
    from extraction_review.document_parts import annexure_label_from_text

    text = "IN THE HIGH COURT\nWrit Petition\nAnnexure No. 1\nCopy of the order\n"
    assert annexure_label_from_text(text) is None
    assert annexure_label_from_text(text + "32\nANNEXURE P-2") == "Annexure P-2"


def test_geometry_rebuilt_index_row_is_not_an_annexure_stamp() -> None:
    """Continued master Index rows must not open an early P-1/P-7 run."""
    from extraction_review.document_parts import annexure_label_from_text

    p1_continuation = (
        "10.\nSpecial Leave Petition with Affidavit.\n"
        "11.\nAPPENDIX A\n22-25\n12:\nANNEXURE P-1;\n"
        "True copy of the registered Lease Deed\n26-58\n"
        "13.\nANNEXURE P-2;\n59-74\n"
        "12.\tANNEXURE P-1; True copy of the registered Lease Deed\t26-58\n"
    )
    p7_continuation = (
        "Copy of the Final Arbitral Award\n18.\n120-149\n"
        "ANNEXURE P-7:\n150-172\nTrue copy of the Petition\n"
        "18.\tANNEXURE P-7: True copy of the Petition\t150-172\n"
    )

    assert annexure_label_from_text(p1_continuation) is None
    assert annexure_label_from_text(p7_continuation) is None


def test_master_index_continuation_block_is_restored_before_annexure_repair() -> None:
    from extraction_review.split_repair import _restore_index_bridge_pages

    texts = {
        1: "INDEX\nS.No. Particulars Page No.\n1. Synopsis B-M",
        2: (
            "10.\nSpecial Leave Petition with Affidavit\n11.\nAPPENDIX A\n"
            "22-25\n12.\nANNEXURE P-1\n26-58\n13.\n"
            "ANNEXURE P-2\n59-74\n"
            "12.\tANNEXURE P-1 Lease deed\t26-58"
        ),
        3: (
            "Copy of Final Award\n18.\n120-149\nANNEXURE P-7\n150-172\n"
            "18.\tANNEXURE P-7 Petition\t150-172"
        ),
        4: ("Filing Memo\n647\nVakalatnama\n648-650\nMemo of Parties\n651-653"),
        5: (
            "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION\n"
            "FORM 28\nPOSITION OF PARTIES"
        ),
    }
    bad = {
        1: ["Index"],
        2: ["Annexure P-1"],
        3: ["Annexure P-7"],
        4: ["Annexure P-7"],
        5: ["Main Petition"],
    }

    restored = _restore_index_bridge_pages(bad, texts)

    assert all(restored[page] == ["Index"] for page in range(1, 5))
    assert restored[5] == ["Main Petition"]


def test_index_application_wins_over_annexure_references_in_its_title() -> None:
    from extraction_review.split_audit import map_index_particulars_to_part

    assert (
        map_index_particulars_to_part(
            "I.A. No. 2026: Application for exemption from filing official "
            "translation and certified copies of Annexure P-1 and P-8."
        )
        == "Application 1"
    )


def test_index_range_uses_supported_volume_offset_for_missing_folios() -> None:
    from extraction_review.split_audit import IndexPrintedRow
    from extraction_review.split_repair import _physical_pages_for_index_row

    # Printed 26-58 is physically 54-86. A few interior footers are missing,
    # but several observed pages independently support the +28 offset.
    folios = {
        54: ("number", 26, ""),
        55: ("number", 27, ""),
        60: None,
        85: ("number", 57, ""),
        86: ("number", 58, ""),
        # A later volume uses a different +30 offset and must not win P-1.
        203: ("number", 173, ""),
        204: ("number", 174, ""),
    }
    row = IndexPrintedRow("Annexure P-1", "Lease deed", "number", 26, 58)

    assert _physical_pages_for_index_row(row, folios, 683) == list(range(54, 87))


def test_index_range_uses_nearby_folios_when_own_footers_are_unreadable() -> None:
    from extraction_review.split_audit import IndexPrintedRow
    from extraction_review.split_repair import _physical_pages_for_index_row

    # P-1 itself has no readable footer, but the next indexed exhibit proves
    # the Volume-I physical-minus-printed offset is +28.
    folios = {
        103: ("number", 75, ""),
        104: ("number", 76, ""),
        105: ("number", 77, ""),
        203: ("number", 173, ""),
        204: ("number", 174, ""),
        205: ("number", 175, ""),
    }
    row = IndexPrintedRow("Annexure P-1", "Lease deed", "number", 26, 58)

    assert _physical_pages_for_index_row(row, folios, 683) == list(range(54, 87))


def test_index_range_ignores_repeated_internal_document_folios() -> None:
    from extraction_review.split_audit import IndexPrintedRow
    from extraction_review.split_repair import _physical_pages_for_index_row

    # The outer paper book uses +28. A reproduced judgment much later in the
    # bundle repeats 26 and 58; global first/last endpoints must not join the
    # two unrelated runs into one giant Annexure.
    folios = {
        55: ("number", 27, ""),
        56: ("number", 28, ""),
        84: ("number", 56, ""),
        85: ("number", 57, ""),
        86: ("number", 58, ""),
        426: ("number", 26, ""),
        458: ("number", 58, ""),
    }
    row = IndexPrintedRow("Annexure P-1", "Lease deed", "number", 26, 58)

    assert _physical_pages_for_index_row(row, folios, 683) == list(range(54, 87))


def test_master_volume_offsets_confine_printed_ranges_to_their_volume() -> None:
    from extraction_review.split_repair import _master_volume_offsets

    texts = {
        3: (
            "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION\n"
            "VOL-I\nPages A to 172\nPAPER BOOK\n(PLEASE SEE INDEX INSIDE)"
        ),
        201: (
            "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION\n"
            "VOL-II\nPages 173 to 653\nPAPER BOOK\n(PLEASE SEE INDEX INSIDE)"
        ),
    }
    folios = {
        29: ("number", 1, ""),
        30: ("number", 2, ""),
        31: ("number", 3, ""),
        198: ("number", 170, ""),
        199: ("number", 171, ""),
        200: ("number", 172, ""),
        203: ("number", 173, ""),
        204: ("number", 174, ""),
        205: ("number", 175, ""),
        681: ("number", 651, ""),
        682: ("number", 652, ""),
        683: ("number", 653, ""),
    }

    assert _master_volume_offsets(texts, folios, 683) == [
        (1, 172, 4, 200, 28),
        (173, 653, 202, 683, 30),
    ]


def test_index_recovers_one_explicit_annexure_row_split_across_pages() -> None:
    from extraction_review.split_audit import aligned_index_printed_rows

    parts = {1: ["Index"], 2: ["Index"]}
    texts = {
        1: (
            "16.\tANNEXURE P-5: Award dated 10.01.2020\t105-119\n"
            "17. ANNEXURE P-6:\nTrue copy of the Final Arbitral Award"
        ),
        2: (
            "passed by the Tribunal\n120-149\n"
            "18.\tANNEXURE P-7: Petition under Section 34\t150-172"
        ),
    }

    rows = aligned_index_printed_rows(parts, texts)
    recovered = [row for row in rows if row.mapped_part == "Annexure P-6"]

    assert len(recovered) == 1
    assert (recovered[0].start, recovered[0].end) == (120, 149)


def test_two_volume_index_recovers_missing_main_p9_and_back_matter_ranges() -> None:
    from extraction_review.split_audit import aligned_index_printed_rows

    parts = {page: ["Index"] for page in range(1, 5)}
    texts = {
        1: "9.\tIMPUGNED ORDERS\t1-4",
        2: (
            "10.\nSpecial Leave Petition with Affidavit.\n"
            "11.\tAPPENDIX A\t22-25\n"
            "19.\tANNEXURE P-8: Second stay application\t173-628"
        ),
        3: (
            "20.\tI.A. Application for certified copies\t629-630\n"
            "21.\tI.A. Application for translation\t631-632\n"
            "22.\tI.A. Application for additional documents\t633-636\n"
            "23. ANNEXURE P-9;"
        ),
        4: (
            "True copies of High Court orders 637-646\n"
            "24, Filing Memo 647\n"
            "25, Vakalatnama 648-650\n"
            "26, Memo of Parties 651-653"
        ),
    }

    rows = aligned_index_printed_rows(parts, texts)
    ranges = {row.mapped_part: (row.start, row.end) for row in rows if row.mapped_part}

    assert ranges["Main Petition"] == (5, 21)
    assert ranges["Annexure P-9"] == (637, 646)
    assert ranges["Filing Memo"] == (647, 647)
    assert ranges["Vakalatnama"] == (648, 650)
    assert ranges["Memo of Parties"] == (651, 653)


def test_inline_filing_index_with_court_fee_is_filing_memo() -> None:
    from extraction_review.split_repair import _outer_anchor_label

    text = (
        "IN THE SUPREME COURT OF INDIA CIVIL ORIGINAL JURISDICTION "
        "ARBITRATION PETITION NO. OF 2025 IN THE MATTER OF: "
        "EASY HANDLING LLC …PETITIONER VERSUS PRADHAN AIR EXPRESS PVT. LTD. "
        "…RESPONDENT FILING INDEX S.No. Particulars Court Fee (In Rs.) "
        "1. Arbitration Petition with 5000 affidavit "
        "2. Vakalatnama And Memo 10"
    )

    assert _outer_anchor_label(text) == "Filing Memo"


def test_affidavit_in_support_keeps_its_apostille() -> None:
    texts = {
        1: (
            "IN THE SUPREME COURT OF INDIA\n"
            "ARBITRATION PETITION NO. OF 2025\nMOST RESPECTFULLY SHOWETH"
        ),
        2: (
            "IN THE SUPREME COURT OF INDIA\n"
            "ARBITRATION PETITION NO. OF 2025\n"
            "AFFIDAVIT IN SUPPORT OF THE PETITION UNDER RULE 2(h)\n"
            "I, Koba Lakia, do hereby solemnly affirm"
        ),
        3: "VERIFICATION\nThe Deponent verifies the affidavit.\nDEPONENT",
        4: (
            "APOSTILLE\n(Convention de La Haye du 5 octobre 1961)\n"
            "has been signed by: Shorena Khaindrava"
        ),
        5: (
            "Registration number of the notarial act #251548246\n"
            "Authentication of the signature\nNotary Public"
        ),
        6: "ANNEXURE A-1\nCERTIFIED TRUE COPY OF THE RESOLUTION",
    }
    seeded = {page: ["Main Petition"] for page in range(1, 7)}

    repaired, _ = repair_compiled_split(seeded, texts, page_count=6)

    assert repaired[1] == ["Main Petition"]
    assert all(repaired[page] == ["Affidavit"] for page in range(2, 6))
    assert repaired[6] == ["Annexure A-1"]


def test_apostille_pages_stay_inside_annexure_a1() -> None:
    """Notarial pages between A-1 and A-3 are not a second petition."""
    texts = {
        1: (
            "IN THE SUPREME COURT OF INDIA\n"
            "ARBITRATION PETITION NO. OF 2025\nMOST RESPECTFULLY SHOWETH"
        ),
        2: (
            "ANNEXURE A-1\nEASY HANDLING LLC\n"
            "CERTIFIED TRUE COPY OF THE RESOLUTION PASSED AT THE MEETING "
            "OF THE PARTNERS"
        ),
        3: (
            "IN THE SUPREME COURT OF INDIA\n"
            "ARBITRATION PETITION NO. OF 2025\nIN THE MATTER OF\n"
            "Easy Handling LLC ...Petitioner\nVersus\n"
            "Pradhaan Air Express Pvt. Ltd. ...Respondent\n"
            "POSITION OF THE PARTIES\nMOST RESPECTFULLY SHOWETH:\n"
            "The company resolved to authorise the petition."
        ),
        4: (
            "Ministry of Justice of Georgia\nAPOSTILLE "
            "(Convention de La Haye du 5 octobre 1961)\n"
            "Country: Georgia"
        ),
        5: (
            "Registration number of the notarial act #251548694\n"
            "Name of the notarial act Authentication of the signature\n"
            "Notary Public Shorena Khaindrava"
        ),
        6: (
            "ANNEXURE A-3\nTERMINATION and REFUND NOTICE\n"
            "To: Nipun ANAND PRADHAAN AIR EXPRESS PVT LTD"
        ),
    }
    seeded = {
        1: ["Main Petition"],
        2: ["Annexures"],
        3: ["Main Petition"],
        4: ["Main Petition"],
        5: ["Annexures"],
        6: ["Annexures"],
    }

    repaired, _ = repair_compiled_split(seeded, texts, page_count=6)

    assert repaired[1] == ["Main Petition"]
    assert all(repaired[page] == ["Annexure A-1"] for page in range(2, 6))
    assert repaired[6] == ["Annexure A-3"]


def test_abbreviated_volume_heading_is_a_master_volume_cover() -> None:
    from extraction_review.split_audit import aligned_index_printed_rows
    from extraction_review.split_repair import _looks_like_volume_cover

    text = (
        "IN THE SUPREME COURT OF INDIA\n"
        "SPECIAL LEAVE PETITION (C) NO. OF 2026\n"
        "VOL- II\nPages 173 to 653\nPAPER BOOK\n"
        "(PLEASE SEE INDEX INSIDE)"
    )

    assert _looks_like_volume_cover(text)

    rows = aligned_index_printed_rows(
        {1: ["Index"], 100: ["Cover Page"], 101: ["Index"]},
        {
            1: "1.\tANNEXURE P-1: First volume exhibit\t26-58",
            100: text,
            101: "23.\tANNEXURE P-9: Second volume exhibit\t637-646",
        },
    )
    assert any(row.mapped_part == "Annexure P-9" for row in rows)


def test_filing_index_and_cash_accounts_receipt_do_not_join_main_petition() -> None:
    """Arbitration petition back matter keeps four independent boundaries."""
    texts = {
        1: (
            "IN THE SUPREME COURT OF INDIA\nCIVIL ORIGINAL JURISDICTION\n"
            "ARBITRATION PETITION NO. OF 2025\nIN THE MATTER OF APPOINTMENT "
            "OF ARBITRAL TRIBUNAL\nMOST RESPECTFULLY SHOWETH"
        ),
        2: "Grounds and prayer in the accompanying Arbitration Petition",
        3: "VERIFICATION\nVerified at New Delhi\nDEPONENT",
        4: (
            "IN THE SUPREME COURT OF INDIA\nCIVIL ORIGINAL JURISDICTION\n"
            "ARBITRATION PETITION NO. OF 2025\nFILING INDEX\n"
            "S. No. Particulars No. of Copies Court Fee\n1. Petition with affidavit"
        ),
        5: (
            "IN THE SUPREME COURT OF INDIA\nVAKALATNAMA\n"
            "I appoint and retain the Advocate-on-Record"
        ),
        6: (
            "SUPREME COURT OF INDIA\n(CASH & ACCOUNTS-II)\n"
            "Received from Shri/Ms. Easy Handling LLC\n(Rupees Five Hundred)"
        ),
    }
    bad = {page: ["Main Petition"] for page in range(1, 7)}

    repaired, _ = repair_compiled_split(bad, texts, page_count=6)

    assert all(repaired[page] == ["Main Petition"] for page in range(1, 4))
    assert repaired[4] == ["Filing Memo"]
    assert "Vakalatnama" in repaired[5]
    assert repaired[6] == ["Court Fees"]


def test_indexed_main_range_cannot_overwrite_filing_and_court_fee_headings(
    monkeypatch,
) -> None:
    from extraction_review import split_repair
    from extraction_review.split_audit import IndexPrintedRow

    monkeypatch.setattr(
        split_repair,
        "aligned_index_printed_rows",
        lambda _parts, _text: [
            IndexPrintedRow(
                mapped_part="Main Petition",
                particulars="Arbitration Petition with affidavit",
                kind="number",
                start=1,
                end=4,
            )
        ],
    )
    texts = {
        1: (
            "IN THE SUPREME COURT OF INDIA\nARBITRATION PETITION\n"
            "MOST RESPECTFULLY SHOWETH\n1"
        ),
        2: "Petition grounds and prayer\n2",
        3: (
            "IN THE SUPREME COURT OF INDIA\nFILING INDEX\n"
            "S. No. Particulars No. of Copies Court Fee\n3"
        ),
        4: (
            "SUPREME COURT OF INDIA\n(CASH & ACCOUNTS-II)\n"
            "Received from Shri/Ms. Petitioner\n(Rupees Five Hundred)\n4"
        ),
    }
    parts = {
        1: ["Main Petition"],
        2: ["Main Petition"],
        3: ["Filing Memo"],
        4: ["Court Fees"],
    }

    repaired = split_repair._apply_indexed_outer_document_ranges(
        parts, texts, page_count=4
    )

    assert repaired[1] == ["Main Petition"]
    assert repaired[2] == ["Main Petition"]
    assert repaired[3] == ["Filing Memo"]
    assert repaired[4] == ["Court Fees"]


def test_later_printed_annexures_survive_incomplete_index_ocr() -> None:
    """A chained stamped sequence wins when Index OCR captured only P-1."""
    from extraction_review.split_repair import _demote_unmentioned_annexures

    texts = {
        1: "INDEX\nS.No. Particulars Page No.\n1. ANNEXURE P-1 Order 31-34",
        2: "ANNEXURE P-1\nORDER",
        3: "ANNEXURE P-2\nORDER",
        4: "ANNEXURE P-3\nORDER",
        5: "ANNEXURE P-4\nORDER",
        6: "ANNEXURE P-5\nORDER",
        7: "ANNEXURE P-6\nORDER",
        8: "ANNEXURE P-8\nORDER",
        9: "ANNEXURE P-9\nORDER",
        10: "ANNEXURE P-11\nORDER",
    }
    page_parts = {
        1: ["Index"],
        2: ["Annexure P-1"],
        3: ["Annexure P-2"],
        4: ["Annexure P-3"],
        5: ["Annexure P-4"],
        6: ["Annexure P-5"],
        7: ["Annexure P-6"],
        8: ["Annexure P-8"],
        9: ["Annexure P-9"],
        10: ["Annexure P-11"],
    }

    repaired = _demote_unmentioned_annexures(page_parts, texts)

    assert repaired == page_parts


def test_isolated_far_annexure_stamp_does_not_bypass_index_inventory() -> None:
    from extraction_review.split_repair import _demote_unmentioned_annexures

    texts = {
        1: "INDEX\nS.No. Particulars Page No.\n1. ANNEXURE P-1 Order 31-34",
        2: "ANNEXURE P-1\nORDER",
        3: "ANNEXURE P-9\nUnrelated reproduced paper",
    }
    repaired = _demote_unmentioned_annexures(
        {1: ["Index"], 2: ["Annexure P-1"], 3: ["Annexure P-9"]}, texts
    )

    assert repaired == {1: ["Index"], 2: ["Annexure P-1"]}


def test_layout_ranges_keep_annexure_body_and_close_at_outer_applications() -> None:
    texts = {
        1: "INDEX\nS.No. Particulars Page No.\n"
        "1.\tANNEXURE P-6 Writ Petition\t65-68\n"
        "2.\tANNEXURE P-7 Order\t69\n"
        "3.\tI.A. NO. Application for exemption\t70-71\n"
        "4.\tI.A. NO. Application for condonation\t72-73\n",
        2: "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION\nQUESTIONS OF LAW",
        3: "ANNEXURE P-6\nIN THE HIGH COURT\nWRIT PETITION\n65",
        4: "IN THE HIGH COURT\nAFFIDAVIT\n66",
        5: "APPLICATION FOR SUBSTITUTION\nIn the writ petition\n67",
        6: "annexure continuation\n68",
        7: "ANNEXURE P-7\nORDER\n69",
        8: "IN THE SUPREME COURT OF INDIA\nAPPLICATION FOR EXEMPTION\n70",
        9: "application body\n71",
        10: "IN THE SUPREME COURT OF INDIA\nAPPLICATION FOR CONDONATION\n72",
        11: "application body\n73",
    }
    repaired, _ = repair_compiled_split(
        {1: ["Index"], 2: ["Main Petition"]}, texts, page_count=11
    )
    assert all(repaired[p] == ["Annexure P-6"] for p in range(3, 7))
    assert repaired[7] == ["Annexure P-7"]
    assert all(repaired[p] == ["Application 1"] for p in (8, 9))
    assert all(repaired[p] == ["Application 2"] for p in (10, 11))


def test_annexure_range_reclaims_internal_tribunal_application() -> None:
    texts = {
        1: (
            "ANNEXURE P-29\n"
            "BEFORE THE DEBTS RECOVERY APPELLATE TRIBUNAL AT MUMBAI\n"
            "INTERIM APPLICATION NO. 5 OF 2023\n423"
        ),
        2: ("INTERIM APPLICATION FOR WITHDRAWAL\nMAY IT PLEASE YOUR LORDSHIP\n424"),
        3: "1. The Applicant filed the present appeal.\n425",
        4: "PRAYERS\nAdvocate for the Applicant\n426",
        5: "VERIFICATION\nApplicant\n427",
        6: "ANNEXURE P-30\nORDER DATED 02.01.2024\n428",
    }
    bad = {
        1: ["Annexure P-29"],
        2: ["Application 1"],
        3: ["Application 1"],
        4: ["Application 1"],
        5: ["Application 1"],
        6: ["Annexure P-30"],
    }

    repaired, _ = repair_compiled_split(bad, texts, page_count=6)

    assert all(repaired[page] == ["Annexure P-29"] for page in range(1, 6))
    assert repaired[6] == ["Annexure P-30"]


def test_repair_keeps_sci_main_petition_and_nests_high_court_writ() -> None:
    page_parts = {
        1: ["Cover Page"],
        2: ["Index"],
        13: ["Listing Proforma"],
        15: ["Main Petition"],
    }
    for page in range(16, 24):
        page_parts[page] = ["Main Petition"]
    # Llama wrongly labels the High Court annexure as Main Petition.
    for page in range(76, 100):
        page_parts[page] = ["Main Petition"]
    page_parts[28] = ["Advocate's Checklist"]  # state checklist false positive
    texts = {
        1: "IN THE SUPREME COURT OF INDIA\nCIVIL APPELLATE JURISDICTION\nSPECIAL LEAVE PETITION",
        2: "INDEX\nS.No. PARTICULARS Page No. of part\nPart – I",
        13: "PROFORMA FOR FIRST LISTING\nThe case pertains to",
        15: (
            "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION\n"
            "Under Article 136\nQUESTIONS OF LAW"
        ),
        23: "PRAYER FOR INTERIM RELIEF",
        28: (
            "ANNEXURE P-1\nO.No. Housing/D-3/Check List/Year 93\n"
            "Commissioner for Co-operation\nCheck List in registration of Housing Societies"
        ),
        50: "checklist body continuation",
        76: (
            "ANNEXURE-P/4\nIN THE HIGH COURT OF JUDICATURE OF BOMBAY\n"
            "WRIT PETITION NO OF 2015"
        ),
        79: "MOST RESPECTFULLY SHOWETH THAT:\nTHE HUMBLE PETITION",
        99: "prayer of the high court writ",
        100: "foot\nANNEXURE-P/5\n96",
        101: "high court order body",
        103: (
            "IN THE SUPREME COURT OF INDIA\nI.A. NO. ____ of 2025\n"
            "IN SPECIAL LEAVE PETITION"
        ),
        105: "IN THE SUPREME COURT OF INDIA\nVAKALATNAMA",
    }
    for page in range(1, 106):
        texts.setdefault(page, "continuation body")

    repaired, duplicates = repair_compiled_split(page_parts, texts, page_count=105)
    assert repaired[15] == ["Main Petition"]
    assert repaired[23] == ["Main Petition"]
    assert repaired[28] == ["Annexure P-1"]
    assert repaired[50] == ["Annexure P-1"]
    assert repaired[76] == ["Annexure P-4"]
    assert repaired[79] == ["Annexure P-4"]
    assert repaired[99] == ["Annexure P-4"]
    assert repaired[100] == ["Annexure P-5"]
    assert repaired[103][0].startswith("Application")
    assert repaired[105] == ["Vakalatnama"]
    # Longer HC block must not remain Main Petition.
    assert repaired.get(77) != ["Main Petition"]
    assert repaired[76] == ["Annexure P-4"]
    assert repaired[1] == ["Cover Page"]
    # SCI Main Petition first-run survives; HC island was nested away.
    assert all(repaired.get(page) != ["Main Petition"] for page in range(76, 100))
    # Pre-nest duplicate signal: Llama labeled HC pages as Main Petition.
    main_dupes = [hit for hit in duplicates if hit.part == "Main Petition"]
    assert main_dupes
    assert main_dupes[0].kept_span[0] <= 15


def test_repair_keeps_first_vakalatnama_and_flags_duplicate() -> None:
    page_parts = {
        40: ["Vakalatnama"],
        41: ["Vakalatnama"],
        90: ["Vakalatnama"],
        91: ["Vakalatnama"],
    }
    texts = {
        40: "IN THE SUPREME COURT OF INDIA\nVAKALATNAMA",
        41: "acceptance body",
        90: "IN THE HIGH COURT OF JUDICATURE\nVAKALATNAMA",
        91: "nested vakalatnama body",
    }
    for page in range(1, 92):
        texts.setdefault(page, "body")
    # Without annexure stamps the HC vakalatnama is a second outer island.
    repaired, duplicates = repair_compiled_split(page_parts, texts, page_count=91)
    assert repaired[40] == ["Vakalatnama"]
    assert repaired[41] == ["Vakalatnama"]
    assert 90 not in repaired
    assert 91 not in repaired
    assert any(hit.part == "Vakalatnama" for hit in duplicates)


def test_repair_keeps_sci_cover_with_article_136_caption() -> None:
    """Real SCI covers print Article 136 + PAPER BOOK / FOR INDEX SEE INSIDE."""
    cover = (
        "IN THE SUPREME COURT OF INDIA\n"
        "CIVIL APPELLATE JURISDICTION\n"
        "[Order XXI Rule 3(1)(a) of SC Rules 2013]\n"
        "SPECIAL LEAVE PETITION (CIVIL) NO. _______OF 2026\n"
        "(Under Article 136 of the Constitution of India)\n"
        "[Against the Impugned Order dated 31.10.2025]\n"
        "IN THE MATTER OF:\nAdarsh Sharma\n...Petitioner\nVersus\nHarsh Sharma\n"
        "...Respondent\nWITH\nIA.NO.___________OF 2026\n"
        "APPLICATION FOR ADDITIONAL DOCUMENTS\n"
        "PAPER BOOK\n(FOR INDEX KINDLY SEE INSIDE)\n"
        "VIJAY KASANA\nADVOCATE FOR THE PETITIONER"
    )
    petition = (
        "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION\n"
        "Under Article 136\nQUESTIONS OF LAW\nMOST RESPECTFULLY SHOWETH"
    )
    page_parts = {1: ["Main Petition"], 10: ["Main Petition"]}
    texts = {1: cover, 10: petition}
    for page in range(1, 12):
        texts.setdefault(page, "body")
    repaired, _ = repair_compiled_split(page_parts, texts, page_count=11)
    assert repaired[1] == ["Cover Page"]
    assert repaired[10] == ["Main Petition"]


def test_repair_index_continuation_and_blank_impugned_before_petition() -> None:
    page_parts: dict[int, list[str]] = {}
    texts = {
        1: (
            "IN THE SUPREME COURT OF INDIA\nCIVIL APPELLATE JURISDICTION\n"
            "SPECIAL LEAVE PETITION\nPAPER BOOK\n(FOR INDEX KINDLY SEE INSIDE)"
        ),
        2: "INDEX\nS.No. PARTICULARS Page No.\n1. Office Report on Limitation 1\n"
        "2. Listing Proforma 2\n3. Synopsis 3",
        3: (
            "11. Special Leave Petition along with Affidavit.\n"
            "12. Appendix: Section 10\n"
            "13. Annexure P-1: A true copy of the plaint\n"
            "14. Annexure P-2: A true copy of the order\n"
            "15. Annexure P-3: A true copy of the order"
        ),
        4: "OFFICE REPORT ON LIMITATION\n1. The Special Leave Petition is within Limitation.",
        5: "PROFORMA FOR FIRST LISTING\nThe case pertains to",
        6: "SYNOPSIS\nThe instant Special Leave Petition",
        7: "LIST OF DATES AND EVENTS\n1964 On or about",
        8: "LOD continuation body with annexure references",
        9: "1",
        10: "2",
        11: "3",
        12: (
            "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION (CIVIL)\n"
            "POSITION OF PARTIES\nMOST RESPECTFULLY SHOWETH:\n1. The instant"
        ),
        13: "Grounds continuation A. Because",
        14: "APPENDIX – A\nCODE OF CIVIL PROCEDURE",
        15: "ANNEXURE-P1\nplaint body",
    }
    for page in range(1, 16):
        texts.setdefault(page, "body")
    repaired, _ = repair_compiled_split(page_parts, texts, page_count=15)
    assert repaired[1] == ["Cover Page"]
    assert repaired[2] == ["Index"]
    assert repaired[3] == ["Index"]
    assert repaired[4] == ["Office Report on Limitation"]
    assert repaired[5] == ["Listing Proforma"]
    assert repaired[6] == ["Synopsis"]
    assert repaired[7] == ["List of Dates & Events"]
    assert "Impugned Order" not in repaired.get(9, [])
    assert "Impugned Order" not in repaired.get(11, [])
    assert repaired[12] == ["Main Petition"]
    assert repaired[14] == ["Appendix"]
    assert repaired[15] == ["Annexure P-1"]


def test_index_main_range_does_not_absorb_explicit_appendix_continuation() -> None:
    texts = {
        1: ("INDEX\n1.\tSpecial Leave Petition with affidavit and Appendix\t1-11"),
        2: (
            "IN THE SUPREME COURT OF INDIA\n"
            "SPECIAL LEAVE PETITION (CIVIL)\n"
            "MOST RESPECTFULLY SHOWETH\n1"
        ),
        11: (
            "APPENDIX\n"
            "I. Section 2 of the governing Act\n"
            "II. Section 8 of the governing Act\n10"
        ),
        12: (
            "III. 4. Application for registration shall be made in the "
            "prescribed form.\n11"
        ),
    }
    for page in range(3, 11):
        texts[page] = f"Petition body paragraph {page}.\n{page - 1}"

    repaired, _ = repair_compiled_split(
        {page: ["Main Petition"] for page in range(2, 13)} | {1: ["Index"]},
        texts,
        page_count=12,
    )

    assert all(repaired[page] == ["Main Petition"] for page in range(2, 11))
    assert repaired[11] == ["Appendix"]
    assert repaired[12] == ["Appendix"]


def test_explicit_appendix_reclaims_main_labeled_final_sheet_without_index() -> None:
    texts = {page: f"Petition body paragraph {page}." for page in range(1, 10)}
    texts[1] = (
        "IN THE SUPREME COURT OF INDIA\n"
        "SPECIAL LEAVE PETITION (CIVIL)\n"
        "MOST RESPECTFULLY SHOWETH"
    )
    texts[9] = "PRAYER FOR INTERIM RELIEF\nAdvocate for the Petitioner"
    texts[10] = (
        "APPENDIX\n"
        "I. Section 2 [(16), Maharashtra Cooperative Societies Act]\n"
        "II. Section 8 - Application for registration"
    )
    texts[11] = (
        "III. 4. Application for registration and registration fees shall "
        "be submitted to the Registrar."
    )

    repaired, _ = repair_compiled_split(
        {page: ["Main Petition"] for page in range(1, 12)},
        texts,
        page_count=11,
    )

    assert all(repaired[page] == ["Main Petition"] for page in range(1, 10))
    assert repaired[10] == ["Appendix"]
    assert repaired[11] == ["Appendix"]


def test_index_range_uses_observed_end_folio_before_physical_length() -> None:
    from extraction_review.split_repair import _apply_indexed_outer_document_ranges

    texts = {
        1: "INDEX\n1.\tSpecial Leave Petition alongwith Affidavit\t36-66",
        2: "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION\nSHOWETH\n36",
        3: "Petition grounds continue.\n42",
        4: "IN THE SUPREME COURT OF INDIA\nCERTIFICATE\nAOR certificate\n64",
        5: "IN THE SUPREME COURT OF INDIA\nAFFIDAVIT\nDEPONENT\n65",
        6: "Affidavit continuation.\n66",
        7: "ANNEXURE P-1\nFacility Agreement\n67",
    }
    repaired = _apply_indexed_outer_document_ranges(
        {
            1: ["Index"],
            2: ["Main Petition"],
            3: ["Main Petition"],
            4: ["AOR's Certificate"],
            5: ["Affidavit"],
            6: ["Affidavit"],
            7: ["Annexure P-1"],
        },
        texts,
        page_count=7,
    )

    assert repaired[6] == ["Affidavit"]
    assert repaired[7] == ["Annexure P-1"]


def test_master_index_impugned_range_overrides_stray_index_scan_label() -> None:
    from extraction_review.split_repair import _apply_indexed_outer_document_ranges

    texts = {
        1: "INDEX\n10.\tCopy of the impugned final Judgment and Order\t1-35",
        2: "1",
        3: "2",
        4: "33",
        5: "34",
        6: "35",
        7: "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION\nSHOWETH\n36",
    }
    repaired = _apply_indexed_outer_document_ranges(
        {
            1: ["Index"],
            2: ["Synopsis"],
            3: ["Impugned Order"],
            4: ["Index"],
            5: ["Unidentified"],
            6: ["Unidentified"],
            7: ["Main Petition"],
        },
        texts,
        page_count=7,
    )

    assert all(repaired[page] == ["Impugned Order"] for page in range(2, 7))
    assert repaired[7] == ["Main Petition"]


def test_indexed_main_range_reclaims_prose_falsely_seen_as_rop(monkeypatch) -> None:
    from extraction_review import split_repair
    from extraction_review.split_audit import IndexPrintedRow

    row = IndexPrintedRow(
        "Main Petition",
        "Special Leave Petition with Affidavit",
        "number",
        5,
        21,
    )
    monkeypatch.setattr(
        split_repair, "aligned_index_printed_rows", lambda *_args: [row]
    )
    texts = {page: f"Petition grounds continue\n{page - 1}" for page in range(6, 23)}
    texts[6] = (
        "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION\n"
        "POSITION OF PARTIES\nMOST RESPECTFULLY SHOWETH\n5"
    )
    texts[13] = (
        "12\nSecond Application dated 21.09.2026 would cause irreparable harm.\n"
        "The offer was accepted by the Court and dispossession should not proceed.\n12"
    )

    repaired = split_repair._apply_indexed_outer_document_ranges(
        {1: ["Index"], 6: ["Main Petition"], 13: ["Record of Proceedings"]},
        texts,
        page_count=22,
    )

    assert repaired[13] == ["Main Petition"]


def test_defect_008_impugned_range_does_not_consume_front_matter(
    monkeypatch,
) -> None:
    """A page-range number inside the master Index is not physical folio 1."""
    from extraction_review import split_repair
    from extraction_review.split_audit import IndexPrintedRow

    texts = {
        5: (
            "INDEX\nS.No. Particulars of Documents Page No.\n"
            "6. Office Report on Limitation A\n"
            "7. Listing Proforma A1-A2\n"
            "12. Synopsis and List of Dates B-G\n"
            "13. Impugned Judgment and Order 1-14"
        ),
        6: (
            "ANNEXURE-A: Death certificates\n"
            "I.A. No. of 2025 Application for condonation of delay\n"
            "Application for setting aside abatement\nF/M\nV/A"
        ),
        7: "OFFICE REPORT ON LIMITATION\nA",
        8: "LISTED PERFORMA\nSection: IV-B\nA1",
        9: "Similar disposed matter: No\nCriminal matter: Yes\nA2",
        10: "SYNOPSIS AND LIST OF DATES\nB",
        11: "Chronology of events continues.\nC",
        12: "Chronology of events continues.\nD",
        13: "Chronology of events continues.\nE",
        14: "Chronology of events continues.\nF",
        15: "Chronology of events continues.\nG",
        16: "IN THE HIGH COURT\nMEMO OF PARTIES",
        17: "OPENING SHEET FOR CIVIL APPEALS",
        18: "IN THE HIGH COURT\nRFA No. 8145 of 2014\nJUDGMENT\n1",
        19: "Judgment reasons continue.\n2",
        20: "Judgment reasons continue.\n3",
        21: "Judgment reasons continue.\n4",
        22: "List of sale deeds\n4 P-4 10.02.2006 12945\n5",
        23: "List of sale deeds\n11 P-11 16.06.2008 12513\n6",
        24: "Judgment reasons continue.\n7",
        25: "Judgment reasons continue.\n8",
        26: "Judgment reasons continue.\n9",
        27: "Judgment reasons continue.\n10",
        28: "Judgment reasons continue.\n11",
        29: "For the reasons stated, the appeals are dismissed.\n12",
        30: (
            "IN THE SUPREME COURT OF INDIA\n"
            "SPECIAL LEAVE PETITION (CIVIL)\nMOST RESPECTFULLY SHOWETH\n15"
        ),
        40: (
            "IN THE SUPREME COURT OF INDIA\nCERTIFICATE\n"
            "Certified that the petition is confined to the pleadings."
        ),
        41: (
            "IN THE SUPREME COURT OF INDIA\nAFFIDAVIT\n"
            "I solemnly affirm that the accompanying petition is true.\nDEPONENT"
        ),
        42: "ANNEXURE P-1\nCopy of the order dated 04.03.2014\n24",
    }
    bad = {
        5: ["Index"],
        6: ["Impugned Order"],
        7: ["Office Report on Limitation"],
        8: ["Listing Proforma"],
        9: ["Listing Proforma"],
        10: ["Synopsis", "List of Dates & Events"],
        11: ["Synopsis", "List of Dates & Events"],
        12: ["Synopsis", "List of Dates & Events"],
        13: ["Synopsis", "List of Dates & Events"],
        14: ["Synopsis", "List of Dates & Events"],
        15: ["Synopsis", "List of Dates & Events"],
        16: ["Memo of Parties"],
        17: ["Memo of Parties"],
        18: ["Impugned Order"],
        19: ["Impugned Order"],
        20: ["Impugned Order"],
        21: ["Impugned Order"],
        22: ["Annexure P-3"],
        23: ["Annexure P-4"],
        24: ["Impugned Order"],
        25: ["Impugned Order"],
        26: ["Impugned Order"],
        27: ["Impugned Order"],
        28: ["Impugned Order"],
        29: ["Impugned Order"],
        30: ["Main Petition"],
        40: ["AOR's Certificate"],
        41: ["Annexure P-4"],
        42: ["Annexure P-1"],
    }
    monkeypatch_rows = [
        IndexPrintedRow(
            mapped_part="Impugned Order",
            particulars="Impugned Judgment and Order",
            kind="number",
            start=1,
            end=14,
        )
    ]
    monkeypatch.setattr(
        split_repair,
        "aligned_index_printed_rows",
        lambda _parts, _text: monkeypatch_rows,
    )
    repaired, _ = split_repair.repair_compiled_split(bad, texts, page_count=42)

    assert repaired[5] == ["Index"]
    assert repaired[6] == ["Index"]
    assert repaired[7] == ["Office Report on Limitation"]
    assert repaired[8] == ["Listing Proforma"]
    assert repaired[9] == ["Listing Proforma"]
    assert "Synopsis" in repaired[10]
    assert "Synopsis" in repaired[15]
    assert repaired[16] == ["Memo of Parties"]
    assert repaired[17] == ["Memo of Parties"]
    assert all(repaired[page] == ["Impugned Order"] for page in range(18, 30))
    assert repaired[22] == ["Impugned Order"]
    assert repaired[23] == ["Impugned Order"]
    assert repaired[30] == ["Main Petition"]
    assert repaired[40] == ["AOR's Certificate"]
    assert repaired[41] == ["Affidavit"]
    assert repaired[42] == ["Annexure P-1"]


def test_two_page_judgment_heading_restores_complete_impugned_order() -> None:
    texts = {
        1: "INDEX\nS.No. Particulars of Documents Page No.",
        2: "SYNOPSIS\nThe challenged judgment is summarized below.\nB",
        3: "LIST OF DATES\n15.10.2024 Judgment pronounced.\nEE",
        4: (
            "1\nIN THE HIGH COURT OF BOMBAY AT GOA\n"
            "WRIT PETITION NO.1230 OF 2024-F\n"
            "Shashikant Gangar ... Petitioner\nVersus\n"
            "Aditya Birla Finance Limited ... Respondent\n1"
        ),
        5: (
            "2\nWP1230 OF 2024-F.DOC\nCORAM: BHARAT P. DESHPANDE, J\n"
            "RESERVED ON: 26 SEPTEMBER 2024\n"
            "PRONOUNCED ON: 15 OCTOBER 2024\nJUDGMENT:\n2"
        ),
        39: (
            "36\nIN THE SUPREME COURT OF INDIA\n"
            "SPECIAL LEAVE PETITION\nPOSITION OF PARTIES\n"
            "MOST RESPECTFULLY SHOWETH\n36"
        ),
    }
    for folio in range(3, 36):
        texts[folio + 3] = (
            f"{folio}\nWP1230 OF 2024-F.DOC\n"
            f"Judgment paragraph continues on folio {folio}.\n{folio}"
        )
    texts[22] = (
        "419\nWP1230 OF 2024-F.DOC\n"
        "Judgment paragraph continues on folio 19.\n"
        "Page 19 of 34\n419"
    )
    texts[36] = (
        "33\nWP1230 OF 2024-F.DOC\n"
        "80. Applying the above proposition, relief must prevent injustice.\n"
        "81. Plaintiff/petitioner was thrown out at the initial stage.\n"
        "82. Application filed before the trial Court is barred by law.\n"
        "83. Secondly, the application raised no other ground.\n33"
    )
    texts[38] = "35\nCERTIFIED COPY\nSection Officer\n35"
    bad = {
        1: ["Index"],
        2: ["Synopsis"],
        3: ["List of Dates & Events"],
        4: ["Synopsis"],
        5: ["Impugned Order"],
        36: ["Index"],
        39: ["Main Petition"],
    }

    repaired, _ = repair_compiled_split(bad, texts, page_count=39)

    assert repaired[2] == ["Synopsis"]
    assert repaired[3] == ["List of Dates & Events"]
    assert all(repaired[page] == ["Impugned Order"] for page in range(4, 39))
    assert repaired[39] == ["Main Petition"]


def test_annexure_narrative_citations_do_not_open_outer_annexure_runs() -> None:
    from extraction_review.document_parts import annexure_label_from_text

    assert (
        annexure_label_from_text(
            "as ANNEXURE-P8 is a copy of the order dated\n01-02-2024."
        )
        is None
    )
    assert (
        annexure_label_from_text(
            "The judgment is annexed to the Petition Annexure\nP-1.\n"
            "The reply continues on this page."
        )
        is None
    )
    assert (
        annexure_label_from_text(
            "The judgment is annexed with the Petition as\nAnnexure P-1.\n"
            "The reply continues on this page."
        )
        is None
    )


def test_fresh_case_report_never_populates_office_report_on_limitation() -> None:
    from extraction_review.bundle_slicer import map_slot_pages
    from extraction_review.split_upload import type_catalog

    texts = {
        1: (
            "IN THE SUPREME COURT OF INDIA\nREPORT OF FRESH CASE\n"
            "The matter was registered as a fresh case."
        ),
        2: "Registry scrutiny details for the fresh case.",
    }

    repaired, _ = repair_compiled_split(
        {
            1: ["Office Report on Limitation"],
            2: ["Office Report on Limitation"],
        },
        texts,
        page_count=2,
    )

    assert all(
        "Office Report on Limitation" not in repaired.get(page, []) for page in (1, 2)
    )
    slots = map_slot_pages(type_catalog("SLP_CIVIL"), repaired)
    assert "office_report_on_limitation" not in slots


def test_real_office_report_on_limitation_keeps_its_continuation() -> None:
    texts = {
        1: (
            "IN THE SUPREME COURT OF INDIA\nOFFICE REPORT ON LIMITATION\n"
            "The Special Leave Petition is within limitation."
        ),
        2: "The re-filing delay is condoned by the Registrar.",
        3: "IN THE SUPREME COURT OF INDIA\nREPORT OF FRESH CASE",
    }

    repaired, _ = repair_compiled_split(
        {
            1: ["Office Report on Limitation"],
            2: ["Office Report on Limitation"],
            3: ["Office Report on Limitation"],
        },
        texts,
        page_count=3,
    )

    assert repaired[1] == ["Office Report on Limitation"]
    assert repaired[2] == ["Office Report on Limitation"]
    assert "Office Report on Limitation" not in repaired.get(3, [])


def test_repair_demotes_cover_tagged_as_main_and_recovers_petition_body() -> None:
    """Llama often labels the cover as Main Petition and only that one page."""
    cover = (
        "IN THE SUPREME COURT OF INDIA\nCIVIL APPELLATE JURISDICTION\n"
        "SPECIAL LEAVE PETITION (CIVIL) NO. _______OF 2026\n"
        "(Under Article 136 of the Constitution of India)\n"
        "PAPER BOOK\n(FOR INDEX KINDLY SEE INSIDE)\nADVOCATE FOR THE PETITIONER"
    )
    petition_start = (
        "IN THE SUPREME COURT OF INDIA\nCIVL APPELLATE JURISDICTION\n"
        "SPECIAL LEAVE PETITION (CIVIL) NO. ______ OF 2026\n"
        "POSITION OF PARTIES\nMOST RESPECTFULLY SHOWETH:\n1. The instant"
    )
    page_parts = {1: ["Main Petition"]}  # wrong Llama label; no other Main pages
    texts = {
        1: cover,
        2: "INDEX\nS.No. PARTICULARS Page No.\n1. Office Report 1",
        3: "OFFICE REPORT ON LIMITATION\n1. Within time.",
        4: "PROFORMA FOR FIRST LISTING\nThe case pertains to",
        5: "SYNOPSIS\nThe instant Special Leave Petition",
        6: "LIST OF DATES AND EVENTS\n1964 event",
        7: "1",
        8: "2",
        9: petition_start,
        10: "Grounds A. Because the High Court erred",
        11: "MAIN PRAYER:\nGrant Special Leave",
        12: (
            "IN THE SUPREME COURT OF INDIA\nCERTIFICATE\n"
            "Certified that the Special Leave Petition is confined only to the pleadings"
        ),
        13: "APPENDIX – A\nCODE OF CIVIL PROCEDURE",
        14: "ANNEXURE-P1\nexhibit",
    }
    for page in range(1, 15):
        texts.setdefault(page, "body")
    repaired, _ = repair_compiled_split(page_parts, texts, page_count=14)
    assert repaired[1] == ["Cover Page"]
    assert repaired[9] == ["Main Petition"]
    assert repaired[10] == ["Main Petition"]
    assert repaired[11] == ["Main Petition"]
    assert repaired[12] == ["AOR's Certificate"]
    assert 1 not in {p for p, names in repaired.items() if names == ["Main Petition"]}


def test_cover_allows_numbered_respondent_in_advocate_footer() -> None:
    cover = """IN THE SUPREME COURT OF INDIA
CIVIL APPELLATE JURISDICTION
M.A. NO. _______ OF 2026
IN
SPECIAL LEAVE PETITION (CIVIL) NO. 693 OF 2024
IN THE MATTER OF:
ANIRBAN DUTTA & ORS. …PETITIONERS
VERSUS
UNION OF INDIA & ORS. …RESPONDENTS
PAPER BOOK
WITH
M.A. NO. _______ OF 2026
VIJAY KASANA
ADVOCATE FOR RESPONDENT NO. 3
"""

    repaired, _ = repair_compiled_split(
        {1: ["Main Petition"]}, {1: cover}, page_count=1
    )

    assert repaired[1] == ["Cover Page"]


def test_filing_index_main_cause_title_and_efiling_receipt_override_wrong_labels():
    filing_index = """IN THE SUPREME COURT OF INDIA
CIVIL ORIGINAL JURISDICTION
WRIT PETITION (CIVIL) NO. OF 2024
IN THE MATTER OF: Alakh Pandey ...Petitioner Versus NTA ...Respondents
FILING INDEX
S.No. Particulars Court Fee (In Rs.)
1. Civil Writ Petition 500
2. Affidavit 000
Filed on: 09.06.2024
Advocate for the Petitioner
"""
    petition_title = """IN THE SUPREME COURT OF INDIA
CIVIL ORIGINAL JURISDICTION
CIVIL WRIT PETITION NO. OF 2024
(UNDER ARTICLE 32 OF THE CONSTITUTION OF INDIA)
IN THE MATTER OF:
Alakh Pandey, S/o Satish Kumar Pandey, Aged About 32 years
R/o Kalindipuram, Allahabad ...Petitioner
Versus
1. National Testing Agency Through Director General, New Delhi
2. Ministry of Education, New Delhi ...Respondents
"""
    acknowledgement = """Supreme Court Of India
Acknowledgement
e-Filing No.: EC-SCIN01-20258-2024
Case Type: WRIT PETITION (CIVIL)
Payment Details:
Court Fee: Rs. 710
Total: Rs. 710 (Online Receipts no.: EPSDL0935063917454914)
"""
    repaired, _ = repair_compiled_split(
        {
            1: ["Index"],
            2: ["List of Dates & Events"],
            3: ["Filing Memo"],
        },
        {1: filing_index, 2: petition_title, 3: acknowledgement},
        page_count=3,
    )

    assert repaired[1] == ["Filing Memo"]
    assert repaired[2] == ["Main Petition"]
    assert repaired[3] == ["Court Fees"]


def test_vakalatnama_title_after_long_cause_title_overrides_main_petition():
    text = """IN THE SUPREME COURT OF INDIA
CIVIL ORIGINAL JURISDICTION
CIVIL WRIT PETITION NO. OF 2024
(UNDER ARTICLE 32 OF THE CONSTITUTION OF INDIA)
(PUBLIC INTEREST LITIGATION)
IN THE MATTER OF:
Alakh Pandey
... Petitioner
Versus
National Testing Agency & Anr
... Respondents
VAKALATNAMA
SCR ORDER IV RULE 19
I, Alakh Pandey, Petitioner, do hereby appoint and retain the Advocate.
MEMO OF APPEARANCE
Please enter my appearance on behalf of Petitioner.
"""
    repaired, _ = repair_compiled_split({1: ["Main Petition"]}, {1: text}, page_count=1)

    assert repaired[1] == ["Vakalatnama", "Memo of Appearance"]


def test_find_duplicate_vakalatnama_spans() -> None:
    page_parts = {
        40: ["Vakalatnama"],
        41: ["Vakalatnama"],
        90: ["Vakalatnama"],
        91: ["Vakalatnama"],
    }
    hits = find_duplicate_split_parts(page_parts)
    assert len(hits) == 1
    assert hits[0].part == "Vakalatnama"
    assert hits[0].kept_span == (40, 41)
    assert hits[0].duplicate_spans == ((90, 91),)


def test_cover_with_spaced_ocr_prayer_and_ia_list_is_not_application() -> None:
    """Defect_File__001-style cover: spaced SCI caption + WITH PRAYER + I.A. list."""
    from extraction_review.split_repair import (
        _looks_like_cover_page,
        _outer_anchor_label,
    )

    cover = (
        "A \n"
        "IN   THE    SUPREME   COURT   OF   INDIA \n"
        "[Order XXI, Rule 3, SCR, 2013] \n"
        "CIVIL APPELLATE JURISDICTION \n"
        "SPECIAL LEAVE PETITION \n"
        "(Under Article 136 of the Constitution of India) \n"
        "SPECIAL LEAVE PETITION (CIVIL) NO.  ________ OF 2025 \n"
        "(WITH PRAYER FOR INTERIM RELIEF) \n"
        "IN THE MATTER OF: \n"
        "COL. PAWAN KUMAR GOPINATH SHARMA \n"
        "…..PETITIONER \n"
        "VERSUS \n"
        "K.D.R. FARMS CO OP HOUSING SOCIETY LTD & ORS. \n"
        "….RESPONDENT \n"
        "W I T H \n"
        "I.A. NO._____OF 2025: APPLICATION FOR EXEMPTION FROM "
        "FILING CERTIFIED COPY OF IMPUGNED ORDER \n"
        "PAPER BOOK \n"
        "{COVER PAGE}\n"
        "(FOR INDEX PLEASE SEE INSIDE) \n"
        "ADVOCATE FOR THE PETITIONER:  Ajit Sharma \n"
    )
    assert _looks_like_cover_page(cover)
    assert _outer_anchor_label(cover) == "Cover Page"

    page_parts = {1: ["Main Petition"], 2: ["Index"], 9: ["Main Petition"]}
    texts = {
        1: cover,
        2: "INDEX\nS.No. PARTICULARS\n1. Office Report on Limitation",
        9: (
            "IN THE SUPREME COURT OF INDIA\nCIVIL APPELLATE JURISDICTION\n"
            "SPECIAL LEAVE PETITION\nQUESTIONS OF LAW\nMOST RESPECTFULLY SHOWETH"
        ),
    }
    for page in range(1, 10):
        texts.setdefault(page, "body")
    repaired, _ = repair_compiled_split(page_parts, texts, page_count=9)
    assert repaired[1] == ["Cover Page"]
    assert repaired[9] == ["Main Petition"]


def test_form28_party_schedule_is_main_petition_not_cover() -> None:
    from extraction_review.split_repair import (
        _looks_like_cover_page,
        _looks_like_sci_main_petition,
        _outer_anchor_label,
    )

    party_start = (
        "IN THE SUPREME COURT OF INDIA\n"
        "CIVIL APPELLATE JURISDICTION\n"
        "SPECIAL LEAVE PETITION (Civil) NO. OF 2025\n"
        "WITH PRAYER FOR INTERIM RELIEF\n"
        "BEFORE HIGH COURT\tBEFORE SUPREME COURT\n"
        "1.Col. Pawan Kumar Gopinath Sharma, s/o Gopinath Sharma\n"
        "Respondent No.\tPetitioner\n"
        "Versus\n"
        "1. K.D.R. Farms Co. op Housing Society Ltd.\n"
        "Petitioner No.\tRespondent No.\n"
    )
    body = (
        "TO, THE HON'BLE THE CHIEF JUSTICE OF INDIA AND HIS COMPANION "
        "JUSTICES OF THE HON'BLE SUPREME COURT OF INDIA.\n"
        "MOST RESPECTFULLY SHOWETH:\n"
        "1. This Special Leave to Appeal is being filed against the impugned order.\n"
    )
    assert not _looks_like_cover_page(party_start)
    assert _looks_like_sci_main_petition(party_start)
    assert _outer_anchor_label(party_start) == "Main Petition"
    assert _looks_like_sci_main_petition(body)
    assert _outer_anchor_label(body) == "Main Petition"


def test_ocr_noisy_listing_notice_main_and_false_impugned() -> None:
    """Defect_005-style OCR: LISTIN.G, S_UPRE1:IE, court notice, CERTIFICA tE."""
    from extraction_review.split_repair import _outer_anchor_label

    listing = (
        "PROFORMA FOR FIRST LISTIN.G\nSECTION - XIV\n"
        "The case pertains to (Please tick/ check the correct box):\n"
        "1. Nature of matter: Civil\n"
    )
    notice = (
        "Delivery_ Mode: Registered\n"
        "IN THE SUPREME COURT OF INDIA\n"
        "EXTRA-ORDINARY APPELLATE JURISDICTION\n"
        "Petition for Special Leave to Appeal (Civil) No. 5253 OF 2021\n"
        "WHEREAS the Petition for SPECIAL LEAVE PETITION was listed for hearing "
        "before this Court on 23rd April, 2021, when the Court was pleased to pass "
        "the following order: Issue notice\n"
    )
    main = (
        "IN THE S_UPRE1:IE COURT OF INDIA\n"
        "CIVIL APPEALLATE JURISDICTION\n"
        "SPECIAL LEA VE PETITION\n"
        "POSITIQN OF PARTIES\n"
        "1. Lalit Mohan Aggarwal\tBEFORE HIGH COURT\tBEFORE THIS COURT\n"
        "Petitioner No.1\tPetitioner No.1\n"
    )
    questions = (
        "QU;gSTIONS OF LAW\n"
        "a) Whether Notice as referred to under Rule 8(6)\n"
        "4. DECLARATION IN TERMS OF RULES\n"
    )
    aor = (
        "IN THE SUPREME COURT OF INDIA\n"
        "CERTIFICA tE\n"
        "Certified that the Special Leave Petition is confined only to the\n"
        "pleadings before The Hon'ble High Court\n"
    )
    assert _outer_anchor_label(listing) == "Listing Proforma"
    assert _outer_anchor_label(notice) is None
    assert _outer_anchor_label(main) == "Main Petition"
    assert _outer_anchor_label(questions) == "Main Petition"
    assert _outer_anchor_label(aor) == "AOR's Certificate"

    page_parts = {
        11: ["Advocate's Checklist"],
        13: ["Filing Memo"],
        23: ["Impugned Order"],
        25: ["Impugned Order"],
        32: ["Main Petition"],
    }
    texts = {11: listing, 13: notice, 23: main, 25: questions, 32: aor}
    for page in range(1, 35):
        texts.setdefault(page, "body")
    repaired, _ = repair_compiled_split(page_parts, texts, page_count=34)
    assert repaired[11] == ["Listing Proforma"]
    assert repaired.get(13) != ["Record of Proceedings"]
    assert repaired[23] == ["Main Petition"]
    assert repaired[25] == ["Main Petition"]
    assert repaired[32] == ["AOR's Certificate"]


def test_main_petition_extends_through_grounds_not_one_page() -> None:
    """Form-28 start + GROUNDS A/B/C body must stay Main until AOR Certificate."""
    page_parts = {9: ["Main Petition"]}
    texts = {
        9: (
            "IN THE SUPREME COURT OF INDIA\n"
            "CIVIL APPELLATE JURISDICTION\n"
            "SPECIAL LEAVE PETITION\n"
            "POSITION OF PARTIES\n"
            "1. Petitioner\tBEFORE HIGH COURT\tBEFORE THIS COURT\n"
        ),
        10: "3. DECLARATION IN TERMS OF RULE 3 (2):\nThe impugned judgement suffers from grave error.\n",
        11: "5. GROUNDS\nA. Because the High Court erred in law.\n",
        12: "C. Because even by that standard the subsequent suit ought to be stayed.\n",
        13: "D. Because the matter in issue is substantially the same.\n",
        14: "MAIN PRAYER\nGrant special leave to appeal.\n",
        15: (
            "IN THE SUPREME COURT OF INDIA\nCERTIFICATE\n"
            "Certified that the Special Leave Petition is confined only to the pleadings\n"
        ),
    }
    # LOD narrative citations must not become annexure stamps that swallow the petition.
    texts[7] = (
        "LIST OF DATES AND EVENTS\n"
        "2023 order is annexed herewith and marked as\n"
        "ANNEXURE P-10 [Pg ____ to _____].\n"
    )
    for page in range(1, 16):
        texts.setdefault(page, "")
    repaired, _ = repair_compiled_split(page_parts, texts, page_count=15)
    assert repaired[9] == ["Main Petition"]
    assert repaired[12] == ["Main Petition"]
    assert repaired[14] == ["Main Petition"]
    assert repaired[15] == ["AOR's Certificate"]
    assert all(repaired.get(page) == ["Main Petition"] for page in range(9, 15))


def test_petition_annexure_inventory_sentence_is_not_an_annexure_stamp() -> None:
    """Defect_005: declaration prose must not start Annexure P-1 early."""
    from extraction_review.document_parts import annexure_ref_in_heading

    declaration = (
        "That the Annexure P - 1 to Annexure P - 11 produced along\n"
        "with the Special Leave Petition are true copy of the documents\n"
        "which formed part of the records of the case.\n"
        "GROUNDS:-\nA) For that the Hon'ble High Court erred in law."
    )
    assert annexure_ref_in_heading(declaration) is None

    texts = {
        1: (
            "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION\n"
            "POSITION OF PARTIES\nMOST RESPECTFULLY SHOWETH"
        ),
        2: declaration,
        3: "GROUNDS FOR INTERIM RELIEF\nThe balance of convenience favours the petitioner.",
        4: "MAIN PRAYER\nGrant special leave to appeal.",
        5: (
            "IN THE SUPREME COURT OF INDIA\nCERTIFICATE\n"
            "Certified that the Special Leave Petition is confined only to the pleadings."
        ),
        6: (
            "IN THE SUPREME COURT OF INDIA\nAFFIDAVIT\n"
            "I do hereby solemnly affirm and state as follows."
        ),
        7: "VERIFICATION\nThe contents are true and correct.\nDEPONENT",
        8: "ANNEXURE - E-1\nPOSSESSION NOTICE",
        9: "Annexure body continuation",
    }
    repaired, _ = repair_compiled_split(
        {
            1: ["Main Petition"],
            2: ["Annexure P-1"],
            6: ["Annexure P-1"],
            7: ["Annexure P-1"],
        },
        texts,
        page_count=9,
    )

    assert all(repaired[page] == ["Main Petition"] for page in range(1, 5))
    assert repaired[5] == ["AOR's Certificate"]
    assert repaired[6] == ["Affidavit"]
    assert repaired[7] == ["Affidavit"]
    assert repaired[8] == ["Annexure P-1"]
    assert repaired[9] == ["Annexure P-1"]


def test_lod_annexure_page_cites_are_not_stamps() -> None:
    from extraction_review.document_parts import annexure_ref_in_heading

    assert (
        annexure_ref_in_heading(
            "order is annexed herewith and marked as\n"
            "ANNEXURE P-6 [Pg ____ to _____]. A true\n"
        )
        is None
    )
    assert annexure_ref_in_heading("ANNEXURE-P1\nPossession notice") is not None

    """Stamped ANNEXURE-E-n is Index Annexure P-n; later Llama P-7+ must survive."""
    from extraction_review.document_parts import annexure_ref_in_heading

    assert (
        annexure_ref_in_heading(
            "ANNEXURE - E-1 ANDHRA BANK (A Govt of India Undertaking)"
        ).label
        == "Annexure P-1"
    )
    assert annexure_ref_in_heading("ANNEXURE-:-- E-5\nNOTICE").label == "Annexure P-5"
    assert (
        annexure_ref_in_heading("noise\n·\n@\nANNEXURE - E-4\nMrs. Reema Gupta").label
        == "Annexure P-4"
    )

    page_parts = {
        10: ["Annexure P-1"],
        14: ["Annexure P-3"],
        18: ["Annexure P-5"],
        22: ["Annexure P-7"],
        24: ["Annexure P-8"],
        5: ["Advocate's Checklist"],
        6: ["Advocate's Checklist"],
    }
    texts = {
        5: (
            "PROFORMA FOR FIRST LISTIN.G\nSECTION - XIV\n"
            "The case pertains to (Please tick/ check the correct box):\n"
            "1. Nature of matter: Civil\n"
        ),
        6: (
            "8. Land Acquisition Matters: N.A.\n"
            "9. Tax Matters: N.A.\n"
            "10. Special Category: N.A.\n"
            "11. Vehicle Number: N.A.\n"
            "ADVOCATE FOR THE PETITIONERS\nCODE: 399\n"
        ),
        10: "ANNEXURE - E-1\nPossession notice",
        11: "body",
        12: "ANNEXURE E-2\nAuction notice",
        13: "body",
        14: "ANNEXURE - E-3 APPENDIX VI\nform body",
        15: "body",
        16: "noise\n@\nANNEXURE - E-4\nGuarantor letter",
        17: "body",
        18: "0\nANNEXURE-:-- E-5\nE-auction",
        19: "body",
        20: "ANNEXURE - E-6\nBank letter",
        21: "",
        22: "",  # image-only P-7 start (Llama)
        23: "",
        24: "",  # image-only P-8
        25: "",
    }
    for page in range(1, 26):
        texts.setdefault(page, "")
    repaired, _ = repair_compiled_split(page_parts, texts, page_count=25)
    assert repaired[5] == ["Listing Proforma"]
    assert repaired[6] == ["Listing Proforma"]
    assert repaired[10] == ["Annexure P-1"]
    assert repaired[12] == ["Annexure P-2"]
    assert repaired[14] == ["Annexure P-3"]
    assert repaired[16] == ["Annexure P-4"]
    assert repaired[18] == ["Annexure P-5"]
    assert repaired[20] == ["Annexure P-6"]
    assert repaired[22] == ["Annexure P-7"]
    assert repaired[24] == ["Annexure P-8"]
    assert "Annexure E-1" not in repaired.get(10, [])
    assert repaired[20] != ["Annexure P-7"]


def test_multiline_annexure_citation_is_not_an_attached_boundary() -> None:
    from extraction_review.document_parts import annexure_ref_in_heading

    lod = (
        "LIST OF DATES & EVENTS\n"
        "A True Copy of the notice issued by the Authority\n"
        "is annexed\n"
        "herewith and marked as\n"
        "ANNEXURE P-6\n"
        "03.07.2012"
    )

    assert annexure_ref_in_heading(lod) is None


def test_outer_annexure_stamp_can_share_line_with_local_exhibit_label() -> None:
    from extraction_review.document_parts import annexure_ref_in_heading

    mark = annexure_ref_in_heading(
        "ANNEXURE P/4 Exhibit-P-13\n"
        "BEFORE THE KERALA COASTAL ZONE MANAGEMENT AUTHORITY\n"
        "31"
    )

    assert mark is not None
    assert mark.label == "Annexure P-4"


def test_margin_folio_geometry_prefers_corner_letter_over_body_page_cite() -> None:
    from extraction_review.split_pdf_layout import _is_margin_folio_candidate

    width, height = 595.0, 842.0

    # Lettered List-of-Dates folio in the upper-right corner.
    assert _is_margin_folio_candidate(
        "P", (505.0, 42.0, 526.0, 78.0), width=width, height=height
    )
    # A numeric Annexure page reference near the end of body prose is not a
    # physical folio merely because PDF text extraction emits it last.
    assert not _is_margin_folio_candidate(
        "26", (297.0, 728.0, 316.0, 749.0), width=width, height=height
    )
    # Ordinary numeric folios centred in the upper margin remain valid.
    assert _is_margin_folio_candidate(
        "25", (284.0, 25.0, 312.0, 52.0), width=width, height=height
    )


def test_repair_keeps_synopsis_out_of_main_petition_when_llama_mislabels() -> None:
    """Synopsis continuation pages often say 'Special Leave Petition'; Llama tags Main."""
    petition_start = (
        "IN THE SUPREME COURT OF INDIA\nCIVL APPELLATE JURISDICTION\n"
        "SPECIAL LEAVE PETITION (CIVIL) NO. ______ OF 2026\n"
        "POSITION OF PARTIES\nMOST RESPECTFULLY SHOWETH:\n1. The instant"
    )
    page_parts = {page: ["Main Petition"] for page in range(5, 16)}
    page_parts[1] = ["Cover Page"]
    page_parts[14] = ["Main Petition"]
    texts = {
        1: (
            "IN THE SUPREME COURT OF INDIA\nCIVIL APPELLATE JURISDICTION\n"
            "SPECIAL LEAVE PETITION (CIVIL) NO. _______OF 2026\n"
            "PAPER BOOK\n(FOR INDEX KINDLY SEE INSIDE)\nADVOCATE FOR THE PETITIONER"
        ),
        2: "INDEX\n1. Office Report 1\n2. Listing Proforma 2\n3. Synopsis 3",
        3: "OFFICE REPORT ON LIMITATION\n1. Within time.",
        4: "PROFORMA FOR FIRST LISTING\nThe case pertains to",
        5: (
            "SYNOPSIS\nThe instant Special Leave Petition under Article 136 of the "
            "Constitution of India is filed being aggrieved by the impugned judgement"
        ),
        6: (
            "and the petitioner herein by virtue of HUF to the exclusion of all "
            "others including respondent herein"
        ),
        7: (
            "Findings of Hon'ble High court as to matter in issue in previously "
            "instituted suit to be upheld"
        ),
        8: "LIST OF DATES AND EVENTS\n1964 On or about the year 1956, the great grandfather",
        9: "27.01.1968 Shri Brij Mohan Sharma separated from his wife",
        10: "1",
        11: "2",
        12: petition_start,
        13: "Grounds A. Because the High Court erred",
        14: "MAIN PRAYER:\nGrant Special Leave",
        15: (
            "IN THE SUPREME COURT OF INDIA\nCERTIFICATE\n"
            "Certified that the Special Leave Petition is confined only to the pleadings"
        ),
    }
    for page in range(1, 16):
        texts.setdefault(page, "body")
    repaired, _ = repair_compiled_split(page_parts, texts, page_count=15)
    assert repaired[5] == ["Synopsis"]
    assert repaired[6] == ["Synopsis"]
    assert repaired[7] == ["Synopsis"]
    assert repaired[8] == ["List of Dates & Events"]
    assert repaired[9] == ["List of Dates & Events"]
    assert repaired[12] == ["Main Petition"]
    assert repaired[13] == ["Main Petition"]
    assert repaired[14] == ["Main Petition"]
    assert repaired[15] == ["AOR's Certificate"]
    assert all(repaired.get(page) != ["Main Petition"] for page in range(5, 12))


def test_repair_keeps_lod_table_continuations_with_high_court_references() -> None:
    """Dated LOD rows on lettered folios are not an Impugned Order copy."""
    page_parts = {
        1: ["Synopsis"],
        2: ["Synopsis"],
        3: ["Synopsis"],
        4: ["List of Dates & Events"],
        5: ["List of Dates & Events"],
        # LlamaSplit mistook this continuation row for the challenged order.
        6: ["Impugned Order"],
        8: ["Main Petition"],
    }
    texts = {
        1: "SYNOPSIS\nChallenge to the final order and case history.\nB",
        2: "Synopsis narrative mentioning the High Court.\nC",
        3: "Hence this Special Leave Petition.\nD",
        4: "LIST OF DATES\nS.NO. PARTICULARS\n01.01.1993 Circular published.\nE",
        5: (
            "Respondent No. 1. The High Court of Judicature continued hearing "
            "the matter and Annexure P-2 was cited.\n"
            "20.07.2011 Revision Application was filed.\nF"
        ),
        6: (
            "28.11.2011 Writ by petitioner before the High Court of Judicature "
            "of Bombay Bench at Aurangabad.\n"
            "23.11.2015 Revision Petition rejected. True Copy of Order is "
            "annexed as ANNEXURE-P/3.\nG"
        ),
        7: (
            "15.04.2025 The High Court of Judicature of Bombay Bench at "
            "Aurangabad set aside the earlier order.\n"
            "True Copy of the Impugned final Order is annexed as Impugned "
            "Order (Pg 1-12).\nH"
        ),
        8: (
            "IN THE SUPREME COURT OF INDIA\nCIVIL APPELLATE JURISDICTION\n"
            "SPECIAL LEAVE PETITION (CIVIL) NO. ___ OF 2026\n"
            "POSITION OF PARTIES\nMOST RESPECTFULLY SHOWETH:"
        ),
    }

    repaired, _ = repair_compiled_split(page_parts, texts, page_count=8)

    assert all(repaired[page] == ["Synopsis"] for page in range(1, 4))
    assert all(repaired[page] == ["List of Dates & Events"] for page in range(4, 8))
    assert repaired[8] == ["Main Petition"]
    assert all("Impugned Order" not in repaired.get(page, []) for page in range(1, 9))


def test_lettered_folio_does_not_merge_a_new_document_into_lod() -> None:
    page_parts = {
        1: ["List of Dates & Events"],
        2: ["Impugned Order"],
        3: ["Main Petition"],
    }
    texts = {
        1: "LIST OF DATES\n15.04.2025 The High Court passed its order.\nF",
        2: (
            "IMPUGNED ORDER\nIN THE HIGH COURT OF JUDICATURE AT BOMBAY\n"
            "WRIT PETITION NO. 12255 OF 2015\nCORAM: A.B. JUDGE\nG"
        ),
        3: (
            "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION\n"
            "POSITION OF PARTIES\nMOST RESPECTFULLY SHOWETH:\nH"
        ),
    }

    repaired, _ = repair_compiled_split(page_parts, texts, page_count=3)

    assert repaired[1] == ["List of Dates & Events"]
    assert repaired[2] == ["Impugned Order"]
    assert repaired[3] == ["Main Petition"]


def test_repair_prefers_form28_island_over_synopsis_main_when_ocr_weak() -> None:
    """Two Main islands: synopsis first, Form-28 second — keep petition, not Unidentified."""
    petition_start = (
        "IN THE SUPREME COURT OF INDIA\nCIVIL APPELLATE JURISDICTION\n"
        "SPECIAL LEAVE PETITION (CIVIL) NO. ______ OF 2026\n"
        "POSITION OF PARTIES\nMOST RESPECTFULLY SHOWETH:\n1. The instant"
    )
    # Llama: synopsis block Main, then a gap, then real petition Main.
    page_parts = {
        1: ["Cover Page"],
        5: ["Main Petition"],
        6: ["Main Petition"],
        7: ["Main Petition"],
        8: ["Main Petition"],
        12: ["Main Petition"],
        13: ["Main Petition"],
        14: ["Main Petition"],
    }
    texts = {
        1: (
            "IN THE SUPREME COURT OF INDIA\nCIVIL APPELLATE JURISDICTION\n"
            "SPECIAL LEAVE PETITION (CIVIL) NO. _______OF 2026\n"
            "PAPER BOOK\n(FOR INDEX KINDLY SEE INSIDE)\nADVOCATE FOR THE PETITIONER"
        ),
        5: (
            "SYNOPSIS\nThe instant Special Leave Petition under Article 136 of the "
            "Constitution of India is filed being aggrieved by the impugned judgement"
        ),
        6: "continuation of synopsis narrative about the Special Leave Petition",
        7: "LIST OF DATES AND EVENTS\n1964 On or about the year 1956",
        8: "27.01.1968 event entry continued",
        9: "scanned blank",
        10: "scanned blank",
        11: "scanned blank",
        12: petition_start,
        13: "Grounds A. Because the High Court erred",
        14: "MAIN PRAYER:\nGrant Special Leave",
    }
    for page in range(1, 15):
        texts.setdefault(page, "body")
    repaired, _ = repair_compiled_split(page_parts, texts, page_count=14)
    assert repaired[5] == ["Synopsis"]
    assert repaired[6] == ["Synopsis"]
    assert repaired[7] == ["List of Dates & Events"]
    assert repaired[12] == ["Main Petition"]
    assert repaired[13] == ["Main Petition"]
    assert repaired[14] == ["Main Petition"]
    assert all(repaired.get(page) != ["Main Petition"] for page in range(5, 12))


def test_repair_ignores_annexed_form28_lookalike_when_picking_main() -> None:
    """Late annexed SLP caption must not demote the outer Main Petition away."""
    petition_start = (
        "IN THE SUPREME COURT OF INDIA\nCIVIL APPELLATE JURISDICTION\n"
        "SPECIAL LEAVE PETITION (CIVIL) NO. ______ OF 2026\n"
        "POSITION OF PARTIES\nMOST RESPECTFULLY SHOWETH:\n1. The instant"
    )
    annexed = (
        "IN THE SUPREME COURT OF INDIA\nCIVIL APPELLATE JURISDICTION\n"
        "SPECIAL LEAVE PETITION (CIVIL) NO. 123 OF 2020\n"
        "POSITION OF PARTIES\nMOST RESPECTFULLY SHOWETH:\n1. Prior SLP"
    )
    page_parts = {
        1: ["Cover Page"],
        5: ["Main Petition"],
        6: ["Main Petition"],
        7: ["Main Petition"],
        10: ["Main Petition"],
        11: ["Main Petition"],
        20: ["Main Petition"],
    }
    texts = {
        1: (
            "IN THE SUPREME COURT OF INDIA\nCIVIL APPELLATE JURISDICTION\n"
            "SPECIAL LEAVE PETITION (CIVIL) NO. _______OF 2026\n"
            "PAPER BOOK\n(FOR INDEX KINDLY SEE INSIDE)\nADVOCATE FOR THE PETITIONER"
        ),
        5: (
            "SYNOPSIS\nThe instant Special Leave Petition under Article 136 "
            "is filed being aggrieved"
        ),
        6: "synopsis continuation about Special Leave Petition",
        7: "LIST OF DATES AND EVENTS\n1964 event",
        8: "impugned blank",
        9: "impugned blank",
        # Outer Form-28 OCR is weak — only party schedule cues on body pages.
        10: "MOST RESPECTFULLY SHOWETH:\n1. The petitioners state",
        11: "MAIN PRAYER:\nGrant Special Leave",
        12: "ANNEXURE P-1\nCertified copy of the High Court order",
        20: annexed,
    }
    for page in range(1, 21):
        texts.setdefault(page, "body")
    repaired, _ = repair_compiled_split(page_parts, texts, page_count=20)
    assert repaired[5] == ["Synopsis"]
    assert repaired[10] == ["Main Petition"]
    assert repaired[11] == ["Main Petition"]
    assert repaired.get(20) != ["Main Petition"]
    assert all(repaired.get(page) != ["Main Petition"] for page in (5, 6, 7))


def test_repair_keeps_annexed_sci_rop_out_of_record_of_proceedings_slot() -> None:
    """SCI ITEM-NO RoP sheets after Form-28 are Annexure copies, not paper-book RoP."""
    rop_form = (
        "RECORD OF PROCEEDINGS\n"
        "SL No. Date of record of proceedings Pages\n"
        "1.\n2.\n3.\n"
    )
    petition = (
        "IN THE SUPREME COURT OF INDIA\nCIVIL APPELLATE JURISDICTION\n"
        "CURATIVE PETITION UNDER ARTICLES 137, 142\n"
        "POSITION OF PARTIES\nMOST RESPECTFULLY SHOWETH:\n1. The petitioner"
    )
    annexed_rop = (
        "ITEM NO.37 COURT NO.5 SECTION IIIA\n"
        "S U P R E M E C O U R T O F I N D I A\n"
        "RECORD OF PROCEEDINGS\n"
        "Petition(s) for Special Leave to Appeal (C) No.7595/2015\n"
        "(Arising out of impugned final judgment)\n"
    )
    annexed_rop_2 = (
        "ITEM NO.205 COURT NO.5 SECTION IIIA\n"
        "SUPREME COURT OF INDIA\n"
        "RECORD OF PROCEEDINGS\n"
        "Petition(s) for Special Leave to Appeal (C) No.7595/2015\n"
    )
    # Llama puts the annexed SCI orders into the RoP slot (longest island).
    page_parts = {
        2: ["Record of Proceedings"],
        8: ["Main Petition"],
        20: ["Record of Proceedings"],
        21: ["Record of Proceedings"],
        22: ["Record of Proceedings"],
        23: ["Record of Proceedings"],
        24: ["Record of Proceedings"],
    }
    texts = {
        1: (
            "IN THE SUPREME COURT OF INDIA\nCIVIL APPELLATE JURISDICTION\n"
            "CURATIVE PETITION (CIVIL) NO. ___ OF 2016\nPAPER BOOK\n"
            "(FOR INDEX KINDLY SEE INSIDE)\nADVOCATE FOR THE PETITIONER"
        ),
        2: rop_form,
        3: "INDEX\n1. List of dates\n2. Curative Petition\n4. ANNEXURE P-1",
        4: "LIST OF DATES\n2007 Development Agreement",
        8: petition,
        9: "Grounds A. Because",
        10: "MAIN PRAYER:\nAllow the curative petition",
        15: "IN THE HIGH COURT OF JUDICATURE AT BOMBAY\nWRIT PETITION NO.60 OF 2015",
        20: annexed_rop,
        21: "Let Rs.10 lacs be deposited within three days before the Registry",
        22: annexed_rop_2,
        23: "Central Board of Direct Taxes (CBDT) and directed for fresh hearing",
        24: (
            "Chamber matter SECTION IIIA\n"
            "S U P R E M E C O U R T O F I N D I A\n"
            "RECORD OF PROCEEDINGS\n"
            "R. P. (C) No. 1512/2016 In SLP (C) No. 7595/2015\n"
        ),
    }
    for page in range(1, 25):
        texts.setdefault(page, "body")
    repaired, _ = repair_compiled_split(page_parts, texts, page_count=24)
    assert repaired[2] == ["Record of Proceedings"]
    assert repaired[8] == ["Main Petition"]
    for page in range(20, 25):
        assert repaired.get(page) != ["Record of Proceedings"], page
    assert all(
        "Record of Proceedings" not in (repaired.get(page) or [])
        for page in range(20, 25)
    )


def test_narrative_filing_vakalatnama_does_not_steal_main_petition() -> None:
    """Grounds that mention 'filing Vakalatnama' must not open a Vakalatnama slot."""
    page_parts = {page: ["Main Petition"] for page in range(5, 12)}
    page_parts[1] = ["Cover Page"]
    texts = {
        1: (
            "IN THE SUPREME COURT OF INDIA\nCIVIL APPELLATE JURISDICTION\n"
            "SPECIAL LEAVE PETITION (CIVIL) NO. _______OF 2026\n"
            "PAPER BOOK\n(FOR INDEX KINDLY SEE INSIDE)\nADVOCATE FOR THE PETITIONER"
        ),
        5: (
            "IN THE SUPREME COURT OF INDIA\nCIVIL APPELLATE JURISDICTION\n"
            "SPECIAL LEAVE PETITION (CIVIL) NO. ______ OF 2026\n"
            "POSITION OF PARTIES\nMOST RESPECTFULLY SHOWETH:\n1. The instant"
        ),
        6: "Grounds A. Because the High Court erred",
        7: (
            "X. Because this Hon'ble Court failed to appreciate that counsel "
            "had also sought four weeks time filing Vakalatnama and affidavit "
            "in reply of the Respondent No. 1."
        ),
        8: "Y. Because this Hon'ble Court failed to appreciate the order",
        9: "MAIN PRAYER:\nGrant Special Leave",
        10: (
            "IN THE SUPREME COURT OF INDIA\nCERTIFICATE\n"
            "Certified that the Special Leave Petition is confined only to the pleadings"
        ),
    }
    for page in range(1, 11):
        texts.setdefault(page, "body")
    repaired, _ = repair_compiled_split(page_parts, texts, page_count=10)
    assert repaired[7] == ["Main Petition"]
    assert repaired.get(7) != ["Vakalatnama"]
    assert all("Vakalatnama" not in (repaired.get(page) or []) for page in range(5, 10))


def test_filing_memo_heading_wins_over_memo_of_appearance_list_item() -> None:
    """Filing Memo sheets list 'vakalatnama and memo of appearance' — keep Filing Memo."""
    page_parts = {12: ["Vakalatnama"], 13: ["Memo of Appearance"]}
    texts = {
        12: (
            "FILING MEMO\n"
            "S. No. Particulars Copies\n"
            "1. SLP with Affidavit 1+3\n"
            "5. Vakalatanama and memo of appearance 1+3\n"
            "IN THE SUPREME COURT OF INDIA\n"
            "CIVIL APPELLATE JURISDICTION\n"
            "SPECIAL LEAVE PETITION (CIVIL) NO. _______OF 2026\n"
        ),
        13: "21 January 2026.\nFiled by",
    }
    repaired, _ = repair_compiled_split(page_parts, texts, page_count=13)
    assert repaired[12] == ["Filing Memo"]
    assert repaired.get(12) != ["Memo of Appearance"]
    assert repaired.get(12) != ["Vakalatnama"]


def test_curative_affidavit_is_not_aor_certificate() -> None:
    """Affidavit pages that say 'confined only to the pleadings' are Affidavit, not AOR."""
    page_parts = {8: ["Main Petition"], 9: ["AOR's Certificate"]}
    texts = {
        8: (
            "IN THE SUPREME COURT OF INDIA\nCIVIL APPELLATE JURISDICTION\n"
            "SPECIAL LEAVE PETITION (CIVIL) NO. ______ OF 2026\n"
            "POSITION OF PARTIES\nMOST RESPECTFULLY SHOWETH:\n1. The instant"
        ),
        9: (
            "IN THE SUPREME COURT OF INDIA\n"
            "CIVIL APPELLATE JURISDICTION\n"
            "CURATIVE PETITION (CIVIL) NO. ___ OF 2016\n"
            "AFFIDAVIT\n"
            "I, Ismail AK. Balwa, do hereby solemnly affirm and state as under:-\n"
            "3. I state that the Curative Petition is confined only to the pleadings "
            "and the grounds taken therein.\n"
        ),
    }
    for page in range(1, 10):
        texts.setdefault(page, "body")
    repaired, _ = repair_compiled_split(page_parts, texts, page_count=9)
    assert repaired[9] == ["Affidavit"]
    assert repaired.get(9) != ["AOR's Certificate"]


def test_llamaparse_markdown_affidavit_heading_keeps_verification_page() -> None:
    """Defect File_015 physical pages 49–50 are one outer Affidavit."""
    page_parts = {
        1: ["Annexure A-118"],
        48: ["AOR's Certificate"],
        49: ["Cover Page"],
        50: ["Cover Page"],
        51: ["Appendix"],
    }
    texts = {
        1: "ANNEXURE A-118\nEarlier independently filed exhibit",
        48: "IN THE SUPREME COURT OF INDIA\nCERTIFICATE\nFiled by AOR",
        49: (
            "## IN THE SUPREME COURT OF INDIA\n\n"
            "### CRIMINAL APPELLATE JURISDICTION\n\n"
            "CRIMINAL APPEAL NO. OF 2023\n\n"
            "#### <u>IN THE MATTER OF :</u>\n\n"
            "SATHISH -- APPELLANT\n\nVersus\n\nTHE STATE -- RESPONDENTS\n\n"
            "#### <u>AFFIDAVIT</u>\n\n"
            "I, Sathish, do hereby state on solemn affirmation as follows:\n\n"
            "1. That I am the Appellant and competent to swear this affidavit."
        ),
        50: (
            "3. That the contents of this Criminal Appeal have been explained to me.\n"
            "4. That the Annexures are true copies of their originals.\n"
            "DEPONENT\n## <u>VERIFICATION</u>\n"
            "The contents of the above affidavit are true to my knowledge and belief."
        ),
        51: "## APPENDIX\nSection 147 Whoever is guilty of rioting",
    }

    repaired, _ = repair_compiled_split(page_parts, texts, page_count=51)

    assert repaired[49] == ["Affidavit"]
    assert repaired[50] == ["Affidavit"]
    assert repaired[51] == ["Appendix"]


def test_impugned_order_does_not_expand_backward_into_writ_body() -> None:
    """Backward fill must not pull HC writ prayer pages into Impugned Order."""
    page_parts = {
        5: ["Main Petition"],
        10: ["Impugned Order"],
    }
    texts = {
        5: (
            "IN THE SUPREME COURT OF INDIA\nCIVIL APPELLATE JURISDICTION\n"
            "SPECIAL LEAVE PETITION (CIVIL) NO. ______ OF 2026\n"
            "POSITION OF PARTIES\nMOST RESPECTFULLY SHOWETH:\n1. The instant"
        ),
        8: (
            "Respondent Nos. 2 & 3 to stay the demand till the disposal of "
            "the present petition by this Hon. Court"
        ),
        9: "VERIFICATION\nI, Ismail, director, do hereby solemnly declare",
        10: (
            "IMPUGNED ORDER\n"
            "IN THE HIGH COURT OF JUDICATURE AT BOMBAY\n"
            "ORDINARY ORIGINAL CIVIL JURISDICTION\n"
            "WRIT PETITION NO.60 OF 2015\n"
            "CORAM: A.A. SAYED & A.S. GADKARI, JJ.\n"
            "DATE: 20th February 2015\n"
            "P.C.\n"
            "1. Heard learned counsel.\n"
        ),
        11: "3. The impugned order dated 22.12.2014 has denied the benefit",
    }
    for page in range(1, 12):
        texts.setdefault(page, "body")
    repaired, _ = repair_compiled_split(page_parts, texts, page_count=11)
    assert repaired[10] == ["Impugned Order"]
    assert repaired.get(8) != ["Impugned Order"]
    assert repaired.get(9) != ["Impugned Order"]


def test_bare_hc_judgment_without_annexure_stamp_is_not_impugned() -> None:
    """Annexed HC orders (no P-n stamp, no Impugned title) must not become Impugned."""
    page_parts = {
        1: ["Cover Page"],
        2: ["Main Petition"],
    }
    texts = {
        1: "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION",
        2: (
            "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION\n"
            "MOST RESPECTFULLY SHOWETH:\n1. The petitioners"
        ),
        20: (
            "IN THE HIGH COURT OF JUDICATURE AT BOMBAY\n"
            "ORDINARY ORIGINAL CIVIL JURISDICTION\n"
            "WRIT PETITION NO.60 OF 2015\n"
            "Balwas Realty & Infrastructure Pvt Ltd. ... Petitioner\n"
            "CORAM: M.S. SANKLECHA & G.S. KULKARNI, JJ.\n"
            "DATE: 20th FEBRUARY, 2015\n"
            "P.C.\n1. This petition under Article 226\n"
        ),
        21: "2. The petitioner on 22.2.2011 applied to the CBDT\n",
        22: "//true copy//\n",
    }
    for page in range(1, 23):
        texts.setdefault(page, "body")
    repaired, _ = repair_compiled_split(page_parts, texts, page_count=22)
    assert repaired.get(20) != ["Impugned Order"]
    assert repaired.get(21) != ["Impugned Order"]
    assert repaired.get(22) != ["Impugned Order"]


def test_explicit_impugned_order_title_still_detected() -> None:
    page_parts = {1: ["Cover Page"]}
    texts = {
        1: "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION",
        5: (
            "IMPUGNED ORDER\n"
            "IN THE HIGH COURT OF JUDICATURE AT BOMBAY\n"
            "WRIT PETITION NO.60 OF 2015\n"
            "CORAM: M.S. SANKLECHA, J.\n"
        ),
    }
    for page in range(1, 6):
        texts.setdefault(page, "body")
    repaired, _ = repair_compiled_split(page_parts, texts, page_count=5)
    assert repaired[5] == ["Impugned Order"]


def test_petition_sentence_beginning_impugned_order_is_not_document_start() -> None:
    """A ground in the petition body is prose, not an Impugned Order heading."""
    from extraction_review.split_repair import _looks_like_impugned_order_start

    text = (
        "P.\n"
        "That the impugned order erred in deciding the controversy.\n"
        "The\n"
        "Impugned Order considers extraneous factors and goes beyond the case.\n"
        "The Hon'ble High Court failed to appreciate the material on record.\n"
        "29\n"
    )

    assert not _looks_like_impugned_order_start(text)


def test_front_matter_multi_page_index_listing_synopsis_not_one_page_islands() -> None:
    """Index / Listing / Synopsis continuations must not collapse to page 1 only."""
    page_parts: dict[int, list[str]] = {}
    texts = {
        1: (
            "IN THE SUPREME COURT OF INDIA\nCIVIL APPELLATE JURISDICTION\n"
            "SPECIAL LEAVE PETITION (CIVIL) NO. _______OF 2024\n"
            "PAPER BOOK\n(FOR INDEX KINDLY SEE INSIDE)\nADVOCATE FOR THE PETITIONER"
        ),
        2: (
            "RECORD OF PROCEEDINGS\n"
            "SI.No Date of Records of Proceedings Page\n1\n2\n3\n"
        ),
        3: (
            "INDEX\nSl. No. Particulars of documents Page No.\n"
            "1. Court fees\n2. Office Report on Limitation\n"
            "9. Synopsis and List of Dates B – L\n"
            "11. Special Leave Petition with affidavit.\n"
        ),
        4: (
            "Court No. 1, Shimla, H.P. in Rent Petition No. 4-2 of 2013.\n"
            "13. ANNEXURE P-2: A copy of the application dated 30.08.2021\n"
            "14. ANNEXURE P-3: A copy of the reply dated Nil\n"
            "15. ANNEXURE P-4: A copy of the judgment and order\n"
        ),
        5: (
            "17. I.A. No. _____ of 2024 :\n"
            "Application for permission to file Special Leave Petition.\n"
            "19. Filing Memo 89\n"
            "20. Vakalatnama 90\n"
            "21. Memo of Parties. 91\n"
        ),
        6: (
            "PROFORMA FOR FIRST LISTING\nSECTION: XIV (H.P.)\n"
            "The case pertains to (Please tick/check the correct box):\n"
        ),
        7: (
            "6. (a) Similar disposed of matter with citation: No\n"
            "8. Land Acquisition Matters:\n"
            "9. Tax Matters: State the tax effect: N/A\n"
            "10. Special Category: N.A.\n"
            "E-28, Second Floor,\nLajpat Nagar-I,\nNew Delhi-110024\n"
        ),
        8: (
            "SYNOPSIS\n"
            "A. The present Special Leave Petition arises out of the impugned "
            "final Judgment and Order dated 12.07.2024\n"
        ),
        9: (
            "C. That inter alia the following questions of law arise for "
            "consideration of this Hon'ble Court:\n"
            "- Whether the High Court gravely erred\n"
            "Therefore filing the present Special Leave Petition\n"
        ),
        10: "LIST OF DATES AND EVENTS\n30.10.2020 The Rent Controller passed an order",
        11: "31.08.2022 The Appellate Authority passed judgment",
        12: (
            "IN THE SUPREME COURT OF INDIA\n"
            "[Order XXI, Rule 3 (1) (a) of S.C.R., 2013]\n"
            "CIVIL APPELLATE JURISDICTION\n"
            "SPECIAL LEAVE PETITION (CIVIL) NO. OF 2024\n"
            "POSITION OF PARTIES\n"
            "1. Ajay Rawat ... Petitioner\n"
            "MOST RESPECTFULLY SHOWETH:\n1. The petitioners\n"
        ),
        13: "Grounds A. Because the High Court erred",
        14: "MAIN PRAYER:\nGrant Special Leave",
    }
    for page in range(1, 15):
        texts.setdefault(page, "body")
    repaired, _ = repair_compiled_split(page_parts, texts, page_count=14)
    assert repaired[3] == ["Index"]
    assert repaired[4] == ["Index"]
    assert repaired[5] == ["Index"]
    assert repaired[6] == ["Listing Proforma"]
    assert repaired[7] == ["Listing Proforma"]
    assert repaired[7] != ["Annexure P-28"]
    assert repaired[8] == ["Synopsis"]
    assert repaired[9] == ["Synopsis"]
    assert repaired[10] == ["List of Dates & Events"]
    assert repaired[12] == ["Main Petition"]
    assert repaired[13] == ["Main Petition"]
    assert repaired.get(9) != ["Main Petition"]


def test_repair_demotes_annexures_not_mentioned_in_index_or_main() -> None:
    """Stamped annexure absent from Index/LOD/Main → unlabeled (Unidentified)."""
    page_parts = {
        1: ["Index"],
        2: ["Main Petition"],
        10: ["Annexure P-1"],
        11: ["Annexure P-1"],
        20: ["Annexure P-9"],
        21: ["Annexure P-9"],
    }
    texts = {
        1: (
            "INDEX\nSL. NO. PARTICULARS PAGE NO.\n"
            "1. Special Leave Petition\n"
            "2. ANNEXURE P-1: Writ Petition copy\n"
        ),
        2: (
            "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION\n"
            "annexed herewith and marked as ANNEXURE P-1\n"
        ),
        10: "ANNEXURE P-1\nIN THE HIGH COURT",
        11: "writ body",
        20: "ANNEXURE P-9\nstray exhibit not in Index",
        21: "stray body",
    }
    for page in range(1, 22):
        texts.setdefault(page, "body")

    repaired, _ = repair_compiled_split(page_parts, texts, page_count=21)
    assert repaired[10] == ["Annexure P-1"]
    assert repaired[11] == ["Annexure P-1"]
    assert 20 not in repaired
    assert 21 not in repaired


def test_index_places_unstamped_annexure_islands_by_date() -> None:
    """Index P-n rows label HC / SCI RoP islands even without ANNEXURE stamps."""
    page_parts = {
        1: ["Cover Page"],
        2: ["Index"],
        3: ["List of Dates & Events"],
        8: ["Main Petition"],
        12: ["Affidavit"],
    }
    texts = {
        1: (
            "IN THE SUPREME COURT OF INDIA\nCIVIL APPELLATE JURISDICTION\n"
            "CURATIVE PETITION\nPAPER BOOK\n(FOR INDEX KINDLY SEE INSIDE)"
        ),
        2: (
            "INDEX\nSL. NO. PARTICULARS PAGE NO.\n"
            "1. List of dates\n"
            "2. Curative Petition with affidavit.\n"
            "4. ANNEXURE P-1: A copy of the Writ Petition No. 60 of 2015 "
            "dated 9.1.2015.\n"
            "5. ANNEXURE P-3: A copy of the judgment and final order dated "
            "20th February, 2015.\n"
            "7. ANNEXURE P-4: A copy of the order dated 16.03.2015 in "
            "Special Leave Petition (Civil) No. 7595 of 2015.\n"
            "8. ANNEXURE P-5: A copy of the order dated 17.08.2015 in "
            "Special Leave Petition (Civil) No. 7595 of 2015.\n"
            "9. ANNEXURE P-6: A copy of the order dated 12.01.2016 in "
            "Special Leave Petition (Civil) No. 7595 of 2015.\n"
            "10. ANNEXURE P-7: A copy of the order dated 12.04.2016 in "
            "Review Petition (Civil) No. 1512 of 2016.\n"
        ),
        3: "LIST OF DATES\n2015 Writ Petition filed",
        8: (
            "IN THE SUPREME COURT OF INDIA\nCURATIVE PETITION\n"
            "POSITION OF PARTIES\nMOST RESPECTFULLY SHOWETH:\n1. The petitioner"
        ),
        12: (
            "IN THE SUPREME COURT OF INDIA\nAFFIDAVIT\nI, the deponent, solemnly affirm"
        ),
        13: (
            "IN THE HIGH COURT OF JUDICATURE AT BOMBAY\n"
            "WRIT PETITION No. 60 of 2015\nMOST RESPECTFULLY SHOWETH"
        ),
        14: "writ petition body continuation",
        15: (
            "IN THE HIGH COURT OF JUDICATURE AT BOMBAY\n"
            "WRIT PETITION NO.60 OF 2015\n"
            "CORAM: M.S.SANKLECHA & G.S.KULKARNI, JJ.\n"
            "DATE: 20th FEBRUARY, 2015\nP.C.\n1. This petition is dismissed"
        ),
        16: "judgment body continuation",
        17: (
            "ITEM NO.37 COURT NO.5 SECTION IIIA\n"
            "S U P R E M E C O U R T O F I N D I A\n"
            "RECORD OF PROCEEDINGS\n"
            "Petition(s) for Special Leave to Appeal (C) No.7595/2015\n"
            "Date 16/03/2015 This petition was called on for hearing"
        ),
        18: (
            "ITEM NO.205 COURT NO.5 SECTION IIIA\n"
            "S U P R E M E C O U R T O F I N D I A\n"
            "RECORD OF PROCEEDINGS\n"
            "Petition(s) for Special Leave to Appeal (C) No.7595/2015\n"
            "Date 17/08/2015 This petition was called on for hearing"
        ),
        19: (
            "ITEM NO.19 COURT NO.2 SECTION IIIA\n"
            "S U P R E M E C O U R T O F I N D I A\n"
            "RECORD OF PROCEEDINGS\n"
            "Petition(s) for Special Leave to Appeal (C) No.7595/2015\n"
            "Date 12/01/2016 This petition was called on for hearing"
        ),
        20: (
            "IN THE SUPREME COURT OF INDIA\n"
            "REVIEW PETITION(CIVIL) NO.1512 OF 2016\n"
            "ORDER\nWe have perused the Review Petition"
        ),
        21: (
            "Chamber matter SECTION IIIA\n"
            "S U P R E M E C O U R T O F I N D I A\n"
            "RECORD OF PROCEEDINGS\n"
            "R. P. (C) No. 1512/2016 In SLP (C) No. 7595/2015\n"
            "Date 12/04/2016 This petition was circulated today."
        ),
    }
    for page in range(1, 22):
        texts.setdefault(page, "body")

    repaired, _ = repair_compiled_split(page_parts, texts, page_count=21)
    assert repaired[13] == ["Annexure P-1"]
    assert repaired[14] == ["Annexure P-1"]
    assert repaired[15] == ["Annexure P-3"]
    assert repaired[16] == ["Annexure P-3"]
    assert repaired[17] == ["Annexure P-4"]
    assert repaired[18] == ["Annexure P-5"]
    assert repaired[19] == ["Annexure P-6"]
    assert repaired[20] == ["Annexure P-7"]
    assert repaired[21] == ["Annexure P-7"]
    # Must not land in Impugned Order or paper-book Record of Proceedings.
    for page in range(13, 22):
        assert repaired.get(page) != ["Impugned Order"], page
        assert repaired.get(page) != ["Record of Proceedings"], page


def test_duplicate_stamp_realigns_to_index_particulars() -> None:
    """When ANNEXURE P-4 is stamped twice, Index particulars separate P-3 vs P-4."""
    page_parts = {
        1: ["Cover Page"],
        2: ["Index"],
        5: ["Main Petition"],
        8: ["Affidavit"],
    }
    texts = {
        1: ("IN THE SUPREME COURT OF INDIA\nPAPER BOOK\n(FOR INDEX KINDLY SEE INSIDE)"),
        2: (
            "INDEX\n"
            "1. Main Petition\n"
            "2. ANNEXURE P-3: A true copy of the communication from "
            "Sub-Divisional Officer (Civil) to Deputy Commissioner dated 30.06.2022.\n"
            "3. ANNEXURE P-4: A true copy of FIR No. 177 dated 22.07.2025.\n"
        ),
        5: (
            "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION\n"
            "POSITION OF PARTIES\nMOST RESPECTFULLY SHOWETH:\n1. The petitioner"
        ),
        8: "IN THE SUPREME COURT OF INDIA\nAFFIDAVIT\nI solemnly affirm",
        10: (
            "ANNEXURE P-4\nFrom,\nSub-Divisional Officer (Civil), Narnaul.\n"
            "To,\nDeputy Commissioner\nLetter No 3687 Dated 30-06-2022\n"
            "Subject :- Regarding recovery"
        ),
        11: "SDO communication body continuation",
        12: (
            "ANNEXURE P-4\nFirst information Report\n"
            "{U/S 154 Cr.P-C}\nFIR No.: 0177\nDated 22/07/2025\n"
        ),
        13: "FIR body continuation",
    }
    for page in range(1, 14):
        texts.setdefault(page, "body")
    repaired, _ = repair_compiled_split(page_parts, texts, page_count=13)
    assert repaired[10] == ["Annexure P-3"]
    assert repaired[11] == ["Annexure P-3"]
    assert repaired[12] == ["Annexure P-4"]
    assert repaired[13] == ["Annexure P-4"]


def test_repair_keeps_respondent_annexure_r_series() -> None:
    """Printed ANNEXURE R-n must stay Respondent series, not forced to P."""
    page_parts = {
        1: ["Index"],
        2: ["Main Petition"],
        10: ["Annexure R-1"],
        11: ["Annexure R-1"],
    }
    texts = {
        1: (
            "INDEX\n1. Special Leave Petition\n"
            "2. ANNEXURE P-1: Writ Petition\n"
            "3. ANNEXURE R-1: Counter affidavit of Respondent\n"
        ),
        2: (
            "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION\n"
            "annexed as ANNEXURE P-1 and ANNEXURE R-1\n"
        ),
        5: "ANNEXURE P-1\nIN THE HIGH COURT\nWRIT PETITION",
        6: "writ body",
        10: "ANNEXURE R-1\nCOUNTER AFFIDAVIT ON BEHALF OF THE RESPONDENT",
        11: "respondent annexure body",
    }
    for page in range(1, 12):
        texts.setdefault(page, "body")
    repaired, _ = repair_compiled_split(page_parts, texts, page_count=11)
    assert repaired[5] == ["Annexure P-1"]
    assert repaired[10] == ["Annexure R-1"]
    assert repaired[11] == ["Annexure R-1"]
    assert repaired.get(10) != ["Annexure P-1"]


def test_contiguous_stamped_annexures_survive_incomplete_index() -> None:
    """Index stops at P-7 but printed P-11/P-12 stamps must stay attached."""
    page_parts = {
        1: ["Index"],
        2: ["Main Petition"],
        5: ["Application 1"],
    }
    texts = {
        1: (
            "INDEX\n1. Special Leave Petition\n"
            "2. ANNEXURE P-1: plaint\n"
            "3. ANNEXURE P-7: IA copy\n"
        ),
        2: (
            "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION\n"
            "MOST RESPECTFULLY SHOWETH:\nmarked as ANNEXURE P-1 and ANNEXURE P-7\n"
            "and ANNEXURE P-8 ANNEXURE P-9 ANNEXURE P-10\n"
        ),
        5: (
            "IN THE SUPREME COURT OF INDIA\nI.A. NO. ____ of 2026\n"
            "APPLICATION FOR ADDITIONAL DOCUMENTS\n"
        ),
        6: "application body asking to place Annexures P-11 and P-12",
        7: "ANNEXURE-P11\nAdditional document start",
        8: "P-11 body",
        9: "ANNEXURE-P12\nFurther document",
        10: "P-12 body",
        3: "ANNEXURE P-1\nIN THE HIGH COURT",
        4: "ANNEXURE P-7\nIA body",
    }
    for page in range(1, 11):
        texts.setdefault(page, "body")
    repaired, _ = repair_compiled_split(page_parts, texts, page_count=10)
    assert repaired[7] == ["Annexure P-11"]
    assert repaired[8] == ["Annexure P-11"]
    assert repaired[9] == ["Annexure P-12"]
    assert repaired[5] == ["Application 1"]
    assert repaired[6] == ["Application 1"]


def test_arbitration_preface_is_not_impugned_and_a_series_stamps_stick() -> None:
    """Defect-style book: Synopsis/LOD tagged Impugned Order, A-n tagged P-n / PoA."""
    page_parts = {
        1: ["Index"],
        2: ["Impugned Order"],
        3: ["Impugned Order"],
        4: ["Impugned Order"],
        5: ["Impugned Order"],
        6: ["Impugned Order"],
        7: ["Main Petition"],
        8: ["Affidavit"],
        9: ["List of Dates & Events"],
        10: ["PoA/BR"],
        11: ["Annexure P-4"],
        12: ["Filing Memo"],
    }
    texts = {
        1: (
            "ANNEXURE D\n"
            "PROPOSED ADVOCATE'S CHECK LIST (TO BE CERTIFIED BY ADVOCATE-ON-RECORD)\n"
            "1 SLP (C) has been filed in Form No. 28 with certificate. N/A\n"
            "2 The Petition is as per the provision of Order XV Rule 1. Yes\n"
            "7. List of Dates\n"
            "particulars page no"
        ),
        2: (
            "SYNOPSIS\nThe Petitioner seeks appointment of an Arbitral Tribunal "
            "under Section 11(6) of the Arbitration and Conciliation Act, 1996."
        ),
        3: (
            "end customers and caters to a global clientele. The Respondent "
            "failed to operate the agreed rotations."
        ),
        4: "LIST OF DATES AND EVENTS\n08.03.2024 The parties executed the Agreement.",
        5: (
            "in breach of its obligations; and the Respondent failed to remedy "
            "the breach despite multiple intimations by the Petitioner."
        ),
        6: (
            "IN THE SUPREME COURT OF INDIA\nCIVIL ORIGINAL JURISDICTION\n"
            "ARBITRATION PETITION NO. OF 2025\n"
            "MOST RESPECTFULLY SHOWETH:\n1. The Petitioner is a company."
        ),
        7: "2. The Respondent is a company. Grounds. PRAYER.",
        8: (
            "IN THE SUPREME COURT OF INDIA\nAFFIDAVIT\n"
            "I, Koba Lakia, do hereby solemnly affirm and declare as under."
        ),
        9: (
            "contents of the List of Dates and the present Arbitration petition "
            "which are true and correct.\nDEPONENT\nVERIFICATION\n"
            "Verified at on this day of November, 2025."
        ),
        10: (
            "ANNEXURE A-1\nCERTIFIED TRUE COPY OF THE RESOLUTION PASSED "
            "AT THE MEETING OF THE PARTNERS\nRESOLVED THAT Mr. Koba Lakia "
            "is authorised to sign pleadings."
        ),
        11: (
            "ANNEXURE A-4\nTERMINATION and REFUND NOTICE\n"
            "To: Nipun ANAND\nPRADHAAN AIR EXPRESS PVT LTD"
        ),
        12: (
            "IN THE SUPREME COURT OF INDIA\nFILING INDEX\n"
            "1. Arbitration Petition with affidavit 5000\n"
            "2. Vakalatnama And Memo 10"
        ),
    }
    repaired, _ = repair_compiled_split(page_parts, texts, page_count=12)
    assert repaired[1] == ["Advocate's Checklist"]
    assert repaired[2] == ["Synopsis"]
    assert repaired[3] == ["Synopsis"]
    assert repaired[4] == ["List of Dates & Events"]
    assert repaired[5] == ["List of Dates & Events"]
    assert "Impugned Order" not in {
        name for names in repaired.values() for name in names
    }
    assert repaired[8] == ["Affidavit"]
    assert repaired[9] == ["Affidavit"]
    assert repaired[10] == ["Annexure A-1"]
    assert repaired[11] == ["Annexure A-4"]
    assert repaired[12] == ["Filing Memo"]


def test_index_folio_is_checked_and_body_citation_is_not_a_folio() -> None:
    """Index page 36 is the sheet numbered 36, not a 'page 36' cite in the petition."""
    page_parts = {
        1: ["Index"],
        2: ["Main Petition"],
        3: ["Annexure P-4"],
        4: ["Vakalatnama"],
        5: ["Vakalatnama"],
    }
    texts = {
        1: (
            "INDEX\n"
            "1. Annexure A-4 Reminder Notice\n"
            "2. V AKALATNAMA\n"
            "3. Payment receipt for sum of Rs. 15000/-\n"
            "36\n61-63B\n64\n"
        ),
        2: (
            "IN THE SUPREME COURT OF INDIA\n"
            "MOST RESPECTFULLY SHOWETH:\n"
            "marked as Annexure A-4 (page 36).\n"
            "2"
        ),
        3: "ANNEXURE A-4\nReminder Notice\n36",
        4: "VAKALATNAMA\nIN THE SUPREME COURT OF INDIA\n61",
        5: "SUPREME COURT OF INDIA\nCASH & ACCOUNTS\nReceived from the advocate\n64",
    }
    repaired, _ = repair_compiled_split(page_parts, texts, page_count=5)
    assert repaired[2] == ["Main Petition"]
    assert repaired[3] == ["Annexure A-4"]
    assert repaired[4] == ["Vakalatnama"]
    assert repaired[5] == ["Court Fees"]


def test_scanned_synopsis_continues_without_readable_letter_folios():
    texts = {
        1: "SYNOPSIS\nThe petitioner seeks relief in this case.",
        2: "The following reasons explain the petitioner's grievance in detail.",
        3: "The proceedings continued and the relief remains necessary today.",
        4: "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION (CIVIL)\nPOSITION OF PARTIES\nMOST RESPECTFULLY SHOWETH:",
    }
    repaired, _ = repair_compiled_split({3: ["Impugned Order"]}, texts, page_count=4)
    assert all(repaired[p] == ["Synopsis"] for p in (1, 2, 3))


def test_index_content_matching_supports_sessions_case_and_ocr_policy_date():
    from extraction_review.split_repair import _score_island_for_index_annexure

    assert (
        _score_island_for_index_annexure(
            "In the Court of Additional Sessions Judge\nST No. 943/03\nJUDGEMENT",
            "Order dated 27.05.2006 in S.T. No 943 / 2003",
            "Annexure P-1",
        )
        >= 9
    )
    assert (
        _score_island_for_index_annexure(
            'From:-\nPrincipal Secretary\nLucknow, Date: 28" July, 2021\nPolicy',
            "Policy dated 28.7.21",
            "Annexure P-5",
        )
        >= 9
    )


def test_annexure_realign_does_not_read_dates_from_later_bail_application():
    from extraction_review.split_repair import (
        _realign_annexure_boundaries_to_index_content,
    )

    texts = {
        1: "INDEX\n1. ANNEXURE P/1\nOrder dated 27.05.2006\n2. ANNEXURE P/2\nOrder dated 21.02.2022",
        2: "SUPREME COURT OF INDIA\nRECORD OF PROCEEDINGS\nDate : 27-05-2006\nORDER",
        3: "SUPREME COURT OF INDIA\nRECORD OF PROCEEDINGS\nDate : 21-02-2022\nORDER",
        4: "IN THE SUPREME COURT OF INDIA\nCRL M.P. NO. OF 2023\nAPPLICATION FOR BAIL\nThe order dated 27.05.2006 is discussed again.",
    }
    parts = {
        1: ["Index"],
        2: ["Annexure P-1"],
        3: ["Annexure P-2"],
        4: ["Application 1"],
    }
    repaired = _realign_annexure_boundaries_to_index_content(parts, texts, 4)
    assert repaired[3] == ["Annexure P-2"]
    assert repaired[4] == ["Application 1"]


def test_ocr_affidavit_numbered_paragraphs_do_not_extend_index():
    from extraction_review.split_repair import _looks_like_index_continuation

    affidavit = (
        "IN THE SUPREME COURT OF INDIA\nCIVIL APPELLATE JURISDICTION\n"
        "CURATIVE PETITION (CIVIL) NO. OF 2016\nIN\nREVIEW PETITION (CIVIL)\n"
        "IN\nSPECIAL LEAVE PETITION (CIVIL)\nIN THE MATTER OF:\n"
        "A Company ...Petitioner\nVERSUS\nA Board ...Respondent\nAFFIDAVIT\n"
        "I, the Director, do hereby solemnly affirm and state as under:\n"
        "1.\nThat I am duly authorized to swear this affidavit.\n"
        "2.\nThat I have read the Synopsis and List of Dates and Curative Petition.\n"
        "3.\nI state that the Curative Petition is confined only to the pleadings.\n"
        "Copies of the annexures are true copies.\nDEPONENT\nVERIFICATION\n"
        "I solemnly verify that the contents are true."
    )
    assert not _looks_like_index_continuation(affidavit)
    repaired, _ = repair_compiled_split(
        {1: ["Index"], 2: ["Index"]},
        {
            1: "INDEX\nSL. NO. PARTICULARS PAGE NO.\n1. Curative Petition with affidavit",
            2: affidavit,
        },
        page_count=2,
    )
    assert repaired == {1: ["Index"], 2: ["Affidavit"]}


def test_outer_annexure_stamp_wins_over_nested_lower_court_index():
    from extraction_review.document_parts import annexure_label_from_text
    from extraction_review.split_repair import _looks_like_index_continuation

    text = (
        "ANNEXURE-P11\n217\nIN THE HIGH COURT OF DELHI AT NEW DELHI\n"
        "C.S. (OS) NO. 1251/2009\nPLAINTIFF VERSUS DEFENDANTS\n"
        "INDEX\nS.No. Particulars Pages Court Fees\n"
        "1. Written Statement with supporting Affidavit 1-39"
    )
    assert annexure_label_from_text(text) == "Annexure P-11"
    assert not _looks_like_index_continuation(text)


def test_ocr_aor_certificate_accepts_only_misread_as_oniy():
    from extraction_review.split_repair import _outer_anchor_label

    text = (
        "IN THE SUPREME COURT OF INDIA\nCIVIL APPELLATE JURISDICTION\n"
        "SPECIAL LEAVE PETITION (C) NO. OF 2025\nCERTIFICATE\n"
        "Certified that the Special Leave Petition is confined oniy to the "
        "pleadings before the Court whose order is challenged.\nFILED BY\n"
        "[TINA GARG]\nAdvocate for the Petitioner"
    )
    assert _outer_anchor_label(text) == "AOR's Certificate"


def test_defect_curing_declaration_is_not_aor_certificate() -> None:
    from extraction_review.split_repair import _outer_anchor_label

    declaration = (
        "DAIRY NO. 7742/2021\n"
        "DECLEARTION\n"
        "All defects have been duly cured. The matter added / deleted / modified "
        "is only for curing of defects and no other changes have been made.\n"
        "The paper books are complete in all respects.\n"
        "Signature\nM/s Manoj Swarup & Co.\nAdvocate for Petitioners"
    )
    certificate = (
        "IN THE SUPREME CQURT OF INDIA\nCIVIL APPELLATE JURISDICTION\n"
        "SPECIAL LEAVE PETITION (C) NO. OF 2025\nCERTIFICATE\n"
        "Certified that the Special Leave Petition is confined only to the "
        "pleadings before the Court whose order is challenged.\n"
        "DRAWN & FILED BY\nAdvocate-on-Record"
    )

    assert _outer_anchor_label(declaration) == "AOR's Declaration"
    assert _outer_anchor_label(certificate) == "AOR's Certificate"


def test_petitioner_in_person_defect_declaration_is_aor_declaration() -> None:
    from extraction_review.split_repair import _outer_anchor_label

    declaration = (
        "DECLARATION\n"
        "DIARY NO. 43853 OF 2025\n"
        "I hereby declared that all defects have been duly cured. Whatever has been "
        "added/modified in the petition is the result of curing of defects and nothing "
        "else. Except curing the defects, nothing has been done. Paperbooks are "
        "complete in all respects.\n"
        "Dated: 05.09.2025\n"
        "(Lakhan Mucchal)\n"
        "Petitioner-in-Person"
    )
    assert _outer_anchor_label(declaration) == "AOR's Declaration"


def test_repair_separates_declaration_and_certificate_pages() -> None:
    texts = {
        3: (
            "DAIRY NO. 7742/2021\nDECLARATION\n"
            "All defects have been duly cured. Additions and deletions are only "
            "for curing the defects. The paper books are complete.\n"
            "Signature of AOR\nAdvocate for Petitioner"
        ),
        32: (
            "IN THE SUPREME COURT OF INDIA\nCIVIL APPELLATE JURISDICTION\n"
            "SPECIAL LEAVE PETITION (C) NO. OF 2025\nCERTIFICATE\n"
            "Certified that the petition is confined only to the pleadings "
            "before the Court whose order is challenged.\nFILED BY\n"
            "Advocate-on-Record"
        ),
    }
    for page in range(1, 33):
        texts.setdefault(page, "")

    repaired, _ = repair_compiled_split(
        {3: ["AOR's Certificate"], 32: ["AOR's Certificate"]},
        texts,
        page_count=32,
    )

    assert repaired[3] == ["AOR's Declaration"]
    assert repaired[32] == ["AOR's Certificate"]


def test_noisy_scanned_annexure_stamp_and_index_row_are_distinguished():
    from extraction_review.document_parts import annexure_label_from_text

    assert (
        annexure_label_from_text(
            "i so ANNEXURE-P-11 as\nCNR No: CHCH020002042022\nPresent: Counsel"
        )
        == "Annexure P-11"
    )
    assert (
        annexure_label_from_text(
            "ANNEXURE-P-14 0-185\nIN THE HIGH COURT AT CHANDIGARH\nCivil Writ Petition"
        )
        == "Annexure P-14"
    )
    assert (
        annexure_label_from_text("18.\nANNEXURE P/6\nA true copy of Rejoinder\n124-133")
        is None
    )
    assert (
        annexure_label_from_text(
            "IN THE SUPREME COURT OF INDIA\nCERTIFICATE\nThe petition is confined "
            "to the pleadings.\nAnnexure-P-18 which is being filed with an application."
        )
        is None
    )


def test_indexed_high_court_appellant_memo_is_restored_after_filing_memo():
    texts = {
        1: (
            "INDEX\nSl. No. Particulars Page No.\n"
            "26. Filing Memo 304\n27. Vakalatnama 305-306\n"
            "28. Memo of Parties 307"
        ),
        2: "FILING MEMO\nIN THE SUPREME COURT OF INDIA\n304",
        3: (
            "IN THE HIGH COURT OF DELHI AT NEW DELHI\n"
            "CIVIL APPELLATE JURISDICTION\nFAO(OS) NO. OF 2025\n"
            "MEMO OF PARTIES\nADARSH SHARMA ... APPELLANT\nVERSUS\n"
            "HARSH SHARMA ... RESPONDENT\n307"
        ),
    }
    repaired, _ = repair_compiled_split(
        {1: ["Index"], 2: ["Filing Memo"]}, texts, page_count=3
    )
    assert repaired[3] == ["Memo of Parties"]


def test_scan_only_vakalatnama_and_appearance_are_restored_after_filing_memo():
    texts = {
        1: (
            "INDEX\n26. Filing Memo 304\n"
            "27. Vakalatnama & Appearance 305-306\n"
            "28. Memo of Parties 307"
        ),
        2: (
            "FILING MEMO\nIN THE SUPREME COURT OF INDIA\n"
            "5. Vakalatanama and memo of appearance 1+3\n304"
        ),
        # Embedded text from the scanned sheets contains only folio + date.
        3: "305\n21\nJanuary 2026.",
        4: "306\n21\nJanuary 2026.",
        5: (
            "IN THE HIGH COURT OF DELHI AT NEW DELHI\nFAO(OS) NO. OF 2025\n"
            "MEMO OF PARTIES\nADARSH SHARMA ... APPELLANT\nVERSUS\n"
            "HARSH SHARMA ... RESPONDENT\n307"
        ),
    }
    repaired, _ = repair_compiled_split(
        {
            1: ["Index"],
            2: ["Filing Memo"],
            3: ["Filing Memo"],
            4: ["Filing Memo"],
        },
        texts,
        page_count=5,
    )

    assert repaired[3] == ["Vakalatnama"]
    assert repaired[4] == ["Memo of Appearance"]
    assert repaired[5] == ["Memo of Parties"]


def test_explicit_high_court_memo_overrides_impugned_order_carry() -> None:
    texts = {
        1: (
            "HON'BLE HIGH COURT OF JUDICATURE OF BOMBAY\n"
            "BENCH AT AURANGABAD\nWRIT PETITION NO. 12255 OF 2015\n"
            "MEMO OF PARTIES BEFORE THE HIGH COURT\n"
            "1. K.D.R. Farms ... PETITIONER 1\nVERSUS\n"
            "1. The State of Maharashtra ... RESPONDENT NO. 1"
        ),
        2: (
            "5. Pawan Kumar Sharma ... Respondent No. 5\n"
            "6. Raibham ... Respondent No. 6\n"
            "9. Mr. Pratap ... Respondent No. 9"
        ),
    }

    repaired, _ = repair_compiled_split(
        {1: ["Impugned Order"], 2: ["Impugned Order"]},
        texts,
        page_count=2,
    )

    assert repaired == {1: ["Memo of Parties"], 2: ["Memo of Parties"]}


def test_lower_court_memo_heading_variants_map_to_memo_of_parties() -> None:
    from extraction_review.split_repair import _outer_anchor_label

    caption = "IN THE HIGH COURT OF DELHI AT NEW DELHI\n"
    for heading in (
        "MEMORANDUM OF PARTIES",
        "MEMO OF PARITIES OF JUDGEMENT",
        "MEMO OF JUDGMENT",
        "MEMO OF PARTIES BEFORE THE HIGH COURT",
    ):
        assert _outer_anchor_label(caption + heading) == "Memo of Parties"

    # A numbered Index entry is a reference, not the start of the memo.
    assert (
        _outer_anchor_label("INDEX\n21. Memo of Parties 105-106") != "Memo of Parties"
    )
    # Wrapped judgment prose is not a document heading.
    assert (
        _outer_anchor_label(
            "FAO(OS) 58/2020\n16. As per the Memo of Parties\n"
            "Memo of Parties extracted herein above, the parties are not the same."
        )
        != "Memo of Parties"
    )


def test_numbered_challenged_judgment_is_removed_from_synopsis_and_memo() -> None:
    texts = {
        1: "SYNOPSIS\nBackground and questions presented\nB",
        2: "LIST OF DATES AND EVENTS\n01.01.2020 Cause arose\nV",
        3: (
            "2025:DHC:9725\nIN THE HIGH COURT OF DELHI AT NEW DELHI\n"
            "JUDGEMENT (ORAL)\n1. The present appeal is considered.\nPage 1 of 3\n"
            "Signing Date:11.11.2025"
        ),
        4: (
            "IN THE HIGH COURT OF DELHI AT NEW DELHI\n"
            "Memo of Parties extracted herein above, the parties differ.\n"
            "Page 2 of 3\nSigning Date:11.11.2025"
        ),
        5: (
            "IN THE HIGH COURT OF DELHI AT NEW DELHI\n"
            "For the foregoing reasons the appeal is dismissed.\n"
            "Page 3 of 3\nSigning Date:11.11.2025"
        ),
        6: (
            "IN THE SUPREME COURT OF INDIA\nPETITION FOR SPECIAL LEAVE\n"
            "MOST RESPECTFULLY SHOWETH"
        ),
    }
    repaired, _ = repair_compiled_split(
        {
            1: ["Synopsis"],
            2: ["List of Dates & Events"],
            3: ["Synopsis"],
            4: ["Memo of Parties"],
            5: ["Impugned Order"],
            6: ["Main Petition"],
        },
        texts,
        page_count=6,
    )
    assert [repaired[page] for page in (3, 4, 5)] == [
        ["Impugned Order"],
        ["Impugned Order"],
        ["Impugned Order"],
    ]


def test_lower_court_index_stays_in_surrounding_annexure() -> None:
    texts = {
        1: "ANNEXURE P-4\nIN THE HIGH COURT OF DELHI\nOrder",
        2: "92\nIN THE HIGH COURT OF DELHI\nINDEX-II\n1. Plaint 1-20",
        3: "IN THE HIGH COURT OF DELHI\nContinuation of plaint\n93",
    }
    repaired, _ = repair_compiled_split(
        {1: ["Annexure P-4"], 2: ["Index"], 3: ["Annexure P-4"]},
        texts,
        page_count=3,
    )
    assert repaired[2] == ["Annexure P-4"]


def test_numbered_inner_index_survives_a_corrupted_court_caption() -> None:
    texts = {
        1: "ANNEXURE P-4\nReproduced record\n100",
        2: "101\n4NCTHE HON'BLE HIGH COURT OF DELHI\nINDEX-III\n1. Plaint",
        3: "Reproduced record continues\n102",
    }
    repaired, _ = repair_compiled_split(
        {1: ["Annexure P-4"], 2: ["Index"], 3: ["Annexure P-4"]},
        texts,
        page_count=3,
    )
    assert repaired[2] == ["Annexure P-4"]


def test_inner_index_uses_master_index_folio_range_without_annexure_neighbour() -> None:
    texts = {
        1: "INDEX\n16.\tAnnexure P-4: A true copy of the plaint\t73-144",
        2: (
            "92\nIN THE HIGH COURT OF DELHI\nINDEX-II\n1. Plaint 1-20\n"
            "Advocate for Plaintiff\nTel.No.22306536\n92"
        ),
        3: "101\n4NCTHE HON'BLE HIGH COURT OF DELHI\nINDEX-III\n1. Plaint\n101",
        4: "104\nIN THE HIGH COURT OF DELHI\nINDEX-IV\n1. Documents\n104",
    }
    repaired, _ = repair_compiled_split(
        {1: ["Index"], 2: ["Index"], 3: ["Index"], 4: ["Index"]},
        texts,
        page_count=4,
    )
    assert repaired[1] == ["Index"]
    assert [repaired[page] for page in (2, 3, 4)] == [
        ["Annexure P-4"],
        ["Annexure P-4"],
        ["Annexure P-4"],
    ]


def test_unowned_lower_court_index_is_not_left_as_main_index() -> None:
    texts = {1: "92\nIN THE HIGH COURT OF DELHI\nINDEX-II\n1. Plaint 1-20"}
    repaired, _ = repair_compiled_split({1: ["Index"]}, texts, page_count=1)
    assert 1 not in repaired


def test_annexure_does_not_expand_backward_before_its_printed_stamp() -> None:
    texts = {
        1: (
            "GOVERNMENT OF MAHARASHTRA\nREGISTRATION CERTIFICATE\n"
            "True Translated Copy\n23C"
        ),
        2: "Original Marathi registration certificate\n23D",
        3: "24\nANNEXURE P-1\nOffice of the Commissioner for Co-operation",
        4: "25\nContinuation of the Annexure P-1 record",
    }

    repaired, _ = repair_compiled_split(
        {3: ["Annexure P-1"]},
        texts,
        page_count=4,
    )

    assert 1 not in repaired
    assert 2 not in repaired
    assert repaired[3] == ["Annexure P-1"]
    assert repaired[4] == ["Annexure P-1"]


def test_rop_index_order_sheet_and_continuation_stay_before_main_index() -> None:
    texts = {
        1: "INDEX\n#\nDate of Record of Proceeding\nPages\n1\n2\n3",
        2: (
            "ITEM NO.42 COURT NO.1 SECTION IV-D\n"
            "S U P R E M E C O U R T O F I N D I A\n"
            "RECORD OF PROCEEDINGS\nSPECIAL LEAVE PETITION\n"
            "1. Permission is granted.\n2. Delay is condoned."
        ),
        3: "condoned.\n3. Issue notice.\nASSISTANT REGISTRAR\n2",
        4: "INDEX\nS.No. Particulars Page No.\n1. Synopsis B-G\n2. Petition 1-10",
        5: (
            "IN THE SUPREME COURT OF INDIA\n"
            "(OFFICE REPORT ON LIMITAION)\n"
            "1. The petition is within time."
        ),
    }
    repaired, _ = repair_compiled_split({}, texts, page_count=5)

    assert repaired[1] == ["Record of Proceedings"]
    assert repaired[2] == ["Record of Proceedings"]
    assert repaired[3] == ["Record of Proceedings"]
    assert repaired[4] == ["Index"]
    assert repaired[5] == ["Office Report on Limitation"]


def test_early_rop_stops_at_following_application_heading() -> None:
    texts = {
        1: (
            "DELIVERY MODE: REGISTERED\n"
            "IN THE SUPREME COURT OF INDIA\n"
            "RECORD OF PROCEEDINGS\n"
            "SPECIAL LEAVE PETITION (C) NO. 5253 OF 2021"
        ),
        2: (
            "IN THE SUPREME COURT OF INDIA\n"
            "I.A. NO. OF 2021\n"
            "APPLICATION FOR EXEMPTION FROM FILING OFFICIAL TRANSLATION\n"
            "MOST RESPECTFULLY SHOWETH"
        ),
        3: (
            "The applicant seeks exemption from filing the official translation.\n"
            "PRAYER\nADVOCATE FOR THE PETITIONER"
        ),
        4: "VERIFICATION\nVerified at New Delhi that the contents are true.",
    }
    # Reproduce the relevant late-repair state: the Registry notice starts an
    # RoP run while the explicit Application heading is already recognized.
    # The old RoP restoration overwrote that stronger Application anchor.
    page_parts = {
        1: ["Record of Proceedings"],
        2: ["Application 1"],
    }

    repaired, _ = repair_compiled_split(page_parts, texts, page_count=4)

    assert repaired[1] == ["Record of Proceedings"]
    assert repaired[2] == ["Application 1"]
    assert repaired[3] == ["Application 1"]
    assert repaired[4] == ["Application 1"]


def test_scanner_filename_marks_memo_of_parties_continuation() -> None:
    texts = {
        1: (
            "IN THE HIGH COURT OF PUNJAB AND HARYANA\n"
            "MEMO OF PARTY\nVinod ... Petitioner\nVersus\nState ... Respondent"
        ),
        2: (
            "RFA_665_2018_MEMO_OF_PARTIES 07-Aug-2025\n"
            "OPENING SHEET FOR CIVIL APPEALS\n"
            "IN THE HIGH COURT OF PUNJAB AND HARYANA"
        ),
    }
    repaired, _ = repair_compiled_split({}, texts, page_count=2)
    assert repaired == {1: ["Memo of Parties"], 2: ["Memo of Parties"]}


def test_judgment_exhibit_table_is_not_outer_annexure_stamp() -> None:
    from extraction_review.document_parts import annexure_label_from_text

    text = (
        "RFA No.8145 of 2014 (O&M) and other connected cases\n"
        "4 P-4 10.02.2006 12945\n"
        "11 P-11 16.06.2008 12513\n"
        "12 P-12 03.01.2007 8668\n"
        "13 P-13 16.06.2008 2512\n"
    )
    assert annexure_label_from_text(text) is None


def test_application_verification_affidavit_stays_with_application() -> None:
    texts = {
        1: (
            "IN THE SUPREME COURT OF INDIA\nI.A. NO. OF 2025\n"
            "APPLICATION FOR CONDONATION OF DELAY\nMOST RESPECTFULLY SHOWETH"
        ),
        2: "PRAYER\nThe application may be allowed.\nFILED BY",
        3: (
            "IN THE SUPREME COURT OF INDIA\nAFFIDAVIT\n"
            "The accompanying Application has been drafted on my instructions.\n"
            "DEPONENT\nVERIFICATION"
        ),
    }
    repaired, _ = repair_compiled_split({1: ["Application 1"]}, texts, page_count=3)
    assert repaired == {
        1: ["Application 1"],
        2: ["Application 1"],
        3: ["Application 1"],
    }


def test_annexure_affidavit_is_not_promoted_to_main_affidavit() -> None:
    """An affidavit reproduced inside a P-n document keeps its Annexure owner."""
    texts = {
        1: (
            "ANNEXURE P-2\nIN THE SUPREME COURT OF INDIA\nAFFIDAVIT\nI solemnly affirm"
        ),
        2: "VERIFICATION\nVerified that the contents are true.\nDEPONENT",
    }

    repaired, _ = repair_compiled_split(
        {1: ["Annexure P-2"], 2: ["Annexure P-2"]},
        texts,
        page_count=2,
    )

    assert repaired == {1: ["Annexure P-2"], 2: ["Annexure P-2"]}


def test_sci_captioned_affidavit_between_annexures_stays_in_annexure() -> None:
    """SCI captions inside old-case records are not proof of the main affidavit."""
    texts = {
        1: "ANNEXURE P-1\nOld case record",
        2: (
            "IN THE SUPREME COURT OF INDIA\nAFFIDAVIT\n"
            "I, the deponent, solemnly affirm the enclosed record"
        ),
        3: "VERIFICATION\nContents of this affidavit are true.\nDEPONENT",
        4: "ANNEXURE P-2\nOrder dated 01.01.2024",
    }

    repaired, _ = repair_compiled_split(
        {
            1: ["Annexure P-1"],
            2: ["Affidavit"],
            3: ["Affidavit"],
            4: ["Annexure P-2"],
        },
        texts,
        page_count=4,
    )

    assert repaired[2] == ["Annexure P-1"]
    assert repaired[3] == ["Annexure P-1"]
    assert repaired[4] == ["Annexure P-2"]


def test_unique_forward_p5_stamp_is_not_swallowed_by_p3() -> None:
    from extraction_review.split_repair import (
        _restore_unique_forward_annexure_stamps,
    )

    texts = {
        1: "ANNEXURE P-3\nReply under sections 152 and 151 CPC\n60",
        2: "Reply continuation\n61",
        3: "Reply continuation\n62",
        4: "Prayer\n63",
        5: "AFFIDAVIT IN SUPPORT OF REPLY\nTRUE COPY\n64",
        6: (
            "ANNEXURE P-5\nIN THE HON'BLE HIGH COURT OF HIMACHAL PRADESH\n"
            "CMPMO 464/2022\nPetition under Article 227\n79"
        ),
        7: "Respectfully sheweth\nBrief facts of the case\n80",
        8: "GROUNDS OF PETITION\n81",
        9: "Further grounds challenging the impugned appellate order in detail\n82",
        10: "PRAYER seeking that the impugned order be quashed and set aside\nTRUE COPY\n83",
    }
    incorrectly_reconciled = {page: ["Annexure P-3"] for page in range(1, 11)}

    repaired = _restore_unique_forward_annexure_stamps(
        incorrectly_reconciled,
        texts,
        10,
    )

    assert all(repaired[page] == ["Annexure P-3"] for page in range(1, 6))
    assert all(repaired[page] == ["Annexure P-5"] for page in range(6, 11))


def test_backward_local_stamp_stays_nested_in_outer_annexure() -> None:
    from extraction_review.split_repair import (
        _restore_unique_forward_annexure_stamps,
    )

    texts = {
        1: "ANNEXURE P-38\nHigh Court Writ Petition\n524",
        2: "ANNEXURE P-5\nInternal exhibit in that Writ Petition\n525",
    }

    repaired = _restore_unique_forward_annexure_stamps(
        {1: ["Annexure P-38"], 2: ["Annexure P-38"]},
        texts,
        2,
    )

    assert repaired == {1: ["Annexure P-38"], 2: ["Annexure P-38"]}


def test_swapped_index_rows_do_not_merge_unique_p2_and_p1_stamps() -> None:
    """Defect 013: explicit P-2 then P-1 starts survive reversed Index rows."""
    from extraction_review.split_repair import (
        _restore_unique_forward_annexure_stamps,
    )

    texts = {
        1: (
            "INDEX\nS.N. Particulars of documents Page No.\n"
            "10. ANNEXURE P-1 True copy of FIR No. 32/25 21-27\n"
            "11. ANNEXURE P-2 True copy of complaint dated 29.06.2025 28-33"
        ),
        2: "ANNEXURE P-2\nFIRST INFORMATION REPORT\nFIR No. 0032\n21",
        3: "FIR complainant and accused details\n22",
        4: "FIR continuation\n23",
        5: "FIR continuation\n24",
        6: "FIR continuation\n25",
        7: "FIR continuation\n26",
        8: "FIR despatch and attachment\n27",
        9: "ANNEXURE P-1\nComplaint dated 29-06-2025\n28",
        10: "Complaint continuation describing the alleged incident in detail\n29",
        11: "Complaint continuation describing threats and intimidation\n30",
        12: "Complaint continuation identifying witnesses and dates\n31",
        13: "Complaint continuation setting out the requested police action\n32",
        14: "Complaint signed with the complainant's full address and phone\n33",
    }
    incorrectly_reconciled = {
        1: ["Index"],
        **{page: ["Annexure P-1"] for page in range(2, 9)},
        **{page: ["Annexure P-2"] for page in range(9, 15)},
    }

    repaired = _restore_unique_forward_annexure_stamps(
        incorrectly_reconciled,
        texts,
        14,
    )

    assert all(repaired[page] == ["Annexure P-2"] for page in range(2, 9))
    assert all(repaired[page] == ["Annexure P-1"] for page in range(9, 15))


def test_sci_court_fee_index_after_annexures_is_filing_memo() -> None:
    """Defect 013: a late SCI INDEX with COPY/COURT FEE is Filing Memo."""
    texts = {
        1: "ANNEXURE P-6\nSUMMONS\nTRUE COPY\n61",
        2: (
            "IN THE SUPREME COURT OF INDIA\nCIVIL ORIGINAL JURISDICTION\n"
            "AN APPLICATION FOR GRANTING EX-PARTE STAY\n62"
        ),
        3: (
            "URGENT\nIN THE SUPREME COURT OF INDIA\n"
            "CIVIL APPELLATE JURISDICTION\nTRANSFER PETITION (CIVIL)\n"
            "INDEX\nS.NO. PARTICULARS COPY COURT FEE\n"
            "1. Transfer Petition Civil 520\n"
            "2. Annexure P-1 to P-6 NIL\n"
            "3. Application for Stay 100\n"
            "FILED ON:- 06.10.2025\n65"
        ),
        4: "IN THE SUPREME COURT OF INDIA\nVAKALATNAMA\n66",
    }
    page_parts = {
        1: ["Annexure P-6"],
        2: ["Application 1"],
        3: ["Annexure P-6"],
        4: ["Vakalatnama"],
    }

    repaired, _ = repair_compiled_split(page_parts, texts, page_count=4)

    assert repaired[1] == ["Annexure P-6"]
    assert repaired[2] == ["Application 1"]
    assert repaired[3] == ["Filing Memo"]
    assert repaired[4] == ["Vakalatnama"]


def test_markdown_plural_court_fee_filing_index_is_filing_memo() -> None:
    from extraction_review.split_repair import (
        _looks_like_filing_inventory_index,
        _outer_anchor_label,
    )

    text = (
        "603\nIN THE SUPREME COURT OF INDIA\n"
        "CIVIL APPELLATE JURISDICTION\n"
        "SPECIAL LEAVE PETITION (C) NO. OF 2024\n"
        "IN THE MATTER OF:\nA ...Petitioner\nVersus\nB ...Respondents\n"
        "INDEX\n"
        "| S.NO. | PARTICULARS | COPIES | COURT FEES |\n"
        "| 1. | Synopsis and List of dates | 1 | |\n"
        "| 2. | SLP with Affidavit | 1 | |\n"
        "| 3. | Annexures P-1 to P-39 | 1 | |\n"
        "| 6. | V/A | 1 | |\n"
        "ALL COPIES ARE CORRECT\nNEW DELHI\n"
        "FILED ON: 02.11.2024\nFILED BY\n"
        "ADVOCATE FOR THE PETITIONER"
    )

    assert _looks_like_filing_inventory_index(text)
    assert _outer_anchor_label(text) == "Filing Memo"


def test_bracketed_filing_inventory_ends_annexure_and_restores_party_memo() -> None:
    """A reproduced old petition must not absorb the following filing list."""
    from extraction_review.split_repair import _annexure_run_bounds, _outer_anchor_label

    texts = {
        1: "215\nANNEXURE P/12\nBEFORE THE HIGH COURT OF KERALA",
        **{
            page: f"{214 + page}\nWA 644/2024 Copy of WPC\nPetition body"
            for page in range(2, 19)
        },
        19: (
            "IN THE SUPREME COURT OF INDIA\n"
            "[INDEX OF FILING]\nS.NO. PARTICULARS COPIES COURT FEES\n"
            "1. OFFICE REPORT OF LIMITATION\n"
            "11. VAKALATNAMA WITH MEMO OF APPEARANCE\n233"
        ),
        20: (
            "IN THE HIGH COURT OF KERALA\nWA NO. 644 OF 2024\n"
            "MEMO OF PARTIES\n1. A ... PETITIONER\n2. B ... RESPONDENT\n236"
        ),
        21: "237\n5. C ... RESPONDENT\n6. D ... RESPONDENT",
    }
    incorrect = {
        **{page: ["Main Petition"] for page in range(1, 19)},
        19: ["Annexure P-10"],
        20: ["Annexure P-10"],
        21: ["Annexure P-10"],
    }

    assert _outer_anchor_label(texts[19]) == "Filing Memo"
    assert _annexure_run_bounds(texts, 21) == [(1, 18, "Annexure P-12")]
    repaired, _ = repair_compiled_split(incorrect, texts, page_count=21)

    assert all(repaired[page] == ["Annexure P-12"] for page in range(1, 19))
    assert repaired[19] == ["Filing Memo"]
    assert repaired[20] == ["Memo of Parties"]
    assert repaired[21] == ["Memo of Parties"]
    # An item listed in the filing inventory is not evidence its pages exist.
    assert not any("Vakalatnama" in names for names in repaired.values())


def test_slash_folio_listing_title_separates_from_office_report() -> None:
    from extraction_review.split_repair import _outer_anchor_label

    texts = {
        1: "IN THE SUPREME COURT OF INDIA\nOFFICE REPORT ON LIMITATION\nA",
        2: (
            "A/1\nPROFORMA FOR FIRST LISTING\nSection:\n"
            "The case pertains to the High Court order listed below."
        ),
        3: "A/2\n5. Not to be listed before: NA\n6. Similar pending matter: No",
    }
    incorrect = {
        1: ["Office Report on Limitation"],
        2: ["Office Report on Limitation"],
        3: ["Listing Proforma"],
    }

    assert _outer_anchor_label(texts[2]) == "Listing Proforma"
    repaired, _ = repair_compiled_split(incorrect, texts, page_count=3)
    assert repaired[1] == ["Office Report on Limitation"]
    assert repaired[2] == ["Listing Proforma"]


def test_matching_court_citation_extends_impugned_order_past_wrong_main_label() -> None:
    from extraction_review.split_repair import _restore_front_impugned_judgment

    texts = {
        1: "SYNOPSIS\nThe challenged order is set out below.",
        2: (
            "2026:KER:24461\nIN THE HIGH COURT OF KERALA AT ERNAKULAM\n"
            "WA NO. 644 OF 2024\nParties and coram\n1"
        ),
        3: "2026:KER:24461\nWA 644/24\nParties continued\n2",
        4: "2026:KER:24461\nWA 644/24\nJUDGMENT\nDecision text\n3",
        5: "2026:KER:24461\nWA 644/24\nJudgment continued\n4",
        6: (
            "IN THE SUPREME COURT OF INDIA\n"
            "SPECIAL LEAVE PETITION (CIVIL) NO. OF 2026\n"
            "POSITION OF THE PARTIES\n5"
        ),
    }
    incorrect = {
        1: ["Synopsis"],
        2: ["Impugned Order"],
        3: ["Main Petition"],
        4: ["Main Petition"],
        5: ["Main Petition"],
        6: ["Main Petition"],
    }

    repaired = _restore_front_impugned_judgment(incorrect, texts, 6)
    assert all(repaired[page] == ["Impugned Order"] for page in range(2, 6))
    assert repaired[6] == ["Main Petition"]


def test_stamped_annexure_run_stops_at_new_supreme_court_petition() -> None:
    from extraction_review.split_repair import _annexure_run_bounds

    texts = {
        1: "ANNEXURE P/1\nBEFORE THE HIGH COURT OF KERALA",
        2: "Lower court record continues with its findings and order.",
        3: (
            "IN THE SUPREME COURT OF INDIA\n"
            "SPECIAL LEAVE PETITION (CIVIL) NO. OF 2026\n"
            "POSITION OF THE PARTIES\nPetitioner versus Respondent"
        ),
        4: "The petitioner respectfully states the following facts.",
    }

    assert _annexure_run_bounds(texts, 4) == [(1, 2, "Annexure P-1")]


def test_curly_quoted_annexure_stamps_are_detected_at_top_and_footer() -> None:
    from extraction_review.document_parts import annexure_label_from_text

    assert annexure_label_from_text("Annexure “P-1”\n17") == "Annexure P-1"
    assert (
        annexure_label_from_text(
            "BEFORE THE HON'BLE HIGH COURT OF CHHATTISGARH\n"
            "Cr. A. No. 1520/2025\nCRIMINAL APPEAL\n"
            "Annexure “P-4”\n91"
        )
        == "Annexure P-4"
    )


def test_defect_007_restores_order_sheet_listing_and_annexure_boundaries() -> None:
    texts = {
        1: (
            "INDEX\nPARTICULARS OF DOCUMENT\n"
            "11. ANNEXURE “P-1” FIR 17-33\n"
            "14. ANNEXURE “P-4” Criminal Appeal 91-95\n"
            "15. ANNEXURE “P-5” Suspension of sentence application 96-98"
        ),
        2: (
            "A1\nSection: IV-B\nLISTED PERFORMA\nCentral Act: B.N.S.S.\n"
            "Impugned Interim Order: 01.09.2025\nNature of Matter: Criminal\n"
            "Main Category Classification: 14"
        ),
        3: "Criminal Matter: Yes\nF.I.R. No. 24/2025\nSpecial Category: N.A.",
        4: "B\nSYNOPSIS\nThe petitioner challenges the bail rejection.",
        5: (
            "G\nLIST OF DATES AND EVENTS\n"
            "FIR is annexed as ANNEXURE P-1 (Page 17-33).\n"
            "Criminal Appeal is ANNEXURE P-4 (Page 91-95).\n"
            "Bail application is ANNEXURE P-5 (Page 96-98)."
        ),
        6: (
            "1\nHIGH COURT OF CHHATTISGARH AT BILASPUR\n"
            "CRA No. 1520 of 2025\nOrder Sheet\n"
            "01/09/2025 Heard on I.A. No. 01/2025 for suspension of sentence.\n1"
        ),
        7: "2\nThe State opposes the bail application. The parties were heard.\n2",
        8: "3\nI.A. No. 01/2025 stands dismissed.\nSd/- Judge\n3",
        9: (
            "4\nIN THE SUPREME COURT OF INDIA\nCRIMINAL APPELLATE JURISDICTION\n"
            "SPECIAL LEA VE PETITION (CRIMINAL) NO. OF 2025\n"
            "(Arising out of I.A. No. 1 of 2025)\nPOSITION OF PARTIES\n"
            "The humble Petition of the Petitioner above named"
        ),
        10: "MOST RESPECTFULLY SHOWETH\nQuestions of law and grounds\n5",
        11: "Annexure “P-1”\n17",
        12: "True translated copy of FIR No. 24/2025\n18",
        13: (
            "BEFORE THE HON'BLE HIGH COURT OF CHHATTISGARH AT BILASPUR\n"
            "Cr. A. No. 1520/2025\nCRIMINAL APPEAL\n"
            "Annexure “P-4”\n91"
        ),
        14: "GROUNDS OF CRIMINAL APPEAL\n92",
        15: "Annexure “P-5”\n96",
        16: (
            "BEFORE THE HON'BLE HIGH COURT OF CHHATTISGARH AT BILASPUR\n"
            "APPLICATION FOR SUSPENSION OF SENTENCE & GRANT OF BAIL\n97"
        ),
        17: "PRAYER\nCOUNSEL FOR THE APPELLANT\n98",
        18: (
            "IN THE SUPREME COURT OF INDIA\nI.A. OF 2025\n"
            "APPLICATION SEEKING EXEMPTION FROM FILING CERTIFIED COPY\n99"
        ),
    }
    bad = {
        1: ["Index"],
        3: ["Listing Proforma"],
        4: ["Synopsis"],
        5: ["List of Dates & Events"],
        6: ["List of Dates & Events"],
        7: ["List of Dates & Events"],
        8: ["List of Dates & Events"],
        9: ["Main Petition"],
        10: ["Main Petition"],
        13: ["Application 1"],
        14: ["Application 1"],
        15: ["Application 2"],
        16: ["Application 2"],
        17: ["Application 2"],
        18: ["Application 3"],
    }

    repaired, _ = repair_compiled_split(bad, texts, page_count=18)

    assert all(repaired[page] == ["Listing Proforma"] for page in (2, 3))
    assert all(repaired[page] == ["Impugned Order"] for page in (6, 7, 8))
    assert all(repaired[page] == ["Main Petition"] for page in (9, 10))
    assert all(repaired[page] == ["Annexure P-1"] for page in (11, 12))
    assert all(repaired[page] == ["Annexure P-4"] for page in (13, 14))
    assert all(repaired[page] == ["Annexure P-5"] for page in (15, 16, 17))
    assert repaired[18] == ["Application 1"]


def test_index_folio_owns_any_listed_document() -> None:
    """A printed folio inside an Index range keeps that listed document."""
    from extraction_review.split_repair import assign_pages_from_index_folios

    page_parts = {
        1: ["Cover Page"],
        2: ["Index"],
        3: ["Main Petition"],
        4: ["Index"],
        5: ["Record of Proceedings"],
    }
    page_text = {
        1: "IN THE SUPREME COURT OF INDIA\nPAPER BOOK",
        2: (
            "INDEX\nS. No. Particulars Page No.\n"
            "1. APPLICATION SEEKING CLARIFICATION 1-2\n"
            "2. Annexure-A1 Copy of the order 3-4\n"
        ),
        3: "MISCELLANEOUS APPLICATION\n1",
        4: "RECORD OF PROCEEDINGS\ncontinued list\n3",
        5: "The Court directed notice.\n4",
    }
    placed = assign_pages_from_index_folios(page_parts, page_text, b"", 5)
    assert placed[1] == ["Cover Page"]
    assert placed[2] == ["Index"]
    assert placed[3] == ["Application 1"]
    assert placed[4] == ["Annexure A-1"]
    assert placed[5] == ["Annexure A-1"]


def test_defect_007_listed_heading_is_a_direct_listing_anchor() -> None:
    """Accept both printed variants as the canonical Listing Proforma."""
    from extraction_review.split_repair import _looks_like_listing_proforma

    for heading in ("LISTED PERFORMA", "LISTED PROFORMA"):
        assert _looks_like_listing_proforma(f"A1\nSection: IV-B\n{heading}")


def test_defect_007_index_reconciliation_keeps_listed_performa_heading(
    monkeypatch,
) -> None:
    """A misread Index folio must not delete the directly headed first page."""
    from extraction_review import split_repair
    from extraction_review.split_audit import IndexPrintedRow

    monkeypatch.setattr(
        split_repair,
        "aligned_index_printed_rows",
        lambda _parts, _text: [
            IndexPrintedRow(
                mapped_part="Listing Proforma",
                particulars="Listing Proforma",
                kind="number",
                start=6,
                end=7,
            )
        ],
    )
    page_parts = {
        8: ["Listing Proforma"],
        9: ["Listing Proforma"],
    }
    page_text = {
        8: "A1\nSection: IV-B\nLISTED PERFORMA\nThe case pertains to",
        9: "6\nSimilar disposed matter\n7 Criminal Matter: Yes",
    }

    repaired = split_repair._apply_index_printed_pages(
        page_parts, page_text, page_count=9
    )

    assert repaired[8] == ["Listing Proforma"]
    assert repaired[9] == ["Listing Proforma"]


def test_defect_007_keeps_p5_signature_continuation_out_of_applications() -> None:
    """The real P-5 page 98 is continuation text, not a new SCI application."""
    texts = {
        1: (
            "INDEX\n15. ANNEXURE P-5: application for suspension of sentence "
            "and grant of bail 96-98\n"
            "16. I.A. Application for exemption from certified copy 99-101"
        ),
        2: (
            "A1\nSection: IV-B\nLISTED PERFORMA\n"
            "Central Act: Bharatiya Nagarik Suraksha Sanhita, 2023\n"
            "Impugned Interim Order: 01.09.2025\nHigh Court: Chhattisgarh"
        ),
        3: "6 (A) Similar disposed matter: No\n7 Criminal Matter: Yes\nA2",
        4: "Annexure “P-5”\n96",
        5: (
            "BEFORE THE HON'BLE HIGH COURT OF CHHATTISGARH AT BILASPUR\n"
            "APPLICATION FOR SUSPENSION OF SENTENCE & GRANT OF BAIL\n"
            "1. That he has filed the annexed appeal.\n2. That the appellant "
            "was convicted.\n97"
        ),
        6: (
            "3. That, the appellant has deposited the fine imposed upon him.\n"
            "4. That, during the course of trial, the appellant was granted bail.\n"
            "Sd/-\nCOUNSEL FOR THE APPELLANT\n98"
        ),
        7: (
            "IN THE SUPREME COURT OF INDIA\nI.A OF 2025\n"
            "APPLICATION SEEKING EXEMPTION FROM FILING CERTIFIED COPY\n99"
        ),
    }
    bad = {
        1: ["Index"],
        3: ["Listing Proforma"],
        4: ["Annexure P-5"],
        5: ["Annexure P-5"],
        6: ["Application 1"],
        7: ["Application 2"],
    }

    repaired, _ = repair_compiled_split(bad, texts, page_count=7)

    assert repaired[6] == ["Annexure P-5"]
    assert repaired[7] == ["Application 1"]


def test_defect_005_scanned_index_and_late_annexure_boundaries() -> None:
    from extraction_review.document_parts import annexure_label_from_text
    from extraction_review.split_repair import (
        _annexure_run_bounds,
        _looks_like_index_continuation,
    )

    index_continuation = (
        "18.\n(Annexure P- 7\nTrue translated copy\n54-56\n"
        "19.\nAnnexure P- 8\nTrue typed copy\n57-59\n"
        "20.\n[Annexure P- 9\nSale Certificate\n60-62\n"
        "21.\nAnnexure P- 10\nDebt Recovery Tribunal\n63-82"
    )
    assert _looks_like_index_continuation(index_continuation)
    assert annexure_label_from_text(index_continuation) is None

    assert (
        annexure_label_from_text("SALE CERTIFICATE\ne 2 .\nAuthorised Officer") is None
    )
    assert (
        annexure_label_from_text(
            "@\n— ANNEXURE ~ P-10\nDEBT RECOVERY TRIBUNAL - III, DELHI"
        )
        == "Annexure P-10"
    )

    texts = {
        69: "ANNEXURE - P-7\nSale Notice",
        70: "translated continuation",
        71: "newspaper original",
        72: "ANNEXURE P-8\nLetter dated 21.07.2015",
        73: "typed continuation",
        74: "original continuation",
        75: "ANNEXURE P-9\nSALE CERTIFICATE",
        76: "typed sale-certificate continuation",
        77: "SALE CERTIFICATE\ne 2 .\nAuthorised Officer",
        78: "— ANNEXURE ~ P-10\nDEBT RECOVERY TRIBUNAL - III, DELHI",
        98: "ANNEXURE - P-11\nDEBTS RECOVERY APPELLATE TRIBUNAL",
        120: (
            "IN THE SUPREME COURT OF INDIA\nI.A. NO. OF 2021\n"
            "APPLICATION FOR EXEMPTION FROM FILING CERTIFIED COPY"
        ),
    }
    for page in range(69, 123):
        texts.setdefault(
            page,
            "This is a substantive continuation page of the enclosed judicial record.",
        )

    assert _annexure_run_bounds(texts, 122) == [
        (69, 71, "Annexure P-7"),
        (72, 74, "Annexure P-8"),
        (75, 77, "Annexure P-9"),
        (78, 97, "Annexure P-10"),
        (98, 119, "Annexure P-11"),
    ]


def test_volume_two_cover_and_master_index_end_prior_annexure() -> None:
    from extraction_review.split_repair import (
        _annexure_run_bounds,
        _restore_master_volume_sections,
    )

    texts = {
        1: "ANNEXURE P-17\nReply dated 24.11.2022\n299",
        2: "Reply continuation\n300",
        3: (
            "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION\n"
            "PAPER BOOK\nVOLUME - II\n(PAGES 302 TO 602)"
        ),
        4: (
            "INDEX\nVOLUME-II\nS.No. Particulars of Documents Page No.\n"
            "29. ANNEXURE P-18 Order 302-315\n"
            "30. ANNEXURE P-19 Notice 316-319"
        ),
        5: (
            "34.\nANNEXURE P-23 Order\n345-346\n"
            "35.\nANNEXURE P-24 Commercial Suit\n347-372"
        ),
        6: "ANNEXURE P-18\nAdditional Collector order\n302",
    }

    assert _annexure_run_bounds(texts, 6)[0] == (1, 2, "Annexure P-17")
    restored = _restore_master_volume_sections(
        {page: ["Annexure P-17"] for page in range(1, 6)},
        texts,
        6,
    )
    assert restored[3] == ["Cover Page"]
    assert restored[4] == ["Index"]
    assert restored[5] == ["Index"]


def test_master_index_restores_long_lod_judgment_affidavit_and_late_annexures():
    index = (
        "INDEX\nS.No. Particulars Page No.\n"
        "9.\tSynopsis & List of Dates\tB-EE\n"
        "10.\tCopy of the impugned final Judgment dated 15.10.2024\t1-2\n"
        "11.\tSpecial Leave Petition alongwith Affidavit\t36-39\n"
        "49.\tANNEXURE P-38 Writ Petition\t524-525\n"
        "50.\tANNEXURE P-39 Affidavit in Reply\t526-527"
    )
    texts = {
        1: index,
        2: "SYNOPSIS\nNarrative\nB",
        3: "LIST OF DATES\n05.08.2016 Event\nJ",
        4: "02.11.2024 Hence the SLP\nEE",
        5: "IN THE HIGH COURT OF BOMBAY AT GOA\nJUDGMENT\n1",
        6: "CERTIFIED COPY\n2",
        7: (
            "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION\n"
            "POSITION OF PARTIES\nMOST RESPECTFULLY SHOWETH\n36"
        ),
        8: (
            "IN THE SUPREME COURT OF INDIA\nCERTIFICATE\n"
            "Certified that the petition is confined to the pleadings.\n37"
        ),
        9: "38",
        10: "39",
        11: "ANNEXURE P-38\nHigh Court Writ Petition\n524",
        12: "ANNEXURE-P5\nInternal exhibit in that Writ Petition\n525",
        13: "ANNEXURE P-39\nAffidavit in Reply\n526",
        14: "ANNEXURE-P1\nInternal exhibit in that Affidavit\n527",
    }
    bad = {1: ["Index"]}
    bad.update({page: ["Annexure P-16"] for page in range(2, 5)})
    bad.update({page: ["Annexure P-39"] for page in range(5, 11)})
    bad.update({11: ["Annexure P-38"], 12: ["Annexure P-5"]})
    bad.update({13: ["Annexure P-39"], 14: ["Annexure P-1"]})

    repaired, _ = repair_compiled_split(bad, texts, page_count=14)

    assert repaired[2] == ["Synopsis"]
    assert repaired[3] == ["List of Dates & Events"]
    assert repaired[4] == ["List of Dates & Events"]
    assert repaired[5] == ["Impugned Order"]
    assert repaired[6] == ["Impugned Order"]
    assert repaired[7] == ["Main Petition"]
    assert repaired[8] == ["AOR's Certificate"]
    assert repaired[9] == ["Affidavit"]
    assert repaired[10] == ["Affidavit"]
    assert repaired[11] == ["Annexure P-38"]
    assert repaired[12] == ["Annexure P-38"]
    assert repaired[13] == ["Annexure P-39"]
    assert repaired[14] == ["Annexure P-39"]


def test_application_gap_stops_before_lower_court_judgment() -> None:
    from extraction_review.split_repair import _fill_application_gaps

    texts = {
        14: "IN THE SUPREME COURT OF INDIA\nAPPLICATION FOR EXEMPTION",
        15: "That the application is bona fide.",
        16: "PRAYER\nFILED BY\nADVOCATE FOR THE PETITIONERS",
        17: (
            "IN THE HIGH COURT OF DELHI AT NEW DELHI\n"
            "Date of Decision: 28.01.2021\nW.P.(C) 8749/2020\nORDER"
        ),
        18: "Continuation of the High Court judgment",
    }
    repaired = _fill_application_gaps({14: ["Application 1"]}, texts, page_count=18)

    assert repaired[15] == ["Application 1"]
    assert repaired[16] == ["Application 1"]
    assert 17 not in repaired
    assert 18 not in repaired


def test_defect_006_restores_outer_index_ranges_and_back_matter() -> None:
    """Index folios override model drift without relabelling annexed affidavits."""
    texts = {
        1: "INDEX\nS.No. Particulars of Documents Page No.\n1. Cover Page A",
        2: (
            "2.\tSynopsis and List of Dates\tB-K\n"
            "3.\tCopy of impugned judgment\t1-2\n"
            "4.\tSpecial Leave Petition with affidavit\t3-6"
        ),
        3: ("5.\tANNEXURE P-2\t7-8\n6.\tFiling Memo\t9\n7.\tVakalatnama\t10"),
        4: "SYNOPSIS\nThe material dates and events follow.\nB",
        5: "IN THE HIGH COURT OF HIMACHAL PRADESH\nJUDGMENT\n1",
        6: "Continuation of the judgment without a readable folio",
        7: (
            "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION\n"
            "MOST RESPECTFULLY SHOWETH\n3"
        ),
        8: "Continuation of the petition\n4",
        9: (
            "IN THE SUPREME COURT OF INDIA\nCERTIFICATE\n"
            "Certified that the petition is confined to the pleadings.\n"
            "It is stated that an affidavit is filed in support.\n5"
        ),
        10: "AFFIDAVIT\nI am the petitioner.\n6",
        11: "ANNEXURE P-2\nOrder annexed to the petition\n7",
        12: "AFFIDAVIT OF THE RESPONDENT in the annexed record\n8",
        13: "FILING MEMO\n9",
        14: "VAKALATNAMA\nMEMO OF APPEARANCE\n10",
    }
    bad = {
        1: ["Index"],
        3: ["Index"],
        4: ["Synopsis"],
        5: ["Synopsis"],
        6: ["Synopsis"],
        7: ["Main Petition"],
        8: ["Main Petition"],
        9: ["Affidavit"],
        10: ["Affidavit"],
        11: ["Annexure P-2"],
        12: ["Affidavit"],
        13: ["Filing Memo"],
    }

    repaired, _ = repair_compiled_split(bad, texts, page_count=14)

    assert repaired[2] == ["Index"]
    assert repaired[4] == ["Synopsis", "List of Dates & Events"]
    assert repaired[5] == ["Impugned Order"]
    assert repaired[6] == ["Impugned Order"]
    assert repaired[9] == ["AOR's Certificate"]
    assert repaired[10] == ["Affidavit"]
    assert repaired[11] == ["Annexure P-2"]
    assert repaired[12] == ["Annexure P-2"]
    assert repaired[14] == ["Vakalatnama", "Memo of Appearance"]


def test_application_continuation_is_not_a_second_application() -> None:
    """Defect 010: one I.A. is not split before its continuation/signature."""
    texts = {
        1: (
            "IN THE SUPREME COURT OF INDIA\nCIVIL ORIGINAL JURISDICTION\n"
            "I. A. NO. OF 2024\nIN WRIT PETITION (CIVIL) NO. OF 2024\n"
            "APPLICATION FOR GRANT OF AD-INTERIM EX-PARTE RELIEF\n"
            "MOST RESPECTFULLY SHOWETH:\n73"
        ),
        2: (
            "That the future of lakhs of students is at stake.\n"
            "The petitioner has a good prima facie case on merits.\n74"
        ),
        3: (
            "FILED BY:\n(ASLAM AHMED JAMAL)\n"
            "ADVOCATE FOR THE PETITIONER\nFiled on: 09.06.2024\n75"
        ),
        4: (
            "IN THE SUPREME COURT OF INDIA\nI. A. NO. OF 2024\n"
            "WRIT PETITION (CIVIL) NO. OF 2024\nAFFIDAVIT\n"
            "contents of the accompanying Interlocutory Application are true\n76"
        ),
        5: "VERIFICATION\nVerified at New Delhi on 9 June 2024.\nDEPONENT\n77",
        6: (
            "IN THE SUPREME COURT OF INDIA\nFILING INDEX\n"
            "1. Application for seeking Interim Relief\n78"
        ),
        7: "IN THE SUPREME COURT OF INDIA\nVAKALATNAMA\n79",
    }
    parts = {
        1: ["Application 1"],
        2: ["Application 2"],
        3: ["Application 2"],
        4: ["Affidavit"],
        5: ["Affidavit"],
        6: ["Filing Memo"],
        7: ["Vakalatnama"],
    }

    repaired, _ = repair_compiled_split(parts, texts, page_count=7)

    assert all(repaired[page] == ["Application 1"] for page in range(1, 4))
    assert all(repaired[page] == ["Affidavit"] for page in range(4, 6))
    assert repaired[6] == ["Filing Memo"]
    assert repaired[7] == ["Vakalatnama"]


def test_adjacent_applications_with_distinct_headings_remain_separate() -> None:
    from extraction_review.split_repair import _merge_spurious_application_splits

    texts = {
        8: "IN THE SUPREME COURT OF INDIA\nAPPLICATION FOR EXEMPTION\n70",
        9: "PRAYER in the exemption application\n71",
        10: "IN THE SUPREME COURT OF INDIA\nAPPLICATION FOR CONDONATION\n72",
        11: "PRAYER in the condonation application\n73",
    }
    parts = {
        8: ["Application 1"],
        9: ["Application 1"],
        10: ["Application 2"],
        11: ["Application 2"],
    }

    repaired = _merge_spurious_application_splits(parts, texts)

    assert repaired == parts


def test_generic_applications_continuation_merges_into_numbered_application() -> None:
    from extraction_review.split_repair import _merge_spurious_application_splits

    texts = {
        73: (
            "IN THE SUPREME COURT OF INDIA\n"
            "I. A. NO. OF 2024\n"
            "APPLICATION FOR GRANT OF AD-INTERIM EX-PARTE RELIEF\n"
            "MOST RESPECTFULLY SHOWETH:\n1. That the petitioner has preferred..."
        ),
        74: (
            "3. That Respondent No.1 conducted the NEET(UG)...\n"
            "8. This application is being made bonafide..."
        ),
        75: (
            "FILED BY:\n(ASLAM AHMED JAMAL)\n"
            "ADVOCATE FOR THE PETITIONER\nFiled on: 09.06.2024"
        ),
    }
    parts = {
        73: ["Application 1"],
        74: ["Applications"],
        75: ["Applications"],
    }

    repaired = _merge_spurious_application_splits(parts, texts)

    assert repaired == {
        73: ["Application 1"],
        74: ["Application 1"],
        75: ["Application 1"],
    }


def test_applications_follow_index_order_when_pdf_order_is_reversed() -> None:
    from extraction_review.split_repair import _renumber_outer_applications

    parts = {
        5: ["Index"],
        14: ["Application 1"],
        15: ["Application 1"],
        120: ["Application 2"],
        121: ["Application 2"],
    }
    texts = {
        5: (
            "23. I.A. No. Application for exemption from filing certified copy\n"
            "24. I.A. No. Application for exemption from filing official translation"
        ),
        14: "APPLICATION FOR EXEMPTION FROM FILING OFFICIAL TRANSLATION",
        15: "Prayer in the official translation application",
        120: "APPLICATION FOR EXEMPTION FROM FILING CERTIFIED COPY",
        121: "Prayer in the certified-copy application",
    }

    repaired = _renumber_outer_applications(parts, texts)

    assert repaired[14] == ["Application 2"]
    assert repaired[15] == ["Application 2"]
    assert repaired[120] == ["Application 1"]
    assert repaired[121] == ["Application 1"]


def test_criminal_appeal_position_of_parties_opens_main_petition() -> None:
    from extraction_review.split_repair import _outer_anchor_label

    text = (
        "IN THE HON'BLE SUPREME COURT OF INDIA\n"
        "CRIMINAL APPELLATE JURISDICTION\n"
        "CRIMINAL APPEAL NO. OF 2023\n"
        "POSITION OF PARTIES\n"
        "Sathish  Accused No. 1  Appellant\nVERSUS\nState  Respondent"
    )

    assert _outer_anchor_label(text) == "Main Petition"


def test_criminal_appeal_party_schedule_wins_over_application_reference() -> None:
    from extraction_review.split_repair import _outer_anchor_label

    text = (
        "IN THE HON'BLE SUPREME COURT OF INDIA\n"
        "CRIMINAL APPELLATE JURISDICTION\n"
        "CRIMINAL APPEAL NO. OF 2023\n"
        "Arising out of Criminal Miscellaneous Application No. 12\n"
        "POSITION OF PARTIES\n"
        "Sathish  Accused No. 1  Appellant\nVERSUS\nState  Respondent"
    )

    assert _outer_anchor_label(text) == "Main Petition"


def test_compact_scanned_criminal_appeal_heading_opens_main_petition() -> None:
    from extraction_review.split_repair import _outer_anchor_label

    text = (
        "IN THE HON’BLE SUPREME COURT OF INDIA\n"
        "CRIMINALAPPELLATE JURISDICTION\n"
        "CRIMINALAPPEALNO. OF 2023\n"
        "POSITIONOF PARTIES\n"
        "Sathish AccusedNo.1 Appellant\nVERSUS\nState Respondent"
    )

    assert _outer_anchor_label(text) == "Main Petition"


def test_custody_certificate_is_a_standalone_outer_document() -> None:
    from extraction_review.split_repair import _outer_anchor_label

    text = (
        "OFFICE OF THE SENIOR SUPERINTENDENT, CENTRAL JAIL\n"
        "As on 21.02.2023\nCUSTODY CERTIFICATE\n"
        "Name of Convict/Accused and Father"
    )

    assert _outer_anchor_label(text) == "Custody Certificate"


def test_mixed_index_ocr_keeps_all_plain_annexure_rows() -> None:
    from extraction_review.split_audit import collect_index_annexure_entries

    text = (
        "11. ANNEXURE P/1\nA copy of the order dated 27.05.2006\n"
        "12. ANNEXURE P/2\nA copy of the policy dated 1.8.18\n"
        "13. ANNEXURE P/3\nA copy of the order dated 5.7.21\n"
        "12.\tANNEXURE P/2 A copy of the policy dated 1.8.18.\t55-63\n"
    )

    entries = collect_index_annexure_entries({1: ["Index"]}, {1: text})

    assert [label for label, _particulars in entries] == [
        "Annexure P-1",
        "Annexure P-2",
        "Annexure P-3",
    ]


def test_index_row_continues_across_appended_geometry_rows() -> None:
    from extraction_review.split_audit import collect_index_annexure_entries

    text = (
        "13. ANNEXURE P/3\nA copy of the order dated\n"
        "12.\tANNEXURE P/2 policy\t55-43\n"
        "5.7.21 passed by this Hon'ble Court.\n"
        "14. ANNEXURE P/4\nA copy of the compliance chart.\n"
    )

    entries = collect_index_annexure_entries({1: ["Index"]}, {1: text})

    assert entries[0][0] == "Annexure P-3"
    assert "5.7.21" in entries[0][1]


def test_descending_ocr_page_range_is_rejected() -> None:
    from extraction_review.split_audit import index_rows_with_printed_pages

    rows = index_rows_with_printed_pages(
        "12.\tANNEXURE P/2 A copy of the policy\t55-43"
    )

    assert rows == []


def test_descending_plain_index_range_keeps_row_without_coordinates() -> None:
    from extraction_review.split_audit import parse_index_rows

    rows = parse_index_rows("12. ANNEXURE P/2 A copy of the policy 55-43")

    assert len(rows) == 1
    assert rows[0].mapped_part == "Annexure P-2"
    assert (rows[0].start_page, rows[0].end_page) == (0, 0)


def test_short_filing_inventory_index_is_not_the_master_index() -> None:
    from extraction_review.split_repair import _outer_anchor_label

    text = (
        "INDEX\nS.No. Particulars Page No.\n"
        "1. Copy of the Impugned Order\n"
        "2. SLP with Affidavit\n"
        "3. Annexures P1 - P18\n"
        "4. IA for exemption from certified copy\n"
        "5. Memo of parties\n"
        "6. Vakalatnama\n"
    )

    assert _outer_anchor_label(text) == "Filing Memo"


def test_explicit_synopsis_and_memo_titles_win_over_caption_references() -> None:
    from extraction_review.split_repair import _outer_anchor_label

    synopsis = (
        "SYNOPSIS\nThe petition challenges an order passed by the "
        "High Court of Judicature at Bombay."
    )
    memo = (
        "IN THE SUPREME COURT OF INDIA\nCIVIL APPELLATE JURISDICTION\n"
        "SPECIAL LEAVE PETITION (CRIMINAL) NO. OF 2024\n"
        "MEMO OF PARTIES\nIN THE MATTER OF:\nA ... PETITIONER\nVERSUS\n"
        "B ... RESPONDENT"
    )

    assert _outer_anchor_label(synopsis) == "Synopsis"
    assert _outer_anchor_label(memo) == "Memo of Parties"


def test_index_does_not_invent_an_omitted_annexure_from_neighbour_offsets() -> None:
    from extraction_review.split_repair import _apply_indexed_annexure_ranges

    parts = {1: ["Index"], 84: ["Annexure P-1"], 101: ["Annexure P-3"]}
    texts = {
        1: (
            "1.\tANNEXURE P-1 Credit letter\t48-63\n"
            "2.\tANNEXURE P-2 FIR copy\t64-75\n"
            "3.\tANNEXURE P-3 NOC\t76-77"
        ),
        84: "ANNEXURE P-1\nCredit letter\n48",
        85: "Credit letter continuation\n49",
        99: "Credit letter continuation\n63",
        101: "ANNEXURE P-3\nNOC\n76",
        102: "NOC continuation\n77",
    }
    for page in range(1, 103):
        texts.setdefault(page, "")

    repaired = _apply_indexed_annexure_ranges(parts, texts, 102)

    assert all("Annexure P-2" not in repaired.get(page, []) for page in range(1, 103))
    assert repaired[84] == ["Annexure P-1"]
    assert repaired[101] == ["Annexure P-3"]


def test_bracketed_index_offset_recovers_unreadable_annexure_stamps() -> None:
    from extraction_review.split_repair import _apply_indexed_annexure_ranges

    texts = {
        1: (
            "INDEX OF PAPERS\nParticulars of Documents Page No.\n"
            "11.\tAppendix\t43-44\n"
            "12.\tAnnexure A-1 FIR\t45-50\n"
            "26.\tAnnexure A-15 Deposition\t115-117\n"
            "27.\tAnnexure A-16 Deposition\t118-120\n"
            "31.\tAnnexure A-20 Deposition\t142-144\n"
            "Annexure A-21:\nTrue translated copy of Judgment\n145-200\n"
            "33.\tAnnexure A-22 Appeal\t201-210\n"
            "34.\tApplication for exemption\t211-213\n"
        ),
        51: "APPENDIX\nSections of the Penal Code",
        # Handwriting OCR misreads A/16 as A/10 beside folio 118. The indexed
        # range and dominant +8 paper-book offset must win.
        126: "ANNEXURE A/10\nDeposition of P.W.15\n118",
        147: "Deposition continuation\n139",
        219: "IN THE SUPREME COURT OF INDIA\nI.A. NO. OF 2023\n"
        "APPLICATION FOR EXEMPTION FROM CERTIFIED COPY",
    }
    parts = {
        1: ["Index"],
        51: ["Appendix"],
        123: ["Annexure A-15"],
        126: ["Annexure A-15"],
        153: ["Annexure A-15"],
        176: ["Annexure P-68"],
        209: ["Annexure P-68"],
        219: ["Application 1"],
    }

    repaired = _apply_indexed_annexure_ranges(parts, texts, 228)

    assert repaired[123] == ["Annexure A-15"]
    assert repaired[126] == ["Annexure A-16"]
    assert repaired[153] == ["Annexure A-21"]
    assert repaired[176] == ["Annexure A-21"]
    assert repaired[209] == ["Annexure A-22"]
    assert repaired[218] == ["Annexure A-22"]
    assert repaired[219] == ["Application 1"]

    import pymupdf

    from extraction_review.bundle_slicer import slice_bundle_pdf
    from extraction_review.split_upload import type_catalog
    from extraction_review.structure_split import PageUnit, structure_aware_split

    with pymupdf.open() as source:
        for _ in range(228):
            source.new_page()
        pdf_bytes = source.tobytes()
    result = structure_aware_split(
        pdf_bytes,
        page_units=[
            PageUnit(pdf_page=page, text=texts.get(page, "")) for page in range(1, 229)
        ],
        llama_page_parts=parts,
    )
    assert result.page_parts[126] == ["Annexure A-16"]
    assert result.page_parts[176] == ["Annexure A-21"]
    assert result.page_parts[209] == ["Annexure A-22"]
    outputs = {
        item.slot_id: item
        for item in slice_bundle_pdf(
            pdf_bytes, type_catalog("CRIMINAL_APPEAL"), result.page_parts
        )
    }
    assert outputs["annexure_a15"].pages == (123, 124, 125)
    assert outputs["annexure_a16"].pages == (126, 127, 128)
    assert outputs["annexure_a21"].pages == tuple(range(153, 209))
    assert outputs["annexure_a22"].pages == tuple(range(209, 219))

    # An Index and two outer headings alone do not prove that every annexure
    # was physically included. Without the internal folio, preserve the
    # uncertain original assignments for review.
    no_folio = {page: text for page, text in texts.items() if page not in {126, 147}}
    uncertain = _apply_indexed_annexure_ranges(parts, no_folio, 228)
    assert uncertain[126] == ["Annexure A-15"]
    assert uncertain[176] == ["Annexure P-68"]


def test_index_content_restores_distinct_judgment_annexure_and_application() -> None:
    from extraction_review.split_repair import (
        _apply_strong_index_content_spans,
        _restore_early_record_of_proceedings,
    )

    texts = {
        1: "INDEX OF RECORD OF PROCEEDINGS\nDate of Record of Proceedings Pages",
        2: "ITEM NO.42 COURT NO.1\nSUPREME COURT OF INDIA\nRECORD OF PROCEEDINGS",
        3: "Applications for substitution are allowed. Cause title be amended.",
        4: (
            "INDEX\nS.No. Particulars Page No.\n"
            "10.\tAgainst the impugned judgment and final Order dated "
            "01.05.2025 in RFA No. 665 of 2014\t1-2\n"
            "11.\tSpecial Leave Petition with affidavit\t3-4\n"
            "12.\tAnnexure P-1: copy of order dated 04.03.2014 in Land "
            "Acquisition Case No 1209 of 2010\t5-6\n"
            "13.\tApplication for condonation of delay in Refiling "
            "the petition\t7-9"
        ),
        5: (
            "IN THE HIGH COURT OF PUNJAB AND HARYANA AT CHANDIGARH\n"
            "RFA-665-2018\nDate of Decision: 01.05.2025\n"
            "CORAM: HON'BLE MR. JUSTICE A\nORDER"
        ),
        6: (
            "RFA No.8145 of 2014 and connected cases\nEx.P3\nEx.P4\nJudgment continued"
        ),
        7: (
            "IN THE SUPREME COURT OF INDIA\nCIVIL APPELLATE JURISDICTION\n"
            "SPECIAL LEAVE PETITION (Civil) NO. OF 2025\n"
            "WITH PRAYER FOR INTERIM RELIEF\n"
            "BEFORE HIGH COURT BEFORE SUPREME COURT\n"
            "1. Vinod, s/o Kawara\nRespondent No. Petitioner\nVersus\n"
            "1. State of Haryana\nPetitioner No. Respondent No."
        ),
        8: "PRAYER in the special leave petition",
        9: "AFFIDAVIT\nDEPONENT",
        10: "Certificate supporting the petition",
        11: (
            "IN THE COURT OF ADDITIONAL DISTRICT JUDGE, ROHTAK\n"
            "Land Acquisition Case No. 1209/2010\n"
            "Date of Order: 04.03.2014\nJUDGMENT"
        ),
        12: "The district-court judgment continues and concludes. True copy.",
        13: (
            "IN THE SUPREME COURT OF INDIA\nCIVIL APPELLATE JURISDICTION\n"
            "APPLICATION FOR CONDONATION OF DELAY IN REFILING SLP\n"
            "MOST RESPECTFULLY SHOWETH"
        ),
        14: "3. That the delay was not deliberate.\nPRAYER\nCondone the delay.",
        15: "AFFIDAVIT\nI verify the accompanying application.\nDEPONENT",
    }
    labels = {
        1: ["Record of Proceedings"],
        2: ["Record of Proceedings"],
        3: ["Impugned Order"],
        4: ["Index"],
        5: ["Impugned Order"],
        6: ["Annexure P-4"],
        7: ["Main Petition"],
        8: ["Main Petition"],
        9: ["Affidavit"],
        10: ["AOR's Certificate"],
        11: ["Impugned Order"],
        12: ["Main Petition"],
        13: ["Application 5"],
        14: ["Application 6"],
        15: ["Application 6"],
    }

    repaired = _apply_strong_index_content_spans(labels, texts, 15)
    repaired = _restore_early_record_of_proceedings(repaired, texts, 15)

    assert repaired[3] == ["Record of Proceedings"]
    assert repaired[5] == repaired[6] == ["Impugned Order"]
    assert repaired[11] == repaired[12] == ["Annexure P-1"]
    assert repaired[13] == repaired[14] == repaired[15] == ["Application 5"]


def test_index_content_does_not_guess_wrong_case_or_merge_new_application() -> None:
    from extraction_review.split_repair import _apply_strong_index_content_spans

    index = (
        "INDEX\nS.No. Particulars Page No.\n"
        "1.\tSpecial Leave Petition with affidavit\t1-2\n"
        "2.\tAnnexure P-1: order dated 04.03.2014 in "
        "Land Acquisition Case No 1209 of 2010\t3-4\n"
        "3.\tApplication for condonation of delay in refiling\t5-6"
    )
    main = (
        "IN THE SUPREME COURT OF INDIA\nCIVIL APPELLATE JURISDICTION\n"
        "SPECIAL LEAVE PETITION (Civil) NO. OF 2025\n"
        "WITH PRAYER FOR INTERIM RELIEF\n"
        "1. Petitioner, s/o Father\nRespondent No. Petitioner\nVersus\n"
        "1. Respondent\nPetitioner No. Respondent No."
    )
    texts = {
        1: index,
        2: main,
        3: "Grounds in the petition",
        4: (
            "IN THE COURT OF ADDITIONAL DISTRICT JUDGE\n"
            "Land Acquisition Case No. 9999/2010\n"
            "Date of Order: 04.03.2014\nJUDGMENT"
        ),
        5: "Judgment continuation",
        6: (
            "IN THE SUPREME COURT OF INDIA\n"
            "APPLICATION FOR CONDONATION OF DELAY IN REFILING"
        ),
        7: "IN THE SUPREME COURT OF INDIA\nAPPLICATION FOR EXEMPTION",
    }
    labels = {
        1: ["Index"],
        2: ["Main Petition"],
        3: ["Main Petition"],
        4: ["Impugned Order"],
        5: ["Impugned Order"],
        6: ["Application 1"],
        7: ["Application 2"],
    }

    repaired = _apply_strong_index_content_spans(labels, texts, 7)

    assert repaired[4] == repaired[5] == ["Impugned Order"]
    assert repaired[7] == ["Application 2"]


def test_defect_002_narrative_lod_pages_are_not_listing_proforma() -> None:
    repeated = (
        "It is respectfully submitted that the Petitioner and Respondent Nos. 3 "
        "and 4 acted upon the settlement. The Hon'ble High Court passed the "
        "impugned order, and the present Special Leave Petition challenges that "
        "decision. "
    )
    texts = {
        1: "LIST OF DATES, EVENTS AND FACTS OF THE CASE\n" + repeated * 4,
        2: repeated * 6,
        3: repeated * 6,
        4: repeated * 6,
        5: "01.01.2024\nThe parties entered into a settlement.",
    }
    labels = {
        1: ["List of Dates & Events"],
        2: ["Listing Proforma"],
        3: ["Listing Proforma"],
        4: ["Listing Proforma"],
        5: ["List of Dates & Events"],
    }

    repaired, _duplicates = repair_compiled_split(labels, texts, page_count=5)

    assert all(repaired[page] == ["List of Dates & Events"] for page in range(1, 6))


def test_defect_002_bank_message_p08_is_not_an_annexure_stamp() -> None:
    from extraction_review.document_parts import annexure_label_from_text

    bank_page = (
        "TRANSACTION REFERENCE\nMESSAGE TYPE\nP08\nBENEFICIARY NAME\n"
        "REMITTER NAME\nCREDIT STATUS\nCREDIT CONFIRMED\n156"
    )

    assert annexure_label_from_text(bank_page) is None
    assert annexure_label_from_text("P-8\nTRUE COPY OF ORDER\n156") == "Annexure P-8"


def test_defect_002_stable_folios_bridge_annexure_p9_to_p10() -> None:
    from extraction_review.split_repair import (
        _restore_model_bracketed_annexure_continuations,
    )

    labels = {
        177: ["Annexure P-9"],
        178: ["Undefined"],
        179: ["Undefined"],
        180: ["Undefined"],
        181: ["Annexure P-8"],
        182: ["Annexure P-10"],
    }
    model = {
        177: ["Annexure P-9"],
        178: ["Undefined"],
        179: ["Undefined"],
        180: ["Undefined"],
        181: ["Undefined"],
        182: ["Annexure P-10"],
    }
    texts = {
        177: "RTGS TRANSACTION\nCREDIT CONFIRMED\n152",
        178: "TRANSACTION REFERENCE\nBENEFICIARY\n153",
        179: "RTGS PAYMENT\nCREDIT STATUS\n154",
        180: "TRANSACTION REFERENCE\nCREDIT CONFIRMED\n155",
        181: "MESSAGE TYPE\nP08\nBENEFICIARY\nCREDIT STATUS\n156",
        182: "ANNEXURE P-10\nORDER OF THE COURT\n157",
    }

    repaired = _restore_model_bracketed_annexure_continuations(
        labels, model, texts, 182
    )

    assert all(repaired[page] == ["Annexure P-9"] for page in range(177, 182))
    assert repaired[182] == ["Annexure P-10"]


def test_defect_002_pipe_folios_override_internal_page_one_of_one() -> None:
    from extraction_review.split_repair import (
        _restore_model_bracketed_annexure_continuations,
    )

    labels = {
        177: ["Annexure P-9"],
        178: ["Annexures"],
        179: ["Annexures"],
        180: ["Annexures"],
        181: ["Annexures"],
        182: ["Annexure P-10"],
    }
    texts = {
        177: "ANNEXURE-P-9\nRTGS Message Type Details | 152",
        178: "RTGS Message Type Details Page 1 of 1 | 153 Transaction Details",
        179: "RTGS Message Type Details | Page 1 of 1 | 154 Transaction Details",
        180: "RTGS Message Type Details | Page 1 of 1 | 155 Transaction Details",
        181: "RTGS Message Type Details | Page 1 of 1 | 156 Transaction Details",
        182: "ANNEXURE-P-10\nORDER OF THE COURT\n157",
    }

    repaired = _restore_model_bracketed_annexure_continuations(
        labels, labels, texts, 182
    )

    assert all(repaired[page] == ["Annexure P-9"] for page in range(177, 182))
    assert repaired[182] == ["Annexure P-10"]


def test_bracketed_annexure_bridge_stops_at_conflicting_explicit_stamp() -> None:
    from extraction_review.split_repair import (
        _restore_model_bracketed_annexure_continuations,
    )

    labels = {
        177: ["Annexure P-9"],
        178: ["Undefined"],
        179: ["Annexure P-8"],
        180: ["Undefined"],
        181: ["Undefined"],
        182: ["Annexure P-10"],
    }
    model = {
        177: ["Annexure P-9"],
        178: ["Undefined"],
        179: ["Undefined"],
        180: ["Undefined"],
        181: ["Undefined"],
        182: ["Annexure P-10"],
    }
    texts = {
        177: "ANNEXURE P-9\nRTGS MESSAGE\n152",
        178: "TRANSACTION DETAILS\n153",
        179: "ANNEXURE P-8\nTRUE COPY OF ORDER\n154",
        180: "TRANSACTION DETAILS\n155",
        181: "TRANSACTION DETAILS\n156",
        182: "ANNEXURE P-10\nORDER OF THE COURT\n157",
    }

    repaired = _restore_model_bracketed_annexure_continuations(
        labels, model, texts, 182
    )

    assert repaired == labels
