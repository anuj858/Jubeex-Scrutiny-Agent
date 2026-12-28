from __future__ import annotations

from extraction_review.split_repair import (
    _looks_like_index_continuation,
    _looks_like_judgment_continuation,
    _outer_anchor_label,
)
from extraction_review.structure_split import PageUnit, structure_aware_split

JUDGMENT_CONTINUATIONS = (
    (
        "2\n( 2024:HHC:5160 )\n"
        "3. Brief facts giving rise to the case are that an eviction petition "
        "had been filed by the respondents.\n"
        "4. The rent petition was allowed vide judgment dated 30.10.2020.\n"
        "5. The petitioners preferred an appeal before the Appellate Authority.\n"
        "6. The respondents moved an application under Sections 151 and 152.\n"
    ),
    (
        "4\n( 2024:HHC:5160 )\n"
        "9. Aggrieved by the impugned order, the present petition was preferred.\n"
        "10. The application for correction of memo of parties was challenged.\n"
        "11. The respondents contend that the impugned order is legal and the "
        "application was maintainable.\n"
    ),
    (
        "10\n( 2024:HHC:5160 )\n"
        "21. The appeal was pending when the application was filed.\n"
        "22. There is no error in remanding the application for decision.\n"
        "23. Since the application was remanded, no order prejudiced Ajay Rawat.\n"
        "24. Article 227 of the Constitution of India reads as under.\n"
    ),
)


def test_neutral_citation_judgment_pages_are_not_index_continuations() -> None:
    for text in JUDGMENT_CONTINUATIONS:
        assert _looks_like_judgment_continuation(text)
        assert not _looks_like_index_continuation(text)
        assert _outer_anchor_label(text) is None


def test_page_local_index_false_positive_cannot_break_protected_judgment() -> None:
    opening = (
        "1\n( 2024:HHC:5160 )\n"
        "IN THE HIGH COURT OF HIMACHAL PRADESH, SHIMLA\n"
        "CMPMO No.464 of 2022\nDate of Decision: 12.07.2024\n"
        "Bipin Chander Negi, Judge (oral)\n"
    )
    texts = (opening, *JUDGMENT_CONTINUATIONS)
    result = structure_aware_split(
        b"",
        page_units=[
            PageUnit(pdf_page=page, text=text)
            for page, text in enumerate(texts, start=1)
        ],
        llama_page_parts={
            page: ["Impugned Order"] for page in range(1, len(texts) + 1)
        },
        authoritative_boundary_pages=(1,),
        authoritative_segments=(
            {
                "start_page": 1,
                "end_page": len(texts),
                "category": "Impugned Order",
                "protected": True,
            },
        ),
    )

    assert result.page_parts == {
        page: ["Impugned Order"] for page in range(1, len(texts) + 1)
    }


def test_explicit_index_opening_can_still_correct_a_protected_wrong_owner() -> None:
    petition = (
        "IN THE SUPREME COURT OF INDIA\n"
        "SPECIAL LEAVE PETITION (CIVIL) NO. OF 2026\n"
        "POSITION OF PARTIES\nPetitioner versus Respondent\n"
    )
    index = (
        "INDEX\nS. NO. PARTICULARS OF DOCUMENTS PAGE NO.\n"
        "1. Synopsis and List of Dates 1-10\n"
        "2. Special Leave Petition with Affidavit 11-30\n"
    )
    result = structure_aware_split(
        b"",
        page_units=[
            PageUnit(pdf_page=1, text=petition),
            PageUnit(pdf_page=2, text=index, layout_fingerprint=("table",)),
        ],
        llama_page_parts={1: ["Main Petition"], 2: ["Main Petition"]},
        authoritative_boundary_pages=(1,),
        authoritative_segments=(
            {
                "start_page": 1,
                "end_page": 2,
                "category": "Main Petition",
                "protected": True,
            },
        ),
    )

    assert result.page_parts[1] == ["Main Petition"]
    assert result.page_parts[2] == ["Index"]
