import json

import httpx
import pytest

from extraction_review.clairic_extract import (
    clairic_filing_state,
    clairic_group_state,
    clairic_question_groups,
    clairic_questions,
    clairic_request_payload,
    extract_markdown_pack_with_clairic,
    record_from_clairic_answers,
)
from extraction_review.config import FrontExtractRecord
from extraction_review.extract_record import finalize_front_extract

PACK = """
## [Compiled filing] (p. 1)

## ANNEXURE D

### PROPOSED ADVOCATE'S CHECK LIST

| 1 | Special Leave Petition (Crl.) has been filed in Form No.28. | N/A |

## [Compiled filing] (p. 3)

IN THE SUPREME COURT OF INDIA

CIVIL ORIGINAL JURISDICTION

WRIT PETITION (CIVIL) NO. OF 2024

IN THE MATTER OF:

Kajal Singh and Anr ...Petitioners

Versus

State of Haryana & Ors. ..Respondents

ADVOCATE FOR THE PETITIONER : ASLAM AHMED JAMAL

## [Compiled filing] (p. 10)

SYNOPSIS
The High Court of Punjab & Haryana, vide judgment dated 13.02.2025 in
Civil Writ Petition (CWP) No. 1528 of 2021, issued directions.

## [Compiled filing] (p. 40)

ANNEXURE P-1
IN THE HIGH COURT OF PUNJAB AND HARYANA
""".strip()


def test_clairic_state_drops_checklist_and_annexure() -> None:
    state = clairic_filing_state(PACK)
    assert "WRIT PETITION (CIVIL)" in state
    assert "Kajal Singh" in state
    assert "CWP) No. 1528 of 2021" in state
    assert "Special Leave Petition (Crl.) has been filed" not in state
    assert "ANNEXURE P-1" not in state


def test_clairic_group_states_keep_only_needed_pages() -> None:
    cover = clairic_group_state(PACK, "cover")
    parties = clairic_group_state(PACK, "parties")
    order = clairic_group_state(PACK, "order")
    assert "WRIT PETITION (CIVIL)" in cover
    assert "Kajal Singh" in parties
    assert "13.02.2025" in order
    assert "CWP) No. 1528 of 2021" in order
    assert "ANNEXURE P-1" not in cover + parties + order


def test_clairic_parties_keep_a_late_cover_and_vakalatnama() -> None:
    pack = """
## [Compiled filing] (p. 3)

IN THE SUPREME COURT OF INDIA
SPECIAL LEAVE PETITION (CIVIL) NO. OF 2024
IN THE MATTER OF:
Kajal Singh ...Petitioner
Versus
State of Haryana ...Respondent

## [Compiled filing] (p. 20)

IN THE HIGH COURT OF PUNJAB AND HARYANA
Kajal Singh vs State of Haryana
The petition stands allowed.

## [Compiled filing] (p. 26)

IN THE SUPREME COURT OF INDIA
SPECIAL LEAVE PETITION (CIVIL) NO. OF 2024
IN THE MATTER OF:
Kajal Singh ...Petitioner
Versus
State of Haryana ...Respondent

## [Compiled filing] (p. 40)

ANNEXURE P-1
Bank statement

## [Compiled filing] (p. 55)

VAKALATNAMA
I, Kajal Singh, appoint Aslam Ahmed Jamal.
MEMO OF APPEARANCE
AOR Code: 3381
+91 9891471551
""".strip()
    parties = clairic_group_state(pack, "parties")
    assert "Kajal Singh" in parties
    assert "AOR Code: 3381" in parties
    assert "The petition stands allowed" not in parties
    assert "ANNEXURE P-1" not in parties


def test_clairic_state_keeps_drawn_on_listing_and_memo_pages() -> None:
    pack = """
## [Compiled filing] (p. 3)

IN THE SUPREME COURT OF INDIA
SPECIAL LEAVE PETITION (CIVIL) NO. OF 2024
IN THE MATTER OF:
Kajal Singh ...Petitioner
Versus
State of Haryana ...Respondent

## [Compiled filing] (p. 8)

PROFORMA FOR FIRST LISTING
Impugned Order dated: 13.02.2025
Names of Judges: Hon'ble Mr. Justice Asha Rao

## [Compiled filing] (p. 12)

SYNOPSIS
The petition challenges the order dated 01.01.2024.

## [Compiled filing] (p. 18)

IN THE HIGH COURT OF PUNJAB AND HARYANA
CWP No. 1528 of 2021
Dated the 13th of February, 2025

## [Compiled filing] (p. 22)

IN THE SUPREME COURT OF INDIA
IN THE MATTER OF:
| POSITION OF PARTIES | IN THIS COURT |
| Kajal Singh | Petitioner |
| State of Haryana | Respondent No. 1 |

## [Compiled filing] (p. 23)

| 2. | Meera Shah | Respondent No. 2 | Contesting Respondent No. 2 |

## [Compiled filing] (p. 30)

MAIN PRAYER
Drawn on: 04.03.2025
Filed on: 10.03.2025
""".strip()
    cover = clairic_group_state(pack, "cover")
    parties = clairic_group_state(pack, "parties")
    order = clairic_group_state(pack, "order")
    assert "Drawn on: 04.03.2025" in cover
    assert "Meera Shah" in parties
    assert "13.02.2025" in order
    assert "Dated the 13th of February, 2025" in order


def test_clairic_request_uses_decisions_questions() -> None:
    payload = clairic_request_payload(
        "IN THE SUPREME COURT OF INDIA",
        questions=clairic_question_groups()["cover"],
    )
    assert payload["model"] == "cloudflare/clairic"
    assert payload["state"] == "IN THE SUPREME COURT OF INDIA"
    questions = payload["questions"]
    assert questions["petition_type"]["type"] == "extract_text"
    assert questions["petition_date"]["type"] == "extract_text"
    assert "checklist" in questions["petition_type"]["instructions"].lower()
    party_questions = clairic_question_groups()["parties"]
    assert "in this court" in party_questions["petitioners"]["instructions"].lower()
    assert "vakalatnama" in party_questions["mobile"]["instructions"].lower()
    order_date = clairic_question_groups()["order"]["order_date"]["instructions"].lower()
    assert "challenged" in order_date
    assert "certified-copy stamp" in order_date
    assert "drawn on" in clairic_question_groups()["cover"]["petition_date"]["instructions"].lower()
    assert "chat/completions" not in json.dumps(payload)
    assert clairic_questions()["order_date"]["type"] == "extract_text"


def test_clairic_answers_map_printed_dates_and_party_names() -> None:
    record, confidence = record_from_clairic_answers(
        {
            "court": {"value": "Supreme Court of India", "confidence": 0.99},
            "petition_type": {"value": "WRIT PETITION (CIVIL)", "confidence": 0.98},
            "petition_date": {"value": "23.06.2026", "confidence": 0.97},
            "caption_text": {
                "value": "Kajal Singh and Anr Versus State of Haryana & Ors.",
                "confidence": 0.96,
            },
            "petitioners": {"value": ["Kajal Singh", "Daljeet Kaur"]},
            "respondents": {"value": ["State of Haryana"]},
            "advocate_name": {"value": "ASLAM AHMED JAMAL", "confidence": 0.95},
            "registration_number": {"value": "3381"},
            "case_number": {"value": "CWP No. 1528 of 2021"},
            "order_date": {"value": "13.02.2025"},
            "Forum": {"value": "High Court of Punjab & Haryana"},
        },
        markdown=PACK,
        state=PACK,
    )
    assert record["petition_type"] == "WRIT PETITION (CIVIL)"
    assert record["petition_date"] == "23.06.2026"
    assert [party["name"] for party in record["petitioners"]] == [
        "Kajal Singh",
        "Daljeet Kaur",
    ]
    assert record["advocates_on_record"][0]["registration_number"] == "3381"
    assert record["impugned_orders"][0]["order_date"] == "13.02.2025"
    assert confidence["court"] == 0.99
    FrontExtractRecord.model_validate(record)


def test_clairic_uses_high_confidence_guess_when_value_is_null() -> None:
    record, _confidence = record_from_clairic_answers(
        {
            "court": {
                "value": None,
                "guess": "Supreme Court of India",
                "confidence": 0.91,
            },
            "petition_type": {"value": "WRIT PETITION (CIVIL)"},
        },
        markdown=PACK,
        state=PACK,
    )
    assert record["court"] == "Supreme Court of India"


def test_weak_bench_is_replaced_from_impugned_order() -> None:
    done = finalize_front_extract(
        {
            "impugned_orders": [
                {
                    "case_number": "C.A. No. 3638 of 2007",
                    "bench": "Hon'ble Chief Justice and His Companion Justices of",
                }
            ]
        },
        page_markdown={
            17: (
                "CIVIL APPEAL NO. 3638 OF 2007\n"
                    "ORDER\n"
                    "....................................J.\n"
                    "[ HEMANT GUPTA ]\n"
                    "[ V. RAMASUBRAMANIAN ]\n"
            )
        },
    )
    assert done["impugned_orders"][0]["bench"] == "HEMANT GUPTA & V. RAMASUBRAMANIAN"


def test_review_forum_is_this_court() -> None:
    done = finalize_front_extract(
        {"impugned_orders": [{"case_number": "C.A. No. 3638 of 2007", "Forum": "High Court"}]},
        page_markdown={
            1: (
                "IN THE SUPREME COURT OF INDIA\n"
                "REVIEW PETITION (CIVIL) NO. 572 OF 2022\n"
                "[Against the final impugned order dated 09.03.2022 "
                "passed by this Hon'ble Court in C.A. No. 3638 of 2007]\n"
            )
        },
    )
    assert done["impugned_orders"][0]["Forum"] == "Supreme Court of India"


def test_empty_court_is_filled_from_parsed_heading() -> None:
    done = finalize_front_extract(
        {"court": "IN THE SUPREME COURT OF INDIA", "petition_type": "WRIT PETITION (CIVIL)"},
        page_markdown={
            3: (
                "IN THE SUPREME COURT OF INDIA\n"
                "WRIT PETITION (CIVIL) NO. OF 2024\n"
            )
        },
    )
    assert done["court"] == "Supreme Court of India"


def test_printed_cover_repairs_impugned_order_and_aor() -> None:
    done = finalize_front_extract(
        {
            "court": "IN THE SUPREME COURT OF INDIA",
            "advocates_on_record": [{"name": "ASLAM AHMED", "registration_number": "1"}],
            "impugned_orders": [
                {
                    "case_number": "SPECIAL LEAVE PETITION (CIVIL) NO. OF 2026",
                    "order_date": "15.05.2026",
                    "Forum": "Supreme Court of India",
                }
            ],
        },
        page_markdown={
            4: (
                "IN THE SUPREME COURT OF INDIA\n"
                "SPECIAL LEAVE PETITION (CIVIL) NO. OF 2026\n"
                "(Arising out of the Impugned Order dated 10.04.2026 passed by the "
                "Hon'ble High Court of Punjab and Haryana at Chandigarh in the "
                "Civil Revision Application(s) No. 2766-2026 (O&M))\n"
                "ADVOCATE ON RECORD FOR THE PETITIONER\n"
                "ASLAM AHMED JAMAL\n"
                "Computer Code 3381\n"
            )
        },
    )
    order = done["impugned_orders"][0]
    assert done["court"] == "Supreme Court of India"
    assert order["order_date"] == "10.04.2026"
    assert "2766-2026" in order["case_number"]
    assert "High Court of Punjab and Haryana" in order["Forum"]
    assert done["advocates_on_record"][0]["registration_number"] == "3381"


def test_short_civil_marker_and_later_drawn_date() -> None:
    done = finalize_front_extract(
        {
            "petition_type": "SPECIAL LEAVE PETITION",
            "petition_date": "23.10.2026",
            "respondents": [
                {
                    "name": "Sheshmal Bhatia, 201, Padmanabh 2nd Floor, Goregaon (E), Mumbai-400 063"
                }
            ],
            "advocates_on_record": [{"name": "ANURAG SOAN ADVOCATE"}],
        },
        page_markdown={
            1: (
                "IN THE SUPREME COURT OF INDIA\n"
                "SPECIAL LEAVE PETITION (C) NO. OF 2024\n"
            ),
            2: "DRAWN ON: 23.10.2026\nFILED ON: 02.11.2024\n",
        },
    )
    assert done["petition_type"] == "SPECIAL LEAVE PETITION (CIVIL)"
    assert done["petition_date"] == "02.11.2024"
    assert done["respondents"][0]["name"] == "Sheshmal Bhatia"
    assert done["advocates_on_record"][0]["name"] == "ANURAG SOAN"


def test_dismissing_line_keeps_the_full_bail_case_number() -> None:
    done = finalize_front_extract(
        {"impugned_orders": [{"case_number": "3793/2026", "order_date": "07.05.2026"}]},
        page_markdown={
            3: (
                "IN THE SUPREME COURT OF INDIA\n"
                "(Arising out of the Impugned Judgment and Final order dated "
                "07.05.2026 passed by the Hon'ble High Court of judicature for "
                "Rajasthan, Jaipur Bench dismissing the SB Criminal Miscellaneous "
                "Bail Application no. 3793/2026)\n"
            )
        },
    )
    case_number = done["impugned_orders"][0]["case_number"]
    assert "3793/2026" in case_number
    assert "Bail Application" in case_number


def test_checklist_line_does_not_override_writ_heading() -> None:
    done = finalize_front_extract(
        {"petition_type": "SPECIAL LEAVE PETITION (CRIMINAL)"},
        page_markdown={
            1: (
                "ANNEXURE D\n"
                "PROPOSED ADVOCATE'S CHECK LIST\n"
                "1 Special Leave Petition (Crl.) has been filed in Form No.28. N/A\n"
            ),
            3: (
                "IN THE SUPREME COURT OF INDIA\n"
                "CIVIL ORIGINAL JURISDICTION\n"
                "WRIT PETITION (CIVIL) NO. OF 2024\n"
            ),
        },
    )
    assert done["petition_type"] == "WRIT PETITION (CIVIL)"


def test_review_petition_heading_is_kept() -> None:
    done = finalize_front_extract(
        {"petition_type": "WRIT PETITION (CIVIL)"},
        page_markdown={
            3: (
                "IN THE SUPREME COURT OF INDIA\n"
                "CIVIL ORIGINAL JURISDICTION\n"
                "REVIEW PETITION (CIVIL) NO. 572 OF 2022\n"
            )
        },
    )
    assert done["petition_type"] == "REVIEW PETITION (CIVIL)"


@pytest.mark.asyncio
async def test_clairic_extract_posts_split_decisions_and_maps_answers(monkeypatch) -> None:
    captured: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        questions = body.get("questions") or {}
        answers = {}
        if "court" in questions:
            answers = {
                "court": {"value": "Supreme Court of India", "confidence": 0.99},
                "petition_type": {"value": "WRIT PETITION (CIVIL)", "confidence": 0.98},
                "petition_date": {"value": "23.06.2026"},
                "caption_text": {"value": "Kajal Singh Versus State of Haryana"},
            }
        elif "petitioners" in questions:
            answers = {
                "petitioners": {"value": ["Kajal Singh"]},
                "respondents": {"value": ["State of Haryana"]},
                "advocate_name": {"value": "ASLAM AHMED JAMAL"},
            }
        else:
            answers = {
                "case_number": {"value": "CWP No. 1528 of 2021"},
                "order_date": {"value": "13.02.2025"},
                "Forum": {"value": "High Court of Punjab & Haryana"},
            }
        return httpx.Response(
            200,
            json={
                "id": "gen-clairic",
                "model": "cloudflare/clairic",
                "answers": answers,
                "truncated": False,
                "usage": {
                    "input_tokens": 400,
                    "output_tokens": 20,
                    "cost": 0.00004,
                    "passes": 4,
                    "state_tokens": 200,
                },
            },
        )

    async def _async_none(*_args, **_kwargs):
        return None

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(
        "extraction_review.clairic_extract.acquire_openrouter_slot",
        _async_none,
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await extract_markdown_pack_with_clairic(
            markdown=PACK,
            response_model=FrontExtractRecord,
            client=client,
        )

    assert len(captured) == 3
    assert all(body["model"] == "cloudflare/clairic" for body in captured)
    assert result.data["court"] == "Supreme Court of India"
    assert result.data["petition_type"] == "WRIT PETITION (CIVIL)"
    assert result.data["impugned_orders"][0]["order_date"] == "13.02.2025"
    assert result.usage["attempts"] == 3
    assert result.usage["prompt_tokens"] == 1200
