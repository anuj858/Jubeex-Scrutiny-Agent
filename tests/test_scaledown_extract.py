import json

import httpx
import pytest

from extraction_review.config import FrontExtractRecord, LegalExtractRecord
from extraction_review.scaledown_extract import (
    complete_filing_record,
    entities_from_schema,
    extract_markdown_pack,
    filing_text,
    markdown_page_chunks,
    prepare_scaledown_schema,
    record_from_scaledown_payload,
    record_is_complete,
    scaledown_schema_for_pass,
    special_categories_from_payload,
    special_category_names,
    special_category_schema,
)

PACK = """
## [Cover Page] (p. 1)

IN THE SUPREME COURT OF INDIA

## [Main Petition] (p. 6)

1. Meera Krishnan
Resident of Mumbai
VERSUS
1. Union of India
""".strip()


def _schema_text(node: object) -> str:
    return json.dumps(node)


def test_prepare_scaledown_schema_inlines_refs_and_drops_pipeline_fields() -> None:
    prepared = prepare_scaledown_schema(LegalExtractRecord.model_json_schema())
    dumped = _schema_text(prepared)

    assert "$ref" not in dumped
    assert "$defs" not in dumped
    assert prepared["type"] == "object"
    petitioners = prepared["properties"]["petitioners"]
    assert petitioners["type"] == "array"
    assert petitioners["items"]["type"] == "object"
    party_fields = petitioners["items"]["properties"]
    assert "name" in party_fields
    assert "confidence" not in party_fields
    assert "source_pages" not in party_fields
    assert "source_part" not in party_fields
    entities = entities_from_schema(prepared)
    assert entities["court"]["description"]
    assert entities["petitioners"]["type"] == "array"


def test_structured_result_maps_onto_the_filing_record() -> None:
    data, confidence, provenance = record_from_scaledown_payload(
        {
            "entities": [
                {
                    "type": "court",
                    "text": "Supreme Court of India",
                    "confidence": 0.91,
                    "start": 0,
                    "end": 10,
                }
            ],
            "structured_result": {
                "court": "Supreme Court of India",
                "petition_type": "Special Leave Petition (Civil)",
                "cause_title": {
                    "main_petitioner": "Meera Krishnan",
                    "main_respondent": "Union of India",
                },
                "petitioners": [
                    {"name": "Meera Krishnan", "address": "Resident of Mumbai"}
                ],
                "respondents": ["Union of India"],
                "relief_sort": ["It is therefore most respectfully prayed"],
            },
        },
        markdown=PACK,
        response_model=LegalExtractRecord,
    )

    assert data["court"] == "Supreme Court of India"
    assert data["respondents"][0]["name"] == "Union of India"
    assert data["respondents"][0]["source_pages"] == [6]
    assert data["respondents"][0]["source_part"] == "Main Petition"
    assert data["petitioners"][0]["source_pages"] == [6]
    assert confidence["court"] == 0.91
    assert provenance["court"][0]["physical_page"] == 1
    assert data["relief_sort"] == "It is therefore most respectfully prayed"


def test_listing_labels_fall_back_to_the_cause_title() -> None:
    filled = complete_filing_record(
        {
            "court": "IN THE SUPREME COURT OF INDIA",
            "cause_title": {
                "raw_text": (
                    "VINOD KUMAR MITTAL ...PETITIONER -VERSUS- "
                    "STATE NCT OF DELHI AND ANR. ...RESPONDENTS"
                ),
                "main_petitioner": "The Hon’ble High Court issued notice to",
            },
            "petitioners": [
                {"name": "The Hon’ble High Court issued notice to"},
                {"name": "Diary No"},
                {"name": "Date of Lodgement of"},
            ],
            "respondents": [
                {"name": "STATE NCT OF DELHI"},
                {"name": "SYNOPSIS & LIST OF DATES"},
                {"name": "IMPUGNED JUDGMENT"},
                {"name": "APPENDIX"},
            ],
        }
    )

    assert [row["name"] for row in filled["petitioners"]] == ["VINOD KUMAR MITTAL"]
    assert [row["name"] for row in filled["respondents"]] == ["STATE NCT OF DELHI"]
    assert filled["cause_title"]["main_petitioner"] == "VINOD KUMAR MITTAL"
    assert (
        filled["cause_title"]["formatted_title"]
        == "VINOD KUMAR MITTAL VS STATE NCT OF DELHI and Anr."
    )


def test_numbered_parties_stay_when_the_caption_is_shorter() -> None:
    filled = complete_filing_record(
        {
            "cause_title": {
                "raw_text": (
                    "Suraj Singh and Ors. ...APPELLANTS VERSUS "
                    "Deputy Director of Consolidation, Faizabad and Ors. ...RESPONDENTS"
                )
            },
            "petitioners": [{"name": "Mr. Suraj Singh"}, {"name": "Mr. Akshay Singh"}],
            "respondents": [
                {"name": "Deputy Director of Consolidation, Faizabad"},
                {"name": "Mr. Bhagwan Singh"},
            ],
        }
    )

    assert [row["name"] for row in filled["petitioners"]] == [
        "Mr. Suraj Singh",
        "Mr. Akshay Singh",
    ]
    assert filled["cause_title"]["formatted_title"] == (
        "Mr. Suraj Singh and Anr. VS Deputy Director of Consolidation, Faizabad and Anr."
    )


def test_single_party_object_becomes_a_list() -> None:
    data, _confidence, _provenance = record_from_scaledown_payload(
        {
            "structured_result": {
                "court": "Supreme Court of India",
                "petitioners": {"name": "Meera Krishnan"},
                "respondents": {"1": {"name": "Union of India"}},
            }
        },
        markdown=PACK,
        response_model=LegalExtractRecord,
    )

    assert data["petitioners"][0]["name"] == "Meera Krishnan"
    assert data["respondents"][0]["name"] == "Union of India"


@pytest.mark.asyncio
async def test_extract_sends_markdown_only(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}
    bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        parsed = json.loads(request.content)
        bodies.append(parsed)
        captured["body"] = parsed
        content = {
            "entities": [],
            "structured_result": {
                **_complete_result(),
                "subject_category": "PIL",
                "procedural_category": "None",
            },
            "ocr_text": None,
        }
        return httpx.Response(
            200,
            json={
                "id": "gen-test",
                "model": "scaledown/extract",
                "choices": [{"message": {"content": json.dumps(content)}}],
                "usage": {
                    "prompt_tokens": 1200,
                    "completion_tokens": 0,
                    "total_tokens": 1200,
                    "cost": 0.000048,
                },
            },
        )

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("SCALEDOWN_EXTRACT_MODEL", "scaledown/extract")
    monkeypatch.setattr(
        "extraction_review.scaledown_extract.acquire_openrouter_slot",
        _async_none,
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await extract_markdown_pack(
            markdown=PACK,
            schema=FrontExtractRecord.model_json_schema(),
            system_prompt="Copy printed text only.",
            response_model=FrontExtractRecord,
            client=client,
        )

    body = captured["body"]
    assert isinstance(body, dict)
    assert body["model"] == "scaledown/extract"
    assert body["messages"][1]["content"] == PACK
    assert "document" not in body
    assert "document_mime_type" not in body
    dumped = json.dumps(body)
    assert "data:image" not in dumped
    assert "application/pdf" not in dumped
    assert result.data["court"] == "Supreme Court of India"
    assert result.data["petitioners"][0]["source_pages"] == [6]
    assert result.usage["prompt_tokens"] == 1200
    assert result.usage["cost_usd"] == 0.000048
    assert result.data["special_category"] == "PIL"
    assert result.usage["request_mode"] == "schema"
    assert result.usage["attempts"] == 1
    assert result.data["relief_sort"] is None
    assert len(bodies) == 1
    assert bodies[0]["messages"][1]["content"] == PACK
    properties = body["response_format"]["json_schema"]["schema"]["properties"]
    assert "court" in properties
    assert "PIL" in properties["subject_category"]["enum"]
    assert "oneOf" not in properties["subject_category"]
    assert "provider" not in body


@pytest.mark.asyncio
async def test_extract_drops_a_copied_description_without_another_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        body = json.loads(request.content)
        assert body["messages"][1]["content"].startswith("## [Cover Page]")
        assert "Extraction rules" not in body["messages"][1]["content"]
        schema = body["response_format"]["json_schema"]["schema"]["properties"]
        if "court" in schema:
            return _ok(
                {
                    "court": "Copy the court heading printed in the petition, such as Supreme Court of India.",
                    "petitioners": [{"name": None}],
                }
            )
        return _ok({"subject_category": "None", "procedural_category": "None"})

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(
        "extraction_review.scaledown_extract.acquire_openrouter_slot",
        _async_none,
    )
    rules = "Extraction rules\nCopy printed text only. If it is not printed, write N/A.\n\n"
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await extract_markdown_pack(
            markdown=rules + PACK,
            schema=LegalExtractRecord.model_json_schema(),
            system_prompt="long llama prompt",
            response_model=LegalExtractRecord,
            client=client,
        )

    assert calls["n"] == 1
    assert result.usage["attempts"] == 1
    assert result.data["court"] is None
    assert result.data["relief_sort"] is None


@pytest.mark.asyncio
async def test_extract_makes_one_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return _ok({"court": None, "petitioners": [{"name": None}]})

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(
        "extraction_review.scaledown_extract.acquire_openrouter_slot",
        _async_none,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await extract_markdown_pack(
            markdown=PACK,
            schema={"type": "object", "properties": {}},
            system_prompt="",
            response_model=LegalExtractRecord,
            client=client,
        )

    assert result.usage["attempts"] == 1
    assert result.usage["complete"] is False
    assert calls["n"] == 1
    assert result.data["petitioners"] == []


def test_a_long_filing_is_sent_in_hundred_page_parts() -> None:
    pages = "\n\n".join(f"## [Compiled filing] (p. {page})\n\nPage {page}" for page in range(1, 101))
    assert len(markdown_page_chunks(pages)) == 1
    longer = pages + "\n\n## [Compiled filing] (p. 101)\n\nPage 101"
    parts = markdown_page_chunks(longer)
    assert len(parts) == 2
    assert "p. 1)" in parts[0]
    assert "p. 100)" in parts[0]
    assert "p. 101)" in parts[1]
    assert "p. 1)" not in parts[1]


@pytest.mark.asyncio
async def test_a_long_filing_is_one_request(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent.append(body["messages"][1]["content"])
        schema = body["response_format"]["json_schema"]["schema"]["properties"]
        assert "court" in schema
        assert "caption_text" in schema
        assert "subject_category" in schema
        assert "oneOf" not in schema["subject_category"]
        assert body["context_chars"] == 0
        return _ok(
            {
                "court": "Supreme Court of India",
                "petitioners": [{"name": "Meera Krishnan"}],
                "subject_category": "PIL",
                "procedural_category": "None",
            }
        )

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(
        "extraction_review.scaledown_extract.acquire_openrouter_slot",
        _async_none,
    )
    pages = "\n\n".join(
        f"## [Compiled filing] (p. {page})\n\nPetition page {page}" for page in range(1, 41)
    )
    pages += "\n\n## [Compiled filing] (p. 41)\n\nANNEXURE P-1\n\nIN THE HIGH COURT OF DELHI"
    pages += "\n\n" + "\n\n".join(
        f"## [Compiled filing] (p. {page})\n\nAnnexure page {page}" for page in range(42, 302)
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await extract_markdown_pack(
            markdown=pages,
            schema={"type": "object", "properties": {}},
            system_prompt="",
            response_model=FrontExtractRecord,
            client=client,
        )

    assert len(sent) == 1
    assert "(p. 1)" in sent[0] and "(p. 40)" in sent[0]
    assert "ANNEXURE P-1" not in sent[0]
    assert "(p. 301)" not in sent[0]
    assert result.usage["attempts"] == 1
    assert result.data["court"] == "Supreme Court of India"
    assert result.data["special_category"] == "PIL"


def test_scaledown_schema_rephrases_labels_on_later_passes() -> None:
    first = scaledown_schema_for_pass(0)
    later = scaledown_schema_for_pass(2)
    assert "petitioners" in first["properties"]
    assert "relief_sort" not in first["properties"]
    assert "petitioner_list" in later["properties"]
    assert "Leave null" not in json.dumps(first)
    names = special_category_names()
    assert "PIL" in names
    assert "Eviction Matters" in names
    assert "Interlocutory Applications" in names
    assert "Motor Vehical Act" in names
    category_schema = special_category_schema(names)
    subject_labels = [
        branch["const"]
        for branch in category_schema["properties"]["subject_category"]["oneOf"]
    ]
    assert "PIL" in subject_labels
    assert "Eviction Matters" in subject_labels
    assert "None" in subject_labels
    assert len(subject_labels) <= 20
    assert "Interlocutory Applications" not in subject_labels
    picked = special_categories_from_payload(
        {
            "entities": [
                {
                    "type": "subject_category",
                    "text": "Eviction Matters",
                    "confidence": 0.91,
                },
                {
                    "type": "procedural_category",
                    "text": "Interlocutory Applications",
                    "confidence": 0.8,
                },
            ]
        },
        names,
    )
    assert picked == "Eviction Matters, Interlocutory Applications"
    assert (
        special_categories_from_payload(
            {
                "structured_result": {
                    "subject_category": "PIL",
                    "procedural_category": "None",
                }
            },
            names,
        )
        == "PIL"
    )
    assert filing_text("Rules\n\n## [Cover Page] (p. 1)\n\nIN THE COURT").startswith(
        "## [Cover Page]"
    )
    assert record_is_complete(
        {
            "court": "Supreme Court of India",
            "petition_type": "Special Leave Petition (Civil)",
            "petition_date": "10.10.2025",
            "petitioners": [{"name": "Meera Krishnan"}],
            "respondents": [{"name": "Union of India"}],
            "advocates_on_record": [{"name": "Aslam Ahmed"}],
        }
    )


@pytest.mark.asyncio
async def test_a_failed_call_is_not_sent_again(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        body = json.loads(request.content)
        assert "(p. 301)" in body["messages"][1]["content"]
        return httpx.Response(503, json={"error": {"message": "overloaded"}})

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_MAX_ATTEMPTS", "5")
    monkeypatch.setattr(
        "extraction_review.scaledown_extract.acquire_openrouter_slot",
        _async_none,
    )
    pages = "\n\n".join(
        f"## [Compiled filing] (p. {page})\n\nPage {page}" for page in range(1, 302)
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(RuntimeError, match="503"):
            await extract_markdown_pack(
                markdown=pages,
                schema={"type": "object", "properties": {}},
                system_prompt="",
                response_model=FrontExtractRecord,
                client=client,
            )

    assert calls["n"] == 1


@pytest.mark.asyncio
async def test_extract_retries_without_response_format_after_a_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    modes: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        modes.append("response_format" if "response_format" in body else "entities")
        if "response_format" in body:
            return httpx.Response(
                400,
                json={"error": {"message": "response_format is not supported"}},
            )
        content = {
            "entities": [
                {"type": "court", "text": "Supreme Court of India", "confidence": 0.8},
                {
                    "type": "petition_type",
                    "text": "Special Leave Petition (Civil)",
                    "confidence": 0.8,
                },
                {"type": "petition_date", "text": "10.10.2025", "confidence": 0.8},
                {
                    "type": "relief_sort",
                    "text": "It is therefore most respectfully prayed that this Court grant leave.",
                    "confidence": 0.8,
                },
                {"type": "petitioners", "text": "Meera Krishnan", "confidence": 0.8},
                {"type": "respondents", "text": "Union of India", "confidence": 0.8},
                {"type": "advocates_on_record", "text": "Aslam Ahmed", "confidence": 0.8},
                {
                    "type": "impugned_orders",
                    "text": "I.A. No. 1 of 2025",
                    "confidence": 0.8,
                },
            ]
        }
        return httpx.Response(
            200,
            json={
                "id": "gen-fallback",
                "model": "scaledown/extract",
                "choices": [{"message": {"content": json.dumps(content)}}],
                "usage": {
                    "prompt_tokens": 40,
                    "completion_tokens": 0,
                    "total_tokens": 40,
                },
            },
        )

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(
        "extraction_review.scaledown_extract.acquire_openrouter_slot",
        _async_none,
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(RuntimeError, match="rejected the request"):
            await extract_markdown_pack(
                markdown=PACK,
                schema={
                    "type": "object",
                    "properties": {
                        "court": {"type": "string", "description": "Court heading"},
                    },
                },
                system_prompt="Copy the court.",
                response_model=LegalExtractRecord,
                client=client,
            )

    assert modes == ["response_format"]


def _complete_result() -> dict[str, object]:
    return {
        "court": "Supreme Court of India",
        "petition_type": "Special Leave Petition (Civil)",
        "petition_date": "10.10.2025",
        "relief_sort": (
            "It is therefore most respectfully prayed that this Court grant special leave."
        ),
        "petitioners": [{"name": "Meera Krishnan", "address": "Resident of Mumbai"}],
        "respondents": [{"name": "Union of India"}],
        "advocates_on_record": [{"name": "Aslam Ahmed"}],
        "impugned_orders": [
            {"case_number": "I.A. No. 1 of 2025", "order_date": "01.09.2025"}
        ],
    }


def _ok(result: dict[str, object]) -> httpx.Response:
    content = {"entities": [], "structured_result": result, "ocr_text": None}
    return httpx.Response(
        200,
        json={
            "id": "gen-test",
            "model": "scaledown/extract",
            "choices": [{"message": {"content": json.dumps(content)}}],
            "usage": {
                "prompt_tokens": 1200,
                "completion_tokens": 0,
                "total_tokens": 1200,
                "cost": 0.000048,
            },
        },
    )


async def _async_none(*_args: object, **_kwargs: object) -> None:
    return None
