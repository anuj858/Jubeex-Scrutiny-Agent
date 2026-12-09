"""Translation request, readers, checks, and English PDF. No live model calls."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf
import pytest
from fastapi.testclient import TestClient

from extraction_review.api import JOBS, app
from extraction_review.job_progress import progress_for_status
from extraction_review.llm import LlmUsage
from extraction_review.queue import queue_kind
from extraction_review.translation.blocks import NoTextLayerError, read_typed_blocks
from extraction_review.translation.models import (
    DEEPSEEK_TRANSLATOR,
    GEMINI_TRANSLATOR,
    MISTRAL_OCR_ENGINE,
    MISTRAL_OCR_FORMAT_MODEL,
    SARVAM_PARSE_READER,
    Block,
)
from extraction_review.translation.readers import (
    blocks_from_mistral_payload,
    blocks_from_ocr_tsv,
    blocks_from_sarvam_payload,
    mistral_ocr_body,
    sarvam_form,
)
from extraction_review.translation.render import blocks_to_html, render_english_pdf
from extraction_review.translation.translate import clean_english, review_blocks
from extraction_review.translation.workflow import (
    READ_MESSAGE,
    REFLOW_MESSAGE,
    TRANSLATE_MESSAGE,
    TranslationEvent,
    clear_translation_cache,
    workflow,
)
from extraction_review.worker import process_message


@pytest.fixture(autouse=True)
def _no_artifact_bucket(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AWS_S3_BUCKET", raising=False)
    monkeypatch.delenv("JUBEEX_ARTIFACT_BUCKET", raising=False)


def _typed_pdf() -> bytes:
    document = pymupdf.open()
    page = document.new_page(width=595, height=842)
    page.insert_text((72, 80), "IN THE SUPREME COURT", fontsize=18)
    page.insert_text((72, 130), "1. The petitioner states the facts.", fontsize=11)
    page.insert_text((72, 152), "2. The respondent filed a reply.", fontsize=11)
    data = document.tobytes()
    document.close()
    return data


def _blank_pdf() -> bytes:
    document = pymupdf.open()
    document.new_page(width=420, height=300)
    data = document.tobytes()
    document.close()
    return data


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    JOBS.clear()
    monkeypatch.delenv("JUBEEX_API_KEY", raising=False)
    monkeypatch.setenv("JUBEEX_ALLOW_UNAUTHENTICATED", "true")
    monkeypatch.delenv("JUBEEX_SQS_ENABLED", raising=False)
    monkeypatch.delenv("JUBEEX_SQS_INGESTION_QUEUE_URL", raising=False)
    monkeypatch.delenv("JUBEEX_SQS_SCRUTINY_QUEUE_URL", raising=False)

    async def _noop(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr("extraction_review.api._start_translation", _noop)
    return TestClient(app)


def test_translation_accepts_high_and_low(client: TestClient) -> None:
    for tier in ("high", "low"):
        response = client.post(
            "/v1/translations",
            json={
                "model_tier": tier,
                "handwritten_or_scanned": False,
                "download_url": "https://example.com/petition.pdf",
            },
        )
        assert response.status_code == 202
        body = response.json()
        assert body["status"] == "accepted"
        assert body["poll_url"].startswith("/v1/jobs/")


def test_translation_accepts_file_url(client: TestClient) -> None:
    response = client.post(
        "/v1/translations",
        json={
            "model_tier": "LOW",
            "handwritten_or_scanned": True,
            "file_url": "https://example.com/scan.pdf",
            "source_language": "hi",
        },
    )
    assert response.status_code == 202


@pytest.mark.parametrize(
    "payload",
    [
        {"handwritten_or_scanned": False, "download_url": "https://example.com/a.pdf"},
        {"model_tier": "low", "download_url": "https://example.com/a.pdf"},
        {
            "model_tier": "medium",
            "handwritten_or_scanned": False,
            "download_url": "https://example.com/a.pdf",
        },
        {
            "model_tier": "low",
            "handwritten_or_scanned": "false",
            "download_url": "https://example.com/a.pdf",
        },
        {"model_tier": "high", "handwritten_or_scanned": True},
    ],
)
def test_translation_rejects_bad_request(client: TestClient, payload: dict) -> None:
    response = client.post("/v1/translations", json=payload)
    assert response.status_code == 422


def test_translation_uses_the_ingestion_queue() -> None:
    assert queue_kind("translation") == "process_file"


def test_translation_progress_stages() -> None:
    assert progress_for_status(READ_MESSAGE, kind="translation")[1] == "read"
    assert progress_for_status(TRANSLATE_MESSAGE, kind="translation")[1] == "translate"
    assert progress_for_status(REFLOW_MESSAGE, kind="translation")[1] == "reflow"


def test_typed_pdf_becomes_a_heading_and_numbered_list() -> None:
    blocks = read_typed_blocks(_typed_pdf())
    kinds = [block.type for block in blocks]
    assert "heading" in kinds
    assert kinds.count("list_item") >= 2
    assert all(block.ordered for block in blocks if block.type == "list_item")
    assert blocks[0].source == "IN THE SUPREME COURT"
    assert blocks[0].bbox is not None
    assert blocks[1].bbox is not None
    assert blocks[0].bbox[1] < blocks[1].bbox[1]


def test_typed_pdf_without_text_names_the_flag() -> None:
    with pytest.raises(NoTextLayerError, match="handwritten_or_scanned"):
        read_typed_blocks(_blank_pdf())


def test_changed_case_number_is_flagged_and_omitted() -> None:
    block = Block(
        id="b1",
        page=1,
        type="paragraph",
        source="Case No. 123 of 2024.",
        english="Case No. 999 of 2024.",
    )
    flagged = review_blocks([block])
    assert flagged and flagged[0].id == "b1"
    assert "999" in flagged[0].reason
    kept = [item for item in [block] if item.id not in {flag.id for flag in flagged}]
    pdf = render_english_pdf(kept, width=501, height=702)
    opened = pymupdf.open(stream=pdf, filetype="pdf")
    try:
        assert opened[0].rect.width == 501
        assert opened[0].rect.height == 702
        assert "999" not in opened[0].get_text()
    finally:
        opened.close()


def test_rendered_pdf_uses_the_source_page_size() -> None:
    block = Block(
        id="b1",
        page=1,
        type="heading",
        level=1,
        source="IN THE SUPREME COURT",
        english="IN THE SUPREME COURT",
    )
    pdf = render_english_pdf([block], width=420, height=300)
    opened = pymupdf.open(stream=pdf, filetype="pdf")
    try:
        assert opened[0].rect.width == 420
        assert opened[0].rect.height == 300
        assert "SUPREME" in opened[0].get_text()
    finally:
        opened.close()


def test_english_keeps_the_source_page_and_vertical_order() -> None:
    source = _typed_pdf()
    blocks = read_typed_blocks(source)
    for block in blocks:
        block.english = block.source.replace("IN THE SUPREME COURT", "IN THE HIGH COURT")
    pdf = render_english_pdf(blocks, width=595, height=842)
    opened = pymupdf.open(stream=pdf, filetype="pdf")
    try:
        assert opened.page_count == 1
        assert opened[0].rect.width == 595
        words = opened[0].get_text("words")
        high = [word for word in words if word[4] == "HIGH"]
        petitioner = [word for word in words if word[4] == "petitioner"]
        respondent = [word for word in words if word[4] == "respondent"]
        assert high and high[0][1] < 100
        assert petitioner and respondent
        assert petitioner[0][1] < respondent[0][1]
        assert "SUPREME" not in opened[0].get_text()
    finally:
        opened.close()


def test_a_written_date_is_not_glued_into_a_new_number() -> None:
    block = Block(
        id="b1",
        page=1,
        type="paragraph",
        source="2011 წლის 29 დეკემბრის დღგ 20.52 და სულ 139.52",
        english="December 29, 2011, VAT 20.52 and total 139.52.",
    )
    assert review_blocks([block]) == []


def test_section_list_is_the_same_numbers() -> None:
    block = Block(
        id="b1",
        page=1,
        type="paragraph",
        source="कलम ४२०,४०६,३४ व कलम ३.५.८,१३ आणि रु. 1,00,000",
        english="Sections 420, 406, 34 and Sections 3, 5, 8, 13 and Rs. 100000",
    )
    assert review_blocks([block]) == []


def test_indic_digits_become_western_digits() -> None:
    english = clean_english(
        "Mobile ९७६३५५८२१९ dated ०८/१०/२०२३ ![img-0.jpeg](img-0.jpeg)"
    )
    assert english == "Mobile 9763558219 dated 08/10/2023"
    block = Block(
        id="b1",
        page=1,
        type="paragraph",
        source="मो.नं. ९७६३५५८२१९ दिनांक ०८/१०/२०२३",
        english=english,
    )
    assert review_blocks([block]) == []


def test_ocr_lines_keep_separate_columns() -> None:
    tsv = (
        "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\t"
        "left\ttop\twidth\theight\tconf\ttext\n"
        "5\t1\t1\t1\t1\t1\t40\t100\t80\t20\t90\tपोलीस\n"
        "5\t1\t1\t1\t1\t2\t400\t100\t70\t20\t90\t४११००१\n"
        "5\t1\t1\t1\t2\t1\t40\t128\t90\t20\t90\tपुणे\n"
    )
    blocks = blocks_from_ocr_tsv(tsv, page=1, page_width=595, scale=1)
    sources = [block.source for block in blocks]
    assert any("पोलीस" in source and "४११००१" not in source for source in sources)
    assert any("४११००१" in source for source in sources)
    assert any("पुणे" in source and "पोलीस" in source for source in sources)
    assert all(block.bbox is not None for block in blocks)


def test_a_word_inside_a_line_joins_it_and_a_far_column_stays() -> None:
    tsv = (
        "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\t"
        "left\ttop\twidth\theight\tconf\ttext\n"
        "5\t1\t1\t1\t1\t1\t40\t200\t80\t18\t90\tნოტარიუსი\n"
        "5\t1\t1\t1\t1\t2\t130\t200\t70\t18\t90\tბიურო\n"
        "5\t1\t1\t1\t1\t3\t250\t202\t40\t16\t90\tკობა\n"
        "5\t1\t2\t1\t1\t1\t430\t200\t70\t18\t90\t४११००१\n"
    )
    blocks = blocks_from_ocr_tsv(tsv, page=1, page_width=595, scale=1)
    sources = [block.source for block in blocks]
    assert any("კობა" in source and "ნოტარიუსი" in source for source in sources)
    assert any("४११००१" in source and "კობა" not in source for source in sources)


def test_letterhead_is_a_table_and_a_side_word_is_a_paragraph() -> None:
    header = blocks_to_html(
        [
            Block(
                id="a",
                page=1,
                type="paragraph",
                english="Police Inspector, Pune",
                bbox=[40, 160, 300, 230],
            ),
            Block(
                id="b",
                page=1,
                type="paragraph",
                english="Outward No. 27/10/2023",
                bbox=[320, 168, 560, 230],
            ),
        ]
    )
    assert "<table>" in header
    body = blocks_to_html(
        [
            Block(
                id="a",
                page=1,
                type="paragraph",
                english="On November 12 the notary certified the signature.",
                bbox=[50, 290, 500, 360],
            ),
            Block(
                id="b",
                page=1,
                type="paragraph",
                english="Koba",
                bbox=[360, 330, 400, 345],
            ),
        ]
    )
    assert "<table>" not in body
    assert "Koba" in body


def test_a_long_paragraph_reflows_and_an_address_keeps_its_lines() -> None:
    body = blocks_to_html(
        [
            Block(
                id="a",
                page=1,
                type="paragraph",
                align="justify",
                english=(
                    "On November 12 the notary certified the signature of the person\n"
                    "who appeared in the office and presented a document drawn up in "
                    "English and requested certification of that signature."
                ),
                bbox=[40, 200, 520, 280],
            )
        ]
    )
    assert "<br" not in body
    assert "notary certified" in body
    address = blocks_to_html(
        [
            Block(
                id="b",
                page=1,
                type="paragraph",
                english="To,\nGirish Gupta\nBangalore",
                bbox=[70, 300, 300, 360],
            )
        ]
    )
    assert "<br" in address


def test_low_scan_request_uses_mistral_ocr() -> None:
    body = mistral_ocr_body(b"%PDF-1.4", source_language="pa")
    plugin = body["plugins"][0]
    assert plugin["id"] == "file-parser"
    assert plugin["pdf"]["engine"] == MISTRAL_OCR_ENGINE
    assert body["model"] == MISTRAL_OCR_FORMAT_MODEL
    assert body["model"] not in {DEEPSEEK_TRANSLATOR, GEMINI_TRANSLATOR}
    assert body["temperature"] == 0


def test_mistral_annotation_becomes_blocks_without_a_model() -> None:
    payload = {
        "choices": [
            {
                "message": {
                    "content": "OK",
                    "annotations": [
                        {
                            "file": {
                                "content": [
                                    {"type": "text", "text": "# Prayer"},
                                    {
                                        "type": "text",
                                        "text": "1. Grant leave in Case No. 123.",
                                    },
                                ]
                            }
                        }
                    ],
                }
            }
        ]
    }
    blocks = blocks_from_mistral_payload(payload, page=3)
    assert [block.type for block in blocks] == ["heading", "list_item"]
    assert blocks[0].page == 3
    assert blocks[1].ordered is True
    assert "123" in blocks[1].source


def test_high_scan_form_uses_sarvam_parse() -> None:
    form = sarvam_form("odia")
    assert form["output_format"] == "json"
    assert form["content_type"] == "mixed"
    assert form["language"] == "or-IN"
    blocks = blocks_from_sarvam_payload(
        {
            "pages": [
                {
                    "page_number": 1,
                    "blocks": [
                        {"text": "शीर्षक", "tag": "Title"},
                        {
                            "text": "",
                            "tag": "Table",
                            "rows": [["केस", "123"], ["साल", "2024"]],
                        },
                    ],
                }
            ]
        },
        page_offset=20,
    )
    assert blocks[0].type == "heading"
    assert blocks[0].page == 21
    assert blocks[1].type == "table"
    assert blocks[1].rows == [["केस", "123"], ["साल", "2024"]]
    assert SARVAM_PARSE_READER == "sarvam-document-ai-parse"


def test_filing_parse_languages_stay_english_and_hindi() -> None:
    config = json.loads(
        (Path(__file__).resolve().parents[1] / "configs/config.json").read_text()
    )
    languages = config["parse"]["processing_options"]["ocr_parameters"]["languages"]
    assert languages == ["en", "hi"]


async def _finish(event: TranslationEvent):
    handler = workflow.run(start_event=event)
    async for _event in handler.stream_events():
        pass
    return await handler


@pytest.mark.asyncio
async def test_typed_low_selects_deepseek_and_skips_the_scan_reader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_translation_cache()
    pdf = _typed_pdf()

    async def _download(_url: str, **_kwargs: object) -> bytes:
        return pdf

    async def _scan(*_args: object, **_kwargs: object) -> tuple:
        raise AssertionError("scan reader called")

    models: list[str] = []

    async def _translate(blocks, *, model: str, client=None):
        del client
        models.append(model)
        for block in blocks:
            block.english = block.source
            block.english_rows = (
                [list(row) for row in block.rows] if block.rows else None
            )
        return blocks, [], {"calls": 1, "cost_usd": None}

    monkeypatch.setattr(
        "extraction_review.translation.workflow.download_remote_pdf", _download
    )
    monkeypatch.setattr(
        "extraction_review.translation.workflow.read_scanned_blocks", _scan
    )
    monkeypatch.setattr(
        "extraction_review.translation.workflow.translate_blocks", _translate
    )
    event = TranslationEvent(
        model_tier="low",
        handwritten_or_scanned=False,
        download_url="https://example.com/petition.pdf",
    )
    first = await _finish(event)
    second = await _finish(event)
    assert models == [DEEPSEEK_TRANSLATOR]
    assert first.reader == "pymupdf"
    assert first.translator == DEEPSEEK_TRANSLATOR
    assert first.cached is False
    assert second.cached is True
    assert second.translator == DEEPSEEK_TRANSLATOR


@pytest.mark.asyncio
async def test_typed_high_selects_gemini(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_translation_cache()
    pdf = _typed_pdf()

    async def _download(_url: str, **_kwargs: object) -> bytes:
        return pdf

    async def _scan(*_args: object, **_kwargs: object) -> tuple:
        raise AssertionError("scan reader called")

    models: list[str] = []

    async def _translate(blocks, *, model: str, client=None):
        del client
        models.append(model)
        for block in blocks:
            block.english = block.source
        return blocks, [], {"calls": 1, "cost_usd": None}

    monkeypatch.setattr(
        "extraction_review.translation.workflow.download_remote_pdf", _download
    )
    monkeypatch.setattr(
        "extraction_review.translation.workflow.read_scanned_blocks", _scan
    )
    monkeypatch.setattr(
        "extraction_review.translation.workflow.translate_blocks", _translate
    )
    result = await _finish(
        TranslationEvent(
            model_tier="high",
            handwritten_or_scanned=False,
            download_url="https://example.com/petition.pdf",
        )
    )
    assert models == [GEMINI_TRANSLATOR]
    assert result.reader == "pymupdf"
    assert result.translator == GEMINI_TRANSLATOR


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tier", "reader", "translator"),
    [
        ("low", MISTRAL_OCR_ENGINE, DEEPSEEK_TRANSLATOR),
        ("high", SARVAM_PARSE_READER, GEMINI_TRANSLATOR),
    ],
)
async def test_scan_tier_selects_its_reader(
    monkeypatch: pytest.MonkeyPatch,
    tier: str,
    reader: str,
    translator: str,
) -> None:
    clear_translation_cache()
    seen: list[str] = []

    async def _download(_url: str, **_kwargs: object) -> bytes:
        return _typed_pdf()

    async def _scan(pdf: bytes, *, model_tier: str, source_language=None, client=None):
        del pdf, source_language, client
        seen.append(model_tier)
        return (
            [Block(id="b1", page=1, type="paragraph", source="Case No. 123 of 2024.")],
            1,
            LlmUsage(),
        )

    async def _typed(*_args: object, **_kwargs: object):
        raise AssertionError("typed reader called")

    async def _translate(blocks, *, model: str, client=None):
        del client
        seen.append(model)
        for block in blocks:
            block.english = block.source
        return blocks, [], {"calls": 1, "cost_usd": None}

    monkeypatch.setattr(
        "extraction_review.translation.workflow.download_remote_pdf", _download
    )
    monkeypatch.setattr(
        "extraction_review.translation.workflow.read_scanned_blocks", _scan
    )
    monkeypatch.setattr(
        "extraction_review.translation.workflow.read_typed_blocks", _typed
    )
    monkeypatch.setattr(
        "extraction_review.translation.workflow.translate_blocks", _translate
    )
    result = await _finish(
        TranslationEvent(
            model_tier=tier,
            handwritten_or_scanned=True,
            download_url="https://example.com/scan.pdf",
        )
    )
    assert seen == [tier, translator]
    assert result.reader == reader
    assert result.translator == translator


@pytest.mark.asyncio
async def test_worker_accepts_translation_kind() -> None:
    message = {
        "job_id": "job-translation",
        "kind": "translation",
        "event": {
            "model_tier": "low",
            "handwritten_or_scanned": False,
            "download_url": "https://example.com/petition.pdf",
        },
    }
    job = MagicMock()
    job.kind = "translation"

    async def _done(*_args: object, **_kwargs: object) -> bool:
        return True

    async def _heartbeat(_message: object, stop: object, _lease: object) -> None:
        await stop.wait()  # type: ignore[attr-defined]

    with (
        patch("extraction_review.worker.load_job_status", return_value=None),
        patch("extraction_review.worker.JobLease") as lease_type,
        patch("extraction_review.worker._job_from_message", return_value=job),
        patch(
            "extraction_review.worker.translation_workflow.run", return_value="handler"
        ) as run,
        patch("extraction_review.worker._run_workflow", side_effect=_done),
        patch("extraction_review.worker._visibility_heartbeat", side_effect=_heartbeat),
        patch("extraction_review.worker.delete_job") as delete,
    ):
        lease_type.return_value.acquire.return_value = True
        await process_message(message)
    run.assert_called_once()
    delete.assert_called_once_with(message)
