"""Translation request, layers, checks, and English PDF/DOCX. No live model calls."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf
import pytest
from docx import Document
from fastapi.testclient import TestClient

from extraction_review.api import JOBS, app
from extraction_review.job_progress import progress_for_status
from extraction_review.llm import LlmUsage
from extraction_review.queue import queue_kind
from extraction_review.translation import glossary as wordbank
from extraction_review.translation.blocks import page_text_lines
from extraction_review.translation.docx_render import render_docx
from extraction_review.translation.glossary import glossary_note


@pytest.fixture(autouse=True)
def _wordbank_on_s3(monkeypatch: pytest.MonkeyPatch) -> None:
    store: dict[str, dict] = {}
    public = Path("data/wordbank/public")
    if public.is_dir():
        for path in public.glob("*.json"):
            store[f"wordbank/public/{path.name}"] = json.loads(path.read_text(encoding="utf-8"))

    def download(key: str | None) -> dict | None:
        if not key:
            return None
        payload = store.get(key)
        return dict(payload) if isinstance(payload, dict) else None

    def put(key: str, body: bytes, **_kwargs: object) -> str:
        store[key] = json.loads(body.decode("utf-8"))
        return f"https://example.test/{key}"

    monkeypatch.setattr(wordbank, "download_json_object", download)
    monkeypatch.setattr(wordbank, "put_object_bytes", put)
    monkeypatch.setattr(wordbank, "artifact_bucket", lambda: "test-bucket")
    wordbank.clear_wordbank_cache()
    yield
    wordbank.clear_wordbank_cache()
from extraction_review.translation.handwriting import (
    Fill,
    consensus,
    fills_note,
    unagreed,
)
from extraction_review.translation.html_render import (
    MARGIN_BOTTOM_PT,
    PAGE_HEIGHT_PT,
    document_html,
)
from extraction_review.translation.layout import (
    fidelity_problems,
    layout_page,
    layout_pages,
    layout_user_content,
    page_from_layout,
    page_from_lines,
    page_from_typed_page,
    page_is_printed_prose,
    sanitize_inline,
)
from extraction_review.translation.models import (
    DEEPSEEK_TRANSLATOR,
    GEMINI_TRANSLATOR,
    MISTRAL_OCR_ENGINE,
    MISTRAL_OCR_FORMAT_MODEL,
    Block,
    select_reader,
    select_reader_model,
)
from extraction_review.translation.page_model import (
    TRUE_COPY_LINE,
    TRUE_TYPED_LINE,
    Element,
    LayoutElementOut,
    LayoutPageOut,
    PageModel,
    SourceLine,
    SourcePage,
    add_true_copy_line,
    apply_continuations,
)
from extraction_review.translation.readers import (
    _pdf_script,
    blocks_from_mistral_payload,
    blocks_from_ocr_tsv,
    mistral_ocr_body,
)
from extraction_review.translation.render import story_pdf
from extraction_review.translation.sources import read_source_pages
from extraction_review.translation.translate import (
    LEGAL_ENGLISH_PROMPT,
    TranslatedElement,
    TranslatedPage,
    clean_english,
    element_is_already_english,
    indic_to_western,
    page_user_prompt,
    review_element,
    translate_page,
    translation_batches,
)
from extraction_review.translation.vision_ocr import (
    VisionUnavailableError,
    parse_vision_response,
)
from extraction_review.translation.workflow import (
    LAYOUT_MESSAGE,
    READ_MESSAGE,
    REFLOW_MESSAGE,
    TRANSLATE_MESSAGE,
    TranslationEvent,
    workflow,
)
from extraction_review.worker import process_message


@pytest.fixture(autouse=True)
def _no_artifact_bucket(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AWS_S3_BUCKET", raising=False)
    monkeypatch.delenv("JUBEEX_ARTIFACT_BUCKET", raising=False)


def _mock_jev(monkeypatch: pytest.MonkeyPatch, needs_ocr: bool) -> None:
    async def _decide(*_args: object, **_kwargs: object):
        return needs_ocr, LlmUsage(model="typesafe/jev-1.14")

    monkeypatch.setattr(
        "extraction_review.translation.read_mode._jev_needs_ocr", _decide
    )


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


def _source(*texts: str, reader: str = "google-cloud-vision") -> SourcePage:
    return SourcePage(
        page=1,
        width=595,
        height=842,
        reader=reader,
        lines=[
            SourceLine(page=1, text=text, bbox=[72, 80 + 20 * i, 400, 92 + 20 * i])
            for i, text in enumerate(texts)
        ],
    )


def _layout_out(*elements: dict, continues_previous: bool = False) -> LayoutPageOut:
    defaults = {
        "text": "",
        "rows": [],
        "align": "left",
        "first_line_indent": False,
        "indent": 0,
        "size": "normal",
        "gap_before": "none",
    }
    return LayoutPageOut(
        elements=[LayoutElementOut(**{**defaults, **element}) for element in elements],
        skipped=["round seal"],
        continues_previous=continues_previous,
    )


def _translated_pages() -> list[PageModel]:
    return [
        PageModel(
            page=1,
            elements=[
                Element(
                    id="p1e1",
                    kind="page_number",
                    align="right",
                    text="२०",
                    english="20",
                ),
                Element(
                    id="p1e2",
                    kind="label_value",
                    rows=[
                        ["რეგისტრაციის ნომერი", "N251548246"],
                        ["თარიღი", "12.11.2025"],
                    ],
                    english_rows=[
                        [
                            "Registration number of the notarial act",
                            "<b>N251548246</b>",
                        ],
                        ["Date of registration", "<b>12.11.2025</b>"],
                    ],
                ),
                Element(id="p1e3", kind="rule"),
                Element(
                    id="p1e4",
                    kind="paragraph",
                    align="justify",
                    first_line_indent=True,
                    english="The fee of 114 GEL was paid. Visit www.notary.ge.",
                ),
                Element(
                    id="p1e5",
                    kind="signature_block",
                    align="right",
                    english="<b>(Ratna Sapkale)</b>\nAsst. Police Inspector",
                ),
            ],
        ),
        PageModel(
            page=2,
            elements=[
                Element(
                    id="p2e1",
                    kind="list_item",
                    english="2. Heard Shri Uljhan Singh Bind.",
                ),
                Element(
                    id="p2e2",
                    kind="footer_note",
                    english="<b>Disclaimer :</b> For the litigant only.",
                ),
            ],
        ),
    ]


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


def test_translation_defaults_a_missing_tier_to_high(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []

    async def _capture(_job: object, event: object) -> None:
        seen.append(event.model_tier)  # type: ignore[attr-defined]

    monkeypatch.setattr("extraction_review.api._start_translation", _capture)
    base = {
        "download_url": "https://example.com/petition.pdf",
        "organization_id": "org-1",
        "translation_id": "tr-1",
        "user_id": "user-1",
    }
    for payload in (
        base,
        {**base, "model_tier": None},
        {**base, "model_tier": "  "},
        {**base, "model_tier": "low"},
    ):
        response = client.post("/v1/translations", json=payload)
        assert response.status_code == 202
    assert seen == ["high", "high", "high", "low"]


def test_translation_typed_copy_when_translated_is_false(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[bool] = []

    async def _capture(_job: object, event: object) -> None:
        seen.append(event.translated)  # type: ignore[attr-defined]

    monkeypatch.setattr("extraction_review.api._start_translation", _capture)
    base = {
        "download_url": "https://example.com/petition.pdf",
        "organization_id": "org-1",
        "translation_id": "tr-1",
        "user_id": "user-1",
    }
    for payload in (base, {**base, "translated": True}, {**base, "translated": False}):
        response = client.post("/v1/translations", json=payload)
        assert response.status_code == 202
    assert seen == [True, True, False]


def test_translation_accepts_high_and_low(client: TestClient) -> None:
    for tier in ("high", "low"):
        response = client.post(
            "/v1/translations",
            json={
                "model_tier": tier,
                "download_url": "https://example.com/petition.pdf",
                "organization_id": "org-1",
                "translation_id": "tr-1",
                "user_id": "user-1",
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
            "organization_id": "org-1",
            "translation_id": "tr-1",
            "user_id": "user-1",
        },
    )
    assert response.status_code == 202


@pytest.mark.parametrize(
    "payload",
    [
        {
            "model_tier": "medium",
            "download_url": "https://example.com/a.pdf",
            "organization_id": "org-1",
            "translation_id": "tr-1",
            "user_id": "user-1",
        },
        {
            "model_tier": "high",
            "organization_id": "org-1",
            "translation_id": "tr-1",
            "user_id": "user-1",
        },
        {"download_url": "https://example.com/a.pdf"},
        {
            "download_url": "https://example.com/a.pdf",
            "organization_id": "org-1",
            "user_id": "user-1",
        },
        {
            "download_url": "https://example.com/a.pdf",
            "translation_id": "tr-1",
            "user_id": "user-1",
        },
        {
            "download_url": "https://example.com/a.pdf",
            "organization_id": "org-1",
            "translation_id": "tr-1",
        },
        {
            "download_url": "https://example.com/a.pdf",
            "organization_id": "  ",
            "translation_id": "tr-1",
            "user_id": "user-1",
        },
        {
            "download_url": "https://example.com/a.pdf",
            "organization_id": "org-1",
            "translation_id": "  ",
            "user_id": "user-1",
        },
        {
            "download_url": "https://example.com/a.pdf",
            "organization_id": "org-1",
            "translation_id": "tr-1",
            "user_id": "  ",
        },
        {
            "download_url": "https://example.com/a.pdf",
            "organization_id": None,
            "translation_id": "tr-1",
            "user_id": "user-1",
        },
        {
            "download_url": "https://example.com/a.pdf",
            "organization_id": "org-1",
            "translation_id": None,
            "user_id": "user-1",
        },
        {
            "download_url": "https://example.com/a.pdf",
            "organization_id": "org-1",
            "translation_id": "tr-1",
            "user_id": None,
        },
    ],
)
def test_translation_rejects_bad_request(client: TestClient, payload: dict) -> None:
    response = client.post("/v1/translations", json=payload)
    assert response.status_code == 422


def test_translation_event_requires_both_ids() -> None:
    try:
        TranslationEvent(
            model_tier="high",
            download_url="https://example.com/petition.pdf",
            organization_id="org-1",
            user_id="user-1",
        )
        raise AssertionError("missing translation_id must fail")
    except Exception as exc:
        assert "translation_id" in str(exc)
    try:
        TranslationEvent(
            model_tier="high",
            download_url="https://example.com/petition.pdf",
            translation_id="tr-1",
            user_id="user-1",
        )
        raise AssertionError("missing organization_id must fail")
    except Exception as exc:
        assert "organization_id" in str(exc)
    try:
        TranslationEvent(
            model_tier="high",
            download_url="https://example.com/petition.pdf",
            organization_id="org-1",
            translation_id="tr-1",
        )
        raise AssertionError("missing user_id must fail")
    except Exception as exc:
        assert "user_id" in str(exc)


def test_translation_uses_the_ingestion_queue() -> None:
    assert queue_kind("translation") == "process_file"


@pytest.mark.asyncio
async def test_a_picture_plus_real_text_asks_gemini(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []

    async def _decide(*_args: object, **_kwargs: object):
        seen.append("jev")
        return True, LlmUsage(model="typesafe/jev-1.14")

    monkeypatch.setattr(
        "extraction_review.translation.read_mode._jev_needs_ocr",
        _decide,
    )
    document = pymupdf.open()
    page = document.new_page()
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 8, 8), 0)
    pixmap.clear_with(255)
    page.insert_image(pymupdf.Rect(72, 72, 180, 180), pixmap=pixmap)
    page.insert_text(
        (72, 240),
        "IN THE SUPREME COURT the petitioner states the facts.",
        fontsize=12,
    )
    pdf = document.tobytes()
    document.close()
    from extraction_review.translation.read_mode import page_ocr_flags

    flags, _usage = await page_ocr_flags(pdf)
    assert flags == [True]
    assert seen == ["jev"]


@pytest.mark.asyncio
async def test_jev_stops_after_the_first_scanned_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[int] = []

    async def _decide(*_args: object, **_kwargs: object):
        seen.append(len(seen) + 1)
        return True, LlmUsage(model="typesafe/jev-1.14")

    monkeypatch.setattr(
        "extraction_review.translation.read_mode._jev_needs_ocr",
        _decide,
    )
    document = pymupdf.open()
    for text in ("scanned letter", "typed table", "scanned reply"):
        page = document.new_page()
        page.insert_text((72, 80), text, fontsize=12)
    pdf = document.tobytes()
    document.close()
    from extraction_review.translation.read_mode import page_ocr_flags

    flags, _usage = await page_ocr_flags(pdf)
    assert flags == [True, True, True]
    assert seen == [1]


@pytest.mark.asyncio
async def test_jev_keeps_checking_while_pages_are_typed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[int] = []

    async def _decide(*_args: object, **_kwargs: object):
        seen.append(len(seen) + 1)
        return len(seen) == 2, LlmUsage(model="typesafe/jev-1.14")

    monkeypatch.setattr(
        "extraction_review.translation.read_mode._jev_needs_ocr",
        _decide,
    )
    document = pymupdf.open()
    for text in ("typed first page", "scanned middle page", "typed last page"):
        page = document.new_page()
        page.insert_text((72, 80), text, fontsize=12)
    pdf = document.tobytes()
    document.close()
    from extraction_review.translation.read_mode import page_ocr_flags

    flags, _usage = await page_ocr_flags(pdf)
    assert flags == [True, True, True]
    assert seen == [1, 2]


def test_translation_poll_returns_only_the_public_fields(
    client: TestClient,
) -> None:
    from extraction_review.api import JobState

    running = JobState(job_id="job-running", kind="translation")
    JOBS[running.job_id] = running
    body = client.get("/v1/jobs/job-running").json()
    assert set(body) == {
        "job_id",
        "kind",
        "status",
        "progress",
        "stage",
        "stage_message",
        "result",
        "error",
    }
    assert body["status"] == "running"
    assert body["progress"] == 2
    assert body["stage"] == "queued"
    assert body["stage_message"] == "Job accepted"
    assert body["result"] is None

    done = JobState(job_id="job-done", kind="translation")
    done.status = "completed"
    done.progress = 100
    done.stage = "completed"
    done.stage_message = "Job completed"
    done.result = {
        "type": "TranslationResult",
        "model_tier": "high",
        "handwritten_or_scanned": True,
        "reader": "mistral-ocr",
        "reader_model": "upstage/solar-mini4",
        "translator": "google/gemini-3.8-flash",
        "pdf_url": "https://storage.example/english.pdf",
        "docx_url": None,
        "renderer": "chromium",
        "page_count": 3,
        "block_count": 12,
        "flagged_blocks": [],
        "omitted_block_ids": [],
        "usage": {
            "cost_usd": 0.04,
            "prompt_tokens": 100,
            "reader_cost_usd": 0.01,
        },
        "artifacts": {"translation_pdf": {"key": "internal"}},
    }
    JOBS[done.job_id] = done
    body = client.get("/v1/jobs/job-done").json()
    assert set(body) == {
        "job_id",
        "kind",
        "status",
        "progress",
        "stage",
        "stage_message",
        "result",
        "error",
    }
    assert body["progress"] == 100
    assert body["stage_message"] == "Job completed"
    assert body["result"] == {
        "pdf_url": "https://storage.example/english.pdf",
        "usage": {"cost_usd": 0.04},
        "suggestions": [],
    }
    assert "reader" not in body["result"]
    assert "prompt_tokens" not in body["result"]["usage"]

    done.result["suggestions"] = [
        {
            "id": "p1e3",
            "page": 1,
            "sentence": "The appellant carried 10 kg of poppy straw.",
            "source_word": "kaani",
            "current": "poppy straw",
            "alternatives": ["opium", "poppy straw", "cannabis"],
            "reason": "substance",
            "legal_effect": "Opium, poppy straw, and cannabis are different substances.",
            "reader": "mistral-ocr",
        }
    ]
    body = client.get("/v1/jobs/job-done").json()
    assert body["result"]["suggestions"] == [
        {
            "serial": 1,
            "id": "p1e3",
            "page": 1,
            "sentence": "The appellant carried 10 kg of poppy straw.",
            "source_word": "kaani",
            "current": "poppy straw",
            "alternatives": ["opium", "poppy straw", "cannabis"],
            "reason": "substance",
            "legal_effect": "Opium, poppy straw, and cannabis are different substances.",
        }
    ]
    assert "longest" not in body["result"]["suggestions"][0]
    assert "reader" not in body["result"]
    assert "reader" not in body["result"]["suggestions"][0]
    assert set(body["result"]["usage"]) == {"cost_usd"}


def test_translation_progress_stages() -> None:
    assert progress_for_status(READ_MESSAGE, kind="translation")[1] == "read"
    assert progress_for_status(LAYOUT_MESSAGE, kind="translation")[1] == "layout"
    assert progress_for_status(TRANSLATE_MESSAGE, kind="translation")[1] == "translate"
    assert progress_for_status(REFLOW_MESSAGE, kind="translation")[1] == "reflow"


# Read layer


def test_vision_response_becomes_lines_in_points() -> None:
    def word(text: str, x0: int, brk: str | None) -> dict:
        symbols = [{"text": char} for char in text]
        if brk:
            symbols[-1]["property"] = {"detectedBreak": {"type": brk}}
        return {
            "boundingBox": {
                "vertices": [
                    {"x": x0, "y": 100},
                    {"x": x0 + 80, "y": 100},
                    {"x": x0 + 80, "y": 130},
                    {"x": x0, "y": 130},
                ]
            },
            "symbols": symbols,
        }

    payload = {
        "responses": [
            {
                "fullTextAnnotation": {
                    "pages": [
                        {
                            "blocks": [
                                {
                                    "paragraphs": [
                                        {
                                            "words": [
                                                word("गु.र.नं.", 100, "SPACE"),
                                                word("४२/२०२१", 200, "EOL_SURE_SPACE"),
                                                word("पुणे", 100, "LINE_BREAK"),
                                            ]
                                        }
                                    ]
                                }
                            ]
                        }
                    ]
                }
            }
        ]
    }
    lines = parse_vision_response(payload, page=2, scale=2.0)
    assert [line.text for line in lines] == ["गु.र.नं. ४२/२०२१", "पुणे"]
    assert lines[0].page == 2
    assert lines[0].bbox == [50.0, 50.0, 140.0, 65.0]


@pytest.mark.asyncio
async def test_typed_pdf_reads_its_text_layer_for_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_jev(monkeypatch, False)
    read = await read_source_pages(_typed_pdf(), model_tier="low")
    assert read.reader == "pymupdf"
    assert read.from_text_layer is True
    texts = [line.text for line in read.pages[0].lines]
    assert texts[0] == "IN THE SUPREME COURT"
    assert "1. The petitioner states the facts." in texts


@pytest.mark.asyncio
async def test_one_scanned_page_sends_the_whole_file_to_ocr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _flags(*_args: object, **_kwargs: object):
        return [True, False, True], LlmUsage(model="typesafe/jev-1.14")

    async def _vision(*_args: object, **_kwargs: object):
        raise VisionUnavailableError("Cloud Vision 403")

    async def _scan(pdf: bytes, *, model_tier: str, client=None):
        del client, model_tier
        document = pymupdf.open(stream=pdf, filetype="pdf")
        try:
            blocks = [
                Block(
                    id=f"b{index}",
                    page=index,
                    type="paragraph",
                    source=f"ocr page {index}",
                )
                for index in range(1, document.page_count + 1)
            ]
            return blocks, document.page_count, LlmUsage(model="mistral")
        finally:
            document.close()

    monkeypatch.setattr(
        "extraction_review.translation.sources.page_ocr_flags", _flags
    )
    monkeypatch.setattr(
        "extraction_review.translation.sources.vision_page_lines", _vision
    )
    monkeypatch.setattr(
        "extraction_review.translation.sources.read_scanned_blocks", _scan
    )
    document = pymupdf.open()
    for text in ("scanned letter", "typed table page", "scanned reply"):
        page = document.new_page()
        page.insert_text((72, 80), text, fontsize=12)
    pdf = document.tobytes()
    document.close()
    read = await read_source_pages(pdf, model_tier="high")
    assert read.ocr_pages == [True, True, True]
    assert read.from_text_layer is False
    assert [page.reader for page in read.pages] == [MISTRAL_OCR_ENGINE] * 3
    assert [page.lines[0].text for page in read.pages] == [
        "ocr page 1",
        "ocr page 2",
        "ocr page 3",
    ]


@pytest.mark.asyncio
async def test_broken_font_text_is_sent_to_ocr(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_jev(monkeypatch, True)
    async def _vision(*_args: object, **_kwargs: object):
        raise VisionUnavailableError("Cloud Vision 403")

    async def _scan(pdf: bytes, *, model_tier: str, client=None):
        del pdf, client, model_tier
        block = Block(id="b1", page=1, type="paragraph", source="readable words")
        return [block], 1, LlmUsage(model="mistral")

    monkeypatch.setattr(
        "extraction_review.translation.sources.vision_page_lines", _vision
    )
    monkeypatch.setattr(
        "extraction_review.translation.sources.read_scanned_blocks", _scan
    )
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 80), "²æÃ ªÀÄºÁAvÉÃ±ï «gÀÄzÀÞ ²æÃªÀÄw £ÉÃvÁæªÀw " * 8, fontsize=11)
    pdf = document.tobytes()
    document.close()
    read = await read_source_pages(pdf, model_tier="low")
    assert read.from_text_layer is False
    assert read.reader == MISTRAL_OCR_ENGINE


@pytest.mark.asyncio
async def test_a_blank_pdf_is_read_as_a_scan(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_jev(monkeypatch, True)
    async def _vision(*_args: object, **_kwargs: object):
        raise VisionUnavailableError("Cloud Vision 403")

    async def _scan(pdf: bytes, *, model_tier: str, client=None):
        del pdf, client, model_tier
        block = Block(id="b1", page=1, type="paragraph", source="scanned words")
        return [block], 1, LlmUsage(model="mistral")

    monkeypatch.setattr(
        "extraction_review.translation.sources.vision_page_lines", _vision
    )
    monkeypatch.setattr(
        "extraction_review.translation.sources.read_scanned_blocks", _scan
    )
    read = await read_source_pages(_blank_pdf(), model_tier="low")
    assert read.from_text_layer is False
    assert read.pages[0].lines[0].text == "scanned words"


@pytest.mark.asyncio
async def test_scan_falls_back_to_the_tier_reader_when_vision_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_jev(monkeypatch, True)
    async def _vision(*_args: object, **_kwargs: object):
        raise VisionUnavailableError("Cloud Vision 403")

    async def _scan(pdf: bytes, *, model_tier: str, client=None):
        del pdf, client
        assert model_tier == "low"
        block = Block(id="b1", page=1, type="paragraph", source="गु.र.नं. ४२/२०२१")
        return [block], 1, LlmUsage(model="mistral")

    monkeypatch.setattr(
        "extraction_review.translation.sources.vision_page_lines", _vision
    )
    monkeypatch.setattr(
        "extraction_review.translation.sources.read_scanned_blocks", _scan
    )
    read = await read_source_pages(_blank_pdf(), model_tier="low")
    assert read.reader == MISTRAL_OCR_ENGINE
    assert read.pages[0].lines[0].text == "गु.र.नं. ४२/२०२१"


# Layout layer


def test_printed_prose_is_not_sent_to_the_layout_model() -> None:
    lines = [
        SourceLine(
            page=1,
            text=" ".join(["शब्द"] * 10),
            bbox=[72, 80 + i * 16, 520, 94 + i * 16],
        )
        for i in range(10)
    ]
    page = SourcePage(page=1, width=595, height=842, reader="mistral-ocr", lines=lines)
    assert page_is_printed_prose(page) is True
    short = SourcePage(
        page=1,
        width=595,
        height=842,
        reader="mistral-ocr",
        lines=[SourceLine(page=1, text="नाम", bbox=[72, 80, 120, 94])],
    )
    assert page_is_printed_prose(short) is False
    form_lines = [
        SourceLine(page=1, text="Name of the applicant", bbox=[72, 80 + i * 14, 220, 92 + i * 14])
        for i in range(6)
    ] + [
        SourceLine(
            page=1,
            text=" ".join(["शब्द"] * 10),
            bbox=[72, 180 + i * 16, 520, 194 + i * 16],
        )
        for i in range(6)
    ]
    form = SourcePage(
        page=1, width=595, height=842, reader="mistral-ocr", lines=form_lines
    )
    assert page_is_printed_prose(form) is False
    blank = SourcePage(
        page=1,
        width=595,
        height=842,
        reader="mistral-ocr",
        lines=lines
        + [SourceLine(page=1, text="Date ........", bbox=[72, 260, 200, 274])],
    )
    assert page_is_printed_prose(blank) is False


def test_typed_page_keeps_a_ruled_table() -> None:
    document = pymupdf.open()
    page = document.new_page(width=595, height=842)
    page.insert_text((72, 70), "Right to Information Act", fontsize=14)
    left, top, right, bottom = 72, 110, 520, 230
    page.draw_rect(pymupdf.Rect(left, top, right, bottom))
    page.draw_line((296, top), (296, bottom))
    page.draw_line((left, 170), (right, 170))
    page.insert_text((84, 145), "Name of applicant", fontsize=11)
    page.insert_text((310, 145), "Shri Saksham Gahoi", fontsize=11)
    page.insert_text((84, 205), "Address", fontsize=11)
    page.insert_text((310, 205), "69, 2 N 2 Road", fontsize=11)
    pdf = document.tobytes()
    document.close()
    document = pymupdf.open(stream=pdf, filetype="pdf")
    try:
        pdf_page = document[0]
        lines = [
            SourceLine(
                page=1,
                text=str(item["text"]),
                bbox=[round(float(value), 1) for value in tuple(item["bbox"])[:4]],
                size=float(item["size"]) if item.get("size") else None,
                bold=bool(item.get("bold")),
            )
            for item in page_text_lines(pdf_page)
        ]
        source = SourcePage(
            page=1,
            width=595,
            height=842,
            reader="pymupdf",
            lines=lines,
        )
        built = page_from_typed_page(source, pdf_page)
    finally:
        document.close()
    tables = [element for element in built.elements if element.kind == "table"]
    assert tables
    cells = " ".join(cell for row in tables[0].rows or [] for cell in row)
    assert "Name of applicant" in cells
    assert "Shri Saksham Gahoi" in cells
    assert "69, 2 N 2 Road" in cells
    outside = " ".join(
        element.text for element in built.elements if element.kind != "table"
    )
    assert "Name of applicant" not in outside


def test_english_passthrough_stays_off() -> None:
    # Romanized Meitei is ASCII. Copying it through left the judgment untranslated.
    english = Element(kind="paragraph", text="Name of applicant")
    hindi = Element(kind="paragraph", text="आवेदक का नाम")
    assert element_is_already_english(english) is False
    assert element_is_already_english(hindi) is False


def test_text_layer_heading_keeps_the_printed_words() -> None:
    page = page_from_lines(
        SourcePage(
            page=1,
            width=595,
            height=842,
            reader="pymupdf",
            lines=[
                SourceLine(
                    page=1,
                    text="IN THE SUPREME COURT",
                    bbox=[120, 70, 470, 92],
                    size=18,
                    bold=True,
                ),
                SourceLine(
                    page=1,
                    text="1. The petitioner states the facts.",
                    bbox=[72, 130, 500, 144],
                    size=11,
                ),
            ],
        )
    )
    assert page.elements[0].kind == "heading"
    assert page.elements[0].text == "IN THE SUPREME COURT"
    assert page.elements[1].kind == "paragraph"
    assert page.elements[1].text == "1. The petitioner states the facts."


def test_short_pages_share_one_translation_call() -> None:
    pages = [
        PageModel(page=index, elements=[Element(id=f"p{index}e1", text="अ" * 100)])
        for index in range(1, 5)
    ]
    assert len(translation_batches(pages)) == 1
    long = PageModel(page=1, elements=[Element(id="p1e1", text="अ" * 8000)])
    assert len(translation_batches([long, pages[0]])) == 2


def test_layout_keeps_only_bold_italic_underline() -> None:
    assert (
        sanitize_inline("<b>Case</b> <span>x</span><script>1</script> &amp; <u>A</u>")
        == "<b>Case</b> x1 &amp; <u>A</u>"
    )


def test_layout_output_becomes_elements_and_pads_rows() -> None:
    page = page_from_layout(
        _layout_out(
            {"kind": "label_value", "rows": [["तारीख", "12.11.2025"], ["नोटरी"]]},
            {"kind": "paragraph", "text": "  "},
            {"kind": "heading", "text": "<b><u>समजपत्र</u></b>", "align": "center"},
        ),
        _source("तारीख 12.11.2025", "नोटरी", "समजपत्र"),
    )
    assert [element.kind for element in page.elements] == ["label_value", "heading"]
    assert page.elements[0].rows == [["तारीख", "12.11.2025"], ["नोटरी", ""]]
    assert page.skipped == ["round seal"]


def test_fidelity_accepts_an_identifier_the_ocr_split() -> None:
    source = _source("L-Xing No. B-48 | A on Bathinda")
    page = PageModel(
        page=1,
        elements=[Element(kind="paragraph", text="L-Xing No. B-48/A on Bathinda")],
    )
    assert fidelity_problems(page, source) == []


def test_fidelity_accepts_a_number_from_the_handwriting() -> None:
    source = _source("No: 99 Date: 17/4/09")
    page = PageModel(
        page=1,
        elements=[Element(kind="paragraph", text="No: 98 Date: 17/4/08")],
    )
    assert fidelity_problems(page, source) == ["08", "98"]
    assert fidelity_problems(page, source, 'after "No:": 98\nafter "Date:": 17/4/08') == []


def test_fidelity_rejects_an_invented_number() -> None:
    source = _source("दिनांक ०५/१०/२०२३", "मो.नं. 9763558219")
    good = PageModel(
        page=1,
        elements=[Element(kind="paragraph", text="दिनांक ०५/१०/२०२३ मो.नं. 9763558219")],
    )
    bad = PageModel(
        page=1,
        elements=[Element(kind="paragraph", text="दिनांक 06/10/2023 मो.नं. 9763558291")],
    )
    assert fidelity_problems(good, source) == []
    problems = fidelity_problems(bad, source)
    assert "06" in problems
    assert "9763558291" in problems


@pytest.mark.asyncio
async def test_layout_retries_once_then_uses_reading_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    async def _call(**kwargs: object):
        calls.append(str(kwargs["user_content"][0]["text"]))  # type: ignore[index]
        out = _layout_out({"kind": "paragraph", "text": "Case No. 999"})
        return out, LlmUsage(model="gemini", calls=1), {}

    monkeypatch.setattr(
        "extraction_review.translation.layout.call_openrouter_structured", _call
    )
    page, _usage, problems = await layout_page(_source("Case No. 123"), b"jpeg")
    assert len(calls) == 2
    assert "999" in calls[1]
    assert problems == ["999"]
    assert page.layout_source == "ocr"
    assert page.elements[0].text == "Case No. 123"


@pytest.mark.asyncio
async def test_layout_keeps_the_page_when_only_the_page_number_is_wrong(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _call(**_kwargs: object):
        return (
            _layout_out(
                {"kind": "paragraph", "text": "Please treat it as urgent."},
                {"kind": "page_number", "text": "89"},
            ),
            LlmUsage(model="gemini"),
            {},
        )

    monkeypatch.setattr(
        "extraction_review.translation.layout.call_openrouter_structured", _call
    )
    page, _usage, problems = await layout_page(_source("Please treat it as urgent.", "174"), b"jpeg")
    assert problems == []
    assert page.layout_source == "layout"
    assert [element.text for element in page.elements] == ["Please treat it as urgent."]


@pytest.mark.asyncio
@pytest.mark.parametrize("reader", ["tesseract", MISTRAL_OCR_ENGINE])
async def test_a_fallback_ocr_cannot_veto_the_layout(
    monkeypatch: pytest.MonkeyPatch, reader: str
) -> None:
    async def _call(**_kwargs: object):
        return (
            _layout_out({"kind": "paragraph", "text": "N251548246"}),
            LlmUsage(model="gemini"),
            {},
        )

    monkeypatch.setattr(
        "extraction_review.translation.layout.call_openrouter_structured", _call
    )
    page, _usage, problems = await layout_page(
        _source("N25I548246", reader=reader), b"jpeg"
    )
    assert problems == []
    assert page.layout_source == "layout"
    assert "n251548246" in page.unverified


# Translate layer


def test_neighbouring_text_is_not_copied_into_an_element() -> None:
    element = Element(
        id="p2e4",
        kind="paragraph",
        text="(2013) 14 SCC 527 : [2013] SCR 293",
        english=(
            "Appeal allowed. The arrest took place in the early morning at "
            "the doorstep of the appellant. The High Court noted that no "
            "recovery memo was prepared. The seized sample must be linked "
            "with the tested sample. The appellant is not guilty. "
            "(2013) 14 SCC 527 : [2013] SCR 293"
        ),
    )
    reason = review_element(element)
    assert reason and "added text" in reason


def test_a_section_cue_does_not_lock_a_source_word() -> None:
    from extraction_review.translation.translate import LockedTerm, keep_locked_terms

    pages = [
        PageModel(
            page=1,
            elements=[
                Element(
                    id="p1e1",
                    kind="paragraph",
                    text="waakatlibasina kaani kilo 10 purammi. NDPS Act ki section 15.",
                )
            ],
        )
    ]
    kept = keep_locked_terms(
        [LockedTerm(source="kaani", english="poppy husk", cue="section 15")],
        pages,
        "Meitei",
    )
    assert kept == []
    kept = keep_locked_terms(
        [
            LockedTerm(
                source="kaani",
                english="opium",
                cue="kaani kilo 10 purammi",
            )
        ],
        pages,
        "Meitei",
    )
    assert [(term.source, term.english) for term in kept] == [("kaani", "opium")]


def test_repeated_english_word_is_flagged() -> None:
    element = Element(
        id="p1e1",
        kind="paragraph",
        text="Haaijabada, waarep loure",
        english="Held, held: there was no independent witness.",
    )
    reason = review_element(element)
    assert reason and "held" in reason.casefold()


def test_changed_case_number_is_flagged() -> None:
    element = Element(
        id="p1e1",
        kind="paragraph",
        text="Case No. 123 of 2024.",
        english="Case No. 999 of 2024.",
    )
    reason = review_element(element)
    assert reason and "999" in reason


def test_a_written_date_is_not_glued_into_a_new_number() -> None:
    element = Element(
        kind="paragraph",
        text="2011 წლის 29 დეკემბრის დღგ 20.52 და სულ 139.52",
        english="December 29, 2011, VAT 20.52 and total 139.52.",
    )
    assert review_element(element) is None


def test_section_list_is_the_same_numbers() -> None:
    element = Element(
        kind="paragraph",
        text="कलम ४२०,४०६,३४ व कलम ३.५.८,१३ आणि रु. 1,00,000",
        english="Sections 420, 406, 34 and Sections 3, 5, 8, 13 and Rs. 100000",
    )
    assert review_element(element) is None


def test_identifiers_must_survive_translation() -> None:
    element = Element(
        kind="paragraph",
        text="ელფოსტა crimeeow.pune@nic.in N251548246",
        english="Email crimeeow.pune@nic.in",
    )
    reason = review_element(element)
    assert reason and "n251548246" in reason


def test_table_shape_must_not_change() -> None:
    element = Element(kind="table", rows=[["a", "b"]], english_rows=[["a"]])
    assert "rows or cells" in (review_element(element) or "")


def test_indic_digits_become_western_digits() -> None:
    english = clean_english(
        "Mobile ९७६३५५८२१९ dated ०८/१०/२०२३ ![img-0.jpeg](img-0.jpeg)"
    )
    assert english == "Mobile 9763558219 dated 08/10/2023"
    element = Element(
        kind="paragraph", text="मो.नं. ९७६३५५८२१९ दिनांक ०८/१०/२०२३", english=english
    )
    assert review_element(element) is None


@pytest.mark.asyncio
async def test_translation_retries_with_feedback_then_omits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompts: list[str] = []

    async def _call(**kwargs: object):
        prompts.append(str(kwargs["user_content"]))
        return (
            TranslatedPage(
                elements=[
                    TranslatedElement(id="p1e1", english="<b>Summons</b>", rows=[]),
                    TranslatedElement(id="p1e2", english="C.R. No. 43/2021", rows=[]),
                ]
            ),
            LlmUsage(model="deepseek", calls=1),
            {},
        )

    monkeypatch.setattr(
        "extraction_review.translation.translate.call_openrouter_structured", _call
    )
    page = PageModel(
        page=1,
        elements=[
            Element(id="p1e1", kind="heading", text="<b>समजपत्र</b>"),
            Element(id="p1e2", kind="paragraph", text="गु.र.नं. ४२/२०२१"),
        ],
    )
    flagged, usage = await translate_page(page, model=DEEPSEEK_TRANSLATOR)
    assert len(prompts) == 2
    assert "p1e2" in prompts[1] and "p1e1" not in prompts[1].split("elements")[-1]
    assert [item.id for item in flagged] == ["p1e2"]
    assert page.elements[0].english == "<b>Summons</b>"
    assert page.elements[1].english is None
    assert usage.calls == 2


# Render


def test_only_a_marked_continuation_joins_the_next_page() -> None:
    pages = [
        PageModel(
            page=1,
            elements=[Element(kind="paragraph", text="मैं परीक्षा में")],
        ),
        PageModel(
            page=2,
            continues_previous=True,
            elements=[
                Element(kind="paragraph", text="70"),
                Element(kind="paragraph", text="अनुत्तीर्ण रहा।"),
                Element(kind="paragraph", text="यह मेरा दूसरा अवसर है।"),
            ],
        ),
        PageModel(
            page=3,
            continues_previous=False,
            elements=[Element(kind="paragraph", text="एक अलग पत्र है।")],
        ),
    ]
    apply_continuations(pages)
    assert pages[1].flows is True
    assert pages[0].elements[0].text == "मैं परीक्षा में अनुत्तीर्ण रहा।"
    assert [element.text for element in pages[1].elements] == ["यह मेरा दूसरा अवसर है।"]
    assert pages[2].flows is False
    assert pages[2].elements[0].text == "एक अलग पत्र है।"
    html = document_html(pages)
    assert 'class="page flow"' in html
    assert html.count('class="page"') == 2


def test_an_unfinished_sentence_stays_apart_when_the_page_is_a_new_paper() -> None:
    pages = [
        PageModel(page=1, elements=[Element(kind="paragraph", text="मैं परीक्षा में")]),
        PageModel(
            page=2,
            continues_previous=False,
            elements=[Element(kind="paragraph", text="नया पत्र।")],
        ),
    ]
    apply_continuations(pages)
    assert pages[1].flows is False
    assert pages[0].elements[0].text == "मैं परीक्षा में"
    assert pages[1].elements[0].text == "नया पत्र।"


@pytest.mark.asyncio
async def test_layout_asks_about_continuation_in_the_same_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []

    async def _call(**kwargs: object):
        seen.append(str(kwargs["user_content"][0]["text"]))  # type: ignore[index]
        return (
            _layout_out(
                {"kind": "paragraph", "text": "hello"},
                continues_previous="previous page" in seen[-1],
            ),
            LlmUsage(model="gemini"),
            {},
        )

    monkeypatch.setattr(
        "extraction_review.translation.layout.call_openrouter_structured", _call
    )
    first = SourcePage(
        page=1,
        width=595,
        height=842,
        reader="mistral-ocr",
        lines=[SourceLine(page=1, text="The order ends here", bbox=[72, 80, 400, 92])],
    )
    second = SourcePage(
        page=2,
        width=595,
        height=842,
        reader="mistral-ocr",
        lines=[SourceLine(page=2, text="and the next line.", bbox=[72, 80, 400, 92])],
    )
    pages, _usage, _rejected = await layout_pages([first, second], [b"a", b"b"])
    assert "Last lines of the previous page" not in seen[0]
    assert "Last lines of the previous page" in seen[1]
    assert "The order ends here" in seen[1]
    assert pages[0].continues_previous is False
    assert pages[1].continues_previous is True


def test_a_long_numbered_paragraph_is_not_a_hanging_list() -> None:
    page = PageModel(
        page=1,
        elements=[
            Element(
                kind="list_item",
                english=(
                    "1. Being aggrieved by the setting aside of the order of discharge "
                    "passed by the Special Court, the accused has filed this petition."
                ),
            )
        ],
    )
    html = document_html([page])
    assert '<span class="marker">' not in html
    assert "1. Being aggrieved" in html


def test_html_has_one_page_per_source_page_and_reference_styles() -> None:
    html = document_html(_translated_pages())
    assert html.count('<section class="page"') == 2
    assert '<table class="el label_value left lv">' in html
    assert "<b>N251548246</b>" in html
    assert '<hr class="rule">' in html
    assert "first-indent" in html
    assert '<a href="http://www.notary.ge">www.notary.ge</a>' in html
    assert "<b>(Ratna Sapkale)</b><br>Asst. Police Inspector" in html
    assert '<span class="marker">2.</span>' in html


def test_copy_uses_the_supreme_court_house_format() -> None:
    html = document_html(_translated_pages())
    assert "@page { size: A4; margin: 72.0pt 72.0pt 72.0pt 72.0pt; }" in html
    assert '"Times New Roman"' in html
    assert ".content { font-size: 12.0pt;" in html
    assert ".heading { font-size: 14.0pt; font-weight: bold;" in html
    assert ".footer_note { font-size: 10.0pt;" in html
    document = Document(io.BytesIO(render_docx(_translated_pages())))
    section = document.sections[0]
    assert {
        section.top_margin.pt,
        section.bottom_margin.pt,
        section.left_margin.pt,
        section.right_margin.pt,
    } == {72.0}
    assert document.styles["Normal"].font.name == "Times New Roman"
    assert document.styles["Normal"].font.size.pt == 12.0
    footer = next(p for p in document.paragraphs if p.text.startswith("Disclaimer"))
    assert footer.runs[0].font.size.pt == 10.0


def test_page_gets_only_the_glossary_entries_it_contains() -> None:
    note = glossary_note(
        ["महाराष्ट्र शासन", "नोंदणी क्र. ५७८/२००९"], language="Marathi"
    )
    assert "महाराष्ट्र शासन = GOVERNMENT OF MAHARASHTRA" in note
    assert "नोंदणी क्र. = Registration No." in note
    assert "Georgian" not in note and "ნოტარიუსი" not in note
    hindi = glossary_note(["नोंदणी क्र. ५७८/२००९"], language="Hindi")
    assert "Registration No." not in hindi
    assert glossary_note(["Plain English text"]) == ""
    prompt = page_user_prompt(
        [Element(id="p1e1", kind="paragraph", text="ნოტარიუსი შორენა")],
        source_language="Georgian",
    )
    assert "ნოტარიუსი = Notary" in prompt
    assert "Glossary" not in LEGAL_ENGLISH_PROMPT
    assert "vernacular gloss" in LEGAL_ENGLISH_PROMPT
    assert "official English text of a statute" in LEGAL_ENGLISH_PROMPT
    assert "Romanized Meitei is Meitei" in LEGAL_ENGLISH_PROMPT


def test_hindi_page_gets_official_glossary_terms() -> None:
    from extraction_review.translation.glossary import apply_official_english
    from extraction_review.translation.page_model import PageModel

    note = glossary_note(
        ["अंक सूची न्यायालय में दाखिल की गई। अंक सूची फिर से मांगी गई।"],
        language="Hindi",
    )
    assert note.count("अंक सूची = mark sheet") == 1
    assert "- अंक = " not in note
    assert "- सूची = " not in note
    punjabi = glossary_note(["ਉਸ ਦੀ ਅੰਕ ਸੂਚੀ ਅਦਾਲਤ ਵਿੱਚ ਦਾਖਲ ਕੀਤੀ ਗਈ।"], language="Punjabi")
    assert "mark sheet" not in punjabi
    page = PageModel(
        page=1,
        elements=[
            Element(
                id="p1e1",
                kind="paragraph",
                text="अंक सूची",
                english="mark list",
            )
        ],
    )
    apply_official_english([page], "Hindi")
    assert page.elements[0].english == "mark sheet"
    prompt = page_user_prompt(
        [Element(id="p1e1", kind="paragraph", text="अंक सूची")],
        source_language="Hindi",
    )
    assert "अंक सूची = mark sheet" in prompt


def test_organization_word_bank_overrides_public_english() -> None:
    from extraction_review.translation.glossary import glossary_note, save_wordbank_term

    save_wordbank_term(
        "अंक सूची",
        "marks register",
        language="Hindi",
        organization_id="org-alpha",
    )
    public = glossary_note(["अंक सूची"], language="Hindi")
    alpha = glossary_note(["अंक सूची"], language="Hindi", organization_id="org-alpha")
    beta = glossary_note(["अंक सूची"], language="Hindi", organization_id="org-beta")
    assert "अंक सूची = mark sheet" in public
    assert "अंक सूची = marks register" in alpha
    assert "marks register" not in beta
    assert "अंक सूची = mark sheet" in beta
    assert Path("src/extraction_review/translation/glossary.json").exists() is False


def test_saved_word_bank_change_is_used_on_the_next_match() -> None:
    from extraction_review.translation.glossary import glossary_note, save_wordbank_term

    save_wordbank_term(
        "अंक सूची",
        "marks register",
        language="Hindi",
        organization_id="org-save",
    )
    first = glossary_note(
        ["अंक सूची"], language="Hindi", organization_id="org-save"
    )
    assert "अंक सूची = marks register" in first
    save_wordbank_term(
        "अंक सूची",
        "mark sheet copy",
        language="Hindi",
        organization_id="org-save",
    )
    second = glossary_note(
        ["अंक सूची"], language="Hindi", organization_id="org-save"
    )
    assert "अंक सूची = mark sheet copy" in second
    assert "marks register" not in second


def test_the_whole_file_keeps_one_source_language() -> None:
    from extraction_review.translation.translate import document_language

    meitei = (
        "Waayel chatthariba waathok madudi waakatlibasina kaani kilo 10 purammi "
        "amasung mitna uhouba loinamak pulis ophisaar ngaktani haaina mot pi."
    )
    assert document_language([meitei]) == "Meitei"
    assert document_language(["याचिकाकर्ता के विद्वान अधिवक्ता"]) == "Hindi"
    assert (
        document_language(
            ["महाराष्ट्र शासन नोंदणी क्र. ५७८ आहे आणि अर्जदार यांची नोंदणी केलेली आहे."]
        )
        == "Marathi"
    )
    prompt = page_user_prompt(
        [Element(id="p1e1", kind="paragraph", text=meitei)],
        source_language="Meitei",
    )
    assert "source language of this whole file is Meitei" in prompt
    leftover = Element(
        id="p1e1",
        kind="paragraph",
        text=meitei,
        english="The appellant amasung the police.",
    )
    assert review_element(leftover, source_language="Meitei")
    translated = Element(
        id="p1e1",
        kind="paragraph",
        text=meitei,
        english="The appellant and the police witnesses only.",
    )
    assert review_element(translated, source_language="Meitei") is None
    from extraction_review.translation.translate import correct_indian_names

    assert "Indian courts" in LEGAL_ENGLISH_PROMPT
    from extraction_review.translation.translate import _VERIFY_PROMPT

    assert "official English judgment" in _VERIFY_PROMPT
    assert correct_indian_names("STATE OF UTTER PRADESH") == "STATE OF UTTAR PRADESH"
    assert correct_indian_names("State of Utter Pradesh") == "State of Uttar Pradesh"
    assert "same source word keeps one English reading" in LEGAL_ENGLISH_PROMPT
    assert "A cited provision does not rename" in LEGAL_ENGLISH_PROMPT
    assert "same source word keeps the same English" in _VERIFY_PROMPT


def test_whole_file_lock_is_sent_to_every_translation_batch() -> None:
    from extraction_review.translation.translate import (
        LockedTerm,
        keep_locked_terms,
        locked_term_problem,
    )

    pages = [
        PageModel(
            page=1,
            elements=[
                Element(
                    id="p1e1",
                    kind="paragraph",
                    text="waakatlibasina kaani kilo 10 purammi",
                )
            ],
        ),
        PageModel(
            page=2,
            elements=[
                Element(
                    id="p2e1",
                    kind="paragraph",
                    text="Kilo 10 gi kaani phaagatpa",
                )
            ],
        ),
    ]
    kept = keep_locked_terms(
        [
            LockedTerm(source="kaani", english="opium"),
            LockedTerm(source="missing-word", english="opium"),
        ],
        pages,
        "Meitei",
    )
    assert [(term.source, term.english) for term in kept] == [("kaani", "opium")]
    from extraction_review.translation.translate import (
        _VERIFY_PROMPT,
        document_source_text,
        sentence_windows,
    )

    assert "kaani" not in LEGAL_ENGLISH_PROMPT
    assert "kaani" not in _VERIFY_PROMPT
    assert "Read the whole sentence before writing its English" in LEGAL_ENGLISH_PROMPT
    windows = sentence_windows(pages)
    prompt = page_user_prompt(
        pages[1].elements,
        source_language="Meitei",
        document_context=document_source_text(pages),
        locked_terms=kept,
        windows=windows,
    )
    assert "kaani = opium" in prompt
    assert "waakatlibasina kaani kilo 10 purammi" in prompt
    assert "Kilo 10 gi kaani phaagatpa" in prompt
    assert "What this document is and what it says" in prompt
    assert windows["p2e1"]["paragraph_before"] == "waakatlibasina kaani kilo 10 purammi"
    assert "paragraph_before" in prompt
    assert "paragraph_after" in prompt or windows["p2e1"]["paragraph_after"] == ""
    missed = Element(
        id="p2e1",
        kind="paragraph",
        text="Kilo 10 gi kaani phaagatpa",
        english="Recovery of 10 kg of poppy husk.",
    )
    assert locked_term_problem(missed, kept)
    settled = Element(
        id="p2e1",
        kind="paragraph",
        text="Kilo 10 gi kaani phaagatpa",
        english="Recovery of 10 kg of opium.",
    )
    assert locked_term_problem(settled, kept) is None


def test_translator_reads_a_sentence_split_across_elements() -> None:
    from extraction_review.translation.translate import sentence_windows

    pages = [
        PageModel(
            page=1,
            elements=[
                Element(
                    id="p1e1",
                    kind="paragraph",
                    text="waakatlibadagi phaakhi haairiba potki sharuktugi",
                )
            ],
        ),
        PageModel(
            page=2,
            elements=[
                Element(
                    id="p2e1",
                    kind="paragraph",
                    text="mashaktu waayel chattharibana waaroishin oina puthoktri.",
                )
            ],
        ),
    ]
    windows = sentence_windows(pages)
    full = (
        "waakatlibadagi phaakhi haairiba potki sharuktugi "
        "mashaktu waayel chattharibana waaroishin oina puthoktri."
    )
    assert windows["p1e1"]["sentence"] == full
    assert windows["p2e1"]["sentence"] == full
    assert windows["p1e1"]["paragraph"] == full
    assert windows["p2e1"]["paragraph_before"] == (
        "waakatlibadagi phaakhi haairiba potki sharuktugi"
    )


def test_same_source_word_can_keep_two_senses_in_one_file() -> None:
    from extraction_review.translation.suggestions import filter_suggestions
    from extraction_review.translation.translate import (
        LockedTerm,
        TermSense,
        keep_locked_terms,
        locked_term_note,
        locked_term_problem,
    )

    pages = [
        PageModel(
            page=1,
            elements=[
                Element(
                    id="p1e1",
                    kind="paragraph",
                    text="waakatlibasina kaani kilo 10 purammi",
                    english="The appellant carried 10 kg of opium.",
                )
            ],
        ),
        PageModel(
            page=2,
            elements=[
                Element(
                    id="p2e1",
                    kind="paragraph",
                    text="Mahakna kaani loubukta tharak-i.",
                    english="He sowed cannabis in the field.",
                )
            ],
        ),
    ]
    kept = keep_locked_terms(
        [
            LockedTerm(
                source="kaani",
                senses=[
                    TermSense(english="opium", ids=["p1e1"], cue="10 kg seizure"),
                    TermSense(english="cannabis", ids=["p2e1"], cue="sown in the field"),
                ],
            )
        ],
        pages,
        "Meitei",
    )
    assert len(kept) == 1
    assert kept[0].english_for("p1e1") == "opium"
    assert kept[0].english_for("p2e1") == "cannabis"
    note = locked_term_note(kept)
    assert "p1e1 = opium" in note
    assert "p2e1 = cannabis" in note
    opium = pages[0].elements[0]
    cannabis = pages[1].elements[0]
    assert locked_term_problem(opium, kept) is None
    assert locked_term_problem(cannabis, kept) is None
    wrong = Element(
        id="p2e1",
        kind="paragraph",
        text="Mahakna kaani loubukta tharak-i.",
        english="He sowed opium in the field.",
    )
    assert locked_term_problem(wrong, kept)
    kept_open = filter_suggestions(
        [
            {
                "id": "p2e1",
                "page": 2,
                "sentence": "He sowed cannabis in the field.",
                "source_word": "kaani",
                "current": "cannabis",
                "alternatives": ["cannabis", "opium"],
                "reason": "substance",
                "legal_effect": "The substance can change the charge.",
            }
        ],
        pages,
        [
            LockedTerm(
                source="kaani",
                senses=[TermSense(english="opium", ids=["p1e1"])],
            )
        ],
    )
    assert len(kept_open) == 1
    assert kept_open[0].id == "p2e1"


@pytest.mark.asyncio
async def test_translate_pages_keeps_one_english_for_a_repeated_source_word(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from extraction_review.translation.translate import (
        DocumentBriefOut,
        LockedTerm,
        translate_pages,
    )

    prompts: list[str] = []
    models: list[str] = []

    async def _call(**kwargs: object):
        prompts.append(str(kwargs["user_content"]))
        models.append(getattr(kwargs["response_model"], "__name__", ""))
        if getattr(kwargs["response_model"], "__name__", "") == "DocumentBriefOut":
            return (
                DocumentBriefOut(
                    document="A criminal appeal about a 10 kg seizure.",
                    terms=[LockedTerm(source="kaani", english="opium")],
                ),
                LlmUsage(model="gemini", calls=1),
                {},
            )
        return (
            TranslatedPage(
                elements=[
                    TranslatedElement(
                        id="p1e1",
                        english="The appellant was carrying 10 kg of opium.",
                        rows=[],
                    ),
                    TranslatedElement(
                        id="p2e1",
                        english="On recovery of 10 kg of opium.",
                        rows=[],
                    ),
                ]
            ),
            LlmUsage(model="gemini", calls=1),
            {},
        )

    monkeypatch.setattr(
        "extraction_review.translation.translate.call_openrouter_structured", _call
    )
    pages = [
        PageModel(
            page=1,
            elements=[
                Element(
                    id="p1e1",
                    kind="paragraph",
                    text="waakatlibasina kaani kilo 10 purammi",
                )
            ],
        ),
        PageModel(
            page=2,
            elements=[
                Element(
                    id="p2e1",
                    kind="paragraph",
                    text="Kilo 10 gi kaani phaagatpa",
                )
            ],
        ),
    ]
    pages, flagged, usage, locked = await translate_pages(
        pages, model="google/gemini-3.8-flash", source_language="Meitei"
    )
    assert flagged == []
    assert [(term.source, term.english) for term in locked] == [("kaani", "opium")]
    assert "DocumentBriefOut" in models
    assert "opium" in (pages[0].elements[0].english or "")
    assert "opium" in (pages[1].elements[0].english or "")
    assert any("What this document is and what it says" in prompt for prompt in prompts)
    assert any("criminal appeal about a 10 kg seizure" in prompt for prompt in prompts)
    assert usage["calls"] >= 3


def test_verdict_filter_keeps_an_ambiguous_substance_and_drops_a_clear_section() -> None:
    from extraction_review.translation.suggestions import filter_suggestions

    pages = [
        PageModel(
            page=1,
            elements=[
                Element(
                    id="p1e3",
                    kind="paragraph",
                    text="Waakatlibasina kaani kilo 10 purammi.",
                    english="The appellant carried 10 kg of poppy straw.",
                ),
                Element(
                    id="p1e4",
                    kind="paragraph",
                    text="NDPS Act ki section 15 da.",
                    english="Under Section 15 of the NDPS Act.",
                ),
            ],
        )
    ]
    kept = filter_suggestions(
        [
            {
                "id": "p1e4",
                "page": 1,
                "sentence": "Under Section 15 of the NDPS Act.",
                "source_word": "15",
                "current": "15",
                "alternatives": ["15", "16"],
                "reason": "provision",
                "legal_effect": "A different section can change the charge.",
            },
            {
                "id": "p1e3",
                "page": 1,
                "sentence": "The appellant carried 10 kg of poppy straw.",
                "source_word": "kaani",
                "current": "poppy straw",
                "alternatives": ["opium", "poppy straw", "cannabis"],
                "reason": "substance",
                "legal_effect": "Opium, poppy straw, and cannabis are different substances.",
            },
            {
                "id": "p1e3",
                "page": 1,
                "sentence": "The appellant carried 10 kg of poppy straw.",
                "source_word": "10",
                "current": "10 kg",
                "alternatives": ["10 kg", "1 kg"],
                "reason": "quantity",
                "legal_effect": "A different quantity can change the punishment.",
            },
        ],
        pages,
    )
    assert len(kept) == 1
    suggestion = kept[0]
    assert suggestion.serial == 1
    assert suggestion.id == "p1e3"
    assert suggestion.source_word == "kaani"
    assert suggestion.current == "poppy straw"
    assert suggestion.alternatives == ["poppy straw", "opium", "cannabis"]
    assert suggestion.reason == "substance"
    assert "different substances" in suggestion.legal_effect
    assert not hasattr(suggestion, "longest")
    assert pages[0].elements[0].english == "The appellant carried 10 kg of poppy straw."
    from extraction_review.translation.suggestions import _SUGGEST_PROMPT
    from extraction_review.translation.translate import LockedTerm

    assert "the rest of the file settle one reading" in _SUGGEST_PROMPT
    assert "two different things in this PDF" in _SUGGEST_PROMPT
    assert "kaani" not in _SUGGEST_PROMPT
    assert "more than one controlled substance is a plausible reading, suggest that word" not in _SUGGEST_PROMPT
    dropped = filter_suggestions(
        [
            {
                "id": "p1e3",
                "page": 1,
                "sentence": "The appellant carried 10 kg of poppy straw.",
                "source_word": "kaani",
                "current": "poppy straw",
                "alternatives": ["opium", "poppy straw", "cannabis"],
                "reason": "substance",
                "legal_effect": "Opium, poppy straw, and cannabis are different substances.",
            }
        ],
        pages,
        [LockedTerm(source="kaani", english="opium")],
    )
    assert dropped == []


def test_verdict_filter_keeps_every_outcome_changing_kind() -> None:
    from extraction_review.translation.suggestions import filter_suggestions

    pages = [
        PageModel(
            page=1,
            elements=[
                Element(
                    id="p1e1",
                    kind="paragraph",
                    text="Mahakna pot adu nakanda phanglammi.",
                    english="He was found near the article.",
                ),
                Element(
                    id="p1e2",
                    kind="paragraph",
                    text="Mahakna pot adu khangdana purammi.",
                    english="He carried the article.",
                ),
                Element(
                    id="p1e3",
                    kind="paragraph",
                    text="Mahakna pot adu thajade.",
                    english="He possessed the article.",
                ),
                Element(
                    id="p1e4",
                    kind="paragraph",
                    text="Mitna uhouba aduna hairi.",
                    english="The witness said so.",
                ),
            ],
        )
    ]
    kept = filter_suggestions(
        [
            {
                "id": "p1e1",
                "page": 1,
                "sentence": "He was found near the article.",
                "source_word": "nakanda",
                "current": "found near",
                "alternatives": ["found near", "in possession of"],
                "reason": "possession",
                "legal_effect": "Found near is not the same allegation as possession.",
            },
            {
                "id": "p1e2",
                "page": 1,
                "sentence": "He carried the article.",
                "source_word": "khangdana",
                "current": "carried",
                "alternatives": ["carried", "knowingly carried"],
                "reason": "knowledge",
                "legal_effect": "Knowledge can change liability.",
            },
            {
                "id": "p1e3",
                "page": 1,
                "sentence": "He possessed the article.",
                "source_word": "thajade",
                "current": "possessed",
                "alternatives": ["possessed", "did not possess"],
                "reason": "negation",
                "legal_effect": "A negation can reverse the allegation.",
            },
            {
                "id": "p1e4",
                "page": 1,
                "sentence": "The witness said so.",
                "source_word": "Mitna uhouba",
                "current": "witness",
                "alternatives": ["witness", "accused"],
                "reason": "identity",
                "legal_effect": "The role of the person can change the case.",
            },
            {
                "id": "p1e2",
                "page": 1,
                "sentence": "He carried the article.",
                "source_word": "purammi",
                "current": "carried",
                "alternatives": ["carried", "cultivated", "transported"],
                "reason": "action",
                "legal_effect": "The alleged action can change the offence.",
            },
        ],
        pages,
    )
    assert [item.reason for item in kept] == [
        "possession",
        "knowledge",
        "negation",
        "identity",
        "action",
    ]
    assert [item.serial for item in kept] == [1, 2, 3, 4, 5]
    assert all(item.legal_effect for item in kept)


def test_verdict_filter_keeps_two_suggestions_in_the_same_category() -> None:
    from extraction_review.translation.suggestions import filter_suggestions

    pages = [
        PageModel(
            page=1,
            elements=[
                Element(
                    id="p1e1",
                    kind="paragraph",
                    text="Mahakki adhikar lei haaina hairi.",
                    english="He is entitled to the relief.",
                ),
                Element(
                    id="p1e2",
                    kind="paragraph",
                    text="Waakat adu loukhattuna thamkhi.",
                    english="The petition was admitted.",
                ),
            ],
        )
    ]
    kept = filter_suggestions(
        [
            {
                "id": "p1e1",
                "page": 1,
                "sentence": "He is entitled to the relief.",
                "source_word": "adhikar lei",
                "current": "entitled",
                "alternatives": ["entitled", "liable"],
                "reason": "rights",
                "legal_effect": "A right and a liability are legally different.",
            },
            {
                "id": "p1e1",
                "page": 1,
                "sentence": "He is entitled to the relief.",
                "source_word": "hairi",
                "current": "relief",
                "alternatives": ["relief", "compensation"],
                "reason": "rights",
                "legal_effect": "The claimed right can change the remedy.",
            },
            {
                "id": "p1e2",
                "page": 1,
                "sentence": "The petition was admitted.",
                "source_word": "loukhattuna",
                "current": "admitted",
                "alternatives": ["admitted", "dismissed"],
                "reason": "procedure",
                "legal_effect": "Admission and dismissal are different court actions.",
            },
        ],
        pages,
    )
    assert [item.reason for item in kept] == ["rights", "rights", "procedure"]
    assert [item.serial for item in kept] == [1, 2, 3]


def test_verdict_call_collects_every_kind_of_open_word() -> None:
    from extraction_review.translation.suggestions import (
        SuggestionDraft,
        SuggestionsOut,
        drafts_from_output,
    )

    out = SuggestionsOut(
        suggestions=[
            SuggestionDraft(
                id="p1e4",
                page=1,
                sentence="He was found near the article.",
                source_word="nakanda",
                current="found near",
                alternatives=["found near", "in possession of"],
                reason="possession",
                legal_effect="Found near is not possession.",
            ),
            SuggestionDraft(
                id="p1e1",
                page=1,
                sentence="The sample was a narcotic drug.",
                source_word="mayaai kaaba potlam",
                current="narcotic drug",
                alternatives=["narcotic drug", "psychotropic substance"],
                reason="substance",
                legal_effect="The class of substance can change the charge.",
            ),
            SuggestionDraft(
                id="p1e2",
                page=1,
                sentence="He carried the article.",
                source_word="purammi",
                current="carried",
                alternatives=["carried", "possessed"],
                reason="action",
                legal_effect="The alleged action can change the offence.",
            ),
            SuggestionDraft(
                id="p1e3",
                page=1,
                sentence="The burden does not shift at once.",
                source_word="yaaroi",
                current="does not shift",
                alternatives=["does not shift", "shifts"],
                reason="negation",
                legal_effect="A reversed burden can change the outcome.",
            ),
        ]
    )
    drafts = drafts_from_output(out)
    assert [item.reason for item in drafts] == [
        "possession",
        "substance",
        "action",
        "negation",
    ]
    assert [item.source_word for item in drafts] == [
        "nakanda",
        "mayaai kaaba potlam",
        "purammi",
        "yaaroi",
    ]


def test_handwriting_keeps_only_words_two_reads_agree_on() -> None:
    assert consensus(["के.डी.आर.", "के.डी.आर."]) == ("के.डी.आर.", True)
    assert consensus(["“गृहनिर्माण संस्था”", "गृहनिर्माण संस्था"]) == ("“गृहनिर्माण संस्था”", True)
    assert consensus(["मालकी हक्क संस्था", "मालकीहक्क संस्था."]) == ("मालकी हक्क संस्था", True)
    assert consensus(["भाडेकरु को. ऑप. संस्था", "भाडेकरू को-ओप संस्था"]) == (
        "भाडेकरु को. ऑप. संस्था",
        True,
    )
    assert consensus(["भाडेकरु मालकी हक्क", "भाडेकरू मालकीहक्क", "पारस मालकी"]) == (
        "भाडेकरु मालकी हक्क",
        True,
    )
    text, agreed = consensus(
        [
            "डीडीआर/एसएनडी/अन्कुसली/५७८/२००९",
            "ओव्हिडी/एसटी/अन्कुरस्ली/५७८/२००९",
            "ओजीडी/ओजीडी/अमरावती/५७८/२००९",
        ]
    )
    assert (text, agreed) == ("[illegible]/[illegible]/[illegible]/५७८/२००९", False)
    text, agreed = consensus(
        ["नागेश को. ऑप. सोसायटी", "गिरीश को. ऑप. सोसायटी", "कागजी को. ऑप. सोसायटी"]
    )
    assert (text, agreed) == ("[illegible] को. ऑप. सोसायटी", False)


def test_agreed_fills_become_layout_hints() -> None:
    fills = [
        Fill(label="स्थळ", text="औरंगाबाद", reads=["औरंगाबाद", "औरंगाबाद"], agreed=True),
        Fill(
            label="नोंदणी क्र.",
            text="[illegible]/५७८/२००९",
            reads=["अ/५७८/२००९", "ब/५७८/२००९", "क/५७८/२००९"],
            agreed=False,
        ),
    ]
    note = fills_note(fills)
    assert '- after "स्थळ": औरंगाबाद' in note
    assert "[illegible]/५७८/२००९" in note
    assert unagreed(fills) == [
        "handwriting after 'नोंदणी क्र.': अ/५७८/२००९ | ब/५७८/२००९ | क/५७८/२००९"
    ]
    source = SourcePage(page=1, width=595, height=842, reader="tesseract")
    text = layout_user_content(source, b"jpeg", hints=note)[0]["text"]
    assert "Handwritten fills" in text


def test_copy_ends_with_the_true_translated_copy_line() -> None:
    pages = add_true_copy_line(_translated_pages())
    assert TRUE_COPY_LINE not in document_html(pages)
    document = Document(io.BytesIO(render_docx(pages)))
    footer = document.sections[-1].footer.paragraphs[0]
    assert footer.text == TRUE_COPY_LINE
    assert footer.runs[0].bold is True
    assert all(paragraph.text != TRUE_COPY_LINE for paragraph in document.paragraphs)


def test_typed_copy_line_replaces_the_translated_line() -> None:
    pages = add_true_copy_line(_translated_pages(), translated=False)
    document = Document(io.BytesIO(render_docx(pages)))
    footer = document.sections[-1].footer.paragraphs[0]
    assert footer.text == TRUE_TYPED_LINE
    stamped = pymupdf.open(stream=story_pdf(pages), filetype="pdf")
    assert stamped[-1].search_for(TRUE_TYPED_LINE)
    assert not stamped[-1].search_for(TRUE_COPY_LINE)
    stamped.close()


def test_true_copy_stays_inside_the_last_page_margin() -> None:
    sentence = "The court recorded the evidence and heard both sides on this point. "
    body = [
        PageModel(
            page=1,
            elements=[
                Element(id=f"p1e{index}", kind="paragraph", english=sentence)
                for index in range(1, 48)
            ],
        )
    ]
    plain = pymupdf.open(stream=story_pdf(body), filetype="pdf")
    stamped = pymupdf.open(stream=story_pdf(add_true_copy_line(body)), filetype="pdf")
    assert stamped.page_count == plain.page_count
    hits = stamped[-1].search_for(TRUE_COPY_LINE)
    assert hits
    assert hits[0].y0 >= PAGE_HEIGHT_PT - MARGIN_BOTTOM_PT
    plain.close()
    stamped.close()


def test_bullets_and_lettered_points_keep_their_marker() -> None:
    page = PageModel(
        page=1,
        elements=[
            Element(kind="list_item", english="• Copy of the FIR"),
            Element(kind="list_item", english="(a) the first prayer"),
        ],
    )
    html = document_html([page])
    assert '<span class="marker">•</span>' in html
    assert '<span class="marker">(a)</span>' in html


def test_html_escapes_model_text() -> None:
    page = PageModel(
        page=1, elements=[Element(kind="paragraph", english="<script>x</script> A & B")]
    )
    html = document_html([page])
    assert "<script>x" not in html
    assert "A &amp; B" in html


def test_docx_has_label_table_bold_values_and_page_breaks() -> None:
    document = Document(io.BytesIO(render_docx(_translated_pages())))
    table = document.tables[0]
    assert table.cell(0, 1).text == "N251548246"
    assert table.cell(0, 1).paragraphs[0].runs[0].bold is True
    xml = document.element.xml
    assert xml.count('w:type="page"') == 1
    texts = [paragraph.text for paragraph in document.paragraphs]
    assert "2.\tHeard Shri Uljhan Singh Bind." in texts
    assert any(text.startswith("(Ratna Sapkale)") for text in texts)


def test_story_fallback_keeps_pages_and_leaves_out_omitted_text() -> None:
    pages = _translated_pages()
    pages[0].elements[3].english = None
    pdf = story_pdf(pages)
    opened = pymupdf.open(stream=pdf, filetype="pdf")
    try:
        assert opened.page_count == 2
        assert "N251548246" in opened[0].get_text()
        assert "114" not in opened[0].get_text()
        assert "Heard" in opened[1].get_text()
    finally:
        opened.close()


# Readers kept for the fallback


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


def test_both_tiers_read_scans_with_mistral() -> None:
    for tier in ("low", "high"):
        assert select_reader(True, tier) == MISTRAL_OCR_ENGINE
        assert select_reader_model(True, tier) == MISTRAL_OCR_FORMAT_MODEL
    assert select_reader(False, "high") == "pymupdf"


def test_low_scan_request_uses_mistral_ocr() -> None:
    body = mistral_ocr_body(b"%PDF-1.4")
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


@pytest.mark.parametrize(
    ("osd", "expected"),
    [
        ("Script: Tamil\nScript confidence: 11.20\n", "Tamil"),
        ("Script: Arabic\nScript confidence: 1.49\n", ""),
    ],
)
def test_scan_script_needs_confident_osd(osd: str, expected: str) -> None:
    document = pymupdf.open()
    document.new_page()
    with (
        patch(
            "extraction_review.translation.readers._installed_langs",
            return_value={"osd"},
        ),
        patch("extraction_review.translation.readers._ocr_page", return_value=osd),
    ):
        assert _pdf_script(document.tobytes()) == expected


def test_scan_words_of_every_indian_script_are_kept() -> None:
    header = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"
    words = ["மனுதாரர்", "పిటిషనర్", "আবেদনকারী", "ਪਟੀਸ਼ਨਰ", "درخواست"]
    rows = [
        f"5\t1\t1\t1\t{line}\t1\t100\t{100 + line * 60}\t300\t40\t88\t{word}"
        for line, word in enumerate(words, start=1)
    ]
    blocks = blocks_from_ocr_tsv(
        "\n".join([header, *rows]), page=1, page_width=595, scale=2.0
    )
    text = " ".join(block.source for block in blocks)
    assert all(word in text for word in words)


def test_digits_of_every_indian_script_become_western() -> None:
    assert indic_to_western("\uabf1\uabf2 \u1c53\u1c54 \u0be7\u0be8") == "12 34 12"


def test_filing_parse_languages_stay_english_and_hindi() -> None:
    config = json.loads(
        (Path(__file__).resolve().parents[1] / "configs/config.json").read_text()
    )
    languages = config["parse"]["processing_options"]["ocr_parameters"]["languages"]
    assert languages == ["en", "hi"]


# Workflow


async def _finish(event: TranslationEvent):
    handler = workflow.run(start_event=event)
    async for _event in handler.stream_events():
        pass
    return await handler


def _patch_pipeline(
    monkeypatch: pytest.MonkeyPatch, *, reader: str, seen: list[str]
) -> None:
    pdf = _typed_pdf()

    async def _download(_url: str, **_kwargs: object) -> bytes:
        return pdf

    async def _read(
        pdf: bytes,
        *,
        model_tier: str,
    ):
        del pdf
        seen.append(f"read:{model_tier}")
        return MagicMock(
            pages=[_source("Case No. 123 of 2024.")],
            reader=reader,
            reader_model=reader,
            usage=LlmUsage(model=reader),
            reader_pages=1,
            from_text_layer=reader == "pymupdf",
            ocr_pages=[reader != "pymupdf"],
        )

    async def _fills(pdf: bytes, images, *, skip=None):
        del skip
        seen.append("handwriting")
        return [[] for _ in images], LlmUsage(model="handwriting")

    async def _layout(sources, images, *, hints=None):
        assert len(images) == len(sources)
        assert hints is None or len(hints) == len(images)
        seen.append("layout")
        return _translated_pages(), LlmUsage(model=GEMINI_TRANSLATOR), {}

    async def _translate(pages, *, model: str, source_language=None):
        del source_language
        seen.append(model)
        return pages, [], {"calls": 1, "cost_usd": None}, []

    async def _suggestions(
        pages, *, model: str, source_language=None, locked_terms=None
    ):
        del pages, model, source_language, locked_terms
        return [], LlmUsage(model="suggestions")

    async def _render(pages):
        return story_pdf(pages), "pymupdf-story"

    async def _review(pages, images):
        seen.append("review")
        return {}, LlmUsage(model=GEMINI_TRANSLATOR)

    prefix = "extraction_review.translation.workflow."
    monkeypatch.setattr(prefix + "download_remote_pdf", _download)
    monkeypatch.setattr(prefix + "read_source_pages", _read)
    monkeypatch.setattr(prefix + "read_fills", _fills)
    monkeypatch.setattr(prefix + "layout_pages", _layout)
    monkeypatch.setattr(prefix + "translate_pages", _translate)
    monkeypatch.setattr(prefix + "find_verdict_suggestions", _suggestions)
    monkeypatch.setattr(prefix + "render_pdf", _render)
    monkeypatch.setattr(prefix + "visual_review", _review)


@pytest.mark.asyncio
async def test_typed_low_selects_deepseek(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []
    _patch_pipeline(monkeypatch, reader="pymupdf", seen=seen)
    result = await _finish(
        TranslationEvent(
            model_tier="low",
            download_url="https://example.com/petition.pdf",
            organization_id="org-1",
            translation_id="tr-1",
            user_id="user-1",
        )
    )
    assert seen == ["read:low", DEEPSEEK_TRANSLATOR]
    assert result.reader == "pymupdf"
    assert result.translator == DEEPSEEK_TRANSLATOR
    assert result.page_count == 1
    assert result.block_count == 1
    assert result.renderer == "pymupdf-story"


@pytest.mark.asyncio
async def test_scan_high_writes_the_rendered_pdf_without_review(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []
    _patch_pipeline(monkeypatch, reader="google-cloud-vision", seen=seen)
    rendered: dict[str, bytes] = {}
    uploaded: dict[str, bytes] = {}
    review_fields: list[object] = []

    async def _render(pages):
        pdf = story_pdf(pages)
        rendered["pdf"] = pdf
        return pdf, "pymupdf-story"

    def _upload_bytes(step: str, body: bytes, **_kwargs: object):
        if step == "translation_pdf":
            uploaded["pdf"] = body

    def _upload_json(step: str, payload: dict, **_kwargs: object):
        if step == "translation_review":
            review_fields.append(payload.get("visual_review"))

    prefix = "extraction_review.translation.workflow."
    monkeypatch.setattr(prefix + "render_pdf", _render)
    monkeypatch.setattr(prefix + "upload_step_bytes", _upload_bytes)
    monkeypatch.setattr(prefix + "upload_step_json", _upload_json)
    result = await _finish(
        TranslationEvent(
            model_tier="high",
            download_url="https://example.com/scan.pdf",
            organization_id="org-1",
            translation_id="tr-1",
            user_id="user-1",
        )
    )
    assert seen == [
        "read:high",
        "handwriting",
        "layout",
        GEMINI_TRANSLATOR,
    ]
    assert "review" not in seen
    assert result.reader == "google-cloud-vision"
    assert result.translator == GEMINI_TRANSLATOR
    assert uploaded["pdf"] == rendered["pdf"]
    assert review_fields == [{}]
    assert "review_cost_usd" not in result.usage


@pytest.mark.asyncio
async def test_worker_accepts_translation_kind() -> None:
    message = {
        "job_id": "job-translation",
        "kind": "translation",
        "event": {
            "model_tier": "low",
            "download_url": "https://example.com/petition.pdf",
            "organization_id": "org-1",
            "translation_id": "tr-1",
            "user_id": "user-1",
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
