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
from extraction_review.translation.blocks import NoTextLayerError
from extraction_review.translation.docx_render import render_docx
from extraction_review.translation.glossary import glossary_note
from extraction_review.translation.handwriting import (
    Fill,
    consensus,
    fills_note,
    unagreed,
)
from extraction_review.translation.html_render import document_html
from extraction_review.translation.layout import (
    fidelity_problems,
    layout_page,
    layout_user_content,
    page_from_layout,
    page_from_lines,
    sanitize_inline,
)
from extraction_review.translation.models import (
    DEEPSEEK_TRANSLATOR,
    GEMINI_TRANSLATOR,
    MISTRAL_OCR_ENGINE,
    MISTRAL_OCR_FORMAT_MODEL,
    SARVAM_PARSE_READER,
    Block,
    select_reader,
    select_reader_model,
)
from extraction_review.translation.page_model import (
    TRUE_COPY_LINE,
    Element,
    LayoutElementOut,
    LayoutPageOut,
    PageModel,
    SourceLine,
    SourcePage,
    add_true_copy_line,
)
from extraction_review.translation.readers import (
    _pdf_script,
    blocks_from_mistral_payload,
    blocks_from_ocr_tsv,
    blocks_from_sarvam_payload,
    mistral_ocr_body,
    sarvam_form,
)
from extraction_review.translation.render import story_pdf
from extraction_review.translation.sources import read_source_pages
from extraction_review.translation.translate import (
    LEGAL_ENGLISH_PROMPT,
    TranslatedElement,
    TranslatedPage,
    clean_english,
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


def _layout_out(*elements: dict) -> LayoutPageOut:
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
async def test_typed_pdf_reads_its_text_layer_for_free() -> None:
    read = await read_source_pages(
        _typed_pdf(), handwritten_or_scanned=False, model_tier="low"
    )
    assert read.reader == "pymupdf"
    assert read.from_text_layer is True
    texts = [line.text for line in read.pages[0].lines]
    assert texts[0] == "IN THE SUPREME COURT"
    assert "1. The petitioner states the facts." in texts


@pytest.mark.asyncio
async def test_unmarked_noisy_text_layer_is_not_sent_to_ocr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("OCR was called")

    monkeypatch.setattr(
        "extraction_review.translation.sources.vision_page_lines", _forbidden
    )
    monkeypatch.setattr(
        "extraction_review.translation.sources.read_scanned_blocks", _forbidden
    )
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 80), "Deed of alteration ^ ^ ^ ^ ^ " * 12, fontsize=11)
    pdf = document.tobytes()
    document.close()
    read = await read_source_pages(pdf, handwritten_or_scanned=False, model_tier="low")
    assert read.reader == "pymupdf"
    assert read.from_text_layer is True
    assert "Deed of alteration" in read.pages[0].lines[0].text


@pytest.mark.asyncio
async def test_typed_pdf_without_text_names_the_flag() -> None:
    with pytest.raises(NoTextLayerError, match="handwritten_or_scanned"):
        await read_source_pages(
            _blank_pdf(), handwritten_or_scanned=False, model_tier="low"
        )


@pytest.mark.asyncio
async def test_scan_falls_back_to_the_tier_reader_when_vision_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _vision(*_args: object, **_kwargs: object):
        raise VisionUnavailableError("Cloud Vision 403")

    async def _scan(pdf: bytes, *, model_tier: str, source_language=None, client=None):
        del pdf, source_language, client
        assert model_tier == "low"
        block = Block(id="b1", page=1, type="paragraph", source="गु.र.नं. ४२/२०२१")
        return [block], 1, LlmUsage(model="mistral")

    monkeypatch.setattr(
        "extraction_review.translation.sources.vision_page_lines", _vision
    )
    monkeypatch.setattr(
        "extraction_review.translation.sources.read_scanned_blocks", _scan
    )
    read = await read_source_pages(
        _typed_pdf(), handwritten_or_scanned=True, model_tier="low"
    )
    assert read.reader == MISTRAL_OCR_ENGINE
    assert read.pages[0].lines[0].text == "गु.र.नं. ४२/२०२१"


# Layout layer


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
    note = glossary_note(["महाराष्ट्र शासन", "नोंदणी क्र. ५७८/२००९"])
    assert "महाराष्ट्र शासन = GOVERNMENT OF MAHARASHTRA" in note
    assert "नोंदणी क्र. = Registration No." in note
    assert "Georgian" not in note and "ნოტარიუსი" not in note
    assert glossary_note(["Plain English text"]) == ""
    prompt = page_user_prompt(
        [Element(id="p1e1", kind="paragraph", text="ნოტარიუსი შორენა")]
    )
    assert "ნოტარიუსი = Notary" in prompt
    assert "Glossary" not in LEGAL_ENGLISH_PROMPT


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
    html = document_html(pages)
    assert html.rindex(TRUE_COPY_LINE) > html.rindex("Disclaimer")
    document = Document(io.BytesIO(render_docx(pages)))
    last = [p for p in document.paragraphs if p.text.strip()][-1]
    assert last.text == TRUE_COPY_LINE
    assert last.runs[0].bold is True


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
    assert form["language"] == "od-IN"
    assert sarvam_form("Santali")["language"] == "sat-IN"
    assert sarvam_form("kok")["language"] == "kok-IN"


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
        handwritten_or_scanned: bool,
        model_tier: str,
        source_language=None,
    ):
        del pdf, source_language
        seen.append(f"read:{model_tier}:{handwritten_or_scanned}")
        return MagicMock(
            pages=[_source("Case No. 123 of 2024.")],
            reader=reader,
            reader_model=reader,
            usage=LlmUsage(model=reader),
            reader_pages=1,
        )

    async def _fills(pdf: bytes, images):
        seen.append("handwriting")
        return [[] for _ in images], LlmUsage(model="handwriting")

    async def _layout(sources, images, *, hints=None):
        assert len(images) == len(sources)
        assert hints is None or len(hints) == len(images)
        seen.append("layout")
        return _translated_pages(), LlmUsage(model=GEMINI_TRANSLATOR), {}

    async def _translate(pages, *, model: str):
        seen.append(model)
        return pages, [], {"calls": 1, "cost_usd": None}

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
    monkeypatch.setattr(prefix + "render_pdf", _render)
    monkeypatch.setattr(prefix + "visual_review", _review)


@pytest.mark.asyncio
async def test_typed_low_selects_deepseek_and_caches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_translation_cache()
    seen: list[str] = []
    _patch_pipeline(monkeypatch, reader="pymupdf", seen=seen)
    event = TranslationEvent(
        model_tier="low",
        handwritten_or_scanned=False,
        download_url="https://example.com/petition.pdf",
    )
    first = await _finish(event)
    second = await _finish(event)
    assert seen == ["read:low:False", "layout", DEEPSEEK_TRANSLATOR]
    assert first.reader == "pymupdf"
    assert first.translator == DEEPSEEK_TRANSLATOR
    assert first.page_count == 2
    assert first.block_count == 7
    assert first.renderer == "pymupdf-story"
    assert first.cached is False
    assert second.cached is True
    assert second.translator == DEEPSEEK_TRANSLATOR


@pytest.mark.asyncio
async def test_scan_high_selects_gemini_and_reviews_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_translation_cache()
    seen: list[str] = []
    _patch_pipeline(monkeypatch, reader="google-cloud-vision", seen=seen)
    result = await _finish(
        TranslationEvent(
            model_tier="high",
            handwritten_or_scanned=True,
            download_url="https://example.com/scan.pdf",
        )
    )
    assert seen == [
        "read:high:True",
        "handwriting",
        "layout",
        GEMINI_TRANSLATOR,
        "review",
    ]
    assert result.reader == "google-cloud-vision"
    assert result.translator == GEMINI_TRANSLATOR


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
