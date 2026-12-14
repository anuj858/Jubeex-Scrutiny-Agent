"""split-weave keeps each request PDF name on the pages cut from that PDF."""

from __future__ import annotations

import pymupdf
import pytest
from fastapi.testclient import TestClient

from extraction_review.api import JOBS, app
from extraction_review.queue import queue_kind
from extraction_review.sequence_db import (
    SequenceSlot,
    build_slot_description,
    fill_missing_descriptions,
)
from extraction_review.split_weave import SidePair as Pair
from extraction_review.split_weave import (
    SplitCall,
    SplitWeaveDocument,
    SplitWeaveEvent,
    catalog_split_config,
    classify_text,
    default_splitter,
    run_split_weave,
)


def _pdf(pages: int = 3, mark: str = "page") -> bytes:
    document = pymupdf.open()
    try:
        for index in range(pages):
            page = document.new_page()
            page.insert_text((72, 72), f"{mark}-{index}")
        return document.tobytes()
    finally:
        document.close()


def _event(documents: list[SplitWeaveDocument], **overrides: object) -> SplitWeaveEvent:
    payload = {
        "organization_id": "org",
        "workspace_id": "ws",
        "user_id": "user",
        "new_court_type": "sci",
        "new_filing_type": "SLP_CIVIL",
        "old_court_type": "bombay_high_court",
        "old_filing_type": "FIRST_APPEAL",
        "custom_sequence": False,
        "documents": documents,
    }
    payload.update(overrides)
    return SplitWeaveEvent.model_validate(payload)


def _doc(name: str, document_id: str) -> SplitWeaveDocument:
    return SplitWeaveDocument(
        name=name,
        document_id=document_id,
        download_url=f"https://storage.example/{document_id}.pdf",
    )


class _Slots:
    def __init__(self) -> None:
        self.rows = [
            SequenceSlot("Order", 1, ""),
            SequenceSlot("Index", 2, "kept"),
        ]
        self.saves: list[str] = []

    def load(
        self, workspace_id: str, court_type: str, filing_type: str
    ) -> list[SequenceSlot]:
        return list(self.rows)

    def save(
        self,
        workspace_id: str,
        court_type: str,
        filing_type: str,
        doc_name: str,
        description: str,
    ) -> None:
        self.saves.append(doc_name)
        self.rows = [
            SequenceSlot(
                slot.doc_name,
                slot.sort_order,
                description if slot.doc_name == doc_name else slot.description,
            )
            for slot in self.rows
        ]


def _pages(part: dict) -> set[int]:
    found: set[int] = set()
    for span in part["page_span"]:
        found.update(range(span["start"], span["end"] + 1))
    return found


def test_filename_does_not_choose_the_side() -> None:
    new_pair = Pair("new", "sci", "SLP_CIVIL")
    old_pair = Pair("old", "bombay_high_court", "FIRST_APPEAL")
    slp = classify_text(
        "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION (CIVIL)",
        new_pair=new_pair,
        old_pair=old_pair,
    )
    appeal = classify_text(
        "IN THE BOMBAY HIGH COURT\nFIRST APPEAL",
        new_pair=new_pair,
        old_pair=old_pair,
    )
    assert slp.side == "new" and slp.exhibit is None
    assert appeal.side == "old"


def test_both_captions_and_exhibits() -> None:
    new_pair = Pair("new", "sci", "SLP_CIVIL")
    old_pair = Pair("old", "bombay_high_court", "FIRST_APPEAL")
    both = (
        "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION (CIVIL)\n"
        "IN THE BOMBAY HIGH COURT\nFIRST APPEAL"
    )
    assert classify_text(both, new_pair=new_pair, old_pair=old_pair).side == "unknown"
    chat = classify_text("WhatsApp chat export", new_pair=new_pair, old_pair=old_pair)
    assert chat.side == "new" and chat.exhibit == "whatsapp"
    mailed = classify_text(
        "From: aor@example.com\nSubject: papers",
        new_pair=new_pair,
        old_pair=old_pair,
    )
    assert mailed.exhibit == "email"
    photo = classify_text("", new_pair=new_pair, old_pair=old_pair, image_pages=True)
    assert photo.exhibit == "photo"
    caption = classify_text(
        "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION (CIVIL)\nWhatsApp",
        new_pair=new_pair,
        old_pair=old_pair,
        image_pages=True,
    )
    assert caption.side == "new" and caption.exhibit is None


def test_description_is_written_once() -> None:
    example = catalog_split_config().categories[0].description or ""
    saved: list[str] = []

    def save(doc_name: str, description: str) -> None:
        saved.append(description)
        assert "IDENTITY:" in description
        assert "Order" in description
        assert example[:40] in description

    once = fill_missing_descriptions(
        [SequenceSlot("Order", 1, ""), SequenceSlot("Index", 2, "kept")],
        court_type="bombay_high_court",
        filing_type="FIRST_APPEAL",
        example=example,
        save=save,
    )
    assert len(saved) == 1
    again = fill_missing_descriptions(
        once,
        court_type="bombay_high_court",
        filing_type="FIRST_APPEAL",
        example=example,
        save=save,
    )
    assert len(saved) == 1
    assert again[1].description == "kept"
    assert "IDENTITY:" in build_slot_description("Order", "sci", "SLP_CIVIL", example)


@pytest.mark.asyncio
async def test_parts_keep_the_request_pdf_name() -> None:
    slots = _Slots()
    calls: list[SplitCall] = []
    pdfs = {
        "new-id": _pdf(3, "new"),
        "old-id": _pdf(2, "old"),
        "chat-id": _pdf(4, "chat"),
        "mail-id": _pdf(1, "mail"),
        "mystery-id": _pdf(6, "mystery"),
        "same-a": _pdf(2, "same-a"),
        "same-b": _pdf(2, "same-b"),
    }
    texts = {
        "new-id": "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION (CIVIL)",
        "old-id": "IN THE BOMBAY HIGH COURT\nFIRST APPEAL",
        "chat-id": "WhatsApp messages",
        "mail-id": "From: a@b.com\nSubject: photos",
        "mystery-id": "a grocery list",
        "same-a": "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION (CIVIL)",
        "same-b": "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION (CIVIL)",
    }

    async def load_pdf(document: SplitWeaveDocument) -> bytes:
        if document.document_id == "broken-id":
            raise RuntimeError("download failed")
        return pdfs[document.document_id or ""]

    async def read_text(pdf_bytes: bytes) -> tuple[str, bool]:
        for document_id, data in pdfs.items():
            if data == pdf_bytes:
                return texts[document_id], False
        raise AssertionError("unknown pdf")

    async def splitter(pdf_bytes: bytes, call: SplitCall) -> dict[int, list[str]]:
        calls.append(call)
        if call.filing_type == "SLP_CIVIL":
            assert call.repair is True
            assert call.categories is None
            if call.document_id == "new-id":
                return {1: ["Main Petition"], 2: ["Main Petition"], 3: ["Nope"]}
            return {1: ["Annexures"], 2: ["Annexures"]}
        assert call.repair is False
        assert call.categories is not None
        assert "Order" in {name for name, _description in call.categories}
        return {1: ["Order"]}

    documents = [
        _doc("Old_Petition.pdf", "new-id"),
        _doc("New_SLP.pdf", "old-id"),
        _doc("scan.pdf", "chat-id"),
        _doc("notes.pdf", "mail-id"),
        _doc("bundle.pdf", "mystery-id"),
        _doc("bundle.pdf", "same-a"),
        _doc("bundle.pdf", "same-b"),
        _doc("missing.pdf", "broken-id"),
    ]
    result = await run_split_weave(
        _event(documents),
        load_pdf=load_pdf,
        read_text=read_text,
        splitter=splitter,
        load_slots=slots.load,
        save_slot_description=slots.save,
    )

    assert [item["name"] for item in result["documents"]] == [
        item.name for item in documents
    ]
    petition = next(
        part for part in result["new_parts"] if part["document_id"] == "new-id"
    )
    assert petition["name"] == "Old_Petition.pdf"
    assert petition["slot_id"] == "petition"
    assert petition["page_span"] == [{"start": 1, "end": 2}]
    assert "file_id" not in petition
    leftover = next(
        part
        for part in result["uncategorized_parts"]
        if part["document_id"] == "new-id"
    )
    assert leftover["name"] == "Old_Petition.pdf"
    assert leftover["side"] == "new"
    assert leftover["page_span"] == [{"start": 3, "end": 3}]

    old = next(part for part in result["old_parts"] if part["document_id"] == "old-id")
    assert old["name"] == "New_SLP.pdf"
    assert old["label"] == "Order"
    assert old["page_span"] == [{"start": 1, "end": 1}]
    old_gap = next(
        part
        for part in result["uncategorized_parts"]
        if part["document_id"] == "old-id"
    )
    assert old_gap["name"] == "New_SLP.pdf"
    assert old_gap["page_span"] == [{"start": 2, "end": 2}]
    assert slots.saves == ["Order"]

    chat = next(
        part for part in result["new_parts"] if part["document_id"] == "chat-id"
    )
    mail = next(
        part for part in result["new_parts"] if part["document_id"] == "mail-id"
    )
    assert chat["name"] == "scan.pdf" and chat["detected_as"] == "whatsapp"
    assert chat["page_span"] == [{"start": 1, "end": 4}]
    assert mail["detected_as"] == "email"
    assert {chat["slot_id"], mail["slot_id"]} == {"annexure_1", "annexure_2"}

    mystery = next(
        part
        for part in result["uncategorized_parts"]
        if part["document_id"] == "mystery-id"
    )
    assert mystery["name"] == "bundle.pdf"
    assert mystery["side"] == "unknown"
    assert mystery["page_span"] == [{"start": 1, "end": 6}]
    broken = next(
        part
        for part in result["uncategorized_parts"]
        if part["document_id"] == "broken-id"
    )
    assert broken["name"] == "missing.pdf"
    assert broken["side"] == "unknown"
    assert broken["page_span"] == []

    owned: dict[str, list[int]] = {}
    for bucket in ("new_parts", "old_parts", "uncategorized_parts"):
        for part in result[bucket]:
            assert part["name"]
            for page in _pages(part):
                owned.setdefault(part["document_id"], []).append(page)
    for pages in owned.values():
        assert len(pages) == len(set(pages))
    assert not any(part["document_id"] == "new-id" for part in result["old_parts"])
    assert {call.source_name for call in calls} >= {"Old_Petition.pdf", "New_SLP.pdf"}


@pytest.mark.asyncio
async def test_catalog_split_does_not_use_a_high_court_table() -> None:
    slots = _Slots()

    async def load_pdf(_document: SplitWeaveDocument) -> bytes:
        return _pdf(1)

    async def read_text(_pdf_bytes: bytes) -> tuple[str, bool]:
        return "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION (CIVIL)", False

    async def splitter(_pdf_bytes: bytes, call: SplitCall) -> dict[int, list[str]]:
        assert call.repair is True
        return {1: ["Main Petition"]}

    def refuse(*_args: object) -> list[SequenceSlot]:
        raise AssertionError("catalog filing must not read the sequence table")

    result = await run_split_weave(
        _event([_doc("scan.pdf", "only")]),
        load_pdf=load_pdf,
        read_text=read_text,
        splitter=splitter,
        load_slots=refuse,
        save_slot_description=slots.save,
    )
    assert result["new_parts"][0]["name"] == "scan.pdf"
    assert result["new_parts"][0]["slot_id"] == "petition"
    assert result["old_parts"] == []


@pytest.mark.asyncio
async def test_default_splitter_uploads_a_neutral_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, object] = {}

    async def upload(
        _client: object, *, filename: str, pdf_bytes: bytes, external_file_id=None
    ):
        seen["filename"] = filename
        seen["pdf"] = pdf_bytes
        return "file-1"

    async def split(
        _client: object, *, file_id: str, split_config: object, filename: str
    ):
        seen["split_filename"] = filename
        seen["repair_categories"] = [item.name for item in split_config.categories]  # type: ignore[attr-defined]
        return {1: ["Main Petition"]}, "job", {}

    def repair(page_parts, _page_text, *, page_count: int):
        seen["repaired"] = page_count
        return page_parts, []

    monkeypatch.setattr("extraction_review.process_file._upload_slot_pdf", upload)
    monkeypatch.setattr("extraction_review.process_file._split_page_parts", split)
    monkeypatch.setattr("extraction_review.split_repair.repair_compiled_split", repair)
    monkeypatch.setattr(
        "extraction_review.clients.get_llama_cloud_client", lambda: object()
    )

    body = _pdf(1)
    catalog = SplitCall(
        source_name="Old_Petition.pdf",
        document_id="new-id",
        repair=True,
        categories=None,
        filing_type="SLP_CIVIL",
        side="new",
    )
    await default_splitter(body, catalog)
    assert seen["filename"] == "document.pdf"
    assert seen["split_filename"] == "document.pdf"
    assert seen["repaired"] == 1
    assert "Main Petition" in seen["repair_categories"]

    async def split_table(
        _client: object, *, file_id: str, split_config: object, filename: str
    ):
        seen["table_categories"] = [item.name for item in split_config.categories]  # type: ignore[attr-defined]
        return {1: ["Order"]}, "job", {}

    def refuse_repair(*_args: object, **_kwargs: object):
        raise AssertionError("table split must not repair")

    monkeypatch.setattr("extraction_review.process_file._split_page_parts", split_table)
    monkeypatch.setattr(
        "extraction_review.split_repair.repair_compiled_split", refuse_repair
    )
    table = SplitCall(
        source_name="New_SLP.pdf",
        document_id="old-id",
        repair=False,
        categories=(("Order", "IDENTITY: Order"),),
        filing_type="FIRST_APPEAL",
        side="old",
    )
    await default_splitter(b"%PDF-1.4", table)
    assert seen["table_categories"] == ["Order"]


def test_queue_accepts_the_batch_the_application_sends() -> None:
    assert queue_kind("split_weave") == "process_file"
    documents = [
        {"name": f"{index}.pdf", "download_url": "https://example.com/a.pdf"}
        for index in range(40)
    ]
    event = SplitWeaveEvent.model_validate(
        {
            "new_court_type": "sci",
            "new_filing_type": "SLP_CIVIL",
            "documents": documents,
        }
    )
    assert len(event.documents) == 40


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

    monkeypatch.setattr("extraction_review.api._start_split_weave", _noop)
    return TestClient(app)


def test_split_weave_accepts_a_batch(client: TestClient) -> None:
    response = client.post(
        "/v1/filings/split-weave",
        json={
            "new_court_type": "sci",
            "new_filing_type": "SLP_CIVIL",
            "documents": [
                {
                    "name": "bundle.pdf",
                    "document_id": "doc-1",
                    "download_url": "https://example.com/bundle.pdf",
                }
            ],
        },
    )
    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "accepted"
    assert body["poll_url"].startswith("/v1/jobs/")
    assert JOBS[body["job_id"]].kind == "split_weave"
