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
    file_kind,
    hold_filing_looks,
    labels_from_looks,
    old_extract_looks,
    opening_look,
    run_split_weave,
    side_category_rules,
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
    assert classify_text(both, new_pair=new_pair, old_pair=old_pair).side == "new"
    writ = classify_text(
        "IN THE HIGH COURT OF DELHI AT NEW DELHI\nW.P. (C) No. 1 OF 2026\n"
        "From: aor@example.com",
        new_pair=Pair("new", "sci", "SLP_CIVIL"),
        old_pair=Pair("old", "High court of delhi", "Writ Petition Civil"),
    )
    assert writ.side == "old" and writ.exhibit is None
    criminal = classify_text(
        "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION (CRIMINAL)\n"
        "against the High Court of Delhi in W.P.(Crl.)",
        new_pair=Pair("new", "sci", "SLP_CRIMINAL"),
        old_pair=Pair("old", "High court of delhi", "Writ Petition CRIMINAL"),
    )
    assert criminal.side == "new"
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


def test_engine_and_guidance_use_the_request_filings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from extraction_review.split_weave import guidance_user_prompt, split_weave_engine

    monkeypatch.delenv("SPLIT_WEAVE_ENGINE", raising=False)
    assert split_weave_engine() == "llama"
    monkeypatch.setenv("SPLIT_WEAVE_ENGINE", "jev")
    assert split_weave_engine() == "jev"
    prompt = guidance_user_prompt(
        new_court_type="sci",
        new_filing_type="SLP_CIVIL",
        old_court_type="High court of delhi",
        old_filing_type="Writ Petition Civil",
    )
    assert "New filing: SLP CIVIL in Supreme Court of India." in prompt
    assert "Old filing: Writ Petition Civil in High court of delhi." in prompt
    assert "old_other" in prompt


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


def test_omp_enforcement_caption_is_the_old_filing() -> None:
    new = Pair("new", "sci", "SLP_CIVIL")
    old = Pair(
        "old",
        "High court of delhi",
        "Original Miscellaneous Petition (Enforcement) (Commercial)",
    )
    opening = (
        "IN THE HON'BLE HIGH COURT OF DELHI AT NEW DELHI "
        "OMP (ENF.) (COMM.) NO. OF 2023 INDEX "
        "MEMO OF PARTIES EXECUTION PETITION"
    )
    assert (
        file_kind(opening, new_pair=new, old_pair=old) == "old"
    )


def test_a_file_is_one_filing_or_only_annexures() -> None:
    new = Pair("new", "sci", "SLP_CRIMINAL")
    old = Pair("old", "High court of delhi", "Criminal Writ Petition")
    assert (
        file_kind(
            "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION (CRIMINAL) NO. OF 2026",
            new_pair=new,
            old_pair=old,
        )
        == "new"
    )
    assert (
        file_kind(
            "IN THE HIGH COURT OF DELHI\nWRIT PETITION (CRIMINAL) NO. OF 2024\nINDEX",
            new_pair=new,
            old_pair=old,
        )
        == "old"
    )
    assert (
        file_kind(
            "ANNEXURE P-17\nIN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION (CRIMINAL)",
            new_pair=new,
            old_pair=old,
        )
        == "annexures"
    )


def test_an_exhibit_inside_the_old_filing_stays_an_annexure() -> None:
    looks = hold_filing_looks(
        {
            1: "IN THE HIGH COURT OF DELHI\nINDEX\n1. Annexure P1",
            2: "A copy of the order. 25. Annexure P19 A copy of the SLP.",
            3: "Annexure P1\nFIRST INFORMATION REPORT",
            4: "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION (CRIMINAL)",
            5: "IN THE HIGH COURT OF DELHI\nAFFIDAVIT\nI solemnly affirm in the old case.",
            6: (
                "IN THE HIGH COURT OF DELHI\nVAKALATNAMA\n"
                "KNOW ALL to whom these presents shall come that I hereby appoint."
            ),
        },
        court_type="High court of delhi",
    )
    assert looks == {
        1: "index",
        2: "index",
        3: "annexures",
        4: "annexures",
        5: "annexures",
        6: "vakalatnama",
    }


def test_category_lines_follow_the_request_court_and_filing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SPLIT_WEAVE_OLD_PARTS", raising=False)
    rules = side_category_rules(
        kind="old",
        new_court_type="sci",
        new_filing_type="SLP_CRIMINAL",
        old_court_type="High court of delhi",
        old_filing_type="Criminal Writ Petition",
    )
    by_id = dict(rules)
    assert "old_index" in by_id
    assert "old_annexures" in by_id
    assert "index" not in by_id
    assert "High court of delhi" in by_id["old_index"]
    assert "Criminal Writ Petition" in by_id["old_annexures"]
    assert by_id["old_other"]
    assert "old_memo_of_parties" not in by_id


def test_a_mention_inside_the_petition_does_not_start_a_new_document() -> None:
    assert (
        opening_look("Power of Attorney dated 14.11.2023. However, as\n")
        is None
    )
    assert opening_look("affidavit of assets, if filed].\n") is None
    assert (
        opening_look(
            "copy of the impugned order is filed with this petition (Pg\n"
        )
        is None
    )
    assert opening_look("COPY OF THE IMPUGNED FINAL JUDGMENT\n") == "impugned"
    caption = """IN THE SUPREME COURT OF INDIA
CIVIL APPELLATE JURISDICTION
SPECIAL LEAVE PETITION (CIVIL) NO. OF 2026
IN THE MATTER OF:
M.K. Jain
…Petitioners
Versus
Angle Infrastructure Pvt. Ltd.
…Respondents
CERTIFICATE
"""
    assert opening_look(caption) == "certificate"


def test_only_a_formatted_heading_starts_a_document() -> None:
    pages = {
        1: "IN THE SUPREME COURT OF INDIA\nSPECIAL LEAVE PETITION\n",
        2: "Power of Attorney dated 14.11.2023. However, as the Board stood suspended.\n",
        3: "copy of the impugned order is filed with this petition.\n",
        4: "IN THE SUPREME COURT OF INDIA\nCERTIFICATE\nCertified that the petition is confined.\n",
    }
    headings = {
        1: ["IN THE SUPREME COURT OF INDIA", "SPECIAL LEAVE PETITION"],
        2: [],
        3: [],
        4: ["IN THE SUPREME COURT OF INDIA", "CERTIFICATE"],
    }
    assert hold_filing_looks(pages, court_type="sci", headings=headings) == {
        1: "cover",
        2: "cover",
        3: "cover",
        4: "certificate",
    }


def test_a_headed_copy_inside_the_annexures_stays_an_annexure() -> None:
    looks = hold_filing_looks(
        {
            1: "AFFIDAVIT\nI solemnly affirm and state as under:",
            2: "VERIFICATION\nI verify that the contents are true.",
            3: "IN THE HIGH COURT OF DELHI\nAFFIDAVIT\nTrue copy of the earlier affidavit.",
            4: "IN THE HIGH COURT OF DELHI\nWRIT PETITION UNDER ARTICLE 226\nThe old petition.",
            5: (
                "IN THE HIGH COURT OF DELHI AT NEW DELHI\n"
                "APPLICATION UNDER SECTION 151 OF CPC FOR EXEMPTION\n"
                "The present petition is being filed.\n"
                "MOST RESPECTFULLY SHOWETH:\n"
            ),
        },
        court_type="High court of delhi",
    )
    assert looks == {
        1: "affidavit",
        2: "affidavit",
        3: "annexures",
        4: "annexures",
        5: "application",
    }


def test_a_cover_listing_and_a_page_citation_are_not_new_documents() -> None:
    cover = (
        "IN THE SUPREME COURT OF INDIA\n"
        "WITH\n"
        "I.A. No. ______ of 2026\n"
        "Application for permission to file additional documents\n"
        "PAPER BOOK\n"
    )
    assert opening_look(cover) is None
    assert opening_look("ANNEXURE P-1 (Pages 65 to 72).\n") is None


def test_a_mentioned_application_stays_inside_the_petition() -> None:
    mention = (
        "did not form part of the record before the High Court and is filed along with\n"
        "I.A. No. ______ of 2026 seeking permission to file it as an additional\n"
        "document.\n"
    )
    opening = (
        "IN THE SUPREME COURT OF INDIA\n"
        "I.A. No. ________ OF 2026\n"
        "APPLICATION FOR PERMISSION TO FILE ADDITIONAL DOCUMENTS\n"
    )
    assert opening_look(mention) is None
    assert opening_look(opening) == "application"


def test_party_block_is_the_main_petition_when_memo_is_not_a_slot() -> None:
    rules = side_category_rules(
        kind="new",
        new_court_type="sci",
        new_filing_type="SLP_CIVIL",
        old_court_type="High court of delhi",
        old_filing_type="Writ Petition Civil",
    )
    labels = labels_from_looks({13: "memo", 14: "memo"}, rules)
    assert labels[13] == ["main_petition"]
    assert labels[14] == ["main_petition"]
    assert "memo_of_parties" not in {category_id for category_id, _text in rules}


def test_old_descriptions_are_written_only_for_the_named_parts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SPLIT_WEAVE_OLD_PARTS", "annexures, memo of parties")
    assert old_extract_looks() == frozenset({"annexures", "memo"})
    rules = side_category_rules(
        kind="old",
        new_court_type="sci",
        new_filing_type="SLP_CIVIL",
        old_court_type="High court of delhi",
        old_filing_type="Writ Petition Civil",
    )
    by_id = dict(rules)
    assert "annexure" in by_id["old_annexures"].casefold()
    assert "old_memo_of_parties" in by_id
    assert "old_index" not in by_id
    assert "old_main_petition" not in by_id
    assert "old_other" not in by_id


def test_appendix_is_not_a_certificate_and_exhibits_follow_the_affidavit() -> None:
    assert (
        opening_look(
            "APPENDIX\nEXAMINATION BYE-LAWS\nSenior School Certificate Examination\n"
        )
        == "appendix"
    )
    looks = hold_filing_looks(
        {
            1: "AFFIDAVIT\nI solemnly affirm and state as under:",
            2: "VERIFICATION\nI verify that the contents are true.",
            3: "Examination Results 2025\nRoll No : 26601463",
            4: (
                "IN THE HIGH COURT OF DELHI AT NEW DELHI\n"
                "APPLICATION UNDER SECTION 151 OF CPC FOR EXEMPTION\n"
            ),
        },
        court_type="High court of delhi",
    )
    assert looks == {
        1: "affidavit",
        2: "affidavit",
        3: "annexures",
        4: "application",
    }
