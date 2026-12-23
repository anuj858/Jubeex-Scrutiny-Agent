from importlib.metadata import version
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from llama_cloud import NotFoundError
from workflows.events import StartEvent

from extraction_review.config import (
    EXTRACTED_DATA_COLLECTION,
    JUBEEX_FILING_TYPES,
    JUBEEX_UPLOAD_FILING_TYPES,
)
from extraction_review.metadata_workflow import DISCRIMINATOR_FIELD, MetadataResponse
from extraction_review.metadata_workflow import workflow as metadata_workflow
from extraction_review.process_file import BundlePrepared, FileEvent, Status
from extraction_review.process_file import workflow as process_file_workflow

FILING_TYPES = set(JUBEEX_FILING_TYPES)
FAKE_HAS_CLASSIFY_V2 = version("llama-cloud-fake") >= "0.1.1"


def _agent_data_not_found(item_id: str) -> NotFoundError:
    return NotFoundError(
        f"Agent Data {item_id} not found",
        response=httpx.Response(
            404,
            request=httpx.Request(
                "GET", f"https://api.cloud.llamaindex.ai/agent-data/{item_id}"
            ),
        ),
        body={"detail": "Agent data not found"},
    )


@pytest.mark.asyncio
async def test_process_file_workflow(
    monkeypatch: pytest.MonkeyPatch,
    fake: Any,
) -> None:
    monkeypatch.setenv("LLAMA_CLOUD_API_KEY", "fake-api-key")

    called = {"extract": 0}

    async def fake_extract(*_args: object, **_kwargs: object) -> str:
        called["extract"] += 1
        return "agd-compiled-1"

    monkeypatch.setattr(
        "extraction_review.process_file._extract_sliced_parts",
        fake_extract,
    )
    file_id = fake.files.preload(path="tests/files/test.pdf")
    try:
        result = await process_file_workflow.run(start_event=FileEvent(file_id=file_id))
    except Exception:
        result = None
    assert result is not None
    assert isinstance(result, BundlePrepared)
    assert result.filing_type
    assert result.agent_data_id is None
    assert called["extract"] == 0


@pytest.mark.asyncio
@pytest.mark.skipif(
    not FAKE_HAS_CLASSIFY_V2,
    reason="llama-cloud-fake < 0.1.1 does not mock classify v2",
)
async def test_classify_v2_assigns_filing_type(
    monkeypatch: pytest.MonkeyPatch,
    fake: Any,
) -> None:
    """process_file reports a concrete SEC filing type from classify v2."""
    monkeypatch.setenv("LLAMA_CLOUD_API_KEY", "fake-api-key")
    file_id = fake.files.preload(path="tests/files/test.pdf")

    async def fake_extract(*_args: object, **_kwargs: object) -> str:
        return "agd-compiled-1"

    monkeypatch.setattr(
        "extraction_review.process_file._extract_sliced_parts",
        fake_extract,
    )

    handler = process_file_workflow.run(start_event=FileEvent(file_id=file_id))
    classified_statuses: list[Status] = []
    async for event in handler.stream_events():
        if isinstance(event, Status):
            if event.level == "error":
                raise AssertionError(f"workflow errored: {event.message}")
            if event.message.startswith("Classified as "):
                classified_statuses.append(event)
    await handler

    # A real classify v2 result produces a "Classified as <type>" info status.
    assert classified_statuses, (
        "expected a 'Classified as ...' status from a completed classify v2 job"
    )
    message = classified_statuses[-1].message
    matched = next((t for t in FILING_TYPES if f"Classified as {t} " in message), None)
    assert matched is not None, f"unexpected classification status: {message}"


@pytest.mark.asyncio
@pytest.mark.skipif(
    not FAKE_HAS_CLASSIFY_V2,
    reason="llama-cloud-fake < 0.1.1 does not mock classify v2",
)
async def test_upload_compiled_classifies_instead_of_trusting_provided_type(
    monkeypatch: pytest.MonkeyPatch,
    fake: Any,
) -> None:
    monkeypatch.setenv("LLAMA_CLOUD_API_KEY", "fake-api-key")
    file_id = fake.files.preload(path="tests/files/test.pdf")

    async def fake_extract(*_args: object, **_kwargs: object) -> str:
        return "agd-compiled-1"

    monkeypatch.setattr(
        "extraction_review.process_file._extract_sliced_parts",
        fake_extract,
    )
    handler = process_file_workflow.run(
        start_event=FileEvent(
            job_type="upload_compiled",
            filing_type="SLP_CIVIL",
            file_id=file_id,
        )
    )
    classified = False
    skipped = False
    async for event in handler.stream_events():
        if not isinstance(event, Status):
            continue
        classified = classified or event.message.startswith("Classified as ")
        skipped = skipped or "skipping classify" in event.message.lower()
    result = await handler

    assert classified is True
    assert skipped is False
    assert isinstance(result, BundlePrepared)


@pytest.mark.asyncio
async def test_metadata_workflow() -> None:
    result = await metadata_workflow.run(start_event=StartEvent())
    assert isinstance(result, MetadataResponse)
    assert result.extracted_data_collection == EXTRACTED_DATA_COLLECTION
    assert result.discriminator_field == DISCRIMINATOR_FIELD
    assert set(result.schemas.keys()) == FILING_TYPES
    assert DISCRIMINATOR_FIELD in result.json_schema.get("properties", {})
    assert set(result.split_upload_types.keys()) == set(JUBEEX_UPLOAD_FILING_TYPES)
    criminal_ids = [
        slot["id"] for slot in result.split_upload_types["SLP_CRIMINAL"]["slots"]
    ]
    assert "court_fees" not in criminal_ids
    assert result.config["config_id"] == "jubeex_parse"
    assert result.config["config_version"] == "1.0.38"
    assert result.config["classify"]["config_version"] == "1.0.0"
    assert result.config["extract"]["config_version"] == "1.0.3"
    assert result.config["split"]["config_version"] == "1.0.38"
    assert result.upload_sliced_slot_pdfs is True


@pytest.mark.asyncio
async def test_split_petition_skips_classify(
    monkeypatch: pytest.MonkeyPatch,
    fake: Any,
) -> None:
    monkeypatch.setenv("LLAMA_CLOUD_API_KEY", "fake-api-key")
    monkeypatch.setenv("SPLIT_ENGINE", "jev")
    monkeypatch.setattr(
        "extraction_review.process_file._extract_sliced_parts",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("extract")),
    )
    file_id = fake.files.preload(path="tests/files/test.pdf")
    handler = process_file_workflow.run(
        start_event=FileEvent(
            job_type="split_petition",
            filing_type="SLP_CIVIL",
            file_id=file_id,
        )
    )
    classified: list[Status] = []
    skipped = False
    async for event in handler.stream_events():
        if isinstance(event, Status) and event.message.startswith("Classified as "):
            classified.append(event)
        if isinstance(event, Status) and "skipping classify" in event.message.lower():
            skipped = True
    result = await handler
    assert skipped is True
    assert classified == []
    assert isinstance(result, BundlePrepared)
    assert result.filing_type == "SLP_CIVIL"
    assert result.agent_data_id is None
    assert result.job_type == "split_petition"


@pytest.mark.asyncio
async def test_split_petition_jev_skips_llama_split(
    monkeypatch: pytest.MonkeyPatch,
    fake: Any,
) -> None:
    monkeypatch.setenv("LLAMA_CLOUD_API_KEY", "fake-api-key")
    monkeypatch.setenv("SPLIT_ENGINE", "jev")
    saved: dict[str, object] = {}

    async def fail_llama_split(*_args, **_kwargs):
        raise AssertionError("LlamaSplit must not run for Jev")

    async def fake_jev(page_texts, *, categories, page_count, client=None):
        from extraction_review.jev_split import (
            exchange_from_segments,
            page_parts_from_segments,
            segments_from_labels,
        )
        from extraction_review.llm import LlmUsage

        labels = {page: "Cover Page" for page in range(1, page_count + 1)}
        segments = segments_from_labels(labels, page_count=page_count)
        return (
            page_parts_from_segments(segments),
            "jev",
            exchange_from_segments(segments, categories=categories),
            LlmUsage(model="typesafe/jev-1.16", calls=1),
        )

    def capture_upload(step, payload, **_kwargs):
        saved["step"] = step
        saved["payload"] = payload
        return {"url": "https://example.test/split.json"}

    monkeypatch.setattr(
        "extraction_review.process_file._split_page_parts", fail_llama_split
    )
    monkeypatch.setattr(
        "extraction_review.jev_split.split_pages_with_jev", fake_jev
    )
    monkeypatch.setattr(
        "extraction_review.process_file.upload_step_json", capture_upload
    )
    file_id = fake.files.preload(path="tests/files/test.pdf")
    handler = process_file_workflow.run(
        start_event=FileEvent(
            job_type="split_petition",
            filing_type="SLP_CIVIL",
            file_id=file_id,
        )
    )
    result = await handler
    assert isinstance(result, BundlePrepared)
    assert result.job_type == "split_petition"
    payload = saved["payload"]
    assert isinstance(payload, dict)
    assert saved["step"] == "split"
    for key in (
        "job_type",
        "filing_type",
        "filename",
        "parts",
        "slot_pages",
        "split_audit",
        "split_review",
        "usage",
    ):
        assert key in payload
    assert "jev" in payload["usage"]


@pytest.mark.asyncio
async def test_split_petition_llama_skips_jev(
    monkeypatch: pytest.MonkeyPatch,
    fake: Any,
) -> None:
    monkeypatch.setenv("LLAMA_CLOUD_API_KEY", "fake-api-key")
    monkeypatch.setenv("SPLIT_ENGINE", "llama")

    async def fail_jev(*_args, **_kwargs):
        raise AssertionError("Jev must not run when SPLIT_ENGINE=llama")

    monkeypatch.setattr(
        "extraction_review.jev_split.split_pages_with_jev", fail_jev
    )
    file_id = fake.files.preload(path="tests/files/test.pdf")
    result = await process_file_workflow.run(
        start_event=FileEvent(
            job_type="split_petition",
            filing_type="SLP_CIVIL",
            file_id=file_id,
        )
    )
    assert isinstance(result, BundlePrepared)
    assert result.job_type == "split_petition"


@pytest.mark.asyncio
async def test_extract_only_skips_index_and_limits_parse_scope(
    monkeypatch: pytest.MonkeyPatch,
    fake: Any,
) -> None:
    monkeypatch.setenv("LLAMA_CLOUD_API_KEY", "fake-api-key")
    captured: dict[str, object] = {}

    async def fake_extract(_ctx: object, **kwargs: object) -> str:
        captured.update(kwargs)
        return "agd-extract"

    monkeypatch.setattr(
        "extraction_review.process_file._extract_sliced_parts",
        fake_extract,
    )
    result = await process_file_workflow.run(
        start_event=FileEvent(
            job_type="extract_only",
            filing_type="SLP_CIVIL",
            documents=[
                {
                    "slot_id": "petition",
                    "file_id": "dfl-petition",
                    "name": "01_Petition.pdf",
                },
                {
                    "slot_id": "annexure_p1",
                    "file_id": "dfl-ann",
                    "name": "annexure_p1.pdf",
                },
            ],
        )
    )
    assert isinstance(result, BundlePrepared)
    assert captured["skip_index"] is True
    assert captured["skip_extract"] is False
    assert captured["parse_scope"] == "extract_sources"
    assert captured["stitch_in_request_order"] is True
    assert "petition" in captured["parsed_slots"]
    assert "annexure_p1" not in captured["parsed_slots"]
    assert result.report is None


@pytest.mark.asyncio
async def test_extract_only_slices_and_reuses_the_compiled_source_book(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from extraction_review.process_file import _run_split_from_file_event
    from extraction_review.split_upload import dump_source_book

    captured: dict[str, object] = {}

    async def fake_extract(_ctx: object, **kwargs: object) -> str:
        captured.update(kwargs)
        return "agd-reused-book"

    source_book = dump_source_book(
        pages={1: "cover", 2: "petition one", 3: "petition two", 4: "affidavit"},
        layout={2: {"words": []}, 3: {"words": []}},
        structured={2: {"items": []}},
        parse_job_id="parse-full-book",
        file_id="dfl-full-book",
        file_hash="a" * 64,
    )
    monkeypatch.setattr(
        "extraction_review.s3_artifacts.download_json_object",
        lambda _key: {"source_book": source_book},
    )
    monkeypatch.setattr(
        "extraction_review.process_file._extract_sliced_parts",
        fake_extract,
    )
    monkeypatch.setattr(
        "extraction_review.process_file.upload_step_json",
        lambda *_args, **_kwargs: None,
    )

    class FakeAgentData:
        async def get(self, item_id: str) -> SimpleNamespace:
            return SimpleNamespace(
                id=item_id,
                data={
                    "metadata": {
                        "parse_artifact_key": "org/ws/parse/source.json",
                        "source_parse_job_id": "parse-full-book",
                        "source_file_id": "dfl-full-book",
                        "source_file_hash": "a" * 64,
                    }
                },
            )

    class FakeClient:
        beta = SimpleNamespace(agent_data=FakeAgentData())

    event = FileEvent(
        job_type="extract_only",
        filing_type="SLP_CIVIL",
        agent_data_id="agd-reused-book",
        documents=[
            {
                "slot_id": "petition",
                "file_id": "dfl-petition-slice",
                "name": "Petition.pdf",
                "page_span": [{"start": 2, "end": 3}],
            },
            {
                "slot_id": "affidavit",
                "file_id": "dfl-affidavit-slice",
                "name": "Affidavit.pdf",
                "page_span": [{"start": 4, "end": 4}],
            },
        ],
    )
    ctx = SimpleNamespace(write_event_to_stream=lambda _event: None)

    result = await _run_split_from_file_event(  # type: ignore[arg-type]
        event, ctx, FakeClient()
    )

    assert result.agent_data_id == "agd-reused-book"
    assert captured["parse_scope"] == "extract_sources"
    assert captured["parsed_slots"] == ["petition", "affidavit"]
    assert captured["reuse_pages_by_slot"] == {
        "petition": {"1": "petition one", "2": "petition two"},
        "affidavit": {"1": "affidavit"},
    }
    assert captured["reuse_parse_job_ids"] == {
        "petition": "parse-full-book",
        "affidavit": "parse-full-book",
    }
    assert captured["source_book"] == source_book


@pytest.mark.asyncio
async def test_extract_only_recovers_when_existing_agent_data_was_deleted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    async def fake_extract(_ctx: object, **kwargs: object) -> str:
        captured.update(kwargs)
        return "agd-replacement"

    class MissingAgentData:
        async def get(self, item_id: str):
            raise _agent_data_not_found(item_id)

    class FakeClient:
        beta = SimpleNamespace(agent_data=MissingAgentData())

    monkeypatch.setattr(
        "extraction_review.process_file._extract_sliced_parts",
        fake_extract,
    )
    monkeypatch.setattr(
        "extraction_review.process_file.upload_step_json",
        lambda *_args, **_kwargs: None,
    )
    from extraction_review.process_file import _run_split_from_file_event

    event = FileEvent(
        job_type="extract_only",
        filing_type="SLP_CIVIL",
        organization_id="org-1",
        workspace_id="ws-1",
        agent_data_id="agd-deleted",
        documents=[
            {
                "slot_id": "petition",
                "file_id": "dfl-petition",
                "name": "01_Petition.pdf",
            }
        ],
    )
    ctx = SimpleNamespace(write_event_to_stream=lambda _event: None)
    result = await _run_split_from_file_event(  # type: ignore[arg-type]
        event,
        ctx,
        FakeClient(),
    )

    assert result.agent_data_id == "agd-replacement"
    assert captured["agent_data_id"] == "agd-deleted"


@pytest.mark.asyncio
async def test_index_parsed_reuses_slots_when_not_edited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    async def fake_extract(_ctx: object, **kwargs: object) -> str:
        captured.update(kwargs)
        return "agd-index"

    monkeypatch.setattr(
        "extraction_review.process_file._extract_sliced_parts",
        fake_extract,
    )
    monkeypatch.setattr(
        "extraction_review.s3_artifacts.download_json_object",
        lambda _key: {
            "parsed_slots": ["petition"],
            "document_order": ["petition"],
            "slots": {
                "petition": {
                    "pages": {"1": "kept"},
                    "parse_job_id": "old-parse",
                    "layout": {},
                }
            },
        },
    )

    class FakeAgentData:
        async def get(self, item_id: str):
            return SimpleNamespace(
                id=item_id,
                data={
                    "metadata": {
                        "parsed_slots": ["petition"],
                        "split_files": {"petition": "dfl-petition"},
                        "parse_artifact_key": "org/x/parsefiles/a.json",
                    }
                },
            )

    class FakeClient:
        beta = SimpleNamespace(agent_data=FakeAgentData())

    from extraction_review.process_file import _run_split_from_file_event

    event = FileEvent(
        job_type="index_parsed",
        filing_type="SLP_CIVIL",
        agent_data_id="agd-index",
        edited=False,
        parsed_slots=["petition"],
        documents=[
            {
                "slot_id": "petition",
                "file_id": "dfl-petition",
                "name": "01_Petition.pdf",
            },
            {
                "slot_id": "index",
                "file_id": "dfl-index",
                "name": "index.pdf",
            },
        ],
    )
    ctx = SimpleNamespace(write_event_to_stream=lambda _ev: None)
    result = await _run_split_from_file_event(event, ctx, FakeClient())  # type: ignore[arg-type]
    assert isinstance(result, BundlePrepared)
    assert captured["skip_extract"] is False
    assert captured["skip_index"] is False
    assert captured["parse_scope"] == "reuse_only"
    assert captured["parsed_slots"] == ["petition"]
    assert captured["stitch_in_request_order"] is True
    assert "petition" in captured["reuse_pages_by_slot"]
    assert result.report is None


@pytest.mark.asyncio
async def test_repeated_index_and_cover_download_each_pdf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    downloaded: list[str] = []

    async def fake_extract(_ctx: object, **kwargs: object) -> str:
        captured.update(kwargs)
        return "agd-index"

    async def fake_ingest(
        _client: object, url: str, **kwargs: object
    ) -> tuple[str, str, str]:
        downloaded.append(url)
        digest = str(kwargs.get("external_file_id") or "")
        return (f"file-{len(downloaded)}", digest, "copy.pdf")

    monkeypatch.setattr(
        "extraction_review.process_file._extract_sliced_parts",
        fake_extract,
    )
    monkeypatch.setattr(
        "extraction_review.process_file.ingest_remote_file",
        fake_ingest,
    )
    monkeypatch.setattr(
        "extraction_review.s3_artifacts.download_json_object",
        lambda _key: {
            "parsed_slots": ["index", "cover_page"],
            "slots": {
                "index": {"pages": {"1": "VOLUME-II"}, "parse_job_id": "old-index"},
                "cover_page": {"pages": {"1": "COVER II"}, "parse_job_id": "old-cover"},
            },
        },
    )

    class FakeAgentData:
        async def get(self, item_id: str):
            return SimpleNamespace(
                id=item_id,
                data={
                    "metadata": {
                        "parsed_slots": ["index", "cover_page"],
                        "split_files": {
                            "index": "stored-index-vol-2",
                            "cover_page": "stored-cover-vol-2",
                        },
                        "document_hashes": {
                            "index": "a" * 64,
                            "cover_page": "b" * 64,
                        },
                        "parse_artifact_key": "org/x/parsefiles/a.json",
                    }
                },
            )

    class FakeClient:
        beta = SimpleNamespace(agent_data=FakeAgentData())

    from extraction_review.process_file import _run_split_from_file_event

    event = FileEvent(
        job_type="index_parsed",
        filing_type="SLP_CIVIL",
        agent_data_id="agd-index",
        edited=False,
        documents=[
            {
                "slot_id": "cover_page",
                "name": "Cover Page vol 1",
                "file_url": "https://files.example/cover-1.pdf",
                "file_hash": "1" * 64,
            },
            {
                "slot_id": "index",
                "name": "index master",
                "file_url": "https://files.example/index-master.pdf",
                "file_hash": "2" * 64,
            },
            {
                "slot_id": "index",
                "name": "Index vol 1",
                "file_url": "https://files.example/index-vol-1.pdf",
                "file_hash": "3" * 64,
            },
            {
                "slot_id": "cover_page",
                "name": "Cover Page vol 2",
                "file_url": "https://files.example/cover-2.pdf",
                "file_hash": "4" * 64,
            },
            {
                "slot_id": "index",
                "name": "Index vol 2",
                "file_url": "https://files.example/index-vol-2.pdf",
                "file_hash": "5" * 64,
            },
        ],
    )
    ctx = SimpleNamespace(write_event_to_stream=lambda _ev: None)
    await _run_split_from_file_event(event, ctx, FakeClient())  # type: ignore[arg-type]
    parts = list(captured["parts"])
    index_ids = [part.file_id for part in parts if part.slot_id == "index"]
    cover_ids = [part.file_id for part in parts if part.slot_id == "cover_page"]
    assert index_ids == ["file-2", "file-3", "file-5"]
    assert cover_ids == ["file-1", "file-4"]
    assert "stored-index-vol-2" not in index_ids
    assert "stored-cover-vol-2" not in cover_ids
    assert downloaded == [
        "https://files.example/cover-1.pdf",
        "https://files.example/index-master.pdf",
        "https://files.example/index-vol-1.pdf",
        "https://files.example/cover-2.pdf",
        "https://files.example/index-vol-2.pdf",
    ]


@pytest.mark.asyncio
async def test_index_parsed_skips_completed_unchanged_core_extraction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from extraction_review.process_file import (
        _run_split_from_file_event,
        core_extraction_input_hash,
    )

    captured: dict[str, object] = {}
    extraction_hash = core_extraction_input_hash(
        "SLP_CIVIL",
        [
            SimpleNamespace(
                slot_id="petition",
                file_id="dfl-petition",
                file_hash=None,
                page_span=None,
            )
        ],
    )

    async def fake_extract(_ctx: object, **kwargs: object) -> str:
        captured.update(kwargs)
        return "agd-index"

    monkeypatch.setattr(
        "extraction_review.process_file._extract_sliced_parts",
        fake_extract,
    )
    monkeypatch.setattr(
        "extraction_review.s3_artifacts.download_json_object",
        lambda _key: {
            "parsed_slots": ["petition"],
            "document_order": ["petition"],
            "slots": {"petition": {"pages": {"1": "kept"}}},
        },
    )

    class FakeAgentData:
        async def get(self, item_id: str):
            return SimpleNamespace(
                id=item_id,
                data={
                    "metadata": {
                        "parsed_slots": ["petition"],
                        "split_files": {"petition": "dfl-petition"},
                        "parse_artifact_key": "org/x/parsefiles/a.json",
                        "core_extraction_input_hash": extraction_hash,
                        "core_extraction_complete": True,
                    }
                },
            )

    class FakeClient:
        beta = SimpleNamespace(agent_data=FakeAgentData())

    event = FileEvent(
        job_type="index_parsed",
        filing_type="SLP_CIVIL",
        agent_data_id="agd-index",
        edited=False,
        parsed_slots=["petition"],
        documents=[
            {
                "slot_id": "petition",
                "file_id": "dfl-petition",
                "name": "01_Petition.pdf",
            }
        ],
    )
    ctx = SimpleNamespace(write_event_to_stream=lambda _ev: None)
    result = await _run_split_from_file_event(  # type: ignore[arg-type]
        event, ctx, FakeClient()
    )

    assert isinstance(result, BundlePrepared)
    assert captured["skip_extract"] is True
    assert captured["parse_scope"] == "reuse_only"
    assert captured["extraction_input_hash"] == extraction_hash


@pytest.mark.asyncio
async def test_index_parsed_includes_nested_scrutiny_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_extract(_ctx: object, **_kwargs: object) -> dict[str, object]:
        return {
            "agent_data_id": "agd-index",
            "report": {
                "schema_name": "scrutiny_finding_v1",
                "agent_data_id": "agd-index",
            },
        }

    monkeypatch.setattr(
        "extraction_review.process_file._extract_sliced_parts",
        fake_extract,
    )
    monkeypatch.setattr(
        "extraction_review.s3_artifacts.download_json_object",
        lambda _key: {
            "parsed_slots": ["petition"],
            "document_order": ["petition"],
            "slots": {
                "petition": {
                    "pages": {"1": "kept"},
                    "parse_job_id": "old-parse",
                    "layout": {},
                }
            },
        },
    )

    class FakeAgentData:
        async def get(self, item_id: str):
            return SimpleNamespace(
                id=item_id,
                data={
                    "metadata": {
                        "parsed_slots": ["petition"],
                        "split_files": {"petition": "dfl-petition"},
                        "parse_artifact_key": "org/x/parsefiles/a.json",
                    }
                },
            )

    class FakeClient:
        beta = SimpleNamespace(agent_data=FakeAgentData())

    from extraction_review.process_file import _run_split_from_file_event

    event = FileEvent(
        job_type="index_parsed",
        filing_type="SLP_CIVIL",
        agent_data_id="agd-index",
        edited=False,
        parsed_slots=["petition"],
        documents=[
            {
                "slot_id": "petition",
                "file_id": "dfl-petition",
                "name": "01_Petition.pdf",
            }
        ],
    )
    ctx = SimpleNamespace(write_event_to_stream=lambda _ev: None)
    result = await _run_split_from_file_event(event, ctx, FakeClient())  # type: ignore[arg-type]
    assert isinstance(result, BundlePrepared)
    assert result.agent_data_id == "agd-index"
    assert result.report == {
        "schema_name": "scrutiny_finding_v1",
        "agent_data_id": "agd-index",
    }


@pytest.mark.asyncio
async def test_index_edited_reingests_download_urls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ingest_calls: list[str] = []
    captured: dict[str, object] = {}

    async def fake_ingest(
        _client: object, url: str, **kwargs: object
    ) -> tuple[str, str, str]:
        ingest_calls.append(str(url))
        return (
            f"dfl-new-{len(ingest_calls)}",
            "a" * 64,
            str(kwargs.get("filename") or ""),
        )

    async def fake_extract(_ctx: object, **kwargs: object) -> str:
        captured.update(kwargs)
        return "agd-index"

    monkeypatch.setattr(
        "extraction_review.process_file.ingest_remote_file",
        fake_ingest,
    )
    monkeypatch.setattr(
        "extraction_review.process_file._extract_sliced_parts",
        fake_extract,
    )
    monkeypatch.setattr(
        "extraction_review.process_file.upload_step_json",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "extraction_review.s3_artifacts.download_json_object",
        lambda _key: {
            "parsed_slots": ["petition"],
            "slots": {"petition": {"pages": {"1": "old"}}},
        },
    )

    class FakeAgentData:
        async def get(self, item_id: str):
            return SimpleNamespace(
                id=item_id,
                data={
                    "metadata": {
                        "split_files": {"petition": "dfl-old-petition"},
                        "parse_artifact_key": "org/x/parsefiles/a.json",
                    }
                },
            )

    class FakeClient:
        beta = SimpleNamespace(agent_data=FakeAgentData())

    from extraction_review.process_file import _run_split_from_file_event

    event = FileEvent(
        job_type="index_parsed",
        filing_type="SLP_CIVIL",
        agent_data_id="agd-index",
        edited=True,
        parsed_slots=["petition"],
        documents=[
            {
                "name": "01_Petition.pdf",
                "download_url": "https://example.com/petition.pdf",
            }
        ],
    )
    ctx = SimpleNamespace(write_event_to_stream=lambda _ev: None)
    result = await _run_split_from_file_event(event, ctx, FakeClient())  # type: ignore[arg-type]
    assert isinstance(result, BundlePrepared)
    assert ingest_calls == ["https://example.com/petition.pdf"]
    assert result.parts[0].file_id == "dfl-new-1"
    assert captured["parse_scope"] == "all"
    assert captured["parsed_slots"] == []
    assert captured["reuse_pages_by_slot"] == {}


@pytest.mark.asyncio
async def test_index_reuses_saved_pages_without_checking_file_hash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ingest_calls: list[str] = []
    captured: dict[str, object] = {}
    petition_hash = "a" * 64
    old_index_hash = "b" * 64
    new_index_hash = "c" * 64

    async def fake_ingest(
        _client: object, url: str, **kwargs: object
    ) -> tuple[str, str, str]:
        ingest_calls.append(url)
        return "dfl-new-index", new_index_hash, str(kwargs.get("filename") or "")

    async def fake_extract(_ctx: object, **kwargs: object) -> str:
        captured.update(kwargs)
        return "agd-index"

    monkeypatch.setattr(
        "extraction_review.process_file.ingest_remote_file", fake_ingest
    )
    monkeypatch.setattr(
        "extraction_review.process_file._extract_sliced_parts", fake_extract
    )
    monkeypatch.setattr(
        "extraction_review.process_file.upload_step_json",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "extraction_review.s3_artifacts.download_json_object",
        lambda _key: {
            "parsed_slots": ["petition", "index"],
            "slots": {
                "petition": {"pages": {"1": "old petition"}},
                "index": {"pages": {"1": "old index"}},
            },
        },
    )

    class FakeAgentData:
        async def get(self, item_id: str):
            return SimpleNamespace(
                id=item_id,
                data={
                    "metadata": {
                        "parsed_slots": ["petition", "index"],
                        "split_files": {
                            "petition": "dfl-old-petition",
                            "index": "dfl-old-index",
                        },
                        "document_hashes": {
                            "petition": petition_hash,
                            "index": old_index_hash,
                        },
                        "parse_artifact_key": "org/x/parsefiles/a.json",
                    }
                },
            )

    class FakeClient:
        beta = SimpleNamespace(agent_data=FakeAgentData())

    from extraction_review.process_file import _run_split_from_file_event

    event = FileEvent(
        job_type="index_parsed",
        filing_type="SLP_CIVIL",
        agent_data_id="agd-index",
        edited=False,
        documents=[
            {
                "slot_id": "petition",
                "name": "Petition.pdf",
                "download_url": "https://example.com/petition.pdf",
                "file_hash": petition_hash,
            },
            {
                "slot_id": "index",
                "name": "Index.pdf",
                "download_url": "https://example.com/index.pdf",
                "file_hash": new_index_hash,
            },
        ],
    )
    ctx = SimpleNamespace(write_event_to_stream=lambda _ev: None)
    result = await _run_split_from_file_event(event, ctx, FakeClient())  # type: ignore[arg-type]

    assert ingest_calls == []
    assert result.parts[0].file_id == "dfl-old-petition"
    assert result.parts[1].file_id == "dfl-old-index"
    assert captured["parse_scope"] == "reuse_only"
    assert set(captured["parsed_slots"]) == {"petition", "index"}  # type: ignore[arg-type]
    assert set(captured["reuse_pages_by_slot"]) == {"petition", "index"}  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_edited_index_parses_only_documents_whose_hash_changed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ingest_calls: list[str] = []
    captured: dict[str, object] = {}
    petition_hash = "a" * 64
    old_index_hash = "b" * 64
    new_index_hash = "c" * 64

    async def fake_ingest(
        _client: object, url: str, **kwargs: object
    ) -> tuple[str, str, str]:
        ingest_calls.append(url)
        return "dfl-new-index", new_index_hash, str(kwargs.get("filename") or "")

    async def fake_extract(_ctx: object, **kwargs: object) -> str:
        captured.update(kwargs)
        return "agd-index"

    monkeypatch.setattr(
        "extraction_review.process_file.ingest_remote_file", fake_ingest
    )
    monkeypatch.setattr(
        "extraction_review.process_file._extract_sliced_parts", fake_extract
    )
    monkeypatch.setattr(
        "extraction_review.process_file.upload_step_json",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "extraction_review.s3_artifacts.download_json_object",
        lambda _key: {
            "parsed_slots": ["petition", "index"],
            "slots": {
                "petition": {"pages": {"1": "old petition"}},
                "index": {"pages": {"1": "old index"}},
            },
        },
    )

    class FakeAgentData:
        async def get(self, item_id: str):
            return SimpleNamespace(
                id=item_id,
                data={
                    "metadata": {
                        "parsed_slots": ["petition", "index"],
                        "split_files": {
                            "petition": "dfl-old-petition",
                            "index": "dfl-old-index",
                        },
                        "document_hashes": {
                            "petition": petition_hash,
                            "index": old_index_hash,
                        },
                        "parse_artifact_key": "org/x/parsefiles/a.json",
                    }
                },
            )

    class FakeClient:
        beta = SimpleNamespace(agent_data=FakeAgentData())

    from extraction_review.process_file import _run_split_from_file_event

    event = FileEvent(
        job_type="index_parsed",
        filing_type="SLP_CIVIL",
        agent_data_id="agd-index",
        edited=True,
        documents=[
            {
                "slot_id": "petition",
                "name": "Petition.pdf",
                "download_url": "https://example.com/petition.pdf",
                "file_hash": petition_hash,
            },
            {
                "slot_id": "index",
                "name": "Index.pdf",
                "download_url": "https://example.com/index.pdf",
                "file_hash": new_index_hash,
            },
        ],
    )
    ctx = SimpleNamespace(write_event_to_stream=lambda _ev: None)
    result = await _run_split_from_file_event(event, ctx, FakeClient())  # type: ignore[arg-type]

    assert ingest_calls == ["https://example.com/index.pdf"]
    assert result.parts[0].file_id == "dfl-old-petition"
    assert result.parts[1].file_id == "dfl-new-index"
    assert captured["parse_scope"] == "all"
    assert captured["parsed_slots"] == ["petition"]
    assert set(captured["reuse_pages_by_slot"]) == {"petition"}  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_index_cuts_compiled_book_into_document_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from extraction_review.split_upload import dump_source_book

    captured: dict[str, object] = {}

    async def fake_extract(_ctx: object, **kwargs: object) -> str:
        captured.update(kwargs)
        return "agd-index"

    monkeypatch.setattr(
        "extraction_review.process_file._extract_sliced_parts",
        fake_extract,
    )
    monkeypatch.setattr(
        "extraction_review.process_file.upload_step_json",
        lambda *_args, **_kwargs: None,
    )
    book = dump_source_book(
        pages={
            30: "PRAYER",
            31: "Drawn on: 10.10.2025\nFiled on: 12.12.2025",
            33: "AFFIDAVIT",
            34: (
                "Verified at Chhattisgarh on this day of July, 2025.\n"
                "[seal: S.K. Tiwari Notary]"
            ),
        },
        layout={
            31: {"words": [{"t": "Drawn"}]},
            34: {"words": [{"t": "Verified"}]},
        },
        parse_job_id="job-book",
    )
    monkeypatch.setattr(
        "extraction_review.s3_artifacts.download_json_object",
        lambda _key: {
            "parsed_slots": [],
            "slots": {
                "petition": {"pages": {}},
                "affidavit": {"pages": {}},
            },
            "source_book": book,
        },
    )

    class FakeAgentData:
        async def get(self, item_id: str):
            return SimpleNamespace(
                id=item_id,
                data={
                    "metadata": {
                        "parsed_slots": ["petition", "affidavit"],
                        "split_files": {
                            "petition": "dfl-petition",
                            "affidavit": "dfl-affidavit",
                        },
                        "parse_artifact_key": "org/x/parsefiles/a.json",
                        "source_parse_job_id": "job-book",
                        "documents": [
                            {
                                "slot_id": "petition",
                                "page_span": [{"start": 30, "end": 31}],
                            },
                            {
                                "slot_id": "affidavit",
                                "page_span": [{"start": 33, "end": 34}],
                            },
                        ],
                    }
                },
            )

    class FakeClient:
        beta = SimpleNamespace(agent_data=FakeAgentData())

    from extraction_review.process_file import _run_split_from_file_event

    event = FileEvent(
        job_type="index_parsed",
        filing_type="SLP_CIVIL",
        agent_data_id="agd-index",
        edited=False,
        documents=[
            {"slot_id": "petition", "file_id": "dfl-petition", "name": "Petition.pdf"},
            {
                "slot_id": "affidavit",
                "file_id": "dfl-affidavit",
                "name": "Affidavit.pdf",
            },
        ],
    )
    ctx = SimpleNamespace(write_event_to_stream=lambda _ev: None)
    await _run_split_from_file_event(event, ctx, FakeClient())  # type: ignore[arg-type]

    pages = captured["reuse_pages_by_slot"]
    assert isinstance(pages, dict)
    assert pages["petition"]["2"].startswith("Drawn on: 10.10.2025")
    assert "Verified at Chhattisgarh" in pages["affidavit"]["2"]
    assert "[seal: S.K. Tiwari Notary]" in pages["affidavit"]["2"]
    layouts = captured["reuse_layouts_by_slot"]
    assert isinstance(layouts, dict)
    assert layouts["petition"]["2"]["words"][0]["t"] == "Drawn"
    assert set(captured["parsed_slots"]) == {"petition", "affidavit"}  # type: ignore[arg-type]
    assert captured["parse_scope"] == "reuse_only"


@pytest.mark.asyncio
async def test_index_keeps_saved_pages_when_the_book_has_no_spans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from extraction_review.split_upload import dump_source_book

    captured: dict[str, object] = {}

    async def fake_extract(_ctx: object, **kwargs: object) -> str:
        captured.update(kwargs)
        return "agd-index"

    monkeypatch.setattr(
        "extraction_review.process_file._extract_sliced_parts",
        fake_extract,
    )
    monkeypatch.setattr(
        "extraction_review.process_file.upload_step_json",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "extraction_review.s3_artifacts.download_json_object",
        lambda _key: {
            "parsed_slots": ["petition"],
            "slots": {
                "petition": {
                    "pages": {
                        "1": "PRAYER",
                        "2": "Drawn on: 10.10.2025\nFiled on: 12.12.2025",
                    },
                    "parse_job_id": "job-petition",
                    "layout": {"2": {"words": [{"t": "Drawn"}]}},
                }
            },
            "source_book": dump_source_book(
                pages={1: "whole book"},
                parse_job_id="job-book",
            ),
        },
    )

    class FakeAgentData:
        async def get(self, item_id: str):
            return SimpleNamespace(
                id=item_id,
                data={
                    "metadata": {
                        "parsed_slots": ["petition"],
                        "split_files": {"petition": "dfl-petition"},
                        "parse_artifact_key": "org/x/parsefiles/a.json",
                        "source_parse_job_id": "job-book",
                        "documents": [
                            {"slot_id": "petition", "page_span": None},
                        ],
                    }
                },
            )

    class FakeClient:
        beta = SimpleNamespace(agent_data=FakeAgentData())

    from extraction_review.process_file import _run_split_from_file_event

    event = FileEvent(
        job_type="index_parsed",
        filing_type="SLP_CIVIL",
        agent_data_id="agd-index",
        edited=False,
        documents=[
            {"slot_id": "petition", "file_id": "dfl-petition", "name": "Petition.pdf"},
        ],
    )
    ctx = SimpleNamespace(write_event_to_stream=lambda _ev: None)
    await _run_split_from_file_event(event, ctx, FakeClient())  # type: ignore[arg-type]

    pages = captured["reuse_pages_by_slot"]
    assert isinstance(pages, dict)
    assert pages["petition"]["2"].startswith("Drawn on: 10.10.2025")
    assert pages["petition"]["2"] != "whole book"
    assert captured["parsed_slots"] == ["petition"]
