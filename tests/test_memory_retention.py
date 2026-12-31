import asyncio
from unittest.mock import AsyncMock, Mock, patch

import pytest

from extraction_review import job_progress, process_file, s3_artifacts
from extraction_review.api import JOBS, JobState, _run_workflow


def test_file_byte_cache_limits_bytes_and_keeps_download_fallback(monkeypatch) -> None:
    monkeypatch.setattr(process_file, "_FILE_BYTES", {})
    monkeypatch.setattr(process_file, "_FILE_BYTES_MAX_BYTES", 10)
    monkeypatch.setattr(process_file, "_FILE_BYTES_MAX_ENTRIES", 2)
    process_file.remember_file_bytes("old", b"123456")
    process_file.remember_file_bytes("new", b"abcdef")
    assert process_file.take_file_bytes("old") is None
    assert process_file.take_file_bytes("new") == b"abcdef"
    process_file.remember_file_bytes("oversize", b"x" * 11)
    assert process_file.take_file_bytes("oversize") is None
    for index in range(100):
        process_file.remember_file_bytes(str(index), b"x")
    assert len(process_file._FILE_BYTES) == 2


def test_progress_tracking_is_bounded_and_terminal_entries_are_released(
    monkeypatch,
) -> None:
    monkeypatch.setattr(job_progress, "_last_write_at", {})
    monkeypatch.setattr(job_progress, "_MAX_WRITE_TRACKING_JOBS", 3)
    monkeypatch.setattr(job_progress, "_bucket", lambda: "test-bucket")
    monkeypatch.setattr(job_progress, "_s3_client", lambda: Mock())
    for index in range(20):
        assert job_progress.save_job_status(
            {"job_id": str(index), "status": "running"}, force=True
        )
    assert len(job_progress._last_write_at) == 3
    assert job_progress.save_job_status(
        {"job_id": "19", "status": "completed"}, force=True
    )
    assert "19" not in job_progress._last_write_at


@pytest.mark.asyncio
@pytest.mark.parametrize("callback_fails", [False, True])
async def test_workflow_releases_artifacts_even_when_callback_fails(
    monkeypatch, callback_fails
) -> None:
    job = JobState(job_id="memory-lifecycle", kind="scrutiny")
    monkeypatch.setattr(s3_artifacts, "_ARTIFACTS_BY_JOB", {})
    monkeypatch.setattr(job_progress, "_last_write_at", {job.job_id: 1.0})
    callback = AsyncMock(
        side_effect=RuntimeError("callback unavailable") if callback_fails else None
    )
    with (
        patch.object(job, "persist", return_value=True),
        patch("extraction_review.api.notify_job_finished", callback),
        patch("extraction_review.api.credit_meter.cleanup", new_callable=AsyncMock),
    ):
        JOBS[job.job_id] = job
        try:
            if callback_fails:
                with pytest.raises(RuntimeError, match="callback unavailable"):
                    await _run_workflow(job, asyncio.sleep(0, result={"ok": True}))
            else:
                await _run_workflow(job, asyncio.sleep(0, result={"ok": True}))
            assert job.job_id not in s3_artifacts._ARTIFACTS_BY_JOB
            assert job.job_id not in job_progress._last_write_at
            assert job.job_id not in JOBS
        finally:
            JOBS.pop(job.job_id, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", [False, True])
async def test_filing_lookup_closes_owned_http_client(fails) -> None:
    from fastapi import HTTPException

    from extraction_review.api import _load_filing_item

    client = Mock()
    client.close = AsyncMock()
    client.beta.agent_data.get = AsyncMock(
        side_effect=RuntimeError("upstream unavailable") if fails else None,
        return_value={"id": "filing"},
    )
    with patch("extraction_review.api.get_llama_cloud_client", return_value=client):
        if fails:
            with pytest.raises(HTTPException):
                await _load_filing_item("filing")
        else:
            await _load_filing_item("filing")
    client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_worker_initialization_failure_releases_per_job_metadata(
    monkeypatch,
) -> None:
    from extraction_review import worker

    job_id = "worker-init-failure"
    monkeypatch.setattr(s3_artifacts, "_ARTIFACTS_BY_JOB", {job_id: {}})
    monkeypatch.setattr(job_progress, "_last_write_at", {job_id: 1.0})
    lease = Mock()
    lease.acquire.return_value = True
    with (
        patch.object(worker, "JobLease", return_value=lease),
        patch.object(worker, "load_job_status", return_value=None),
        patch.object(
            worker,
            "_process_claimed_message",
            AsyncMock(side_effect=RuntimeError("init failed")),
        ),
        pytest.raises(RuntimeError, match="init failed"),
    ):
        await worker.process_message(
            {"job_id": job_id, "kind": "scrutiny", "event": {}}
        )
    assert job_id not in s3_artifacts._ARTIFACTS_BY_JOB
    assert job_id not in job_progress._last_write_at
    lease.release.assert_called_once()
