from unittest.mock import patch

import pytest
from fastapi import HTTPException

from extraction_review.api import JOBS, JobState, _persist_accepted_job


def test_sqs_job_is_not_accepted_without_durable_status() -> None:
    job = JobState(job_id="not-persisted", kind="scrutiny")
    JOBS[job.job_id] = job
    with (
        patch.object(job, "persist", return_value=False),
        patch("extraction_review.api.sqs_enabled", return_value=True),
        pytest.raises(HTTPException) as error,
    ):
        _persist_accepted_job(job)
    assert error.value.status_code == 503
    assert job.job_id not in JOBS


def test_local_job_can_use_in_memory_status() -> None:
    job = JobState(job_id="local-only", kind="scrutiny")
    with (
        patch.object(job, "persist", return_value=False),
        patch("extraction_review.api.sqs_enabled", return_value=False),
    ):
        _persist_accepted_job(job)


def test_durable_sqs_jobs_do_not_accumulate_in_api_memory() -> None:
    job = JobState(job_id="durable-queued", kind="scrutiny")
    JOBS[job.job_id] = job
    with (
        patch.object(job, "persist", return_value=True),
        patch("extraction_review.api.sqs_enabled", return_value=True),
    ):
        _persist_accepted_job(job)
    assert job.job_id not in JOBS


def test_local_retention_does_not_evict_running_jobs() -> None:
    from extraction_review.api import _prune_completed_jobs

    prior = dict(JOBS)
    JOBS.clear()
    try:
        active = JobState(job_id="still-running", kind="scrutiny")
        JOBS[active.job_id] = active
        for index in range(200):
            job = JobState(job_id=f"finished-{index}", kind="scrutiny")
            job.status = "completed"
            JOBS[job.job_id] = job
        _prune_completed_jobs()
        assert len(JOBS) == 129
        assert JOBS[active.job_id] is active
        assert "finished-199" in JOBS
        assert "finished-0" not in JOBS
    finally:
        JOBS.clear()
        JOBS.update(prior)
