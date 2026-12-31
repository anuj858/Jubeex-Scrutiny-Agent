"""Production HTTP API for the JubeeX backend (not the Llama UI).

Run:

    uv run uvicorn extraction_review.api:app --host 0.0.0.0 --port 8000

Protected routes require ``JUBEEX_API_KEY`` and either
``Authorization: Bearer <key>`` or ``X-API-Key: <key>``. An explicit
``JUBEEX_ALLOW_UNAUTHENTICATED=true`` override is available for isolated local use.
"""

from __future__ import annotations

import asyncio
import logging
import os
import uuid
from datetime import UTC, datetime
from typing import Any, ClassVar, Literal

from dotenv import load_dotenv
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from llama_cloud import NotFoundError
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from extraction_review.billing import meter as credit_meter
from extraction_review.billing.routes import router as credit_router

from .annexure_index import AnnexureIndexEvent
from .annexure_index import workflow as annexure_index_workflow
from .callbacks import notify_job_finished
from .clients import get_llama_cloud_client
from .config import EXTRACTED_DATA_COLLECTION as FILING_COLLECTION
from .config import JUBEEX_FILING_TYPES, config_identity
from .extract_record import stamp_review_status
from .job_progress import (
    forget_job_progress,
    load_job_status,
    progress_for_status,
    save_job_status,
)
from .llm import ScrutinyModelError, normalize_model_tier, scrutiny_model
from .logging_utils import silence_http_client_request_logs
from .process_file import (
    CATALOG_JOB_TYPES,
    FileEvent,
    blank_or_placeholder,
    normalize_job_type,
    normalize_sha256,
    parse_edited_flag,
)
from .process_file import workflow as process_file_workflow
from .queue import enqueue_job, sqs_enabled
from .s3_artifacts import forget_recorded_artifacts, recorded_artifacts, set_job_context
from .scrutiny.prompts import ist_calendar_date
from .scrutiny.rules import normalize_completed_checks, special_categories_for_catalog
from .scrutiny_workflow import ScrutinyAfterIndexError, ScrutinyEvent
from .scrutiny_workflow import workflow as scrutiny_workflow
from .split_upload import ui_catalog
from .translation.models import TranslationIn
from .translation.workflow import TranslationEvent
from .translation.workflow import workflow as translation_workflow
from .vector_store import delete_workspace_records

load_dotenv()

logger = logging.getLogger(__name__)
silence_http_client_request_logs()

JobKind = Literal["process_file", "scrutiny", "annexure_index", "translation"]
JobStatus = Literal["running", "completed", "failed"]
ReviewStatus = Literal["pending_review", "approved", "rejected"]


class DocumentIn(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str | None = Field(default=None, examples=["01_Petition.pdf"])
    document_id: str | None = Field(
        default=None, examples=["11aa22bb-33cc-44dd-85ee-66ff77889900"]
    )
    download_url: str | None = Field(
        default=None,
        examples=["https://storage.example/filings/01_Petition.pdf"],
    )
    slot_id: str | None = None
    file_id: str | None = None
    file_hash: str | None = None
    filename: str | None = None
    file_url: str | None = None
    page_span: list[dict[str, int]] | None = None

    @field_validator(
        "name",
        "document_id",
        "download_url",
        "slot_id",
        "file_id",
        "file_hash",
        "filename",
        "file_url",
        mode="before",
    )
    @classmethod
    def _drop_swagger_placeholders(cls, value: object) -> str | None:
        return blank_or_placeholder(value)

    @field_validator("file_hash")
    @classmethod
    def _validate_file_hash(cls, value: str | None) -> str | None:
        return normalize_sha256(value)


class CreateFilingRequest(BaseModel):
    """Body for POST /v1/filings — same fields as process-file start_event."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "job_type": "upload_separate",
                    "filing_type": "SLP_CIVIL",
                    "organization_id": "3f2a9c1e-8b44-4d21-9a70-1c8d4e6b2f11",
                    "workspace_id": "b20c7d91-4e55-48aa-a013-9d6e2f88c104",
                    "user_id": "7b12e4aa-0d55-4c91-b3e8-2a6f19c8d447",
                    "documents": [
                        {
                            "name": "01_Petition.pdf",
                            "document_id": "11aa22bb-33cc-44dd-85ee-66ff77889900",
                            "download_url": "https://storage.example/01_Petition.pdf",
                        }
                    ],
                }
            ]
        }
    )

    job_type: str = Field(examples=["upload_separate", "upload_compiled"])
    filing_type: str | None = Field(
        default=None,
        examples=[
            "SLP_CIVIL",
            "CIVIL_APPEAL",
            "WRIT_PETITION_CRIMINAL",
            "REVIEW_PETITION_CIVIL",
            "MISCELLANEOUS_APPLICATION",
        ],
    )
    organization_id: str | None = None
    workspace_id: str | None = None
    user_id: str | None = None
    team_id: str | None = None
    callback_url: str | None = Field(
        default=None,
        examples=["https://api.jubeex.com/api/v1/webhooks/ai-agent"],
    )
    documents: list[DocumentIn] = Field(default_factory=list)

    @field_validator(
        "job_type",
        "filing_type",
        "organization_id",
        "workspace_id",
        "user_id",
        "callback_url",
        mode="before",
    )
    @classmethod
    def _drop_swagger_placeholders(cls, value: object) -> str | None:
        return blank_or_placeholder(value)

    @model_validator(mode="after")
    def _require_real_job_and_filing_type(self) -> CreateFilingRequest:
        job = (self.job_type or "").strip().lower()
        if not job:
            raise ValueError(
                "job_type must be upload_compiled or upload_separate, "
                "not the Swagger placeholder 'string'"
            )
        self.job_type = job
        catalog_types = set(ui_catalog())
        mode = normalize_job_type(job)
        if mode == "split" or (mode is None and len(self.documents) > 1):
            if not self.filing_type:
                raise ValueError(
                    "filing_type is required for upload_separate. "
                    "Use a real type such as SLP_CIVIL or TRANSFER_PETITION_CIVIL, not 'string' or a test value."
                )
            if catalog_types and self.filing_type not in catalog_types:
                allowed = ", ".join(sorted(catalog_types))
                raise ValueError(
                    f"Unknown filing_type {self.filing_type!r}. Use one of: {allowed}"
                )
        elif (
            self.filing_type and catalog_types and self.filing_type not in catalog_types
        ):
            allowed = ", ".join(sorted(catalog_types))
            raise ValueError(
                f"Unknown filing_type {self.filing_type!r}. Use one of: {allowed}"
            )
        return self


class FilingDocumentsRequest(BaseModel):
    """Shared body for split-petition / verify / extract / index."""

    model_config = ConfigDict(extra="ignore")
    allow_missing_filing_type: ClassVar[bool] = False

    filing_type: str | None = Field(
        default=None,
        examples=["SLP_CIVIL"],
    )
    court: str | None = Field(
        default=None,
        examples=["sci"],
        description="Court code. sci is the Supreme Court of India.",
    )
    organization_id: str | None = None
    workspace_id: str | None = None
    user_id: str | None = None
    team_id: str | None = None
    agent_data_id: str | None = None
    callback_url: str | None = Field(
        default=None,
        examples=["https://api.jubeex.com/api/v1/webhooks/ai-agent"],
    )
    documents: list[DocumentIn] = Field(default_factory=list)

    @field_validator(
        "filing_type",
        "court",
        "organization_id",
        "workspace_id",
        "user_id",
        "agent_data_id",
        "callback_url",
        mode="before",
    )
    @classmethod
    def _drop_swagger_placeholders(cls, value: object) -> str | None:
        return blank_or_placeholder(value)

    @model_validator(mode="after")
    def _require_filing_type_and_documents(self) -> FilingDocumentsRequest:
        if not self.filing_type and not self.allow_missing_filing_type:
            raise ValueError(
                "filing_type is required. Use a real type such as SLP_CIVIL."
            )
        catalog_types = set(ui_catalog())
        if catalog_types and self.filing_type not in catalog_types:
            allowed = ", ".join(sorted(catalog_types))
            raise ValueError(
                f"Unknown filing_type {self.filing_type!r}. Use one of: {allowed}"
            )
        if not self.documents:
            raise ValueError("documents[] is required")
        return self


class ExtractFrontRequest(FilingDocumentsRequest):
    """Compiled-PDF intake, where the filing type may be classified by the agent."""

    allow_missing_filing_type: ClassVar[bool] = True

    @model_validator(mode="after")
    def _require_filing_type_and_documents(self) -> ExtractFrontRequest:
        if not self.documents:
            raise ValueError("documents[] is required")
        if self.filing_type:
            catalog_types = set(ui_catalog())
            if catalog_types and self.filing_type not in catalog_types:
                allowed = ", ".join(sorted(catalog_types))
                raise ValueError(
                    f"Unknown filing_type {self.filing_type!r}. Use one of: {allowed}"
                )
        return self


class IndexFilingRequest(FilingDocumentsRequest):
    """Body for POST /v1/filings/{id}/index (vector index, then nested defects).

    Runs process_file ``index_parsed`` (Pinecone first, then scrutiny). The
    JubeeX backend records the job on ``scrutiny_jobs`` and receives a
    SCRUTINY_* webhook when it finishes.
    """

    edited: bool = Field(
        default=False,
        description=(
            "Same on index and reindex. false reuses the saved parse and does "
            "not parse. true parses only documents whose file hash differs."
        ),
    )
    version: int = Field(
        examples=[1],
        description=(
            "Scrutiny run number from the filing app. The first scrutiny is "
            "1, the first re-run is 2, and the next is 3. The folder is v "
            "plus this integer, with no zero-padding. edited does not choose "
            "the folder."
        ),
    )
    model_tier: str = Field(
        examples=["low"],
        description=(
            "Required defect-check tier. low, medium, and high select "
            "SCRUTINY_MODEL_LOW, SCRUTINY_MODEL_MEDIUM, and SCRUTINY_MODEL_HIGH."
        ),
    )
    parsed_slots: list[str] = Field(default_factory=list)
    special_categories: list[str] = Field(
        default_factory=list,
        examples=[["Tax Matters", "PIL"]],
        description=(
            "Special categories selected for this index or reindex. The same "
            "array is sent as special_category. [] runs no special-category "
            "defects. A slash inside one name stays one category."
        ),
    )
    special_category: list[str] = Field(
        default_factory=list,
        examples=[["Tax Matters", "PIL"]],
        description=(
            "Same array as special_categories. The comma-separated text is "
            "only the stored matter field, not this request."
        ),
    )
    completed_checks: list[str] = Field(
        default_factory=list,
        examples=[["D-12", "D-44", "D-55"]],
        description=(
            "Catalogue check ids to leave out of this run's defect select. "
            "Several ids is the normal case. [] runs every selected defect. "
            "The same array is accepted on index, reindex, and scrutiny."
        ),
    )

    @field_validator("edited", mode="before")
    @classmethod
    def _coerce_edited(cls, value: object) -> bool:
        return parse_edited_flag(value)

    @field_validator("version", mode="before")
    @classmethod
    def _require_version(cls, value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("version must be an integer >= 1")
        return value

    @field_validator("model_tier", mode="before")
    @classmethod
    def _require_model_tier(cls, value: object) -> str:
        return normalize_model_tier(value)

    @field_validator("parsed_slots", mode="before")
    @classmethod
    def _clean_parsed_slots(cls, value: object) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            text = blank_or_placeholder(value)
            return [text] if text else []
        if isinstance(value, list):
            slots: list[str] = []
            for item in value:
                cleaned = blank_or_placeholder(item)
                if cleaned:
                    slots.append(cleaned)
            return slots
        return []

    @field_validator("special_category", "special_categories", mode="before")
    @classmethod
    def _clean_special_categories(cls, value: object) -> list[str]:
        return _special_category_array(value)

    @field_validator("completed_checks", mode="before")
    @classmethod
    def _clean_completed_checks(cls, value: object) -> list[str]:
        return normalize_completed_checks(value)

    def selected_special_categories(self) -> list[str]:
        """The array from either request field. Empty means none selected."""
        chosen: list[str] = []
        for name in [*self.special_categories, *self.special_category]:
            if name not in chosen:
                chosen.append(name)
        return chosen


class UpdateFilingRequest(BaseModel):
    """Set Agent Data review status. The Llama UI is not required."""

    model_config = ConfigDict(extra="ignore")

    status: ReviewStatus = Field(examples=["approved"])


class CreateScrutinyRequest(BaseModel):
    """Defects-only locators. ``model_tier`` is required."""

    model_config = ConfigDict(extra="ignore")

    model_tier: str = Field(
        examples=["medium"],
        description=(
            "Required defect-check tier. low, medium, and high select "
            "SCRUTINY_MODEL_LOW, SCRUTINY_MODEL_MEDIUM, and SCRUTINY_MODEL_HIGH."
        ),
    )
    file_hash: str | None = Field(
        default=None,
        examples=["8adf76ba0ba44d4561ab5a4ad88e3d6e97e56a32010ac8c08f39b5f8c1d01340"],
    )
    file_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("file_url", "download_url"),
        examples=["https://storage.example/filings/Defect_SLP_Civil.pdf"],
    )
    callback_url: str | None = Field(
        default=None,
        examples=["https://api.jubeex.com/api/v1/webhooks/ai-agent"],
    )
    organization_id: str | None = None
    user_id: str | None = None
    team_id: str | None = None
    workspace_id: str | None = None
    filing_type: str | None = Field(
        default=None,
        examples=["SLP_CIVIL"],
        description="Petition type used to select catalogue defects.",
    )
    court: str | None = Field(
        default=None,
        examples=["sci"],
        description="Court code. sci is the Supreme Court of India.",
    )
    special_category: str | None = Field(
        default=None,
        examples=["Eviction Matters", "N/A"],
        description=(
            "Optional matter subtype. Null, omitted, or N/A skips every "
            "catalogue defect that has a special_category."
        ),
    )
    completed_checks: list[str] = Field(
        default_factory=list,
        examples=[["D-12", "D-44", "D-55"]],
        description=(
            "Catalogue check ids to leave out of this run's defect select. "
            "Several ids is the normal case. [] runs every selected defect."
        ),
    )

    @field_validator("model_tier", mode="before")
    @classmethod
    def _require_model_tier(cls, value: object) -> str:
        return normalize_model_tier(value)

    @field_validator("completed_checks", mode="before")
    @classmethod
    def _clean_completed_checks(cls, value: object) -> list[str]:
        return normalize_completed_checks(value)

    @field_validator(
        "file_hash",
        "file_url",
        "callback_url",
        "organization_id",
        "workspace_id",
        "filing_type",
        "court",
        "special_category",
        mode="before",
    )
    @classmethod
    def _drop_swagger_placeholders(cls, value: object) -> str | None:
        return blank_or_placeholder(value)


class AnnexureIndexRequest(BaseModel):
    """Annexure ids to describe. PDFs are already in Pinecone."""

    model_config = ConfigDict(extra="ignore")

    annexures: list[str] = Field(
        min_length=1,
        examples=[["annexure_p1", "annexure_p2", "annexure_p3"]],
    )

    @field_validator("annexures", mode="before")
    @classmethod
    def _clean_annexures(cls, value: object) -> list[str]:
        if value is None:
            return []
        items = [value] if isinstance(value, str) else value
        if not isinstance(items, list):
            return []
        cleaned: list[str] = []
        for item in items:
            text = blank_or_placeholder(item)
            if text:
                cleaned.append(text)
        return cleaned

    @model_validator(mode="after")
    def _require_annexures(self) -> AnnexureIndexRequest:
        if not self.annexures:
            raise ValueError("annexures must contain at least one annexure id")
        return self


class JobAccepted(BaseModel):
    job_id: str
    status: Literal["accepted"] = "accepted"
    poll_url: str


class TranslationJobOut(BaseModel):
    """Public poll body for a translation job. Internal reader and token counts stay off it."""

    job_id: str
    kind: Literal["translation"] = "translation"
    status: JobStatus
    progress: int = Field(default=0, ge=0, le=100)
    stage: str | None = None
    stage_message: str | None = None
    result: dict[str, Any] | None = None
    error: str | None = None


_SUGGESTION_FIELDS = (
    "serial",
    "id",
    "page",
    "sentence",
    "source_word",
    "current",
    "alternatives",
    "reason",
    "legal_effect",
)


def _public_suggestion(item: dict[str, Any], serial: int) -> dict[str, Any]:
    public = {field: item.get(field) for field in _SUGGESTION_FIELDS}
    public["serial"] = serial
    return public


def public_translation_result(result: dict[str, Any] | None) -> dict[str, Any] | None:
    """The English file, the cost, and the verdict-word suggestions."""
    if not isinstance(result, dict):
        return None
    usage = result.get("usage") if isinstance(result.get("usage"), dict) else {}
    raw = result.get("suggestions")
    items = [
        item
        for item in (raw if isinstance(raw, list) else [])
        if isinstance(item, dict)
    ]
    suggestions = [
        _public_suggestion(item, serial) for serial, item in enumerate(items, start=1)
    ]
    return {
        "pdf_url": result.get("pdf_url"),
        "usage": {"cost_usd": usage.get("cost_usd")},
        "suggestions": suggestions,
    }


def public_translation_job(record: JobRecordOut) -> TranslationJobOut:
    result = record.result if record.status == "completed" else None
    return TranslationJobOut(
        job_id=record.job_id,
        status=record.status,
        progress=record.progress,
        stage=record.stage,
        stage_message=record.stage_message,
        result=public_translation_result(result) if result is not None else None,
        error=record.error,
    )


class JobRecordOut(BaseModel):
    job_id: str
    kind: JobKind
    status: JobStatus
    organization_id: str | None = None
    workspace_id: str | None = None
    user_id: str | None = None
    team_id: str | None = None
    agent_data_id: str | None = None
    progress: int = Field(
        default=0,
        ge=0,
        le=100,
        description="Approximate completion 0–100 from workflow stage events.",
    )
    stage: str | None = None
    stage_message: str | None = None
    has_duplicates: bool | None = Field(
        default=None,
        description="True if any document part in the split has duplicate=True",
    )
    result: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Job payload. result.artifacts.visual is the D093 last-page mark "
            "index (S3 visualfiles / agent-visual). Absent document types are "
            "omitted from visual_index.targets."
        ),
    )
    error: str | None = None
    created_at: str
    updated_at: str | None = None
    completed_at: str | None = None
    callback_delivered: bool = False


class JobState:
    def __init__(
        self,
        *,
        job_id: str,
        kind: JobKind,
        organization_id: str | None = None,
        workspace_id: str | None = None,
        user_id: str | None = None,
        team_id: str | None = None,
    ) -> None:
        self.job_id = job_id
        self.kind = kind
        self.status: JobStatus = "running"
        self.organization_id = organization_id
        self.workspace_id = workspace_id
        self.user_id = user_id
        self.team_id = team_id
        self.agent_data_id: str | None = None
        self.result: dict[str, Any] | None = None
        self.error: str | None = None
        self.callback_url: str | None = None
        self.event_id: str = str(uuid.uuid4())
        now = datetime.now(UTC).isoformat()
        self.created_at = now
        self.updated_at: str | None = now
        self.completed_at: str | None = None
        self.progress: int = 2
        self.stage: str | None = "queued"
        self.stage_message: str | None = "Job accepted"
        # Webhook event family. /index runs process_file (vector + nested
        # defects) but the JubeeX backend stores it on scrutiny_jobs.
        self.callback_kind: JobKind = kind
        self.callback_delivered = False

    def as_out(self) -> JobRecordOut:
        has_duplicates = None
        if isinstance(self.result, dict) and "has_duplicates" in self.result:
            has_duplicates = bool(self.result["has_duplicates"])
        return JobRecordOut(
            job_id=self.job_id,
            kind=self.kind,
            status=self.status,
            organization_id=self.organization_id,
            workspace_id=self.workspace_id,
            user_id=self.user_id,
            team_id=self.team_id,
            agent_data_id=self.agent_data_id,
            progress=self.progress,
            stage=self.stage,
            stage_message=self.stage_message,
            has_duplicates=has_duplicates,
            result=self.result,
            error=self.error,
            created_at=self.created_at,
            updated_at=self.updated_at,
            completed_at=self.completed_at,
            callback_delivered=self.callback_delivered,
        )

    def persist(self, *, force: bool = False) -> bool:
        return save_job_status(self.as_out().model_dump(mode="json"), force=force)

    def bump_progress(
        self,
        percent: int,
        *,
        stage: str | None = None,
        message: str | None = None,
        force: bool = False,
    ) -> None:
        changed = False
        if percent > self.progress:
            self.progress = min(100, percent)
            changed = True
        if stage and stage != self.stage:
            self.stage = stage
            changed = True
        if message:
            cleaned = message.strip()[:240]
            if cleaned != self.stage_message:
                self.stage_message = cleaned
                changed = True
        if changed or force:
            self.updated_at = datetime.now(UTC).isoformat()
            self.persist(force=force)


JOBS: dict[str, JobState] = {}
_MAX_LOCAL_COMPLETED_JOBS = 128


def _prune_completed_jobs() -> None:
    completed = [
        job_id for job_id, job in JOBS.items()
        if job.status in {"completed", "failed"}
    ]
    for job_id in completed[:-_MAX_LOCAL_COMPLETED_JOBS]:
        JOBS.pop(job_id, None)


def _persist_accepted_job(job: JobState) -> None:
    _prune_completed_jobs()
    persisted = job.persist(force=True)
    if not sqs_enabled():
        return
    JOBS.pop(job.job_id, None)
    if persisted:
        # Queue workers own execution; the API polls the durable S3 snapshot.
        forget_job_progress(job.job_id)
        return
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="Job status storage is unavailable; the job was not queued",
    )


def _apply_event_progress(job: JobState, event: Any) -> None:
    # ScrutinyPartial carries completed/total — the only signal that moves %
    # while dozens of defect checks run (Status text alone stays on "checking").
    completed = getattr(event, "completed", None)
    total = getattr(event, "total", None)
    if (
        (job.callback_kind or job.kind) == "scrutiny"
        and isinstance(completed, int)
        and isinstance(total, int)
        and total > 0
    ):
        ratio = min(max(completed, 0), total) / total
        # Keep report generation distinct from defect execution. Reaching 92%
        # while checks or snapshot writes are still active makes the UI look
        # stalled, so checks occupy 20% → 88% and the report stage owns 92%.
        percent = 20 + int(68 * ratio)
        job.bump_progress(
            percent,
            stage="checking",
            message=f"Checked {completed}/{total} defects",
        )
        return
    message = getattr(event, "message", None)
    if not isinstance(message, str) or not message.strip():
        return
    percent, stage = progress_for_status(message, kind=job.callback_kind or job.kind)
    # Persist stage transitions immediately. The normal S3 write throttle can
    # otherwise retain a short-lived message such as "skipping classify" for
    # the entire LlamaSplit wait, even though the job has moved to splitting.
    job.bump_progress(
        percent,
        stage=stage,
        message=message,
        force=stage != job.stage,
    )


def _serialize_result(result: Any) -> dict[str, Any]:
    if hasattr(result, "model_dump"):
        payload = result.model_dump(mode="json")
        payload["type"] = type(result).__name__
        verified = payload.pop("verified_documents", None) or []
        if payload.get("match") is not None:
            docs = verified or [
                item
                for item in (payload.get("documents") or [])
                if isinstance(item, dict) and "match" in item
            ]
            payload = {
                "type": "DocumentsVerified",
                "match": bool(payload.get("match")),
                "documents": [
                    {
                        "name": item.get("name"),
                        "match": bool(item.get("match")),
                    }
                    for item in docs
                    if isinstance(item, dict)
                ],
            }
        return payload
    if isinstance(result, dict):
        return result
    return {"result": result}


def _agent_data_id_from(payload: dict[str, Any]) -> str | None:
    report = payload.get("report")
    if isinstance(report, dict) and report.get("agent_data_id"):
        return str(report["agent_data_id"])
    for key in ("agent_data_id", "result"):
        value = payload.get(key)
        if isinstance(value, str) and value.startswith("agd-"):
            return value
        if isinstance(value, str) and key == "agent_data_id" and value:
            return value
    return None


def _scrutiny_after_index_error(exc: BaseException) -> ScrutinyAfterIndexError | None:
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        if isinstance(current, ScrutinyAfterIndexError):
            return current
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return None


async def _run_workflow(
    job: JobState,
    handler: Any,
    *,
    require_durable_status: bool = False,
    max_runtime_seconds: int | None = None,
) -> bool:
    set_job_context(
        job.job_id,
        job.organization_id,
        job.workspace_id,
        preserve_version=True,
    )
    job.bump_progress(5, stage="starting", message="Workflow started", force=True)
    cancelled = False
    try:
        async with asyncio.timeout(max_runtime_seconds):
            stream = getattr(handler, "stream_events", None)
            if callable(stream):
                async for event in stream():
                    _apply_event_progress(job, event)
            result = await handler
        payload = _serialize_result(result)
        artifacts = recorded_artifacts(job.job_id)
        if artifacts:
            payload["artifacts"] = artifacts
        job.result = payload
        job.agent_data_id = _agent_data_id_from(payload)
        job.status = "completed"
        job.progress = 100
        job.stage = "completed"
        job.stage_message = "Job completed"
    except TimeoutError:
        logger.error(
            "Job %s exceeded the %ss workflow deadline",
            job.job_id,
            max_runtime_seconds,
        )
        job.status = "failed"
        job.error = (
            f"Workflow exceeded its {max_runtime_seconds}s deadline; retry the job"
        )
        job.stage = "failed"
        job.stage_message = job.error[:240]
    except Exception as exc:
        nested = _scrutiny_after_index_error(exc)
        if nested is not None:
            logger.exception(
                "Job %s failed after index: scrutiny defects did not run",
                job.job_id,
            )
            job.status = "failed"
            job.error = str(nested)
            job.agent_data_id = nested.agent_data_id
            job.result = {"agent_data_id": nested.agent_data_id}
        else:
            logger.exception("Job %s failed", job.job_id)
            job.status = "failed"
            job.error = str(exc)
        job.stage = "failed"
        job.stage_message = (job.error or "Job failed")[:240]
    except asyncio.CancelledError:
        cancelled = True
        job.stage = "retrying"
        job.stage_message = "Worker stopped before completion; awaiting retry"
        raise
    finally:
        persisted = False
        try:
            if not cancelled:
                await credit_meter.cleanup()
            job.updated_at = datetime.now(UTC).isoformat()
            if not cancelled:
                job.completed_at = job.updated_at
            artifacts = recorded_artifacts(job.job_id)
            if job.result is None and artifacts:
                job.result = {"artifacts": artifacts}
            elif isinstance(job.result, dict) and artifacts:
                job.result["artifacts"] = artifacts
            if cancelled:
                job.persist(force=True)
            else:
                persisted = job.persist(force=True)
                if persisted or not require_durable_status:
                    job.callback_delivered = bool(
                        await notify_job_finished(
                            callback_url=job.callback_url,
                            job_id=job.job_id,
                            kind=job.callback_kind or job.kind,
                            status=job.status,
                            agent_data_id=job.agent_data_id,
                            organization_id=job.organization_id,
                            workspace_id=job.workspace_id,
                            error=job.error,
                            result=job.result,
                            artifacts=artifacts,
                            event_id=job.event_id,
                        )
                    )
                    persisted = job.persist(force=True) and persisted
                if require_durable_status and not persisted:
                    raise RuntimeError(
                        f"Could not persist terminal status for {job.job_id}"
                    )
        finally:
            # Durable snapshots/callbacks now own the artifact manifest. Keep
            # no per-job bookkeeping after completion, including failure paths.
            forget_recorded_artifacts(job.job_id)
            forget_job_progress(job.job_id)
            if persisted and not cancelled:
                JOBS.pop(job.job_id, None)
            _prune_completed_jobs()
    return job.callback_delivered


async def _start_process_file(job: JobState, event: FileEvent) -> None:
    credit_meter.configure(job.job_id, event)
    set_job_context(
        job.job_id,
        job.organization_id,
        job.workspace_id,
        artifact_version=event.version,
    )
    handler = process_file_workflow.run(start_event=event)
    await _run_workflow(job, handler)


def _file_event_http(payload: dict[str, Any]) -> FileEvent:
    try:
        return FileEvent(**payload)
    except (ValidationError, ValueError) as exc:
        if isinstance(exc, ValidationError):
            detail = [
                {"loc": list(err.get("loc") or ()), "msg": err.get("msg")}
                for err in exc.errors()
            ]
        else:
            detail = str(exc)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=detail,
        ) from exc


def _accept_process_file(
    event: FileEvent,
    *,
    callback_url: str | None,
    background_tasks: BackgroundTasks,
    callback_kind: JobKind | None = None,
) -> JobAccepted:
    if credit_meter.enabled():
        try:
            credit_meter.validate(event)
        except credit_meter.store.CreditError as exc:
            raise HTTPException(422, str(exc)) from exc
    job_id = str(uuid.uuid4())
    job = JobState(
        job_id=job_id,
        kind="process_file",
        organization_id=event.organization_id,
        workspace_id=event.workspace_id,
        user_id=event.user_id,
        team_id=event.team_id,
    )
    job.callback_url = callback_url
    if callback_kind:
        job.callback_kind = callback_kind
    JOBS[job_id] = job
    _persist_accepted_job(job)
    if sqs_enabled():
        enqueue_job(
            {
                "job_id": job_id,
                "kind": "process_file",
                "callback_kind": job.callback_kind,
                "event_id": job.event_id,
                "callback_url": job.callback_url,
                "event": event.model_dump(exclude_none=True),
            }
        )
    else:
        background_tasks.add_task(_start_process_file, job, event)
    return JobAccepted(job_id=job_id, poll_url=f"/v1/jobs/{job_id}")


async def _start_translation(job: JobState, event: TranslationEvent) -> None:
    credit_meter.configure(job.job_id, event)
    set_job_context(job.job_id, job.organization_id, job.workspace_id)
    handler = translation_workflow.run(start_event=event)
    await _run_workflow(job, handler)


def _accept_translation(
    event: TranslationEvent,
    *,
    callback_url: str | None,
    background_tasks: BackgroundTasks,
) -> JobAccepted:
    if credit_meter.enabled():
        try:
            credit_meter.validate(event)
        except credit_meter.store.CreditError as exc:
            raise HTTPException(422, str(exc)) from exc
    job_id = str(uuid.uuid4())
    job = JobState(
        job_id=job_id,
        kind="translation",
        organization_id=event.organization_id,
        user_id=event.user_id,
        team_id=event.team_id,
    )
    job.callback_url = callback_url
    job.callback_kind = "translation"
    JOBS[job_id] = job
    _persist_accepted_job(job)
    if sqs_enabled():
        enqueue_job(
            {
                "job_id": job_id,
                "kind": "translation",
                "callback_kind": job.callback_kind,
                "event_id": job.event_id,
                "callback_url": job.callback_url,
                "event": event.model_dump(exclude_none=True),
            }
        )
    else:
        background_tasks.add_task(_start_translation, job, event)
    return JobAccepted(job_id=job_id, poll_url=f"/v1/jobs/{job_id}")


async def _start_scrutiny(job: JobState, event: ScrutinyEvent) -> None:
    credit_meter.configure(job.job_id, event)
    set_job_context(
        job.job_id,
        job.organization_id,
        job.workspace_id,
        artifact_version=event.version,
    )
    handler = scrutiny_workflow.run(start_event=event)
    await _run_workflow(job, handler)


def require_api_key(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    expected = (os.getenv("JUBEEX_API_KEY") or "").strip()
    if not expected:
        if (os.getenv("JUBEEX_ALLOW_UNAUTHENTICATED") or "").strip().lower() in {
            "1",
            "true",
            "yes",
        }:
            return
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API authentication is not configured",
        )
    token = (x_api_key or "").strip()
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    if token != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )


def _cors_origins() -> list[str]:
    raw = (os.getenv("JUBEEX_CORS_ORIGINS") or "*").strip()
    if raw == "*":
        return ["*"]
    return [item.strip() for item in raw.split(",") if item.strip()]


app = FastAPI(
    title="JubeeX Scrutiny API",
    version="1.0.0",
    description=(
        "Production endpoints for the JubeeX backend. "
        "Start a filing, poll the job, fetch Agent Data, then run scrutiny."
    ),
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(credit_router(require_api_key))


@app.get("/v1/health", tags=["health"])
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/catalog", tags=["catalog"], dependencies=[Depends(require_api_key)])
async def catalog() -> dict[str, Any]:
    return {
        "filing_types": list(JUBEEX_FILING_TYPES),
        "special_categories": special_categories_for_catalog(),
        "split_upload_types": ui_catalog(),
        "collection": FILING_COLLECTION,
        "job_types": list(CATALOG_JOB_TYPES),
        "config": config_identity(),
    }


@app.post(
    "/v1/filings",
    response_model=JobAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["filings"],
    dependencies=[Depends(require_api_key)],
)
async def create_filing(
    body: CreateFilingRequest,
    background_tasks: BackgroundTasks,
) -> JobAccepted:
    payload = body.model_dump(exclude_none=True)
    payload.pop("callback_url", None)
    event = _file_event_http(payload)
    return _accept_process_file(
        event,
        callback_url=body.callback_url,
        background_tasks=background_tasks,
    )


@app.post(
    "/v1/translations",
    response_model=JobAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["translations"],
    dependencies=[Depends(require_api_key)],
)
async def create_translation(
    body: TranslationIn,
    background_tasks: BackgroundTasks,
) -> JobAccepted:
    """Translate one PDF into an English PDF and DOCX. Poll GET /v1/jobs/{job_id}."""
    event = TranslationEvent(
        model_tier=body.model_tier,
        download_url=body.resolved_pdf_url(),
        organization_id=body.organization_id,
        translation_id=body.translation_id,
        team_id=body.team_id,
        user_id=body.user_id,
        translated=body.translated,
    )
    return _accept_translation(
        event,
        callback_url=body.callback_url,
        background_tasks=background_tasks,
    )


def _accept_split_petition(
    body: FilingDocumentsRequest,
    background_tasks: BackgroundTasks,
) -> JobAccepted:
    payload = body.model_dump(exclude_none=True)
    payload.pop("callback_url", None)
    payload["job_type"] = "split_petition"
    event = _file_event_http(payload)
    return _accept_process_file(
        event,
        callback_url=body.callback_url,
        background_tasks=background_tasks,
    )


@app.post(
    "/v1/filings/split-petition",
    response_model=JobAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["filings"],
    dependencies=[Depends(require_api_key)],
)
async def split_petition(
    body: FilingDocumentsRequest,
    background_tasks: BackgroundTasks,
) -> JobAccepted:
    """Skip LlamaClassify. Page labels follow SPLIT_ENGINE for v1 and v2."""
    return _accept_split_petition(body, background_tasks)


@app.post(
    "/v2/filings/split-petition",
    response_model=JobAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["filings"],
    dependencies=[Depends(require_api_key)],
)
async def split_petition_v2(
    body: FilingDocumentsRequest,
    background_tasks: BackgroundTasks,
) -> JobAccepted:
    """Same request and split JSON as v1. SPLIT_ENGINE selects LlamaSplit or Jev."""
    return _accept_split_petition(body, background_tasks)


@app.post(
    "/v1/filings/verify-document",
    response_model=JobAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["filings"],
    dependencies=[Depends(require_api_key)],
)
async def verify_document(
    body: FilingDocumentsRequest,
    background_tasks: BackgroundTasks,
) -> JobAccepted:
    payload = body.model_dump(exclude_none=True)
    payload.pop("callback_url", None)
    payload["job_type"] = "verify_document"
    event = _file_event_http(payload)
    return _accept_process_file(
        event,
        callback_url=body.callback_url,
        background_tasks=background_tasks,
    )


@app.post(
    "/v1/filings/extract",
    response_model=JobAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["filings"],
    dependencies=[Depends(require_api_key)],
)
async def extract_only(
    body: FilingDocumentsRequest,
    background_tasks: BackgroundTasks,
) -> JobAccepted:
    payload = body.model_dump(exclude_none=True)
    payload.pop("callback_url", None)
    payload["job_type"] = "extract_only"
    event = _file_event_http(payload)
    return _accept_process_file(
        event,
        callback_url=body.callback_url,
        background_tasks=background_tasks,
    )


@app.post(
    "/v1/filings/extract-front",
    response_model=JobAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["filings"],
    dependencies=[Depends(require_api_key)],
)
async def extract_front(
    body: ExtractFrontRequest,
    background_tasks: BackgroundTasks,
) -> JobAccepted:
    """Same body as extract, with one compiled PDF. Parses the whole PDF once."""
    payload = body.model_dump(exclude_none=True)
    payload.pop("callback_url", None)
    payload.pop("special_category", None)
    payload["job_type"] = "extract_front"
    event = _file_event_http(payload)
    return _accept_process_file(
        event,
        callback_url=body.callback_url,
        background_tasks=background_tasks,
    )


@app.get(
    "/v1/jobs/{job_id}",
    response_model=JobRecordOut | TranslationJobOut,
    tags=["jobs"],
    operation_id="getJob",
    summary=(
        "Poll a filing job; result.artifacts.visual is the D093 last-page mark index"
    ),
    dependencies=[Depends(require_api_key)],
)
async def get_job(job_id: str) -> JobRecordOut | TranslationJobOut:
    # Prefer S3 snapshot so API can poll jobs running on the SQS worker.
    stored = load_job_status(job_id)
    record: JobRecordOut | None = None
    if stored:
        try:
            record = JobRecordOut.model_validate(stored)
        except ValidationError:
            logger.warning("Invalid stored job status for %s", job_id, exc_info=True)
    if record is None:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Unknown job_id")
        record = job.as_out()
    if record.kind == "translation":
        return public_translation_job(record)
    return record


def _as_data_dict(data: Any) -> dict[str, Any]:
    if hasattr(data, "model_dump"):
        dumped = data.model_dump(mode="json")
        return dumped if isinstance(dumped, dict) else {}
    if isinstance(data, dict):
        return dict(data)
    return {}


def _assert_filing_scope(
    data: dict[str, Any],
    *,
    organization_id: str | None,
    workspace_id: str | None,
) -> None:
    raw_metadata = data.get("metadata")
    metadata: dict[str, Any] = raw_metadata if isinstance(raw_metadata, dict) else {}
    raw_vector = metadata.get("vector_index")
    vector: dict[str, Any] = raw_vector if isinstance(raw_vector, dict) else {}
    for label, requested in (
        ("organization_id", organization_id),
        ("workspace_id", workspace_id),
    ):
        if not requested:
            continue
        stored = str(vector.get(label) or metadata.get(label) or data.get(label) or "")
        if not stored or stored != requested:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Filing does not belong to the requested {label}",
            )


async def prepare_extracted_filing_for_scrutiny(
    agent_data_id: str,
    *,
    organization_id: str | None = None,
    workspace_id: str | None = None,
) -> None:
    """Move LlamaExtract job status off the review-status field before the worker runs."""
    client = get_llama_cloud_client()
    try:
        try:
            item = await client.beta.agent_data.get(agent_data_id)
        except Exception:
            logger.warning(
                "Could not load Agent Data %s before scrutiny; worker will load it",
                agent_data_id,
                exc_info=True,
            )
            return
        data = _as_data_dict(getattr(item, "data", None))
        _assert_filing_scope(
            data, organization_id=organization_id, workspace_id=workspace_id
        )
        current = str(data.get("status") or "").strip().lower()
        if current == "rejected":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Scrutiny cannot run on a rejected filing.",
            )
        stamped = stamp_review_status(data)
        if str(stamped.get("status") or "").strip().lower() == current:
            return
        try:
            await client.beta.agent_data.update(agent_data_id, data=stamped)
            logger.info(
                "Normalized Agent Data %s status %r → pending_review before scrutiny",
                agent_data_id,
                data.get("status"),
            )
        except Exception:
            logger.warning(
                "Could not normalize Agent Data %s status before scrutiny",
                agent_data_id,
                exc_info=True,
            )
    finally:
        await client.close()


async def _require_scrutiny_before_annexure_index(agent_data_id: str) -> None:
    """Annexure descriptions run only after defects have been saved."""
    item = await _load_filing_item(agent_data_id)
    data = _as_data_dict(getattr(item, "data", None))
    raw_metadata = data.get("metadata")
    metadata: dict[str, Any] = raw_metadata if isinstance(raw_metadata, dict) else {}
    if not metadata.get("scrutiny_report"):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Annexure index runs after scrutiny. Run index or scrutiny first.",
        )


def _filing_out(agent_data_id: str, item: Any, data: Any) -> dict[str, Any]:
    data = _as_data_dict(data)
    metadata = dict(data.get("metadata") or {})
    report = metadata.get("scrutiny_report")
    vector = metadata.get("vector_index") or {}
    if report:
        from .scrutiny.schema import scrutiny_report_is_current

        metadata["scrutiny_report_status"] = (
            "current"
            if scrutiny_report_is_current(
                report,
                file_hash=str(data.get("file_hash") or "") or None,
                index_generation=str(vector.get("generation") or "") or None,
            )
            else "stale"
        )
        data["metadata"] = metadata
    return {
        "id": getattr(item, "id", agent_data_id),
        "collection": FILING_COLLECTION,
        "data": data,
    }


async def _load_filing_item(agent_data_id: str) -> Any:
    client = get_llama_cloud_client()
    try:
        return await client.beta.agent_data.get(agent_data_id)
    except NotFoundError as exc:
        logger.info("Agent Data %s was not found", agent_data_id)
        raise HTTPException(
            status_code=404,
            detail=f"Filing not found: {agent_data_id}",
        ) from exc
    except Exception as exc:
        logger.exception("Failed to load Agent Data %s", agent_data_id)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Could not verify the filing with LlamaCloud.",
        ) from exc
    finally:
        await client.close()


async def _require_filing_for_index(
    agent_data_id: str,
    *,
    organization_id: str | None = None,
    workspace_id: str | None = None,
) -> None:
    item = await _load_filing_item(agent_data_id)
    _assert_filing_scope(
        _as_data_dict(getattr(item, "data", None)),
        organization_id=organization_id,
        workspace_id=workspace_id,
    )


@app.patch(
    "/v1/filings/{agent_data_id}",
    tags=["filings"],
    dependencies=[Depends(require_api_key)],
)
async def update_filing(
    agent_data_id: str,
    body: UpdateFilingRequest,
) -> dict[str, Any]:
    """Set review status (`approved` / `rejected` / `pending_review`) without the Llama UI."""
    item = await _load_filing_item(agent_data_id)
    data = _as_data_dict(getattr(item, "data", None))
    data["status"] = body.status
    client = get_llama_cloud_client()
    try:
        updated = await client.beta.agent_data.update(agent_data_id, data=data)
    except Exception as exc:
        logger.exception("Failed to update Agent Data %s", agent_data_id)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to update filing status: {exc}",
        ) from exc
    finally:
        await client.close()
    return _filing_out(
        agent_data_id,
        updated,
        _as_data_dict(getattr(updated, "data", None) or data),
    )


def _require_configured_scrutiny_model(tier: str) -> str:
    """Reject a tier whose env model is empty before any job side effect."""
    try:
        return scrutiny_model(tier)
    except ScrutinyModelError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc


def _accept_scrutiny(
    *,
    event: ScrutinyEvent,
    callback_url: str | None,
    background_tasks: BackgroundTasks,
) -> JobAccepted:
    """Queue a defects-only scrutiny job (kind=scrutiny → SCRUTINY_* webhooks)."""
    if credit_meter.enabled():
        try:
            credit_meter.validate(event)
        except credit_meter.store.CreditError as exc:
            raise HTTPException(422, str(exc)) from exc
    job_id = str(uuid.uuid4())
    job = JobState(
        job_id=job_id,
        kind="scrutiny",
        user_id=event.user_id,
        team_id=event.team_id,
        organization_id=event.organization_id,
        workspace_id=event.workspace_id,
    )
    job.callback_url = callback_url
    job.callback_kind = "scrutiny"
    JOBS[job_id] = job
    _persist_accepted_job(job)
    if sqs_enabled():
        enqueue_job(
            {
                "job_id": job_id,
                "kind": "scrutiny",
                "callback_kind": "scrutiny",
                "event_id": job.event_id,
                "callback_url": job.callback_url,
                "event": event.model_dump(exclude_none=True),
            }
        )
    else:
        background_tasks.add_task(_start_scrutiny, job, event)
    return JobAccepted(job_id=job_id, poll_url=f"/v1/jobs/{job_id}")


def _special_category_array(value: object) -> list[str]:
    """Index and reindex send a list. A single string is one category."""
    if value is None:
        return []
    items = value if isinstance(value, list) else [value]
    names: list[str] = []
    for item in items:
        cleaned = blank_or_placeholder(item)
        if not cleaned or cleaned.casefold() in {"n/a", "na", "n.a.", "n.a"}:
            continue
        if cleaned not in names:
            names.append(cleaned)
    return names


def _index_event(agent_data_id: str, body: IndexFilingRequest) -> FileEvent:
    payload = body.model_dump(exclude_none=True)
    payload.pop("callback_url", None)
    payload.pop("special_category", None)
    payload.pop("special_categories", None)
    payload["special_categories"] = body.selected_special_categories()
    payload["job_type"] = "index_parsed"
    payload["agent_data_id"] = agent_data_id
    payload["edited"] = parse_edited_flag(body.edited)
    # Both /index and /reindex stamp this before the job is queued. Defects
    # that finish after midnight still use this Indian calendar date.
    payload["scrutiny_date"] = ist_calendar_date().isoformat()
    return _file_event_http(payload)


def _accept_index_filing(
    agent_data_id: str,
    body: IndexFilingRequest,
    background_tasks: BackgroundTasks,
) -> JobAccepted:
    """Queue ``index_parsed``. Webhook kind is ``scrutiny``."""
    return _accept_process_file(
        _index_event(agent_data_id, body),
        callback_url=body.callback_url,
        background_tasks=background_tasks,
        callback_kind="scrutiny",
    )


@app.post(
    "/v1/filings/{agent_data_id}/index",
    response_model=JobAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["scrutiny"],
    summary="Index vectors then run Registry scrutiny defects",
    dependencies=[Depends(require_api_key)],
)
async def index_filing(
    agent_data_id: str,
    body: IndexFilingRequest,
    background_tasks: BackgroundTasks,
) -> JobAccepted:
    """Assemble→Scrutiny: Pinecone index, then nested defect checks.

    Worker kind is ``process_file`` / ``index_parsed``. Webhook kind is
    ``scrutiny`` so JubeeX ``scrutiny_jobs`` resolve correctly.
    """
    _require_configured_scrutiny_model(body.model_tier)
    await _require_filing_for_index(
        agent_data_id,
        organization_id=body.organization_id,
        workspace_id=body.workspace_id,
    )
    return _accept_index_filing(agent_data_id, body, background_tasks)


@app.post(
    "/v1/filings/{agent_data_id}/reindex",
    response_model=JobAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["scrutiny"],
    summary="Delete workspace vectors, then index and run scrutiny",
    dependencies=[Depends(require_api_key)],
)
async def reindex_filing(
    agent_data_id: str,
    body: IndexFilingRequest,
    background_tasks: BackgroundTasks,
) -> JobAccepted:
    """Delete this workspace's Pinecone records, then run the index job.

    The filing is loaded before the delete. A missing ``workspace_id`` or an
    unconfigured ``model_tier`` returns 422. A failed delete returns 502 and
    does not start the job.
    """
    _require_configured_scrutiny_model(body.model_tier)
    if not body.workspace_id:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="workspace_id is required",
        )
    await _require_filing_for_index(
        agent_data_id,
        organization_id=body.organization_id,
        workspace_id=body.workspace_id,
    )
    try:
        await asyncio.to_thread(delete_workspace_records, body.workspace_id)
    except Exception as exc:
        logger.exception(
            "Failed to delete Pinecone records for workspace_id=%s",
            body.workspace_id,
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Could not delete Pinecone records for this workspace.",
        ) from exc
    return _accept_index_filing(agent_data_id, body, background_tasks)


@app.post(
    "/v1/filings/{agent_data_id}/scrutiny",
    response_model=JobAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["scrutiny"],
    dependencies=[Depends(require_api_key)],
)
async def create_scrutiny(
    agent_data_id: str,
    background_tasks: BackgroundTasks,
    body: CreateScrutinyRequest,
) -> JobAccepted:
    """Defects-only scrutiny (vectors already indexed)."""
    _require_configured_scrutiny_model(body.model_tier)
    await prepare_extracted_filing_for_scrutiny(
        agent_data_id,
        organization_id=body.organization_id,
        workspace_id=body.workspace_id,
    )
    event = ScrutinyEvent(
        agent_data_id=agent_data_id,
        file_hash=body.file_hash,
        file_url=body.file_url,
        organization_id=body.organization_id,
        user_id=body.user_id,
        team_id=body.team_id,
        workspace_id=body.workspace_id,
        filing_type=body.filing_type,
        special_category=body.special_category,
        court=body.court,
        model_tier=body.model_tier,
        completed_checks=list(body.completed_checks),
    )
    return _accept_scrutiny(
        event=event,
        callback_url=body.callback_url,
        background_tasks=background_tasks,
    )


def _accept_annexure_index(
    *,
    event: AnnexureIndexEvent,
    background_tasks: BackgroundTasks,
) -> JobAccepted:
    """Queue annexure descriptions (kind=annexure_index → ANNEXURE_INDEX_* webhooks)."""
    job_id = str(uuid.uuid4())
    job = JobState(job_id=job_id, kind="annexure_index")
    job.callback_kind = "annexure_index"
    JOBS[job_id] = job
    _persist_accepted_job(job)
    if sqs_enabled():
        enqueue_job(
            {
                "job_id": job_id,
                "kind": "annexure_index",
                "callback_kind": "annexure_index",
                "event_id": job.event_id,
                "callback_url": job.callback_url,
                "event": event.model_dump(exclude_none=True),
            }
        )
    else:
        background_tasks.add_task(_start_annexure_index, job, event)
    return JobAccepted(job_id=job_id, poll_url=f"/v1/jobs/{job_id}")


async def _start_annexure_index(job: JobState, event: AnnexureIndexEvent) -> None:
    set_job_context(job.job_id, job.organization_id, job.workspace_id)
    handler = annexure_index_workflow.run(start_event=event)
    await _run_workflow(job, handler)


@app.post(
    "/v1/filings/{agent_data_id}/annexure-index",
    response_model=JobAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["scrutiny"],
    summary="Describe annexures for a new index page",
    dependencies=[Depends(require_api_key)],
)
async def create_annexure_index(
    agent_data_id: str,
    body: AnnexureIndexRequest,
    background_tasks: BackgroundTasks,
) -> JobAccepted:
    """Last step: List of Dates plus annexure pages, after Pinecone and defects."""
    await _require_scrutiny_before_annexure_index(agent_data_id)
    event = AnnexureIndexEvent(
        agent_data_id=agent_data_id,
        annexures=list(body.annexures),
    )
    return _accept_annexure_index(event=event, background_tasks=background_tasks)


def main() -> None:
    import uvicorn

    uvicorn.run(
        "extraction_review.api:app",
        host=os.getenv("JUBEEX_API_HOST", "0.0.0.0"),
        port=int(os.getenv("JUBEEX_API_PORT", "8000")),
        reload=False,
    )


__all__ = ["JOBS", "app", "main"]
