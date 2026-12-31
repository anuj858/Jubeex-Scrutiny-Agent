"""Upload Agent step JSON to the same S3 layout as filing PDFs."""

from __future__ import annotations

import json
import logging
import os
import uuid
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from .queue import _client_kwargs

# llamactl workflows do not import api.py, so they never saw `.env` unless
# the var was also listed in pyproject / deployment secrets.
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

logger = logging.getLogger(__name__)

STEP_SPLIT = "split"
STEP_EXTRACT = "extract"
STEP_LAYOUT = "layout"
STEP_PARSE = "parse"
STEP_DEFECTS = "defects"
STEP_VISUAL = "visual"
STEP_TRANSLATION_BLOCKS = "translation_blocks"
STEP_TRANSLATION_REVIEW = "translation_review"
STEP_TRANSLATION_PDF = "translation_pdf"
STEP_TRANSLATION_DOCX = "translation_docx"
STEP_FOLDERS = {
    STEP_SPLIT: "splitfiles",
    STEP_EXTRACT: "extractedfiles",
    STEP_LAYOUT: "layoutfiles",
    STEP_PARSE: "parsefiles",
    STEP_DEFECTS: "defectfiles",
    STEP_VISUAL: "visualfiles",
    STEP_TRANSLATION_BLOCKS: "translationblocks",
    STEP_TRANSLATION_REVIEW: "translationreview",
    STEP_TRANSLATION_PDF: "translationpdf",
    STEP_TRANSLATION_DOCX: "translationdocx",
}
STEP_LABELS = {
    STEP_SPLIT: "agent-split",
    STEP_EXTRACT: "agent-extract",
    STEP_LAYOUT: "agent-layout",
    STEP_PARSE: "agent-parse",
    STEP_DEFECTS: "agent-defects",
    STEP_VISUAL: "agent-visual",
    STEP_TRANSLATION_BLOCKS: "agent-translation-blocks",
    STEP_TRANSLATION_REVIEW: "agent-translation-review",
    STEP_TRANSLATION_PDF: "agent-translation-pdf",
    STEP_TRANSLATION_DOCX: "agent-translation-docx",
}

_job_id: ContextVar[str | None] = ContextVar("artifact_job_id", default=None)
_organization_id: ContextVar[str | None] = ContextVar(
    "artifact_organization_id", default=None
)
_workspace_id: ContextVar[str | None] = ContextVar(
    "artifact_workspace_id", default=None
)
_artifact_version: ContextVar[int | None] = ContextVar("artifact_version", default=None)
_ARTIFACTS_BY_JOB: dict[str, dict[str, dict[str, str]]] = {}
_UNSET: Any = object()
FALLBACK_ORGANIZATION_ID = "llamacloud"
FALLBACK_WORKSPACE_ID = "default"
_VERSIONED_ARTIFACT_STEPS = frozenset({STEP_PARSE, STEP_DEFECTS, STEP_VISUAL})


def _clean_id(value: str | None) -> str | None:
    cleaned = (value or "").strip()
    return cleaned or None


def coerce_artifact_version(value: Any) -> int | None:
    """Filing-app scrutiny run number. ``1`` is ``v1``. Anything else is unset."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return None
    return value


def _store_artifact_version(value: Any, *, overwrite: bool) -> None:
    """Keep the filing app's integer. ``overwrite`` clears it when omitted."""
    if value is _UNSET:
        if overwrite:
            _artifact_version.set(None)
        return
    _artifact_version.set(coerce_artifact_version(value))


def set_job_context(
    job_id: str | None,
    organization_id: str | None = None,
    workspace_id: str | None = None,
    *,
    reset: bool = True,
    artifact_version: Any = _UNSET,
    preserve_version: bool = False,
) -> None:
    incoming = _clean_id(job_id)
    if not reset:
        current = _job_id.get()
        job = current or incoming
        _job_id.set(job)
        org = _clean_id(organization_id)
        workspace = _clean_id(workspace_id)
        if org:
            _organization_id.set(org)
        if workspace:
            _workspace_id.set(workspace)
        _store_artifact_version(artifact_version, overwrite=False)
        if job is not None and job not in _ARTIFACTS_BY_JOB:
            _ARTIFACTS_BY_JOB[job] = {}
        return
    _job_id.set(incoming)
    _organization_id.set(_clean_id(organization_id))
    _workspace_id.set(_clean_id(workspace_id))
    if not (artifact_version is _UNSET and preserve_version):
        _store_artifact_version(artifact_version, overwrite=True)
    if incoming is not None:
        _ARTIFACTS_BY_JOB[incoming] = {}


def recorded_artifacts(job_id: str | None = None) -> dict[str, dict[str, str]]:
    key = _clean_id(job_id) or _job_id.get()
    if key and key in _ARTIFACTS_BY_JOB:
        return dict(_ARTIFACTS_BY_JOB[key])
    return {}


def forget_recorded_artifacts(job_id: str) -> None:
    """Release transient metadata once job results and callbacks contain it."""
    _ARTIFACTS_BY_JOB.pop(job_id, None)


def artifact_bucket() -> str:
    return (os.getenv("AWS_S3_BUCKET") or "").strip() or (
        os.getenv("JUBEEX_ARTIFACT_BUCKET") or ""
    ).strip()


def _safe_segment(value: str, fallback: str = "unknown") -> str:
    cleaned = "".join(
        ch if ch.isalnum() or ch in {"-", "_"} else "-" for ch in (value or "").strip()
    ).strip("-")
    return cleaned[:80] or fallback


def artifact_folder(step: str) -> str:
    return STEP_FOLDERS.get(step) or f"{_safe_segment(step, 'file')}files"


def artifact_filename(
    step: str,
    *,
    object_id: str | None = None,
    job_id: str | None = None,
    suffix: str = ".json",
) -> str:
    label = STEP_LABELS.get(step) or f"agent-{_safe_segment(step, 'file')}"
    stem = _safe_segment(object_id or "", "")
    job = _safe_segment(job_id or "", "")
    ending = suffix if suffix.startswith(".") else f".{suffix}"
    if stem and job:
        return f"{stem}-v001-{label}-{job}{ending}"
    if stem:
        return f"{stem}-v001-{label}{ending}"
    if job:
        return f"{job}-v001-{label}{ending}"
    return f"{label}{ending}"


def _is_translation_step(step: str, translation_id: str | None = None) -> bool:
    return bool(_clean_id(translation_id)) or (step or "").startswith("translation_")


def translation_pdf_stamp() -> str:
    """UTC stamp placed in front of english.pdf so a repeat write keeps the old file."""
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")


def translation_artifact_key(
    organization_id: str,
    user_id: str,
    translation_id: str,
    filename: str,
) -> str:
    """org/{organization_id}/translation/{user_id}/{translation_id}/{filename}."""
    org = _clean_id(organization_id)
    user = _clean_id(user_id)
    tid = _clean_id(translation_id)
    if not org or not user or not tid:
        raise ValueError(
            "organization_id, user_id and translation_id are required"
        )
    name = (filename or "").strip().lstrip("/")
    if not name:
        raise ValueError("filename is required")
    return (
        f"org/{_safe_segment(org, org)}/translation/"
        f"{_safe_segment(user, user)}/{_safe_segment(tid, tid)}/{name}"
    )


def artifact_key(
    step: str,
    *,
    organization_id: str | None = None,
    workspace_id: str | None = None,
    job_id: str | None = None,
    object_id: str | None = None,
    version: Any = _UNSET,
    suffix: str = ".json",
) -> str:
    org = _safe_segment(organization_id or _organization_id.get() or "", "org")
    workspace = _safe_segment(workspace_id or _workspace_id.get() or "", "workspace")
    folder = artifact_folder(step)
    chosen = (
        _artifact_version.get()
        if version is _UNSET
        else coerce_artifact_version(version)
    )
    if step in _VERSIONED_ARTIFACT_STEPS and chosen is not None:
        folder = f"{folder}/v{chosen}"
    return (
        f"org/{org}/filing-workspace/{workspace}/"
        f"{folder}/"
        f"{artifact_filename(step, object_id=object_id, job_id=job_id, suffix=suffix)}"
    )


def _json_bytes(payload: Any) -> bytes:
    def default(obj: Any) -> Any:
        if hasattr(obj, "model_dump"):
            return obj.model_dump(mode="json")
        if isinstance(obj, datetime):
            return obj.isoformat()
        if isinstance(obj, uuid.UUID):
            return str(obj)
        return str(obj)

    return json.dumps(
        payload,
        default=default,
        ensure_ascii=False,
        indent=2,
    ).encode("utf-8")


def _s3_client():
    import boto3
    from botocore.config import Config

    kwargs: dict[str, Any] = dict(_client_kwargs())
    region = str(kwargs.get("region_name") or "ap-south-1")
    explicit = (os.getenv("AWS_S3_ENDPOINT_URL") or "").strip()
    kwargs["config"] = Config(
        signature_version="s3v4",
        s3={"addressing_style": "virtual"},
    )
    kwargs["endpoint_url"] = explicit or f"https://s3.{region}.amazonaws.com"
    return boto3.client("s3", **kwargs)


def _url_expires() -> int:
    raw = (os.getenv("JUBEEX_ARTIFACT_URL_EXPIRES") or "").strip()
    try:
        return max(300, int(raw)) if raw else 43200
    except ValueError:
        return 43200


def _id_from_payload(payload: Any, key: str) -> str | None:
    if not isinstance(payload, dict):
        return None
    value = payload.get(key)
    if value:
        return _clean_id(str(value))
    metadata = payload.get("metadata")
    if isinstance(metadata, dict) and metadata.get(key):
        return _clean_id(str(metadata[key]))
    return None


def _first_document_id(payload: Any) -> str | None:
    if not isinstance(payload, dict):
        return None
    buckets = [payload.get("documents"), payload.get("parts")]
    metadata = payload.get("metadata")
    if isinstance(metadata, dict):
        buckets.append(metadata.get("documents"))
    for bucket in buckets:
        if not isinstance(bucket, list):
            continue
        for item in bucket:
            if not isinstance(item, dict):
                continue
            found = _clean_id(str(item.get("document_id") or item.get("id") or ""))
            if found:
                return found
    return None


def upload_step_json(
    step: str,
    payload: Any,
    *,
    organization_id: str | None = None,
    workspace_id: str | None = None,
    translation_id: str | None = None,
    user_id: str | None = None,
    job_id: str | None = None,
    version: Any = _UNSET,
) -> dict[str, str] | None:
    bucket = artifact_bucket()
    org = (
        _clean_id(organization_id)
        or _organization_id.get()
        or _id_from_payload(payload, "organization_id")
        or _id_from_payload(payload, "org_id")
    )
    workspace = (
        _clean_id(workspace_id)
        or _workspace_id.get()
        or _id_from_payload(payload, "workspace_id")
    )
    translation = _clean_id(translation_id)
    user = _clean_id(user_id) or _id_from_payload(payload, "user_id")
    job = _clean_id(job_id) or _job_id.get()
    object_id = (
        _id_from_payload(payload, "primary_document_id")
        or _id_from_payload(payload, "document_id")
        or _id_from_payload(payload, "file_id")
        or _first_document_id(payload)
        or job
        or workspace
        or FALLBACK_WORKSPACE_ID
    )
    if not bucket:
        logger.warning(
            "Skipping %s artifact upload: AWS_S3_BUCKET/JUBEEX_ARTIFACT_BUCKET is not set",
            step,
        )
        return None
    if _is_translation_step(step, translation):
        if not org or not user or not translation:
            logger.warning(
                "Skipping %s artifact upload: organization_id, user_id and translation_id are required",
                step,
            )
            return None
        filename = f"{step}.json"
        key = translation_artifact_key(org, user, translation, filename)
    else:
        if not org:
            org = FALLBACK_ORGANIZATION_ID
            logger.info(
                "Uploading %s artifact with fallback organization_id=%s",
                step,
                org,
            )
        if not workspace:
            workspace = FALLBACK_WORKSPACE_ID
            logger.info(
                "Uploading %s artifact with fallback workspace_id=%s",
                step,
                workspace,
            )
        filename = artifact_filename(step, object_id=object_id, job_id=job)
        key = artifact_key(
            step,
            organization_id=org,
            workspace_id=workspace,
            job_id=job,
            object_id=object_id,
            version=version,
        )
    body = _json_bytes(payload)
    try:
        client = _s3_client()
        client.put_object(
            Bucket=bucket,
            Key=key,
            Body=body,
            ContentType="application/json",
        )
        url = client.generate_presigned_url(
            "get_object",
            Params={
                "Bucket": bucket,
                "Key": key,
                "ResponseContentDisposition": (f'attachment; filename="{filename}"'),
            },
            ExpiresIn=_url_expires(),
        )
    except Exception:
        logger.exception(
            "Failed to upload %s artifact to s3://%s/%s", step, bucket, key
        )
        return None
    record = {
        "step": step,
        "url": url,
        "key": key,
        "bucket": bucket,
    }
    registry_key = job or f"{org}:{workspace}"
    current = dict(_ARTIFACTS_BY_JOB.get(registry_key, {}))
    current[step] = record
    _ARTIFACTS_BY_JOB[registry_key] = current
    logger.info("Uploaded %s artifact s3://%s/%s", step, bucket, key)
    return record


def download_json_object(key: str | None) -> dict[str, Any] | None:
    """GET a previously uploaded JSON artifact by key. None on any failure."""
    cleaned = (key or "").strip()
    bucket = artifact_bucket()
    if not cleaned or not bucket:
        return None
    try:
        client = _s3_client()
        response = client.get_object(Bucket=bucket, Key=cleaned)
        body = response["Body"].read()
        payload = json.loads(body)
    except Exception:
        logger.warning(
            "Failed to download artifact s3://%s/%s",
            bucket,
            cleaned,
            exc_info=True,
        )
        return None
    return payload if isinstance(payload, dict) else None


def _put_and_presign(
    key: str,
    body: bytes,
    *,
    content_type: str,
    filename: str,
) -> str | None:
    bucket = artifact_bucket()
    if not bucket or not key:
        return None
    try:
        client = _s3_client()
        client.put_object(
            Bucket=bucket,
            Key=key,
            Body=body,
            ContentType=content_type,
        )
        return client.generate_presigned_url(
            "get_object",
            Params={
                "Bucket": bucket,
                "Key": key,
                "ResponseContentDisposition": f'attachment; filename="{filename}"',
            },
            ExpiresIn=_url_expires(),
        )
    except Exception:
        logger.exception("Failed to upload artifact to s3://%s/%s", bucket, key)
        return None


def upload_step_bytes(
    step: str,
    body: bytes,
    *,
    content_type: str,
    suffix: str,
    filename_stem: str | None = None,
    organization_id: str | None = None,
    workspace_id: str | None = None,
    translation_id: str | None = None,
    user_id: str | None = None,
    job_id: str | None = None,
) -> dict[str, str] | None:
    """Upload binary bytes next to upload_step_json, using the same key layout."""
    bucket = artifact_bucket()
    org = _clean_id(organization_id) or _organization_id.get()
    workspace = _clean_id(workspace_id) or _workspace_id.get()
    translation = _clean_id(translation_id)
    user = _clean_id(user_id)
    job = _clean_id(job_id) or _job_id.get()
    if not bucket:
        logger.warning(
            "Skipping %s artifact upload: AWS_S3_BUCKET/JUBEEX_ARTIFACT_BUCKET is not set",
            step,
        )
        return None
    if _is_translation_step(step, translation):
        if not org or not user or not translation:
            logger.warning(
                "Skipping %s artifact upload: organization_id, user_id and translation_id are required",
                step,
            )
            return None
        filename = (
            f"{translation_pdf_stamp()}_english.pdf"
            if suffix == ".pdf"
            else f"{step}{suffix}"
        )
        key = translation_artifact_key(org, user, translation, filename)
    else:
        org = org or FALLBACK_ORGANIZATION_ID
        workspace = workspace or FALLBACK_WORKSPACE_ID
        object_id = _clean_id(filename_stem) or job or workspace
        filename = artifact_filename(step, object_id=object_id, job_id=job, suffix=suffix)
        key = artifact_key(
            step,
            organization_id=org,
            workspace_id=workspace,
            job_id=job,
            object_id=object_id,
            suffix=suffix,
        )
    url = _put_and_presign(key, body, content_type=content_type, filename=filename)
    if not url:
        return None
    record = {"step": step, "url": url, "key": key, "bucket": bucket}
    registry_key = job or f"{org}:{workspace}"
    current = dict(_ARTIFACTS_BY_JOB.get(registry_key, {}))
    current[step] = record
    _ARTIFACTS_BY_JOB[registry_key] = current
    logger.info("Uploaded %s artifact s3://%s/%s", step, bucket, key)
    return record


def put_object_bytes(
    key: str,
    body: bytes,
    *,
    content_type: str,
    download_name: str,
) -> str | None:
    """Upload an exact key and return its presigned URL. None when no bucket."""
    bucket = artifact_bucket()
    if not bucket:
        return None
    return _put_and_presign(
        key,
        body,
        content_type=content_type,
        filename=download_name,
    )


def get_object_bytes(key: str | None) -> bytes | None:
    cleaned = (key or "").strip()
    bucket = artifact_bucket()
    if not cleaned or not bucket:
        return None
    try:
        response = _s3_client().get_object(Bucket=bucket, Key=cleaned)
        return bytes(response["Body"].read())
    except Exception as exc:
        response = getattr(exc, "response", None)
        code = ""
        if isinstance(response, dict):
            error = response.get("Error")
            if isinstance(error, dict):
                code = str(error.get("Code") or "")
        if code in {"404", "NoSuchKey", "NotFound"}:
            return None
        logger.warning(
            "Failed to download artifact s3://%s/%s",
            bucket,
            cleaned,
            exc_info=True,
        )
        return None


def presign_get(key: str | None, *, filename: str | None = None) -> str | None:
    cleaned = (key or "").strip()
    bucket = artifact_bucket()
    if not cleaned or not bucket:
        return None
    params: dict[str, str] = {"Bucket": bucket, "Key": cleaned}
    if filename:
        params["ResponseContentDisposition"] = f'attachment; filename="{filename}"'
    try:
        return _s3_client().generate_presigned_url(
            "get_object",
            Params=params,
            ExpiresIn=_url_expires(),
        )
    except Exception:
        logger.warning("Failed to presign s3://%s/%s", bucket, cleaned, exc_info=True)
        return None
