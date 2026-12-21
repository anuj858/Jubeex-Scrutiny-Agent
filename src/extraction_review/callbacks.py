"""HTTP callback to the Jubeex Backend when an Agent job finishes."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import logging
import os
import time
from typing import Any
from urllib.parse import urlparse, urlunparse

import httpx

logger = logging.getLogger(__name__)


def callback_secret() -> str:
    return (os.getenv("JUBEEX_CALLBACK_SECRET") or "").strip()


def sign_callback(body: bytes, *, secret: str, timestamp: str) -> str:
    return hmac.new(
        secret.encode(),
        timestamp.encode() + b"." + body,
        hashlib.sha256,
    ).hexdigest()


def _is_loopback_url(url: str) -> bool:
    lowered = url.strip().lower()
    return any(
        host in lowered
        for host in ("://localhost", "://127.0.0.1", "://0.0.0.0", "://[::1]")
    )


def _is_local_url(url: str) -> bool:
    """Loopback or a private LAN address. Production hosts are not local."""
    if _is_loopback_url(url):
        return True
    host = (urlparse(url).hostname or "").strip().lower().rstrip(".")
    if host in {"localhost"}:
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return bool(address.is_private or address.is_loopback or address.is_link_local)


def resolve_callback_url(callback_url: str | None) -> str:
    """Use JUBEEX_CALLBACK_URL. A local value is the only destination."""
    requested = (callback_url or "").strip()
    configured = (os.getenv("JUBEEX_CALLBACK_URL") or "").strip()
    if configured and _is_local_url(configured):
        if requested and requested != configured:
            logger.warning(
                "JUBEEX_CALLBACK_URL is local; posting only there and "
                "ignoring the request callback URL"
            )
        return configured
    allow_request_override = (
        os.getenv("JUBEEX_CALLBACK_ALLOW_REQUEST_OVERRIDE") or ""
    ).strip().lower() in {
        "1",
        "true",
        "yes",
    }
    if (
        requested
        and not _is_local_url(requested)
        and (allow_request_override or not configured)
    ):
        return requested
    if configured and not _is_local_url(configured):
        if requested and requested != configured:
            logger.warning(
                "Ignoring request callback URL; using configured worker endpoint"
            )
        return configured
    return requested or configured


def callback_delivery_targets(callback_url: str | None) -> list[str]:
    """Webhook URLs to try, in order.

    A local JUBEEX_CALLBACK_URL is the only target. The index request's
    production host is not called from a local run. A public configured URL
    stays the worker endpoint, with the request URL only when no configured
    URL is set or request override is enabled.
    """
    configured = (os.getenv("JUBEEX_CALLBACK_URL") or "").strip()
    if configured and _is_local_url(configured):
        return callback_url_candidates(configured)
    requested = (callback_url or "").strip()
    primary = resolve_callback_url(callback_url)
    targets: list[str] = []
    for url in (primary, configured, requested):
        if url and _is_local_url(url) and configured and not _is_local_url(configured):
            continue
        for candidate in callback_url_candidates(url):
            if candidate not in targets:
                targets.append(candidate)
    return targets


def callback_url_candidates(url: str) -> list[str]:
    """Try the configured URL, then :8000 when the host has no port.

    A common misconfig points at the frontend on :80 while the Jubeex API
    listens on :8000 — that returns 404 for /api/v1/webhooks/ai-agent.
    """
    cleaned = (url or "").strip()
    if not cleaned:
        return []
    candidates = [cleaned]
    parsed = urlparse(cleaned)
    if parsed.scheme in {"http", "https"} and parsed.hostname and parsed.port is None:
        with_port = urlunparse(parsed._replace(netloc=f"{parsed.hostname}:8000"))
        if with_port not in candidates:
            candidates.append(with_port)
    return candidates


async def notify_job_finished(
    *,
    callback_url: str | None,
    job_id: str,
    kind: str,
    status: str,
    agent_data_id: str | None,
    organization_id: str | None,
    workspace_id: str | None = None,
    error: str | None,
    result: dict[str, Any] | None,
    artifacts: dict[str, Any] | None = None,
    event_id: str,
) -> bool:
    targets = callback_delivery_targets(callback_url)
    if not targets:
        return True
    url = targets[0]
    completed = status == "completed"
    if kind == "process_file":
        event = "INGESTION_COMPLETED" if completed else "INGESTION_FAILED"
    elif kind == "annexure_index":
        event = "ANNEXURE_INDEX_COMPLETED" if completed else "ANNEXURE_INDEX_FAILED"
    elif kind == "translation":
        event = "TRANSLATION_COMPLETED" if completed else "TRANSLATION_FAILED"
    else:
        event = "SCRUTINY_COMPLETED" if completed else "SCRUTINY_FAILED"
    artifact_map = artifacts or {}
    public_result = result or {}
    if kind == "translation":
        from .api import public_translation_result

        public_result = public_translation_result(result) or {}
        artifact_map = {}
    payload = {
        "event_id": event_id,
        "event": event,
        "agent_job_id": job_id,
        "task_id": job_id,
        "status": "COMPLETED" if completed else "FAILED",
        "agent_data_id": agent_data_id,
        "organization_id": organization_id,
        "workspace_id": workspace_id,
        "error": error,
        "artifacts": artifact_map,
        "result": (
            public_result
            if kind == "translation"
            else {**public_result, "artifacts": artifact_map}
        ),
    }
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode()
    timestamp = str(int(time.time()))
    headers = {
        "Content-Type": "application/json",
        "X-Agent-Timestamp": timestamp,
        "X-Agent-Event-Id": event_id,
    }
    secret = callback_secret()
    if secret:
        headers["X-Agent-Signature"] = sign_callback(
            body, secret=secret, timestamp=timestamp
        )
    last_error: Exception | None = None
    for candidate in targets:
        for attempt in range(1, 4):
            try:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    response = await client.post(
                        candidate, content=body, headers=headers
                    )
                    if response.status_code == 404:
                        logger.warning(
                            "Callback 404 for job %s at %s — trying next candidate "
                            "if any (API is often on :8000, not the frontend host)",
                            job_id,
                            candidate,
                        )
                        last_error = httpx.HTTPStatusError(
                            f"404 for {candidate}",
                            request=response.request,
                            response=response,
                        )
                        break  # next candidate
                    response.raise_for_status()
                if candidate != url:
                    logger.info(
                        "Callback for job %s succeeded at fallback URL %s "
                        "(update JUBEEX_CALLBACK_URL / AI_AGENT_CALLBACK_URL)",
                        job_id,
                        candidate,
                    )
                return True
            except httpx.HTTPStatusError as exc:
                last_error = exc
                if exc.response is not None and exc.response.status_code == 404:
                    break
                logger.warning(
                    "Callback attempt %s/3 failed for job %s at %s",
                    attempt,
                    job_id,
                    candidate,
                )
            except Exception as exc:  # noqa: BLE001 - retain SQS message on callback failure
                last_error = exc
                logger.warning(
                    "Callback attempt %s/3 failed for job %s at %s",
                    attempt,
                    job_id,
                    candidate,
                )
    logger.exception(
        "Failed to notify Jubeex Backend at %s for job %s",
        url,
        job_id,
        exc_info=last_error,
    )
    return False
