"""Google Cloud Vision DOCUMENT_TEXT_DETECTION for pages marked scanned.

Vision returns exact characters with word boxes. It never sees the English.
Credentials come from the same Google chain as Vertex: workload identity on
ECS, then application default credentials.
"""

from __future__ import annotations

import asyncio
import base64
from typing import Any

import httpx

from .page_model import SourceLine

VISION_URL = "https://vision.googleapis.com/v1/images:annotate"
GOOGLE_VISION_READER = "google-cloud-vision"
_SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]
_LINE_BREAKS = {"EOL_SURE_SPACE", "LINE_BREAK", "HYPHEN"}
_LANGUAGE_HINTS = {
    "hi": "hi",
    "hindi": "hi",
    "mr": "mr",
    "marathi": "mr",
    "pa": "pa",
    "punjabi": "pa",
    "gu": "gu",
    "gujarati": "gu",
    "bn": "bn",
    "bengali": "bn",
    "ta": "ta",
    "tamil": "ta",
    "te": "te",
    "telugu": "te",
    "kn": "kn",
    "kannada": "kn",
    "ml": "ml",
    "malayalam": "ml",
    "or": "or",
    "odia": "or",
    "ur": "ur",
    "urdu": "ur",
    "ne": "ne",
    "nepali": "ne",
    "ka": "ka",
    "georgian": "ka",
}

_credentials: Any = None


class VisionUnavailableError(RuntimeError):
    """Vision cannot be called: no credentials, API disabled, or quota."""


def vision_language_hints(source_language: str | None) -> list[str]:
    hint = _LANGUAGE_HINTS.get((source_language or "").strip().lower())
    return [hint, "en"] if hint else []


def _google_credentials() -> Any:
    global _credentials
    if _credentials is not None:
        return _credentials
    from extraction_review.aws_wif import ecs_google_credentials

    credentials = ecs_google_credentials()
    if credentials is None:
        import google.auth
        from google.auth.exceptions import DefaultCredentialsError

        try:
            # google.auth.default uses GOOGLE_APPLICATION_CREDENTIALS when it
            # is set, and the gcloud login only when it is not.
            credentials, _project = google.auth.default(scopes=_SCOPES)
        except DefaultCredentialsError as exc:
            raise VisionUnavailableError("Google credentials are not configured") from exc
    _credentials = credentials
    return credentials


def _bearer_headers() -> dict[str, str]:
    import google.auth.transport.requests

    from extraction_review.llm import google_cloud_project

    credentials = _google_credentials()
    if not credentials.valid:
        credentials.refresh(google.auth.transport.requests.Request())
    headers = {"Authorization": f"Bearer {credentials.token}"}
    project = getattr(credentials, "quota_project_id", None) or google_cloud_project()
    if project:
        headers["x-goog-user-project"] = project
    return headers


async def vision_page_lines(
    png: bytes,
    *,
    page: int,
    scale: float,
    source_language: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> list[SourceLine]:
    """OCR one page image. ``scale`` is image pixels per PDF point."""
    headers = await asyncio.to_thread(_bearer_headers)
    request: dict[str, Any] = {
        "image": {"content": base64.b64encode(png).decode("ascii")},
        "features": [{"type": "DOCUMENT_TEXT_DETECTION"}],
    }
    hints = vision_language_hints(source_language)
    if hints:
        request["imageContext"] = {"languageHints": hints}
    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=120)
    try:
        response = await http.post(VISION_URL, json={"requests": [request]}, headers=headers)
    finally:
        if owns_client:
            await http.aclose()
    if response.status_code in {401, 403, 429}:
        raise VisionUnavailableError(f"Cloud Vision {response.status_code}")
    if response.status_code >= 400:
        raise RuntimeError(f"Cloud Vision failed ({response.status_code})")
    return parse_vision_response(response.json(), page=page, scale=scale)


def parse_vision_response(payload: Any, *, page: int, scale: float) -> list[SourceLine]:
    """Turn fullTextAnnotation into reading-order lines with boxes in points."""
    responses = payload.get("responses") if isinstance(payload, dict) else None
    if not isinstance(responses, list) or not responses:
        return []
    first = responses[0] if isinstance(responses[0], dict) else {}
    error = first.get("error")
    if isinstance(error, dict) and error.get("message"):
        raise RuntimeError("Cloud Vision returned an error for the page")
    annotation = first.get("fullTextAnnotation") or {}
    lines: list[SourceLine] = []
    for vision_page in annotation.get("pages") or []:
        for block in vision_page.get("blocks") or []:
            for paragraph in block.get("paragraphs") or []:
                lines.extend(_paragraph_lines(paragraph, page=page, scale=scale))
    return lines


def _paragraph_lines(paragraph: dict[str, Any], *, page: int, scale: float) -> list[SourceLine]:
    lines: list[SourceLine] = []
    text = ""
    boxes: list[list[float]] = []
    for word in paragraph.get("words") or []:
        box = _box(word.get("boundingBox"), scale)
        if box:
            boxes.append(box)
        ended = False
        for symbol in word.get("symbols") or []:
            text += str(symbol.get("text") or "")
            kind = (
                ((symbol.get("property") or {}).get("detectedBreak") or {}).get("type")
                or ""
            )
            if kind in {"SPACE", "SURE_SPACE"}:
                text += " "
            elif kind in _LINE_BREAKS:
                if kind == "HYPHEN":
                    text += "-"
                ended = True
        if ended:
            _flush(lines, text, boxes, page)
            text = ""
            boxes = []
    _flush(lines, text, boxes, page)
    return lines


def _flush(lines: list[SourceLine], text: str, boxes: list[list[float]], page: int) -> None:
    cleaned = " ".join(text.split())
    if not cleaned:
        return
    bbox = (
        [
            min(box[0] for box in boxes),
            min(box[1] for box in boxes),
            max(box[2] for box in boxes),
            max(box[3] for box in boxes),
        ]
        if boxes
        else None
    )
    lines.append(SourceLine(page=page, text=cleaned, bbox=bbox))


def _box(bounding: Any, scale: float) -> list[float] | None:
    vertices = (bounding or {}).get("vertices") if isinstance(bounding, dict) else None
    if not vertices or scale <= 0:
        return None
    xs = [float(vertex.get("x") or 0) for vertex in vertices]
    ys = [float(vertex.get("y") or 0) for vertex in vertices]
    return [
        round(min(xs) / scale, 1),
        round(min(ys) / scale, 1),
        round(max(xs) / scale, 1),
        round(max(ys) / scale, 1),
    ]
