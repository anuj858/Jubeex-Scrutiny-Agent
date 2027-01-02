"""Stored ink marks and the vision-model response shapes."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

PROMPT_VERSION = "visual-v17-signing-regions"
VISUAL_SCHEMA = "visual_index_v1"
VisualStatus = Literal["ok", "skipped", "error"]

SUPPORTED_TYPES = frozenset(
    {
        "notary_seal",
        "government_stamp",
        "revenue_stamp",
        "signature_like_mark",
        "handwritten_field_value",
        "ordinary_seal_or_stamp",
        "table",
        "image",
        "figure",
        "logo",
        "watermark",
        "unknown_relevant_visual",
    }
)
TYPE_ALIASES = {
    "seal": "ordinary_seal_or_stamp",
    "notary_stamp": "notary_seal",
    "notarial_seal": "notary_seal",
    "government_seal": "government_stamp",
    "stamp": "ordinary_seal_or_stamp",
    "revenue_seal": "revenue_stamp",
    "signature": "signature_like_mark",
    "signed_mark": "signature_like_mark",
    "handwriting": "handwritten_field_value",
    "photo": "image",
    "photograph": "image",
    "diagram": "figure",
}
SIGNATURE_ROLES = frozenset(
    {
        "advocate",
        "deponent",
        "petitioner",
        "respondent",
        "unknown",
        "not_applicable",
    }
)
PageSelector = Literal["all", "last"]
D093_SPLIT_TYPES = (
    "Advocate's Checklist",
    "Listing Proforma",
    "Main Petition",
    "AOR's Certificate",
    "Application",
    "Filing Memo",
    "Memo of Parties",
    "Vakalatnama",
    "Memo of Appearance",
    "Annexures",
)

_VISUAL_INDEX_EXAMPLE = {
    "schema": VISUAL_SCHEMA,
    "prompt_version": PROMPT_VERSION,
    "status": "ok",
    "error": None,
    "pages": [20],
    "targets": [{"page": 20, "document_types": ["Main Petition"]}],
    "failures": [],
    "usage": {
        "cost_usd": 0.012345,
        "prompt_tokens": 1200,
        "completion_tokens": 400,
        "total_tokens": 1600,
        "calls": 1,
        "model": "google/gemini-4-argon",
    },
    "marks": [
        {
            "page": 20,
            "document_type": "Main Petition",
            "marking_type": "signature_like_mark",
            "signature_role": "advocate",
            "bbox": {"x": 0.62, "y": 0.81, "w": 0.28, "h": 0.08},
            "confidence": 0.86,
        }
    ],
}


class NormalizedBBox(BaseModel):
    """Page-relative box. ``x``/``y``/``width``/``height`` are 0–1."""

    model_config = ConfigDict(extra="forbid")

    x: float
    y: float
    width: float
    height: float


class VisualMark(BaseModel):
    """One detected ink mark on a global filing page."""

    page: int
    document_type: str
    marking_type: str
    signature_role: str = "not_applicable"
    bbox: dict[str, float]
    confidence: float = 0.5
    visible_text: str = ""
    associated_label: str = ""
    slot_id: str | None = None
    local_page: int | None = None


class VisualFieldAssessment(BaseModel):
    """Affirmative result of inspecting a labelled form field."""

    page: int
    document_type: str
    field: str
    label_found: bool
    value_present: bool
    readable: bool
    confidence: float = 0.5
    visible_text: str = ""
    slot_id: str | None = None
    local_page: int | None = None


class PaginationAssessment(BaseModel):
    """Complete-page assessment, separate from incidental ink detection."""

    state: Literal["present", "absent", "unreadable", "uncertain"]
    number: str | None = None
    number_kind: Literal["filing", "original", "uncertain"] = "uncertain"
    position: Literal["top", "bottom", "other", "unknown"] = "unknown"
    bbox: dict[str, float] | None = None
    reason: str = ""
    confidence: float = Field(default=0.5, ge=0, le=1)


class AnnexureMarkAssessment(BaseModel):
    state: Literal["present", "absent", "uncertain"]
    visible_text: str = ""
    bbox: dict[str, float] | None = None
    reason: str = ""
    confidence: float = Field(default=0.5, ge=0, le=1)


class BlankFieldAssessment(BaseModel):
    region: Literal["body", "verification", "cause_title"]
    state: Literal["blank", "filled", "uncertain"]
    label: str
    bbox: dict[str, float] | None = None
    reason: str = ""
    confidence: float = Field(default=0.5, ge=0, le=1)


class TypographyAssessment(BaseModel):
    body_font_size_pt: float | None = Field(default=None, gt=0, le=100)
    line_spacing: Literal["single", "one_and_half", "double", "mixed", "uncertain"] = (
        "uncertain"
    )
    reason: str = ""
    confidence: float = Field(default=0.5, ge=0, le=1)
    native_measurements: dict[str, Any] | None = None


class SignatureFieldAssessment(BaseModel):
    role: Literal["advocate", "executant", "deponent", "unknown"]
    state: Literal["present", "absent", "uncertain"]
    label: str
    bbox: dict[str, float] | None = None
    reason: str = ""
    readable: bool = False
    name_state: Literal["present", "absent", "uncertain"] = "uncertain"
    identifier_state: Literal["present", "absent", "uncertain"] = "uncertain"
    confidence: float = Field(default=0.5, ge=0, le=1)


class RecoveredTextSpan(BaseModel):
    text: str = Field(min_length=1, max_length=6000)
    bbox: dict[str, float]
    confidence: float = Field(ge=0, le=1)


class VisualQualityAssessment(BaseModel):
    """Vision assessment of whether the page can be read reliably."""

    page: int
    document_type: str
    readable: bool
    issue: str = ""
    pagination: PaginationAssessment | None = None
    annexure_mark: AnnexureMarkAssessment | None = None
    blank_fields_inspected: bool = False
    blank_fields: list[BlankFieldAssessment] = Field(default_factory=list)
    typography: TypographyAssessment | None = None
    signature_fields: list[SignatureFieldAssessment] = Field(
        default_factory=list, max_length=32
    )
    recovered_text: list[RecoveredTextSpan] = Field(default_factory=list, max_length=32)
    confidence: float = 0.5
    slot_id: str | None = None
    local_page: int | None = None


class VisualPageTarget(BaseModel):
    """One formality page to render and send to vision."""

    page: int
    slot_id: str
    local_page: int
    document_types: list[str] = Field(
        default_factory=list,
        description=(
            "Split labels on this page. D093 last-page types: "
            + ", ".join(D093_SPLIT_TYPES)
            + ". Affidavit last is included for notary. Absent slots are omitted."
        ),
    )
    file_url: str | None = None
    file_id: str | None = None
    markdown: str = ""
    native_typography: dict[str, Any] | None = None
    inspection_features: list[str] = Field(default_factory=list)


class VisualIndex(BaseModel):
    schema_name: str = Field(default=VISUAL_SCHEMA, alias="schema")
    prompt_version: str = PROMPT_VERSION
    status: VisualStatus = "ok"
    error: str | None = None
    pages: list[int] = Field(
        default_factory=list,
        description="Unique target page numbers actually sent to vision.",
    )
    targets: list[dict[str, Any]] = Field(
        default_factory=list,
        description=(
            "Inventory of pages sent. Missing D093 types are omitted, "
            "never listed as null."
        ),
    )
    failures: list[dict[str, Any]] = Field(
        default_factory=list,
        description=(
            "Per-page load/render/vision errors. Absent when every page succeeded."
        ),
    )
    usage: dict[str, Any] | None = Field(
        default=None,
        description=(
            "OpenRouter usage.cost summed across vision /chat/completions calls. "
            "Never estimated from list prices."
        ),
    )
    marks: list[VisualMark] = Field(default_factory=list)
    field_assessments: list[VisualFieldAssessment] = Field(default_factory=list)
    quality_assessments: list[VisualQualityAssessment] = Field(default_factory=list)

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={"example": _VISUAL_INDEX_EXAMPLE},
    )


def coerce_visual_status(status: str | None) -> VisualStatus:
    if status in {"ok", "skipped", "error"}:
        return status
    if status in {"missing", None, ""}:
        return "skipped" if status == "missing" else "ok"
    return "error"


def empty_visual_index(
    *, status: str = "skipped", error: str | None = None
) -> dict[str, Any]:
    resolved = coerce_visual_status(status)
    if status == "missing" and error is None:
        error = "missing"
    return {
        "schema": VISUAL_SCHEMA,
        "prompt_version": PROMPT_VERSION,
        "status": resolved,
        "error": error,
        "pages": [],
        "targets": [],
        "failures": [],
        "marks": [],
        "field_assessments": [],
        "quality_assessments": [],
    }
