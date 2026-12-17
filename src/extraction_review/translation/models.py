"""Request tiers, block schema, and the model ids for legal PDF translation.

Model matrix:
- read: PDF text layer, else Google Cloud Vision; Mistral OCR (low) or
  Sarvam Parse (high) when Vision is unavailable.
- layout: Gemini Flash for both tiers.
- translate: DeepSeek Flash (low) or Gemini Flash (high), same style guide.
- visual review: Gemini Flash, high tier only.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ModelTier = Literal["high", "low"]
BlockType = Literal["heading", "paragraph", "list_item", "table"]

DEEPSEEK_TRANSLATOR = "deepseek/deepseek-v4.1-flash-1017"
GEMINI_TRANSLATOR = "google/gemini-3.8-flash"
PYMUPDF_READER = "pymupdf"
MISTRAL_OCR_ENGINE = "mistral-ocr"
# Carries the file-parser plugin. It is not the translator.
MISTRAL_OCR_FORMAT_MODEL = "upstage/solar-mini4"
# OpenRouter moves to this carrier when the first one is rate-limited upstream.
MISTRAL_OCR_FALLBACK_MODEL = DEEPSEEK_TRANSLATOR
SARVAM_PARSE_READER = "sarvam-document-ai-parse"
SARVAM_PARSE_MODEL = "sarvam-vision-v1"

# Rebuilds each page as source-language elements from the image plus OCR words.
# It never translates; the translator never sees the image.
LAYOUT_MODEL = GEMINI_TRANSLATOR

MISTRAL_PAGE_GROUP = 1
SARVAM_PAGE_GROUP = 20


def select_translator(model_tier: str) -> str:
    if model_tier == "low":
        return DEEPSEEK_TRANSLATOR
    if model_tier == "high":
        return GEMINI_TRANSLATOR
    raise ValueError("model_tier must be high or low")


def select_reader(handwritten_or_scanned: bool, model_tier: str) -> str:
    if not handwritten_or_scanned:
        return PYMUPDF_READER
    if model_tier in {"low", "high"}:
        # Cloud Vision is tried first. Until that API is enabled, both tiers
        # read the scan with Mistral OCR.
        return MISTRAL_OCR_ENGINE
    raise ValueError("model_tier must be high or low")


def select_reader_model(handwritten_or_scanned: bool, model_tier: str) -> str:
    if not handwritten_or_scanned:
        return PYMUPDF_READER
    if model_tier in {"low", "high"}:
        return MISTRAL_OCR_FORMAT_MODEL
    raise ValueError("model_tier must be high or low")


class Block(BaseModel):
    """One heading, paragraph, list point, or table, in reading order."""

    id: str
    page: int
    type: BlockType
    level: int | None = None
    ordered: bool | None = None
    source: str = ""
    english: str | None = None
    rows: list[list[str]] | None = None
    english_rows: list[list[str]] | None = None
    # Placement stays on the block. The translator never receives it.
    bbox: list[float] | None = None
    covers: list[list[float]] | None = None
    align: Literal["left", "center", "right", "justify"] = "left"
    bold: bool = False
    font_size: float | None = None


class FlaggedBlock(BaseModel):
    id: str
    page: int
    type: str
    reason: str
    source: str
    english: str | None = None


class TranslationIn(BaseModel):
    """POST /v1/translations. Both required fields have no default."""

    model_config = ConfigDict(extra="ignore")

    model_tier: str
    handwritten_or_scanned: bool
    source_language: str | None = None
    download_url: str | None = None
    file_url: str | None = None
    callback_url: str | None = None
    organization_id: str | None = None
    workspace_id: str | None = None
    user_id: str | None = None

    @field_validator("model_tier", mode="before")
    @classmethod
    def _tier(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("model_tier must be high or low")  # noqa: TRY004
        text = value.strip().lower()
        if text not in {"high", "low"}:
            raise ValueError("model_tier must be high or low")
        return text

    @field_validator("handwritten_or_scanned", mode="before")
    @classmethod
    def _flag(cls, value: object) -> bool:
        if isinstance(value, bool):
            return value
        raise ValueError("handwritten_or_scanned must be true or false")

    @field_validator(
        "source_language",
        "download_url",
        "file_url",
        "callback_url",
        "organization_id",
        "workspace_id",
        "user_id",
        mode="before",
    )
    @classmethod
    def _blank(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, str):
            text = value.strip()
            return text or None
        return value

    @model_validator(mode="after")
    def _require_pdf(self) -> TranslationIn:
        if not (self.download_url or self.file_url):
            raise ValueError("download_url or file_url is required")
        return self

    def resolved_pdf_url(self) -> str:
        return self.download_url or self.file_url or ""


def assign_block_ids(blocks: list[Block]) -> list[Block]:
    for index, block in enumerate(blocks, start=1):
        block.id = f"b{index}"
    return blocks


def rows_text(rows: list[list[str]] | None) -> str:
    if not rows:
        return ""
    return "\n".join(" | ".join(cell.strip() for cell in row) for row in rows)


class SourceBlockIn(BaseModel):
    page: int = 1
    type: BlockType = "paragraph"
    level: int | None = None
    ordered: bool | None = None
    source: str = ""
    rows: list[list[str]] | None = None


class SourceBatch(BaseModel):
    blocks: list[SourceBlockIn] = Field(default_factory=list)
