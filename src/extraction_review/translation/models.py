"""Request tiers, block schema, and the model ids for legal PDF translation.

Model matrix:
- read: PDF text layer, else Google Cloud Vision, then Mistral OCR
  when Vision is unavailable.
- layout: Gemini Flash for both tiers.
- translate: DeepSeek Flash (low) or Gemini Flash (high), same style guide.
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

# Rebuilds each page as source-language elements from the image plus OCR words.
# It never translates; the translator never sees the image.
LAYOUT_MODEL = GEMINI_TRANSLATOR

MISTRAL_PAGE_GROUP = 1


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
    """POST /v1/translations. model_tier defaults to high."""

    model_config = ConfigDict(
        extra="ignore",
        json_schema_extra={
            "examples": [
                {
                    "model_tier": "high",
                    "download_url": "https://example.com/petition.pdf",
                    "organization_id": "your-organization-id",
                    "translation_id": "your-translation-id",
                    "user_id": "your-user-profile-id",
                    "translated": True,
                }
            ]
        },
    )

    model_tier: str = "high"
    translated: bool = True
    download_url: str | None = None
    file_url: str | None = None
    callback_url: str | None = None
    organization_id: str = Field(min_length=1)
    translation_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    team_id: str | None = None

    @field_validator("model_tier", mode="before")
    @classmethod
    def _tier(cls, value: object) -> str:
        if value is None:
            return "high"
        if isinstance(value, str):
            text = value.strip().lower()
            if not text:
                return "high"
            if text in {"high", "low"}:
                return text
        raise ValueError("model_tier must be high or low")

    @field_validator("translated", mode="before")
    @classmethod
    def _translated(cls, value: object) -> bool:
        if value is None or value == "":
            return True
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            text = value.strip().lower()
            if text in {"true", "1", "yes"}:
                return True
            if text in {"false", "0", "no"}:
                return False
        raise ValueError("translated must be true or false")

    @field_validator(
        "download_url",
        "file_url",
        "callback_url",
        "organization_id",
        "translation_id",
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
        if not self.organization_id:
            raise ValueError("organization_id is required")
        if not self.translation_id:
            raise ValueError("translation_id is required")
        if not self.user_id:
            raise ValueError("user_id is required")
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
