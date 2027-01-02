"""The `scrutiny_finding_v1` response contract.

`DefectResponse` is the narrow shape the model must return for a single defect.
Catalogue fields (defect, requirement, how to cure, rule, source) are copied
onto the finding in Python so they stay aligned with the defect API payload.
"""

from __future__ import annotations

import html
import logging
import os
import re
from collections import Counter
from datetime import UTC, datetime
from typing import Any, Literal, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
    model_validator,
)

from ..document_parts import (
    _part_match,
    allows_index_evidence,
    catalogue_context_parts,
    chunks_cover_part,
    missing_required_parts,
    parts_named_in_where_to_look,
    parts_on_page,
    preferred_parts_for_defect,
    reconcile_document_ownership,
    required_parts_for_defect,
)
from ..layout_index import (
    boxes_on_pages,
    page_entry,
    page_text_with_layout,
    part_for_page,
    quote_body,
    quote_in_text,
)
from .citations import excerpt_label, source_quote_in_text
from .comparison_values import compare_values, value_is_quoted
from .form_assertions import (
    asserted_represented_sides,
    has_printed_limitation_alternatives,
)
from .prompts import (
    compose_reasoning,
    location_for_finding,
    validated_summary,
)
from .reasoning_quality import no_prior_petition_proof
from .rules import (
    Catalogue,
    CatalogueSource,
    Defect,
    check_requirement,
    get_catalogue,
    normalize_filing_type,
    source_match_tokens,
)
from .source_inventories import (
    annexure_inventory_delta,
    annexure_references,
    aor_code_comparison_proof,
    current_advocate_proof,
    current_petitioner_in_person_proof,
    display_annexure_reference,
    exemption_only_application_proof,
    legal_representative_application_proof,
    memo_representation_proof,
    record_declaration_proof,
    special_leave_prayer_proof,
    volume_refs,
)

logger = logging.getLogger(__name__)

ResultState = Literal[
    "defect_found",
    "compliant",
    "not_applicable",
    "needs_review",
    "rule_verification_pending",
]

ModelResultState = Literal[
    "defect_found",
    "compliant",
    "not_applicable",
    "needs_review",
]

_MODEL_RESULT_STATES = {
    "defect_found",
    "compliant",
    "not_applicable",
    "needs_review",
}


def _configured_result_state(
    value: object, default: ModelResultState
) -> ModelResultState:
    """Return a validated Hub-configured outcome without widening its type."""
    normalized = str(value or default).strip().lower()
    if normalized not in _MODEL_RESULT_STATES:
        return default
    return cast(ModelResultState, normalized)


BoxesStatus = Literal["matched", "page_only", "unavailable"]


class EvidenceRef(BaseModel):
    """A pointer back into the source document for one observation.

    This is the model-facing shape. Do not add coordinates here — the LLM
    schema is derived from DefectResponse. The model returns the excerpt
    id and a quote. The server adds the document page and boxes later.
    """

    model_config = ConfigDict(extra="forbid")
    _verified_source: tuple[int, str, tuple[str, ...]] | None = PrivateAttr(
        default=None
    )

    chunk_id: str | None = Field(
        default=None,
        description=(
            "Excerpt label copied exactly from the header, such as c1. "
            "Null when the quote is not from an excerpt. Do not invent an id."
        ),
    )
    page: int | None = Field(
        default=None,
        description=(
            "Leave null. The document page is taken from chunk_id. "
            "Never copy a page number from Authority or location_source."
        ),
    )
    quote: str = Field(description="Verbatim excerpt supporting the finding")
    operand_id: str | None = Field(
        default=None,
        description=(
            "For a configured comparison only, copy the matching operand id "
            "from the evaluation policy. Null for non-comparison evidence."
        ),
    )
    entity_id: str | None = Field(
        default=None,
        description=(
            "For a collection comparison, the identity of the same item across "
            "sources, for example P11 for Annexure P-11. Use the indexed item "
            "identity even when its actual filed marking differs. Null for "
            "single-value comparisons. Never compare unrelated items."
        ),
    )
    value: str | None = Field(
        default=None,
        description="For a comparison operand, its complete literal value copied from the quote, without headings. Null if no single literal value can be extracted. Never calculate or invent a value.",
    )


class BoundingBox(BaseModel):
    """One highlight strip on a PDF page. Coordinates are normalized 0–1."""

    model_config = ConfigDict(extra="forbid")

    page: int
    x: float
    y: float
    w: float
    h: float


class FindingEvidence(BaseModel):
    """Evidence on a server-assembled finding, including highlight boxes."""

    model_config = ConfigDict(extra="forbid")

    page: int | None = None
    quote: str
    bounding_boxes: list[BoundingBox] = Field(default_factory=list)
    boxes_status: BoxesStatus = "unavailable"
    document_part: str | None = None
    slot_id: str | None = None


class VisualLocalization(BaseModel):
    """Ink-mark box attached to a visual catalogue defect after detection."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "page": 20,
                "document_type": "Main Petition",
                "marking_type": "advocate_on_record_signature",
                "signature_role": "advocate",
                "bounding_boxes": [
                    {"page": 20, "x": 0.62, "y": 0.81, "w": 0.28, "h": 0.08}
                ],
                "boxes_status": "matched",
                "confidence": 0.86,
            }
        }
    )

    page: int | None = None
    document_type: str | None = None
    marking_type: str = Field(
        description=(
            "Attached values: advocate_on_record_signature, "
            "executant_signature, or notary_seal."
        )
    )
    signature_role: str | None = None
    bounding_boxes: list[BoundingBox] = Field(default_factory=list)
    boxes_status: BoxesStatus = "unavailable"
    confidence: float | None = None


ElementState = Literal["present", "missing", "incomplete", "not_visible"]

GapKind = Literal[
    "part_not_in_excerpts",
    "element_page_not_in_excerpts",
    "unreadable",
    "ambiguous",
    "conflict",
    "low_confidence",
    "legal_rule_unverified",
]


class EvidenceRequest(BaseModel):
    """One optional fetch. Null action means the first answer is final."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["none", "adjacent", "search"] = "none"
    direction: Literal["previous", "next"] | None = Field(
        default=None,
        description="previous or next. Required for adjacent. Null otherwise.",
    )
    count: int | None = Field(
        default=None,
        description="1 or 2 stored chunks. Required for adjacent. Null otherwise.",
    )
    anchor_chunk_id: str | None = Field(
        default=None,
        description=(
            "Excerpt label already shown, such as c3. Required for adjacent. "
            "Null otherwise."
        ),
    )
    search_text: str | None = Field(
        default=None,
        description=(
            "Filing words to embed and match against normalized_text. "
            "At most 200 characters. Required for search. Not a field name "
            "and not the legal requirement. Null otherwise."
        ),
    )
    document_part: str | None = Field(
        default=None,
        description=(
            "One inspect part for this check, or null to stay within every "
            "inspect part. Any other part is ignored."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _accept_only_a_concrete_fetch(cls, data: Any) -> Any:
        """Drop a malformed request instead of failing the whole decision."""
        if not isinstance(data, dict):
            return {"action": "none"}
        action = str(data.get("action") or "none").strip()
        if action not in {"none", "adjacent", "search"}:
            action = "none"
        direction = data.get("direction")
        if direction not in {"previous", "next"}:
            direction = None
        raw_count = data.get("count")
        count: int | None
        if isinstance(raw_count, bool) or raw_count is None:
            count = None
        else:
            try:
                count = int(raw_count)
            except (TypeError, ValueError):
                count = None
        if count not in {1, 2}:
            count = None
        anchor = data.get("anchor_chunk_id")
        anchor = anchor.strip() if isinstance(anchor, str) else None
        text = data.get("search_text")
        text = re.sub(r"\s+", " ", text).strip() if isinstance(text, str) else None
        if text == "":
            text = None
        part = data.get("document_part")
        part = part.strip() if isinstance(part, str) else None
        if action == "adjacent" and (direction is None or count is None or not anchor):
            action = "none"
        if action == "search" and (not text or len(text) > 200):
            action = "none"
        return {
            "action": action,
            "direction": direction if action == "adjacent" else None,
            "count": count if action == "adjacent" else None,
            "anchor_chunk_id": anchor if action == "adjacent" else None,
            "search_text": text if action == "search" else None,
            "document_part": part or None,
        }


class ElementFinding(BaseModel):
    """One element of this row, as the Note for AI lists them."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        description=(
            "The element named in the Note for AI or the Requirement, "
            "such as paragraph 1A or the English text of a cited provision."
        )
    )
    state: ElementState
    detail: str = Field(
        default="",
        description=(
            "The specific item, such as the provision that is missing. "
            "Empty when there is nothing to add."
        ),
    )


class DefectResponse(BaseModel):
    """Exactly what the model returns for one defect."""

    model_config = ConfigDict(extra="forbid")

    # Server-owned proof, never exposed in the model's response schema.
    _conclusive_profile: bool = PrivateAttr(default=False)

    check_id: str
    # Governance-only states are assigned after model validation and must not
    # be offered to the model as filing-classification choices.
    status: ModelResultState
    confidence: float = Field(ge=0.0, le=1.0)
    summary: str = Field(
        description=(
            "One plain sentence about this filing and this one defect. "
            "Do not copy the Standard paragraph or mention rulebook pages."
        )
    )
    observed: str = Field(
        default="",
        description=(
            "One or two sentences on what this filing shows for this row. "
            "Name the document and the clause. Do not mention page numbers, "
            "excerpt ids, chunks, search, retrieval, or OCR."
        ),
    )
    elements: list[ElementFinding] = Field(
        default_factory=list,
        description=(
            "One item for each element the Note for AI or the Requirement "
            "names, in the same order. Element names must omit source-list "
            "labels such as 'a.', 'b.', '(a)', or '(b)'."
        ),
    )
    gap: GapKind | None = Field(
        default=None,
        description=(
            "Why the row is needs_review. Null for every other status. "
            "part_not_in_excerpts: the document type was not shown. "
            "element_page_not_in_excerpts: the document was shown but not "
            "the clause this row checks. unreadable: the clause cannot be "
            "read. ambiguous: the wording does not decide the row. "
            "conflict: the text and a visual mark disagree."
        ),
    )
    gap_detail: str = Field(
        default="",
        description=(
            "The missing element, or the visible mark that conflicts. "
            "Empty when gap is null."
        ),
    )
    review_reason: str = Field(
        default="",
        max_length=800,
        description=(
            "Only for needs_review. State the exact unresolved field, its expected "
            "document, and why the inspected evidence cannot decide it. Name the "
            "page when known. Do not use generic phrases such as 'decisive fact' "
            "or mention prompts, confidence gates, retrieval, or internal system "
            "behaviour. Empty for every other status."
        ),
    )
    conclusion: str = Field(
        default="",
        description=(
            "One sentence. Cite a rule only when that citation is written "
            "in the Requirement."
        ),
    )
    comparison_result: Literal["passed", "failed", "not_evaluated"] | None = Field(
        default=None,
        description=(
            "For a configured semantic comparison only: passed when the operator "
            "is satisfied, failed when it is not, and not_evaluated when a required "
            "operand is missing or unreadable. Null for non-comparison rules."
        ),
    )
    evidence: list[EvidenceRef]
    evidence_request: EvidenceRequest | None = Field(
        default=None,
        description=(
            "Null unless status is needs_review and confidence is below 0.6. "
            "Asks for the previous or next 1 or 2 stored chunks of an excerpt, "
            "or for a short phrase embedded against normalized_text. "
            "Null when the shown excerpts already decide the row."
        ),
    )

    @property
    def reasoning(self) -> str:
        """Backward-compatible view of the structured observation/conclusion."""
        return " ".join(
            part for part in (self.observed, self.conclusion) if part
        ).strip()

    @model_validator(mode="before")
    @classmethod
    def _legacy_reasoning(cls, data: Any) -> Any:
        """Older callers passed a free-text reasoning string."""
        if isinstance(data, dict) and "reasoning" in data:
            data = dict(data)
            legacy = data.pop("reasoning")
            if not str(data.get("observed") or "").strip() and isinstance(legacy, str):
                data["observed"] = legacy
        return data


class Coverage(BaseModel):
    """How much of the document backed this finding."""

    model_config = ConfigDict(extra="forbid")

    chunks_reviewed: int = 0
    pages_reviewed: list[int] = Field(default_factory=list)
    # Physical/global page identities; unlike the legacy display list these
    # must not collapse page 1 of different split documents into one entry.
    pages_retrieved: list[int] = Field(default_factory=list)
    text_pages_evaluated: list[int] = Field(default_factory=list)
    structured_record_available: bool = False
    document_found: bool = Field(
        default=False,
        description="At least one inspected filing document was available; scope completeness is recorded separately.",
    )
    required_scope_found: bool = False
    scope_complete: bool = False
    prompt_truncated: bool = False
    evidence_complete: bool = False
    manifest_complete: bool = False
    visual_required: bool = False
    visual_complete: bool = False
    visual_pages_reviewed: list[int] = Field(default_factory=list)
    context_followup: bool = False
    context_followup_action: str | None = None
    context_followup_pages: list[int] = Field(default_factory=list)
    context_followup_query: str | None = None


class LlmUsage(BaseModel):
    """Spend copied from OpenRouter `usage` on /chat/completions — never from the model JSON."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    calls: int = 0
    cost_usd: float | None = None
    model: str | None = None
    generation_id: str | None = None
    generation_ids: list[str] = Field(default_factory=list)

    def plus(self, other: LlmUsage) -> LlmUsage:
        cost: float | None = None
        if self.cost_usd is not None or other.cost_usd is not None:
            cost = (self.cost_usd or 0.0) + (other.cost_usd or 0.0)
        total = self.total_tokens + other.total_tokens
        if not total:
            total = (
                self.prompt_tokens
                + other.prompt_tokens
                + self.completion_tokens
                + other.completion_tokens
            )
        ids = [*(self.generation_ids or []), *(other.generation_ids or [])]
        last = other.generation_id or self.generation_id
        if last and last not in ids:
            ids.append(last)
        return LlmUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=total,
            cached_tokens=self.cached_tokens + other.cached_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            calls=self.calls + other.calls,
            cost_usd=cost,
            model=other.model or self.model,
            generation_id=last,
            generation_ids=ids,
        )


class UsageByCheck(BaseModel):
    """One row in the cost breakdown, sorted highest charge first."""

    check_id: str
    cost_usd: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0
    share: float | None = None


class UsageSummary(BaseModel):
    """Roll-up of OpenRouter spend for the whole defect check."""

    cost_usd: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    llm_calls: int = 0
    model: str | None = None
    highest_cost_check_id: str | None = None
    highest_cost_usd: float | None = None
    by_check: list[UsageByCheck] = Field(default_factory=list)
    note: str = (
        "Exact OpenRouter usage.cost from each /chat/completions reply, "
        "summed for this check. The model is not asked for cost. LlamaParse, "
        "extract, classify, and Pinecone are billed separately."
    )


class SourceLocation(BaseModel):
    """Official rulebook for this defect: its link and the page in that document."""

    model_config = ConfigDict(extra="forbid")

    url: str | None = None
    page: int | None = None


_SOURCE_PAGE = re.compile(r"\bpages?\s+(\d+)\b", re.IGNORECASE)


def _source_page_number(text: str) -> int | None:
    match = _SOURCE_PAGE.search(text or "")
    if match is None:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def _sources_named_in(
    text: str, sources: list[CatalogueSource]
) -> list[CatalogueSource]:
    folded = text.casefold()
    cited: list[CatalogueSource] = []
    for source in sources:
        if source.source_id and source.source_id in text:
            cited.append(source)
            continue
        if any(url and url in text for url in source.urls()):
            cited.append(source)
            continue
        if any(token.casefold() in folded for token in source_match_tokens(source)):
            cited.append(source)
    return cited


def official_source_locations(
    defect: Defect, catalogue: Catalogue | None
) -> list[SourceLocation]:
    """Link and page of each official source named on this defect."""
    raw = (defect.location_text or defect.location_source or "").strip()
    if not raw or "did not give" in raw.lower():
        return []
    sources = list(catalogue.sources) if catalogue is not None else []
    found: list[SourceLocation] = []
    seen: set[tuple[str | None, int | None]] = set()
    lines = [line.strip() for line in re.split(r"[\n;]+", raw) if line.strip()]
    for line in lines:
        page = _source_page_number(line)
        matched = _sources_named_in(line, sources)
        if not matched:
            if page is None:
                continue
            key = (None, page)
            if key not in seen:
                seen.add(key)
                found.append(SourceLocation(page=page))
            continue
        for source in matched:
            key = (source.url, page)
            if key in seen:
                continue
            seen.add(key)
            found.append(SourceLocation(url=source.url, page=page))
    return found


class HowToCure(BaseModel):
    """Sentences and buttons copied from the catalogue row for this check."""

    steps: list[str] = Field(default_factory=list)
    mode: str = "any"
    actions: list[Any] = Field(default_factory=list)


def cure_from_defect(defect: Defect) -> HowToCure:
    """Copy how_to_cure and remediation_config. Do not rewrite stored buttons."""
    config = (
        defect.remediation_config if isinstance(defect.remediation_config, dict) else {}
    )
    mode = config.get("mode")
    if not isinstance(mode, str) or not mode.strip():
        mode = "any"
    actions = config.get("actions")
    if not isinstance(actions, list):
        actions = []
    return HowToCure(
        steps=list(defect.how_to_cure or []), mode=mode, actions=list(actions)
    )


class DefectFinding(BaseModel):
    """Server-assembled finding for one catalogue defect."""

    check_id: str
    defect: str = Field(
        description=(
            "Exact catalogue defect text from sci_registry_defects.v1.json. "
            "Copied in Python; the model is not asked for this string."
        )
    )
    requirement: str = Field(
        description=(
            "Exact catalogue requirement text from sci_registry_defects.v1.json. "
            "Copied in Python; the model is not asked for this string."
        )
    )
    main_category: str
    special_category: str | None = None
    status: ResultState
    summary: str
    confidence: float
    review_reason_code: GapKind | None = None
    review_reason: str | None = Field(
        default=None,
        description=(
            "One short sentence stating only the core reason a needs_review "
            "finding was not published as Defect or Compliant."
        ),
    )
    reasoning: str
    evidence: list[FindingEvidence] = Field(default_factory=list)
    how_to_cure: HowToCure = Field(default_factory=HowToCure)
    applicable_rule: str | None = None
    location: str | None = Field(
        default=None,
        description=(
            "Page inside the document type, e.g. 'Vakalatnama, page 1.' "
            "This is not the stitched filing page. If the page is unknown: "
            "'Page missing — …'."
        ),
    )
    location_source: list[SourceLocation] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    visual_localizations: list[VisualLocalization] = Field(default_factory=list)
    coverage: Coverage = Field(default_factory=Coverage)
    usage: LlmUsage | None = None
    error: str | None = None
    defect_version: int = 1


# A published defect is a high-impact assertion.  Prefer an explicit review
# over a false positive; individual deployments can still tune this after
# calibrating against a labelled filing set.
DEFAULT_REVIEW_CONFIDENCE = 0.6


def _safe_page_number(value: Any) -> int | None:
    try:
        if value is None or isinstance(value, bool):
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def review_confidence_threshold() -> float:
    raw = os.getenv("SCRUTINY_REVIEW_CONFIDENCE", "")
    try:
        value = float(raw) if raw else DEFAULT_REVIEW_CONFIDENCE
    except ValueError:
        value = DEFAULT_REVIEW_CONFIDENCE
    return min(1.0, max(0.0, value))


_REVIEW_INSTRUCTION = re.compile(
    r"^(?:please\s+)?(?:check|review|confirm|compare|verify|inspect)\b",
    re.IGNORECASE,
)
_REVIEW_BLOCKER = re.compile(
    r"\b(not|no|cannot|can't|unable|unavailable|missing|unclear|illegible|"
    r"unreadable|absent|without|fails|failed|conflicts?|mismatch(?:es)?|"
    r"differs|blank)\b",
    re.IGNORECASE,
)
_REVIEW_VERB = re.compile(
    r"\b(is|are|was|were|has|have|had|does|do|did)\b",
    re.IGNORECASE,
)
_CONFLICT_STATED = re.compile(
    r"\b(conflicts?|visible mark|does not match|do not match|disagree|differs)\b",
    re.IGNORECASE,
)


def _plain_review_text(text: str) -> str:
    value = " ".join((text or "").split()).strip()
    value = re.sub(r"\bfolios\b", "printed page numbers", value, flags=re.IGNORECASE)
    value = re.sub(r"\bfolio\b", "printed page number", value, flags=re.IGNORECASE)
    value = re.sub(r"\bOCR excerpts?\b", "extracted text", value, flags=re.IGNORECASE)
    value = re.sub(r"\bexcerpts?\b", "pages", value, flags=re.IGNORECASE)
    value = re.sub(r"\bOCR\b", "extracted text", value, flags=re.IGNORECASE)
    value = re.sub(r"\bchunks?\b", "page sections", value, flags=re.IGNORECASE)
    value = re.sub(
        r"\bevidence[- ]retrieval contract\b",
        "required evidence",
        value,
        flags=re.IGNORECASE,
    )
    value = re.sub(
        r"\bevidence[- ]contract\b", "required evidence", value, flags=re.IGNORECASE
    )
    value = re.sub(
        r"\bconfigured rendered-page targets?\b",
        "required PDF pages",
        value,
        flags=re.IGNORECASE,
    )
    value = re.sub(
        r"\bconfigured source\b", "required document", value, flags=re.IGNORECASE
    )
    value = re.sub(r"\bTechnical detail:\s*", "", value, flags=re.IGNORECASE)
    return value


def _humanize_internal_review_reason(text: str, response: DefectResponse) -> str:
    """Translate policy diagnostics into language suitable for filing users.

    The detailed policy message remains on ``gap_detail`` for logs and tests.  AORs
    and clerks should see the missing document/value, not implementation terms such
    as a grounded operand, evidence contract, configured target or retry.
    """
    value = _plain_review_text(text)
    if not value:
        return ""

    missing_visual = re.match(
        r"Rendered-page inspection is missing for (.+?)(?:\s+\(|\.$|$)",
        value,
        flags=re.IGNORECASE,
    )
    if missing_visual:
        return (
            f"The PDF image could not be inspected for {missing_visual.group(1)}. "
            "The visual feature required by this check remains unverified."
        )

    missing_value = re.search(
        r"No grounded value was found for\s+(.+?)(?:\.|$)", value, flags=re.IGNORECASE
    )
    if missing_value:
        subject = missing_value.group(1).strip(" ,;.")
        return f"The required {subject} could not be verified on the reviewed pages."

    wrong_source = re.search(
        r"(?:The )?cited value did not come from (?:the )?(?:configured|required) "
        r"(?:source|document) for\s+(.+?)(?:\.|$)",
        value,
        flags=re.IGNORECASE,
    )
    if wrong_source:
        subject = wrong_source.group(1).strip(" ,;.")
        return f"The required {subject} was not verified in its specified document."

    if re.search(
        r"(?:required PDF pages|rendered-page inspection|required visual evidence).+"
        r"(?:not completely inspected|incomplete|missing|failed)",
        value,
        flags=re.IGNORECASE,
    ):
        return "Visual inspection was not completed for every required PDF page."

    if re.search(
        r"(?:required evidence|complete relevant document scope).+"
        r"(?:incomplete|not inspected|not processed)",
        value,
        flags=re.IGNORECASE,
    ):
        return "Evaluation was not completed for all document pages required by this check."

    if re.search(
        r"configured comparison outcome.+not returned", value, flags=re.IGNORECASE
    ):
        return "The required values were found, but their comparison could not be completed."

    if re.search(
        r"mismatch.+not supported by\s+\d+\s+grounded comparison values",
        value,
        flags=re.IGNORECASE,
    ):
        return (
            "The document values required for this comparison were not both verified."
        )

    if re.search(
        r"mismatch.+not supported by two distinct filing sources",
        value,
        flags=re.IGNORECASE,
    ):
        return (
            "The compared values were not both verified in separate source documents."
        )

    if re.search(
        r"complete configured evidence scope.+not inspected",
        value,
        flags=re.IGNORECASE,
    ):
        return "Some document pages required for this check were not available for inspection."

    if re.search(
        r"proposed finding.+decisive fact could not be established",
        value,
        flags=re.IGNORECASE,
    ):
        unresolved = next(
            (
                item.name.strip()
                for item in response.elements
                if item.state == "not_visible" and item.name.strip()
            ),
            "",
        )
        if unresolved:
            return f"The {unresolved} could not be verified on the reviewed pages."
        return "The fact needed to decide this check could not be verified on the reviewed pages."

    return value


def _is_mark_label_list(text: str) -> bool:
    """True when the text is only captions such as 'Vakalatnama: Petitioner(s)'."""
    body = " ".join(text.strip().strip(" .;").split())
    if ":" not in body:
        return False
    parts = [part.strip(" .") for part in body.split(";") if part.strip(" .")]
    if not parts:
        return False
    label = re.compile(r"^[A-Z][^:]{0,60}:\s*[^:]{1,80}$")
    if not all(label.match(part) for part in parts):
        return False
    return _REVIEW_BLOCKER.search(body) is None and _REVIEW_VERB.search(body) is None


def _strip_mark_labels(text: str) -> str:
    if _is_mark_label_list(text):
        return ""

    def replace(match: re.Match[str]) -> str:
        return "" if _is_mark_label_list(match.group(1)) else match.group(0)

    cleaned = re.sub(r"\(([^()]*)\)", replace, text)
    cleaned = re.sub(r"\s+([,.;:])", r"\1", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip(" ,;")


def _finish_review_sentence(chosen: str) -> str:
    chosen = chosen.strip().rstrip(".!?")
    if chosen and chosen[0].islower():
        chosen = chosen[0].upper() + chosen[1:]
    if chosen and not chosen.endswith((".", "!", "?")):
        chosen += "."
    return chosen


def _compact_review_reason(reason: str) -> str:
    """Keep one short sentence: the core reason only."""
    value = _strip_mark_labels(" ".join(reason.split()).strip())
    if not value or _is_mark_label_list(value):
        return ""
    clauses = [
        item.strip()
        for item in re.split(r"(?<!\bNo\.)(?<!\bNos\.)(?<=[.!?])\s+", value)
        if item.strip()
    ]
    substantive = [
        item
        for item in clauses
        if not _REVIEW_INSTRUCTION.match(item) and not _is_mark_label_list(item)
    ]
    candidates = substantive or [
        item for item in clauses if not _is_mark_label_list(item)
    ]
    if not candidates:
        return ""
    chosen = next(
        (item for item in candidates if _REVIEW_BLOCKER.search(item)),
        candidates[0],
    )
    contrast = re.split(r"\s+\bbut\b\s+", chosen, maxsplit=1, flags=re.IGNORECASE)
    if len(contrast) == 2 and len(contrast[1].split()) >= 4:
        head, tail = contrast
        if _REVIEW_BLOCKER.search(tail) and not _REVIEW_BLOCKER.search(head):
            chosen = tail
    return _finish_review_sentence(chosen)


def _publishable_review_reason(text: str) -> str:
    cleaned = _strip_mark_labels(_plain_review_text(text))
    if not cleaned or _is_mark_label_list(cleaned):
        return ""
    compacted = _compact_review_reason(cleaned)
    if not compacted or _is_mark_label_list(compacted) or len(compacted.split()) < 4:
        return ""
    return compacted


def _with_visible_conflict(fact: str) -> str:
    fact = fact.strip().rstrip(".")
    if _CONFLICT_STATED.search(fact):
        return _finish_review_sentence(fact)
    sentence = (
        f"{fact}. The conflicting readings have not been identified precisely; "
        "confirm the disputed field on the original page"
    )
    return _finish_review_sentence(sentence)


def review_reason_for_response(
    response: DefectResponse,
    coverage: Coverage | None = None,
) -> str | None:
    """State only the core reason a review outcome could not be decided."""
    if response.status not in {"needs_review", "rule_verification_pending"}:
        return None

    model_reason = _humanize_internal_review_reason(
        response.review_reason or "", response
    )
    if (
        coverage is not None
        and coverage.visual_complete
        and re.search(
            r"(?:images?|pages?).{0,35}(?:unavailable|not available|not shown)",
            model_reason,
            re.IGNORECASE,
        )
    ):
        unresolved = [e.name for e in response.elements if e.state == "not_visible"]
        fields = (
            ", ".join(unresolved)
            or "the particular visual feature required by this check"
        )
        return _finish_review_sentence(
            f"The PDF pages were inspected, but {fields} remains unverified"
        )
    generic_reason = re.fullmatch(
        r"(?:manual verification (?:is )?required|needs? review|"
        r"the available evidence is (?:insufficient|inconclusive)|"
        r"the fact needed to decide this check could not be verified on the reviewed pages|"
        r"at least one required element was not completely inspected|"
        r"compliance cannot be determined)[.! ]*",
        model_reason,
        flags=re.IGNORECASE,
    )
    if generic_reason is None:
        published = _publishable_review_reason(model_reason)
        if published:
            return published

    if generic_reason is not None:
        unresolved = [
            element for element in response.elements if element.state == "not_visible"
        ]
        if unresolved:
            fields = "; ".join(
                f"{element.name}: {element.detail}"
                if element.detail.strip()
                else element.name
                for element in unresolved
            )
            return _finish_review_sentence(
                f"The following required fields remain unverified: {fields}"
            )

    if response.gap == "conflict":
        fact = _publishable_review_reason(response.observed or "")
        if fact:
            return _with_visible_conflict(fact)
        return "The extracted text and a visible mark do not agree."

    detail = _publishable_review_reason(
        _humanize_internal_review_reason(response.gap_detail or "", response)
    )
    if detail and response.gap != "low_confidence":
        return detail

    if response.gap == "low_confidence":
        score = round(response.confidence * 100)
        threshold = round(review_confidence_threshold() * 100)
        if response.confidence < review_confidence_threshold():
            reason = (
                f"The document reading is only {score}% certain, below the "
                f"{threshold}% needed to decide."
            )
        else:
            reason = "The result is too uncertain to mark Defect or Compliant."
    elif response.gap == "part_not_in_excerpts":
        reason = "The document needed for this check was not available."
    elif response.gap == "element_page_not_in_excerpts":
        reason = "The page or field needed for this check was not available."
    elif response.gap == "unreadable":
        reason = "The relevant text, date, signature, seal, or field cannot be read."
    elif response.gap == "ambiguous":
        reason = "The document can be read in more than one way."
    elif response.gap == "conflict":
        reason = "The extracted text and the visible page do not match."
    elif response.gap == "legal_rule_unverified":
        reason = "The legal rule for this check has not been verified."
    else:
        reason = "Defect or Compliant cannot be decided from the available material."
    return _compact_review_reason(reason)


def _retrieved_pages(chunks: list[dict[str, Any]]) -> set[int]:
    pages: set[int] = set()
    for chunk in chunks:
        if chunk.get("chunk_kind") in {"summary", "page_manifest"}:
            continue
        page_texts = chunk.get("page_texts")
        if isinstance(page_texts, dict):
            for page in page_texts:
                number = _safe_page_number(page)
                if number is not None:
                    pages.add(number)
        start = chunk.get("page")
        if start is None:
            continue
        try:
            start_i = int(start)
        except (TypeError, ValueError):
            continue
        end = chunk.get("page_end")
        try:
            end_i = int(end) if end is not None else start_i
        except (TypeError, ValueError):
            end_i = start_i
        end_i = max(end_i, start_i)
        pages.update(range(start_i, end_i + 1))
    return pages


def _chunk_page_for_quote(quote: str, chunk: dict[str, Any]) -> int | None:
    if chunk.get("chunk_kind") == "page_manifest":
        return None
    page_texts = chunk.get("page_texts")
    if isinstance(page_texts, dict):
        for raw_page, page_text in page_texts.items():
            if quote_in_text(quote, str(page_text or "")):
                return _safe_page_number(raw_page)
    text = chunk.get("text") or ""
    if not quote_in_text(quote, text):
        return None
    start = chunk.get("page")
    try:
        return int(start) if start is not None else None
    except (TypeError, ValueError):
        return None


def _chunk_part_rank(chunk: dict[str, Any], preferred: list[str]) -> int:
    """Higher is better: target part beat Index listing lines."""
    names = [n.lower() for n in parts_on_page(chunk.get("document_part"))]
    if not names:
        return 0
    if preferred and _part_match(chunk, preferred):
        return 2
    if set(names) <= {"index"}:
        return -1
    return 1


def _page_allowed_for_evidence(
    page_chunks: list[dict[str, Any]],
    page: int | None,
    preferred: list[str],
    allow_index: bool,
) -> bool:
    if page is None:
        return False
    for chunk in page_chunks:
        page_texts = chunk.get("page_texts")
        if isinstance(page_texts, dict) and any(
            _safe_page_number(raw_page) == page for raw_page in page_texts
        ):
            if allow_index or _chunk_part_rank(chunk, preferred) >= 0:
                return True
        try:
            chunk_page = int(chunk["page"]) if chunk.get("page") is not None else None
        except (TypeError, ValueError):
            continue
        if chunk_page != page:
            continue
        if allow_index or _chunk_part_rank(chunk, preferred) >= 0:
            return True
    return False


_SNIPPET_MAX = 280


def _snippet_for_boxes(text: str) -> str:
    collapsed = " ".join((text or "").split())
    if len(collapsed) <= _SNIPPET_MAX:
        return collapsed
    return collapsed[-_SNIPPET_MAX:]


def _evidence_from_chunks(
    chunks: list[dict[str, Any]], defect: Defect
) -> list[EvidenceRef]:
    """When the model cites nothing, box the inspected pages we actually retrieved."""
    preferred = parts_named_in_where_to_look(defect) or preferred_parts_for_defect(
        defect
    )
    page_chunks = [chunk for chunk in chunks if chunk.get("chunk_kind") == "page"]
    ranked = sorted(
        page_chunks,
        key=lambda chunk: (
            -_chunk_part_rank(chunk, preferred),
            _safe_page_number(chunk.get("page")) or 999999,
        ),
    )
    refs: list[EvidenceRef] = []
    seen: set[int] = set()
    for chunk in ranked:
        if preferred and _chunk_part_rank(chunk, preferred) < 2:
            continue
        try:
            page = _safe_page_number(chunk.get("page"))
        except (TypeError, ValueError):
            page = None
        if page is None or page in seen:
            continue
        quote = _snippet_for_boxes(str(chunk.get("text") or ""))
        if not quote:
            continue
        seen.add(page)
        refs.append(
            EvidenceRef(
                page=page,
                quote=quote,
                chunk_id=str(chunk.get("excerpt_id") or "") or None,
            )
        )
        break
    return refs


def _as_bounding_boxes(raw: Any) -> list[BoundingBox]:
    boxes: list[BoundingBox] = []
    if not isinstance(raw, list):
        return boxes
    for item in raw:
        try:
            box = BoundingBox.model_validate(item)
        except ValidationError:
            continue
        x = float(box.x)
        y = float(box.y)
        width = float(box.w)
        height = float(box.h)
        if width <= 0 or height <= 0:
            continue
        max_x = x + width
        max_y = y + height
        if x > 1.5 or y > 1.5 or max_x > 1.5 or max_y > 1.5:
            scale_x = max(max_x, 1.0)
            scale_y = max(max_y, 1.0)
            x /= scale_x
            width /= scale_x
            y /= scale_y
            height /= scale_y
        x = min(max(x, 0.0), 1.0)
        y = min(max(y, 0.0), 1.0)
        width = min(max(width, 0.0), round(1.0 - x, 6))
        height = min(max(height, 0.0), round(1.0 - y, 6))
        if width <= 0:
            width = min(0.001, 1.0 - x) if x < 1.0 else 0.001
            x = min(x, 1.0 - width)
        if height <= 0:
            height = min(0.001, 1.0 - y) if y < 1.0 else 0.001
            y = min(y, 1.0 - height)
        boxes.append(
            BoundingBox(
                page=int(box.page),
                x=round(x, 6),
                y=round(y, 6),
                w=round(width, 6),
                h=round(height, 6),
            )
        )
    return boxes


def _local_pages(
    layout: dict[int, dict[str, Any]] | None,
    global_pages: list[int],
) -> list[int]:
    """Map stitched filing pages to each document's own page. Drop unmapped pages."""
    if not layout:
        return []
    local: list[int] = []
    for global_page in global_pages:
        meta = page_entry(layout, global_page)
        number = _safe_page_number((meta or {}).get("local_page")) if meta else None
        if number is not None and number not in local:
            local.append(number)
    return local


def _document_type_for_page(
    page_meta: dict[str, Any] | None,
    chunks: list[dict[str, Any]] | None,
    global_page: int | None,
) -> str | None:
    """Document type for this layout page. The slot label wins over the chunk."""
    raw = (page_meta or {}).get("document_part")
    if isinstance(raw, list):
        names = [str(name).strip() for name in raw if str(name).strip()]
        if len(names) == 1:
            return names[0]
        if names:
            return ", ".join(names)
    text = str(raw or "").strip()
    if text:
        return text
    return part_for_page(chunks, global_page)


def bind_inspected_page_evidence(
    evidence: list[FindingEvidence],
    global_pages: list[int],
    layout: dict[int, dict[str, Any]] | None,
) -> list[FindingEvidence]:
    """A quote from an inspected page keeps that page's document.

    Vision reads the page image and returns the quote without an excerpt id.
    The pages in that request already name the document, so the citation is
    not published with an empty document.
    """
    if not evidence or not layout or not global_pages:
        return evidence
    inspected: list[tuple[int, dict[str, Any]]] = []
    for number in global_pages:
        meta = page_entry(layout, number)
        if isinstance(meta, dict):
            inspected.append((number, meta))
    if not inspected:
        return evidence
    identities = {
        (
            _document_type_for_page(meta, None, number),
            str(meta.get("slot_id") or "").strip(),
        )
        for number, meta in inspected
    }
    one_document = len(identities) == 1 and next(iter(identities))[0]
    bound: list[FindingEvidence] = []
    for item in evidence:
        if item.document_part or item.slot_id:
            bound.append(item)
            continue
        boxes, status, page = boxes_on_pages(
            item.quote or "",
            [number for number, _meta in inspected],
            layout,
        )
        meta = page_entry(layout, page) if status == "matched" else None
        if meta is None and one_document and len(inspected) == 1:
            _number, meta = inspected[0]
            status = "page_only"
            boxes = []
        elif meta is None and one_document:
            part, slot = next(iter(identities))
            bound.append(
                item.model_copy(
                    update={
                        "document_part": part,
                        "slot_id": slot or None,
                    }
                )
            )
            continue
        if not isinstance(meta, dict):
            bound.append(item)
            continue
        local_page = _safe_page_number(meta.get("local_page"))
        published_page, published_boxes, boxes_status = _publish_local_evidence(
            local_page=local_page,
            boxes=_as_bounding_boxes(boxes),
            boxes_status=status
            if status in ("matched", "page_only", "unavailable")
            else "unavailable",
        )
        bound.append(
            item.model_copy(
                update={
                    "page": published_page,
                    "bounding_boxes": published_boxes,
                    "boxes_status": boxes_status,
                    "document_part": _document_type_for_page(meta, None, page),
                    "slot_id": str(meta.get("slot_id") or "").strip() or None,
                }
            )
        )
    return bound


def _publish_local_evidence(
    *,
    local_page: int | None,
    boxes: list[BoundingBox],
    boxes_status: BoxesStatus,
) -> tuple[int | None, list[BoundingBox], BoxesStatus]:
    """API page is the page inside the document type.

    The stitched filing page is never returned. A missing box does not clear
    a known document page. Coordinates are sent only when the quote matched.
    """
    if local_page is None:
        return None, [], "unavailable"
    if boxes_status != "matched" or not boxes:
        return local_page, [], "page_only"
    return (
        local_page,
        [box.model_copy(update={"page": local_page}) for box in boxes],
        "matched",
    )


def _excerpt_label(chunk: dict[str, Any]) -> str:
    return excerpt_label(chunk)


def _chunk_span(chunk: dict[str, Any]) -> list[int]:
    """The chunk's own page.

    Borrowed overlap is marked ``--- from page N ---`` for retrieval only.
    A quote taken from that margin still cites this page, not the neighbour.
    """
    start = _safe_page_number(chunk.get("page"))
    if start is None:
        return []
    return [start]


def _choose_evidence_chunk(
    ref: EvidenceRef,
    page_chunks: list[dict[str, Any]],
    layout: dict[int, dict[str, Any]] | None = None,
    visual_index: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Pick the sent chunk that owns this citation.

    A unique matching quote can correct a stale id. A known id with no
    matching quotation must not assign invented text to its document.
    """
    cited_id = re.sub(r"[\[\]]", "", (ref.chunk_id or "")).split("|")[0].strip().lower()
    cited = None
    if cited_id:
        for chunk in page_chunks:
            if _excerpt_label(chunk).strip().lower() == cited_id:
                cited = chunk
                break
    quote = (ref.quote or "").strip()

    def visual_quote(page):
        if page not in ((visual_index or {}).get("pages") or []) or any(
            isinstance(f, dict) and f.get("page") == page
            for f in (visual_index or {}).get("failures") or []
        ):
            return False
        for key in ("field_assessments", "marks"):
            for item in (visual_index or {}).get(key) or []:
                if not isinstance(item, dict) or item.get("page") != page:
                    continue
                try:
                    confident = float(item.get("confidence", 0)) >= 0.85
                except (ValueError, TypeError):
                    confident = False
                if not confident or (
                    key == "field_assessments"
                    and not (
                        item.get("readable") is True
                        and item.get("value_present") is True
                    )
                ):
                    continue
                value = str(item.get("visible_text") or "")
                label = str(item.get("associated_label") or "")
                if value and (
                    source_quote_in_text(quote, value)
                    or source_quote_in_text(quote, f"{label} {value}")
                ):
                    return True
        return False

    quote_hits = [
        chunk
        for chunk in page_chunks
        if quote
        and (
            source_quote_in_text(quote, str(chunk.get("text") or ""))
            or source_quote_in_text(
                quote, _page_text((layout or {}).get(chunk.get("page"), {}))
            )
            or visual_quote(chunk.get("page"))
        )
    ]
    if cited is not None and cited in quote_hits:
        return cited
    page_hits = [
        chunk
        for chunk in quote_hits
        if ref.page is not None and _chunk_page_for_quote(quote, chunk) == ref.page
    ]
    if len(page_hits) == 1:
        return page_hits[0]
    if len(quote_hits) == 1:
        return quote_hits[0]
    if (
        quote_hits
        and len(
            {
                (c.get("page"), c.get("slot_id"), str(c.get("document_part")))
                for c in quote_hits
            }
        )
        == 1
    ):
        return quote_hits[0]
    return None


_PARSER_MARK_TAG = re.compile(
    r"\[(?P<kind>signature|seal)\s*:[^\]]*\]",
    re.IGNORECASE,
)
_TAG_DATE = re.compile(r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b")
_SIGNATURE_MARK_TYPES = frozenset({"signature_like_mark"})
_SEAL_MARK_TYPES = frozenset(
    {
        "notary_seal",
        "ordinary_seal_or_stamp",
        "government_stamp",
        "revenue_stamp",
    }
)
_UNREAD_MARK_DATE = "The signature or seal date was not read from the page image."


def _quote_is_parser_tags_only(quote: str) -> bool:
    """True when the citation is only ``[signature:…]`` or ``[seal:…]`` tags."""
    if not _PARSER_MARK_TAG.search(quote or ""):
        return False
    remainder = _PARSER_MARK_TAG.sub(" ", quote or "")
    remainder = re.sub(r"[^A-Za-z0-9]+", " ", remainder).strip()
    return not remainder


def _dates_inside_mark_tags(quote: str) -> list[str]:
    found: list[str] = []
    for match in _PARSER_MARK_TAG.finditer(quote or ""):
        for date in _TAG_DATE.findall(match.group(0)):
            if date not in found:
                found.append(date)
    return found


def _boxes_from_visual_marks(
    quote: str,
    visual_index: dict[str, Any] | None,
    *,
    document_part: str | None,
    local_page: int | None,
    global_page: int | None,
) -> list[BoundingBox]:
    """Copy stored vision boxes for a signature or seal tag. Never invent one."""
    if not isinstance(visual_index, dict):
        return []
    kinds = {
        match.group("kind").casefold()
        for match in _PARSER_MARK_TAG.finditer(quote or "")
    }
    if not kinds:
        return []
    wanted_types: set[str] = set()
    if "signature" in kinds:
        wanted_types.update(_SIGNATURE_MARK_TYPES)
    if "seal" in kinds:
        wanted_types.update(_SEAL_MARK_TYPES)
    names = {name.casefold() for name in parts_on_page(document_part)}
    boxes: list[BoundingBox] = []
    for raw in visual_index.get("marks") or []:
        if not isinstance(raw, dict):
            continue
        marking_type = str(raw.get("marking_type") or "").strip()
        if marking_type not in wanted_types:
            continue
        document_type = str(raw.get("document_type") or "").strip()
        if names and document_type.casefold() not in names:
            continue
        mark_local = _safe_page_number(raw.get("local_page"))
        mark_page = _safe_page_number(raw.get("page"))
        if local_page is not None and mark_local is not None:
            if mark_local != local_page:
                continue
        elif global_page is not None and mark_page is not None:
            if mark_page != global_page:
                continue
        else:
            continue
        bbox = raw.get("bbox") if isinstance(raw.get("bbox"), dict) else {}
        published = local_page if local_page is not None else mark_local or mark_page
        if published is None:
            continue
        try:
            box = BoundingBox(
                page=int(published),
                x=float(bbox.get("x") or 0),
                y=float(bbox.get("y") or 0),
                w=float(bbox.get("w") or bbox.get("width") or 0),
                h=float(bbox.get("h") or bbox.get("height") or 0),
            )
        except (TypeError, ValueError):
            continue
        if box.w <= 0 or box.h <= 0:
            continue
        boxes.append(box)
    return boxes


def attach_evidence_boxes(
    refs: list[EvidenceRef],
    *,
    layout: dict[int, dict[str, Any]] | None = None,
    chunks: list[dict[str, Any]] | None = None,
    visual_index: dict[str, Any] | None = None,
) -> list[FindingEvidence]:
    """Open the cited chunk's pages only. Never scan the rest of the filing."""
    attached: list[FindingEvidence] = []
    page_chunks = [
        chunk for chunk in (chunks or []) if chunk.get("chunk_kind") != "summary"
    ]
    for ref in refs:
        try:
            chunk = _choose_evidence_chunk(ref, page_chunks, layout, visual_index)
            if chunk is None:
                attached.append(
                    FindingEvidence(
                        page=None,
                        quote=ref.quote or "",
                        bounding_boxes=[],
                        boxes_status="unavailable",
                    )
                )
                continue
            span = _chunk_span(chunk)
            tag_only = _quote_is_parser_tags_only(ref.quote or "")
            if tag_only:
                page = span[0] if span else None
                boxes = []
                status = "page_only" if page is not None else "unavailable"
            else:
                boxes, status, page = boxes_on_pages(
                    ref.quote or "",
                    span,
                    layout,
                )
            boxes_status: BoxesStatus = (
                status
                if status in ("matched", "page_only", "unavailable")
                else "unavailable"
            )
            page_meta = page_entry(layout, page) if layout else None
            local_page = None
            slot_id = None
            if page_meta is not None:
                slot_id = str(page_meta.get("slot_id") or "").strip() or None
                local_page = _safe_page_number(page_meta.get("local_page"))
            document_part = _document_type_for_page(page_meta, chunks, page)
            if not document_part:
                document_part = str(chunk.get("document_part") or "").strip() or None
            published_page, published_boxes, boxes_status = _publish_local_evidence(
                local_page=local_page,
                boxes=_as_bounding_boxes(boxes),
                boxes_status=boxes_status,
            )
            if tag_only:
                mark_boxes = _boxes_from_visual_marks(
                    ref.quote or "",
                    visual_index,
                    document_part=document_part,
                    local_page=local_page,
                    global_page=page,
                )
                if mark_boxes:
                    published_boxes = mark_boxes
                    boxes_status = "matched"
                else:
                    published_boxes = []
                    boxes_status = (
                        "page_only" if published_page is not None else "unavailable"
                    )
            attached.append(
                FindingEvidence(
                    page=published_page,
                    quote=ref.quote or "",
                    bounding_boxes=published_boxes,
                    boxes_status=boxes_status,
                    document_part=document_part,
                    slot_id=slot_id,
                )
            )
        except Exception:
            logger.warning(
                "Failed to attach highlight boxes; leaving citation unboxed",
                exc_info=True,
            )
            attached.append(
                FindingEvidence(
                    page=None,
                    quote=(getattr(ref, "quote", None) or ""),
                    bounding_boxes=[],
                    boxes_status="unavailable",
                )
            )
    return attached


def _one_published_evidence(
    evidence: list[FindingEvidence],
) -> list[FindingEvidence]:
    """The API finding carries one citation. A matched box wins."""
    if len(evidence) <= 1:
        return evidence

    def rank(index: int, item: FindingEvidence) -> tuple[int, int, int]:
        matched = 1 if item.boxes_status == "matched" and item.bounding_boxes else 0
        has_page = 1 if item.page is not None else 0
        return (matched, has_page, -index)

    chosen = max(range(len(evidence)), key=lambda index: rank(index, evidence[index]))
    return [evidence[chosen]]


def _display_evidence_quote(value: str) -> str:
    """Remove retrieval overlap and markup noise from a displayed citation."""
    text = re.split(r"---\s*from\s+page\s+\d+\s*---", value or "", maxsplit=1)[0]
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\|(?:\s*:?-+:?\s*\|)+", " ", text)
    text = re.sub(r"\s*\|\s*", " · ", text)
    text = re.sub(r"\s+", " ", text).strip(" ·")
    if len(text) > 500:
        text = text[:497].rstrip() + "…"
    return text


def apply_evidence_pages(
    response: DefectResponse,
    chunks: list[dict[str, Any]],
    defect: Defect | None = None,
    layout: dict[int, dict[str, Any]] | None = None,
    visual_index: dict[str, Any] | None = None,
) -> DefectResponse:
    """Snap evidence.page to retrieved filing pages; drop rulebook / Index noise."""
    if not response.evidence:
        return response
    page_chunks = [c for c in chunks if c.get("chunk_kind") == "page"]
    preferred: list[str] = []
    allow_index = True
    if defect is not None:
        preferred = parts_named_in_where_to_look(defect) or preferred_parts_for_defect(
            defect
        )
        allow_index = allows_index_evidence(defect)
    grounded: list[EvidenceRef] = []
    for ref in response.evidence:
        quote = ref.quote or ""
        matches = list(page_chunks)
        if not allow_index:
            content_matches = [
                chunk for chunk in matches if _chunk_part_rank(chunk, preferred) >= 0
            ]
            # Index listing lines are not proof for content checks — drop them.
            if matches and not content_matches:
                continue
            matches = content_matches
        owner = _choose_evidence_chunk(ref, matches, layout, visual_index)
        page = owner.get("page") if owner is not None else None
        # Preserve semantic comparison provenance while snapping the model quote
        # to a physical filing page.  Dropping ``operand_id`` here made the
        # comparison policy report that both values were missing even though the
        # model had returned and cited them correctly.
        grounded.append(
            EvidenceRef(
                page=page,
                quote=quote,
                chunk_id=_excerpt_label(owner) if owner is not None else None,
                operand_id=ref.operand_id,
                value=ref.value,
            )
        )
        if owner is not None and page is not None:
            grounded[-1]._verified_source = (
                int(page),
                _excerpt_label(owner),
                tuple(parts_on_page(owner.get("document_part"))),
            )
    response.evidence = grounded
    return response


def apply_status_policy(response: DefectResponse) -> DefectResponse:
    """Use confidence as a review signal, never as contrary filing evidence.

    A grounded failed element is positive evidence of non-compliance. Moving
    that result to ``needs_review`` merely because the model emitted 0.59
    recreates the failure this pipeline is intended to prevent: the filing is
    decisive, but the model is cautious. Compliance is different because it
    asserts that every applicable element passed, so a low-confidence
    compliant answer remains unsafe to publish.
    """
    if response.confidence >= review_confidence_threshold():
        return response
    if response.status == "defect_found":
        failed = any(
            element.state in {"missing", "incomplete"} for element in response.elements
        )
        grounded = any(
            ref.page is not None and bool(ref.quote.strip())
            for ref in response.evidence
        )
        if failed and grounded:
            return response
    if response.status in ("defect_found", "compliant"):
        return _move_to_review(response, gap="low_confidence")
    return response


def apply_review_reason_consistency_policy(
    response: DefectResponse,
) -> DefectResponse:
    """Keep the structured review reason consistent with its numeric score.

    A model may be highly confident that human review is appropriate and still
    label that outcome ``low_confidence``.  That is not the meaning of this
    reason code: it is reserved exclusively for scores below the configured
    publication threshold.
    """
    if (
        response.status == "needs_review"
        and response.gap == "low_confidence"
        and response.confidence >= review_confidence_threshold()
    ):
        response.gap = "ambiguous"
        response.gap_detail = (
            "The evidence is inconclusive even though the model reported a "
            "high confidence in routing the check for review."
        )
    return response


def apply_catalogue_gap_policy(response: DefectResponse) -> DefectResponse:
    """Keep a filing observation when the model picks an unverified legal source.

    ``legal_rule_unverified`` is catalogue governance. It must not replace what
    the filing shows. The published gap becomes ``ambiguous`` and the model's
    observed text and review reason stay in place.
    """
    if response.gap != "legal_rule_unverified":
        return response
    response.gap = "ambiguous"
    if not (response.gap_detail or "").strip():
        response.gap_detail = (
            "The legal source for this catalogue check is not verified."
        )
    return response


def _scrub_tag_dates(text: str, dates: list[str]) -> str:
    cleaned = text or ""
    for date in dates:
        cleaned = re.sub(re.escape(date), "", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([,.;:])", r"\1", cleaned)
    return cleaned.strip(" ,;.")


def _reviewed_visual_pages(visual_index: dict[str, Any] | None) -> set[int]:
    if not isinstance(visual_index, dict):
        return set()
    if str(visual_index.get("status") or "").casefold() != "ok":
        return set()
    pages: set[int] = set()
    for raw in visual_index.get("pages") or []:
        number = _safe_page_number(raw)
        if number is not None:
            pages.add(number)
    return pages


def apply_unreviewed_handwriting_policy(
    response: DefectResponse,
    visual_index: dict[str, Any] | None,
) -> DefectResponse:
    """Do not publish a handwritten date that was only read from a parser tag.

    A typed sentence such as "July 2025" may remain. A date inside
    ``[signature:…]`` or ``[seal:…]`` is withheld when those pages were not
    in the visual index.
    """
    if response.status not in {"needs_review", "defect_found"}:
        return response
    tag_dates: list[str] = []
    tagged_pages: set[int] = set()
    for ref in response.evidence:
        dates = _dates_inside_mark_tags(ref.quote or "")
        if not dates:
            continue
        for date in dates:
            if date not in tag_dates:
                tag_dates.append(date)
        page = _safe_page_number(ref.page)
        if page is not None:
            tagged_pages.add(page)
    if not tag_dates:
        return response
    reviewed = _reviewed_visual_pages(visual_index)
    if tagged_pages and tagged_pages.issubset(reviewed):
        return response
    narrative = " ".join(
        (
            response.summary,
            response.observed,
            response.review_reason,
            response.conclusion,
            response.gap_detail,
        )
    )
    if not any(date in narrative for date in tag_dates):
        return response
    response.status = "needs_review"
    response.gap = "unreadable"
    response.gap_detail = _UNREAD_MARK_DATE
    response.summary = _UNREAD_MARK_DATE
    response.review_reason = (
        "The date beside the signature or seal was not read from the page image."
    )
    response.conclusion = (
        "The handwritten date on the signature or seal was not inspected."
    )
    observed = _scrub_tag_dates(response.observed, tag_dates)
    if observed and not any(date in observed for date in tag_dates):
        response.observed = observed
    else:
        response.observed = _UNREAD_MARK_DATE
    return response


def apply_legal_verification_policy(
    defect: Defect, response: DefectResponse
) -> DefectResponse:
    """Preserve the filing outcome regardless of source-audit metadata.

    ``legal_verification_status`` and source locators are catalogue governance
    fields.  The approved operational requirement, its applicability and the
    filing evidence determine the filing status.  Keep this compatibility
    helper as a no-op so older callers cannot silently reinstate the former
    pre-retrieval gate.
    """
    del defect
    return response


def apply_scope_coverage_policy(
    response: DefectResponse,
    *,
    scope_complete: bool,
    prompt_truncated: bool = False,
) -> DefectResponse:
    """Collection-wide compliance and document absence require complete evidence.

    A local blank or mismatch can be proved on one page. Claiming that an
    attachment does not exist anywhere in the filing cannot.
    """
    failure_details = [
        e.detail for e in response.elements if e.state in {"missing", "incomplete"}
    ]
    absence = response.status == "defect_found" and all(
        re.search(
            r"\b(?:copy|order|document|application|annexure)\b.{0,120}\b(?:not\s+(?:filed|included|attached|annexed)|missing\s+from)\b|"
            r"\b(?:no|missing)\s+(?:certified\s+|true\s+)?(?:copy|order|document|application|annexure)\b",
            detail,
            re.IGNORECASE,
        )
        for detail in (
            failure_details or [response.summary + " " + response.conclusion]
        )
    )
    if scope_complete or (response.status != "compliant" and not absence):
        return response
    detail = (
        "The complete relevant evidence exceeded the prompt evidence limit."
        if prompt_truncated
        else "The complete relevant document scope was not inspected."
    )
    return _move_to_review(
        response,
        gap="element_page_not_in_excerpts",
        detail=detail,
    )


def apply_element_status_contract_policy(
    response: DefectResponse,
    *,
    scope_complete: bool,
    visual_required: bool = False,
    visual_complete: bool = False,
    visual_gap_detail: str = "",
) -> DefectResponse:
    """Reconcile the published status with the model's element findings.

    The model returns one state per required element, but historically the
    free-form status could contradict those states. This contract is
    deliberately asymmetric: grounded failure can establish a defect;
    compliance requires complete scope; unreadable/conflicting evidence stays
    reviewable; and an internally contradictory defect is withheld.
    """
    # Retrieving a complete scope does not turn "not proved" into a positive
    # omission. Normalise uncertainty-only failed elements before promotion.
    unproven = [
        item
        for item in response.elements
        if item.state in {"missing", "incomplete"}
        and _ADMITTED_UNCERTAINTY.search(item.detail)
    ]
    established = [
        item
        for item in response.elements
        if item.state in {"missing", "incomplete"} and item not in unproven
    ]
    for item in unproven:
        item.state = "not_visible"
    if (
        unproven
        and not established
        and response.status in {"defect_found", "needs_review", "compliant"}
    ):
        response.status = "needs_review"
        response.gap = "ambiguous"
        response.review_reason = response.gap_detail = (
            "The cited evidence does not establish the proposed failure for "
            + ", ".join(item.name for item in unproven)
            + "."
        )
        return response
    if response._conclusive_profile and response.status in {
        "compliant",
        "not_applicable",
    }:
        return response
    failed = [
        element
        for element in response.elements
        if element.state in {"missing", "incomplete"}
    ]
    unresolved = [
        element for element in response.elements if element.state == "not_visible"
    ]
    grounded = any(
        ref.page is not None and bool(ref.quote.strip()) for ref in response.evidence
    )
    visual_ready = not visual_required or visual_complete

    if response.status == "needs_review":
        if (
            response.elements
            and all(item.state == "present" for item in response.elements)
            and scope_complete
            and visual_ready
            and response.gap == "ambiguous"
            and not str(response.gap_detail or response.review_reason or "").strip()
        ):
            response.status = "compliant"
            response.gap = None
            response.review_reason = ""
            response.conclusion = "Every applicable requirement element was verified from the complete evidence."
            return response
        material_visual_uncertainty = response.gap in {"unreadable", "conflict"}
        if (
            failed
            and grounded
            and scope_complete
            and visual_ready
            and not material_visual_uncertainty
        ):
            response.status = "defect_found"
            response.confidence = max(response.confidence, 0.9)
            response.gap = None
            response.gap_detail = ""
            response.review_reason = ""
            if not response.conclusion.strip():
                response.conclusion = (
                    "The grounded filing evidence establishes a required element "
                    "as missing or incomplete."
                )
        return response

    if (
        response.status == "compliant"
        and failed
        and grounded
        and scope_complete
        and visual_ready
    ):
        response.status = "defect_found"
        response.confidence = max(response.confidence, 0.9)
        response.gap = None
        response.gap_detail = ""
        response.review_reason = ""
        if not response.conclusion.strip():
            response.conclusion = (
                "The grounded filing evidence establishes a required element "
                "as missing or incomplete."
            )
        return response

    if response.status == "compliant" and (
        not scope_complete or unresolved or (visual_required and not visual_complete)
    ):
        visual_gap = visual_required and not visual_complete
        return _move_to_review(
            response,
            gap="unreadable" if visual_gap else "ambiguous",
            detail=(
                visual_gap_detail
                if visual_gap and visual_gap_detail
                else "A required visual element was not completely inspected."
                if visual_gap
                else (
                    "The following required fields remain unverified: "
                    + ", ".join(element.name for element in unresolved)
                    + "."
                    if unresolved
                    else "The required document text was not fully evaluated."
                )
            ),
        )

    if (
        response.status == "defect_found"
        and response.elements
        and not failed
        and not unresolved
    ):
        return _move_to_review(
            response,
            gap="ambiguous",
            detail=(
                "The returned Defect status contradicts the element findings, "
                "which mark every required element present."
            ),
        )
    return response


def apply_final_evidence_contract_policy(
    response: DefectResponse,
    *,
    complete_document_retried: bool = True,
) -> DefectResponse:
    """Keep exhausted retrieval failures visible in the manual-review queue.

    ``part_not_in_excerpts`` and ``element_page_not_in_excerpts`` are internal
    retry signals.  The workflow expands them to the complete relevant parts
    before this policy runs.  If either signal survives that retry, the check
    did not complete technically.  It must remain visible as ``Needs Review``
    rather than disappearing into a private terminal status.

    ``complete_document_retried`` is true only after that retry called the
    model. A context follow-up is not that retry. Leaving the flag false keeps
    a missing-page answer in review.
    """
    if not complete_document_retried:
        return response
    if response.status != "needs_review" or response.gap not in {
        "part_not_in_excerpts",
        "element_page_not_in_excerpts",
    }:
        return response
    original_detail = response.gap_detail.strip()
    response.status = "needs_review"
    response.confidence = min(
        response.confidence, max(0.0, review_confidence_threshold() - 0.01)
    )
    response.summary = (
        "This check could not be completed because its required evidence was not "
        "processed."
    )
    response.observed = (
        "The evidence-retrieval contract remained incomplete after the "
        "complete-document retry."
    )
    response.conclusion = "Retry this check after the required document pages are available to the evaluator."
    if original_detail:
        response.observed += f" Technical detail: {original_detail}"
    return response


def apply_publication_decision_policy(response: DefectResponse) -> DefectResponse:
    """Last-mile invariant: an unresolved element alone cannot prove a defect."""
    if response.status != "defect_found" or response._conclusive_profile:
        return response
    if _ADMITTED_UNCERTAINTY.search(response.conclusion) and not re.search(
        r"\b(?:missing|absent|defective|incomplete|omits?|not\s+(?:met|satisfied|filed))\b",
        response.conclusion,
        re.IGNORECASE,
    ):
        return _move_to_review(
            response,
            gap="ambiguous",
            detail="The check's conclusion leaves its required fact unresolved; it does not establish a defect.",
        )
    failures = [
        item for item in response.elements if item.state in {"missing", "incomplete"}
    ]
    established = [
        item for item in failures if not _ADMITTED_UNCERTAINTY.search(item.detail)
    ]
    if not established and (
        any(item.state == "not_visible" for item in response.elements)
        or _ADMITTED_UNCERTAINTY.search(_response_claim_text(response))
        or response.gap
        in {
            "unreadable",
            "conflict",
            "part_not_in_excerpts",
            "element_page_not_in_excerpts",
        }
    ):
        return _move_to_review(
            response,
            gap="ambiguous",
            detail="The decisive requirement remains unverified; the available evidence does not establish a failed element.",
        )
    return response


def apply_internal_contradiction_policy(
    defect: Defect, response: DefectResponse
) -> DefectResponse:
    """Treat an affirmative filing contradiction as a defect, not uncertainty."""
    if response.status != "needs_review" or response.gap != "conflict":
        return response
    if _decision_profile(defect) == "office_report_delay" and (
        has_printed_limitation_alternatives(
            "\n".join(ref.quote for ref in response.evidence)
        )
    ):
        # Branch selection belongs to the source-based evaluation. Merely
        # quoting the two preprinted branches cannot promote review to Defect.
        return response
    wording = f"{defect.defect} {check_requirement(defect)}".casefold()
    represented_sides = set().union(
        *(asserted_represented_sides(ref.quote or "") for ref in response.evidence)
    )
    representation_check = _decision_profile(defect) == "memo_side_representation" or (
        "specify whether" in wording
        and any(term in wording for term in ("appears", "appearing", "represented"))
    )
    if representation_check and len(represented_sides) < 2:
        return response
    conflict_text = " ".join(
        (
            response.summary,
            response.observed,
            response.gap_detail,
            response.review_reason,
            response.conclusion,
        )
    ).casefold()
    technical_conflict = any(
        term in conflict_text
        for term in (
            "ocr",
            "extracted text",
            "visual mark",
            "visible mark",
            "page image",
            "scan quality",
        )
    )
    comparison_check = any(
        term in wording
        for term in (
            "correct",
            "consistent",
            "correspond",
            "match",
            "same",
            "inconsistent",
            "conflict",
        )
    )
    affirmative_mismatch = any(
        term in conflict_text
        for term in (
            "does not match",
            "do not match",
            "differs from",
            "different from",
            "mismatch",
            "inconsistent",
            "contradict",
            "conflicting",
            "while the",
            "whereas the",
        )
    )
    grounded_quotes = {
        ref.quote.strip().casefold()
        for ref in response.evidence
        if ref.page is not None and ref.quote.strip()
    }
    if (
        not technical_conflict
        and comparison_check
        and affirmative_mismatch
        and len(grounded_quotes) >= 2
    ):
        response.status = "defect_found"
        response.confidence = max(response.confidence, 0.9)
        response.gap = None
        response.gap_detail = ""
        response.review_reason = ""
        if "review" in response.summary.casefold():
            response.summary = (
                "The filing contains incompatible particulars for this requirement."
            )
        if not response.observed:
            response.observed = (
                "The inspected filing documents state two incompatible values."
            )
        response.conclusion = (
            "The inconsistent filing particulars do not satisfy the requirement."
        )
        return response
    if not any(
        term in wording for term in ("specify whether", "inconsistent", "correctly")
    ):
        return response
    if len(represented_sides) < 2:
        return response
    response.status = "defect_found"
    response.confidence = max(response.confidence, 0.9)
    response.gap = None
    response.gap_detail = ""
    response.review_reason = ""
    response.summary = "The filing gives inconsistent party-side descriptions."
    response.observed = "The relevant filing text identifies more than one incompatible represented side."
    response.conclusion = "The required represented side is internally inconsistent."
    return response


def apply_visual_field_policy(
    defect: Defect,
    response: DefectResponse,
    visual_index: dict[str, Any] | None,
) -> DefectResponse:
    """Resolve owned date-presence failures from completed field review."""
    if not isinstance(visual_index, dict):
        return response
    wording = f"{defect.defect} {check_requirement(defect)}".casefold()
    simple_date_presence = (
        "date" in wording
        and any(
            term in wording
            for term in ("mention the date", "does not mention", "date is blank")
        )
        and not any(
            term in wording
            for term in ("same as", "prior date", "earlier than", "later than")
        )
    )
    check_id = re.sub(r"[^A-Z0-9]", "", defect.check_id.upper())
    vakalatnama_date_owner = check_id == "D57"
    if not simple_date_presence and not vakalatnama_date_owner:
        return response
    required = {part.casefold() for part in defect.inspect_parts}
    assessments = []
    for item in visual_index.get("field_assessments") or []:
        if not isinstance(item, dict) or item.get("field") != "execution_date":
            continue
        document_type = str(item.get("document_type") or "").casefold()
        if vakalatnama_date_owner and "vakalat" not in document_type:
            continue
        if required and not any(
            part in document_type or document_type in part for part in required
        ):
            continue
        assessments.append(item)
    if not assessments:
        blank_date = any(
            re.search(r"(?im)^\s*(?:dated|date)\s*[:\-]\s*$", ref.quote or "")
            for ref in response.evidence
        )
        positive_date_mark = any(
            isinstance(mark, dict)
            and str(mark.get("marking_type") or "").casefold()
            in {"handwritten_field_value", "date_field_value"}
            and "date" in str(mark.get("associated_label") or "").casefold()
            for mark in visual_index.get("marks") or []
        )
        target_pages = {
            _safe_page_number(item.get("page"))
            for item in visual_index.get("targets") or []
            if isinstance(item, dict)
        }
        reviewed_pages = {
            _safe_page_number(page) for page in visual_index.get("pages") or []
        }
        visual_scope_complete = bool(
            str(visual_index.get("status") or "").casefold() == "ok"
            and target_pages
            and None not in target_pages
            and target_pages.issubset(reviewed_pages)
            and not visual_index.get("failures")
        )
        if blank_date and visual_scope_complete and not positive_date_mark:
            assessments = [
                {
                    "field": "execution_date",
                    "readable": True,
                    "value_present": False,
                }
            ]
    if not assessments or not all(bool(item.get("readable")) for item in assessments):
        return response
    if all(bool(item.get("value_present")) for item in assessments):
        # D-57 still needs the actual chronology comparison.  Presence alone
        # cannot establish compliance, so leave that decision to the grounded
        # evaluator.
        if vakalatnama_date_owner:
            return response
        response.status = "compliant"
        response.confidence = max(response.confidence, 0.9)
        response.summary = "The execution date is present in the inspected date field."
        response.observed = response.summary
        response.conclusion = "The date requirement is satisfied."
    else:
        response.status = "defect_found"
        response.confidence = max(response.confidence, 0.9)
        response.summary = "The inspected execution-date field is blank."
        response.observed = (
            "The complete relevant page shows the date label without an entered value."
        )
        response.conclusion = "The required execution date is missing."
    response.gap = None
    response.gap_detail = ""
    return response


def apply_margin_layout_policy(
    defect: Defect,
    response: DefectResponse,
    layout: dict[int, dict[str, Any]] | None,
) -> DefectResponse:
    """Measure D-89 margins from normalized PDF/OCR word geometry.

    The check states fixed dimensions, so a deterministic measurement is more
    reliable than asking the model to infer centimetres from a screenshot.
    A small tolerance absorbs box-rounding noise without excusing a real miss.
    """
    if _normalized_check_id(defect) != "D89" or not layout:
        return response
    wanted = {part.casefold() for part in defect.inspect_parts}
    measurements: list[tuple[int, float, float, float, float, str]] = []
    incomplete = False
    for raw_page, entry in sorted(layout.items()):
        if not isinstance(entry, dict):
            incomplete = True
            continue
        names = {part.casefold() for part in parts_on_page(entry.get("document_part"))}
        if wanted and not any(
            expected in actual or actual in expected
            for expected in wanted
            for actual in names
        ):
            continue
        words = [item for item in entry.get("words") or [] if isinstance(item, dict)]
        try:
            width = float(entry.get("width") or 0)
            height = float(entry.get("height") or 0)
            page = int(raw_page)
        except (TypeError, ValueError):
            incomplete = True
            continue
        if width <= 1 or height <= 1 or not words:
            incomplete = True
            continue
        boxes = []
        for word in words:
            try:
                x = float(word.get("x"))
                y = float(word.get("y"))
                w = float(word.get("w"))
                h = float(word.get("h"))
            except (TypeError, ValueError):
                continue
            if w <= 0 or h <= 0:
                continue
            boxes.append(
                (x, y, x + w, y + h, str(word.get("text") or word.get("t") or ""))
            )
        if not boxes:
            incomplete = True
            continue
        left_box = min(boxes, key=lambda box: box[0])
        right_box = max(boxes, key=lambda box: box[2])
        top_box = min(boxes, key=lambda box: box[1])
        bottom_box = max(boxes, key=lambda box: box[3])
        margins = (
            left_box[0] * width,
            (1.0 - right_box[2]) * width,
            top_box[1] * height,
            (1.0 - bottom_box[3]) * height,
        )
        nearest = min(
            (left_box, right_box, top_box, bottom_box),
            key=lambda box: min(box[0], 1 - box[2], box[1], 1 - box[3]),
        )
        measurements.append((page, *margins, nearest[4]))
    if not measurements:
        return response
    horizontal = 4.0 * 72.0 / 2.54
    vertical = 2.0 * 72.0 / 2.54
    tolerance = 3.0
    failures = [
        row
        for row in measurements
        if row[1] + tolerance < horizontal
        or row[2] + tolerance < horizontal
        or row[3] + tolerance < vertical
        or row[4] + tolerance < vertical
    ]
    if failures:
        page, left, right, top, bottom, token = failures[0]
        response.status = "defect_found"
        response.confidence = max(response.confidence, 0.95)
        response.gap = None
        response.gap_detail = ""
        response.summary = (
            f"Page {page} measures approximately {left:.1f}pt left, "
            f"{right:.1f}pt right, {top:.1f}pt top and {bottom:.1f}pt bottom; "
            "at least one required margin is undersized."
        )
        response.observed = response.summary
        response.conclusion = (
            "The required 4 cm horizontal and 2 cm vertical margins are not met."
        )
        response.evidence = [
            EvidenceRef(page=page, quote=token or "Measured page content boundary")
        ]
    elif not incomplete:
        response.status = "compliant"
        response.confidence = max(response.confidence, 0.95)
        response.gap = None
        response.gap_detail = ""
        response.summary = "All covered petition and synopsis pages meet the measured margin thresholds."
        response.observed = response.summary
        response.conclusion = "The margin requirement is satisfied."
    return response


_AOR_EXECUTION_ENDORSEMENT = re.compile(
    r"\b(?:executed\s+in\s+my\s+presence|satisf(?:ied|y).{0,80}due\s+execution|"
    r"due\s+execution.{0,80}(?:certif|satisf)|identified\s+and\s+accepted)\b",
    re.IGNORECASE | re.DOTALL,
)


def apply_deterministic_postclassification_policy(
    defect: Defect,
    response: DefectResponse,
    chunks: list[dict[str, Any]],
    visual_index: dict[str, Any] | None,
    *,
    scope_complete: bool,
) -> DefectResponse:
    """Resolve complete, field-specific evidence after all retrieval retries."""
    if _normalized_check_id(defect) != "D75" or not scope_complete:
        return response
    if response.status != "needs_review":
        return response
    text = "\n".join(str(chunk.get("text") or "") for chunk in chunks)
    if _AOR_EXECUTION_ENDORSEMENT.search(text):
        return response
    if not isinstance(visual_index, dict):
        return response
    target_pages = {
        _safe_page_number(item.get("page"))
        for item in visual_index.get("targets") or []
        if isinstance(item, dict)
    }
    reviewed_pages = {
        _safe_page_number(page) for page in visual_index.get("pages") or []
    }
    visual_complete = bool(
        str(visual_index.get("status") or "").casefold() == "ok"
        and target_pages
        and None not in target_pages
        and target_pages.issubset(reviewed_pages)
        and not visual_index.get("failures")
    )
    if not visual_complete:
        return response
    page = next(
        (
            _safe_page_number(chunk.get("page"))
            for chunk in chunks
            if str(chunk.get("text") or "").strip()
        ),
        None,
    )
    response.status = "defect_found"
    response.confidence = max(response.confidence, 0.9)
    response.gap = None
    response.gap_detail = ""
    response.summary = (
        "The complete Vakalatnama contains no AOR certification that execution "
        "occurred in the AOR's presence and no endorsement of due execution."
    )
    response.observed = response.summary
    response.conclusion = "The required AOR execution endorsement is missing."
    if not response.evidence and page is not None:
        response.evidence = [
            EvidenceRef(page=page, quote="Vakalatnama execution block")
        ]
    return response


_D56_PARAGRAPH_RANGE = re.compile(
    r"\b(?:SLP|petition)\s+from\s+para(?:graph)?s?\s+"
    r"(?P<start>\d{1,3})\s*(?:to|[-–—])\s*(?P<end>\d{1,3})\b",
    re.IGNORECASE,
)
_D56_PARAGRAPH_FAILURE = re.compile(
    r"(?:paragraph|\bpara\b).{0,120}"
    r"(?:blank|incomplete|missing|omitt|leav|no\s+(?:start|number|range))|"
    r"(?:blank|incomplete|missing|omitt|leav).{0,120}(?:paragraph|\bpara\b)",
    re.IGNORECASE | re.DOTALL,
)
_D56_DROPPED_RANGE = re.compile(r"\bpara(?:graph)?s?\s+to\s+\d{1,3}\b", re.IGNORECASE)
_D56_BLANK_DATE = re.compile(
    r"\bthis\s+(?:\[(?:_+|\s*)\]|_+)?\s*day\s+of\b",
    re.IGNORECASE,
)
_D56_BLANK_PAGE_END = re.compile(
    r"\bfrom\s+page\s+\S+\s+to\s*(?:\[(?:_+|\s*)\]|_+)?"
    r"(?=\s+(?:and\b|SLP\b)|\s*$)",
    re.IGNORECASE,
)


def _d56_affidavit_markdown(
    layout: dict[int, dict[str, Any]] | None,
) -> list[tuple[int, str]]:
    pages: list[tuple[int, str]] = []
    for page_number, page in sorted((layout or {}).items()):
        if not isinstance(page, dict):
            continue
        if not any(
            name.casefold() == "affidavit"
            for name in parts_on_page(page.get("document_part"))
        ):
            continue
        # Use only persisted LlamaParse text here. Coordinate words are the
        # representation being cross-checked and must not prove themselves.
        text = str(page.get("markdown") or page.get("text") or "").strip()
        if text:
            pages.append((int(page_number), text))
    return pages


def apply_affidavit_reference_policy(
    defect: Defect,
    response: DefectResponse,
    layout: dict[int, dict[str, Any]] | None,
    *,
    scope_complete: bool,
) -> DefectResponse:
    """Reject D-56 paragraph failures caused by a dropped OCR numeral.

    The persisted LlamaParse page text and the coordinate word layer are
    independent representations of the same page. A complete numeric range in
    the former disproves an allegation based only on a missing coordinate word.
    Independent date or page-reference failures remain defects.
    """
    if (
        _normalized_check_id(defect) != "D56"
        or response.status != "defect_found"
        or not scope_complete
    ):
        return response
    pages = _d56_affidavit_markdown(layout)
    parsed_range: tuple[int, re.Match[str]] | None = None
    for page_number, text in pages:
        match = _D56_PARAGRAPH_RANGE.search(text)
        if match:
            parsed_range = (page_number, match)
            break
    if parsed_range is None:
        return response

    response_text = " ".join(
        part
        for part in (
            response.summary,
            response.observed,
            response.conclusion,
            *(f"{item.name} {item.detail}" for item in response.elements),
        )
        if part
    )
    if not _D56_PARAGRAPH_FAILURE.search(response_text):
        return response

    page_number, match = parsed_range
    start = match.group("start")
    end = match.group("end")
    confirmed = f"The Affidavit states the petition paragraph range {start} to {end}."
    repaired_element = False
    for element in response.elements:
        if element.state not in {"missing", "incomplete"}:
            continue
        if not re.search(
            r"\b(?:paragraphs?|para)\b",
            f"{element.name} {element.detail}",
            re.IGNORECASE,
        ):
            continue
        element.state = "present"
        element.detail = confirmed
        repaired_element = True

    remaining = [
        item
        for item in response.elements
        if item.state in {"missing", "incomplete", "conflict", "unreadable"}
    ]
    if repaired_element and response.elements and not remaining:
        response.status = "compliant"
        response.summary = "The Affidavit states its required date, paragraph range and page reference."
        response.observed = confirmed
        response.conclusion = "The Affidavit reference requirement is satisfied."
    else:
        full_text = "\n".join(text for _page, text in pages)
        independent: list[str] = []
        if _D56_BLANK_DATE.search(full_text):
            independent.append("the verification day is blank")
        if _D56_BLANK_PAGE_END.search(full_text):
            independent.append("the petition page range has no ending value")
        if remaining:
            independent.extend(
                item.detail.strip()
                for item in remaining
                if item.detail.strip() and item.detail.strip() not in independent
            )
        if not independent:
            # The paragraph allegation is disproved, but the other mandatory
            # elements are not independently established by this safeguard.
            response = _move_to_review(
                response,
                gap="ambiguous",
                detail=(
                    "The paragraph range is present; the Affidavit date and page "
                    "reference still require a reliable determination."
                ),
            )
            response.summary = "The paragraph range is present, but the remaining D-56 elements are uncertain."
            response.observed = confirmed
            response.conclusion = (
                "The available representations do not decide every D-56 element."
            )
            return response
        response.status = "defect_found"
        response.summary = (
            "The Affidavit has an independently incomplete required reference."
        )
        response.observed = confirmed + " However, " + "; ".join(independent) + "."
        response.conclusion = (
            "D-56 remains a defect only for the independently incomplete "
            "Affidavit element or elements."
        )

    response.confidence = max(response.confidence, 0.95)
    response.gap = None
    response.gap_detail = ""
    response.review_reason = ""
    response.evidence_request = None
    repaired_quote = False
    for item in response.evidence:
        if item.page == page_number and (
            _D56_PARAGRAPH_FAILURE.search(item.quote)
            or _D56_DROPPED_RANGE.search(item.quote)
        ):
            item.quote = f"SLP from para {start} to {end}"
            repaired_quote = True
    if not repaired_quote and not any(
        item.page == page_number and f"para {start} to {end}" in item.quote
        for item in response.evidence
    ):
        response.evidence.append(
            EvidenceRef(page=page_number, quote=f"SLP from para {start} to {end}")
        )
    return response


_CHECKLIST_ITEM_CLAIM = re.compile(
    r"\b(?:numbered\s+)?item\s+(?P<number>\d{1,2})"
    r"(?:\s*\(\s*(?P<subitem>[ivxlcdm]+|[a-z])\s*\))?"
    r".{0,80}?\b(?:unanswered|has\s+no\s+answer|without\s+an\s+answer|"
    r"left\s+blank|response\s+(?:is\s+)?blank)\b",
    re.IGNORECASE | re.DOTALL,
)
_CHECKLIST_NUMBER = re.compile(r"^(?P<number>\d{1,2})[.)]?$")
_CHECKLIST_SUBITEM = re.compile(r"^\(?(?P<subitem>[ivxlcdm]+|[a-z])\)?$", re.IGNORECASE)
_CHECKLIST_ANSWER = {"YES": "YES", "NO": "NO", "NA": "NA"}


def _checklist_unanswered_claims(
    response: DefectResponse,
) -> list[tuple[str, str | None]]:
    """Return checklist item identifiers the model expressly calls unanswered."""
    text = " ".join(
        part
        for part in (
            response.summary,
            response.observed,
            response.conclusion,
            response.gap_detail,
            *(item.detail for item in response.elements),
        )
        if part
    )
    claims: list[tuple[str, str | None]] = []
    for match in _CHECKLIST_ITEM_CLAIM.finditer(text):
        claim = (
            match.group("number"),
            (match.group("subitem") or "").casefold() or None,
        )
        if claim not in claims:
            claims.append(claim)
    return claims


def _checklist_answer_token(value: Any) -> str | None:
    token = re.sub(r"[^A-Za-z]", "", str(value or "")).upper()
    return _CHECKLIST_ANSWER.get(token)


def _checklist_page(page: dict[str, Any]) -> bool:
    return any(
        "checklist" in part.casefold() or "check list" in part.casefold()
        for part in parts_on_page(page.get("document_part"))
    )


def _checklist_item_answer(
    layout: dict[int, dict[str, Any]],
    number: str,
    subitem: str | None,
) -> tuple[int, str] | None:
    """Read a checklist response from the right-hand answer column.

    Layout words preserve the table coordinates even when linear OCR places the
    answer away from its question.  Restricting responses to the right-hand
    column prevents nearby prose from being mistaken for YES/NO/N.A.
    """
    for raw_page_number, page in sorted(layout.items()):
        if not isinstance(page, dict) or not _checklist_page(page):
            continue
        words = [word for word in page.get("words") or [] if isinstance(word, dict)]
        anchors: list[tuple[str, float]] = []
        for word in words:
            try:
                x = float(word.get("x"))
                y = float(word.get("y"))
            except (TypeError, ValueError):
                continue
            match = _CHECKLIST_NUMBER.fullmatch(str(word.get("t") or "").strip())
            if match and x <= 0.16:
                anchors.append((match.group("number"), y))
        anchors.sort(key=lambda item: item[1])
        for index, (found_number, start_y) in enumerate(anchors):
            if found_number != number:
                continue
            end_y = anchors[index + 1][1] if index + 1 < len(anchors) else 1.01
            segment_start = start_y - 0.006
            segment_end = end_y - 0.002
            if subitem:
                subanchors: list[tuple[str, float]] = []
                for word in words:
                    try:
                        x = float(word.get("x"))
                        y = float(word.get("y"))
                    except (TypeError, ValueError):
                        continue
                    match = _CHECKLIST_SUBITEM.fullmatch(
                        str(word.get("t") or "").strip()
                    )
                    if match and 0.14 <= x <= 0.24 and segment_start <= y < segment_end:
                        subanchors.append((match.group("subitem").casefold(), y))
                subanchors.sort(key=lambda item: item[1])
                for subindex, (found_subitem, sub_y) in enumerate(subanchors):
                    if found_subitem != subitem:
                        continue
                    segment_start = sub_y - 0.006
                    segment_end = (
                        subanchors[subindex + 1][1] - 0.002
                        if subindex + 1 < len(subanchors)
                        else segment_end
                    )
                    break
                else:
                    continue
            answers: list[tuple[float, str]] = []
            for word in words:
                try:
                    x = float(word.get("x"))
                    y = float(word.get("y"))
                except (TypeError, ValueError):
                    continue
                answer = _checklist_answer_token(word.get("t"))
                if answer and x >= 0.78 and segment_start <= y < segment_end:
                    answers.append((y, answer))
            if answers:
                answers.sort(key=lambda item: item[0])
                return int(raw_page_number), answers[0][1]
    return None


def apply_checklist_response_policy(
    defect: Defect,
    response: DefectResponse,
    layout: dict[int, dict[str, Any]] | None,
    *,
    scope_complete: bool,
) -> DefectResponse:
    """Reject D-61 false positives caused by losing the answer table column."""
    if (
        _normalized_check_id(defect) != "D61"
        or response.status != "defect_found"
        or not scope_complete
        or not layout
    ):
        return response
    claims = _checklist_unanswered_claims(response)
    if not claims:
        return response
    resolved: dict[tuple[str, str | None], tuple[int, str]] = {}
    for claim in claims:
        answer = _checklist_item_answer(layout, *claim)
        if answer is None:
            return response
        resolved[claim] = answer

    # Preserve a defect supported by an independent failed element. Only the
    # contradicted unanswered-item finding is repaired here.
    for element in response.elements:
        if element.state not in {"missing", "incomplete"}:
            continue
        element_text = f"{element.name} {element.detail}"
        matched = [
            claim
            for claim in claims
            if re.search(
                rf"\bitem\s+{re.escape(claim[0])}\b",
                element_text,
                re.IGNORECASE,
            )
        ]
        if not matched:
            return response
        answer_values = ", ".join(resolved[claim][1] for claim in matched)
        element.state = "present"
        element.detail = f"The response column records {answer_values}."

    labels = [
        f"{number}{f'({subitem})' if subitem else ''}={resolved[(number, subitem)][1]}"
        for number, subitem in claims
    ]
    response.status = "compliant"
    response.confidence = max(response.confidence, 0.95)
    response.gap = None
    response.gap_detail = ""
    response.review_reason = ""
    response.evidence_request = None
    response.summary = (
        "The Advocate's Checklist records a response for the claimed unanswered "
        "item or items."
    )
    response.observed = "The response column records " + ", ".join(labels) + "."
    response.conclusion = "The claimed unanswered Checklist item is completed."
    response.evidence = [
        EvidenceRef(page=page, quote=answer)
        for page, answer in dict.fromkeys(resolved.values())
    ]
    return response


def apply_conditional_manifest_policy(
    defect: Defect,
    response: DefectResponse,
    layout: dict[int, dict[str, Any]] | None,
) -> DefectResponse:
    """Return N/A when a complete manifest affirmatively lacks the trigger.

    This is deliberately limited to requirements phrased as a condition
    (``Where ...``) and catalogue-provided trigger phrases. It never turns an
    incomplete or unlabelled manifest into an absence finding.
    """
    if not check_requirement(defect).lstrip().casefold().startswith("where "):
        return response
    if response.status == "defect_found":
        return response
    raw_terms = str(getattr(defect, "trigger_words", "") or "")
    terms = [
        " ".join(item.casefold().split())
        for item in re.split(r"[;\n|]+", raw_terms)
        if len(" ".join(item.split())) >= 5
    ]
    if not terms or not layout:
        return response
    pages: list[str] = []
    for entry in layout.values():
        if not isinstance(entry, dict) or not parts_on_page(entry.get("document_part")):
            return response
        direct = str(entry.get("text") or entry.get("markdown") or "").strip()
        if direct:
            pages.append(direct)
            continue
        words = [
            str(item.get("text") or item.get("t") or "").strip()
            for item in entry.get("words") or []
            if isinstance(item, dict)
        ]
        pages.append(" ".join(item for item in words if item))
    corpus = " ".join(" ".join(pages).casefold().split())
    if not corpus or any(term in corpus for term in terms):
        return response
    response.status = "not_applicable"
    response.confidence = 1.0
    response.gap = None
    response.gap_detail = ""
    response.summary = (
        "Not applicable because the complete document manifest contains no "
        "evidence of the factual condition that activates this requirement."
    )
    response.observed = response.summary
    response.conclusion = "The conditional requirement is not activated."
    return response


_ADMITTED_UNCERTAINTY = re.compile(
    r"\b(?:cannot|could\s+not|unable\s+to|not\s+possible\s+to)\s+"
    r"(?:be\s+)?(?:determin(?:e|ed)|establish(?:ed)?|verif(?:y|ied)|"
    r"compar(?:e|ed)|confirm(?:ed)?|ascertain(?:ed)?|read|decid(?:e|ed)|completed|made)|"
    r"\b(?:authoritative\s+)?(?:filing\s+date|filed\s+date|date\s+needed\s+for\s+comparison)\b.{0,80}\bunavailable\b|"
    r"\b(?:not|never)\s+(?:(?:been|be)\s+)?(?:(?:clearly|fully|conclusively|independently|authoritatively)\s+)?(?:established|determined|verified|confirmed|measured)|"
    r"\bnot\s+(?:clearly\s+)?identifiable\b|"
    r"\bunmeasured\b|\bunavailable\s+for\s+(?:comparison|inspection|verification)\b|"
    r"\b(?:does|do|did)\s+not\s+(?:establish|prove|confirm|verify)\b|"
    r"\b(?:not\s+enough|insufficient)\s+(?:evidence|proof)\b|"
    r"\bno\s+(?:reliable\s+)?(?:measurement|assessment|observation|verification)\b|"
    r"\b(?:unclear|uncertain|undetermined|unresolved|unverified|insufficient\s+evidence|inconclusive|"
    r"requires?\s+(?:manual\s+)?(?:review|verification))\b",
    re.IGNORECASE,
)
_LATER_VOLUME = re.compile(
    r"\bvol(?:ume)?\s*[-.:]?\s*(?:ii|iii|iv|v|2|3|4|5)\b", re.IGNORECASE
)
_PETITIONER_IN_PERSON = re.compile(
    r"\b(?:petitioner|party)\s*[- ]?in\s*[- ]?person\b", re.IGNORECASE
)
_CERTIFICATION_PRESENT = re.compile(
    r"\b(?:certified\s+(?:to\s+be\s+)?(?:a\s+)?true\s+copy|"
    r"true\s+copy\s+certified|copying\s+section|certifying\s+officer)\b|"
    r"\[(?:seal|stamp|endorsement):[^\]]{0,240}\bcertified\s+copy\s+of\s+(?:the\s+)?(?:order|judg(?:e)?ment)\b",
    re.IGNORECASE,
)
_CERTIFICATION_EXEMPTION = re.compile(
    r"\b(?:exemption|dispens(?:e|ed|ing))\b.{0,100}\b(?:certified|official)\s+copy\b|"
    r"\b(?:certified|official)\s+copy\b.{0,100}\b(?:exemption|dispens(?:e|ed|ing))\b",
    re.IGNORECASE | re.DOTALL,
)
_CONDONATION_APPLICATION = re.compile(
    r"\bapplication\b.{0,120}\bcondonation\b.{0,60}\bdelay\b|"
    r"\bcondonation\b.{0,80}\bdelay\b.{0,120}\bapplication\b",
    re.IGNORECASE | re.DOTALL,
)
_SURRENDER_EXEMPTION = re.compile(
    r"\b(?:application\s+for\s+)?exemption\s+from\s+surrender\b",
    re.IGNORECASE,
)
_EXEMPTION_ALLOWED = re.compile(
    r"\b(?:exemption|application)\b.{0,160}\b(?:allowed|granted|continued)\b|"
    r"\b(?:allowed|granted|continued)\b.{0,160}\bexemption\b",
    re.IGNORECASE | re.DOTALL,
)
_OFFICIAL_TRANSLATION_EXEMPTION = re.compile(
    r"\bexemption\s+from\s+official\s+(?:english\s+)?translations?\b|"
    r"\b(?:application\s+(?:seeking|for)\s+)?(?:exemption|dispensation)\b"
    r".{0,240}\bfil(?:e|ing)\b.{0,80}\bofficial\s+(?:english\s+)?translations?\b|"
    r"\bexempt\b.{0,160}\bfrom\s+filing\b.{0,80}"
    r"\bofficial\s+(?:english\s+)?translations?\b",
    re.IGNORECASE | re.DOTALL,
)
_GOVERNMENT_SERVICE_OFFICE = re.compile(
    r"\bthrough\b.{0,140}\b(?:police\s+station|secretary|chief\s+secretary|"
    r"ministry|department|collector|commissioner|government\s+office)\b",
    re.IGNORECASE | re.DOTALL,
)
_POSTAL_DESTINATION = re.compile(
    r"\b(?:pin(?:\s*code)?|pincode)\s*[:.-]?\s*\d{6}\b",
    re.IGNORECASE,
)
_VAKALATNAMA_IDENTIFICATION_ENDORSEMENT = re.compile(
    r"\baccepted\s*,?\s*(?:certified\s+and\s+satisfied|"
    r"satisfied\s+and\s+identified|identified(?:\s+and\s+executed)?)\b|"
    r"\bidentified\s+by\s+me\b|\bexecuted\s+in\s+my\s+presence\b",
    re.IGNORECASE,
)
_SIGNATURE_MARK = re.compile(
    r"\[(?:handwritten\s+)?signature(?::[^\]]+)?\]|"
    r"\bhandwritten\s+signature\b",
    re.IGNORECASE,
)
_CURRENT_SUPREME_COURT_AUTHORITY = re.compile(
    r"\b(?:Supreme\s+Court\s+Rules?|Supreme\s+Court\s+(?:checklist|circular|"
    r"practice\s+direction))\b.{0,180}\b(?:requires?|mandatory|must\s+be\s+filed)\b",
    re.IGNORECASE | re.DOTALL,
)


def _evaluation_config(defect: Defect) -> dict[str, Any]:
    value = getattr(defect, "evaluation_config", None)
    return value if isinstance(value, dict) else {}


def _evaluation_modes(defect: Defect) -> set[str]:
    return {
        str(mode).strip().lower()
        for mode in (_evaluation_config(defect).get("modes") or [])
        if str(mode).strip().lower()
        in {"standard", "comparison", "visual", "conditional"}
    }


def apply_configured_applicability_policy(
    defect: Defect,
    response: DefectResponse,
    layout: dict[int, dict[str, Any]] | None,
) -> DefectResponse:
    """Apply Hub-owned document prerequisites before proof enforcement.

    Conditional comparisons often require two optional documents.  When the
    complete manifest affirmatively shows that a configured prerequisite is
    absent, the rule is not applicable; it is not an incomplete comparison.
    The policy is data-driven and deliberately does not contain defect ids.
    """
    config = _evaluation_config(defect)
    if "conditional" not in _evaluation_modes(defect):
        return response
    conditional = config.get("conditional") or {}
    if not isinstance(conditional, dict):
        return response
    activation = conditional.get("activation") or {}
    activation_parts = [
        str(value).strip()
        for value in activation.get("document_parts") or []
        if str(value).strip()
    ]
    any_terms = [
        str(value).strip().casefold()
        for value in activation.get("any_terms") or []
        if str(value).strip()
    ]
    all_terms = [
        str(value).strip().casefold()
        for value in activation.get("all_terms") or []
        if str(value).strip()
    ]
    none_terms = [
        str(value).strip().casefold()
        for value in activation.get("none_terms") or []
        if str(value).strip()
    ]
    if activation_parts or any_terms or all_terms or none_terms:
        activation_pages = [
            {
                "chunk_kind": "page",
                "document_part": page.get("document_part"),
                "text": page_text_with_layout(page),
            }
            for page in (layout or {}).values()
            if isinstance(page, dict)
            and (
                not activation_parts
                or any(
                    chunks_cover_part(
                        [
                            {
                                "chunk_kind": "page",
                                "document_part": page.get("document_part"),
                            }
                        ],
                        part,
                    )
                    for part in activation_parts
                )
            )
        ]
        activation_text = "\n".join(
            page["text"] for page in activation_pages if page["text"]
        ).casefold()
        if not activation_text:
            outcome = _configured_result_state(
                conditional.get("on_activation_unknown"), "needs_review"
            )
            return _set_accuracy_outcome(
                response,
                status=outcome,
                summary="The filing facts required to activate this check are unavailable.",
                observed="The configured activation documents contain no readable decision text.",
                conclusion="Applicability cannot be determined from the current filing evidence.",
            )
        activated = (
            (not any_terms or any(term in activation_text for term in any_terms))
            and all(term in activation_text for term in all_terms)
            and not any(term in activation_text for term in none_terms)
        )
        if not activated:
            outcome = _configured_result_state(
                conditional.get("on_activation_false"), "not_applicable"
            )
            return _set_accuracy_outcome(
                response,
                status=outcome,
                conclusive=True,
                summary="The filing does not satisfy this check's configured activation condition.",
                observed="The complete activation scope does not establish the triggering matter type or relief.",
                conclusion="This conditional requirement does not apply.",
            )

    target_documents = [
        str(value).strip()
        for value in conditional.get("target_documents") or []
        if str(value).strip()
    ]
    target_terms = [
        str(value).strip().casefold()
        for value in conditional.get("target_any_terms") or []
        if str(value).strip()
    ]
    if target_documents:
        parts = _manifest_parts(layout)
        if parts is None:
            return response
        page_chunks: list[dict[str, Any]] = [
            {
                "chunk_kind": "page",
                "document_part": page.get("document_part"),
                "text": page_text_with_layout(page),
            }
            for page in (layout or {}).values()
            if isinstance(page, dict)
        ]
        missing_targets = [
            document
            for document in target_documents
            if not chunks_cover_part(page_chunks, document)
        ]
        target_text = "\n".join(
            page["text"]
            for page in page_chunks
            if any(chunks_cover_part([page], document) for document in target_documents)
        ).casefold()
        terms_missing = bool(target_terms) and not any(
            term in target_text for term in target_terms
        )
        if missing_targets or terms_missing:
            outcome = _configured_result_state(
                conditional.get("on_target_missing"), "needs_review"
            )
            label = ", ".join(missing_targets or target_documents)
            return _set_accuracy_outcome(
                response,
                status=outcome,
                conclusive=outcome != "needs_review",
                summary=f"The required {label} is missing from the filing.",
                observed=(
                    f"The complete manifest contains no {label}."
                    if missing_targets
                    else f"The filed {label} does not contain the configured required content."
                ),
                conclusion=f"The {label} requirement is not satisfied.",
            )
        outcome = _configured_result_state(
            conditional.get("on_target_present"), "compliant"
        )
        if outcome == "needs_review":
            # This branch says presence alone cannot decide the check. Keep
            # the source-based content evaluation, including a proven missing
            # provision; do not replace it with a generic presence review.
            return response
        if outcome == "compliant" and any(
            element.state != "present" for element in response.elements
        ):
            # Presence does not settle content, execution or completeness.
            # Keep the model's specific elements and reasoning together.
            return response
        return _set_accuracy_outcome(
            response,
            status=outcome,
            conclusive=outcome != "needs_review",
            summary="The filing contains the configured required document and content.",
            observed="The complete manifest and filing text satisfy the configured target-document condition.",
            conclusion="This document-presence requirement is satisfied.",
        )

    required = [
        str(value).strip()
        for value in conditional.get("required_documents") or []
        if str(value).strip()
    ]
    if not required:
        return response
    parts = _manifest_parts(layout)
    if parts is None:
        return response
    manifest_chunks = [{"chunk_kind": "page", "document_part": sorted(parts)}]
    missing = [
        document
        for document in required
        if not chunks_cover_part(manifest_chunks, document)
    ]
    if not missing:
        return response
    outcome = str(conditional.get("on_missing") or "needs_review").strip().lower()
    if outcome != "not_applicable":
        return response
    names = ", ".join(missing)
    return _set_accuracy_outcome(
        response,
        status="not_applicable",
        summary=(
            "The complete filing manifest does not contain the document"
            f" prerequisite{'s' if len(missing) != 1 else ''}: {names}."
        ),
        observed=(
            "The configured conditional comparison is activated only when all "
            "required documents are present."
        ),
        conclusion="This conditional requirement is not applicable.",
    )


def _decision_profile(defect: Defect) -> str:
    return str(getattr(defect, "decision_profile", None) or "").strip().lower()


def _response_claim_text(response: DefectResponse) -> str:
    return " ".join(
        str(part)
        for part in (
            response.summary,
            response.observed,
            response.conclusion,
            response.gap_detail,
            response.review_reason,
            *(f"{item.name} {item.detail}" for item in response.elements),
        )
        if part
    )


def _layout_text(
    layout: dict[int, dict[str, Any]] | None, *, part: str | None = None
) -> str:
    values: list[str] = []
    for page in (layout or {}).values():
        if not isinstance(page, dict):
            continue
        names = parts_on_page(page.get("document_part"))
        if part and not any(name.casefold() == part.casefold() for name in names):
            continue
        values.append(page_text_with_layout(page))
    return "\n".join(values)


def _manifest_parts(layout: dict[int, dict[str, Any]] | None) -> set[str] | None:
    if not layout:
        return None
    found: set[str] = set()
    for page in layout.values():
        if not isinstance(page, dict):
            return None
        names = parts_on_page(page.get("document_part"))
        if not names:
            return None
        found.update(name.casefold() for name in names)
    return found


def _grounded_refs(response: DefectResponse) -> list[EvidenceRef]:
    return [
        ref
        for ref in response.evidence
        if ref.page is not None and bool(ref.quote.strip())
    ]


def _comparison_operands(defect: Defect) -> list[dict[str, Any]]:
    comparison = _evaluation_config(defect).get("comparison") or {}
    raw = comparison.get("operands") or []
    return [item for item in raw if isinstance(item, dict)]


def _chunk_for_ref(
    ref: EvidenceRef, chunks: list[dict[str, Any]] | None
) -> dict[str, Any] | None:
    return _choose_evidence_chunk(ref, list(chunks or []))


def _ref_matches_document(
    ref: EvidenceRef,
    document: str,
    layout: dict[int, dict[str, Any]] | None,
    chunks: list[dict[str, Any]] | None,
) -> bool:
    verified = ref._verified_source
    if verified and ref.page == verified[0] and ref.chunk_id == verified[1]:
        return chunks_cover_part(
            [{"document_part": verified[2], "chunk_kind": "page"}], document
        )
    chunk = _choose_evidence_chunk(ref, list(chunks or []), layout)
    if chunk is not None and chunks_cover_part([chunk], document):
        return True
    page = (layout or {}).get(ref.page or -1)
    if not isinstance(page, dict):
        return False
    return source_quote_in_text(ref.quote, _page_text(page)) and chunks_cover_part(
        [{"document_part": page.get("document_part"), "chunk_kind": "page"}],
        document,
    )


def apply_comparison_operand_policy(
    defect: Defect,
    response: DefectResponse,
    layout: dict[int, dict[str, Any]] | None,
    chunks: list[dict[str, Any]] | None = None,
) -> DefectResponse:
    """Require each semantic operand to be grounded in its configured source."""
    if response._conclusive_profile and response.status in {
        "compliant",
        "not_applicable",
    }:
        return response
    operands = _comparison_operands(defect)
    if not operands or response.status not in {
        "defect_found",
        "compliant",
        "needs_review",
    }:
        return response
    refs_by_operand: dict[str, list[EvidenceRef]] = {}
    for ref in _grounded_refs(response):
        operand_id = str(ref.operand_id or "").strip().lower()
        if operand_id:
            refs_by_operand.setdefault(operand_id, []).append(ref)

    # Three quotations from three documents do not prove a comparison when
    # they concern different annexures. Require a per-item join before the
    # generic operand-count contract can accept an asserted mismatch.
    if any(item.get("field") == "annexure_reference" for item in operands):
        required = {
            str(item["id"]).lower(): str(item.get("source_document") or "")
            for item in operands
            if item.get("required", True)
        }
        entities: dict[str, set[str]] = {}
        unassigned = False
        for operand_id, refs in refs_by_operand.items():
            source = next(
                (
                    str(o.get("source_document") or "")
                    for o in operands
                    if str(o.get("id") or "").lower() == operand_id
                ),
                "",
            )
            for ref in refs:
                if not _ref_matches_document(ref, source, layout, chunks):
                    continue
                identity = re.sub(r"\W", "", ref.entity_id or "").upper()
                if not re.fullmatch(r"[PAR](?:[IVX]+)?\d+", identity):
                    unassigned = True
                    continue
                source_page = (layout or {}).get(ref.page, {})
                labels = annexure_references(
                    " ".join(parts_on_page(source_page.get("document_part")))
                )
                marks = annexure_references(ref.quote)
                if (
                    labels
                    and marks
                    and identity not in labels
                    and identity not in marks
                ):
                    # Both the filed source identity and its actual quoted
                    # mark concern another exhibit. Relabelling its entity_id
                    # cannot manufacture a same-item comparison.
                    unassigned = True
                    continue
                entities.setdefault(identity, set()).add(operand_id)
        paired = {
            identity
            for identity, sources in entities.items()
            if set(required).issubset(sources)
        }
        failed_items = {
            mark
            for item in response.elements
            if item.state in {"missing", "incomplete"}
            for mark in re.findall(
                r"\b(?:ANNEXURE\s+)?([PAR]\s*[-–]?\s*\d+)\b", item.name, re.IGNORECASE
            )
        }
        failed_items = {re.sub(r"\W", "", mark).upper() for mark in failed_items}
        proved_items = failed_items & paired
        indexed_items = set().union(
            *(
                annexure_references(_page_text(page))
                for page in (layout or {}).values()
                if "Index" in parts_on_page(page.get("document_part"))
            )
        )
        missing_items = indexed_items - paired
        if (
            (not proved_items and (unassigned or not paired))
            or (response.status == "defect_found" and not proved_items)
            or (response.status == "compliant" and missing_items)
        ):
            detail = (
                "The comparison did not pair the Index and filed source for the same "
                "annexure. Its marking, description and filing page range have not "
                "been verified against that item's own sources; references to different "
                "annexures do not establish a mismatch."
            )
            if missing_items:
                detail += (
                    " Items not individually compared: "
                    + ", ".join(sorted(missing_items))
                    + "."
                )
            response.comparison_result = "not_evaluated"
            response = _move_to_review(response, gap="ambiguous", detail=detail)
            response.review_reason = detail
            for item in response.elements:
                if item.state in {"missing", "incomplete"}:
                    item.state = "not_visible"
                    item.detail = detail
            return response
        if response.status == "defect_found" and proved_items:
            for item in response.elements:
                own_items = {
                    re.sub(r"\W", "", mark).upper()
                    for mark in re.findall(
                        r"\b([PAR]\s*[-–]?\s*\d+)\b", item.name, re.IGNORECASE
                    )
                }
                if item.state in {
                    "missing",
                    "incomplete",
                } and not own_items.intersection(proved_items):
                    item.state = "not_visible"
                    item.detail = "This item's source pairing was not verified; the separately paired mismatch establishes the reported defect."

    missing: list[str] = []
    wrong_source: list[str] = []
    for operand in operands:
        if not bool(operand.get("required", True)):
            continue
        operand_id = str(operand.get("id") or "").strip().lower()
        source = str(operand.get("source_document") or "").strip()
        field_name = str(operand.get("field") or operand_id).replace("_", " ")
        refs = refs_by_operand.get(operand_id) or []
        if not refs:
            missing.append(f"{field_name} from {source}")
            continue
        if not any(_ref_matches_document(ref, source, layout, chunks) for ref in refs):
            wrong_source.append(f"{field_name} from {source}")

    if not missing and not wrong_source:
        result = response.comparison_result
        comparison = _evaluation_config(defect).get("comparison") or {}
        values: list[str] = []
        for operand in operands:
            if not bool(operand.get("required", True)):
                continue
            refs = refs_by_operand.get(str(operand.get("id") or "").lower()) or []
            grounded_values = {
                ref.value
                for ref in refs
                if ref.value is not None
                and value_is_quoted(ref.value, ref.quote)
                and _ref_matches_document(
                    ref, str(operand.get("source_document") or ""), layout, chunks
                )
            }
            if len(grounded_values) != 1:
                values = []
                break
            values.append(next(iter(grounded_values)))
        deterministic = compare_values(
            values,
            str(comparison.get("normalization") or "normalized_text"),
            str(comparison.get("operator") or "equals"),
        )
        # Whole cause titles/matter identities include roles and jurisdictions;
        # raw string inequality cannot settle their semantic correspondence.
        simple_fields = all(
            str(operand.get("field") or "")
            in {
                "party_name",
                "petitioner_name",
                "respondent_name",
                "order_date",
                "impugned_order_date",
                "execution_date",
                "attestation_date",
                "page_number",
            }
            for operand in operands
        )
        if deterministic is not None and simple_fields:
            result = "passed" if deterministic else "failed"
            response.comparison_result = result
            response.observed = "; ".join(
                f"{operand['field'].replace('_', ' ')} from {operand['source_document']}: {value}"
                for operand, value in zip(
                    [item for item in operands if item.get("required", True)],
                    values,
                    strict=True,
                )
            )
            response.summary = (
                "The compared values match."
                if deterministic
                else "The compared values differ."
            )
            response.conclusion = response.summary
            response.elements = [
                ElementFinding(
                    name="Configured comparison",
                    state="present" if deterministic else "incomplete",
                    detail=response.observed,
                )
            ]
        if result in {None, "not_evaluated"}:
            detail = (
                "The configured comparison outcome was not returned after all required "
                "values were grounded."
            )
            response = _move_to_review(response, gap="ambiguous", detail=detail)
            response.review_reason = detail
            response.evidence_request = None
            return response
        outcomes = (_evaluation_config(defect).get("comparison") or {}).get(
            "outcomes"
        ) or {}
        expected = str(
            outcomes.get("on_pass" if result == "passed" else "on_fail")
            or ("compliant" if result == "passed" else "defect_found")
        ).strip()
        if expected not in {
            "defect_found",
            "compliant",
            "not_applicable",
            "needs_review",
        }:
            expected = "compliant" if result == "passed" else "defect_found"
        response.status = expected
        if deterministic is not None and simple_fields:
            response.elements[0].state = (
                "incomplete" if expected == "defect_found" else "present"
            )
        if expected != "needs_review":
            response.gap = None
            response.gap_detail = ""
            response.review_reason = ""
            response.evidence_request = None
        return response
    details: list[str] = []
    if missing:
        details.append("No grounded value was found for " + ", ".join(missing))
    if wrong_source:
        details.append(
            "The cited value did not come from the configured source for "
            + ", ".join(wrong_source)
        )
    detail = ". ".join(details) + "."
    response = _move_to_review(response, gap="ambiguous", detail=detail)
    response.review_reason = detail
    response.evidence_request = None
    return response


def _comparison_value_count(response: DefectResponse) -> int:
    refs = _grounded_refs(response)
    count = len({(ref.page, " ".join(ref.quote.casefold().split())) for ref in refs})
    value_pattern = re.compile(
        r"\b(?:\d{1,2}[./-]\d{1,2}[./-]\d{2,4}|"
        r"\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4}|"
        r"annexure\s*[-:]?\s*[A-Z]?(?:P\s*)?[-/]?\d+|"
        r"(?:SLP|C\.A\.|W\.P\.|CRL\.?\s*A\.?)\s*(?:no\.?\s*)?\d+[A-Za-z./-]*)\b",
        re.IGNORECASE,
    )
    for ref in refs:
        count = max(count, len(set(value_pattern.findall(ref.quote))))
    return count


def _grounded_sources(
    response: DefectResponse,
    layout: dict[int, dict[str, Any]] | None,
    chunks: list[dict[str, Any]] | None = None,
) -> set[str]:
    """Return stable document identities for grounded comparison evidence.

    Split PDFs restart their local page numbering at one, so a local page is
    not a document identity.  Prefer the excerpt's stored subtype (for example
    ``annexure_p3``), then its canonical document part, and use the layout/page
    fallback only for legacy chunks that do not carry document metadata.
    """
    sources: set[str] = set()
    by_excerpt = {
        _excerpt_label(chunk).casefold(): chunk
        for chunk in chunks or []
        if str(chunk.get("excerpt_id") or "").strip()
    }
    for ref in _grounded_refs(response):
        excerpt_id = (
            re.sub(r"[\[\]]", "", str(ref.chunk_id or ""))
            .split("|")[0]
            .strip()
            .casefold()
        )
        chunk = by_excerpt.get(excerpt_id)
        if isinstance(chunk, dict):
            subtype_ids = [
                str(value).strip().casefold()
                for value in chunk.get("document_subtype_ids") or []
                if str(value).strip()
            ]
            subtype = str(chunk.get("document_subtype_id") or "").strip().casefold()
            if subtype and subtype not in subtype_ids:
                subtype_ids.insert(0, subtype)
            if subtype_ids:
                sources.update(f"subtype:{value}" for value in subtype_ids)
                continue

            part_ids = [
                str(value).strip().casefold()
                for value in chunk.get("document_part_ids") or []
                if str(value).strip()
            ]
            part_id = str(chunk.get("document_part_id") or "").strip().casefold()
            if part_id and part_id not in part_ids:
                part_ids.insert(0, part_id)
            if part_ids:
                sources.update(f"part-id:{value}" for value in part_ids)
                continue

            chunk_parts = parts_on_page(chunk.get("document_part"))
            if chunk_parts:
                sources.update(f"part:{part.casefold()}" for part in chunk_parts)
                continue

        page = (layout or {}).get(ref.page or -1)
        parts = (
            parts_on_page(page.get("document_part")) if isinstance(page, dict) else []
        )
        if parts:
            sources.update(f"part:{part.casefold()}" for part in parts)
        else:
            sources.add(f"page:{ref.page}")
    return sources


def _unsupported_finding_review(
    response: DefectResponse,
    detail: str,
    *,
    gap: GapKind = "ambiguous",
) -> DefectResponse:
    """Withhold an unsafe defect while keeping the completed check visible."""
    response = _move_to_review(response, gap=gap, detail=detail)
    response.review_reason = detail
    response.evidence_request = None
    # Preserve the facts actually observed in the filing. The policy blocker
    # belongs in review_reason/gap_detail; overwriting observed produced vague,
    # self-contradictory public reasoning.
    return response


def _set_accuracy_outcome(
    response: DefectResponse,
    *,
    status: Literal["defect_found", "compliant", "not_applicable", "needs_review"],
    summary: str,
    observed: str,
    conclusion: str,
    conclusive: bool = False,
) -> DefectResponse:
    if status == "needs_review":
        response = _move_to_review(response, gap="ambiguous", detail=conclusion)
        response.summary = summary
        response.observed = observed
        response.conclusion = conclusion
        return response
    response.status = status
    response.confidence = max(response.confidence, 0.95)
    response.gap = None
    response.gap_detail = ""
    response.review_reason = ""
    response.evidence_request = None
    response.summary = summary
    response.observed = observed
    response.conclusion = conclusion
    if conclusive:
        response._conclusive_profile = True
        # The evidenced alternative resolves this row as a whole. Retaining
        # the model's failed/unresolved branch would contradict that decision.
        response.elements = [
            ElementFinding(
                name=summary,
                state="incomplete" if status == "defect_found" else "present",
                detail=observed,
            )
        ]
    return response


def _translation_scope_covers(
    text: str, layout: dict[int, dict[str, Any]] | None
) -> bool:
    text = html.unescape(re.sub(r"<[^>]+>|[#*_]", " ", text))
    prayer = re.split(r"\bPRAYER\b", text, maxsplit=1, flags=re.IGNORECASE)
    scope = prayer[-1]
    if re.search(r"\b(?:do not|not to|refuse|reject|dismiss)\b", scope, re.IGNORECASE):
        return False
    covered = {
        re.sub(r"\W", "", value).upper()
        for value in re.findall(
            r"\b(?:[PA]\s*[-/]?\s*\d+|R\s*[-/]?\s*[IVX]+\s*/\s*\d+)\b",
            scope,
            re.IGNORECASE,
        )
    }
    filed = {
        mark
        for page in (layout or {}).values()
        for label in parts_on_page(page.get("document_part"))
        if label.startswith("Annexure")
        for mark in annexure_references(label)
    }
    return not covered or filed.issubset(covered)


def _application_proof(
    layout: dict[int, dict[str, Any]] | None, pattern: re.Pattern[str]
) -> list[EvidenceRef]:
    """An index entry or petition recital cannot prove an application is filed."""
    for number, page in (layout or {}).items():
        if not isinstance(page, dict):
            continue
        names = parts_on_page(page.get("document_part"))
        if not any(
            re.search(r"\bapplication\b", name, re.IGNORECASE) for name in names
        ):
            continue
        text = _layout_text({number: page})
        # Parsed headings may be '# <u>APPLICATION ...</u>' or bold HTML.
        # Normalize presentation for heading detection only; the proof quote
        # below remains an exact passage from the original source.
        paragraphs = re.split(r"\n\s*\n", text)
        for index, paragraph in enumerate(paragraphs):
            heading = html.unescape(re.sub(r"<[^>]+>|[#*_]", " ", paragraph))
            if not re.match(
                r"^[ \t#*>_]*(?:AN?\s+)?APPLICATION\b", heading, re.IGNORECASE
            ):
                continue
            # Parsers can split a wrapped all-capitals title into separate
            # heading paragraphs. Join only an adjacent title continuation,
            # never an application body or a different source page.
            if not pattern.search(heading) and index + 1 < len(paragraphs):
                continuation = html.unescape(
                    re.sub(r"<[^>]+>|[#*_]", " ", paragraphs[index + 1])
                ).strip()
                if continuation.isupper() and len(continuation) <= 200:
                    heading += " " + continuation
                    paragraph += "\n\n" + paragraphs[index + 1]
            if pattern.search(heading):
                if pattern is _OFFICIAL_TRANSLATION_EXEMPTION:
                    scope = {
                        n: p
                        for n, p in (layout or {}).items()
                        if (
                            p.get("slot_id") == page.get("slot_id")
                            if page.get("slot_id")
                            else parts_on_page(p.get("document_part")) == names
                        )
                    }
                    if not _translation_scope_covers(_layout_text(scope), layout):
                        continue
                return [EvidenceRef(page=number, quote=paragraph)]
    # A scrambled title must not hide an explicit exemption prayer. Recover
    # only within the same application and preserve each source quotation.
    groups: dict[Any, list[tuple[int, dict[str, Any]]]] = {}
    for number, page in sorted((layout or {}).items()):
        labels = parts_on_page(page.get("document_part"))
        if any(re.fullmatch(r"Application(?:\s+\d+)?", name) for name in labels):
            groups.setdefault(page.get("slot_id") or tuple(labels), []).append(
                (number, page)
            )
    for pages in groups.values():
        proof, previous = [], None
        for number, page in pages:
            raw = _layout_text({number: page})
            if not proof:
                heading = re.search(r"(?im)^(?:[\s#*_]|<[^>]+>)*PRAYER\b", raw)
                if not heading:
                    continue
                raw = raw[heading.start() :]
            elif previous is None or page.get("local_page") != previous + 1:
                break
            end = re.search(r"\bFILED\s+BY\b", raw, re.IGNORECASE)
            proof.append(
                EvidenceRef(
                    page=number,
                    quote=raw[: end.start()].strip() if end else raw.strip(),
                )
            )
            previous = page.get("local_page")
            if end:
                break
        prayer = "\n".join(ref.quote for ref in proof)
        clean = html.unescape(re.sub(r"<[^>]+>|[#*_]", " ", prayer))
        if (
            not pattern.search(clean)
            or not re.search(
                r"\b(?:exempt|grant|allow|dispense)\b", clean, re.IGNORECASE
            )
            or re.search(
                r"\b(?:do not|not to|refuse|reject|dismiss)\b", clean, re.IGNORECASE
            )
        ):
            continue
        if pattern is _OFFICIAL_TRANSLATION_EXEMPTION:
            if not _translation_scope_covers(clean, layout):
                continue
        return proof
    return []


def apply_conclusive_decision_profile_policy(
    defect: Defect,
    response: DefectResponse,
    layout: dict[int, dict[str, Any]] | None,
    *,
    scope_complete: bool,
    filing_type: str | None = None,
) -> DefectResponse:
    """Resolve affirmative alternatives and N/A branches before guardrails.

    These profiles are selected by Hub data, not defect ids.  They represent
    filing facts that are conclusive regardless of whether the model initially
    called the row compliant, defective or reviewable.  Running them before the
    comparison and visual proof guards prevents a valid alternative document
    from being hidden behind an unrelated evidence-gap message.
    """
    requirement = check_requirement(defect).casefold()
    if (
        scope_complete
        and normalize_filing_type(filing_type) == "miscellaneous_application"
        and re.fullmatch(
            r"each annexure referred to in the main petition must be a true copy of the document it reproduces\.?",
            " ".join(requirement.split()),
        )
    ):
        parts = _manifest_parts(layout)
        if (
            parts is not None
            and "main petition" not in parts
            and any(re.fullmatch(r"application(?:\s+\d+)?", part) for part in parts)
        ):
            return _set_accuracy_outcome(
                response,
                status="not_applicable",
                conclusive=True,
                summary="The current filing is a standalone miscellaneous application, with no Main Petition annexures governed by this check.",
                observed="The complete current packet contains applications and their supporting documents, but no new Main Petition.",
                conclusion="This Main-Petition-specific requirement does not transfer to the standalone application; its separate supporting-copy requirements remain applicable.",
            )
    if (
        _decision_profile(defect) == "memo_side_representation"
        and scope_complete
        and " ".join(requirement.split()).rstrip(".")
        == "the memo of appearance must specify whether the advocate is appearing for the petitioner(s), appellant(s), respondent(s), or intervenor(s)"
    ):
        memo_proof = memo_representation_proof(layout)
        if memo_proof:
            response.evidence = [EvidenceRef(page=n, quote=q) for n, q in memo_proof]
            return _set_accuracy_outcome(
                response,
                status="compliant",
                conclusive=True,
                summary="The combined Memo and Vakalatnama identifies the side represented by the Advocate.",
                observed="The current instrument contains an explicit, unambiguous counsel designation; its printed alternatives are not additional selected sides.",
                conclusion="The represented-side requirement is satisfied by the completed designation on the current instrument.",
            )
    if re.fullmatch(
        r"the aor['’]s certificate below the main prayer must state the advocate-on-record['’]s code number,? and that code must be the same as the aor code on the vakalatnama\.?",
        " ".join(requirement.split()),
    ):
        code_proof = aor_code_comparison_proof(layout)
        if code_proof:
            matched = code_proof[0]
            response.evidence = [EvidenceRef(page=n, quote=q) for n, q in code_proof[1]]
            return _set_accuracy_outcome(
                response,
                status="compliant" if matched else "defect_found",
                conclusive=True,
                summary="The certificate and Vakalatnama state the same Advocate-on-Record code."
                if matched
                else "The certificate and Vakalatnama state different Advocate-on-Record codes.",
                observed="Explicit code fields on both current instruments identify one code on each source.",
                conclusion="The code-presence and matching-code requirement is satisfied."
                if matched
                else "The explicit code values do not satisfy the matching-code requirement.",
            )
    if (
        normalize_filing_type(filing_type) in {"slp_civil", "slp_criminal"}
        and all(term in requirement for term in ("dismissed", "default"))
        and re.search(r"\brestor\w*\b", requirement)
    ):
        fresh_relief = special_leave_prayer_proof(layout)
        if fresh_relief:
            response.evidence = [EvidenceRef(page=n, quote=q) for n, q in fresh_relief]
            return _set_accuracy_outcome(
                response,
                status="not_applicable",
                conclusive=True,
                summary="The current petition seeks special leave, not restoration of a Supreme Court proceeding dismissed for default.",
                observed="The current Main Prayer seeks special leave; any identified restoration relief concerns the lower court, not a Supreme Court default dismissal.",
                conclusion="A restoration recital in an earlier proceeding does not activate this current-filing restoration clock.",
            )
    if re.fullmatch(
        r"where a party in the court below has died,? an application for bringing the (?:lrs|legal representatives) on record or application for substitution must be filed\.?",
        " ".join(requirement.split()),
    ):
        lr_proof = legal_representative_application_proof(layout)
        if lr_proof:
            response.evidence = [EvidenceRef(page=n, quote=q) for n, q in lr_proof]
            return _set_accuracy_outcome(
                response,
                status="compliant",
                conclusive=True,
                summary="An application seeking to bring the legal representatives on record is filed.",
                observed="The actual application and its continued prayer expressly seek to bring the legal heirs on record.",
                conclusion="The required LR/substitution application's filing-presence requirement is satisfied.",
            )
    if (
        normalize_filing_type(filing_type) == "miscellaneous_application"
        and "petitioner-in-person" in requirement
        and "permission" in requirement
        and layout
        and not any(
            "Main Petition" in parts_on_page(p.get("document_part"))
            for p in layout.values()
        )
    ):
        applications = {
            n: p
            for n, p in layout.items()
            if any(
                re.fullmatch(r"Application(?:\s+\d+)?", label)
                for label in parts_on_page(p.get("document_part"))
            )
        }
        counsel = current_advocate_proof(applications)
        if counsel and not re.search(
            r"\b(?:petitioner|party)[ -]+in[ -]+person\b",
            _layout_text(applications),
            re.IGNORECASE,
        ):
            number, quote = counsel
            response.evidence = [EvidenceRef(page=number, quote=quote)]
            return _set_accuracy_outcome(
                response,
                status="not_applicable",
                conclusive=True,
                summary="The current miscellaneous application is filed through counsel.",
                observed="The application's Filed By closing identifies an advocate for the represented party.",
                conclusion="Permission to appear and argue in person is not required for this counsel-filed application.",
            )
    declaration = no_prior_petition_proof(defect, layout)
    if declaration:
        page, quote = declaration
        response.evidence = [EvidenceRef(page=page, quote=quote)]
        return _set_accuracy_outcome(
            response,
            status="compliant",
            conclusive=True,
            summary="The petition contains the required no-prior-petition declaration.",
            observed="The Rule 3(2) declaration states that the petitioner has not filed any petition in this Court against the impugned decision.",
            conclusion="The declaration covers the required no-other-petition statement.",
        )
    requirement = check_requirement(defect).casefold()
    if (
        "declaration" in requirement
        and "annexure" in requirement
        and "record" in requirement
    ):
        record_proof = record_declaration_proof(layout)
        if record_proof:
            response.evidence = [
                EvidenceRef(page=page, quote=quote) for page, quote in record_proof
            ]
            return _set_accuracy_outcome(
                response,
                status="compliant",
                conclusive=True,
                summary="The petition declares that its annexures are true copies of the record below.",
                observed="The complete Rule 5 declaration, including its continuation, supplies the required assurance.",
                conclusion="The record-below declaration requirement is satisfied.",
            )
    profile = _decision_profile(defect)
    if not profile or not layout:
        return response
    parts = _manifest_parts(layout)
    application_patterns = {
        "condonation_application": _CONDONATION_APPLICATION,
        "official_translation_exemption": _OFFICIAL_TRANSLATION_EXEMPTION,
        "certified_copy_endorsement": _CERTIFICATION_EXEMPTION,
    }
    application_proof = (
        _application_proof(layout, application_patterns[profile])
        if profile in application_patterns
        else []
    )

    if profile == "condonation_application" and application_proof:
        response.evidence = application_proof
        return _set_accuracy_outcome(
            response,
            status="compliant",
            summary="An application for condonation of delay is attached.",
            observed="An application for condonation of delay is attached to the filing.",
            conclusion="The no-condonation predicate required for this defect is false.",
            conclusive=True,
        )

    if profile == "official_translation_exemption" and application_proof:
        response.evidence = application_proof
        return _set_accuracy_outcome(
            response,
            status="compliant",
            summary="An application seeking exemption from official translation is attached.",
            observed="An application seeking exemption from filing official translations is attached.",
            conclusion="The attached exemption application satisfies this check's alternative requirement.",
            conclusive=True,
        )

    representation = current_petitioner_in_person_proof(layout)
    if (
        profile in {"petitioner_in_person_representation", "petitioner_in_person_memo"}
        and representation
    ):
        page, quote = representation
        response.evidence = [EvidenceRef(page=page, quote=quote)]
        return _set_accuracy_outcome(
            response,
            status="not_applicable",
            summary="The filing is expressly made by a petitioner in person.",
            observed="No appointed advocate activates this representation requirement.",
            conclusion="The counsel-specific requirement does not apply.",
            conclusive=True,
        )

    if profile == "certified_copy_endorsement":
        impugned = _layout_text(layout, part="Impugned Order")
        if _CERTIFICATION_PRESENT.search(impugned):
            return _set_accuracy_outcome(
                response,
                status="compliant",
                summary="The impugned order contains a certified-copy endorsement.",
                observed="The complete order includes a certification marker.",
                conclusion="The certified-copy requirement is satisfied.",
                conclusive=True,
            )
        if application_proof:
            response.evidence = application_proof
            return _set_accuracy_outcome(
                response,
                status="compliant",
                summary="The filing contains an application seeking certified-copy exemption.",
                observed="The alternative exemption route is present in the filing.",
                conclusion="The missing certified copy is covered by the configured alternative route.",
                conclusive=True,
            )

    if (
        profile == "volume_cover_requirement"
        and scope_complete
        and parts is not None
        and not volume_refs(layout)
    ):
        return _set_accuracy_outcome(
            response,
            status="not_applicable",
            summary="The complete filing contains no second or later volume.",
            observed="No later-volume marker activates the volume-specific requirement.",
            conclusion="The multiple-volume requirement does not apply.",
            conclusive=True,
        )

    return response


def apply_manifest_annexure_inventory_policy(
    defect: Defect,
    response: DefectResponse,
    layout: dict[int, dict[str, Any]] | None,
    *,
    manifest_complete: bool,
) -> DefectResponse:
    """Complete ownership inventory can prove absence without an AI page scan."""
    wording = f"{defect.defect} {check_requirement(defect)}"
    if not manifest_complete or not (
        re.search(r"\bannexures?\b", wording, re.IGNORECASE)
        and re.search(r"\b(?:index|list\s+of\s+dates)\b", wording, re.IGNORECASE)
    ):
        return response
    inventory = annexure_inventory_delta(layout)
    missing = inventory["missing"] if inventory else []
    if not missing:
        return response
    chronology = bool(re.search(r"\bchronological(?:ly)?\b", wording, re.IGNORECASE))
    if chronology and len(inventory["filed"]) > 1:
        # Other filed documents can still be in the wrong order.
        return response
    response.evidence = [
        EvidenceRef(page=number, quote=quote)
        for mark in missing
        for number, quote in inventory["expected"][mark]
    ]
    label = ", ".join(
        f"Annexure {display_annexure_reference(value)}" for value in missing
    )
    return _set_accuracy_outcome(
        response,
        status="not_applicable" if chronology else "defect_found",
        conclusive=True,
        summary=f"Chronology cannot be assessed because {label} is not filed."
        if chronology
        else f"The Index-referenced {label} is absent from the filed annexures.",
        observed=f"The complete routed annexure inventory contains no filed {label}.",
        conclusion="The missing-document check owns the absence; there is no independent attachment-order comparison."
        if chronology
        else "The indexed attachment is absent from the complete filed-document inventory.",
    )


def apply_accuracy_policy(
    defect: Defect,
    response: DefectResponse,
    layout: dict[int, dict[str, Any]] | None,
    chunks: list[dict[str, Any]] | None = None,
    *,
    scope_complete: bool,
    visual_required: bool,
    visual_complete: bool,
    visual_gap_detail: str = "",
) -> DefectResponse:
    """Enforce Hub-owned proof contracts without hard-coded defect-id lists.

    Strong, grounded findings stay defects. Unsupported model conclusions remain
    visible as ``needs_review`` with an evidence-specific reason.
    """
    config = _evaluation_config(defect)
    modes = _evaluation_modes(defect)
    profile = _decision_profile(defect)
    requirement = check_requirement(defect).casefold()
    if profile == "high_court_award_particulars" and response.status == "defect_found":
        order = _layout_text(layout, part="Impugned Order")
        award_decision = re.search(
            r"\b(?:we\s+(?:award|enhance|reduce)|compensation\s+(?:is|stands)\s+(?:enhanced|reduced|awarded)|award\s+(?:is|stands)\s+modified)\b",
            order,
            re.IGNORECASE,
        )
        if not award_decision:
            return _move_to_review(
                response,
                gap="ambiguous",
                detail="The operative High Court award branch has not been established. A recital of the Tribunal award or an appeal-admission/stay order does not prove a fresh High Court compensation award.",
            )
    if profile == "appeal_relief_particulars" and response.status == "defect_found":
        petition = _layout_text(layout, part="Main Petition")
        prayer_match = re.search(r"\bMAIN\s+PRAYER\b", petition, re.IGNORECASE)
        prayer = petition[prayer_match.end() :] if prayer_match else ""
        prayer = re.split(
            r"\b(?:PRAYER\s+FOR\s+INTERIM|DRAWN\s+BY|FILED\s+BY)\b",
            prayer,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        failed = [
            item
            for item in response.elements
            if item.state in {"missing", "incomplete"}
        ]
        branches = {
            "compensation": r"enhanc|reduc|compensation",
            "insurer": r"insur|exonerat",
            "interest": r"interest",
        }
        unactivated = []
        for item in failed:
            text = f"{item.name} {item.detail}".casefold()
            matched = [
                pattern for pattern in branches.values() if re.search(pattern, text)
            ]
            unactivated.append(
                bool(matched)
                and not any(
                    re.search(pattern, prayer, re.IGNORECASE) for pattern in matched
                )
            )
        if not prayer or (unactivated and all(unactivated)):
            return _move_to_review(
                response,
                gap="ambiguous",
                detail="The catalogue's alternative relief fields must be matched to the relief actually requested. Missing enhancement, insurer-exoneration or interest prayers cannot be treated as cumulative failures without resolving their applicability.",
            )
    if profile == "coaccused_disclosure" and response.status == "not_applicable":
        if re.search(
            r"\b(?:co[- ]accused|other\s+accused(?:\s+persons)?)\b",
            _layout_text(layout),
            re.IGNORECASE,
        ):
            return _move_to_review(
                response,
                gap="conflict",
                detail="The filed record refers to other accused. Applicability cannot be excluded from the petition party table alone; the co-accused disclosure must be checked against the affidavit and case record.",
            )
    bail_history_rule = profile == "current_bail_application_history" or all(
        term in requirement
        for term in (
            "application under section",
            "bail",
            "must disclose",
            "date of disposal",
        )
    )
    if bail_history_rule and scope_complete:
        exemption_proof = exemption_only_application_proof(layout)
        if exemption_proof:
            response.evidence = [
                EvidenceRef(page=n, quote=q) for n, q in exemption_proof
            ]
            return _set_accuracy_outcome(
                response,
                status="not_applicable",
                conclusive=True,
                summary="The filed applications seek exemption, not bail under the specified provisions.",
                observed="Every current application's own heading identifies exemption relief; references to earlier bail proceedings do not activate this application-history requirement.",
                conclusion="The current bail-application history requirement is not activated.",
            )
    if scope_complete:
        response = apply_manifest_annexure_inventory_policy(
            defect, response, layout, manifest_complete=True
        )
        if response._conclusive_profile:
            return response
    if profile == "authoritative_filing_date" and response.status == "defect_found":
        authoritative_date_proof = any(
            re.search(
                r"\b(?:date\s+of\s+(?:filing|refiling)|filed\s+on|re-?filed\s+on|registry\s+filing\s+date)\b",
                ref.quote,
                re.IGNORECASE,
            )
            for ref in response.evidence
        )
        if not authoritative_date_proof:
            return _unsupported_finding_review(
                response,
                "The authoritative Registry filing or refiling date is not available; the AI scrutiny date is not a filing-date substitute.",
            )
    if profile == "notarial_authority":
        affidavit = _layout_text(layout, part="Affidavit")
        has_notarial_proof = bool(
            re.search(
                r"(?:\[seal:[^\]]*(?:notar|oath)|(?:notar(?:y|ial)|oath\s+commissioner)[^\n]{0,160}\[seal:)",
                affidavit,
                re.IGNORECASE,
            )
        )
        if has_notarial_proof:
            return _set_accuracy_outcome(
                response,
                status="compliant",
                conclusive=True,
                summary="The affidavit contains visual proof of swearing before a notarial authority.",
                observed="The affidavit page contains a notary/oath-authority seal identified from the rendered page.",
                conclusion="The appropriate-authority requirement is satisfied.",
            )
    if profile == "certified_copy_endorsement":
        impugned = _layout_text(layout, part="Impugned Order")
        has_certification = bool(_CERTIFICATION_PRESENT.search(impugned))
        has_exemption = bool(_application_proof(layout, _CERTIFICATION_EXEMPTION))
        if has_certification or has_exemption:
            return apply_conclusive_decision_profile_policy(
                defect, response, layout, scope_complete=scope_complete
            )
        # No regex match is not proof of absence. Preserve the evaluated
        # response: a different endorsement/heading or unreadable seal must
        # not manufacture a conclusive negative and bypass publication guards.
    if response.status != "defect_found":
        return response
    if bool(config.get("require_complete_scope")) and not scope_complete:
        return _unsupported_finding_review(
            response,
            "The complete configured evidence scope was not inspected.",
            gap="part_not_in_excerpts",
        )
    if (
        "visual" in modes
        and bool((config.get("visual") or {}).get("require_rendered_pages", True))
        and visual_required
        and not visual_complete
    ):
        return _unsupported_finding_review(
            response,
            visual_gap_detail
            or "The required rendered-page evidence was not completely inspected.",
            gap="unreadable",
        )
    if "comparison" in modes:
        comparison = config.get("comparison") or {}
        minimum = max(2, int(comparison.get("minimum_grounded_values", 2)))
        if _comparison_value_count(response) < minimum:
            return _unsupported_finding_review(
                response,
                f"The mismatch is not supported by {minimum} grounded comparison values.",
            )
        if (
            bool(comparison.get("require_distinct_sources", True))
            and len(_grounded_sources(response, layout, chunks)) < 2
        ):
            return _unsupported_finding_review(
                response,
                "The mismatch is not supported by two distinct filing sources.",
            )

    quotes = _grounded_refs(response)
    quote_text = "\n".join(ref.quote for ref in quotes)
    corpus = _layout_text(layout)

    if profile in {"petitioner_in_person_memo", "petitioner_in_person_representation"}:
        # Use the same current-execution proof as the pre-absence path; a
        # historical PIP reference elsewhere in the paper book is insufficient.
        if current_petitioner_in_person_proof(layout):
            return apply_conclusive_decision_profile_policy(
                defect, response, layout, scope_complete=scope_complete
            )

    if profile == "condonation_application" and _application_proof(
        layout, _CONDONATION_APPLICATION
    ):
        return _set_accuracy_outcome(
            response,
            status="compliant",
            summary="An application for condonation of delay is attached.",
            observed="The complete filing contains the configured alternative document.",
            conclusion="The no-condonation predicate required for this defect is false.",
        )

    if profile == "surrender_exemption" and _SURRENDER_EXEMPTION.search(corpus):
        if _EXEMPTION_ALLOWED.search(corpus):
            return _set_accuracy_outcome(
                response,
                status="compliant",
                summary="The filing contains an operative exemption from surrender.",
                observed="The exemption is recorded as allowed, granted or continued.",
                conclusion="Proof of surrender is not required while the exemption operates.",
            )
        return _unsupported_finding_review(
            response,
            "An exemption-from-surrender application is present but its disposition must be reconciled.",
        )

    if profile == "official_translation_exemption" and _application_proof(
        layout, _OFFICIAL_TRANSLATION_EXEMPTION
    ):
        return _set_accuracy_outcome(
            response,
            status="compliant",
            summary="An application seeking exemption from official translation is attached.",
            observed="The filing uses the configured alternative to an official translation.",
            conclusion="The official-translation requirement is satisfied by the exemption route.",
        )

    if (
        profile == "government_service_address"
        and quotes
        and all(
            _GOVERNMENT_SERVICE_OFFICE.search(ref.quote)
            and _POSTAL_DESTINATION.search(ref.quote)
            for ref in quotes
        )
    ):
        return _set_accuracy_outcome(
            response,
            status="compliant",
            summary="The government party identifies its service office and postal address.",
            observed="The cited entry contains a named office, location and six-digit PIN code.",
            conclusion="No additional unstated street or building field is required by this check.",
        )

    if profile == "memo_side_representation" and scope_complete:
        memo_proof = memo_representation_proof(layout)
        unrelated_failures = [
            item
            for item in response.elements
            if item.state in {"missing", "incomplete", "not_visible"}
            and not re.search(r"\bside\b|represent|appearan", item.name, re.IGNORECASE)
        ]
        if memo_proof and not unrelated_failures:
            response.evidence = [EvidenceRef(page=n, quote=q) for n, q in memo_proof]
            return _set_accuracy_outcome(
                response,
                status="compliant",
                summary="The Memo identifies the side represented by the Advocate.",
                observed=(
                    "The complete combined Memo and Vakalatnama contains an "
                    "Advocate designation naming the represented side."
                ),
                conclusion=(
                    "A generic printed list elsewhere on the Memo does not create "
                    "a defect when the closing designation identifies the side."
                ),
            )

    if profile == "vakalatnama_execution":
        failures = [
            f"{item.name} {item.detail}".casefold()
            for item in response.elements
            if item.state in {"missing", "incomplete"}
        ]
        endorsement_text = f"{quote_text}\n{corpus}"
        identification_only = bool(failures) and all(
            any(term in failure for term in ("identif", "endorsement"))
            for failure in failures
        )
        if (
            identification_only
            and _VAKALATNAMA_IDENTIFICATION_ENDORSEMENT.search(endorsement_text)
            and _SIGNATURE_MARK.search(endorsement_text)
        ):
            return _set_accuracy_outcome(
                response,
                status="compliant",
                summary="The signed Vakalatnama contains an accepted identification endorsement.",
                observed="The Advocate signed the approved equivalent endorsement wording.",
                conclusion="The claimed missing identification is contradicted by the filing.",
            )

    if profile == "authority_gated_document_requirement" and not (
        _CURRENT_SUPREME_COURT_AUTHORITY.search(quote_text)
    ):
        return _unsupported_finding_review(
            response,
            "No grounded current Supreme Court authority establishes the proposed document requirement.",
            gap="legal_rule_unverified",
        )

    if profile == "office_report_delay":
        failure_details = [
            f"{item.name} {item.detail}".casefold()
            for item in response.elements
            if item.state in {"missing", "incomplete"}
        ]
        delay_only = bool(failure_details) and all(
            "delay" in item for item in failure_details
        )
        printed_alternatives = has_printed_limitation_alternatives(quote_text)
        if printed_alternatives and re.search(
            r"contradict|conflict", _response_claim_text(response), re.IGNORECASE
        ):
            return _unsupported_finding_review(
                response,
                "The Office Report prints alternative within-time and delayed-filing clauses. Verify which branch was selected or completed; the printed alternatives alone do not prove conflicting answers.",
            )
        no_delay = re.search(
            r"\b(?:within\s+(?:the\s+prescribed\s+)?(?:time|limitation)|"
            r"no\s+delay|delay\s*[:\-]?\s*(?:nil|none|zero|n\s*/?\s*a))\b",
            quote_text,
            re.IGNORECASE,
        ) and not re.search(
            r"\bnot\s+within\b|\bbarred\s+by\s+time\b", quote_text, re.IGNORECASE
        )
        if delay_only and no_delay:
            return _set_accuracy_outcome(
                response,
                status="compliant",
                summary="The Office Report affirmatively records no applicable delay.",
                observed="The applicable within-time branch is complete.",
                conclusion="An inapplicable alternative delay field is not an omission.",
            )

    if profile == "affidavit_particulars":
        failures = [
            f"{item.name} {item.detail}".casefold()
            for item in response.elements
            if item.state in {"missing", "incomplete"}
        ]
        if (
            failures
            and all("occupation" in item for item in failures)
            and re.search(
                r"\boccupation\b\s*[:\-]?\s*(?:nil|none|n\s*/?\s*a|not\s+applicable)\b",
                quote_text,
                re.IGNORECASE,
            )
        ):
            return _set_accuracy_outcome(
                response,
                status="compliant",
                summary="The Affidavit completes the occupation field as not applicable.",
                observed="The cited field expressly records nil or not applicable.",
                conclusion="The optional occupation particular is not missing.",
            )

    if profile == "volume_cover_requirement":
        later_volumes = volume_refs(layout)
        if scope_complete and not later_volumes:
            return _set_accuracy_outcome(
                response,
                status="not_applicable",
                summary="The complete filing contains no second or later volume.",
                observed="No later-volume marker activates the separate-cover requirement.",
                conclusion="The later-volume cover requirement does not apply.",
            )
        if (
            not any(_LATER_VOLUME.search(ref.quote) for ref in quotes)
            and not later_volumes
        ):
            return _unsupported_finding_review(
                response, "No grounded passage establishes a second or later volume."
            )

    if profile == "paper_book_sequence":
        terms = re.findall(
            r"\b(?:index|office\s+report|synopsis|list\s+of\s+dates|"
            r"impugned\s+(?:judgment|order)|affidavit|appendix|annexure|application)\b",
            quote_text,
            re.IGNORECASE,
        )
        if not scope_complete or len({term.casefold() for term in terms}) < 2:
            return _unsupported_finding_review(
                response,
                "The proposed sequence defect lacks complete Index evidence for two ordered documents.",
            )

    if profile == "certified_copy_endorsement":
        impugned = _layout_text(layout, part="Impugned Order")
        if _CERTIFICATION_PRESENT.search(impugned):
            return _set_accuracy_outcome(
                response,
                status="compliant",
                summary="The impugned order contains a certified-copy endorsement.",
                observed="The complete order includes a certification marker.",
                conclusion="The certified-copy requirement is satisfied.",
            )
        if _application_proof(layout, _CERTIFICATION_EXEMPTION):
            return _set_accuracy_outcome(
                response,
                status="compliant",
                summary="The filing contains an application seeking certified-copy exemption.",
                observed="The alternative exemption route is present in the filing.",
                conclusion="The missing certified copy is covered by the configured alternative route.",
            )
        if not scope_complete:
            return _unsupported_finding_review(
                response,
                "The complete certification and exemption scope was not inspected.",
                gap="part_not_in_excerpts",
            )

    claim = _response_claim_text(response)
    established_failure = any(
        item.state in {"missing", "incomplete"}
        and not _ADMITTED_UNCERTAINTY.search(item.detail)
        and any(ref.page is not None and ref.quote.strip() for ref in response.evidence)
        for item in response.elements
    )
    if _ADMITTED_UNCERTAINTY.search(claim) and not established_failure:
        return _unsupported_finding_review(
            response,
            "The proposed finding states that its decisive fact could not be established.",
        )

    return response


def _move_to_review(
    response: DefectResponse,
    *,
    gap: GapKind,
    detail: str = "",
) -> DefectResponse:
    """Downgrade an unsafe conclusion. The published sentence is composed later."""
    response.status = "needs_review"
    review_confidence = max(0.0, review_confidence_threshold() - 0.01)
    response.confidence = min(response.confidence, review_confidence)
    response.summary = (
        "Needs review because the available evidence does not safely prove this defect."
    )
    response.gap = gap
    if detail:
        response.gap_detail = detail
    return response


_ADDRESS_TOPIC = re.compile(r"\baddresses?\b", re.IGNORECASE)
_ADDRESS_SHOWN = re.compile(
    r"\b(?:r\s*/\s*o|resident\s+of|residing\s+at|gut\s+no|plot\s+no|"
    r"house\s+no|street|locality|district|taluka|tehsil)\b",
    re.IGNORECASE,
)
_PARTY_NAME = re.compile(
    r"\b(?:col\.|mr\.|mrs\.|ms\.|shri|smt)\b|\b\d{1,2}\s*[.)]",
    re.IGNORECASE,
)
_OMITTED_PHRASE = re.compile(
    r"\b(?:omits?|missing|lacks?|does not contain|does not give|does not show|"
    r"without)\s+(?:the\s+|a\s+|an\s+|its\s+|their\s+)?"
    r"(?P<what>[^.;:]{3,80})",
    re.IGNORECASE,
)


def _claim_text(defect: Defect, response: DefectResponse) -> str:
    parts = [defect.defect, check_requirement(defect), defect.ai_note or ""]
    parts.extend(item.name for item in response.elements)
    parts.extend(item.detail for item in response.elements)
    return " ".join(parts)


def _address_claim(defect: Defect, response: DefectResponse) -> bool:
    return _ADDRESS_TOPIC.search(_claim_text(defect, response)) is not None


def _omitted_phrases(*texts: str) -> list[str]:
    found: list[str] = []
    for text in texts:
        for match in _OMITTED_PHRASE.finditer(text or ""):
            phrase = " ".join(match.group("what").split()).strip(" .")
            if len(phrase) >= 3 and phrase.casefold() not in {
                item.casefold() for item in found
            }:
                found.append(phrase)
    return found


def _place_fragment(text: str) -> bool:
    """A city or PIN line, with no party name."""
    compact = " ".join((text or "").split())
    if not compact or _PARTY_NAME.search(compact) or _ADDRESS_SHOWN.search(compact):
        return False
    tokens = re.findall(r"[A-Za-z]+|\d+", compact)
    if not tokens or len(tokens) > 6:
        return False
    return any(token.isalpha() for token in tokens) and any(
        token.isdigit() and len(token) >= 3 for token in tokens
    )


def _quote_already_shows_claim(
    quote: str,
    *,
    address_claim: bool,
    omitted: list[str],
) -> bool:
    body = quote_body(quote)
    folded = body.casefold()
    if address_claim and (_ADDRESS_SHOWN.search(body) or _place_fragment(body)):
        return True
    return any(len(phrase) >= 3 and phrase.casefold() in folded for phrase in omitted)


def _scoped_claim(address_claim: bool) -> tuple[str, str]:
    if address_claim:
        return (
            "The cited entry gives a name and no residential or office address.",
            "The cited entries do not give a residential or office address.",
        )
    return (
        "The cited entry does not show the required element.",
        "The cited entries do not meet this requirement.",
    )


def apply_supported_evidence_policy(
    defect: Defect, response: DefectResponse
) -> DefectResponse:
    """Drop a quote that already shows the thing the finding says is missing.

    This applies to every check. An address row that already names a house,
    locality, district, or taluka is not proof that the address is absent, and
    a quote that contains a phrase the finding calls missing is not proof of
    that gap. The published wording is then limited to the quotes that remain.
    """
    if response.status != "defect_found" or not response.evidence:
        return response
    address_claim = _address_claim(defect, response)
    # A locality or PIN disproves total absence, not an incomplete address.
    # Preserve the actual missing component and its party/page citation.
    address_incomplete = address_claim and bool(
        re.search(
            r"\bincomplete\b|\b(?:house|building|premises|street|pin|postal)\b",
            " ".join(
                [response.summary, response.observed, response.conclusion]
                + [item.detail for item in response.elements]
            ),
            re.IGNORECASE,
        )
    )
    omitted = _omitted_phrases(
        response.observed,
        response.conclusion,
        response.summary,
        *(item.detail for item in response.elements),
    )
    kept = [
        ref
        for ref in response.evidence
        if not _quote_already_shows_claim(
            ref.quote or "",
            address_claim=address_claim and not address_incomplete,
            omitted=omitted,
        )
        and not (address_incomplete and _place_fragment(quote_body(ref.quote or "")))
    ]
    if len(kept) == len(response.evidence):
        return response
    response.evidence = kept
    if not kept:
        return response
    if address_incomplete:
        return response
    detail, closing = _scoped_claim(address_claim)
    for item in response.elements:
        if item.state in ("missing", "incomplete"):
            item.detail = detail
    response.observed = detail
    response.conclusion = closing
    response.summary = closing
    return response


def apply_grounded_defect_policy(response: DefectResponse) -> DefectResponse:
    """Never publish a defect without a grounded filing-page observation.

    A quotation may show an incomplete field or contradictory value.  A model
    assertion that something is absent, with no grounded page observation, is
    not proof of absence and must remain a review item.
    """
    if response.status != "defect_found":
        return response
    grounded = [
        ref for ref in response.evidence if ref.page is not None and ref.quote.strip()
    ]
    if grounded:
        return response
    return _move_to_review(
        response,
        gap="element_page_not_in_excerpts",
        detail="No filing-page quotation was grounded as proof of the defect.",
    )


def apply_visual_conflict_policy(
    defect: Defect,
    response: DefectResponse,
    visual_index: dict[str, Any] | None,
) -> DefectResponse:
    """Route text/vision conflicts to review instead of asserting absence."""
    # A detected mark supports a compliant signature finding; it is not a
    # conflict.  Only a confirmed absence claim can conflict with vision.
    if response.status != "defect_found":
        return response
    wording = f"{defect.defect} {check_requirement(defect)}".casefold()
    missing_claim = " ".join(
        [
            response.observed or "",
            response.conclusion or "",
            response.summary or "",
            *(item.detail for item in response.elements if item.state != "present"),
        ]
    ).casefold()
    relevant_types: set[str] = set()
    # "signature ... blank" must not match a present signature beside a blank date.
    signature_absence_claimed = bool(
        re.search(
            r"\b(?:missing|absent|without|unsigned|no)\b(?:\s+\w+){0,6}\s+"
            r"(?:signature|thumb impression)\b|"
            r"\bnot\s+(?:signed|executed)\b|"
            r"\b(?:signature|thumb impression)\b(?:\s+\w+){0,3}?\s+"
            r"(?:is\s+|are\s+|was\s+|were\s+)?"
            r"(?:not\s+shown|missing|absent|blank)\b",
            missing_claim,
            re.IGNORECASE,
        )
    )
    date_absence_claimed = bool(
        re.search(
            r"\b(?:date|dated)\b[^.;]{0,40}\b(?:blank|missing|absent|unfilled)\b|"
            r"\b(?:blank|missing|no)\b[^.;]{0,40}\b(?:date|dated)\b|"
            r"\bdoes not\s+(?:mention|state|show|give)\b[^.;]{0,40}\b(?:date|dated)\b",
            missing_claim,
            re.IGNORECASE,
        )
    )
    if (
        signature_absence_claimed
        and not date_absence_claimed
        and any(term in wording for term in ("signature", "signed", "executed"))
    ):
        relevant_types.update(
            {
                "signature_like_mark",
                "advocate_on_record_signature",
                "executant_signature",
            }
        )
    if any(term in wording for term in ("stamp", "seal", "notary", "sworn")):
        relevant_types.update({"notary_seal", "stamp"})
    if date_absence_claimed or ("date" in wording and "blank" in wording):
        relevant_types.update({"handwritten_field_value", "date_field_value"})
    if not relevant_types:
        return response
    if not isinstance(visual_index, dict):
        return _move_to_review(
            response,
            gap="unreadable",
            detail="Required visual evidence was not inspected.",
        )
    targets = {part.casefold() for part in defect.inspect_parts}
    expected_signature_roles: set[str] = set()
    if any(term in wording for term in ("petitioner", "executant", "thumb impression")):
        expected_signature_roles.add("executant")
    if any(term in wording for term in ("advocate", "aor", "accepted by")):
        expected_signature_roles.add("advocate")
    evidence_pages = {
        int(ref.page) for ref in response.evidence if ref.page is not None
    }
    date_context = f"{wording} {missing_claim}"
    expected_date_terms = {
        term
        for term in (
            "execution",
            "executed",
            "attestation",
            "attested",
            "verification",
            "verified",
            "sworn",
            "order",
            "judgment",
            "filing",
        )
        if term in date_context
    }
    detected_signature_roles: set[str] = set()
    conflicts: list[str] = []
    for mark in visual_index.get("marks") or []:
        if not isinstance(mark, dict):
            continue
        marking_type = str(mark.get("marking_type") or "").strip().casefold()
        if marking_type not in relevant_types:
            continue
        mark_page = _safe_page_number(mark.get("page"))
        if (
            evidence_pages
            and marking_type
            in {
                "signature_like_mark",
                "advocate_on_record_signature",
                "executant_signature",
            }
            and mark_page not in evidence_pages
        ):
            continue
        document_type = str(mark.get("document_type") or "").strip()
        if targets and not any(
            target in document_type.casefold() or document_type.casefold() in target
            for target in targets
        ):
            continue
        signature_role = str(mark.get("signature_role") or "").strip().casefold()
        if marking_type in {
            "signature_like_mark",
            "advocate_on_record_signature",
            "executant_signature",
        }:
            if not signature_role:
                # An untyped mark elsewhere on the document is not enough to
                # contradict a role-specific absence finding.
                continue
            normalized_role = (
                "advocate"
                if signature_role in {"advocate", "aor", "advocate_on_record"}
                else "executant"
                if signature_role in {"executant", "petitioner", "deponent"}
                else signature_role
            )
            if (
                expected_signature_roles
                and normalized_role not in expected_signature_roles
            ):
                continue
            detected_signature_roles.add(normalized_role)
        visible = str(mark.get("visible_text") or "").strip()
        label = str(mark.get("associated_label") or "").strip()
        if marking_type in {"handwritten_field_value", "date_field_value"}:
            # A date elsewhere on the same form (commonly date of birth or a
            # notarial registration date) is not evidence about the field this
            # defect checks. Require the same cited page and a semantically
            # matching field label before treating it as a conflict.
            if (
                evidence_pages
                and mark_page is not None
                and mark_page not in evidence_pages
            ):
                continue
            label_folded = label.casefold()
            if not label_folded or re.search(
                r"\b(?:date of birth|birth date|dob|registration)\b",
                label_folded,
            ):
                continue
            if expected_date_terms and not any(
                term in label_folded for term in expected_date_terms
            ):
                continue
            # A party side or a closing is not a date written on the Dated line.
            if not re.search(
                r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b|"
                r"\b\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]{3,9}\s+\d{2,4}\b|"
                r"\b[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{2,4}\b",
                visible,
                re.IGNORECASE,
            ):
                continue
        detail = visible or label or marking_type.replace("_", " ")
        conflicts.append(f"{document_type or 'target document'}: {detail}")
    if expected_signature_roles and not expected_signature_roles.issubset(
        detected_signature_roles
    ):
        # One AOR mark cannot erase a separately missing executant signature,
        # and vice versa.  Keep the grounded defect for the unmet role.
        conflicts = []
    if not conflicts:
        status = str(visual_index.get("status") or "").casefold()
        pages = visual_index.get("pages") or []
        target_pages = {
            _safe_page_number(item.get("page"))
            for item in visual_index.get("targets") or []
            if isinstance(item, dict)
            and _safe_page_number(item.get("page")) is not None
        }
        reviewed_pages = {
            page for raw in pages if (page := _safe_page_number(raw)) is not None
        }
        failures = visual_index.get("failures") or []
        if not target_pages and not reviewed_pages and not failures:
            # No page image was stored. A quotation that already shows the
            # missing or incomplete item remains the finding.
            return response
        if (
            status != "ok"
            or not target_pages
            or not target_pages.issubset(reviewed_pages)
            or failures
        ):
            original_error = str(visual_index.get("error") or "").strip()
            failure_details = [
                str(item.get("error") or item.get("reason") or "").strip()
                for item in failures
                if isinstance(item, dict)
            ]
            reason = next((item for item in failure_details if item), original_error)
            return _move_to_review(
                response,
                gap="unreadable",
                detail=(
                    "Required visual evidence has incomplete page coverage"
                    + (f": {reason}" if reason else ".")
                ),
            )
        return response
    return _move_to_review(
        response,
        gap="conflict",
        detail="; ".join(conflicts[:3]),
    )


def _normalized_check_id(defect: Defect) -> str:
    return re.sub(r"[^A-Z0-9]", "", defect.check_id.upper())


def apply_evidence_capability_policy(
    defect: Defect,
    response: DefectResponse,
    visual_index: dict[str, Any] | None,
) -> DefectResponse:
    """Do not publish legibility findings without page-quality evidence."""
    wording = check_requirement(defect).casefold()
    whole_page_legibility = bool(
        re.search(
            r"clear\s*(?:and|/)\s*legible\s+(?:copy|copies)|(?:dim|illegible).{0,100}(?:clear|typed)\s+cop",
            wording,
        )
        and not re.search(
            r"margin|paper size|font size|signature|attest|pagination", wording
        )
    )
    if _normalized_check_id(defect) != "D81" and not whole_page_legibility:
        return response
    assessments = (
        visual_index.get("quality_assessments")
        if isinstance(visual_index, dict)
        else None
    )
    if isinstance(assessments, list) and assessments:
        targets = {
            _safe_page_number(item.get("page"))
            for item in (visual_index or {}).get("targets") or []
            if isinstance(item, dict)
        }
        assessed = {
            _safe_page_number(item.get("page"))
            for item in assessments
            if isinstance(item, dict)
        }
        complete = bool(
            str((visual_index or {}).get("status") or "").casefold() == "ok"
            and targets
            and None not in targets
            and targets.issubset(assessed)
            and not (visual_index or {}).get("failures")
        )
        # A readable page is not proof of a readable signature/date field.
        # Resolve only whole-copy legibility and preserve specific visual gaps.
        readable = all(
            item.get("readable") is True and not str(item.get("issue") or "").strip()
            for item in assessments
        )
        if whole_page_legibility:
            readable = readable and all(
                isinstance(item.get("confidence"), (float, int))
                and item["confidence"] >= 0.85
                for item in assessments
            )
        field_conflicts = any(
            item.get("readable") is False
            for item in (visual_index or {}).get("field_assessments") or []
            if isinstance(item, dict) and _safe_page_number(item.get("page")) in targets
        )
        if complete and readable and not field_conflicts:
            response = _set_accuracy_outcome(
                response,
                status="compliant",
                conclusive=True,
                summary="Every covered page was visually readable.",
                observed="Every covered page was visually readable. No dim page activates the requirement for an accompanying clear copy.",
                conclusion="The legibility requirement is satisfied.",
            )
            response.evidence = []
        elif response.status == "compliant":
            return _move_to_review(
                response,
                gap="unreadable",
                detail="Complete readable page coverage is not established for the required document scope.",
            )
        elif response.status == "defect_found":
            bad_pages = {
                _safe_page_number(item.get("page"))
                for item in assessments
                if item.get("readable") is False
                and isinstance(item.get("confidence", 1.0), (float, int))
                and item.get("confidence", 1.0) >= 0.85
            } - {None}
            cited_pages = {
                ref.page for ref in response.evidence if ref.page is not None
            }
            if not bad_pages or (
                cited_pages and not bad_pages.intersection(cited_pages)
            ):
                return _move_to_review(
                    response,
                    gap="unreadable",
                    detail="The alleged illegibility is not supported by an unreadable-page assessment at the cited location; extracted text corruption alone is insufficient.",
                )
        return response
    if response.status not in ("defect_found", "compliant", "needs_review"):
        return response
    response = _move_to_review(
        response,
        gap="unreadable",
        detail="No page-quality assessment is available for this visual check.",
    )
    response.observed = (
        "The current evidence contains no page-quality assessment for the alleged "
        "dim, blurred, clipped, or illegible page."
    )
    response.evidence = []
    return response


def _page_text(page: dict[str, Any]) -> str:
    if not isinstance(page, dict):
        return ""
    direct = str(page.get("text") or page.get("markdown") or "").strip()
    if direct:
        return direct
    words = page.get("words")
    if not isinstance(words, list):
        return ""
    return " ".join(
        str(word.get("t") or word.get("text") or "").strip()
        for word in words
        if isinstance(word, dict)
    ).strip()


def _memo_of_parties_present(
    chunks: list[dict[str, Any]],
    layout: dict[int, dict[str, Any]] | None,
) -> bool:
    pages = [page for page in (layout or {}).values() if isinstance(page, dict)]
    pages.extend(chunk for chunk in chunks if chunk.get("chunk_kind") != "summary")
    for page in pages:
        names = parts_on_page(page.get("document_part"))
        if any(name.casefold() == "memo of parties" for name in names):
            return True
        if not any(name.casefold() == "main petition" for name in names):
            continue
        text = re.sub(r"\s+", " ", _page_text(page)).casefold()
        if "in the matter of" in text and any(
            role in text for role in ("petitioner", "respondent", "appellant")
        ):
            return True
    return False


def _memo_of_appearance_present(
    chunks: list[dict[str, Any]],
    layout: dict[int, dict[str, Any]] | None,
) -> bool:
    """Whether an actual Memo of Appearance page is present in the filing.

    Document-part ownership is used instead of cause-title or case-number
    content because D-74 is only the document-presence objection. Combined
    Memo of Appearance/Vakalatnama parts are expanded by ``parts_on_page``.
    """
    reconciled = reconcile_document_ownership(layout)
    pages = (
        [page for page in reconciled.values() if isinstance(page, dict)]
        if reconciled
        else [chunk for chunk in chunks if chunk.get("chunk_kind") != "summary"]
    )
    return any(
        any(
            name.casefold() == "memo of appearance"
            for name in parts_on_page(page.get("document_part"))
        )
        for page in pages
    )


def apply_presence_only_policy(
    defect: Defect,
    response: DefectResponse,
    chunks: list[dict[str, Any]],
    layout: dict[int, dict[str, Any]] | None,
) -> DefectResponse:
    """Keep presence-only objections separate from document-content checks."""
    check_id = _normalized_check_id(defect)
    if check_id == "D74" and _memo_of_appearance_present(chunks, layout):
        response.status = "compliant"
        response.confidence = max(response.confidence, 0.95)
        response.gap = None
        response.gap_detail = ""
        response.review_reason = ""
        response.evidence_request = None
        response.summary = "The filing contains a Memo of Appearance."
        response.observed = (
            "A page in the filing is classified as Memo of Appearance, including "
            "a combined Memo of Appearance and Vakalatnama part."
        )
        response.conclusion = (
            "The D-74 filing-presence requirement is met; cause-title, case-number, "
            "format and content issues are outside this check."
        )
        return response
    if check_id != "D93" or not _memo_of_parties_present(chunks, layout):
        return response
    response.status = "compliant"
    response.confidence = max(response.confidence, 0.95)
    response.summary = "The filing contains a Memo of Parties section."
    response.observed = "The filing contains party particulars in the Main Petition or a separately classified Memo of Parties."
    response.conclusion = "The presence requirement is met; missing address particulars are assessed separately under D-63."
    return response


def missing_parts_in_layout(
    defect: Defect,
    layout: dict[int, dict[str, Any]] | None,
) -> list[str] | None:
    """Required parts with no classified page in a complete layout.

    None when absence cannot be proved: there is no layout, or any page is
    unlabelled. An empty list means every required part has a page.
    """
    layout = reconcile_document_ownership(layout)
    if not layout:
        return None
    pages: list[dict[str, Any]] = []
    for page in layout.values():
        if not isinstance(page, dict):
            return None
        names = parts_on_page(page.get("document_part"))
        if not names:
            return None
        pages.append({"document_part": names, "chunk_kind": "page"})
    if not pages:
        return None
    required = required_parts_for_defect(defect)
    if not required:
        return None
    return [part for part in required if not chunks_cover_part(pages, part)]


def missing_dependency_parts_in_layout(
    defect: Defect,
    layout: dict[int, dict[str, Any]] | None,
) -> list[str] | None:
    """Absent explicit dependencies; inspect targets alone never qualify."""
    from ..document_parts import dependency_parts_for_defect

    layout = reconcile_document_ownership(layout)
    dependencies = dependency_parts_for_defect(defect)
    if not dependencies:
        return []
    if not layout:
        return None
    pages: list[dict[str, Any]] = []
    for page in layout.values():
        if not isinstance(page, dict):
            return None
        names = parts_on_page(page.get("document_part"))
        if not names:
            return None
        pages.append({"document_part": names, "chunk_kind": "page"})
    return [part for part in dependencies if not chunks_cover_part(pages, part)]


def manifest_absence_proven(
    defect: Defect,
    layout: dict[int, dict[str, Any]] | None,
) -> bool:
    """Whether a complete layout proves a required part of a switched row absent."""
    if not getattr(defect, "manifest_absence_proves_defect", False):
        return False
    missing = missing_parts_in_layout(defect, layout)
    owned = required_parts_for_defect(defect)
    return bool(missing) and any(part in owned for part in missing)


def missing_document_sentence(parts: list[str]) -> str:
    """The only sentence published when a required document type is absent."""
    label = _english_join([part for part in parts if part])
    if not label:
        label = "required document"
    plural = (
        len([part for part in parts if part]) > 1 or label.casefold() == "annexures"
    )
    verb = "are missing" if plural else "is missing"
    return f"The {label} {verb} from the case file."


def _english_join(parts: list[str]) -> str:
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return f"{parts[0]} and {parts[1]}"
    return ", ".join(parts[:-1]) + f" and {parts[-1]}"


def apply_manifest_absence_policy(
    defect: Defect,
    response: DefectResponse,
    layout: dict[int, dict[str, Any]] | None,
) -> DefectResponse:
    """Record a wholly missing document. The model is not asked to explain it."""
    if not manifest_absence_proven(defect, layout):
        return response
    missing = missing_parts_in_layout(defect, layout) or []
    owned = required_parts_for_defect(defect)
    sentence = missing_document_sentence([part for part in missing if part in owned])
    response.status = "defect_found"
    response.confidence = 1.0
    response.summary = sentence
    response.observed = ""
    response.conclusion = sentence
    response.gap = None
    response.evidence = []
    return response


def apply_reviewed_document_policy(
    defect: Defect,
    response: DefectResponse,
    chunks: list[dict[str, Any]],
) -> DefectResponse:
    """Do not report a document as missing when its pages were reviewed.

    A second pass can repeat ``part_not_in_excerpts`` from a batch or a model
    answer even though the same chunks already used for a defect contain that
    document. Only a part that is actually absent keeps that gap.
    """
    if response.status != "needs_review" or response.gap != "part_not_in_excerpts":
        return response
    known = list(
        dict.fromkeys(
            [
                *required_parts_for_defect(defect),
                *catalogue_context_parts(defect),
            ]
        )
    )
    detail = response.gap_detail or ""
    named = [part for part in known if part.casefold() in detail.casefold()]
    if not named:
        named = list(required_parts_for_defect(defect))
    absent = [part for part in named if not chunks_cover_part(chunks, part)]
    if absent:
        response.gap_detail = ", ".join(absent)
        return response
    response.gap = "element_page_not_in_excerpts"
    response.gap_detail = "the element required to decide this check"
    return response


def apply_retrieval_policy(
    defect: Defect,
    response: DefectResponse,
    chunks: list[dict[str, Any]],
    layout: dict[int, dict[str, Any]] | None = None,
) -> DefectResponse:
    """Do not treat a missing document part in the excerpt set as a defect."""
    if response.status != "defect_found":
        return response
    missing = missing_required_parts(defect, chunks)
    manifest_missing = missing_parts_in_layout(defect, layout)
    if manifest_missing is not None:
        # A complete manifest makes absence evidence. Optional comparison or
        # alternative-route targets need not produce a page excerpt.
        missing = [part for part in missing if part not in manifest_missing]
    if missing:
        return _move_to_review(
            response,
            gap="part_not_in_excerpts",
            detail=", ".join(missing),
        )
    return response


def finalize_public_response(response: DefectResponse) -> DefectResponse:
    """Preserve an unresolved result and its original evidence-gap reason.

    An inability to verify a check is not affirmative proof of compliance.
    Callers may omit unresolved rows from the public findings list, but must
    never rewrite them as ``compliant``.
    """
    return response


class ScrutinySummary(BaseModel):
    total_defects: int
    defects_found: int
    compliant: int
    needs_review: int
    failed_checks: int = 0
    rule_verification_pending: int = 0
    # Kept in the response schema for backward compatibility. New runs never
    # publish this legacy outcome, so the count is always zero.
    not_determined: int = 0
    not_applicable: int
    overall_confidence: float


DECISION_POLICY_VERSION = "scrutiny-accuracy-2027-01-02-region-evidence-v6"


class ScrutinyReport(BaseModel):
    schema_name: Literal["scrutiny_finding_v1"] = "scrutiny_finding_v1"
    catalogue_id: str
    catalogue_version: str
    agent_data_id: str | None = None
    file_hash: str | None = None
    petition_type: str | None = None
    model: str | None = None
    index_generation: str | None = None
    vector_schema_version: str | None = None
    prompt_version: str = "scrutiny-v7-source-proof-contracts"
    decision_policy_version: str = DECISION_POLICY_VERSION
    document_hashes: dict[str, str] = Field(default_factory=dict)
    evaluation_policies: dict[str, dict[str, Any]] = Field(default_factory=dict)
    generated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    disclaimer: str | None = None
    findings: list[DefectFinding] = Field(default_factory=list)
    summary: ScrutinySummary
    usage: UsageSummary | None = None
    planned_checks: int | None = None
    planned_check_ids: list[str] = Field(default_factory=list)
    selection_audit: dict[str, dict[str, Any]] = Field(default_factory=dict)
    catalogue_snapshot_sha256: str | None = None
    source_text_recovery: dict[str, dict[str, Any]] = Field(default_factory=dict)
    stopped_early: bool = False
    execution_status: Literal["complete", "incomplete"] | None = None
    # Normalized check ids this request left out of the defect select.
    # Present so a later debug can see the exclusion. Callers read findings.
    completed_checks: list[str] = Field(default_factory=list)


def scrutiny_report_is_current(
    report: dict[str, Any] | ScrutinyReport,
    *,
    file_hash: str | None,
    index_generation: str | None,
) -> bool:
    """Return whether a stored report belongs to the active source/index run."""
    data = (
        report.model_dump(mode="json") if isinstance(report, ScrutinyReport) else report
    )
    if not isinstance(data, dict):
        return False
    if data.get("decision_policy_version") != DECISION_POLICY_VERSION:
        return False
    if file_hash and str(data.get("file_hash") or "") != file_hash:
        return False
    if index_generation:
        return str(data.get("index_generation") or "") == index_generation
    return True


def _pages_from_chunks(chunks: list[dict[str, Any]] | None) -> list[int]:
    pages: list[int] = []
    for chunk in chunks or []:
        if chunk.get("chunk_kind") == "summary":
            continue
        try:
            page = chunk.get("page")
            if page is None:
                continue
            page_i = int(page)
        except (TypeError, ValueError):
            continue
        if page_i not in pages:
            pages.append(page_i)
    return pages


def build_finding(
    defect: Defect,
    response: DefectResponse,
    *,
    evidence_ids: list[str],
    coverage: Coverage,
    usage: LlmUsage | None = None,
    chunks: list[dict[str, Any]] | None = None,
    layout: dict[int, dict[str, Any]] | None = None,
    visual_index: dict[str, Any] | None = None,
    page_parts: dict[int, list[str]] | None = None,
    record: dict[str, Any] | None = None,
) -> DefectFinding:
    catalogue = get_catalogue()
    refs = list(response.evidence)
    if not refs and chunks:
        refs = _evidence_from_chunks(chunks, defect)
    evidence = attach_evidence_boxes(
        refs, layout=layout, chunks=chunks, visual_index=visual_index
    )
    evidence = list(
        {
            (ref.page, ref.slot_id, ref.document_part, ref.quote): ref
            for ref in evidence
        }.values()
    )
    reviewed_global = list(coverage.pages_reviewed) or _pages_from_chunks(chunks)
    if not chunks and layout:
        evidence = bind_inspected_page_evidence(evidence, reviewed_global, layout)
    evidence_pages = [ref.page for ref in evidence if ref.page is not None]
    reviewed_local = _local_pages(layout, reviewed_global)
    pages = reviewed_local
    location = location_for_finding(
        evidence=evidence,
        chunks=chunks,
        layout=layout,
        reviewed_pages=reviewed_global,
    )
    coverage = coverage.model_copy(update={"pages_reviewed": reviewed_local})
    from ..visual.attach import attach_visual_localizations

    visual_localizations = attach_visual_localizations(
        defect,
        visual_index=visual_index,
        page_parts=page_parts,
        record=record,
    )
    published_review_reason = review_reason_for_response(response, coverage)
    return DefectFinding(
        check_id=defect.check_id,
        defect=defect.defect,
        requirement=defect.requirement,
        main_category=defect.main_category,
        special_category=defect.special_category,
        status=response.status,
        summary=validated_summary(
            defect,
            response.summary,
            response.status,
            pages=pages,
            evidence_pages=evidence_pages,
            review_reason=published_review_reason,
        ),
        confidence=response.confidence,
        review_reason_code=(
            response.gap
            if response.status in {"needs_review", "rule_verification_pending"}
            else None
        ),
        review_reason=published_review_reason,
        reasoning=compose_reasoning(
            defect,
            response,
            chunks=chunks,
            layout=layout,
            evidence=evidence,
            review_reason=published_review_reason,
            coverage=coverage,
        ),
        evidence=evidence,
        how_to_cure=cure_from_defect(defect),
        applicable_rule=defect.applicable_rule,
        location=location,
        location_source=official_source_locations(defect, catalogue),
        evidence_ids=evidence_ids,
        visual_localizations=visual_localizations,
        coverage=coverage,
        usage=usage,
        defect_version=defect.defect_version,
    )


def failed_finding(
    defect: Defect,
    error: str,
    usage: LlmUsage | None = None,
    *,
    visual_index: dict[str, Any] | None = None,
    page_parts: dict[int, list[str]] | None = None,
    record: dict[str, Any] | None = None,
) -> DefectFinding:
    """Placeholder when a defect could not be evaluated at all."""
    catalogue = get_catalogue()
    from ..visual.attach import attach_visual_localizations

    visual_localizations = attach_visual_localizations(
        defect,
        visual_index=visual_index,
        page_parts=page_parts,
        record=record,
    )
    return DefectFinding(
        check_id=defect.check_id,
        defect=defect.defect,
        requirement=defect.requirement,
        main_category=defect.main_category,
        special_category=defect.special_category,
        status="needs_review",
        summary=f"This check could not be completed: {error}",
        confidence=0.0,
        review_reason_code="ambiguous",
        review_reason=f"This check could not be completed: {error}",
        reasoning=f"This check did not run: {error}",
        evidence=[],
        visual_localizations=visual_localizations,
        how_to_cure=cure_from_defect(defect),
        applicable_rule=defect.applicable_rule,
        location="Filing page missing — this check did not run.",
        location_source=official_source_locations(defect, catalogue),
        error=error,
        usage=usage,
        defect_version=defect.defect_version,
    )


def missing_document_finding(
    defect: Defect,
    parts: list[str],
    *,
    visual_index: dict[str, Any] | None = None,
    page_parts: dict[int, list[str]] | None = None,
    record: dict[str, Any] | None = None,
) -> DefectFinding:
    """Publish a missing document type without calling the model."""
    sentence = missing_document_sentence(parts)
    try:
        catalogue = get_catalogue()
    except RuntimeError:
        catalogue = None
    try:
        sources = official_source_locations(defect, catalogue)
    except AttributeError:
        sources = []
    try:
        cure = cure_from_defect(defect)
    except AttributeError:
        cure = HowToCure(steps=list(getattr(defect, "how_to_cure", None) or []))
    from ..visual.attach import attach_visual_localizations

    visual_localizations = attach_visual_localizations(
        defect,
        visual_index=visual_index,
        page_parts=page_parts,
        record=record,
    )
    return DefectFinding(
        check_id=str(getattr(defect, "check_id", "") or ""),
        defect=str(getattr(defect, "defect", "") or ""),
        requirement=str(getattr(defect, "requirement", "") or ""),
        main_category=str(getattr(defect, "main_category", "") or ""),
        special_category=getattr(defect, "special_category", None),
        status="defect_found",
        summary=sentence,
        confidence=1.0,
        reasoning=sentence,
        evidence=[],
        visual_localizations=visual_localizations,
        how_to_cure=cure,
        applicable_rule=getattr(defect, "applicable_rule", None),
        location="Not found in the case file.",
        location_source=sources,
        coverage=Coverage(
            structured_record_available=isinstance(record, dict) and bool(record),
            evidence_complete=True,
        ),
        defect_version=int(getattr(defect, "defect_version", 1) or 1),
    )


def missing_dependency_finding(
    defect: Defect,
    parts: list[str],
    *,
    record: dict[str, Any] | None = None,
) -> DefectFinding:
    """Skip a content/formality check when its source document is absent.

    The absence itself is reported once by the document-presence owner check.
    Signature, stamp, date, execution and content checks cannot truthfully be
    evaluated against a document which the complete manifest proves is absent.
    """
    label = _english_join([part for part in parts if part]) or "required document"
    sentence = (
        f"Not applicable because the {label} is absent from the complete "
        "document manifest; its dependent check was skipped."
    )
    try:
        catalogue = get_catalogue()
        sources = official_source_locations(defect, catalogue)
    except (RuntimeError, AttributeError):
        sources = []
    try:
        cure = cure_from_defect(defect)
    except AttributeError:
        cure = HowToCure(steps=list(getattr(defect, "how_to_cure", None) or []))
    return DefectFinding(
        check_id=str(getattr(defect, "check_id", "") or ""),
        defect=str(getattr(defect, "defect", "") or ""),
        requirement=str(getattr(defect, "requirement", "") or ""),
        main_category=str(getattr(defect, "main_category", "") or ""),
        special_category=getattr(defect, "special_category", None),
        status="not_applicable",
        summary=sentence,
        confidence=1.0,
        reasoning=sentence,
        evidence=[],
        how_to_cure=cure,
        applicable_rule=getattr(defect, "applicable_rule", None),
        location="Required document absent from the complete manifest.",
        location_source=sources,
        coverage=Coverage(
            structured_record_available=isinstance(record, dict) and bool(record),
            evidence_complete=True,
        ),
        defect_version=int(getattr(defect, "defect_version", 1) or 1),
    )


def summarize_usage(
    findings: list[DefectFinding], *, model: str | None
) -> UsageSummary:
    combined = LlmUsage(model=model)
    for finding in findings:
        if finding.usage:
            combined = combined.plus(finding.usage)

    rows: list[UsageByCheck] = []
    for finding in findings:
        usage = finding.usage or LlmUsage()
        share = None
        if combined.cost_usd and usage.cost_usd is not None:
            share = round(usage.cost_usd / combined.cost_usd, 4)
        elif combined.total_tokens and usage.total_tokens:
            share = round(usage.total_tokens / combined.total_tokens, 4)
        rows.append(
            UsageByCheck(
                check_id=finding.check_id,
                cost_usd=usage.cost_usd,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                total_tokens=usage.total_tokens,
                llm_calls=usage.calls,
                share=share,
            )
        )

    def _rank(row: UsageByCheck) -> tuple[float, int]:
        return (row.cost_usd if row.cost_usd is not None else -1.0, row.total_tokens)

    rows.sort(key=_rank, reverse=True)
    top = rows[0] if rows else None
    has_cost = top is not None and top.cost_usd is not None
    return UsageSummary(
        cost_usd=combined.cost_usd,
        prompt_tokens=combined.prompt_tokens,
        completion_tokens=combined.completion_tokens,
        total_tokens=combined.total_tokens,
        cached_tokens=combined.cached_tokens,
        reasoning_tokens=combined.reasoning_tokens,
        llm_calls=combined.calls,
        model=combined.model or model,
        highest_cost_check_id=top.check_id if has_cost else None,
        highest_cost_usd=top.cost_usd if has_cost else None,
        by_check=rows,
    )


def summarize(findings: list[DefectFinding]) -> ScrutinySummary:
    evaluated = [f for f in findings if not f.error]
    counts = Counter(f.status for f in evaluated)
    confidences = [f.confidence for f in evaluated] or [0.0]
    return ScrutinySummary(
        total_defects=len(findings),
        defects_found=counts.get("defect_found", 0),
        compliant=counts.get("compliant", 0),
        needs_review=counts.get("needs_review", 0),
        failed_checks=len(findings) - len(evaluated),
        rule_verification_pending=counts.get("rule_verification_pending", 0),
        not_determined=counts.get("not_determined", 0),
        not_applicable=counts.get("not_applicable", 0),
        overall_confidence=round(sum(confidences) / len(confidences), 3),
    )
