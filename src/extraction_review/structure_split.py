"""Structure-aware compiled PDF split: page units → classify → boundaries → slice.

Legal paper-books are not split by generic chunking. Flow:

    PDF
      → page extraction (text + layout cues + OCR-need flag)
      → page classification (controlled taxonomy + confidence)
      → boundary detection (multi-signal scores)
      → logical documents (page ranges; source PDF stays intact)
      → hybrid repair (annexure nesting / gap fill)
      → physical slice (bundle_slicer)

LlamaSplit is a warm-start hint, not the sole boundary authority.
"""

from __future__ import annotations

import io
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from pypdf import PdfReader

from .document_parts import (
    ANNEXURE_FAMILY,
    MAIN_PETITION_PART,
    PagePartMap,
    _is_index_heading_line,
    annexure_label_from_text,
    annexure_ref_in_heading,
    family_split_name,
    normalize_part_name,
    page_ranges,
    page_starts_application,
    parts_on_page,
)
from .split_ocr import ocr_sparse_pages, pages_with_large_images
from .split_pdf_layout import extract_split_layout
from .split_pdf_layout import printed_folio as _printed_folio
from .split_repair import (
    _annexure_run_bounds,
    _apply_cited_annexure_ranges,
    _apply_indexed_annexure_ranges,
    _apply_indexed_outer_document_ranges,
    _apply_outer_anchors,
    _apply_strong_index_content_spans,
    _explicit_unmapped_document_heading,
    _force_annexure_nesting,
    _has_explicit_record_of_proceedings_identity,
    _has_leading_high_court_caption,
    _heading_window,
    _is_lower_court_caption,
    _is_near_blank_page,
    _is_sci_caption,
    _looks_like_court_notice_or_rop,
    _looks_like_index_continuation,
    _looks_like_judgment_continuation,
    _looks_like_sci_main_petition,
    _outer_anchor_label,
    _restore_early_record_of_proceedings,
    _restore_explicit_master_index_pages,
    _restore_front_impugned_judgment,
    _restore_index_bridge_pages,
    _restore_master_volume_sections,
    _restore_model_bracketed_annexure_continuations,
    repair_compiled_split,
)

# Controlled taxonomy (canonical Split part names — do not invent aliases).
DOCUMENT_TYPES: tuple[str, ...] = (
    "Cover Page",
    "Index",
    "Advocate's Checklist",
    "Office Report on Limitation",
    "Listing Proforma",
    "Record of Proceedings",
    "Synopsis",
    "List of Dates & Events",
    "Impugned Order",
    MAIN_PETITION_PART,
    "AOR's Declaration",
    "AOR's Certificate",
    "Affidavit",
    "Appendix",
    "Filing Memo",
    "Custody Certificate",
    "Vakalatnama",
    "Memo of Appearance",
    "Memo of Parties",
    "Application 1",
    "Annexure P-1",
    "other",
)

_AUTO_SPLIT_THRESHOLD = 0.75
_VERIFY_THRESHOLD = 0.55
_OCR_TEXT_MIN = 50
_SUSPICIOUS_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_ANNEXURE_HEADING_RE = re.compile(
    r"(?m)^\s*(?:annexure|exhibit)\s*[-–—:]?\s*[a-z]?\s*-?\s*p?-?\s*\d+\b",
    re.IGNORECASE,
)

_INDEX_ANNEXURE_ROW_RE = re.compile(
    r"(?mi)^\s*\|\s*\d{1,3}[.)]?\s*\|\s*annexure\s*"
    r"[-~–—:.\s]*[PRE]?\s*[-~–—/:.\s]*\d+\b"
)


def _looks_like_continued_index_inventory(unit: PageUnit) -> bool:
    """Recognize LlamaParse tables whose cells contain embedded blank lines.

    ``_looks_like_index_continuation`` handles ordinary Markdown and flattened
    OCR rows.  LlamaParse may instead emit the serial/Annexure cell on one line
    and the description/range after blank lines.  Two independently serialized
    Annexure rows inside a continued table prove inventory context; an outer
    Annexure opening has one identity, not several numbered catalogue rows.
    """
    if "table" not in unit.layout_fingerprint:
        return False
    if not (unit.sentence_continues_previous or unit.paragraph_continues_previous):
        return False
    return len(_INDEX_ANNEXURE_ROW_RE.findall(unit.text or "")) >= 2


def _has_explicit_annexure_heading(text: str) -> bool:
    """True only for a physical outer stamp, including flattened table cells."""
    if _ANNEXURE_HEADING_RE.search(text or ""):
        return True
    for line in (text or "").splitlines()[:6]:
        cells = [cell.strip() for cell in line.split("|")]
        for position, cell in enumerate(cells[:-1]):
            if position and re.fullmatch(r"\d{1,3}[.)]", cells[position - 1]):
                continue
            if re.fullmatch(
                r"(?i)annexure\s*[-–—:.~\s]*[PRE]\s*[-–—/:.~\s]*"
                r"(?:\d+|[Il])",
                cell,
            ) and re.fullmatch(r"\d{1,4}", cells[position + 1]):
                return True
    return False


def _has_explicit_index_opening(text: str) -> bool:
    """Require a real Index title before breaking an agreed outer segment.

    ``_looks_like_index_continuation`` is intentionally permissive because it
    also recovers later pages of an already established Index.  It must not be
    used as proof that a new Index starts inside a protected document: numbered
    judgment paragraphs can mention petitions/applications often enough to
    satisfy that continuation heuristic.  A new outer boundary needs its own
    explicit title.
    """
    lines = [line for line in (text or "").splitlines() if line.strip()][:16]
    return any(_is_index_heading_line(line) for line in lines)


_CENTERED_TITLE_RE = re.compile(
    r"(?m)^\s{0,40}(ANNEXURE|EXHIBIT|VAKALATNAMA|AFFIDAVIT|SYNOPSIS|"
    r"LIST OF DATES|MEMO OF PARTIES|FILING MEMO|IMPUGNED)\b",
    re.IGNORECASE,
)

_EVIDENCE_TYPE_BY_SIGNAL: dict[str, str] = {
    "annexure_stamp": "outer_boundary",
    "outer_anchor": "outer_boundary",
    "form28_lookalike": "outer_boundary",
    "centered_title": "outer_boundary",
    "application_start": "outer_boundary",
    "explicit_outer_boundary": "outer_boundary",
    "outer_document_heading": "outer_boundary",
    "explicit_outer_annexure_label": "outer_boundary",
    "index_continuation": "content_reference",
    "index_row": "content_reference",
    "index_inventory": "content_reference",
    "content_reference": "content_reference",
    "application_body": "content_reference",
    "anchored_continuation": "continuation",
    "application_continuation": "continuation",
    "next_document_boundary": "continuation",
    "preceding_annexure_owner": "continuation",
    "master_index_and_folio": "index_range",
    "master_index_range": "index_range",
    "index_heading": "index_range",
    "master_index_columns": "index_range",
    "printed_folio_offset": "printed_folio",
    "two_sided_folio_offset": "printed_folio",
    "consecutive_printed_folio": "printed_folio",
    "leading_lower_court_caption": "enclosed_content",
    "not_sci_main_petition": "enclosed_content",
    "near_blank": "page_quality",
    "ocr_needed": "page_quality",
    "empty_text": "page_quality",
    "no_strong_cue": "page_quality",
    "llama_hint": "model_hint",
    "llama_hint_only": "model_hint",
    "llama_fill": "model_hint",
    "llama_agree": "model_hint",
    "registry_notice": "exclusion",
    "explicit_rop_identity_absent": "exclusion",
    "llama_rop_rejected": "exclusion",
    "unmapped_document_heading": "exclusion",
    "llama_known_label_rejected": "exclusion",
    "explicit_unmapped_heading": "exclusion",
    "protected_llama_segment": "model_hint",
}


def evidence_types_for(signals: Sequence[str]) -> tuple[str, ...]:
    """Return stable typed evidence names for audit and policy decisions."""
    types: list[str] = []
    for signal in signals:
        evidence_type = _EVIDENCE_TYPE_BY_SIGNAL.get(signal)
        if evidence_type is None and signal.startswith("llama_disagree:"):
            evidence_type = "model_hint"
        if evidence_type and evidence_type not in types:
            types.append(evidence_type)
    return tuple(types)


@dataclass(frozen=True)
class PageUnit:
    """Immutable PDF page unit — logical docs are ranges over these."""

    pdf_page: int
    text: str
    requires_ocr: bool = False
    char_count: int = 0
    printed_page: str | None = None
    header: str = ""
    footer: str = ""
    source_pdf: str = "bundle.pdf"
    native_text: str = ""
    ocr_text: str = ""
    extraction_method: str = "native"
    text_quality: str = "usable"
    parse_confidence: float | None = None
    headings: tuple[str, ...] = ()
    paragraph_starts: tuple[str, ...] = ()
    sentence_continues_previous: bool = False
    paragraph_continues_previous: bool = False
    signature_detected: bool = False
    closing_section: str | None = None
    annexure_labels: tuple[str, ...] = ()
    layout_fingerprint: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


_MARKDOWN_TABLE_SEPARATOR_RE = re.compile(r"^:?-{2,}:?$")
_MARKDOWN_INDEX_SPAN_RE = re.compile(
    r"^(?:\d{1,4}[A-Za-z]?|[A-Za-z]{1,2}|A\d{1,2})"
    r"(?:\s*(?:-|–|—|to)\s*(?:\d{1,4}[A-Za-z]?|[A-Za-z]{1,2}|A\d{1,2}))?$",
    re.IGNORECASE,
)


def _plain_markdown_cell(value: str) -> str:
    text = re.sub(r"(?i)<br\s*/?>", " ", value or "")
    text = re.sub(r"(?i)</?[^>]+>", "", text)
    text = text.replace("**", "").replace("__", "").replace(r"\.", ".")
    return " ".join(text.strip().split())


def _joined_index_span(spans: list[str]) -> str:
    """Join contiguous sub-ranges printed in one Index row (``21-22``, ``23``)."""
    if len(spans) < 2:
        return spans[0]
    bounds: list[tuple[int, int]] = []
    for span in spans:
        match = re.fullmatch(r"(\d{1,4})(?:\s*(?:-|–|—|to)\s*(\d{1,4}))?", span, re.I)
        if not match:
            return spans[0]
        start = int(match.group(1))
        end = int(match.group(2) or start)
        if end < start or (bounds and start != bounds[-1][1] + 1):
            return spans[0]
        bounds.append((start, end))
    return f"{bounds[0][0]}-{bounds[-1][1]}"


def _llamaparse_index_rows(markdown: str) -> list[str]:
    """Convert LlamaParse Markdown table rows into verified tabbed Index rows.

    Continuation sheets commonly omit the word INDEX.  Restrict recognition to
    rows that contain a serial, non-empty particulars, and a dedicated folio
    cell so dates/case numbers in ordinary prose cannot become Index ranges.
    """
    rows: list[str] = []
    last_serial = 0

    def serial_values(value: str) -> list[int]:
        plain = re.sub(r"(?i)<br\s*/?>", " ", value or "")
        plain = re.sub(r"(?i)</?[^>]+>", "", plain)
        if re.sub(r"\d{1,3}|[.()\s]", "", plain):
            return []
        return [int(item) for item in re.findall(r"\d{1,3}", plain)]

    for line in (markdown or "").splitlines():
        stripped = line.strip()
        if not (stripped.startswith("|") and stripped.endswith("|")):
            continue
        raw_cells = stripped[1:-1].split("|")
        cells = [_plain_markdown_cell(cell) for cell in raw_cells]
        if not cells or all(
            not cell or _MARKDOWN_TABLE_SEPARATOR_RE.fullmatch(cell) for cell in cells
        ):
            continue
        serial_index = next(
            (index for index, cell in enumerate(raw_cells[:2]) if serial_values(cell)),
            None,
        )
        if serial_index is None or serial_index + 1 >= len(cells):
            continue
        serials = serial_values(raw_cells[serial_index])
        raw_particulars = raw_cells[serial_index + 1]
        raw_span = next(
            (
                cell
                for cell in raw_cells[serial_index + 2 :]
                if any(
                    _MARKDOWN_INDEX_SPAN_RE.fullmatch(_plain_markdown_cell(piece))
                    for piece in re.split(r"(?i)<br\s*/?>", cell)
                )
            ),
            "",
        )
        spans = [
            value
            for piece in re.split(r"(?i)<br\s*/?>", raw_span)
            if (value := _plain_markdown_cell(piece))
            and _MARKDOWN_INDEX_SPAN_RE.fullmatch(value)
        ]
        particulars = [
            _plain_markdown_cell(piece)
            for piece in re.split(
                r"(?i)(?=(?:annexure|annx\.?)\s*[A-Za-z]?\s*[-/]?\s*\d+\b)",
                raw_particulars,
            )
            if _plain_markdown_cell(piece)
        ]
        if len(serials) == len(spans) == len(particulars) and serials:
            candidates = zip(serials, particulars, spans)
        elif len(serials) == 1 and spans:
            candidates = [
                (serials[0], _plain_markdown_cell(raw_particulars), _joined_index_span(spans))
            ]
        else:
            continue
        for serial, particulars_text, span in candidates:
            if serial <= last_serial or not particulars_text:
                continue
            rows.append(f"{serial}.\t{particulars_text}\t{span}")
            last_serial = serial
    return rows


@dataclass(frozen=True)
class PageClassification:
    page: int
    document_type: str
    confidence: float
    signals: tuple[str, ...] = ()
    llama_hint: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "page": self.page,
            "document_type": self.document_type,
            "confidence": round(self.confidence, 3),
            "signals": list(self.signals),
            "evidence_types": list(evidence_types_for(self.signals)),
            "llama_hint": self.llama_hint,
        }


@dataclass(frozen=True)
class BoundaryCandidate:
    """Proposed start of a new logical document at ``page``."""

    page: int
    document_type: str
    score: float
    signals: tuple[str, ...] = ()
    action: str = "auto"  # auto | verify | skip

    def as_dict(self) -> dict[str, Any]:
        return {
            "page": self.page,
            "document_type": self.document_type,
            "score": round(self.score, 3),
            "signals": list(self.signals),
            "action": self.action,
        }


@dataclass(frozen=True)
class LlamaBoundaryProposal:
    """A boundary proposal derived from LlamaSplit's segment transitions."""

    page: int
    previous_labels: tuple[str, ...] = ()
    proposed_labels: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "page": self.page,
            "previous_labels": list(self.previous_labels),
            "proposed_labels": list(self.proposed_labels),
            "source": "llama_split_segment_transition",
        }


@dataclass(frozen=True)
class SegmentClassification:
    """Classification evidence for a complete, contiguous proposed segment."""

    segment_id: str
    start_page: int
    end_page: int
    document_type: str
    confidence: float
    signals: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "start_page": self.start_page,
            "end_page": self.end_page,
            "document_type": self.document_type,
            "confidence": round(self.confidence, 3),
            "signals": list(self.signals),
        }


@dataclass(frozen=True)
class LogicalDocument:
    """Confirmed page range — physical PDF is created only after this exists."""

    document_id: str
    document_type: str
    start_page: int
    end_page: int
    confidence: float
    signals: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "type": self.document_type,
            "start_page": self.start_page,
            "end_page": self.end_page,
            "confidence": round(self.confidence, 3),
            "signals": list(self.signals),
        }


@dataclass(frozen=True)
class ReconciliationChange:
    """Internal provenance for one committed targeted page correction."""

    page: int
    old_labels: tuple[str, ...]
    new_labels: tuple[str, ...]
    evidence: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "page": self.page,
            "old_labels": list(self.old_labels),
            "new_labels": list(self.new_labels),
            "evidence": list(self.evidence),
            "evidence_types": list(evidence_types_for(self.evidence)),
        }


@dataclass(frozen=True)
class ReconciliationOperation:
    operation_id: str
    operation_type: str
    original_pages: tuple[int, ...]
    proposed_pages: tuple[int, ...]
    original_labels: tuple[str, ...]
    proposed_labels: tuple[str, ...]
    original_segment_range: tuple[int, int] | None
    proposed_segment_range: tuple[int, int] | None
    evidence: tuple[str, ...]
    classification_before: str | None
    classification_after: str | None
    validation: dict[str, Any]
    status: str
    reason: str | None = None
    pass_index: int = 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "operation_type": self.operation_type,
            "original_page_ranges": page_ranges(self.original_pages),
            "proposed_page_ranges": page_ranges(self.proposed_pages),
            "original_labels": list(self.original_labels),
            "proposed_labels": list(self.proposed_labels),
            "original_segment_range": (
                {
                    "start": self.original_segment_range[0],
                    "end": self.original_segment_range[1],
                }
                if self.original_segment_range
                else None
            ),
            "proposed_segment_range": (
                {
                    "start": self.proposed_segment_range[0],
                    "end": self.proposed_segment_range[1],
                }
                if self.proposed_segment_range
                else None
            ),
            "evidence": list(self.evidence),
            "evidence_types": list(evidence_types_for(self.evidence)),
            "classification_before": self.classification_before,
            "classification_after": self.classification_after,
            "validation": dict(self.validation),
            "status": self.status,
            "reason": self.reason,
            "pass_index": self.pass_index,
        }


@dataclass
class StructureSplitResult:
    page_units: list[PageUnit]
    classifications: list[PageClassification]
    boundaries: list[BoundaryCandidate]
    logical_documents: list[LogicalDocument]
    page_parts: PagePartMap
    duplicates: list[Any] = field(default_factory=list)
    ocr_needed_pages: list[int] = field(default_factory=list)
    # Kept internal so existing split artifact/API schemas remain unchanged.
    reconciliation_changes: list[ReconciliationChange] = field(default_factory=list)
    llama_boundary_proposals: list[LlamaBoundaryProposal] = field(default_factory=list)
    segment_classifications: list[SegmentClassification] = field(default_factory=list)
    reconciliation_operations: list[ReconciliationOperation] = field(
        default_factory=list
    )
    reconciliation_summary: dict[str, Any] = field(default_factory=dict)
    # Compact, text-free provenance; persisted only inside the additive audit.
    assignment_events: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    protected_segments: list[dict[str, Any]] = field(default_factory=list)

    def report(self) -> dict[str, Any]:
        return {
            "architecture": "structure_aware_v1",
            "page_count": len(self.page_units),
            "ocr_needed_pages": list(self.ocr_needed_pages),
            "ocr_needed_count": len(self.ocr_needed_pages),
            "classifications": [c.as_dict() for c in self.classifications],
            "boundaries": [b.as_dict() for b in self.boundaries],
            "llama_boundary_proposals": [
                item.as_dict() for item in self.llama_boundary_proposals
            ],
            "segment_classifications": [
                item.as_dict() for item in self.segment_classifications
            ],
            "reconciliation_operations": [
                item.as_dict() for item in self.reconciliation_operations
            ],
            "reconciliation_summary": dict(self.reconciliation_summary),
            "logical_documents": [d.as_dict() for d in self.logical_documents],
            "protected_segments": [dict(item) for item in self.protected_segments],
            "auto_boundaries": sum(1 for b in self.boundaries if b.action == "auto"),
            "verify_boundaries": sum(
                1 for b in self.boundaries if b.action == "verify"
            ),
        }


def _assignment_run_ranges(
    page_parts: Mapping[int, Sequence[str] | str | None], page_count: int
) -> dict[int, dict[str, int]]:
    """Contiguous same-owner ranges used to explain merges and splits."""
    ranges: dict[int, dict[str, int]] = {}
    start = 1
    while start <= page_count:
        labels = tuple(parts_on_page(page_parts.get(start)))
        end = start
        while (
            end < page_count and tuple(parts_on_page(page_parts.get(end + 1))) == labels
        ):
            end += 1
        for page in range(start, end + 1):
            ranges[page] = {"start_page": start, "end_page": end}
        start = end + 1
    return ranges


def _trace_assignment_stage(
    events: dict[int, list[dict[str, Any]]],
    stage: str,
    before: Mapping[int, Sequence[str] | str | None],
    after: Mapping[int, Sequence[str] | str | None],
    page_count: int,
    *,
    reason: str,
    evidence: Sequence[str] = (),
    status: str = "committed",
    evidence_by_page: Mapping[int, Sequence[str]] | None = None,
) -> None:
    """Record changed labels *and* neighboring range changes without page text."""
    old_ranges = _assignment_run_ranges(before, page_count)
    new_ranges = _assignment_run_ranges(after, page_count)
    for page in range(1, page_count + 1):
        old_labels = parts_on_page(before.get(page))
        new_labels = parts_on_page(after.get(page))
        if old_labels == new_labels and old_ranges[page] == new_ranges[page]:
            continue
        events.setdefault(page, []).append(
            {
                "stage": stage,
                "status": status,
                "reason": reason,
                "evidence": list((evidence_by_page or {}).get(page, evidence)),
                "from_labels": old_labels,
                "to_labels": new_labels,
                "from_range": old_ranges[page],
                "to_range": new_ranges[page],
            }
        )


def extract_page_units(
    pdf_bytes: bytes,
    *,
    source_pdf: str = "bundle.pdf",
    page_texts: Mapping[int, str] | None = None,
    page_folios: Mapping[int, str] | None = None,
    page_confidences: Mapping[int, float] | None = None,
    use_local_ocr: bool = True,
    supplied_text_source: str = "supplied",
) -> list[PageUnit]:
    """Extract immutable page units from one authoritative page-text source.

    ``page_texts`` is used by the parse-first split flow to inject LlamaParse's
    per-page markdown.  In that flow ``use_local_ocr`` is false: mixing a
    second OCR engine into the same page representation can change headings,
    table reading order, and therefore document boundaries.  The legacy local
    OCR switch remains only for controlled rollback and focused unit tests.
    """
    if not pdf_bytes:
        return []
    reader = PdfReader(io.BytesIO(pdf_bytes))
    total = len(reader.pages)
    layout = extract_split_layout(pdf_bytes)
    sparse_pages = {
        number
        for number in range(1, total + 1)
        if max(
            len(layout.get(number, ("", None, None))[0].strip()),
            len(((page_texts or {}).get(number) or "").strip()),
        )
        < _OCR_TEXT_MIN
    }
    image_pages = pages_with_large_images(pdf_bytes) if use_local_ocr else set()
    ocr_pages = sorted(sparse_pages | image_pages) if use_local_ocr else []
    ocr_texts = ocr_sparse_pages(pdf_bytes, ocr_pages) if use_local_ocr else {}
    units: list[PageUnit] = []
    parsed_index_active = False
    for number in range(1, total + 1):
        text = layout.get(number, ("", None, None))[0]
        supplied = page_texts is not None and number in page_texts
        parse_authoritative = supplied and not use_local_ocr
        if supplied:
            text = page_texts.get(number) or ""
            if supplied_text_source == "llamaparse":
                # Parse table rows before converting <br> cells into physical
                # line breaks. Once expanded, only the first row of a wrapped
                # Markdown table remains syntactically complete.
                index_rows = _llamaparse_index_rows(text)
                # A next document opens with its own heading. The same words
                # inside an Index row only list that document.
                outside_rows = "\n".join(
                    _plain_markdown_cell(line.lstrip("# "))
                    for line in text.splitlines()
                    if not (line.strip().startswith("|") and _llamaparse_index_rows(line))
                )[:1200]
                # Repair/audit rules operate on OCR-like plain text. Preserve
                # table pipes and page ordering while removing presentation
                # markup that otherwise hides headings such as
                # ``## <u>LIST OF DATES</u>`` from anchored detectors.
                text = re.sub(r"(?im)^\s{0,3}#{1,6}\s+", "", text)
                text = re.sub(r"(?i)<br\s*/?>", "\n", text)
                text = re.sub(
                    r"(?i)</?(?:u|b|i|strong|em|sup|sub|mark)\b[^>]*>",
                    "",
                    text,
                )
                text = re.sub(r"(?i)<hr\s*/?>", "", text)
                text = text.replace("**", "").replace("__", "")
                has_explicit_index_heading = any(
                    _is_index_heading_line(line)
                    for line in text[:1200].splitlines()[:12]
                )
                explicit_master_index = bool(
                    re.search(r"(?i)\bindex\s+of\s+papers\b", text[:1200])
                    or (
                        re.search(r"(?im)^\s*master\s+index\s*$", text[:1200])
                        and re.search(r"(?i)\bparticulars\b", text[:1800])
                    )
                    or (
                        has_explicit_index_heading
                        and re.search(r"(?i)particulars\s+of\s+documents", text[:1800])
                    )
                    or (
                        has_explicit_index_heading
                        and re.search(r"(?i)\bparticulars\b", text[:1800])
                        and re.search(r"(?i)\bpage\s+no\.?\b", text[:1800])
                    )
                )
                opens_next_document = bool(
                    re.search(
                        r"(?i)proforma\s+for\s+first\s+listing|"
                        r"listing\s+(?:proforma|performa)|"
                        r"advocate.?s\s+check\s*list|"
                        r"office\s+report\s+on\s+limitation|"
                        r"^\s*synopsis\b",
                        outside_rows,
                        re.IGNORECASE | re.MULTILINE,
                    )
                )
                if (
                    index_rows
                    and (parsed_index_active or explicit_master_index)
                    and (explicit_master_index or not opens_next_document)
                ):
                    text = "INDEX\nS.No. Particulars Page No.\n" + "\n".join(index_rows)
                    parsed_index_active = True
                else:
                    parsed_index_active = False
        if not parse_authoritative and not (text or "").strip():
            try:
                text = reader.pages[number - 1].extract_text() or ""
            except Exception:
                text = ""
        alt, index_table, native_folio = layout.get(number, ("", None, None))
        supplied_folio = str((page_folios or {}).get(number) or "").strip()
        folio = supplied_folio or native_folio
        # Some PDFs use a broken character map for digits.  The upstream text
        # can then be longer than the layout extraction but contain C0 control
        # bytes where the visible date is printed (for example
        # ``Dated:\x15\x14.\x13\x14.202\x19``).  Prefer the clean layout text in
        # that case; length alone would preserve the corrupt/wrong date.
        if not parse_authoritative and (
            len(alt.strip()) > len((text or "").strip())
            or (
                _SUSPICIOUS_CONTROL_RE.search(text or "")
                and not _SUSPICIOUS_CONTROL_RE.search(alt)
                and len(alt.strip()) >= len((text or "").strip()) * 0.5
            )
        ):
            text = alt
        native_text = (text or "").strip()
        ocr_text = ocr_texts.get(number, "").strip()
        if ocr_text:
            native_stamp = annexure_label_from_text(text)
            ocr_stamp = annexure_label_from_text(ocr_text)
            native_anchor = _outer_anchor_label(text)
            ocr_anchor = _outer_anchor_label(ocr_text)
            # Scanned Index tables can have a stale/native text layer that
            # reads every column vertically.  OCR is only slightly longer in
            # that case, but it restores serial-numbered rows and their page
            # spans. Prefer that row-shaped OCR so the Index can drive ranges.
            native_index_rows = len(re.findall(r"(?m)^\s*\d{1,3}[.)|]\s+", text))
            ocr_index_rows = len(re.findall(r"(?m)^\s*\d{1,3}[.)|]\s+", ocr_text))
            ocr_index_spans = len(
                re.findall(
                    r"(?i)(?<![A-Za-z0-9])(?:A\d{1,2}|[A-Z]{1,2}|\d{1,4})"
                    r"\s*[-–—]\s*(?:A\d{1,2}|[A-Z]{1,2}|\d{1,4})(?![A-Za-z0-9])",
                    ocr_text,
                )
            )
            ocr_has_better_index = bool(
                re.search(r"(?mi)^\s*index\s*$", ocr_text)
                and "particulars" in ocr_text.casefold()
                and ocr_index_rows >= 3
                and ocr_index_spans >= 3
                and ocr_index_rows > native_index_rows
            )
            if ocr_has_better_index:
                text = ocr_text
            elif len(ocr_text) > len(text.strip()) * 1.15:
                text = (text.rstrip() + "\n" if native_stamp else "") + ocr_text
            elif (ocr_stamp and not native_stamp) or (ocr_anchor and not native_anchor):
                # Preserve exact born-digital text while making a heading that
                # exists only inside the inserted scan visible to repair.
                text = ocr_text + "\n" + text.lstrip()
        if index_table and not parse_authoritative:
            text = index_table
        elif (
            folio
            and (supplied_folio or not parse_authoritative)
            and text.rstrip().splitlines()[-1:] != [folio]
        ):
            # Put the geometrically verified margin folio last for repair's
            # text-only reader; stamps and body text keep their full content.
            text = text.rstrip() + "\n" + folio
        stripped = (text or "").strip()
        requires_ocr = len(stripped) < _OCR_TEXT_MIN
        extraction_method = (
            supplied_text_source
            if supplied and not use_local_ocr
            else "native+ocr"
            if native_text and ocr_text
            else "ocr"
            if ocr_text
            else "native"
            if native_text
            else "unavailable"
        )
        text_quality = (
            "empty" if not stripped else "sparse" if requires_ocr else "usable"
        )
        parse_confidence = (page_confidences or {}).get(number)
        if (
            text_quality == "usable"
            and parse_confidence is not None
            and parse_confidence < 0.5
        ):
            text_quality = "low_confidence"
        lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
        header = "\n".join(lines[:3])
        footer = "\n".join(lines[-2:]) if len(lines) > 3 else ""
        headings = tuple(
            line[:180]
            for line in lines[:12]
            if _CENTERED_TITLE_RE.search(line)
            or line.isupper()
            and 4 <= len(line) <= 100
        )[:5]
        paragraph_starts = tuple(
            match.group(0)[:80]
            for line in lines
            if (
                match := re.match(
                    r"\s*(?:\(?\d{1,3}[.)]|[a-z][.)]|\([a-z]\))\s+",
                    line,
                    re.IGNORECASE,
                )
            )
        )[:12]
        lower_text = stripped.casefold()
        signature_detected = bool(
            re.search(r"\b(?:signed|signature|deponent|advocate|aor)\b", lower_text)
            and re.search(r"\b(?:place|dated|date|deponent|advocate|aor)\b", lower_text)
        )
        closing_match = re.search(
            r"(?i)\b(prayer|wherefore|verification|solemnly affirmed|sworn|deponent)\b",
            stripped[-900:],
        )
        # Boundary evidence must contain only a verified physical Annexure
        # stamp. Index rows and List-of-Dates prose routinely cite Annexure
        # names and previously received the highest boundary priority merely
        # because this scan searched the entire page.
        annexure_label = annexure_label_from_text(text)
        annexure_labels = (annexure_label,) if annexure_label else ()
        layout_fingerprint = tuple(
            name
            for name, pattern in (
                ("table", r"\S.{0,60}\s{2,}\S"),
                ("numbered_paragraphs", r"(?m)^\s*\(?\d{1,3}[.)]"),
                ("signature_block", r"(?i)\b(?:signature|signed|deponent)\b"),
                ("all_caps_heading", r"(?m)^\s*[A-Z][A-Z .,/()'-]{5,}$"),
            )
            if re.search(pattern, stripped)
        )
        printed = folio
        if not printed and lines and re.fullmatch(r"\d{1,4}[A-Za-z]?", lines[-1]):
            printed = lines[-1]
        units.append(
            PageUnit(
                pdf_page=number,
                text=text or "",
                requires_ocr=requires_ocr,
                char_count=len(stripped),
                printed_page=printed,
                header=header,
                footer=footer,
                source_pdf=source_pdf,
                native_text=native_text,
                ocr_text=ocr_text,
                extraction_method=extraction_method,
                text_quality=text_quality,
                parse_confidence=parse_confidence,
                headings=headings,
                paragraph_starts=paragraph_starts,
                sentence_continues_previous=bool(
                    number > 1
                    and stripped
                    and not re.match(r"\s*(?:[A-Z][A-Z\s]{5,}|\d+[.)])", stripped)
                    and not re.search(
                        r"[.!?][\"')\]]?\s*$", (units[-1].text or "").strip()
                    )
                ),
                paragraph_continues_previous=bool(
                    number > 1 and stripped and not paragraph_starts and not headings
                ),
                signature_detected=signature_detected,
                closing_section=closing_match.group(1).casefold()
                if closing_match
                else None,
                annexure_labels=annexure_labels,
                layout_fingerprint=layout_fingerprint,
            )
        )
    return units


def _normalize_taxonomy(label: str | None) -> str:
    if not label:
        return "other"
    name = normalize_part_name(label)
    if name in DOCUMENT_TYPES:
        return name
    family = family_split_name(name)
    if family == ANNEXURE_FAMILY:
        return name if name.startswith("Annexure") else "Annexure P-1"
    if family == "Application":
        return name if name.startswith("Application") else "Application 1"
    if name == MAIN_PETITION_PART:
        return MAIN_PETITION_PART
    return name or "other"


def classify_page(
    unit: PageUnit,
    *,
    llama_hint: str | None = None,
) -> PageClassification:
    """Stage A — cheap per-page classification with confidence."""
    text = unit.text or ""
    signals: list[str] = []
    score = 0.0
    doc_type = "other"

    if unit.requires_ocr and not text.strip():
        if llama_hint:
            return PageClassification(
                page=unit.pdf_page,
                document_type=_normalize_taxonomy(llama_hint),
                confidence=0.55,
                signals=("ocr_needed", "llama_hint"),
                llama_hint=llama_hint,
            )
        return PageClassification(
            page=unit.pdf_page,
            document_type="other",
            confidence=0.2,
            signals=("ocr_needed", "empty_text"),
            llama_hint=llama_hint,
        )

    normalized_hint = _normalize_taxonomy(llama_hint)
    registry_notice_without_rop_identity = bool(
        _looks_like_court_notice_or_rop(text)
        and not _has_explicit_record_of_proceedings_identity(text)
    )
    outer_anchor = _outer_anchor_label(text)
    unmapped_heading = (
        _explicit_unmapped_document_heading(text) if outer_anchor is None else None
    )
    # A continued Index page can contain many strings such as "Annexure P-7".
    # Those are inventory references, not outer-document stamps.  LlamaParse's
    # complete-segment owner plus table structure is stronger evidence than a
    # page-local Annexure regex, so preserve the Index owner before inspecting
    # individual labels in its rows.
    # ``FILING INDEX`` is this catalogue's Filing Memo, not the master
    # paper-book Index.  Resolve that exact outer form before preserving a
    # model Index hint; otherwise Llama agreement protects the broader label
    # and the deterministic Filing Memo correction can never be committed.
    if unmapped_heading:
        # A strong title outside the controlled taxonomy must remain Other;
        # never coerce a future document type into the closest known slot.
        doc_type = "other"
        score = 0.95
        signals.append("unmapped_document_heading")
    elif registry_notice_without_rop_identity:
        # Service/Registry notices contain an SCI caption, hearing language,
        # delivery mode and an Assistant Registrar signature.  Those are
        # useful exclusion cues, but they do not make the sheet a Record of
        # Proceedings or an Application.  Keep it unclassified so the final
        # slicer routes it to Unidentified when no Notice slot exists.
        doc_type = "other"
        score = 0.9
        signals.extend(("registry_notice", "explicit_rop_identity_absent"))
    elif outer_anchor == "Filing Memo":
        doc_type = "Filing Memo"
        score = 0.95
        signals.extend(("outer_anchor", "filing_inventory"))
    elif (
        normalized_hint == "Index" and _looks_like_index_continuation(text)
    ) or _looks_like_continued_index_inventory(unit):
        # Do not require the Llama hint to arrive before protecting an obvious
        # continued Index table.  Local classification and reconciliation are
        # separate stages; without this independent guard a row such as
        # ``18. Annexure P-7 ... 54-56`` can be promoted to an outer Annexure
        # opening and split the already-correct Index range.  An actual outer
        # annexure page does not present as a continued multi-row table.
        doc_type = "Index"
        score = 0.92
        signals.append("index_continuation")
    elif mark_label := annexure_label_from_text(text):
        doc_type = mark_label
        score = 0.95
        signals.append("annexure_stamp")
    else:
        anchor = outer_anchor
        if anchor == "Application 1" and not page_starts_application(text):
            # IA body/prayer language identifies the document family, not a
            # new outer opening. Treating it as an outer_anchor protects a
            # false Llama boundary before a captionless continuation page.
            doc_type = anchor
            score = 0.65
            signals.append("application_body")
        elif anchor:
            doc_type = anchor
            score = 0.88
            signals.append("outer_anchor")
            if _CENTERED_TITLE_RE.search(_heading_window(text, lines=8)):
                score = min(0.97, score + 0.07)
                signals.append("centered_title")
        elif _looks_like_sci_main_petition(text):
            doc_type = MAIN_PETITION_PART
            score = 0.9
            signals.append("form28_lookalike")
        elif page_starts_application(text) and not _is_lower_court_caption(text):
            doc_type = "Application 1"
            score = 0.85
            signals.append("application_start")
        elif _is_near_blank_page(text):
            doc_type = "other"
            score = 0.35
            signals.append("near_blank")
        elif llama_hint:
            doc_type = _normalize_taxonomy(llama_hint)
            score = 0.5
            signals.append("llama_hint_only")
        else:
            doc_type = "other"
            score = 0.25
            signals.append("no_strong_cue")

    if llama_hint:
        hint = _normalize_taxonomy(llama_hint)
        if registry_notice_without_rop_identity and hint == "Record of Proceedings":
            # A broad Llama boundary label cannot override the absence of the
            # defining RoP heading/order-sheet structure on a Registry notice.
            signals.append("llama_rop_rejected")
        elif unmapped_heading and hint != "other":
            signals.append("llama_known_label_rejected")
        elif hint == _normalize_taxonomy(doc_type):
            score = min(0.99, score + 0.05)
            signals.append("llama_agree")
        elif doc_type == "other" and hint != "other":
            doc_type = hint
            score = max(score, 0.58)
            signals.append("llama_fill")
        elif score < 0.7 and hint != "other":
            # Weak local cue — keep local type but note disagreement.
            signals.append(f"llama_disagree:{hint}")

    return PageClassification(
        page=unit.pdf_page,
        document_type=_normalize_taxonomy(doc_type),
        confidence=round(min(0.99, score), 3),
        signals=tuple(signals),
        llama_hint=llama_hint,
    )


def classify_pages(
    units: Sequence[PageUnit],
    *,
    llama_page_parts: PagePartMap
    | Mapping[int, Sequence[str] | str | None]
    | None = None,
) -> list[PageClassification]:
    hints: dict[int, str] = {}
    if llama_page_parts:
        for page, names in llama_page_parts.items():
            parts = parts_on_page(names)
            if parts:
                hints[int(page)] = parts[0]
    return [classify_page(unit, llama_hint=hints.get(unit.pdf_page)) for unit in units]


def propose_llama_boundaries(
    llama_page_parts: PagePartMap | Mapping[int, Sequence[str] | str | None] | None,
    *,
    page_count: int,
) -> list[LlamaBoundaryProposal]:
    """Record LlamaSplit segment transitions before local classification runs.

    These are proposals, not final ownership decisions. Missing/unclassified
    pages are represented as empty labels so a gap cannot hide a transition.
    """
    if page_count < 1:
        return []
    labels_by_page = {
        page: tuple(parts_on_page((llama_page_parts or {}).get(page)))
        for page in range(1, page_count + 1)
    }
    proposals: list[LlamaBoundaryProposal] = []
    previous: tuple[str, ...] | None = None
    for page in range(1, page_count + 1):
        labels = labels_by_page[page]
        if page == 1 or labels != previous:
            proposals.append(
                LlamaBoundaryProposal(
                    page=page,
                    previous_labels=previous or (),
                    proposed_labels=labels,
                )
            )
        previous = labels
    return proposals


def classify_complete_segments(
    page_parts: Mapping[int, Sequence[str] | str | None],
    units: Sequence[PageUnit],
) -> list[SegmentClassification]:
    """Classify each complete contiguous assigned segment from its full text."""
    units_by_page = {unit.pdf_page: unit for unit in units}
    pages = sorted(page_parts)
    result: list[SegmentClassification] = []
    index = 0
    number = 0
    while index < len(pages):
        start = pages[index]
        labels = tuple(parts_on_page(page_parts.get(start)))
        end_index = index
        while end_index + 1 < len(pages):
            next_page = pages[end_index + 1]
            if next_page != pages[end_index] + 1:
                break
            if tuple(parts_on_page(page_parts.get(next_page))) != labels:
                break
            end_index += 1
        end = pages[end_index]
        text = "\n".join(
            units_by_page[page].text
            for page in range(start, end + 1)
            if page in units_by_page
        )
        evidence = classify_page(PageUnit(pdf_page=start, text=text))
        number += 1
        result.append(
            SegmentClassification(
                segment_id=f"segment_{number:04d}",
                start_page=start,
                end_page=end,
                document_type=evidence.document_type,
                confidence=evidence.confidence,
                signals=evidence.signals,
            )
        )
        index = end_index + 1
    return result


def _boundary_score(
    prev: PageClassification | None,
    curr: PageClassification,
    unit: PageUnit,
    prev_unit: PageUnit | None,
) -> tuple[float, list[str]]:
    """Multi-signal boundary score for starting a new doc at ``curr.page``."""
    if prev is None:
        return 1.0, ["document_start"]

    score = 0.0
    signals: list[str] = []
    prev_type = _normalize_taxonomy(prev.document_type)
    curr_type = _normalize_taxonomy(curr.document_type)

    if curr_type != prev_type and curr_type != "other":
        score += 0.35
        signals.append("heading_change")
    if curr.confidence >= 0.85 and curr_type != "other":
        score += 0.30
        signals.append("strong_classification")
    if "annexure_stamp" in curr.signals or _ANNEXURE_HEADING_RE.search(
        _heading_window(unit.text, lines=10)
    ):
        score += 0.20
        signals.append("annexure_marker")
    if "centered_title" in curr.signals or _CENTERED_TITLE_RE.search(
        _heading_window(unit.text, lines=6)
    ):
        score += 0.15
        signals.append("layout_title")
    if prev_unit and unit.requires_ocr != prev_unit.requires_ocr:
        score += 0.05
        signals.append("ocr_transition")
    if prev_unit and unit.printed_page and prev_unit.printed_page:
        try:
            if int(unit.printed_page) < int(prev_unit.printed_page):
                score += 0.05
                signals.append("page_number_reset")
        except ValueError:
            pass
    # Continuation of same type is not a boundary.
    if curr_type == prev_type and curr_type != "other":
        score = min(score, 0.35)
        signals.append("same_type_continuation")
    # Weak "other" after a labeled page — do not split.
    if curr_type == "other" and prev_type != "other":
        score = min(score, 0.4)
        signals.append("weak_other")
    return score, signals


def detect_boundaries(
    classifications: Sequence[PageClassification],
    units: Sequence[PageUnit],
    *,
    llama_boundary_proposals: Sequence[LlamaBoundaryProposal] = (),
) -> list[BoundaryCandidate]:
    """Stage B — candidate boundaries with auto / verify / skip actions."""
    by_page = {unit.pdf_page: unit for unit in units}
    llama_pages = {item.page for item in llama_boundary_proposals}
    boundaries: list[BoundaryCandidate] = []
    prev: PageClassification | None = None
    prev_unit: PageUnit | None = None
    for curr in classifications:
        unit = by_page.get(curr.page) or PageUnit(pdf_page=curr.page, text="")
        score, signals = _boundary_score(prev, curr, unit, prev_unit)
        if curr.page in llama_pages and prev is not None:
            score = min(1.0, score + 0.15)
            signals.append("llama_segment_transition")
        if prev is None or score >= _AUTO_SPLIT_THRESHOLD:
            action = "auto"
        elif score >= _VERIFY_THRESHOLD:
            action = "verify"
        else:
            action = "skip"
        if action != "skip" or prev is None:
            boundaries.append(
                BoundaryCandidate(
                    page=curr.page,
                    document_type=curr.document_type
                    if curr.document_type != "other"
                    else (prev.document_type if prev else "other"),
                    score=score,
                    signals=tuple(signals),
                    action=action if prev is not None else "auto",
                )
            )
        prev = curr
        prev_unit = unit
    return boundaries


def _resolve_page_labels(
    classifications: Sequence[PageClassification],
    boundaries: Sequence[BoundaryCandidate],
) -> dict[int, str]:
    """Assign each page a document type from accepted boundaries + carry."""
    starts = {
        b.page: b.document_type
        for b in boundaries
        if b.action in {"auto", "verify"} and b.document_type != "other"
    }
    # Prefer high-confidence page classifications at boundary pages.
    for c in classifications:
        if c.page in starts and c.confidence >= 0.8 and c.document_type != "other":
            starts[c.page] = c.document_type

    short_slots = {
        "Affidavit",
        "AOR's Declaration",
        "AOR's Certificate",
        "Filing Memo",
        "Memo of Parties",
        "Cover Page",
        "Office Report on Limitation",
        "Custody Certificate",
    }

    labels: dict[int, str] = {}
    current: str | None = None
    for c in classifications:
        if c.page in starts:
            current = starts[c.page]
        elif (
            c.document_type != "other"
            and c.confidence >= 0.85
            and (
                current is None
                or family_split_name(c.document_type)
                != family_split_name(current or "")
            )
        ):
            # Strong mid-run cue (e.g. Annexure stamp) opens a new label.
            current = c.document_type

        if current and current in short_slots:
            # Affidavit / AOR / Filing Memo are typically 1–2 pages — do not
            # paint subsequent unlabeled annexure body as the same slot.
            if c.document_type == current and c.confidence >= 0.7:
                labels[c.page] = current
            elif c.page in starts and starts[c.page] == current:
                labels[c.page] = current
                current = None
            else:
                current = None
            continue

        if current and current != "other":
            if (
                c.document_type != "other"
                and c.confidence >= 0.9
                and family_split_name(c.document_type) == family_split_name(current)
            ):
                current = c.document_type
            labels[c.page] = current
        elif c.document_type != "other" and c.confidence >= 0.7:
            labels[c.page] = c.document_type
            current = c.document_type
    return labels


def build_logical_documents(
    page_labels: Mapping[int, str],
    classifications: Sequence[PageClassification],
) -> list[LogicalDocument]:
    """Collapse labeled pages into contiguous logical documents."""
    if not page_labels:
        return []
    conf_by_page = {c.page: c.confidence for c in classifications}
    sig_by_page = {c.page: c.signals for c in classifications}
    pages = sorted(page_labels)
    docs: list[LogicalDocument] = []
    run_start = pages[0]
    run_type = page_labels[pages[0]]
    prev = pages[0]
    seq = 0

    def _flush(start: int, end: int, doc_type: str) -> None:
        nonlocal seq
        if end < start:
            return
        seq += 1
        confs = [conf_by_page.get(p, 0.5) for p in range(start, end + 1)]
        signals: list[str] = []
        for p in range(start, min(start + 3, end + 1)):
            signals.extend(sig_by_page.get(p, ()))
        docs.append(
            LogicalDocument(
                document_id=f"doc_{seq:03d}",
                document_type=doc_type,
                start_page=start,
                end_page=end,
                confidence=sum(confs) / max(len(confs), 1),
                signals=tuple(dict.fromkeys(signals)),
            )
        )

    for page in pages[1:]:
        label = page_labels[page]
        if label != run_type or page != prev + 1:
            _flush(run_start, prev, run_type)
            run_start = page
            run_type = label
        prev = page
    _flush(run_start, prev, run_type)
    return docs


def logical_documents_to_page_parts(
    documents: Sequence[LogicalDocument],
) -> PagePartMap:
    page_parts: PagePartMap = {}
    for doc in documents:
        if doc.document_type in {"other", ""}:
            continue
        for page in range(doc.start_page, doc.end_page + 1):
            page_parts[page] = [doc.document_type]
    return page_parts


_STRONG_RECONCILIATION_SIGNALS = frozenset(
    {
        "annexure_stamp",
        "outer_anchor",
        "form28_lookalike",
        "centered_title",
        "application_start",
    }
)
_UNIDENTIFIED_LABELS = frozenset(
    {"Undefined", "Unidentified", "uncategorized", "other"}
)


def _copy_page_parts(
    page_parts: Mapping[int, Sequence[str] | str | None],
) -> PagePartMap:
    copied: PagePartMap = {}
    for page, names in page_parts.items():
        labels = parts_on_page(names)
        if labels:
            copied[int(page)] = list(labels)
    return copied


def _same_document_type(left: str, right: str) -> bool:
    """Compare canonical types without equating different numbered exhibits."""
    if left == right:
        return True
    left_family = family_split_name(left)
    right_family = family_split_name(right)
    if left_family != right_family:
        return False
    return left_family not in {ANNEXURE_FAMILY, "Application"}


def _labels_match_type(labels: Sequence[str], document_type: str) -> bool:
    return any(_same_document_type(label, document_type) for label in labels)


_DIRECT_DOCUMENT_START_SIGNALS = frozenset(
    {
        "annexure_stamp",
        "outer_anchor",
        "form28_lookalike",
        "application_start",
    }
)


def _classification_opens_labels(
    classification: PageClassification | None,
    labels: Sequence[str],
) -> bool:
    """Return whether this page independently opens ``labels``.

    A Llama segment transition is deliberately not sufficient here.  The page
    itself must carry a document-start cue.  This prevents a continuation page
    from leaving its current document merely because its body text resembles a
    different configured category.

    Generic ``Annexures`` / ``Application`` labels are allowed to match a
    numbered local opening in the same family.  Different numbered annexures
    and applications are never treated as the same identity.
    """
    if classification is None or classification.confidence < 0.85:
        return False
    if not (set(classification.signals) & _DIRECT_DOCUMENT_START_SIGNALS):
        return False
    if _labels_match_type(labels, classification.document_type):
        return True
    classified_family = family_split_name(classification.document_type)
    return any(
        label in {ANNEXURE_FAMILY, "Application", "Applications"}
        and family_split_name(label) == classified_family
        for label in labels
    )


def _stabilize_document_continuity(
    page_parts: PagePartMap,
    classifications: Sequence[PageClassification],
    *,
    authoritative_boundary_pages: Sequence[int] = (),
) -> PagePartMap:
    """Reject unsupported page-by-page label changes inside an open document.

    The first independently headed page opens a document state.  Its following
    assigned pages keep that owner until another page independently proves a
    new document start.  Index/folio reconciliation and the existing repair
    pipeline can still replace these ranges later when they have stronger
    evidence.

    This rule is document-type agnostic: it protects annexures, applications,
    petitions, judgments and front/back-matter documents alike.  It does not
    infer an ending from phrases such as ``True Copy`` because those phrases
    are optional, OCR-sensitive and also occur inside reproduced records.
    """
    updated = _copy_page_parts(page_parts)
    by_page = {item.page: item for item in classifications}
    authoritative_starts = {int(page) for page in authoritative_boundary_pages}
    active_labels: tuple[str, ...] = ()
    active_has_opening = False
    previous_page: int | None = None
    first_page = min(updated, default=0)
    last_page = max(updated, default=0)

    # Walk the physical page sequence, not only pages which Llama assigned.
    # Otherwise one omitted continuation page resets the state and the next
    # weak page-level guess can open a false document.  Unassigned pages after
    # a verified opening inherit that owner until a verified next heading.
    for page in range(first_page, last_page + 1):
        labels = tuple(parts_on_page(updated.get(page)))
        if not labels:
            if active_has_opening and active_labels:
                updated[page] = list(active_labels)
            previous_page = page
            continue

        if previous_page is None or page != previous_page + 1:
            active_labels = labels
            active_has_opening = _classification_opens_labels(by_page.get(page), labels)
            previous_page = page
            continue

        if labels == active_labels:
            active_has_opening = active_has_opening or _classification_opens_labels(
                by_page.get(page), labels
            )
            previous_page = page
            continue

        if page in authoritative_starts:
            # The dedicated boundary pass has already established a new
            # physical document here. Classification may name that complete
            # range, but page-level semantic cues must not erase the boundary.
            active_labels = labels
            active_has_opening = _classification_opens_labels(by_page.get(page), labels)
            previous_page = page
            continue

        classification = by_page.get(page)
        candidate_has_opening = _classification_opens_labels(classification, labels)
        structurally_distinct_opening = bool(
            classification
            and classification.confidence >= 0.85
            and (
                set(classification.signals) & {"application_start", "annexure_stamp"}
                or (
                    "outer_anchor" in classification.signals
                    and family_split_name(classification.document_type) == "Application"
                )
            )
        )
        if (
            candidate_has_opening
            or structurally_distinct_opening
            or not active_has_opening
        ):
            # A verified heading starts the next document.  When neither side
            # has a verified heading, retain Llama's proposal and leave it for
            # audit/review rather than inventing continuity.
            active_labels = labels
            active_has_opening = candidate_has_opening or structurally_distinct_opening
        else:
            # Both owners came from the Llama page map. Absence of a second
            # local heading is not evidence that Llama's transition is wrong:
            # continuation pages and one-page court documents often have no
            # independently classifiable opening. Preserve the proposed Llama
            # owner and let guarded reconciliation adjudicate any conflict.
            active_labels = labels
            active_has_opening = False
        previous_page = page

    return updated


def _segment_classification_supports_labels(
    segment: SegmentClassification, labels: Sequence[str]
) -> bool:
    if _labels_match_type(labels, segment.document_type):
        return True
    return bool(
        segment.document_type == "Application 1"
        and set(segment.signals) & {"outer_anchor", "application_start"}
        and any(family_split_name(label) == "Application" for label in labels)
    )


def _index_supported_map(
    baseline: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Build only the deterministic master-Index/folio reconciliation map."""
    indexed = _restore_master_volume_sections(baseline, page_text, page_count)
    indexed = _restore_index_bridge_pages(indexed, page_text)
    indexed = _apply_indexed_outer_document_ranges(indexed, page_text, page_count)
    indexed = _apply_indexed_annexure_ranges(indexed, page_text, page_count)
    indexed = _apply_cited_annexure_ranges(indexed, page_text, page_count)
    return indexed


def _confirmed_application_continuation(
    page: int,
    old: Sequence[str],
    new: Sequence[str],
    current: PagePartMap,
    page_text: Mapping[int, str],
) -> bool:
    """Permit correcting a false IA boundary only with physical continuity.

    A preceding application assignment, consecutive printed folios and a
    body/prayer opening establish continuation. A fresh application caption,
    another outer heading or missing folio evidence leaves the model boundary
    for human review rather than merging two possible applications.
    """
    if (
        page <= 1
        or len(old) != 1
        or len(new) != 1
        or old == new
        or any(family_split_name(label) != "Application" for label in (*old, *new))
        or tuple(parts_on_page(current.get(page - 1))) != tuple(new)
    ):
        return False
    text = page_text.get(page, "")
    previous = page_text.get(page - 1, "")
    if (
        not text.strip()
        or page_starts_application(text)
        or annexure_label_from_text(text)
        or _is_lower_court_caption(text)
        or _looks_like_sci_main_petition(text)
        or _outer_anchor_label(text) not in {None, "Application 1"}
    ):
        return False
    prior_folio = _printed_folio(previous)
    folio = _printed_folio(text)
    if not (
        prior_folio
        and folio
        and prior_folio[0] == folio[0] == "number"
        and folio[1] == prior_folio[1] + 1
    ):
        return False
    return bool(
        re.search(
            r"(?mi)^\s*(?:(?:[2-9]|\d{2,3})[.)]\s+|PRAYER\b|FILED\s+BY\b|"
            r"VERIFICATION\b|AND\s+FOR\s+THIS\s+ACT\b)",
            text,
        )
    )


def validate_reconciliation_page_map(
    page_parts: Mapping[int, Sequence[str] | str | None], *, page_count: int
) -> dict[str, Any]:
    """Validate map structure independently of legal-document semantics.

    Unlabelled in-range source pages are represented by the downstream
    ``Unidentified`` output slot; they are not silently dropped.
    """
    normalized_pages: list[int] = []
    invalid: list[Any] = []
    for raw_page in page_parts:
        try:
            page = int(raw_page)
        except (TypeError, ValueError):
            invalid.append(raw_page)
            continue
        normalized_pages.append(page)
        if not 1 <= page <= page_count:
            invalid.append(page)
    multi_owned = sorted(
        int(page)
        for page, labels in page_parts.items()
        if str(page).isdigit() and len(parts_on_page(labels)) > 1
    )
    missing_labels = sorted(set(range(1, page_count + 1)) - set(normalized_pages))
    return {
        # A single physical page may intentionally carry a combined page label
        # that maps to one combined upload slot. Exact slot ownership is
        # verified after slicing by validate_sliced_page_ownership.
        "valid": not invalid,
        "source_page_count": page_count,
        "invalid_pages": invalid,
        "multiple_label_pages": multi_owned,
        "unlabelled_pages_routed_to_unidentified": missing_labels,
        "single_physical_owner": not invalid,
        "combined_labels_require_slot_validation": bool(multi_owned),
    }


def _operation_type_for_page(
    page: int,
    old: tuple[str, ...],
    new: tuple[str, ...],
    before: Mapping[int, Sequence[str] | str | None],
    after: Mapping[int, Sequence[str] | str | None],
    unit: PageUnit | None = None,
) -> str:
    if not old or all(label in _UNIDENTIFIED_LABELS for label in old):
        return "relabel_segment"
    left_old = tuple(parts_on_page(before.get(page - 1))) if page > 1 else ()
    right_old = tuple(parts_on_page(before.get(page + 1)))
    left_new = tuple(parts_on_page(after.get(page - 1))) if page > 1 else ()
    right_new = tuple(parts_on_page(after.get(page + 1)))
    if old and new and new != old and (left_old == old or right_old == old):
        return "split_segment"
    if unit and (
        unit.sentence_continues_previous
        or unit.paragraph_continues_previous
        or unit.signature_detected
        or unit.closing_section
    ):
        return "boundary_adjustment"
    if old and new and old != new and (left_new == new or right_new == new):
        return "merge_segments"
    if old and new and old != new:
        return "boundary_adjustment"
    return "relabel_segment"


def _contiguous_segment_range(
    page: int,
    page_parts: Mapping[int, Sequence[str] | str | None],
    labels: Sequence[str],
    *,
    page_count: int,
) -> tuple[int, int] | None:
    if not labels or tuple(parts_on_page(page_parts.get(page))) != tuple(labels):
        return None
    start = page
    end = page
    while start > 1 and tuple(parts_on_page(page_parts.get(start - 1))) == tuple(
        labels
    ):
        start -= 1
    while end < page_count and tuple(parts_on_page(page_parts.get(end + 1))) == tuple(
        labels
    ):
        end += 1
    return start, end


def _record_reconciliation_state(state: str, seen_states: set[str]) -> bool:
    """Return False for a repeated page map, which stops oscillating repairs."""
    if state in seen_states:
        return False
    seen_states.add(state)
    return True


def reconcile_compiled_split(
    baseline: PagePartMap,
    proposed: PagePartMap,
    classifications: Sequence[PageClassification],
    page_text: Mapping[int, str],
    *,
    page_count: int,
    operation_log: list[ReconciliationOperation] | None = None,
    max_iterations: int = 3,
    max_model_calls: int = 0,
    proposal_generator: Callable[[PagePartMap, int], PagePartMap] | None = None,
    page_units: Sequence[PageUnit] = (),
    authoritative_boundary_pages: Sequence[int] = (),
    include_index_evidence: bool = True,
    proposal_evidence: Sequence[str] = (),
    proposal_evidence_by_page: Mapping[int, Sequence[str]] | None = None,
    protected_segments: Sequence[Mapping[str, Any]] = (),
) -> tuple[PagePartMap, list[ReconciliationChange]]:
    """Apply repair proposals only to missing or strongly evidenced ranges.

    ``baseline`` is the immutable Llama result plus anchors for pages Llama did
    not label. ``proposed`` may be produced by the legacy repair pipeline, but
    disagreement alone is not authority to overwrite Llama.  A proposal is
    committed only for an unassigned/ambiguous page, an Index+folio-supported
    page, or a continuous proposed span with a verified outer opening.
    """
    original = _copy_page_parts(baseline)
    candidate = _copy_page_parts(proposed)
    operations = operation_log if operation_log is not None else []
    before_validation = validate_reconciliation_page_map(
        original, page_count=page_count
    )
    candidate_validation = validate_reconciliation_page_map(
        candidate, page_count=page_count
    )
    if not before_validation["valid"] or not candidate_validation["valid"]:
        operations.append(
            ReconciliationOperation(
                operation_id="reconcile-0001",
                operation_type="global_candidate_map",
                original_pages=tuple(sorted(original)),
                proposed_pages=tuple(sorted(candidate)),
                original_labels=tuple(
                    sorted({label for labels in original.values() for label in labels})
                ),
                proposed_labels=tuple(
                    sorted({label for labels in candidate.values() for label in labels})
                ),
                original_segment_range=None,
                proposed_segment_range=None,
                evidence=("complete_map_preflight",),
                classification_before=None,
                classification_after=None,
                validation={
                    "before": before_validation,
                    "proposed": candidate_validation,
                },
                status="rejected",
                reason="Page map failed structural preflight; no correction applied",
            )
        )
        return original, []
    result = _copy_page_parts(original)
    changes: list[ReconciliationChange] = []

    strong_by_page = {
        item.page: item
        for item in classifications
        if item.confidence >= 0.85
        and item.document_type != "other"
        and set(item.signals) & _STRONG_RECONCILIATION_SIGNALS
    }
    units_by_page = {unit.pdf_page: unit for unit in page_units}
    authoritative_starts = {int(page) for page in authoritative_boundary_pages}
    protected_by_page: dict[int, Mapping[str, Any]] = {}
    for segment in protected_segments:
        if not bool(segment.get("protected")):
            continue
        start = int(segment.get("start_page") or 0)
        end = int(segment.get("end_page") or 0)
        if start < 1 or end < start or end > page_count:
            continue
        for protected_page in range(start, end + 1):
            protected_by_page[protected_page] = segment

    def classification_supports_labels(
        item: PageClassification, labels: Sequence[str]
    ) -> bool:
        # Heading classification uses Application 1 as a taxonomy placeholder;
        # it has no knowledge of this opening's order in the complete filing.
        # Let that real opening support a repaired Application 2+ span, while
        # retaining any explicit numbered identity already supplied by Llama.
        if item.document_type == "Application 1" and set(item.signals) & {
            "outer_anchor",
            "application_start",
        }:
            if not page_starts_application(page_text.get(item.page, "")):
                return False
            seeded_identities = {
                name
                for name in parts_on_page(result.get(item.page))
                if re.fullmatch(r"Application \d+", name)
            }
            return any(
                family_split_name(label) == "Application"
                and (not seeded_identities or label in seeded_identities)
                for label in labels
            )
        return _labels_match_type(labels, item.document_type)

    def segment_has_supported_opening(page: int, labels: Sequence[str]) -> bool:
        """Whether the current owner is a coherent, directly opened segment.

        An Index range is useful evidence, but page-number namespaces are often
        repeated inside compiled filings.  Once a Llama-owned segment begins
        with a matching petition/document opening, a bare folio collision must
        not carve pages out of its interior.
        """
        segment_range = _contiguous_segment_range(
            page, result, labels, page_count=page_count
        )
        if not segment_range:
            return False
        opening = strong_by_page.get(segment_range[0])
        return bool(opening and classification_supports_labels(opening, labels))

    seen_states = {repr(sorted((p, tuple(v)) for p, v in result.items()))}
    iteration_limit = max(1, min(int(max_iterations), 3))
    operation_limit = 500
    iteration = 0
    model_call_budget = max(0, min(int(max_model_calls), 1))
    model_calls = 0
    stop_reason = "no_further_supported_mutations"
    for pass_number in range(1, iteration_limit + 1):
        iteration = pass_number
        pass_input = _copy_page_parts(result)
        # The master Index itself can be mislabeled by Llama (often as a Cover
        # Page). Once the first pass restores its ownership, later passes must
        # see its folio evidence. A map frozen from the initial Llama labels
        # would keep all of those annexure corrections "left_for_review".
        indexed = (
            _index_supported_map(pass_input, page_text, page_count)
            if include_index_evidence
            else _copy_page_parts(pass_input)
        )
        pass_start = len(changes)
        changed_in_iteration = False
        candidate_validation = validate_reconciliation_page_map(
            candidate, page_count=page_count
        )
        if not candidate_validation["valid"]:
            operations.append(
                ReconciliationOperation(
                    operation_id=f"reconcile-{len(operations) + 1:04d}",
                    operation_type="reconciliation_pass",
                    original_pages=tuple(sorted(result)),
                    proposed_pages=tuple(sorted(candidate)),
                    original_labels=tuple(
                        sorted(
                            {label for labels in result.values() for label in labels}
                        )
                    ),
                    proposed_labels=tuple(
                        sorted(
                            {label for labels in candidate.values() for label in labels}
                        )
                    ),
                    original_segment_range=None,
                    proposed_segment_range=None,
                    evidence=("fresh_global_reassessment",),
                    classification_before=None,
                    classification_after=None,
                    validation={"proposed": candidate_validation},
                    status="rejected",
                    reason="Fresh proposal failed structural preflight; current map retained",
                    pass_index=pass_number,
                )
            )
            stop_reason = "invalid_fresh_proposal"
            break

        # An explicit opening may support captionless continuations in its
        # proposed span, but only if it replaces at most one existing family.
        span_policy: dict[int, bool] = {}
        pages = sorted(candidate)
        start_index = 0
        while start_index < len(pages):
            start = pages[start_index]
            labels = tuple(parts_on_page(candidate[start]))
            end_index = start_index
            while end_index + 1 < len(pages):
                next_page = pages[end_index + 1]
                if next_page != pages[end_index] + 1:
                    break
                if tuple(parts_on_page(candidate[next_page])) != labels:
                    break
                end_index += 1
            span_pages = pages[start_index : end_index + 1]
            anchored = any(
                classification_supports_labels(item, labels)
                for page in span_pages
                if (item := strong_by_page.get(page))
            )
            replaced_families = {
                family_split_name(label)
                for page in span_pages
                if tuple(parts_on_page(result.get(page))) != labels
                for label in parts_on_page(result.get(page))
                if label not in _UNIDENTIFIED_LABELS
            }
            allow_continuation = anchored and len(replaced_families) <= 1
            for page in span_pages:
                span_policy[page] = allow_continuation
            start_index = end_index + 1

        for page in range(1, page_count + 1):
            old = tuple(parts_on_page(result.get(page)))
            candidate_labels = tuple(parts_on_page(candidate.get(page)))
            new = candidate_labels
            indexed_labels = tuple(parts_on_page(indexed.get(page)))
            if indexed_labels and indexed_labels != old and indexed_labels != new:
                # Master-Index + folio ranges override ambiguous page proposals.
                new = indexed_labels
            if not new or new == old:
                continue
            if (
                len(old) == len(new) == 1
                and re.fullmatch(r"Application \d+", old[0])
                and new[0] == "Application"
            ):
                # A fresh repair pass may emit the family-only placeholder
                # after an earlier pass has established the numbered IA from
                # the Index. Never degrade that confirmed identity.
                continue
            if len(operations) >= operation_limit:
                stop_reason = "operation_limit_reached"
                break

            evidence: list[str] = list(proposal_evidence)
            if proposal_evidence_by_page:
                evidence.extend(proposal_evidence_by_page.get(page, ()))
            # Preserve order in the audit while avoiding duplicate policy and
            # page-specific evidence values.
            evidence = list(dict.fromkeys(evidence))
            if not old or all(label in _UNIDENTIFIED_LABELS for label in old):
                evidence.append("missing_or_unidentified")
            if len(old) > 1:
                evidence.append("overlapping_labels")
            if indexed_labels == new and indexed_labels != old:
                evidence.append("master_index_and_folio")
            direct = strong_by_page.get(page)
            if direct and classification_supports_labels(direct, new):
                evidence.append("explicit_outer_boundary")
            # ``span_policy`` describes the repair candidate.  An Index map
            # may replace that candidate below; it must not inherit unrelated
            # anchored-continuation evidence from the pre-override labels.
            elif span_policy.get(page) and new == candidate_labels:
                evidence.append("anchored_continuation")
            if _confirmed_application_continuation(page, old, new, result, page_text):
                evidence.append("application_continuation")

            op_type = _operation_type_for_page(
                page, old, new, result, candidate, units_by_page.get(page)
            )
            op_id = f"reconcile-{len(operations) + 1:04d}"
            original_segment_range = _contiguous_segment_range(
                page, result, old, page_count=page_count
            )
            proposed_segment_range = _contiguous_segment_range(
                page, candidate, new, page_count=page_count
            )
            annexure_to_other_document = bool(
                old
                and all(family_split_name(label) == ANNEXURE_FAMILY for label in old)
                and any(family_split_name(label) != ANNEXURE_FAMILY for label in new)
            )
            proposed_opening = (
                strong_by_page.get(proposed_segment_range[0])
                if proposed_segment_range
                else None
            )
            verified_internal_opening = bool(
                original_segment_range
                and proposed_segment_range
                and proposed_segment_range[0] > original_segment_range[0]
                and proposed_opening
                and classification_supports_labels(proposed_opening, new)
            )
            directly_opened_standalone_cover = bool(
                direct
                and classification_supports_labels(direct, old)
                and set(direct.signals) & _STRONG_RECONCILIATION_SIGNALS
                and old == ("Cover Page",)
                and original_segment_range
                and original_segment_range[0] == original_segment_range[1]
                and original_segment_range[1] + 1 in authoritative_starts
            )
            verified_preceding_opening_continuation = bool(
                original_segment_range
                and proposed_segment_range
                and proposed_segment_range[0] < original_segment_range[0]
                and proposed_opening
                and classification_supports_labels(proposed_opening, new)
                # Only numbered SCI applications use a taxonomy placeholder
                # (Application 1) that legitimately spans a stale later model
                # boundary. Other document families must preserve that
                # dedicated boundary unless page-local or Index evidence
                # independently proves the merge.
                and any(family_split_name(label) == "Application" for label in new)
                and not directly_opened_standalone_cover
            )
            verified_annexure_nesting = bool(
                original_segment_range
                and proposed_segment_range
                and proposed_segment_range[0] < original_segment_range[0]
                and not directly_opened_standalone_cover
                and new
                and all(family_split_name(label) == ANNEXURE_FAMILY for label in new)
                and original_segment_range[0] > 1
                and tuple(parts_on_page(result.get(original_segment_range[0] - 1)))
                == new
            )
            verified_indexed_annexure_nesting = bool(
                verified_annexure_nesting
                and "master_index_and_folio" in evidence
                and any(
                    family_split_name(label) == ANNEXURE_FAMILY for label in new
                )
            )
            current_stamp = annexure_label_from_text(page_text.get(page, ""))
            verified_stamped_annexure_continuation = bool(
                new
                and len(new) == 1
                and family_split_name(new[0]) == ANNEXURE_FAMILY
                and page > 1
                and tuple(parts_on_page(result.get(page - 1))) == new
                and (current_stamp is None or current_stamp == new[0])
            )
            # The master Index maps printed folios to every listed document.
            # A matching folio can relabel the page even when the sheet itself
            # repeats a heading from the enclosed record.
            verified_index_folio_relabel = bool(
                "master_index_and_folio" in evidence
                and new
                and indexed_labels == new
            )
            # An explicit A-n/P-n/R-n opening followed immediately after the
            # proposed range by the next consecutive outer Annexure stamp is
            # a complete ownership envelope.  Index, Memo, pleading and
            # affidavit headings inside that interval describe the enclosed
            # record; they cannot become top-level filing documents.  This is
            # deliberately independent of mutation order so a protected Index
            # on the first enclosed page cannot cause every later page to fail
            # the previous-page continuity check.
            envelope_opening = (
                annexure_ref_in_heading(page_text.get(proposed_segment_range[0], ""))
                if proposed_segment_range
                else None
            )
            envelope_following = (
                annexure_ref_in_heading(
                    page_text.get(proposed_segment_range[1] + 1, "")
                )
                if proposed_segment_range and proposed_segment_range[1] < page_count
                else None
            )
            verified_stamped_annexure_envelope = bool(
                proposed_segment_range
                and len(new) == 1
                and family_split_name(new[0]) == ANNEXURE_FAMILY
                and envelope_opening
                and _has_explicit_annexure_heading(
                    page_text.get(proposed_segment_range[0], "")
                )
                and envelope_opening.label == new[0]
                and envelope_following
                and _has_explicit_annexure_heading(
                    page_text.get(proposed_segment_range[1] + 1, "")
                )
                and envelope_following.series == envelope_opening.series
                and envelope_following.number == envelope_opening.number + 1
            )
            if verified_stamped_annexure_envelope:
                evidence.append("consecutive_outer_annexure_envelope")
            verified_exact_outer_relabel = bool(
                len(new) == 1
                and direct
                and classification_supports_labels(direct, new)
                and "outer_anchor" in direct.signals
                and _outer_anchor_label(page_text.get(page, "")) == new[0]
                and (
                    new[0] != "Index"
                    or _has_explicit_index_opening(page_text.get(page, ""))
                )
                and original_segment_range
                and proposed_segment_range
                and original_segment_range[0] == page
                and proposed_segment_range[0] == page
                and not (
                    old == ("Impugned Order",)
                    and new == (MAIN_PETITION_PART,)
                    and _looks_like_judgment_continuation(page_text.get(page, ""))
                )
            )
            unmapped_opening_page = (
                proposed_segment_range[0] if proposed_segment_range else page
            )
            unmapped_opening_text = page_text.get(unmapped_opening_page, "")
            verified_unmapped_document = bool(
                old
                and new == ("Undefined",)
                and all(
                    family_split_name(label) != ANNEXURE_FAMILY for label in old
                )
                and _outer_anchor_label(unmapped_opening_text) is None
                and not _is_lower_court_caption(unmapped_opening_text)
                and _explicit_unmapped_document_heading(unmapped_opening_text)
                is not None
            )
            if verified_unmapped_document:
                evidence.append("explicit_unmapped_heading")
            verified_front_judgment_packet = bool(
                new == ("Impugned Order",)
                and {"judgment_opening", "following_petition_boundary"}.issubset(
                    evidence
                )
            )
            protected_segment = protected_by_page.get(page)
            protected_owner = (
                str(protected_segment.get("category") or "")
                if protected_segment
                else ""
            )
            if protected_owner in {MAIN_PETITION_PART, "Impugned Order"}:
                opening_text = page_text.get(page, "")
                current_filing_opening = bool(
                    (
                        new == ("Impugned Order",)
                        and _has_leading_high_court_caption(opening_text)
                    )
                    or (
                        _is_sci_caption(opening_text)
                        and (anchor := _outer_anchor_label(opening_text)) is not None
                        and any(_same_document_type(anchor, label) for label in new)
                    )
                    or "master_index_and_folio" in evidence
                )
                # Complete Petitions and Impugned Orders often reproduce
                # headings such as AFFIDAVIT, APPLICATION and INDEX in their
                # body. A page-local heading is not an independent outer
                # boundary unless it belongs to the current SCI filing (or is
                # corroborated by the master Index/folio map).
                if not current_filing_opening:
                    verified_internal_opening = False
                    verified_exact_outer_relabel = False
            protected_family_normalization = bool(
                protected_owner in {"Application", "Applications"}
                and new
                and all(
                    family_split_name(label) == "Application" for label in new
                )
            )
            breaks_protected_segment = bool(
                protected_segment
                and protected_owner
                and _labels_match_type(old, protected_owner)
                and not _labels_match_type(new, protected_owner)
                and not protected_family_normalization
            )
            index_reference_conflict = bool(
                breaks_protected_segment
                and protected_owner == "Index"
                and any(family_split_name(label) == ANNEXURE_FAMILY for label in new)
                and (
                    _looks_like_index_continuation(page_text.get(page, ""))
                    or "table"
                    in units_by_page.get(
                        page, PageUnit(pdf_page=page, text="")
                    ).layout_fingerprint
                )
            )
            if (
                breaks_protected_segment
                and not verified_indexed_annexure_nesting
                and not verified_stamped_annexure_continuation
                and not verified_index_folio_relabel
                and not verified_stamped_annexure_envelope
                and not verified_exact_outer_relabel
                and not verified_unmapped_document
                and (index_reference_conflict or not verified_internal_opening)
            ):
                protected_evidence = ["protected_llama_segment"]
                if index_reference_conflict:
                    protected_evidence.append("content_reference")
                operations.append(
                    ReconciliationOperation(
                        operation_id=op_id,
                        operation_type=op_type,
                        original_pages=(page,),
                        proposed_pages=(page,),
                        original_labels=old,
                        proposed_labels=new,
                        original_segment_range=original_segment_range,
                        proposed_segment_range=proposed_segment_range,
                        evidence=(*evidence, *protected_evidence),
                        classification_before=direct.document_type if direct else None,
                        classification_after=direct.document_type if direct else None,
                        validation={"structural": before_validation},
                        status="dismissed",
                        reason=(
                            "An Annexure name inside a validated Index table is a "
                            "content reference, not an outer document boundary"
                            if index_reference_conflict
                            else "Proposal cannot split a segment on which the Llama "
                            "boundary and classification passes agreed without a "
                            "stronger independent outer opening"
                        ),
                        pass_index=pass_number,
                    )
                )
                continue
            # Protect an established Llama range except when the proposed new
            # span itself begins later in that range with a strong matching
            # outer opening. This lets LIST OF DATES on page 9 split a coarse
            # Listing-Proforma range while preventing a weak continuation from
            # being pulled back into a previous document.
            protected_boundary = bool(
                (
                    page in authoritative_starts
                    and not verified_annexure_nesting
                    and not verified_stamped_annexure_envelope
                    and not verified_exact_outer_relabel
                    and not verified_unmapped_document
                    and not verified_preceding_opening_continuation
                )
                or (
                    original_segment_range
                    and original_segment_range[0] in authoritative_starts
                    and not verified_internal_opening
                    and not verified_annexure_nesting
                    and not verified_stamped_annexure_envelope
                    and not verified_exact_outer_relabel
                    and not verified_unmapped_document
                    and not verified_preceding_opening_continuation
                )
            )
            independent_annexure_exit = bool(
                # Starting an authoritative *Annexure* segment proves the old
                # owner; it is not evidence that an Index-derived non-Annexure
                # label may replace it.  Likewise, printed folios corroborate
                # physical ownership but never independently override it.
                verified_exact_outer_relabel
                # A candidate may repair the continuation of an Impugned
                # Order whose independently classified opening is on the
                # preceding physical page.  This is stronger than a matching
                # printed folio and does not permit a one-page carve-out.
                or (
                    original_segment_range
                    and proposed_segment_range
                    and proposed_segment_range[0] < original_segment_range[0]
                    and new == ("Impugned Order",)
                    and page > proposed_segment_range[0]
                    and tuple(parts_on_page(result.get(page - 1))) == new
                )
                or (
                    any(family_split_name(label) == "Application" for label in new)
                    and _is_sci_caption(page_text.get(page, ""))
                    and page_starts_application(page_text.get(page, ""))
                )
                or (
                    any(family_split_name(label) == "Application" for label in new)
                    and page > 1
                    and tuple(parts_on_page(result.get(page - 1))) == new
                    and span_policy.get(page)
                )
            )
            index_only_relabel = bool(
                old
                and new
                and old != new
                and "master_index_and_folio" in evidence
                and not {
                    "explicit_outer_boundary",
                    "anchored_continuation",
                    "application_continuation",
                    "leading_lower_court_caption",
                    "document_opening",
                    "following_boundary",
                    "explicit_annexure_page_range_citation",
                    "two_sided_folio_offset",
                    "master_index_range",
                    "outer_opening",
                }.intersection(evidence)
                and not (direct and classification_supports_labels(direct, new))
            )
            if index_only_relabel:
                baseline_is_coherent = segment_has_supported_opening(page, old)
                # A verified Llama boundary is itself outer-document evidence.
                # When that complete range is owned by Annexures, a master
                # Index/folio lookup may describe the enclosed record (for
                # example, a reported judgment) but cannot by itself change
                # the outer owner to Impugned Order.  This remains deliberately
                # narrower than the ordinary Index fallback: it applies only
                # to a range beginning at an authoritative Llama boundary and
                # only when the proposal exits the Annexure family.
                llama_annexure_owner = bool(
                    protected_boundary and annexure_to_other_document
                )
                third_way_conflict = bool(
                    direct
                    and not classification_supports_labels(direct, old)
                    and not classification_supports_labels(direct, new)
                )
                if baseline_is_coherent or llama_annexure_owner or third_way_conflict:
                    operations.append(
                        ReconciliationOperation(
                            operation_id=op_id,
                            operation_type=op_type,
                            original_pages=(page,),
                            proposed_pages=(page,),
                            original_labels=old,
                            proposed_labels=new,
                            original_segment_range=original_segment_range,
                            proposed_segment_range=proposed_segment_range,
                            evidence=tuple(evidence),
                            classification_before=direct.document_type
                            if direct
                            else None,
                            classification_after=direct.document_type
                            if direct
                            else None,
                            validation={"structural": before_validation},
                            status=(
                                "dismissed"
                                if baseline_is_coherent or llama_annexure_owner
                                else "left_for_review"
                            ),
                            reason=(
                                "Index/folio-only proposal was dismissed because it would "
                                "carve a page from a coherently opened Llama segment without "
                                "an independent new-document boundary"
                                if baseline_is_coherent
                                else (
                                    "Index/folio content evidence cannot change an "
                                    "authoritative Llama-owned Annexure range into the "
                                    "enclosed document type without an independent outer "
                                    "boundary"
                                    if llama_annexure_owner
                                    else "Index, Llama ownership, and page-local classification "
                                    "indicate three different owners"
                                )
                            ),
                            pass_index=pass_number,
                        )
                    )
                    continue
            if annexure_to_other_document and not independent_annexure_exit:
                operations.append(
                    ReconciliationOperation(
                        operation_id=op_id,
                        operation_type=op_type,
                        original_pages=(page,),
                        proposed_pages=(page,),
                        original_labels=old,
                        proposed_labels=new,
                        original_segment_range=original_segment_range,
                        proposed_segment_range=proposed_segment_range,
                        evidence=tuple(evidence),
                        classification_before=direct.document_type if direct else None,
                        classification_after=direct.document_type if direct else None,
                        validation={"structural": before_validation},
                        status="dismissed",
                        reason=(
                            "A heading inside an established Annexure is not "
                            "independent evidence of a new document boundary"
                        ),
                        pass_index=pass_number,
                    )
                )
                continue
            unambiguous_boundary_correction = bool(
                len(new) == 1
                and (
                    # The protected boundary already says this is an
                    # Application. Assigning its stable ordinal changes only
                    # the identity within that family, not physical ownership.
                    protected_family_normalization
                    or verified_exact_outer_relabel
                    or verified_unmapped_document
                    or verified_stamped_annexure_envelope
                    or (
                        new[0] == "Index"
                        and _outer_anchor_label(page_text.get(page, "")) == "Index"
                        and _has_explicit_index_opening(page_text.get(page, ""))
                    )
                    or (
                        new[0] == "Cover Page"
                        and direct
                        and classification_supports_labels(direct, new)
                        and "outer_anchor" in direct.signals
                    )
                    or (
                        "leading_lower_court_caption" in evidence
                        and "not_sci_main_petition" in evidence
                        and old == (MAIN_PETITION_PART,)
                        and (
                            new == ("Undefined",)
                            or family_split_name(new[0]) == ANNEXURE_FAMILY
                        )
                    )
                )
            )
            if (
                protected_boundary
                and not unambiguous_boundary_correction
                and not {
                    "master_index_and_folio",
                    "application_continuation",
                }.intersection(evidence)
            ):
                baseline_is_coherent = segment_has_supported_opening(page, old)
                operations.append(
                    ReconciliationOperation(
                        operation_id=op_id,
                        operation_type=op_type,
                        original_pages=(page,),
                        proposed_pages=(page,),
                        original_labels=old,
                        proposed_labels=new,
                        original_segment_range=original_segment_range,
                        proposed_segment_range=proposed_segment_range,
                        evidence=tuple(evidence),
                        classification_before=direct.document_type if direct else None,
                        classification_after=direct.document_type if direct else None,
                        validation={"structural": before_validation},
                        status=(
                            "dismissed" if baseline_is_coherent else "left_for_review"
                        ),
                        reason=(
                            "Proposal conflicts with the owner selected at a dedicated "
                            "Llama boundary; one page-local heading is not sufficient "
                            "to relabel that boundary"
                        ),
                        pass_index=pass_number,
                    )
                )
                continue
            direct_type = direct.document_type if direct else None
            if not evidence:
                baseline_is_coherent = segment_has_supported_opening(page, old)
                operations.append(
                    ReconciliationOperation(
                        operation_id=op_id,
                        operation_type=op_type,
                        original_pages=(page,),
                        proposed_pages=(page,),
                        original_labels=old,
                        proposed_labels=new,
                        original_segment_range=original_segment_range,
                        proposed_segment_range=proposed_segment_range,
                        evidence=(),
                        classification_before=direct_type,
                        classification_after=direct_type,
                        validation={"structural": before_validation},
                        status=(
                            "dismissed" if baseline_is_coherent else "left_for_review"
                        ),
                        reason=(
                            "Proposal was dismissed because the current owner has a "
                            "supported opening and no independent boundary, Index, or "
                            "continuity evidence supports the change"
                            if baseline_is_coherent
                            else "No independent boundary, Index, or continuity evidence supports this change"
                        ),
                        pass_index=pass_number,
                    )
                )
                continue

            proposed_state = _copy_page_parts(result)
            proposed_state[page] = list(new)
            structural = validate_reconciliation_page_map(
                proposed_state, page_count=page_count
            )
            affected_segments = classify_complete_segments(proposed_state, page_units)
            affected = [
                segment
                for segment in affected_segments
                if segment.start_page <= page <= segment.end_page
            ]
            semantic_conflicts = [
                segment.as_dict()
                for segment in affected
                if segment.confidence >= 0.85
                and not _segment_classification_supports_labels(segment, new)
            ]
            # The page classifier intentionally calls every application
            # opening "Application 1"; that is a type placeholder, not its
            # ordinal in this filing.  A verified Index range and the page's
            # own SCI application opening may correct a stale Llama ordinal.
            index_proves_application_identity = bool(
                "master_index_and_folio" in evidence
                and len(new) == 1
                and family_split_name(new[0]) == "Application"
                and _is_sci_caption(page_text.get(page, ""))
                and page_starts_application(page_text.get(page, ""))
                and (folio := _printed_folio(page_text.get(page, "")))
                and folio[0] == "number"
            )
            index_proves_annexure_identity = bool(
                "master_index_and_folio" in evidence
                and len(new) == 1
                and family_split_name(new[0]) == ANNEXURE_FAMILY
                and (folio := _printed_folio(page_text.get(page, "")))
                and folio[0] == "number"
            )
            explicit_annexure_identity = bool(
                "annexure_stamp" in evidence
                and len(new) == 1
                and family_split_name(new[0]) == ANNEXURE_FAMILY
                and annexure_label_from_text(page_text.get(page, "")) == new[0]
            )
            lower_court_source_correction = bool(
                "leading_lower_court_caption" in evidence
                and "not_sci_main_petition" in evidence
                and old == (MAIN_PETITION_PART,)
                and (
                    new == ("Undefined",)
                    or family_split_name(new[0]) == ANNEXURE_FAMILY
                )
            )
            semantic_ok = (
                verified_annexure_nesting
                or verified_stamped_annexure_envelope
                or verified_exact_outer_relabel
                or verified_preceding_opening_continuation
                or index_proves_annexure_identity
                or explicit_annexure_identity
                or verified_front_judgment_packet
                or lower_court_source_correction
                or verified_unmapped_document
            ) or (
                not (
                    direct
                    and direct.confidence >= 0.85
                    and not classification_supports_labels(direct, new)
                    and not index_proves_application_identity
                )
                # A confirmed Index+physical-folio span can contain a court
                # heading or exhibit title inside the reproduced record. The
                # complete-segment classifier reads that body as a fresh
                # document; it must not veto the proven outer page owner.
                # A contradictory strong opening on this very page still
                # blocks the change via the direct-classification check above.
                and (not semantic_conflicts or "master_index_and_folio" in evidence)
            )
            validation = {
                "structural": structural,
                "semantic": {
                    "valid": semantic_ok,
                    "classification": direct_type,
                    "proposed_labels": list(new),
                    "affected_segment_classifications": [
                        segment.as_dict() for segment in affected
                    ],
                    "conflicts": semantic_conflicts,
                },
            }
            if not structural["valid"] or not semantic_ok:
                operations.append(
                    ReconciliationOperation(
                        operation_id=op_id,
                        operation_type=op_type,
                        original_pages=(page,),
                        proposed_pages=(page,),
                        original_labels=old,
                        proposed_labels=new,
                        original_segment_range=original_segment_range,
                        proposed_segment_range=proposed_segment_range,
                        evidence=tuple(evidence),
                        classification_before=direct_type,
                        classification_after=direct_type,
                        validation=validation,
                        status="rolled_back",
                        reason="Mutation failed structural or semantic revalidation",
                        pass_index=pass_number,
                    )
                )
                continue

            result = proposed_state
            changed_in_iteration = True
            changes.append(
                ReconciliationChange(
                    page=page,
                    old_labels=old,
                    new_labels=new,
                    evidence=tuple(evidence),
                )
            )
            operations.append(
                ReconciliationOperation(
                    operation_id=op_id,
                    operation_type=op_type,
                    original_pages=(page,),
                    proposed_pages=(page,),
                    original_labels=old,
                    proposed_labels=new,
                    original_segment_range=original_segment_range,
                    proposed_segment_range=_contiguous_segment_range(
                        page, proposed_state, new, page_count=page_count
                    ),
                    evidence=tuple(evidence),
                    classification_before=direct_type,
                    classification_after=direct_type,
                    validation=validation,
                    status="accepted",
                    pass_index=pass_number,
                )
            )
        operations.append(
            ReconciliationOperation(
                operation_id=f"reconcile-{len(operations) + 1:04d}",
                operation_type="reconciliation_pass",
                original_pages=tuple(sorted(pass_input)),
                proposed_pages=tuple(sorted(result)),
                original_labels=(),
                proposed_labels=(),
                original_segment_range=None,
                proposed_segment_range=None,
                evidence=("deterministic_global_reassessment",),
                classification_before=None,
                classification_after=None,
                validation={
                    "structural": validate_reconciliation_page_map(
                        result, page_count=page_count
                    )
                },
                status="evaluated",
                reason=(
                    f"accepted_mutations={len(changes) - pass_start}; "
                    f"model_calls={model_calls}/{model_call_budget}"
                ),
                pass_index=pass_number,
            )
        )
        state = repr(sorted((p, tuple(v)) for p, v in result.items()))
        is_new_state = _record_reconciliation_state(state, seen_states)
        if not is_new_state and changed_in_iteration:
            stop_reason = "repeated_state_oscillation_guard"
            break
        if stop_reason == "operation_limit_reached":
            break
        if not changed_in_iteration:
            stop_reason = "no_further_supported_mutations"
            break
        if pass_number >= iteration_limit:
            stop_reason = "iteration_budget_reached"
            break
        if proposal_generator is None:
            stop_reason = "no_fresh_proposal_generator"
            break
        try:
            fresh_candidate = _copy_page_parts(
                proposal_generator(_copy_page_parts(result), pass_number + 1)
            )
        except Exception as exc:  # noqa: BLE001 — record provider failures for review.
            operations.append(
                ReconciliationOperation(
                    operation_id=f"reconcile-{len(operations) + 1:04d}",
                    operation_type="reconciliation_pass",
                    original_pages=tuple(sorted(result)),
                    proposed_pages=tuple(sorted(result)),
                    original_labels=(),
                    proposed_labels=(),
                    original_segment_range=None,
                    proposed_segment_range=None,
                    evidence=("fresh_proposal_generation_failed",),
                    classification_before=None,
                    classification_after=None,
                    validation={},
                    status="left_for_review",
                    reason=f"Fresh reassessment failed: {type(exc).__name__}",
                    pass_index=pass_number + 1,
                )
            )
            stop_reason = "fresh_proposal_generation_failed"
            break
        fresh_state = repr(sorted((p, tuple(v)) for p, v in fresh_candidate.items()))
        if fresh_state == state:
            stop_reason = "no_actionable_fresh_proposals"
            break
        if fresh_state in seen_states:
            operations.append(
                ReconciliationOperation(
                    operation_id=f"reconcile-{len(operations) + 1:04d}",
                    operation_type="reconciliation_pass",
                    original_pages=tuple(sorted(result)),
                    proposed_pages=tuple(sorted(fresh_candidate)),
                    original_labels=(),
                    proposed_labels=(),
                    original_segment_range=None,
                    proposed_segment_range=None,
                    evidence=("repeated_state_guard",),
                    classification_before=None,
                    classification_after=None,
                    validation={"structural": candidate_validation},
                    status="rejected",
                    reason="Fresh proposal repeated a previous page-map state",
                    pass_index=pass_number + 1,
                )
            )
            stop_reason = "repeated_state_oscillation_guard"
            break
        candidate = fresh_candidate
    operations.append(
        ReconciliationOperation(
            operation_id=f"reconcile-{len(operations) + 1:04d}",
            operation_type="reconciliation_stop",
            original_pages=tuple(range(1, page_count + 1)),
            proposed_pages=tuple(sorted(result)),
            original_labels=(),
            proposed_labels=(),
            original_segment_range=None,
            proposed_segment_range=None,
            evidence=("bounded_iterations",),
            classification_before=None,
            classification_after=None,
            validation={
                "structural": validate_reconciliation_page_map(
                    result, page_count=page_count
                )
            },
            status="stopped",
            reason=f"iterations={iteration}; max_iterations={iteration_limit}; max_operations={operation_limit}; {stop_reason}",
        )
    )

    return result, changes


def _preserve_repeated_poa_packet(
    baseline: PagePartMap,
    proposed: PagePartMap,
    page_text: Mapping[int, str],
    *,
    page_count: int,
) -> PagePartMap:
    """Keep nested corporate indexes inside a model-owned PoA/BR packet.

    Corporate authorisation bundles commonly repeat ``INDEX`` before every
    board resolution or power-of-attorney body. Page-local classification can
    otherwise alternate the outer split between Index and Undefined. Preserve
    the contiguous PoA/BR owner only when the candidate fragmentation consists
    solely of those weak labels, at least two internal Index openings exist,
    and the packet contains affirmative corporate-authority language. A real
    filing-level outer heading still terminates the packet.
    """
    updated = _copy_page_parts(proposed)
    page = 1
    packet_language = re.compile(
        r"\b(?:power\s+of\s+attorney|board\s+resolution|"
        r"authori[sz](?:e|ed|ation)|attorney\s+holder)\b",
        re.IGNORECASE,
    )
    weak_labels = {"Index", "Undefined", "Unidentified", "other", "PoA/BR"}
    forbidden_anchors = {
        "Main Petition",
        "Impugned Order",
        "Application 1",
        "Vakalatnama",
        "Memo of Appearance",
        "Filing Memo",
        "Affidavit",
        "AOR's Certificate",
    }
    while page <= page_count:
        if parts_on_page(baseline.get(page)) != ["PoA/BR"]:
            page += 1
            continue
        start = page
        while (
            page <= page_count
            and parts_on_page(baseline.get(page)) == ["PoA/BR"]
        ):
            page += 1
        end = page - 1
        if end - start + 1 < 3:
            continue
        candidate_labels = {
            label
            for source_page in range(start, end + 1)
            for label in parts_on_page(updated.get(source_page))
        }
        if candidate_labels - weak_labels:
            continue
        index_pages = [
            source_page
            for source_page in range(start, end + 1)
            if "Index" in parts_on_page(updated.get(source_page))
            or _has_explicit_index_opening(page_text.get(source_page, ""))
        ]
        if len(index_pages) < 2 or not any(
            packet_language.search(page_text.get(source_page, ""))
            for source_page in range(start, end + 1)
        ):
            continue
        if any(
            _outer_anchor_label(page_text.get(source_page, "")) in forbidden_anchors
            for source_page in range(start + 1, end + 1)
        ):
            continue
        for source_page in range(start, end + 1):
            updated[source_page] = ["PoA/BR"]
    return updated


def _restore_annexed_lower_court_petitions(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> tuple[PagePartMap, dict[int, tuple[str, ...]]]:
    """Keep a reproduced High Court petition out of the SCI Main Petition slot.

    A lower-court caption is evidence about the source court, not by itself
    evidence of which annexure owns the page. Reuse the preceding annexure
    only when a following annexure boundary or consecutive printed folio
    corroborates that continuity; otherwise leave the ownership unresolved.
    """
    updated = _copy_page_parts(page_parts)
    evidence_by_page: dict[int, tuple[str, ...]] = {}
    page = 1
    while page <= page_count:
        opening = _heading_window(page_text.get(page, ""), lines=10)
        if (
            parts_on_page(updated.get(page)) != [MAIN_PETITION_PART]
            or not _has_leading_high_court_caption(page_text.get(page, ""))
            or not re.search(r"\bpetition\b", opening, re.IGNORECASE)
        ):
            page += 1
            continue
        start = page
        end = start
        while (
            end < page_count
            and parts_on_page(updated.get(end + 1)) == [MAIN_PETITION_PART]
            and not _looks_like_sci_main_petition(page_text.get(end + 1, ""))
            and not annexure_label_from_text(page_text.get(end + 1, ""))
        ):
            end += 1

        preceding = parts_on_page(updated.get(start - 1))
        annexure = next(
            (
                label
                for label in preceding
                if family_split_name(label) == ANNEXURE_FAMILY
            ),
            None,
        )
        following = parts_on_page(updated.get(end + 1))
        next_annexure = any(
            family_split_name(label) == ANNEXURE_FAMILY for label in following
        )
        prior_folio = _printed_folio(page_text.get(start - 1, ""))
        opening_folio = _printed_folio(page_text.get(start, ""))
        folio_continues = bool(
            prior_folio
            and opening_folio
            and prior_folio[0] == opening_folio[0] == "number"
            and opening_folio[1] == prior_folio[1] + 1
        )
        owner = (
            annexure if annexure and (next_annexure or folio_continues) else "Undefined"
        )
        evidence = ["leading_lower_court_caption", "not_sci_main_petition"]
        if owner != "Undefined":
            evidence.append("preceding_annexure_owner")
            evidence.append(
                "next_annexure_boundary"
                if next_annexure
                else "consecutive_printed_folio"
            )
        else:
            evidence.append("annexure_continuity_unconfirmed")
        for source_page in range(start, end + 1):
            updated[source_page] = [owner]
            evidence_by_page[source_page] = tuple(evidence)
        page = end + 1
    return updated, evidence_by_page


def _restore_explicit_llama_owned_segments(
    page_parts: PagePartMap,
    llama_page_parts: Mapping[int, Sequence[str] | str | None],
    page_text: Mapping[int, str],
    authoritative_boundary_pages: Sequence[int],
) -> PagePartMap:
    """Reassert Annexure-family ownership selected at a model boundary.

    The first Llama pass owns physical segmentation.  Later deterministic
    repair may refine a generic Annexures owner to a numbered Annexure, but a
    generic model category alone is not sufficient to repaint an Appendix or
    another outer document.  Reassert the range only when its opening page has
    an exact printed A/P/R owner.  It never derives a boundary from a printed
    page number or a local OCR pass.
    """
    updated = _copy_page_parts(page_parts)
    starts = {int(page) for page in authoritative_boundary_pages}
    for start in sorted(starts):
        original = parts_on_page(llama_page_parts.get(start))
        if len(original) != 1 or family_split_name(original[0]) != ANNEXURE_FAMILY:
            continue
        printed_owner = annexure_label_from_text(page_text.get(start, ""))
        if not printed_owner:
            continue
        original_is_generic = original[0] in {"Annexure", "Annexures"}
        if not original_is_generic and printed_owner != original[0]:
            # Conflicting explicit identities require reconciliation; never
            # silently restore the model's different numbered Annexure.
            continue
        restored_owner = printed_owner
        page = start
        while parts_on_page(llama_page_parts.get(page)) == original:
            current = parts_on_page(updated.get(page))
            if current != [restored_owner]:
                updated[page] = [restored_owner]
            page += 1
    return updated


def _preserve_directly_opened_parent_segments(
    baseline: PagePartMap,
    candidate: PagePartMap,
    classifications: Sequence[PageClassification],
    *,
    page_count: int,
) -> PagePartMap:
    """Keep a strong outer document from being absorbed into an Annexure.

    Nesting is useful for headings reproduced inside exhibits, but it cannot
    repaint the continuation/signature page of a directly opened outer Record
    of Proceedings, petition, application, or other controlled document.
    """
    updated = _copy_page_parts(candidate)
    by_page = {item.page: item for item in classifications}
    for page in range(1, page_count + 1):
        old = parts_on_page(baseline.get(page))
        new = parts_on_page(updated.get(page))
        if (
            len(old) != 1
            or not new
            or old == new
            or family_split_name(old[0]) == ANNEXURE_FAMILY
            or any(family_split_name(label) != ANNEXURE_FAMILY for label in new)
        ):
            continue
        segment_range = _contiguous_segment_range(
            page, baseline, old, page_count=page_count
        )
        opening = by_page.get(segment_range[0]) if segment_range else None
        if (
            opening
            and opening.confidence >= 0.85
            and _labels_match_type(old, opening.document_type)
            and set(opening.signals) & _STRONG_RECONCILIATION_SIGNALS
        ):
            updated[page] = list(old)
    return updated


def structure_aware_split(
    pdf_bytes: bytes,
    *,
    llama_page_parts: PagePartMap
    | Mapping[int, Sequence[str] | str | None]
    | None = None,
    page_texts: Mapping[int, str] | None = None,
    page_units: Sequence[PageUnit] | None = None,
    source_pdf: str = "bundle.pdf",
    run_hybrid_repair: bool = True,
    reconciliation_mode: str = "guarded",
    authoritative_boundary_pages: Sequence[int] = (),
    authoritative_segments: Sequence[Mapping[str, Any]] = (),
) -> StructureSplitResult:
    """Full structure-aware split. Physical slicing stays outside this function.

    Classification + boundaries are recorded for audit. Label authority is:
    LlamaSplit warm-start (if any) → strong local anchors on empty pages →
    hybrid repair (fill gaps / demote / nest). Do not paint every classified
    page into ``page_parts`` before repair — that created one-page Index /
    Listing / Synopsis islands when a continuation page was mis-typed.
    """
    units = (
        list(page_units)
        if page_units is not None
        else extract_page_units(pdf_bytes, source_pdf=source_pdf, page_texts=page_texts)
    )
    texts = {unit.pdf_page: unit.text for unit in units}
    reconciliation_mode = {
        "targeted": "guarded",
        "legacy_full": "legacy",
    }.get(reconciliation_mode, reconciliation_mode)

    # LlamaSplit returns candidate segments; preserve those transitions first.
    # Local content classification is evidence for validating/refining them,
    # not the source of the initial boundary proposal.
    llama_boundary_proposals = propose_llama_boundaries(
        llama_page_parts,
        page_count=len(units),
    )
    # Segment ownership is context, not an instruction to copy the model label.
    # It lets a page-local classifier distinguish an Annexure name inside a
    # validated Index table from a genuine outer Annexure opening. Weak hints
    # remain low-confidence and cannot create a boundary by themselves.
    classifications = classify_pages(units, llama_page_parts=llama_page_parts)
    boundaries = detect_boundaries(
        classifications,
        units,
        llama_boundary_proposals=llama_boundary_proposals,
    )

    # Seed: Llama first, then only high-confidence anchors on still-empty pages.
    page_parts: PagePartMap = {}
    if llama_page_parts:
        for page, names in llama_page_parts.items():
            parts = parts_on_page(names)
            if parts:
                page_parts[int(page)] = list(parts)
    assignment_events: dict[int, list[dict[str, Any]]] = {}

    def apply_map(
        stage: str,
        candidate: PagePartMap,
        *,
        reason: str,
        evidence: Sequence[str] = (),
        evidence_by_page: Mapping[int, Sequence[str]] | None = None,
    ) -> None:
        nonlocal page_parts
        _trace_assignment_stage(
            assignment_events,
            stage,
            page_parts,
            candidate,
            len(units),
            reason=reason,
            evidence=evidence,
            evidence_by_page=evidence_by_page,
        )
        page_parts = candidate

    # Llama's boundary pass can group a Registry notice under Record of
    # Proceedings.  Remove that stale warm-start only when the complete
    # contiguous RoP run has no page with an actual RoP heading/layout.  This
    # preserves genuine continuation pages following a real order sheet while
    # preventing a standalone notice from being pulled into Application 1.
    notice_demoted = _copy_page_parts(page_parts)
    rop_pages = sorted(
        page
        for page, labels in notice_demoted.items()
        if "Record of Proceedings" in parts_on_page(labels)
    )
    cursor = 0
    while cursor < len(rop_pages):
        run = [rop_pages[cursor]]
        cursor += 1
        while cursor < len(rop_pages) and rop_pages[cursor] == run[-1] + 1:
            run.append(rop_pages[cursor])
            cursor += 1
        if any(
            _has_explicit_record_of_proceedings_identity(texts.get(page, ""))
            for page in run
        ):
            continue
        for page in run:
            if not _looks_like_court_notice_or_rop(texts.get(page, "")):
                continue
            remaining = [
                label
                for label in parts_on_page(notice_demoted.get(page))
                if label != "Record of Proceedings"
            ]
            if remaining:
                notice_demoted[page] = remaining
            else:
                notice_demoted.pop(page, None)
    apply_map(
        "registry_notice_rop_exclusion",
        notice_demoted,
        reason="registry_notice_lacks_record_of_proceedings_identity",
        evidence=("registry_notice", "explicit_rop_identity_absent"),
    )

    before_classification_seed = _copy_page_parts(page_parts)
    strong_signals = {
        "annexure_stamp",
        "outer_anchor",
        "form28_lookalike",
        "centered_title",
        "application_start",
    }
    for c in classifications:
        if c.page in page_parts:
            continue
        if c.document_type == "other" or c.confidence < 0.88:
            continue
        if not (set(c.signals) & strong_signals):
            continue
        page_parts[c.page] = [c.document_type]
    _trace_assignment_stage(
        assignment_events,
        "high_confidence_empty_page_seed",
        before_classification_seed,
        page_parts,
        len(units),
        reason="previously_unassigned_page_has_direct_document_start",
        evidence_by_page={c.page: c.signals for c in classifications},
    )

    # Llama remains the warm-start, but an isolated page-level label change is
    # not a legal-document boundary.  Once a directly headed document opens,
    # preserve its continuous pages until the next independently supported
    # opening.  Keep llama_only byte-for-byte compatible by applying this gate
    # only when semantic reconciliation is enabled.
    if run_hybrid_repair:
        apply_map(
            "document_continuity",
            _stabilize_document_continuity(
                page_parts,
                classifications,
                authoritative_boundary_pages=authoritative_boundary_pages,
            ),
            reason="unsupported_page_level_transition_inside_open_document",
            evidence=("page_classification_signals", "authoritative_boundary_starts"),
        )

    duplicates: list[Any] = []
    reconciliation_changes: list[ReconciliationChange] = []
    reconciliation_operations: list[ReconciliationOperation] = []
    reconciliation_summary: dict[str, Any] = {
        "status": "not_run_legacy_mode",
        "max_iterations": 0,
        "iterations": 0,
        "stop_reason": "compatibility mode skips semantic reconciliation",
    }
    if run_hybrid_repair and units:
        baseline = _copy_page_parts(page_parts)
        proposed, duplicates = repair_compiled_split(
            page_parts,
            texts,
            page_count=len(units),
        )
        proposed = _preserve_repeated_poa_packet(
            baseline,
            proposed,
            texts,
            page_count=len(units),
        )
        # A model is constrained to the known taxonomy and can therefore force
        # a genuinely new document into the nearest familiar slot. Correct
        # that only at the start of an existing model segment: a prominent,
        # unmapped title moves the complete physical segment to Other. Never
        # inspect interior pages independently, because headings inside an
        # Annexure, prayer, verification, or judgment are enclosed content.
        classification_by_page = {item.page: item for item in classifications}
        for start in range(1, len(units) + 1):
            labels = parts_on_page(baseline.get(start))
            if (
                len(labels) != 1
                or family_split_name(labels[0]) == ANNEXURE_FAMILY
                or (start > 1 and parts_on_page(baseline.get(start - 1)) == labels)
            ):
                continue
            opening = classification_by_page.get(start)
            if not opening or "unmapped_document_heading" not in opening.signals:
                continue
            end = start
            while (
                end + 1 <= len(units)
                and parts_on_page(baseline.get(end + 1)) == labels
            ):
                end += 1
            for source_page in range(start, end + 1):
                proposed[source_page] = ["Undefined"]
        _trace_assignment_stage(
            assignment_events,
            "repair_proposal",
            baseline,
            proposed,
            len(units),
            reason="deterministic_repair_candidate_not_yet_committed",
            evidence=("local_structure_rules",),
            status="proposed",
        )

        def reassess_current_map(current: PagePartMap, _pass_index: int) -> PagePartMap:
            # Deterministic global repair is recomputed against the current
            # accepted map. No Llama call is warranted here: only the already
            # extracted page evidence and initial Llama classification are
            # available; any unresolved semantic conflict stays review-only.
            fresh, _fresh_duplicates = repair_compiled_split(
                current,
                texts,
                page_count=len(units),
            )
            return _preserve_repeated_poa_packet(
                current,
                fresh,
                texts,
                page_count=len(units),
            )

        if reconciliation_mode == "legacy":
            # Diagnostic compatibility: reproduce the former aggressive
            # behavior in which deterministic repair directly owns the map.
            reconciled = proposed
            reconciliation_changes = []
        else:
            reconciled, reconciliation_changes = reconcile_compiled_split(
                baseline,
                proposed,
                classifications,
                texts,
                page_count=len(units),
                operation_log=reconciliation_operations,
                proposal_generator=reassess_current_map,
                page_units=units,
                authoritative_boundary_pages=authoritative_boundary_pages,
                protected_segments=authoritative_segments,
            )
        apply_map(
            "segment_reconciliation",
            reconciled,
            reason="validated_reconciliation_operation",
            evidence=("reconciliation_operation_log",),
            evidence_by_page={
                change.page: change.evidence for change in reconciliation_changes
            },
        )
        stop_operation = next(
            (
                item
                for item in reversed(reconciliation_operations)
                if item.operation_type == "reconciliation_stop"
            ),
            None,
        )

        def apply_guarded_post_map(
            stage: str,
            candidate: PagePartMap,
            *,
            reason: str,
            evidence: Sequence[str] = (),
            evidence_by_page: Mapping[int, Sequence[str]] | None = None,
            include_index_evidence: bool = False,
        ) -> None:
            """Route post-repair rules through the same ownership adjudicator.

            These rules used to mutate ``page_parts`` after reconciliation,
            bypassing every Llama-protection check. They now remain proposals:
            explicit openings and anchored continuations can be accepted, while
            unsupported conflicts retain the baseline and enter targeted review.
            """
            if reconciliation_mode == "legacy":
                apply_map(
                    stage,
                    candidate,
                    reason=reason,
                    evidence=evidence,
                    evidence_by_page=evidence_by_page,
                )
                return
            guarded, guarded_changes = reconcile_compiled_split(
                page_parts,
                candidate,
                classifications,
                texts,
                page_count=len(units),
                operation_log=reconciliation_operations,
                max_iterations=1,
                page_units=units,
                authoritative_boundary_pages=authoritative_boundary_pages,
                include_index_evidence=include_index_evidence,
                proposal_evidence=evidence,
                proposal_evidence_by_page=evidence_by_page,
                protected_segments=authoritative_segments,
            )
            reconciliation_changes.extend(guarded_changes)
            apply_map(
                stage,
                guarded,
                reason=reason,
                evidence=evidence,
                evidence_by_page=evidence_by_page,
            )

        # Reconciliation is intentionally conservative and may reject a
        # multi-page correction when several Llama page labels disagree at
        # once. Reapply only the hard structural invariants afterwards:
        # explicit outer headings, the challenged order's bounded position,
        # and stamp-to-next-stamp annexure ownership. These are deterministic
        # document boundaries, not another model guess.
        blocked_outer_decisions: list[dict[str, Any]] = []
        apply_guarded_post_map(
            "post_reconciliation_outer_anchors",
            _apply_outer_anchors(
                page_parts,
                texts,
                len(units),
                authoritative_boundary_pages=authoritative_boundary_pages,
                protect_established_annexures=True,
                decision_log=blocked_outer_decisions,
            ),
            reason="explicit_outer_heading_outside_established_annexure_continuation",
            evidence=(
                "outer_document_heading",
                "boundary_start_or_non_annexure_context",
            ),
        )
        for decision in blocked_outer_decisions:
            assignment_events.setdefault(decision["source_page"], []).append(decision)
        front_candidate = _restore_front_impugned_judgment(
            page_parts, texts, len(units)
        )
        # The front-judgment recovery rule exists to fill pages omitted by the
        # model between LOD and the petition. It must not repaint pages which
        # Llama already assigned to a different coherent document.
        front_fill_only = _copy_page_parts(page_parts)
        for page, labels in front_candidate.items():
            original_labels = parts_on_page((llama_page_parts or {}).get(page))
            if not original_labels or original_labels == ["Impugned Order"]:
                front_fill_only[page] = list(parts_on_page(labels))
        apply_guarded_post_map(
            "front_impugned_judgment",
            front_fill_only,
            reason="bounded_challenged_judgment_before_petition",
            evidence=("judgment_opening", "following_petition_boundary"),
        )
        index_supported_pages = [
            change.page
            for change in reconciliation_changes
            if "master_index_and_folio" in change.evidence
        ]
        annexure_candidate = _force_annexure_nesting(
            page_parts,
            texts,
            len(units),
            strict_continuity=True,
            preserve_pages=index_supported_pages,
        )
        stamped_annexure_owner: dict[int, str] = {}
        for run_start, run_end, run_label in _annexure_run_bounds(
            texts, len(units)
        ):
            for source_page in range(run_start, run_end + 1):
                stamped_annexure_owner[source_page] = run_label
        protected_boundary_starts = {
            int(segment.get("start_page") or 0)
            for segment in authoritative_segments
            if bool(segment.get("protected"))
        }
        if not authoritative_segments:
            protected_boundary_starts = {
                int(page) for page in authoritative_boundary_pages
            }
        for page in protected_boundary_starts:
            old_labels = parts_on_page(page_parts.get(page))
            new_labels = parts_on_page(annexure_candidate.get(page))
            if (
                len(old_labels) == len(new_labels) == 1
                and family_split_name(old_labels[0]) == ANNEXURE_FAMILY
                and family_split_name(new_labels[0]) == ANNEXURE_FAMILY
                and old_labels != new_labels
                and annexure_label_from_text(texts.get(page, "")) is None
                and not (
                    old_labels[0] in {"Annexure", "Annexures"}
                    and stamped_annexure_owner.get(page) == new_labels[0]
                )
            ):
                annexure_candidate[page] = list(old_labels)
        annexure_candidate = _preserve_directly_opened_parent_segments(
            page_parts,
            annexure_candidate,
            classifications,
            page_count=len(units),
        )
        apply_guarded_post_map(
            "annexure_nesting",
            annexure_candidate,
            reason="stamped_annexure_continues_until_independent_boundary",
            evidence=("annexure_stamp", "next_document_boundary"),
        )
        # A scanned Index can identify an exact document span even when the
        # pages' own folio OCR is unreadable. Apply only unique date/case or
        # purpose-matched openings with a verified following boundary.
        apply_guarded_post_map(
            "strong_index_content_spans",
            _apply_strong_index_content_spans(page_parts, texts, len(units)),
            reason="unique_index_row_matches_document_opening_and_next_boundary",
            evidence=("index_row", "document_opening", "following_boundary"),
            include_index_evidence=True,
        )
        apply_guarded_post_map(
            "early_record_of_proceedings",
            _restore_early_record_of_proceedings(page_parts, texts, len(units)),
            reason="record_of_proceedings_continuation_before_next_heading",
            evidence=("record_of_proceedings_opening", "next_document_heading"),
        )
        apply_guarded_post_map(
            "cited_annexure_ranges",
            _apply_cited_annexure_ranges(page_parts, texts, len(units)),
            reason="index_inventory_and_two_sided_folio_corroboration",
            evidence=(
                "explicit_annexure_page_range_citation",
                "index_inventory",
                "two_sided_folio_offset",
            ),
            include_index_evidence=True,
        )
        lower_court_map, lower_court_evidence = _restore_annexed_lower_court_petitions(
            page_parts, texts, len(units)
        )
        apply_guarded_post_map(
            "lower_court_petition_ownership",
            lower_court_map,
            reason="lower_court_petition_cannot_be_sci_main_petition",
            evidence_by_page=lower_court_evidence,
        )
        # Handwriting OCR can confuse an Annexure identifier with an adjacent
        # folio (for example A/16 at folio 118 becomes A/10 or A-118). The
        # complete master-Index range plus a strongly supported physical/folio
        # offset is more reliable than that single-page reading. Reassert this
        # guarded invariant after stamp-based nesting so the bad OCR label
        # cannot reclaim the first page of the correct indexed Annexure.
        final_index_candidate = _apply_indexed_annexure_ranges(
            page_parts, texts, len(units)
        )
        apply_guarded_post_map(
            "final_indexed_annexure_ranges",
            final_index_candidate,
            reason="master_index_and_folio_override_conflicting_handwritten_stamp",
            evidence=("master_index_range", "printed_folio_offset"),
            include_index_evidence=True,
        )
        # Two high-specificity Index repairs may safely override a weak Llama
        # owner: a real SCI application opening, or an outer annexure stamp
        # whose number alone conflicts with a verified Index/folio span. Apply
        # the complete candidate run, never an isolated continuation page.
        trusted_index_map = _copy_page_parts(page_parts)
        candidate_pages = sorted(final_index_candidate)
        cursor = 0
        while cursor < len(candidate_pages):
            start = candidate_pages[cursor]
            candidate_labels = tuple(parts_on_page(final_index_candidate[start]))
            end = start
            while (
                cursor + 1 < len(candidate_pages)
                and candidate_pages[cursor + 1] == end + 1
                and candidate_pages[cursor + 1]
                not in {int(page) for page in authoritative_boundary_pages}
                and tuple(
                    parts_on_page(final_index_candidate[candidate_pages[cursor + 1]])
                )
                == candidate_labels
            ):
                cursor += 1
                end = candidate_pages[cursor]
            changed = any(
                tuple(parts_on_page(page_parts.get(page))) != candidate_labels
                for page in range(start, end + 1)
            )
            trusted_opening = bool(
                changed
                and len(candidate_labels) == 1
                and (
                    (
                        family_split_name(candidate_labels[0]) == "Application"
                        and page_starts_application(texts.get(start, ""))
                    )
                    or (
                        family_split_name(candidate_labels[0]) == ANNEXURE_FAMILY
                        and annexure_label_from_text(texts.get(start, "")) is not None
                    )
                )
            )
            if trusted_opening:
                for page in range(start, end + 1):
                    trusted_index_map[page] = list(candidate_labels)
            cursor += 1
        apply_guarded_post_map(
            "verified_index_opening_ranges",
            trusted_index_map,
            reason="verified_index_span_with_explicit_outer_opening",
            evidence=("master_index_range", "printed_folio_offset", "outer_opening"),
            include_index_evidence=True,
        )
        apply_guarded_post_map(
            "final_explicit_master_index_pages",
            _restore_explicit_master_index_pages(page_parts, texts),
            reason="explicit_master_index_heading_overrides_row_content",
            evidence=("index_heading", "master_index_columns"),
        )
        apply_guarded_post_map(
            "model_bracketed_annexure_continuations",
            _restore_model_bracketed_annexure_continuations(
                page_parts,
                llama_page_parts or {},
                texts,
                len(units),
            ),
            reason="consecutive_annexure_boundaries_and_stable_folio_offset",
            evidence=("model_annexure_boundaries", "printed_folio_offset"),
        )
        apply_guarded_post_map(
            "explicit_llama_outer_ownership",
            _restore_explicit_llama_owned_segments(
                page_parts,
                llama_page_parts or {},
                texts,
                authoritative_boundary_pages,
            ),
            reason="model_range_opening_prints_exact_outer_annexure_owner",
            evidence=(
                "llama_physical_boundary",
                "explicit_outer_annexure_label",
            ),
        )
        stop_operation = next(
            (
                item
                for item in reversed(reconciliation_operations)
                if item.operation_type == "reconciliation_stop"
            ),
            None,
        )
        reconciliation_summary = {
            "status": (
                "completed_legacy_unchecked"
                if reconciliation_mode == "legacy"
                else "completed"
            ),
            "max_iterations": 3,
            "iterations": sum(
                item.operation_type == "reconciliation_pass"
                and item.status == "evaluated"
                for item in reconciliation_operations
            ),
            "model_call_budget": 0,
            "model_calls": 0,
            "stop_reason": (
                "legacy_direct_mutation"
                if reconciliation_mode == "legacy"
                else stop_operation.reason
                if stop_operation
                else "no_operations"
            ),
            "accepted": sum(
                item.status == "accepted" for item in reconciliation_operations
            ),
            "dismissed": sum(
                item.status == "dismissed" for item in reconciliation_operations
            ),
            "rejected": sum(
                item.status in {"rejected", "rolled_back"}
                for item in reconciliation_operations
            ),
            "left_for_review": sum(
                item.status == "left_for_review" for item in reconciliation_operations
            ),
        }
    # With repair disabled, preserve the supplied Llama ownership map. The
    # extracted page analysis and structural audit still run; this is the
    # compatibility path, not a way to bypass mandatory parsing.

    repaired_labels = {
        page: parts_on_page(names)[0]
        for page, names in page_parts.items()
        if parts_on_page(names)
    }
    logical_docs = build_logical_documents(repaired_labels, classifications)
    segment_classifications = classify_complete_segments(page_parts, units)

    ocr_pages = [unit.pdf_page for unit in units if unit.requires_ocr]
    return StructureSplitResult(
        page_units=list(units),
        classifications=classifications,
        boundaries=boundaries,
        logical_documents=logical_docs,
        page_parts=page_parts,
        duplicates=duplicates,
        ocr_needed_pages=ocr_pages,
        reconciliation_changes=reconciliation_changes,
        llama_boundary_proposals=llama_boundary_proposals,
        segment_classifications=segment_classifications,
        reconciliation_operations=reconciliation_operations,
        reconciliation_summary=reconciliation_summary,
        assignment_events=assignment_events,
        protected_segments=[
            dict(segment)
            for segment in authoritative_segments
            if bool(segment.get("protected"))
        ],
    )
