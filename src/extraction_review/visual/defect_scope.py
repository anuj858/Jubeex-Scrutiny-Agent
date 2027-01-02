"""Choose vision pages from the defects in a run.

No check id is special-cased. A defect is imaged when its title or requirement
asks for a signature, seal, stamp, sworn execution, or a date written on the
document. The pages come from that defect's ``inspect_parts`` using the
selector already stored for the document. A later catalogue row is picked up
the same way.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any

from ..document_parts import family_split_name, parts_on_page
from ..scrutiny.rules import Defect, check_requirement
from ..scrutiny.source_inventories import application_annexure_scope
from .pages import (
    PageSource,
    _selected_for_document,
    policy_selector,
)

MAX_DEFECT_IMAGES = 4

_INK_RE = re.compile(
    r"\b(?:signatur\w*|signed|notary|notarial|notar\w*|seal|stamp|"
    r"handwritten|thumb\s+impression|duly\s+sworn|attested|attestation)\b",
    re.IGNORECASE,
)
_RENDERED_PAGE_RE = re.compile(
    r"\b(?:legible|illegible|readable|unreadable|dim|blurred|faint|cut\s+edges?|"
    r"clear\s*,?\s*sharp|typed\s+copy|true\s+typed\s+copy|page\s+numbers?\s+"
    r"(?:not\s+)?indicated|paginated|pagination\s+order|running\s+pagination|"
    r"page\s+ranges?|margins?|paper\s+size|font\s+size|spacing)\b",
    re.IGNORECASE,
)
_DATE_ROLE_WORDS = frozenset(
    {
        "same",
        "subsequent",
        "prior",
        "later",
        "earlier",
        "blank",
        "missing",
        "mention",
        "mentions",
        "mentioned",
        "bear",
        "bears",
        "execution",
        "verification",
        "attestation",
        "drafting",
        "signing",
    }
)
_NOT_PAGE_DATE_RE = re.compile(r"\b(?:limitation|impugned)\b", re.IGNORECASE)
# A signature or stamp named only as the place to read a date or a filing
# time is not a request to inspect the ink.
_LANDMARK_RE = re.compile(
    r"(?:below|beside|under|above|near)\s+the\s+(?:judge['’]s\s+)?signature"
    r"|filing(?:\s+and\s+refiling)?\s+(?:history|timestamps?)"
    r"|refiling\s+timestamps?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DefectImagePage:
    """One filing page chosen for a defect."""

    page: int
    local_page: int
    slot_id: str
    document_type: str
    file_id: str | None = None
    file_url: str | None = None
    text: str = ""
    inspection_features: tuple[str, ...] = ()


@dataclass(frozen=True)
class DefectImagePlan:
    """Pages a defect will see, and pages past the four-image cap."""

    check_id: str
    pages: tuple[DefectImagePage, ...]
    leftover_pages: tuple[DefectImagePage, ...]

    @property
    def complete(self) -> bool:
        """True when every selected page fits in one four-image budget."""
        return bool(self.pages) and not self.leftover_pages


def _needs_page_date(text: str) -> bool:
    """True when a sentence asks for a date written on the document itself.

    The date word and the role word must sit near each other. A date of an
    impugned order or a limitation period is not a date filled on the filing.
    """
    for sentence in re.split(r"[\n.]+", text):
        if _NOT_PAGE_DATE_RE.search(sentence):
            continue
        words = [word.lower() for word in re.findall(r"[A-Za-z']+", sentence)]
        for index, word in enumerate(words):
            if word not in {"date", "dates"}:
                continue
            window = words[max(0, index - 8) : index + 9]
            if any(item in _DATE_ROLE_WORDS for item in window):
                return True
            if any(
                item in {"state", "states", "stated"}
                for item in words[max(0, index - 3) : index]
            ):
                return True
    return False


def defect_needs_ink(defect: Defect) -> bool:
    """True when this defect needs a rendered page, field, or ink mark.

    The historical name is retained for API compatibility. Rendering is also
    required for page-quality and geometry facts that OCR text cannot prove.
    Generic Need Review boilerplate is intentionally excluded because only the
    defect title and requirement are examined here.
    """
    config = getattr(defect, "evaluation_config", None)
    modes = (
        {str(mode).strip().lower() for mode in (config or {}).get("modes") or []}
        if isinstance(config, dict)
        else set()
    )
    if "visual" in modes:
        return True
    if "standard" in modes:
        return False
    sections = re.findall(
        r"(?ms)^(TEST|EVIDENCE|GUARDRAILS)\s*$\n(.*?)(?=^[A-Z][A-Z ]+\s*$\n|\Z)",
        str(defect.ai_note or ""),
    )
    substantive = " ".join(body for _name, body in sections)
    text = _LANDMARK_RE.sub(
        " ", f"{defect.defect or ''}\n{defect.requirement or ''}\n{substantive}"
    )
    return bool(
        _INK_RE.search(text) or _RENDERED_PAGE_RE.search(text) or _needs_page_date(text)
    )


def selector_for_document(name: str) -> str:
    """Selector for a catalogue part, or every page when the part is new."""
    return policy_selector(name) or policy_selector(family_split_name(name)) or "all"


def with_slot_files(
    plans: Sequence[DefectImagePlan],
    metadata: Mapping[str, object] | None,
) -> list[DefectImagePlan]:
    """Copy file ids from the filing metadata onto pages that do not have one."""
    files = _slot_files(metadata or {})
    if not files:
        return list(plans)
    updated: list[DefectImagePlan] = []
    for plan in plans:
        updated.append(
            DefectImagePlan(
                check_id=plan.check_id,
                pages=tuple(_with_file(page, files) for page in plan.pages),
                leftover_pages=tuple(
                    _with_file(page, files) for page in plan.leftover_pages
                ),
            )
        )
    return updated


def _slot_files(
    metadata: Mapping[str, object],
) -> dict[str, tuple[str | None, str | None]]:
    found: dict[str, tuple[str | None, str | None]] = {}
    documents = metadata.get("documents")
    if isinstance(documents, list):
        for item in documents:
            if not isinstance(item, Mapping):
                continue
            slot = str(item.get("slot_id") or "").strip()
            if not slot:
                continue
            file_id = str(item.get("file_id") or "").strip() or None
            file_url = str(item.get("file_url") or "").strip() or None
            found[slot] = (file_id, file_url)
    split_files = metadata.get("split_files")
    if isinstance(split_files, Mapping):
        for slot, file_id in split_files.items():
            current = found.get(str(slot), (None, None))
            stored = str(file_id or "").strip() or current[0]
            found[str(slot)] = (stored, current[1])
    return found


def _with_file(
    page: DefectImagePage,
    files: Mapping[str, tuple[str | None, str | None]],
) -> DefectImagePage:
    file_id, file_url = files.get(page.slot_id, (None, None))
    if page.file_id or page.file_url or (not file_id and not file_url):
        return page
    return DefectImagePage(
        page=page.page,
        local_page=page.local_page,
        slot_id=page.slot_id,
        document_type=page.document_type,
        file_id=file_id or page.file_id,
        file_url=file_url or page.file_url,
        text=page.text,
        inspection_features=page.inspection_features,
    )


def visual_targets_for_plans(plans: Sequence[DefectImagePlan]) -> list[Any]:
    """One notary-scan target per physical page the defects selected."""
    from .schema import VisualPageTarget

    by_page: dict[int, VisualPageTarget] = {}
    for plan in plans:
        # Four images is a request size, not a limit on total evidence.
        # The detector already batches and bounds concurrent render requests.
        for page in (*plan.pages, *plan.leftover_pages):
            current = by_page.get(page.page)
            if current is None:
                by_page[page.page] = VisualPageTarget(
                    page=page.page,
                    slot_id=page.slot_id or f"page-{page.page}",
                    local_page=page.local_page,
                    document_types=[page.document_type] if page.document_type else [],
                    file_url=page.file_url,
                    file_id=page.file_id,
                    markdown=page.text,
                    inspection_features=list(page.inspection_features),
                )
                continue
            if page.document_type and page.document_type not in current.document_types:
                current.document_types.append(page.document_type)
            current.inspection_features = list(
                dict.fromkeys([*current.inspection_features, *page.inspection_features])
            )
    return [by_page[number] for number in sorted(by_page)]


def plan_defect_images(
    defects: Sequence[Defect],
    layout: Mapping[int, Mapping[str, object]] | None,
) -> list[DefectImagePlan]:
    """Page plans for the ink defects in this run, in catalogue order."""
    pages = _sources_from_layout(layout or {})
    markdown = _markdown_from_layout(layout or {})
    plans: list[DefectImagePlan] = []
    for defect in defects:
        recovery = _text_recovery_plan(defect, pages, markdown)
        if not defect_needs_ink(defect):
            if recovery:
                plans.append(recovery)
            continue
        owned = application_annexure_scope(defect, layout)
        scoped = (
            pages
            if owned is None
            else [
                p
                for p in pages
                if p.page in owned
                or not any(name.startswith("Annexure") for name in p.document_parts)
            ]
        )
        plan = _plan_one(defect, scoped, markdown)
        if recovery:
            merged = {p.page: p for p in (*plan.pages, *plan.leftover_pages)}
            for page in (*recovery.pages, *recovery.leftover_pages):
                old = merged.get(page.page)
                merged[page.page] = replace(
                    page,
                    inspection_features=tuple(
                        dict.fromkeys(
                            [
                                *(old.inspection_features if old else ()),
                                *page.inspection_features,
                            ]
                        )
                    ),
                )
            values = sorted(merged.values(), key=lambda p: p.page)
            plan = DefectImagePlan(
                defect.check_id,
                tuple(values[:MAX_DEFECT_IMAGES]),
                tuple(values[MAX_DEFECT_IMAGES:]),
            )
        plans.append(plan)
    return plans


def _text_recovery_plan(
    defect: Defect, sources: Sequence[PageSource], markdown: Mapping[int, str]
) -> DefectImagePlan | None:
    """Recover incomplete prayers or counsel descriptions from their own PDFs."""
    wording = check_requirement(defect).casefold()
    prayer = "prayer" in wording and "application" in wording
    execution = (
        re.search(r"description|represent(?:ing|ation)|whether", wording)
        and "application" in wording
        and re.search(r"counsel|advocate", wording)
    )
    if not prayer and not execution:
        return None
    chosen = {}
    if execution:
        for part in ("Main Petition", "Application"):
            for group in _groups_for_part(part, sources):
                ordered = sorted(group, key=lambda p: p.local_page)
                closing = ordered[-2:]
                text = "\n".join(str(markdown.get(p.page) or "") for p in closing)
                if re.search(
                    r"\b(?:AOR|advocate|counsel)\s+for\s+(?:the\s+)?"
                    r"(?:petitioner|respondent|appellant|intervenor)",
                    text,
                    re.IGNORECASE,
                ):
                    continue
                for source in closing:
                    chosen[source.page] = replace(
                        _image_page(source, part, markdown),
                        inspection_features=("source_text",),
                    )
    for group in _groups_for_part("Application", sources):
        if not prayer:
            break
        ordered = sorted(group, key=lambda p: p.local_page)
        for left, right in pairwise(ordered):
            before, after = (
                str(markdown.get(left.page) or ""),
                str(markdown.get(right.page) or ""),
            )
            if right.local_page != left.local_page + 1:
                continue
            if not re.search(
                r"\bP\s*R\s*A\s*Y\s*E\s*R\b", before, re.IGNORECASE
            ) or not before.rstrip().endswith(":"):
                continue
            if len(re.findall(r"[A-Za-z]{2,}", after)) >= 12:
                continue
            for source in (left, right):
                chosen[source.page] = replace(
                    _image_page(source, "Application", markdown),
                    inspection_features=("source_text",),
                )
    if not chosen:
        return None
    pages = sorted(chosen.values(), key=lambda p: p.page)
    return DefectImagePlan(
        defect.check_id,
        tuple(pages[:MAX_DEFECT_IMAGES]),
        tuple(pages[MAX_DEFECT_IMAGES:]),
    )


def _plan_one(
    defect: Defect,
    sources: Sequence[PageSource],
    markdown: Mapping[int, str],
) -> DefectImagePlan:
    chosen: list[tuple[int, DefectImagePage]] = []
    seen: set[int] = set()
    parts = list(defect.inspect_parts or [])
    wording = check_requirement(defect).casefold()
    index_pagination = "Index" in parts and "actual" in wording and "pagin" in wording
    if index_pagination:
        # An Index-only image cannot prove whether the referenced documents'
        # filing folios agree with the Index. Inspect those pages as well.
        parts.extend(label for source in sources for label in source.document_parts)
    if re.search(r"re[ -]?filing", wording) and "fresh affidavit" in wording:
        parts.extend(defect.context_parts or [])
    for name in dict.fromkeys(parts):
        label = str(name).strip()
        if not label:
            continue
        selector = selector_for_document(label)
        for group in _groups_for_part(label, sources):
            wording = f"{defect.defect} {defect.requirement}"
            exhaustive_visual = bool(
                re.search(
                    r"\b(?:legib\w*|readab\w*|pagination|paginated|page numbers?|margins?|paper size|font size|spacing)\b",
                    wording,
                    re.IGNORECASE,
                )
            ) or all(
                word in check_requirement(defect).casefold()
                for word in ("affidavit", "blank", "body")
            )
            picked = (
                [(source, 100) for source in group]
                if exhaustive_visual
                else _selected_for_document(group, selector=selector, markdown=markdown)
            )
            for source, priority in picked:
                if source.page in seen:
                    continue
                seen.add(source.page)
                chosen.append((priority, _image_page(source, label, markdown)))
            # A signature, seal, or execution date is on the closing page.
            # Keep that page even when the selector prefers the first page.
            closing = max(group, key=lambda source: (source.local_page, source.page))
            if closing.page not in seen:
                seen.add(closing.page)
                chosen.append((120, _image_page(closing, label, markdown)))
    features = []
    wording = check_requirement(defect).casefold()
    if index_pagination or re.search(r"paginat|page numbers?", wording):
        features.append("pagination")
    if re.search(r"font\s+size|spacing", wording):
        features.append("typography")
    if "blank" in wording and "body" in wording and "affidavit" in wording:
        features.append("affidavit_blanks")
    if re.search(
        r"signature|\bsigned\b|\bsign\b|execution|executed|seriatim|bracket", wording
    ):
        features.append("signature_fields")
    chosen = [
        (
            priority,
            replace(
                page,
                inspection_features=tuple(
                    [
                        *features,
                        *(
                            ["annexure_mark"]
                            if page.local_page == 1
                            and page.document_type.casefold().startswith("annexure")
                            and re.search(r"\bmarked\b|\bfiling mark", wording)
                            else []
                        ),
                    ]
                ),
            ),
        )
        for priority, page in chosen
    ]
    # The closing page carries the drafting, filing, and execution date.
    # When only four images fit, keep that page ahead of an earlier page.
    chosen.sort(key=lambda item: (-item[0], -item[1].local_page, item[1].page))
    kept = [page for _priority, page in chosen[:MAX_DEFECT_IMAGES]]
    rest = [page for _priority, page in chosen[MAX_DEFECT_IMAGES:]]
    kept.sort(key=lambda page: (page.page, page.local_page))
    rest.sort(key=lambda page: (page.page, page.local_page))
    return DefectImagePlan(
        check_id=defect.check_id,
        pages=tuple(kept),
        leftover_pages=tuple(rest),
    )


def _image_page(
    source: PageSource,
    catalogue_name: str,
    markdown: Mapping[int, str] | None = None,
) -> DefectImagePage:
    concrete = _concrete_label(catalogue_name, source.document_parts)
    return DefectImagePage(
        page=source.page,
        local_page=source.local_page,
        slot_id=source.slot_id,
        document_type=concrete or catalogue_name,
        file_id=source.file_id,
        file_url=source.file_url,
        text=str((markdown or {}).get(source.page) or "")[:2500],
    )


def _sources_from_layout(
    layout: Mapping[int, Mapping[str, object]],
) -> list[PageSource]:
    sources: list[PageSource] = []
    for number in sorted(layout):
        page = layout.get(number)
        if not isinstance(page, Mapping):
            continue
        try:
            global_page = int(number)
        except (TypeError, ValueError):
            continue
        local_raw = page.get("local_page")
        try:
            local_page = int(local_raw) if local_raw is not None else global_page
        except (TypeError, ValueError):
            local_page = global_page
        sources.append(
            PageSource(
                page=global_page,
                slot_id=str(page.get("slot_id") or ""),
                local_page=local_page,
                document_parts=tuple(parts_on_page(page.get("document_part"))),
                file_url=str(page.get("file_url") or "").strip() or None,
                file_id=str(page.get("file_id") or "").strip() or None,
            )
        )
    return sources


def _markdown_from_layout(
    layout: Mapping[int, Mapping[str, object]],
) -> dict[int, str]:
    text: dict[int, str] = {}
    for number, page in layout.items():
        if not isinstance(page, Mapping):
            continue
        try:
            global_page = int(number)
        except (TypeError, ValueError):
            continue
        words = page.get("words") or []
        pieces: list[str] = []
        if isinstance(words, list):
            for word in words:
                if not isinstance(word, Mapping):
                    continue
                token = str(word.get("t") or word.get("text") or "").strip()
                if token:
                    pieces.append(token)
        text[global_page] = str(
            page.get("markdown") or page.get("text") or " ".join(pieces)
        )
    return text


def _part_matches(catalogue_name: str, labels: tuple[str, ...]) -> bool:
    for wanted in parts_on_page(catalogue_name):
        family = family_split_name(wanted).casefold()
        for label in parts_on_page(labels):
            if label.casefold() == wanted.casefold():
                return True
            if family_split_name(label).casefold() == family:
                return True
    return False


def _concrete_label(catalogue_name: str, labels: tuple[str, ...]) -> str:
    for label in labels:
        if label.casefold() == catalogue_name.casefold():
            return label
    family = family_split_name(catalogue_name)
    for label in labels:
        if family_split_name(label) == family:
            return label
    return catalogue_name


def _groups_for_part(
    catalogue_name: str, sources: Sequence[PageSource]
) -> list[list[PageSource]]:
    """One group per filed document, in filing order.

    Annexures and Applications are one catalogue name and many files. Each
    file keeps its own selector.
    """
    buckets: dict[tuple[str, str], list[PageSource]] = {}
    for source in sources:
        if not _part_matches(catalogue_name, source.document_parts):
            continue
        label = _concrete_label(catalogue_name, source.document_parts)
        buckets.setdefault((source.slot_id, label), []).append(source)
    ordered = sorted(buckets, key=lambda key: buckets[key][0].page)
    return [buckets[key] for key in ordered]
