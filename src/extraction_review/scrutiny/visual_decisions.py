"""Narrow decisions from individually inspected pages and signing regions."""

import math
import re

from ..document_parts import chunks_cover_part, parts_on_page, required_parts_for_defect
from .page_evidence import _page_number_box, _refs
from .rules import check_requirement
from .schema import _move_to_review, _set_accuracy_outcome


def _confident(value):
    return (
        isinstance(value, (float, int))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0.85 <= value <= 1
    )


def _overlap(a, b):
    if not _page_number_box(a) or not _page_number_box(b):
        return False
    ax, ay, bx, by = (float(box[key]) for box in (a, b) for key in ("x", "y"))
    aw, ah, bw, bh = (
        float(box.get(short, box.get(long)))
        for box in (a, b)
        for short, long in (("w", "width"), ("h", "height"))
    )
    return max(ax, bx) < min(ax + aw, bx + bw) and max(ay, by) < min(ay + ah, by + bh)


def apply_identified_visual_failure_policy(
    defect, response, layout, chunks, visual_index, *, scope_complete=False
):
    """One proved material failure suffices; an unreadable region proves no omission."""
    if not layout or not isinstance(visual_index, dict):
        return response
    wording = check_requirement(defect)
    required = required_parts_for_defect(defect)
    pages = {
        n
        for n, p in layout.items()
        if isinstance(p, dict)
        and any(
            chunks_cover_part(
                [{"chunk_kind": "page", "document_part": p.get("document_part")}], part
            )
            for part in required
        )
    }
    failed = {
        f.get("page") for f in visual_index.get("failures") or [] if isinstance(f, dict)
    }
    quality, duplicates = {}, set()
    for item in visual_index.get("quality_assessments") or []:
        if not isinstance(item, dict):
            continue
        n = item.get("page")
        if n in quality:
            duplicates.add(n)
        quality[n] = item
    eligible = pages.intersection(visual_index.get("pages") or []) - failed - duplicates
    legibility = re.search(
        r"\b(?:il)?legible\b|\blegibility\b|\bdim\s+impression\b",
        wording,
        re.IGNORECASE,
    ) and not re.search(
        r"font\s+size|spacing|margin|paper\s+size|signature|attest",
        wording,
        re.IGNORECASE,
    )
    if legibility:
        bad = []
        for n in sorted(eligible):
            item = quality.get(n, {})
            issue = str(item.get("issue") or "").strip()
            incidental = re.search(
                r"stamp|seal|margin|signature|page\s+number", issue, re.IGNORECASE
            ) and not re.search(
                r"body|paragraph|particulars|material\s+(?:text|content)|overlap.*text|text.*overlap",
                issue,
                re.IGNORECASE,
            )
            if (
                item.get("readable") is False
                and issue
                and not incidental
                and _confident(item.get("confidence"))
            ):
                bad.append(n)
        replacement_route = re.search(
            r"typed|written\s+copy|accompanied", wording, re.IGNORECASE
        )
        candidates = any(
            re.search(
                r"(?im)^\s*[#*_ ]*(?:TRUE\s+)?(?:TYPED|CLEAR)\s+COPY\b",
                str(p.get("markdown") or p.get("text") or ""),
            )
            for p in layout.values()
            if isinstance(p, dict)
            and "Index" not in parts_on_page(p.get("document_part"))
        )
        if not bad or (replacement_route and (not scope_complete or candidates)):
            return response
        refs = _refs(bad, layout, chunks)
        if not refs:
            return response
        response = _set_accuracy_outcome(
            response,
            status="defect_found",
            conclusive=True,
            summary="An identified filed page has illegible material content.",
            observed="; ".join(
                f"Physical page {n}: {quality[n]['issue']}" for n in bad
            ),
            conclusion="The identified material content is not legible."
            + (
                " No corresponding clear substitute was identified in the complete inspected scope."
                if replacement_route
                else ""
            ),
        )
        response.evidence = refs
        response.confidence = min(
            response.confidence, *(quality[n]["confidence"] for n in bad)
        )
        return response
    if re.search(
        r"seriatim|bracket|(?:properly|duly)\s+executed", wording, re.IGNORECASE
    ):
        for n in sorted(eligible):
            fields = [
                f
                for f in quality.get(n, {}).get("signature_fields") or []
                if isinstance(f, dict)
                and f.get("role") == "executant"
                and f.get("state") == "present"
                and f.get("readable") is True
                and f.get("label")
                and f.get("reason")
                and _page_number_box(f.get("bbox"))
                and _confident(f.get("confidence"))
            ]
            # Duplicate observations of one mark cannot prove multiple executants.
            if (
                len(fields) < 2
                or any(
                    _overlap(a["bbox"], b["bbox"])
                    for i, a in enumerate(fields)
                    for b in fields[i + 1 :]
                )
                or not any(f.get("identifier_state") == "absent" for f in fields)
            ):
                continue
            refs = _refs([n], layout, chunks)
            if not refs:
                continue
            if re.search(r"seriatim|bracket", wording, re.IGNORECASE):
                response = _set_accuracy_outcome(
                    response,
                    status="defect_found",
                    conclusive=True,
                    summary="An executant mark lacks the required identifying label.",
                    observed=f"Physical page {n}: individually inspected executant regions show a missing serial number or bracketed name.",
                    conclusion="The identification requirement is not satisfied; mark presence does not authenticate the handwriting.",
                )
            elif response.status == "compliant":
                response = _move_to_review(
                    response,
                    gap="ambiguous",
                    detail=f"Physical page {n} has multiple executant marks without adequate identifying labels; execution by every named party cannot be established from mark presence alone.",
                )
                response.review_reason = response.gap_detail
            else:
                return response
            response.evidence = refs
            response.confidence = min(
                response.confidence, *(f["confidence"] for f in fields)
            )
            return response
    if not re.search(
        r"signature|\bsigned\b|\bsign\b", wording, re.IGNORECASE
    ) or re.search(
        r"seriatim|bracket|(?:properly|duly)\s+executed|initial|code\s+number|date",
        wording,
        re.IGNORECASE,
    ):
        return response
    roles = set()
    if re.search(r"advocate|\bAOR\b", wording, re.IGNORECASE):
        roles.add("advocate")
    if re.search(r"deponent", wording, re.IGNORECASE):
        roles.add("deponent")
    for n in sorted(eligible):
        fields = quality.get(n, {}).get("signature_fields") or []
        for field in fields:
            if not isinstance(field, dict) or not (
                field.get("state") == "absent"
                and field.get("readable") is True
                and field.get("role")
                in (roles or {"advocate", "executant", "deponent"})
                and field.get("label")
                and field.get("reason")
                and _page_number_box(field.get("bbox"))
                and _confident(field.get("confidence"))
            ):
                continue
            if (
                re.search(r"name\s*(?:/|or)\s*signature", wording, re.IGNORECASE)
                and field.get("name_state") != "absent"
            ):
                continue
            if any(
                isinstance(other, dict)
                and other.get("state") != "absent"
                and other.get("role") == field["role"]
                for other in fields
            ):
                continue
            if any(
                isinstance(mark, dict)
                and mark.get("page") == n
                and mark.get("marking_type") == "signature_like_mark"
                and _confident(mark.get("confidence"))
                and _overlap(field["bbox"], mark.get("bbox"))
                for mark in visual_index.get("marks") or []
            ):
                continue
            refs = _refs([n], layout, chunks)
            if not refs:
                continue
            response = _set_accuracy_outcome(
                response,
                status="defect_found",
                conclusive=True,
                summary="A required signing region is unsigned.",
                observed=f"Physical page {n}, {field['label']}: {field['reason']}",
                conclusion="The specifically inspected signing region has no signature-like mark.",
            )
            response.evidence = refs
            response.confidence = min(response.confidence, field["confidence"])
            return response
    return response
