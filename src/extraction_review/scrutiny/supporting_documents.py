"""Resolve affirmative affidavit routes without imposing the other branch."""

import re

from ..document_parts import parts_on_page, required_parts_for_defect
from .schema import EvidenceRef, _set_accuracy_outcome
from .source_inventories import matches_matter_title


def apply_supporting_affidavit_policy(defect, response, layout, chunks, visual_index):
    if not layout or response.status == "not_applicable":
        return response
    wording = defect.requirement.casefold()
    parts = required_parts_for_defect(defect)
    supporting = parts == ["Affidavit"] and "supported by an affidavit" in wording
    true_copy_route = "Annexures" in parts and all(
        word in wording for word in ("affidavit", "uncertified", "true copies")
    )
    if not supporting and not true_copy_route:
        return response
    if supporting and any(e.state != "present" for e in response.elements):
        # Presence/support does not settle a separately identified execution,
        # date or attestation issue. Those need their own actual evidence.
        return response
    pages = {
        n: p
        for n, p in layout.items()
        if "Affidavit" in parts_on_page(p.get("document_part"))
    }
    if not pages:
        return response
    if not matches_matter_title(
        "\n".join(
            str(p.get("markdown") or p.get("text") or "") for p in pages.values()
        ),
        layout,
    ):
        return response
    index = visual_index or {}
    quality = {
        item.get("page"): item
        for item in index.get("quality_assessments") or []
        if isinstance(item, dict)
    }
    if not set(pages).issubset(set(index.get("pages") or [])) or not all(
        quality.get(n, {}).get("readable") is True for n in pages
    ):
        return response
    marks = [
        m
        for m in index.get("marks") or []
        if isinstance(m, dict) and m.get("page") in pages
    ]

    def confident(mark):
        try:
            return float(mark.get("confidence", 0)) >= 0.85
        except (ValueError, TypeError):
            return False

    signed = any(
        m.get("marking_type") == "signature_like_mark"
        and m.get("signature_role") in {"deponent", "petitioner"}
        and confident(m)
        for m in marks
    )
    notarised = any(
        m.get("marking_type") == "notary_seal" and confident(m) for m in marks
    )
    if (
        not signed
        or not notarised
        or any(
            f.get("page") in pages
            for f in index.get("failures") or []
            if isinstance(f, dict)
        )
    ):
        return response
    pattern = (
        r"(?:copies\s+of\s+the\s+documents\s+annexed\s+to\s+the\s+SLP|annexures).{0,100}true\s+copies.{0,140}record\s+of\s+the\s+courts?\s+below"
        if true_copy_route
        else r"(?:accompanying|SLP|petition).{0,500}(?:facts\s+stated\s+therein|contents).{0,100}true\s+and\s+correct"
    )
    for number, page in pages.items():
        text = str(page.get("markdown") or page.get("text") or "")
        clean = re.sub(r"<[^>]+>|[*_#]", "", text)
        if not re.search(pattern, " ".join(clean.split()), re.IGNORECASE):
            continue
        # Keep a real source paragraph, not a generated observation as a quote.
        paragraphs = re.split(r"\n\s*\n", text)
        quote = next(
            (
                p
                for p in paragraphs
                if re.search(r"true\s+(?:and\s+correct|copies)", p, re.IGNORECASE)
            ),
            "",
        )
        if not quote:
            continue
        chunk = next((c for c in chunks if c.get("page") == number), {})
        response.evidence = [
            EvidenceRef(page=number, chunk_id=chunk.get("excerpt_id"), quote=quote)
        ]
        return _set_accuracy_outcome(
            response,
            status="compliant",
            conclusive=True,
            summary="The attached affidavit affirms the annexed documents as true copies of the courts-below record."
            if true_copy_route
            else "A signed and attested supporting affidavit is attached.",
            observed=f"Physical page {number} contains the supporting affirmation; the affidavit has a deponent's signature and a notarial mark in the inspected images.",
            conclusion="The affidavit alternative is satisfied; separate certification of every copy is not additionally required by this check."
            if true_copy_route
            else "The factual-support requirement is satisfied; separate affidavit-particulars checks remain independent.",
        )
    return response
