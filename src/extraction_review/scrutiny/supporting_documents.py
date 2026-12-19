"""Resolve affirmative affidavit routes without imposing the other branch."""

import html
import re

from ..document_parts import parts_on_page, required_parts_for_defect
from .rules import check_requirement
from .schema import EvidenceRef, _set_accuracy_outcome
from .source_inventories import annexure_references, matches_matter_title


def _clean(text):
    return html.unescape(re.sub(r"<[^>]+>|[*_#]", "", text or ""))


def _readable_pages(index, pages):
    quality = {
        q.get("page"): q
        for q in index.get("quality_assessments") or []
        if isinstance(q, dict)
    }
    return (
        bool(pages)
        and index.get("status") == "ok"
        and set(pages).issubset(set(index.get("pages") or []))
        and all(
            quality.get(n, {}).get("readable") is True
            and not quality.get(n, {}).get("issue")
            for n in pages
        )
        and len(
            [
                q
                for q in index.get("quality_assessments") or []
                if isinstance(q, dict) and q.get("page") in pages
            ]
        )
        == len(pages)
        and not any(
            f.get("page") in pages
            for f in index.get("failures") or []
            if isinstance(f, dict)
        )
    )


def _signed_page(index, number, *, advocate=False):
    return any(
        m.get("page") == number
        and m.get("marking_type") == "signature_like_mark"
        and m.get("signature_role")
        in (
            {"advocate", "aor"}
            if advocate
            else {"petitioner", "party_in_person", "petitioner_in_person"}
        )
        and isinstance(m.get("confidence"), (float, int))
        and m["confidence"] >= 0.85
        for m in index.get("marks") or []
        if isinstance(m, dict)
    )


def apply_application_scope_policy(defect, response, layout, *, scope_complete):
    """Use complete current-filing application contents to establish N/A.

    The existence of any Application does not activate every application rule.
    Unknown/unlabelled pages and possible attachments prevent a negative proof.
    """
    if (
        not layout
        or not scope_complete
        or any(
            not parts_on_page(p.get("document_part"))
            or any(
                name.casefold() in {"other", "unidentified", "unclassified"}
                for name in parts_on_page(p.get("document_part"))
            )
            for p in layout.values()
        )
    ):
        return response
    wording = check_requirement(defect).casefold()
    substitution = (
        "party in the court below" in wording
        and "died" in wording
        and "substitution" in wording
    )
    chronology = (
        bool(re.search(r"annexures?\s+to\s+the\s+application", wording))
        and "chronological" in wording
    )
    subsequent = (
        "subsequent application" in wording and "earlier application" in wording
    )
    additional = "additional documents" in wording and "permission" in wording
    if not (substitution or chronology or subsequent or additional):
        return response
    applications = {
        n: p
        for n, p in layout.items()
        if any(
            re.match(r"Application\b", name, re.IGNORECASE)
            for name in parts_on_page(p.get("document_part"))
        )
    }
    if not applications or any(
        not str(p.get("markdown") or p.get("text") or "").strip()
        for p in applications.values()
    ):
        return response
    app_text = _clean(
        "\n".join(
            str(p.get("markdown") or p.get("text") or "") for p in applications.values()
        )
    )
    if not re.search(r"(?im)^\s*APPLICATION\b", app_text):
        return response
    if re.search(
        r"\[(?:unreadable|illegible|unparsed|image.only)", app_text, re.IGNORECASE
    ):
        return response
    groups = {}
    for p in applications.values():
        key = p.get("slot_id") or tuple(parts_on_page(p.get("document_part")))
        groups.setdefault(key, []).append(p)
    for group in groups.values():
        content = _clean(
            "\n".join(str(p.get("markdown") or p.get("text") or "") for p in group)
        )
        if not re.search(r"(?im)^\s*APPLICATION\b", content) or not re.search(
            r"\bprayer\b|\bprayed\b", content, re.IGNORECASE
        ):
            return response  # A cover page alone does not establish attachment absence.
    if subsequent:
        # The old application inside an annexure is evidence of history,
        # not a current subsequent application under the cited bail provision.
        for group in groups.values():
            content = _clean(
                "\n".join(str(p.get("markdown") or p.get("text") or "") for p in group)
            )
            heading = re.split(
                r"\bMOST\s+RESPECTFULLY\s+SHOWETH\b|\bFACTS\b",
                content,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            if not re.search(
                r"APPLICATION\s+(?:FOR|SEEKING)\s+(?:EXEMPTION|CONDONATION)",
                heading,
                re.IGNORECASE,
            ):
                return response
        petition = "\n".join(
            _clean(str(p.get("markdown") or p.get("text") or ""))
            for p in layout.values()
            if "Main Petition" in parts_on_page(p.get("document_part"))
        )
        if not re.search(r"SPECIAL\s+LEAVE\s+PETITION", petition, re.IGNORECASE):
            return response
        summary = "No current subsequent bail application activates this earlier-order attachment check."
        observed = "The current main filing is an SLP. Every complete current application seeks exemption or condonation; a subsequent bail application reproduced inside an Annexure belongs to the earlier proceeding. This does not decide independent SLP attachment requirements."
    elif additional:
        if re.search(
            r"application.{0,100}permission.{0,100}additional",
            app_text,
            re.IGNORECASE | re.DOTALL,
        ):
            return response
        petition = "\n".join(
            _clean(str(p.get("markdown") or p.get("text") or ""))
            for p in layout.values()
            if "Main Petition" in parts_on_page(p.get("document_part"))
        )
        certificate = "\n".join(
            _clean(str(p.get("markdown") or p.get("text") or ""))
            for p in layout.values()
            if "AOR's Certificate" in parts_on_page(p.get("document_part"))
        )
        declared = re.search(
            r"[\"“]?P\s*[-–]\s*(\d+)[\"”]?\s*to\s*[\"“]?P\s*[-–]\s*(\d+).{0,300}record",
            petition,
            re.IGNORECASE | re.DOTALL,
        )
        filed = {
            mark
            for p in layout.values()
            for mark in annexure_references(
                " ".join(parts_on_page(p.get("document_part")))
            )
        }
        if not declared or not filed or not matches_matter_title(certificate, layout):
            return response
        start, end = map(int, declared.group(1, 2))
        if (
            end < start
            or end - start > 2000
            or not filed.issubset({f"P{n}" for n in range(start, end + 1)})
        ):
            return response
        if not re.search(
            r"No additional facts,? documents or grounds have been taken or relied upon",
            certificate,
            re.IGNORECASE,
        ):
            return response
        # Preserve a positive current-filing exception, not merely the
        # model's interpretation of a historical A/number reference.
        if re.search(
            r"(?:additional|new)\s+(?:documents|grounds|material)|not\s+(?:part\s+of|on)\s+the\s+record",
            petition,
            re.IGNORECASE,
        ):
            return response
        if any(
            ref.page in layout
            and " ".join(_clean(ref.quote).split()).casefold()
            in " ".join(
                _clean(
                    str(
                        layout[ref.page].get("markdown")
                        or layout[ref.page].get("text")
                        or ""
                    )
                ).split()
            ).casefold()
            and re.search(
                r"(?:this document|these documents|annexure\s*[A-Z-]*\d+).{0,100}(?:not\s+(?:part\s+of|filed\s+before)|outside).{0,50}(?:record|court)",
                _clean(ref.quote),
                re.IGNORECASE | re.DOTALL,
            )
            for ref in response.evidence
        ):
            return response
        summary = (
            "The current filing declares the filed Annexures part of the record below."
        )
        observed = "The Main Petition's record declaration covers every filed Annexure label, and the matter-matched filing certificate expressly excludes additional facts, documents and grounds. Internal annexure references in the earlier application do not contradict those current-filing declarations."
    elif substitution:
        current_parts = {
            part
            for p in layout.values()
            for part in parts_on_page(p.get("document_part"))
        }
        if not {"Main Petition", "Impugned Order"}.issubset(current_parts):
            return response
        base_pages = [
            p
            for p in layout.values()
            if {"Main Petition", "Impugned Order"}.intersection(
                parts_on_page(p.get("document_part"))
            )
        ]
        if any(
            not str(p.get("markdown") or p.get("text") or "").strip()
            or re.search(
                r"\[(?:unreadable|illegible|unparsed)",
                str(p.get("markdown") or p.get("text") or ""),
                re.IGNORECASE,
            )
            for p in base_pages
        ):
            return response
        context = "\n".join(
            _clean(str(p.get("markdown") or p.get("text") or ""))
            for p in layout.values()
            if {"Main Petition", "Impugned Order", "Application"}.intersection(
                parts_on_page(p.get("document_part"))
            )
        )
        if re.search(
            r"\b(?:died|deceased|death|legal heirs?|substitution|abatement)\b|\bLRs\b",
            context + "\n" + app_text,
            re.IGNORECASE,
        ):
            return response
        summary = "No deceased-party substitution or abatement application activates this affidavit check."
        observed = "The complete current-filing petition, order and application contents do not identify a deceased party or substitution/abatement request. The filed application seeks different relief."
    else:
        if re.search(
            r"\b(?:annex\w*|enclos\w*|attach\w*|appended|exhibit\w*|schedule\w*)\b",
            app_text,
            re.IGNORECASE,
        ):
            return response
        summary = "The filed application contains no annexure set requiring a chronology comparison."
        observed = "The complete application states its facts and prayer without identifying or appending an annexure set. Annexures to the Main Petition do not activate this application-specific check."
    evidence_pages = (
        {
            n: p
            for n, p in layout.items()
            if "AOR's Certificate" in parts_on_page(p.get("document_part"))
            or (
                "Main Petition" in parts_on_page(p.get("document_part"))
                and re.search(
                    r"record",
                    _clean(str(p.get("markdown") or p.get("text") or "")),
                    re.IGNORECASE,
                )
            )
        }
        if additional
        else applications
    )
    response.evidence = [
        EvidenceRef(page=n, quote=str(p.get("markdown") or p.get("text") or ""))
        for n, p in list(evidence_pages.items())[:3]
    ]
    return _set_accuracy_outcome(
        response,
        status="not_applicable",
        conclusive=True,
        summary=summary,
        observed=observed,
        conclusion="This conditional requirement is not applicable to the filed application.",
    )


def apply_representation_declaration_policy(
    defect, response, layout, visual_index, *, scope_complete
):
    """Repair only the proven signer/cure branch; keep independent failures."""
    if not layout or not scope_complete or response.status == "not_applicable":
        return response
    wording = check_requirement(defect).casefold()
    listing = "listing proforma" in wording and "signed" in wording
    fresh_affidavit = (
        bool(re.search(r"re[ -]?filing", wording)) and "fresh affidavit" in wording
    )
    refiling = bool(re.search(r"re[ -]?filing", wording)) and (
        "declaration" in wording or fresh_affidavit
    )
    if not (listing or refiling):
        return response
    part = "Listing Proforma" if listing else "AOR's Declaration"
    pages = {
        n: p for n, p in layout.items() if part in parts_on_page(p.get("document_part"))
    }
    index = visual_index or {}
    if not _readable_pages(index, pages):
        return response
    petition = "\n".join(
        _clean(str(p.get("markdown") or p.get("text") or ""))
        for p in layout.values()
        if "Main Petition" in parts_on_page(p.get("document_part"))
    )
    pip = bool(
        re.search(r"(?im)^\s*(?:petitioner|party)[ -]+in[ -]+person\s*$", petition)
    )
    if pip:
        vakalatnama_pages = {
            n
            for n, p in layout.items()
            if "Vakalatnama" in parts_on_page(p.get("document_part"))
        }
        if any(_signed_page(index, n, advocate=True) for n in vakalatnama_pages):
            return response  # Conflicting current-filing representation evidence.
    proofs = []
    for n, page in pages.items():
        text = _clean(str(page.get("markdown") or page.get("text") or ""))
        date = re.search(
            r"\bDated\s*:\s*(?:\d{1,2}[./-]\d{1,2}[./-]\d{4}|\d{1,2}\s+[A-Z][a-z]+\s+\d{4})",
            text,
            re.IGNORECASE,
        )
        if not date or not _signed_page(index, n, advocate=not pip):
            continue
        if pip and not re.search(
            r"(?im)^\s*(?:petitioner|party)[ -]+in[ -]+person\s*$", text
        ):
            continue
        cure_only = bool(
            re.search(r"all defects.{0,25}(?:duly )?cured", text, re.IGNORECASE)
            and re.search(
                r"except\s+curing\s+(?:the\s+)?defects\s*,?\s*nothing.{0,25}(?:done|changed)",
                text,
                re.IGNORECASE | re.DOTALL,
            )
        )
        if refiling and not cure_only:
            continue
        for element in response.elements:
            if element.state not in {"missing", "incomplete", "not_visible"}:
                continue
            claim = element.name + " " + element.detail
            signer_only = (
                pip
                and bool(re.search(r"AOR|advocate.on.record", claim, re.IGNORECASE))
                and bool(
                    re.search(
                        r"petitioner.in.person|party.in.person|not (?:the |an? )?(?:AOR|advocate)",
                        claim,
                        re.IGNORECASE,
                    )
                )
            )
            cure_claim = (
                refiling
                and cure_only
                and bool(
                    re.search(
                        r"addition|alteration|modif|fresh affidavit|filing history|refiling status",
                        claim,
                        re.IGNORECASE,
                    )
                )
                and not re.search(
                    r"new (?:fact|ground|relief|document)|beyond (?:curing|defect)|not (?:the )?result of curing",
                    element.detail,
                    re.IGNORECASE,
                )
            )
            if signer_only or cure_claim:
                element.state = "present"
                element.detail = (
                    "The signed and dated petitioner-in-person execution satisfies the applicable signer role."
                    if signer_only
                    else "The declaration expressly limits changes to curing defects and states that nothing else was done."
                )
                proofs.append(
                    EvidenceRef(
                        page=n,
                        quote=str(page.get("markdown") or page.get("text") or ""),
                    )
                )
    if (
        proofs
        and len(response.elements) >= 2
        and all(e.state == "present" for e in response.elements)
    ):
        response.evidence.extend(proofs[:1])
        return _set_accuracy_outcome(
            response,
            status="compliant",
            summary="The signed declaration limits the changes to curing defects."
            if refiling
            else "The completed Listing Proforma is signed and dated by the petitioner-in-person.",
            observed="The relevant execution block has a visible signature and date. The established petitioner-in-person route does not require a separate AOR signature."
            if pip
            else "The declaration is signed and dated and expressly excludes changes beyond curing defects.",
            conclusion="The stated signer/declaration objection is not established.",
        )
    if proofs:
        response.evidence.extend(proofs[:1])
        response.observed = (
            "The signed and dated execution block establishes the applicable signer; the declaration limits changes to curing defects."
            if refiling
            else "The Listing Proforma has a signed and dated petitioner-in-person execution block."
        )
        remaining = [e for e in response.elements if e.state != "present"]
        if not any(e.state in {"missing", "incomplete"} for e in remaining):
            response.status = "needs_review"
            response.gap = "ambiguous"
            response.review_reason = response.gap_detail = (
                "The remaining required "
                + (
                    ", ".join(e.name for e in remaining)
                    if remaining
                    else "form/declaration completion elements"
                )
                + " were not verified in this run."
            )
            response.conclusion = ""
        else:
            response.conclusion = (
                "The remaining failed elements are "
                + ", ".join(
                    e.name for e in remaining if e.state in {"missing", "incomplete"}
                )
                + "."
            )
    return response


def apply_supporting_affidavit_policy(defect, response, layout, chunks, visual_index):
    if not layout or response.status == "not_applicable":
        return response
    wording = check_requirement(defect).casefold()
    parts = required_parts_for_defect(defect)
    supporting = parts == ["Affidavit"] and "supported by an affidavit" in wording
    true_copy_route = (
        "Annexures" in parts
        and "uncertified" in wording
        and "true copies" in wording
        and bool(re.search(r"affidavit|affirm", wording))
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
        r"(?:copies\s+of\s+the\s+documents\s+annexed\s+to\s+the\s+SLP|annexures).{0,100}true\s*(?:(?:and|&)\s*correct\s*)?copies"
        if true_copy_route
        else r"(?:accompanying|SLP|petition).{0,500}(?:facts\s+stated\s+therein|contents).{0,100}true\s+and\s+correct"
    )
    if true_copy_route:
        # An affirmation of 'originals' does not by itself prove those originals
        # were in the courts-below record. Preserve that independent condition.
        certificate = "\n".join(
            _clean(str(p.get("markdown") or p.get("text") or ""))
            for p in layout.values()
            if "AOR's Certificate" in parts_on_page(p.get("document_part"))
        )
        affirmation = "\n".join(
            _clean(str(p.get("markdown") or p.get("text") or ""))
            for p in pages.values()
        )
        record_proof = re.search(
            r"record\s+of\s+the\s+courts?\s+below", affirmation, re.IGNORECASE
        ) or (
            matches_matter_title(certificate, layout)
            and re.search(
                r"confined\s+only\s+to\s+the\s+pleadings.{0,160}court\s+whose\s+order\s+is\s+challenged.{0,100}documents\s+relied",
                certificate,
                re.IGNORECASE | re.DOTALL,
            )
        )
        # A model's uncertainty or two different dates cannot defeat affirmative
        # record evidence. Preserve an actual source-supported exclusion instead.
        record_conflict = any(
            ref.page in layout
            and " ".join(_clean(ref.quote).split()).casefold()
            in " ".join(
                _clean(
                    str(
                        layout[ref.page].get("markdown")
                        or layout[ref.page].get("text")
                        or ""
                    )
                ).split()
            ).casefold()
            and re.search(
                r"(?:annexure\s*[A-Z-]*\d+|this document|these documents).{0,100}"
                r"(?:not\s+(?:part\s+of|filed\s+(?:in|before)|produced\s+(?:in|before))|outside).{0,50}(?:record|court)|"
                r"(?:annexure\s*[A-Z-]*\d+|this document).{0,100}another matter",
                _clean(ref.quote),
                re.IGNORECASE | re.DOTALL,
            )
            for ref in response.evidence
        )
        if not record_proof or record_conflict:
            return response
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
                if re.search(
                    r"true\s+(?:and\s+correct|&\s*correct|copies)", p, re.IGNORECASE
                )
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
