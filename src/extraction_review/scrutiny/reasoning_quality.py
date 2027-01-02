"""Identify explanations needing a bounded, evidence-backed second reading."""

from __future__ import annotations

import re
from typing import Any

from ..document_parts import parts_on_page
from .comparison_values import equivalent_court_references, normalize_value
from .reading_contracts import reading_contracts
from .rules import check_requirement

_UNEXPLAINED_COMPARISON = re.compile(
    r"cited evidence does not establish the proposed failure|"
    r"(?:available material|evidence).{0,60}(?:does not permit|cannot).{0,40}compar|"
    r"(?:cause title|party title).{0,90}(?:not available|not shown|cannot be determined)|"
    r"(?:not all|all listed|every).{0,60}annexures.{0,60}(?:not verified|cannot|compar)",
    re.IGNORECASE | re.DOTALL,
)

_VAGUE = re.compile(
    r"\b(?:the cited entr(?:y|ies)\s+(?:does|do|has|have|gives?|contains?|is|are|lacks?|omits?|fails?)\b|the (?:required )?element is (?:not shown|missing)|"
    r"the fact needed to decide|at least one required element|the document can be read in more than one way)\b",
    re.IGNORECASE,
)
_QUOTED = re.compile(r"[“\"]([^”\"\n]{2,160})[”\"]")


def no_prior_petition_proof(defect: Any, layout: dict | None) -> tuple[int, str] | None:
    """Recognise an affirmative equivalent declaration, never absence by search."""
    requirement = check_requirement(defect).casefold()
    if not all(
        term in requirement
        for term in ("declaration", "no other petition", "leave to appeal")
    ):
        return None
    heading = re.compile(
        r"declaration\s+in\s+terms\s+of\s+rule\s*3\s*\(\s*2\s*\)", re.IGNORECASE
    )
    statement = re.compile(
        r"\b(?:the\s+)?(?:petitioner|appellant)s?\s+(?:has|have)\s+not\s+filed\s+"
        r"(?:any|any\s+other|another|other)\s+petition\s+(?:before|in)\s+"
        r"(?:this\s+hon[’']?ble\s+court|this\s+court|the\s+supreme\s+court)\s+"
        r"against\s+the\s+impugned\s+(?:final\s+)?(?:judg(?:e)?ment|order)\b",
        re.IGNORECASE,
    )
    for number, page in (layout or {}).items():
        if not isinstance(page, dict) or "Main Petition" not in parts_on_page(
            page.get("document_part")
        ):
            continue
        raw = str(page.get("markdown") or page.get("text") or "")
        clean = re.sub(r"<[^>]+>|[*_#]", " ", raw)
        found = heading.search(clean)
        if not found:
            continue
        clause = re.split(
            r"\n\s*4[.)]|declaration\s+in\s+terms\s+of\s+rule\s*5",
            clean[found.end() :],
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        clause = " ".join(clause.split())
        if len(clause) > 1800 or re.search(
            r"\b(?:except|however|withdrawn|pending|incorrect|untrue|false)\b|\bnot\s+(?:true|correct)\b",
            clause,
            re.IGNORECASE,
        ):
            continue
        if statement.search(clause):
            source_heading = heading.search(raw)
            if source_heading is None:
                continue
            source_clause = re.split(
                r"\n\s*4[.)]|declaration\s+in\s+terms\s+of\s+rule\s*5",
                raw[source_heading.start() :],
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            return int(number), source_clause.strip()
    return None


def reasoning_repair_reasons(response: Any, defect: Any) -> list[str]:
    reasons: list[str] = []
    wording = check_requirement(defect).casefold()
    party_admission = all(
        term in wording for term in ("party", "court below", "permission")
    )
    substantive_section = "questions of law" in wording or (
        "grounds" in wording and bool(re.search(r"clearly|precisely", wording))
    )
    if (
        response.status not in {"defect_found", "needs_review"}
        and not (party_admission and response.status in {"compliant", "not_applicable"})
        and not (substantive_section and response.status == "compliant")
    ):
        return reasons
    details = " ".join(
        [response.observed, response.conclusion, response.review_reason]
        + [element.detail for element in response.elements]
    )
    if response.status in {"defect_found", "needs_review"}:
        reasons.extend(reading_contracts(defect))
    if re.search(
        r"pages?.{0,90}(?:not identif|not specif|unspecified)|(?:comparison|assessment).{0,60}(?:could not|cannot).{0,40}completed",
        details,
        re.IGNORECASE,
    ):
        reasons.append(
            "Use the individual physical-page observations, not an aggregate readable-page count. Name the affected page and material region. An unidentified concern cannot establish a missing provision."
        )
    if re.search(r"legib|dim impression", wording) and re.search(
        r"blank|unfilled", details, re.IGNORECASE
    ):
        reasons.append(
            "A blank field establishes incompleteness, not illegibility. Assess the actual blurred or overlapping material text and cite its page; keep unrelated blank-field requirements separate."
        )
    if (
        re.search(r"name\s*(?:/|or)\s*signature", wording)
        and response.status == "defect_found"
    ):
        reasons.append(
            "Preserve the printed-name OR signature alternative. Do not require both where the saved rule permits either; identify any genuinely unsigned required region independently."
        )
    if (
        "synopsis" in wording
        and "lengthy" in wording
        and response.status == "needs_review"
    ):
        reasons.append(
            "Resolve whether the filed Synopsis activates the lengthy-Synopsis condition before demanding permission. Do not invent a numerical length threshold. Preserve review if the saved legal standard remains unresolved."
        )
    if re.search(r"chronolog|sequence of dates", wording) and re.search(
        r"conflict|inconsisten|ambiguous|different date", details, re.IGNORECASE
    ):
        reasons.append(
            "Compare the supported candidate dates for each identified event. If all candidates preserve the same chronological order, decide ordering independently of the date-transcription dispute. Preserve review if a supported candidate could reverse the order."
        )
    if party_admission:
        reasons.append(
            "Enumerate every current petitioner row, including cause-title continuations and stray names outside the first matched row. "
            "For each candidate establish its actual role from the original columns, match that person to the lower-court party set, "
            "and evaluate any required permission separately. One matching petitioner does not establish coverage of all petitioners. "
            "Do not convert an ambiguous extra name into a petitioner without its source row and role."
        )
    if (
        "annexure" in wording
        and "uncertified" in wording
        and "true copies" in wording
        and re.search(r"affirm|affidavit", wording)
    ):
        reasons.append(
            "Evaluate the rule's permitted true-copy affirmation route as well as certified-copy endorsements. "
            "Read the current supporting affidavit and record-below declaration before requiring a separate mark on every annexure. "
            "An affirmation does not by itself prove that an unrelated annexure belongs to the appealed-from record; establish that relationship independently."
        )
    if re.search(r"\bgrounds\b", wording) and re.search(r"clearly|precisely", wording):
        reasons.append(
            "Read the entire grounds section, not just its heading. Identify the specific challenged finding, ground and substantive deficiency before alleging inadequate grounds. "
            "A heading or generic opening is not proof that the complete section is adequate or defective; do not invent an unexplained reviewer objection."
        )
    if re.search(r"\bdead|deceased\b", details, re.IGNORECASE) and re.search(
        r"\bstatus\b", wording
    ):
        reasons.append(
            "The role examples in a requirement introduced by 'such as' are not a closed enum. Read the complete deceased-party/LR row and its court columns. "
            "Do not reject the word Dead solely because it is absent from an invented list; establish the actual missing or contradictory procedural position under the pinned rule."
        )
    if "questions of law" in wording:
        reasons.append(
            "Read the complete questions-of-law section through every continuation "
            "page up to the next numbered section. A generic first question does not "
            "prove that later questions are absent or generic. Quote the actual "
            "question and identify the missing legal issue; do not judge the whole "
            "section from its first item."
        )
    if re.search(r"\b(?:relief|award|compensation)\b", wording):
        reasons.append(
            "Establish which relief is actually sought and what the operative order "
            "actually decided. An order admitting an appeal or granting conditional "
            "stay is not itself a fresh compensation award. Alternative reliefs "
            "such as enhancement, reduction and insurer exoneration must not all "
            "be treated as cumulative mandatory prayers. If the catalogue scope "
            "does not resolve applicability, identify that uncertainty."
        )
    if re.search(
        r"did not pair.+same annexure|unavailable for comparison",
        details,
        re.IGNORECASE | re.DOTALL,
    ):
        reasons.append(
            "Rebuild the comparison per annexure. Set the same evidence.entity_id "
            "on its Index, optional List of Dates and filed-document citations. "
            "Do not compare unrelated annexures. Quote the actual conflicting field on "
            "both sources; unavailability is not a failed comparison."
        )
    if "chronolog" in wording and re.search(r"date|year", details, re.IGNORECASE):
        reasons.append(
            "Separate the date-column value, narrative dates and the date on the "
            "actual document. Establish actual attachment order from those documents. "
            "A contradictory narrative year alone is a date inconsistency, not proof "
            "that attachments or date-column rows were filed out of order. Bind each date "
            "to its actual event and role: execution of an older instrument and its later "
            "introduction into the record are different events. Use the role required by "
            "the pinned rule; do not silently substitute one for the other."
        )
    if response.status in {"defect_found", "needs_review"} and re.search(
        r"vernacular|untranslated", wording
    ):
        reasons.append(
            "Identify an actual original-language document and its language before "
            "activating a translation requirement. English translated material alone "
            "does not prove that an untranslated original was filed. Reconcile the "
            "complete page-language evidence, not just first and last examples. "
            "If all relevant documents are established as English, return not_applicable; "
            "do not speculate that another inspected page might be vernacular."
        )
    if (
        "cause title" in wording
        and "status" in wording
        and re.search(r"blank|missing|empty|not stated", details, re.IGNORECASE)
    ):
        reasons.append(
            "Re-read the original cause-title word positions and all table fragments. Role words promoted to a Markdown header still belong to the party row at that vertical position. Identify the actual party and column; preserve a genuinely blank or contradictory role."
        )
    if (
        "refiling" in wording
        and "affidavit" in wording
        and response.status == "needs_review"
    ):
        reasons.append(
            "Evaluate the current matter-matched affidavit against the current draft date and supporting-facts clause. A fresh affidavit is required for material changes on refiling, not merely because a category is selected. If the current affidavit already satisfies every applicable date/support element, unknown filing history alone does not establish an unmet element. Preserve evidence of later material changes or a genuinely stale affidavit."
        )
    if (
        response.status in {"defect_found", "needs_review"}
        and "additional documents" in wording
    ):
        reasons.append(
            "Establish additional material from the current petition, not an A/number reference inside an annexed earlier application. Read the current Rule 5 declaration and matter-matched certificate; identify a source-supported exception before requiring permission."
        )
    if _VAGUE.search(details):
        reasons.append(
            "Identify the actual party, signature block, provision or field; generic references do not explain a filing defect."
        )
    if response.status == "needs_review" and re.search(
        r"no filing.page quotation was grounded|no grounded value|cited value did not come from",
        details,
        re.IGNORECASE,
    ):
        reasons.append(
            "Re-read the affected party/field in its actual source page, including table continuations. "
            "Return a short contiguous quote from that exact block with the source id; a rejected "
            "quotation is not proof that the document or field is missing. Do not substitute another party's block."
        )
    if re.search(r"remaining required.{0,70}not verified", details, re.IGNORECASE):
        reasons.append(
            "Re-evaluate the remaining named requirement elements from the complete source; a corrected signer or declaration does not waive the rest of the check."
        )
    if (
        response.status == "defect_found"
        and re.search(
            r"petitioner[ -]in[ -]person",
            details + " ".join(ref.quote for ref in response.evidence),
            re.IGNORECASE,
        )
        and re.search(r"advocate.on.record|\bAOR\b", details, re.IGNORECASE)
    ):
        reasons.append(
            "Establish the current filing's signer route. A petitioner-in-person signature must not fail solely because the template mentions an AOR; still verify an actual signature, date and every other applicable element."
        )
    if response.status == "defect_found" and re.search(
        r"except\s+curing\s+(?:the\s+)?defects",
        " ".join(ref.quote for ref in response.evidence),
        re.IGNORECASE,
    ):
        reasons.append(
            "Read the complete refiling declaration and its qualifying sentence. Changes expressly limited to curing defects do not prove material alterations beyond defect curing. Identify actual material changes before requiring a fresh affidavit."
        )
    if response.status == "needs_review" and re.search(
        r"matter identity.{0,100}(?:could not|not verified)|"
        r"required.{0,140}from.{0,140}could not be verified|"
        r"(?:no grounded value was found for|cited value did not come from).{0,180}matter identity",
        details,
        re.IGNORECASE,
    ):
        reasons.append(
            "The source-binding of the matter identity must be repaired. Quote short, "
            "contiguous source passages separately for the parties, matter type and case "
            "number; do not splice headings and tables while omitting intervening text. "
            "Return the configured operand ids and explicit comparison_result."
        )
    if (
        response.status == "defect_found"
        and any(
            re.search(r"\bcourt\b", e.name, re.IGNORECASE)
            for e in response.elements
            if e.state in {"missing", "incomplete"}
        )
        and equivalent_court_references(
            [ref.quote for ref in response.evidence if ref.page is not None]
        )
    ):
        reasons.append(
            "The cited court descriptions identify the same High Court and do not "
            "establish different benches. Variants such as 'High Court of Judicature at' "
            "and 'High Court of' are not different court identities. Re-evaluate the "
            "actual court, case number and date; preserve any real bench or case conflict. "
            "For a document-presence check do not invent a separate wording-consistency requirement."
        )
    if response.status == "defect_found" and re.search(
        r"\b(?:satisfies|satisfied|complies with|is compliant with)\b.{0,40}(?:this|the)\s+requirement",
        response.conclusion,
        re.IGNORECASE,
    ):
        reasons.append(
            "The conclusion states that this requirement is satisfied but the status "
            "reports a defect. Resolve every permitted alternative before classifying "
            "a branch as failed, and make the final status, elements and conclusion agree."
        )
    if response.status == "needs_review" and _UNEXPLAINED_COMPARISON.search(details):
        reasons.append(
            "Recheck the actual comparison sources together. A missing quoted value is not "
            "a missing document. Inspect cause-title continuations and identify the exact "
            "annexure or field still unresolved. Do not describe available evidence as unavailable."
        )
    if (
        response.status == "needs_review"
        and response.gap == "ambiguous"
        and not str(response.review_reason or response.gap_detail or "").strip()
    ):
        reasons.append(
            "Name the exact unresolved requirement and the conflicting or unreadable source passage; an ambiguity label alone does not substantiate review."
        )
    if response.status == "defect_found":
        for element in response.elements:
            if element.state not in {"missing", "incomplete"}:
                continue
            if re.search(r"\b(?:name|cause title)\b", element.name, re.IGNORECASE):
                values = _QUOTED.findall(element.detail)
                if len(values) == 2 and normalize_value(
                    values[0], "party_name"
                ) == normalize_value(values[1], "party_name"):
                    # This only requests a fresh reading of the full filing.
                    # An incomplete first quotation is not proof of compliance.
                    reasons.append(
                        "The quoted names are equivalent after typographic normalisation. Recheck the remaining matter identity fields independently."
                    )
            if "declaration" in str(defect.requirement).casefold():
                reasons.append(
                    "Compare the meaning of the declaration, its filer and challenged order; do not demand an exact phrase when an equivalent declaration is present."
                )
    return list(dict.fromkeys(reasons))


def enforce_comparison_inventory(response, expected_items):
    """An assertion about a sample cannot settle the rest of the collection."""
    from .schema import ElementFinding, review_confidence_threshold

    if not expected_items:
        return response
    names = {re.sub(r"\W", "", e.name).casefold(): e for e in response.elements}
    missing = [
        mark for mark in expected_items if "annexure" + mark.casefold() not in names
    ]
    if not missing and response.status != "not_applicable":
        return response
    for mark in missing:
        response.elements.append(
            ElementFinding(
                name=f"Annexure {mark}",
                state="not_visible",
                detail=f"Annexure {mark}: the marking, document description and filing page range were not individually verified by this run.",
            )
        )
    # A specifically grounded mismatch may already prove the filing objection.
    # Missing other rows must not suppress that genuine defect.
    if response.status != "defect_found":
        response.status = "needs_review"
        response.confidence = min(
            response.confidence, review_confidence_threshold() - 0.01
        )
        response.gap = "ambiguous"
        response.review_reason = response.gap_detail = (
            "The comparison remains incomplete for "
            + ", ".join(f"Annexure {mark}" for mark in (missing or expected_items))
            + ": their markings, descriptions and filing page ranges were not individually verified."
        )
    return response


def vague_failed_fields(response: Any) -> list[str]:
    return [
        element.name
        for element in response.elements
        if element.state in {"missing", "incomplete"} and _VAGUE.search(element.detail)
    ]
