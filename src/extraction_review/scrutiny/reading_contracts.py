"""Evidence-reading instructions derived from the loaded DB requirement.

These select what to inspect, not a legal verdict or an acceptance exception.
The pinned requirement and its AI Note remain the source of obligations.
"""

from __future__ import annotations

import re
from typing import Any

from .rules import check_requirement


def reading_contracts(defect: Any) -> list[str]:
    requirement = check_requirement(defect).casefold()
    profile = str(getattr(defect, "decision_profile", None) or "").casefold()
    instructions = []
    if "original set" in requirement and "signatur" in requirement:
        instructions.append(
            "Inspect the actual submitted petition and each application's prescribed "
            "execution block. Do not demand an independent authenticity or original-paper "
            "certificate unless the pinned rule requires one. A scanned filing does not "
            "by itself establish that its execution blocks belong to a different copy set. "
            "Where the record actually identifies multiple sets or a copy-only packet, "
            "resolve that source identity explicitly. Keep signature presence separate "
            "from authentication of the signer or of physical ink. The primary-document "
            "list locates evidence; it does not impose a new signature obligation on "
            "every auxiliary document. Enumerate the petition and every application "
            "execution block as the required elements. Do not create an unresolved "
            "separate Memo of Parties signature element where the parties form part "
            "of the signed petition and no separate prescribed execution is established."
        )
    if (
        "main petition" in requirement
        and "application" in requirement
        and re.search(r"description|represent(?:ing|ation)|whether", requirement)
        and re.search(r"counsel|advocate", requirement)
    ):
        instructions.append(
            "Enumerate the Main Petition and every current Application by slot and "
            "title, then read each actual closing counsel designation. Keep the typed "
            "represented-side description separate from physical signature verification. "
            "A readable 'AOR for Appellant' or 'Advocate for Petitioner' establishes that "
            "description even if an image signature observation names only FILED BY. "
            "Apply the pinned requirement to each closing block; a signature observation "
            "neither supplies a missing description nor erases a readable one."
        )
    if profile == "office_report_delay" or (
        "office report" in requirement and "limitation" in requirement
    ):
        instructions.append(
            "Read the Office Report as a form: separate printed within-time/barred-by-time "
            "alternatives from completed answers. Establish fresh filing versus re-filing "
            "from actual entries before applying the DB AI Note's branch. Inspect the filing "
            "and re-filing day fields independently. A completed N.A./nil answer is not blank. "
            "Preserve any genuinely blank applicable field; do not replace it with an alleged "
            "contradiction between unselected template clauses."
        )
    if "listing proforma" in requirement and re.search(r"\b6\b", requirement):
        instructions.append(
            "Inspect every applicable subfield of Columns 6 and 7 in the original table, "
            "including side cells and continuation rows. Quote the actual answer against "
            "its own label. Distinguish a blank from N.A./nil and a filled but potentially "
            "nonresponsive answer. Explain the precise deficiency under the pinned rule; "
            "do not report a filled field as blank or silently invent an answer format."
        )
    if profile == "memo_side_representation" or (
        "memo of appearance" in requirement and "appearing for" in requirement
    ):
        instructions.append(
            "Read the complete current combined Vakalatnama/Memo, including the closing "
            "counsel designation. Distinguish printed Petitioner/Appellant/Respondent options "
            "from an actual represented-side assertion. Use the DB Note's allowed body or "
            "closing designation; do not require a particular checkbox unless configured. "
            "Preserve conflicting completed designations and any independent execution defect."
        )
    if all(word in requirement for word in ("drafting", "filing", "date")):
        instructions.append(
            "Bind each date to its source label and role before comparing drafting and "
            "filing. A single unlabelled closing date does not establish both dates. "
            "If the role or authoritative counterpart remains unknown, name that exact "
            "uncertainty; do not label an unknown date as confirmed or infer a late filing."
        )
    if re.search(r"vernacular|translation", requirement):
        instructions.append(
            "Identify the document, page, region and actual non-English content. Distinguish "
            "the substantive body from a seal, stamp, signature or quoted historical record. "
            "Apply the DB rule and AI Note to that content; incidental script alone does not "
            "establish that the entire document body is vernacular. Evaluate any permitted "
            "translation/exemption route and its coverage separately."
        )
    if profile == "certified_copy_endorsement" or (
        "certified copy" in requirement and "impugned" in requirement
    ):
        instructions.append(
            "Identify the challenged order, then inspect its certification region and "
            "continuations. A QR code, court logo, counsel's TRUE COPY mark or a narrative "
            "reference to some other certified document is not by itself issuing-court "
            "certification. Test the corresponding certified-copy exemption application "
            "where the DB permits it. Record which route was established and for which order."
        )
    if "certificate" in requirement and "additional" in requirement:
        instructions.append(
            "Read the entire matter-matched certificate clause by clause. Separately assess "
            "record-below scope, additional facts/documents/grounds, necessary annexures and "
            "petitioner's instructions to the extent the DB requires them. Test any exception "
            "against its actual application. Explain a genuinely uncovered element without "
            "demanding exact wording or accepting one clause as proof of every other clause."
        )
    if re.search(r"\bdied\b", requirement) or (
        "substitution" in requirement and "limitation" in requirement
    ):
        instructions.append(
            "Establish the current filing's death/substitution trigger before demanding an "
            "LR application or delay-condonation application. Distinguish a present request "
            "from a historical recital. If timeliness matters, identify the governing clock "
            "and actual relevant dates; absence of an unrelated new Main Petition is not "
            "proof that this trigger exists."
        )
    if "impleadment" in requirement or "intervention" in requirement:
        instructions.append(
            "Classify the actual current application from its complete relief and prayer. "
            "Distinguish LR substitution, impleadment and intervention, then apply exactly "
            "the DB trigger. Neither a missing intervention heading nor the isolated word "
            "implead settles the scope. Identify the affected applicant and address source."
        )
    if all(term in requirement for term in ("party", "court below", "permission")):
        instructions.append(
            "Enumerate every named candidate petitioner in the complete current "
            "cause-title table, including numbered added rows, continuations and "
            "positioned text omitted from parsing. The structured record's first "
            "petitioner is not an exhaustive party list. Compare each actual current "
            "petitioner with the parties below, then identify any permission "
            "application for that person. A match for the first petitioner cannot "
            "make the check N/A for all parties. Where an added name overlaps the "
            "VERSUS row or lacks a clear role cell, inspect that exact table region "
            "and identify the name and role ambiguity; do not silently omit the row "
            "or invent a petitioner role from its row number."
        )
    if "prayer" in requirement and (
        "relief" in requirement
        or re.search(
            r"\b(?:must|shall)\b.{0,50}\b(?:contain|include|state|set out)\b.{0,35}\bprayer\b",
            requirement,
        )
    ):
        instructions.append(
            "Read the complete relevant prayer through same-document page continuations. "
            "A PRAYER heading at a page boundary is not the end of the relief. Keep Main "
            "Prayer, interim prayer and each application's prayer separate; do not transfer "
            "a missing or present request between them."
        )
    return instructions
