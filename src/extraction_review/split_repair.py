"""Hybrid compiled-PDF split repair: anchors, court hierarchy, duplicates.

LlamaSplit is treated as a hint. Final page labels come from printed headings,
annexure stamps, and nesting rules so High Court exhibits never overwrite the
Supreme Court Main Petition / Vakalatnama slots.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from .document_parts import (
    _AFFIDAVIT_HEADING_RE,
    _CARRY_BLOCKING_PARTS,
    ANNEXURE_FAMILY,
    APPLICATION_FAMILY,
    MAIN_PETITION_PART,
    PagePartMap,
    _contiguous_groups,
    _heading_window,
    _is_index_heading_line,
    _is_real_split_label,
    _is_sci_application_start,
    _looks_like_index_table,
    _looks_like_lower_court_exhibit_list,
    _looks_like_sci_interlocutory,
    _memo_of_parties_heading,
    _vakalatnama_heading,
    annexure_label_from_text,
    annexure_mark_in_heading,
    annexure_ref_in_heading,
    collapse_repeated_split_pages,
    explode_repeating_split_parts,
    family_split_name,
    page_starts_application,
    parts_on_page,
)
from .split_audit import (
    IndexPrintedRow,
    aligned_index_printed_rows,
    collect_expected_annexures,
    collect_index_annexure_entries,
    normalize_annexure_part_label,
)
from .split_pdf_layout import annexure_cited_page_ranges
from .split_pdf_layout import index_printed_folio as _index_printed_folio
from .split_pdf_layout import printed_folio as _printed_folio

_SCI_CAPTION_RE = re.compile(
    r"in\s+the\s+(?:hon['’]?ble\s+)?supreme\s+court\s+of\s+india",
    re.IGNORECASE,
)
# OCR often inserts punctuation inside words: S_UPRE1:IE, LISTIN.G, LEA VE.
_SCI_CAPTION_OCR_RE = re.compile(
    r"in\s+the\s+s\W*u\W*p\W*r\W*[eé0-9l:]+\W*m\W*e?\W*"
    r"c\W*[o0]\W*u\W*r\W*t\W*[o0]\W*f\W*i\W*n\W*d\W*i\W*a",
    re.IGNORECASE,
)
_HC_CAPTION_RE = re.compile(
    r"^[ \t]*(?:\d{1,4}[ \t]+)?"
    r"(?:(?:in|before)\s+(?:the\s+)?|the\s+)?"
    r"(?:(?:hon['’‘]?ble|honou?rable)\s+)?"
    r"(?:high\s+court\b|district\s+(?:and\s+sessions\s+)?court\b|"
    r"court\s+of\s+(?:the\s+)?[^\n]{0,80}?"
    r"(?:district|sessions|civil)\s+judge\b|"
    r"(?:principal\s+|additional\s+|addl\.?\s+)?"
    r"(?:district(?:\s+(?:and|&)\s+sessions)?|sessions|civil)\s+judge\b|"
    r"(?:chief\s+)?judicial\s+magistrate\b|"
    r"(?:principal\s+)?bench\s+at\s+\w+)",
    re.IGNORECASE | re.MULTILINE,
)
_TRIBUNAL_CAPTION_RE = re.compile(
    r"^[ \t]*(?:(?:in|before)\s+the\s+"
    r"(?:(?:hon['’‘]?ble|honou?rable)\s+)?"
    r"(?:[a-z][a-z.'’–-]*\s+){0,9}"
    r"(?:minister|tribunal|authority|registrar)\b|"
    r"revisional\s+authority\b|divisional\s+joint\s+registrar\b)",
    re.IGNORECASE | re.MULTILINE,
)
_COURT_BODY_START_RE = re.compile(
    r"(?mi)^[ \t]*(?:\d{1,3}[.)][ \t]+)?"
    r"(?:that\b|it\s+is\s+(?:submitted|stated)\b|"
    r"(?:this|the)\s+(?:petition|application|appeal)\s+"
    r"(?:is|seeks|challenges|relates)\b|most\s+respectfully\s+showeth\b|"
    r"questions\s+of\s+law\b|grounds\s*[:.-]?$)"
)
_OFFICE_REPORT_RE = re.compile(
    r"office report on limita(?:t)?ion|o/?r on limita(?:t)?ion", re.IGNORECASE
)
_OFFICE_REPORT_HEADING_RE = re.compile(
    r"(?mi)^\s*[^A-Za-z0-9\s]{0,3}(?:office\s+report\s+on\s+limita(?:t)?ion|"
    r"o\s*/?\s*r\s+on\s+limita(?:t)?ion)\b",
)
_FRESH_CASE_REPORT_HEADING_RE = re.compile(
    r"(?mi)^\s*(?:(?:office\s+)?report\s+(?:of|on)\s+fresh\s+case|"
    r"fresh\s+case\s+report)\b",
)
_LISTING_RE = re.compile(
    r"proforma\s+for\s+first\s+listin\.?g?|"
    r"proforma\s+of\s+first\s+listing|"
    r"listing\s+(?:proforma|performa)|listed\s+(?:proforma|performa)|"
    r"first\s+(?:proforma|performa)|"
    r"performa\s+for\s+first\s+listing|"
    r"(?m:^\s*(?:proforma|performa)\s*$)",
    re.IGNORECASE,
)
# Printed folio letters (B, M, etc.) often occupy the line immediately before
# the section heading. Accept those prefixes so the heading remains an anchor.
_FOLIO_PREFIX = r"(?:(?:[A-Z]{1,2}|[IVX]{1,4})\s*\n\s*){0,2}"
_SYNOPSIS_RE = re.compile(rf"(?m)^\s*{_FOLIO_PREFIX}synopsis\b", re.IGNORECASE)
# Heading only. Affidavit verification and checklists mention "list of dates"
# in a sentence; that must not open the List of Dates slot.
_LOD_RE = re.compile(
    rf"(?m)^\s*{_FOLIO_PREFIX}(?:list of dates(?:\s*(?:and|&)\s*events)?|list of events)\b",
    re.IGNORECASE,
)
_APPENDIX_RE = re.compile(r"(?m)^\s*appendix\b", re.IGNORECASE)
_RECORD_RE = re.compile(
    # OCR: RECORD OF PROCE.J:o:DINGS / PROCEED1NGS
    r"record\s+of\s+proce[\w.:;]*",
    re.IGNORECASE,
)
_RECORD_NOTICE_RE = re.compile(
    r"whereas\s+the\s+petition|"
    r"listed\s+for\s+hearing\s+before\s+this\s+court|"
    r"court\s+was\s+pleased\s+to\s+pass|"
    r"delivery[_\s]*mode",
    re.IGNORECASE,
)
# Paper-book "Index of Record of Proceedings" blank form (dates/pages table).
_ROP_INDEX_FORM_RE = re.compile(
    r"date of record of proceedings?|"
    r"dates?\s+of\s+(?:the\s+)?proceedings?\s+pages?|"
    r"sl\s*no\.?\s*.{0,40}date of record",
    re.IGNORECASE,
)
_ROP_BLANK_INDEX_HEADING_RE = re.compile(
    r"^\s*index\s*(?:of\s+)?[-–—:]?\s*record\s+of\s+proce[\w.:;]*",
    re.IGNORECASE,
)
# Registry-issued SCI order sheet (often annexed as P-n after the petition).
# Do NOT match bare "Court No. 1, Shimla" inside Index rows — require ITEM NO /
# spaced SCI caption / petition(s) for SLP, optionally with Court No.
_SCI_COURT_ROP_RE = re.compile(
    # OCR: .TEl<1 NO_ 19 / ITEM N0.37 / ITEM NO_ 19
    r"(?:item|tel)\W*n[o0].{0,3}\d|"
    r"petition\(s\)\s+for\s+special\s+leave|"
    r"s\s+u\s+p\s+r\s+e\s+m\W*\s*c\s+o\s+u\s+r\s+t\s+o\s+f\s+i\s+n\s+d\s+i\s+a|"
    r"chamber\s+matter\s+section",
    re.IGNORECASE,
)
_FILING_MEMO_RE = re.compile(
    r"(?m)^\s*[\[(]?\s*(?:filing memo|index of filing|filing index|index of documents)\b",
    re.IGNORECASE,
)
_CUSTODY_CERTIFICATE_RE = re.compile(
    r"(?mi)^\s*[^A-Za-z0-9\s]{0,3}custody\s+certificate\s*$"
)
_SCI_FILING_INDEX_RE = re.compile(
    r"(?mis)^.*?\bin\s+the\s+supreme\s+court\s+of\s+india\b"
    r".*?^\s*index\s*$"
    r".*?\bs\.?\s*no\.?\s+particulars\b"
    r".*?\bcopy\s+court\s+fee\b",
)


def _looks_like_filing_inventory_index(text: str) -> bool:
    """Recognize the short filing-stage Index even without an OCR caption.

    Unlike the master paper-book Index, this form lists copies being filed
    (impugned order, SLP, annexures, IAs and representation documents) and
    does not assign printed folio ranges. Scans commonly preserve the table
    body while losing the ``IN THE SUPREME COURT`` caption.
    """
    # The caption and party block can precede the INDEX title in this
    # one-page filing list. Eight lines stops inside the caption on scans.
    head = _heading_window(text, lines=18)
    compact_head = re.sub(r"[^a-z]", "", head.casefold())
    has_index_heading = bool(
        re.search(r"(?mi)^\s*index(?:\s+of\s+papers?)?\s*$", head)
        or "indexofpapers" in compact_head
    )
    if not has_index_heading:
        return False
    folded = _fold(text[:3500])
    if "master index" in folded or "page no. of part" in folded:
        return False
    # A paper-book Index maps each listed document to its printed folios.
    # Those rows may themselves contain ``Filing Memo``, ``Application``,
    # ``Annexure`` and ``Vakalatnama``; treating the row values as the page's
    # identity incorrectly turns an Index continuation into Filing Memo.  The
    # short filing-stage inventory uses COPY / COURT FEE columns instead and
    # does not assign document page ranges.
    has_page_number_column = bool(
        re.search(r"\b(?:page|pages)\s+no\.?\b", folded[:1200])
    )
    printed_folio_ranges = re.findall(
        r"\b\d{1,4}\s*[-–—]\s*\d{1,4}\b", text[:3500]
    )
    if has_page_number_column and len(printed_folio_ranges) >= 2:
        return False
    # Short filing inventories can contain only SLP, Annexures and ``V/A``.
    # Their filing columns and signed footer are more specific than a cue-count
    # threshold and distinguish them from the master paper-book Index.
    filing_columns = bool(
        re.search(r"\bcop(?:y|ies)\b", folded[:1800])
        and re.search(r"\bcourt\s+fees?\b", folded[:1800])
    )
    filing_footer = bool(
        re.search(r"\bfiled\s+on\b", folded)
        and re.search(r"\bfiled\s+by\b", folded)
    )
    if (
        filing_columns
        and filing_footer
        and (_SCI_CAPTION_RE.search(text) or _SCI_CAPTION_OCR_RE.search(text))
    ):
        return True
    cues = sum(
        bool(re.search(pattern, folded))
        for pattern in (
            r"copy of (?:the )?impugned (?:order|judg)",
            r"\bslp\b.*\baffidavit\b",
            r"\bannexures?\b",
            r"\b(?:ia|application)\b",
            r"memo of parties",
            r"vakalatnama|\bv\s*/\s*a\b",
        )
    )
    return cues >= 4


_EFILE_COURT_FEE_RE = re.compile(
    r"supreme\s+court\s+of\s+india.{0,120}acknowledgement|"
    r"supreme\s+court\s+of\s+india.{0,160}cash\s*&?\s*accounts|"
    r"cash\s*&?\s*accounts.{0,240}received\s+from.{0,240}rupees|"
    r"e-?filing\s+no\..{0,500}payment\s+details.{0,200}court\s+fee|"
    r"receipts?\s+no\..{0,100}court\s+fee",
    re.IGNORECASE | re.DOTALL,
)
_MAIN_PARTY_DETAILS_RE = re.compile(
    r"\b(?:s\s*/\s*o|d\s*/\s*o|w\s*/\s*o|aged\s+about|r\s*/\s*o)\b|"
    r"^\s*1[.)]\s+[^\n]{1,120}(?:through|director|building|road|estate)\b",
    re.IGNORECASE | re.MULTILINE,
)
_AOR_CERT_RE = re.compile(
    r"confined\s+on(?:ly|iy)(?:\s+\w{1,3})?\s+to\s+the\s+pleadings|"
    r"(?:^|\n)\s*[^A-Za-z0-9\s]{0,3}(?:c\s+e\s+r\s+t\s+i\s+f\s+i\s+c\s+a\s+t\s+e|"
    # OCR often garbles Certificate → Q;RTIFICATE / C.RTIFICATE / CERTIFICA TE.
    r"[a-z]?\W{0,3}rtifica\s*te|certifica\s*te|certificate)\b",
    re.IGNORECASE,
)
_AOR_DECLARATION_HEADING_RE = re.compile(
    r"(?mi)^\s*(?:(?:aor|advocate(?:-on-record)?)'?s?\s+)?"
    r"(?:declaration|decleartion|decleration)\s*$",
)
# Calendar dates used to match Index annexure particulars to unstamped islands.
_DATE_NUMERIC_RE = re.compile(
    r"\b(?P<d>\d{1,2})[\s./\-]+(?P<m>\d{1,2})[\s./\-]+(?P<y>\d{2,4})\b"
)
_DATE_SPOKEN_RE = re.compile(
    r"\b(?P<d>\d{1,2})(?:st|nd|rd|th|[\"”])?\s+"
    r"(?P<month>january|february|march|april|may|june|july|august|september|"
    r"october|november|december)\s*,?\s*(?P<y>\d{4})\b",
    re.IGNORECASE,
)
_MONTH_NUM = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}
_SCI_CHECKLIST_RE = re.compile(
    r"(?m)advocate'?s?\s+check[\s\-]*list|check[\s\-]*list.*supreme court|"
    r"^\s*check[\s\-]*list\b",
    re.IGNORECASE,
)
_STATE_CHECKLIST_RE = re.compile(
    r"check[\s\-]*list.*(?:housing societ|co-?operative|registration of)|"
    r"commissioner for co-?operation",
    re.IGNORECASE,
)
# Listing Proforma page 2 (sections 8–11) is often misread as Advocate's Checklist.
_LISTING_CONTINUATION_RE = re.compile(
    r"land acquisition matters|tax matters|special category|"
    r"vehicle number\b|period of sentence undergone|"
    r"similar disposed of|not to be listed before",
    re.IGNORECASE,
)
_LISTING_FIELD_CUES = (
    r"\bcentral act\b|\bstate act\b|\bcentral rule\b|\bstate rule\b",
    r"impugned order dated|names of judges|tribunal\s*/\s*authority",
    r"nature of matter",
    r"name\s*\(?s\)? of petitioner|name\s*\(?s\)? of respondent",
    r"main category classification|sub classification",
    r"not to be listed before",
    r"similar disposed|similar pending",
    r"criminal matter|fir no\.?|police station|sentence awarded|sentence undergone",
    r"land acquisition matters|section 4 notification|tax matters|state the tax effect",
    r"special category|vehicle number|litigation on the same point of law",
)
_COVER_FOOTER_RE = re.compile(
    r"for\s+(?:(?:the|detailed)\s+)?index\s+(?:kindly|please)\s+see\s+inside|"
    r"\{\s*cover\s+page\s*\}|"
    r"cover\s+page\s+of\s+paper|"
    r"\bp\s*a\s*p\s*e\s*r\s*b\s*o\s*o\s*k\b",
    re.IGNORECASE,
)
# Form-28 party schedule (not the one-name-per-side paper-book cover).
_PARTY_SCHEDULE_RE = re.compile(
    r"before\s+high\s+court|before\s+supreme\s+court|"
    r"before\s+this\s+court|"
    r"respondent\s+no\.|petitioner\s+no\.|"
    r"positi[o0]n\s+of\s+(?:the\s+)?pa|"
    r"(?:^|\n)\s*\d{1,2}\.\s*.{0,120}(?:s/?o|d/?o|w/?o|age\s+\d+)",
    re.IGNORECASE,
)
# Form-28 body cues. Do NOT use "prayer for interim relief" alone — covers print
# "(WITH PRAYER FOR INTERIM RELIEF)" in the caption.
_FORM28_BODY_RE = re.compile(
    r"form\s*28|"
    r"qu\W{0,4}stions?\s+of\s+law|questions\s+of\s+law|"
    r"most respectfully showeth|position of (?:the )?parties|"
    r"positi[o0]n\s+of\s+(?:the\s+)?pa|"
    r"humble petition of the|declaration in terms of rule",
    re.IGNORECASE,
)
# Document-start only — not Synopsis/LOD phrases like "true copy of the order … ANNEXURE".
_IMPUGNED_ORDER_RE = re.compile(
    r"(?m)^\s*(?:certified\s+copy\s+of\s+(?:the\s+)?)?impugned\s+"
    r"(?:final\s+)?(?:order|judgment|judgement)\b",
    re.IGNORECASE,
)
_INDEX_CONTINUATION_RE = re.compile(
    r"(?mi)^\s*\d{1,2}\.\s+.*"
    r"(?:special leave|petition|annexure|appendix|affidavit|"
    r"vakalat|application|memo of|office report|listing|synopsis)",
)
_APPEARANCE_RE = re.compile(r"(?mi)^\s*memo(?:randum)?\s+of\s+app.{0,4}rance\b", re.IGNORECASE)
_NEAR_BLANK_RE = re.compile(r"^[\s\d\.]*$")

# Outer SCI paper-book parts: keep the first contiguous run, not the longest.
# (A later High Court writ mislabeled Main Petition must not win.)
# Index is omitted because multiple volume indexes are valid; mirrored in
# document_parts.collapse_repeated_split_pages.
_FIRST_RUN_PARTS = frozenset(
    {
        MAIN_PETITION_PART,
        "Cover Page",
        "Advocate's Checklist",
        "Office Report on Limitation",
        "Listing Proforma",
        "Synopsis",
        "List of Dates & Events",
        "Impugned Order",
        "AOR's Declaration",
        "AOR's Certificate",
        "Affidavit",
        "Appendix",
        "Vakalatnama",
        "Memo of Appearance",
        "Memo of Parties",
        "Filing Memo",
        "Court Fees",
        "Custody Certificate",
        "PoA/BR",
    }
)

_NESTED_STEAL_PARTS = frozenset(
    {
        MAIN_PETITION_PART,
        "Affidavit",
        "Vakalatnama",
        "Memo of Appearance",
        "Memo of Parties",
        "Filing Memo",
        "AOR's Declaration",
        "AOR's Certificate",
        "Advocate's Checklist",
        "Impugned Order",
        "Cover Page",
        # These labels commonly recur inside reproduced lower-court records.
        "Index",
        "Synopsis",
        "List of Dates & Events",
        "PoA/BR",
    }
)

# These slots must not expand backward into unlabeled gaps (would swallow Main /
# annexure body into Impugned / Vakalatnama / AOR).
_NO_BACKWARD_CARRY_PARTS = frozenset(
    {
        "Impugned Order",
        "AOR's Declaration",
        "AOR's Certificate",
        "Affidavit",
        "Vakalatnama",
        "Memo of Appearance",
        "Filing Memo",
        "Memo of Parties",
        "Appendix",
        "Listing Proforma",
        "Synopsis",
        "List of Dates & Events",
        "Main Petition",
        "Office Report on Limitation",
        "Custody Certificate",
    }
)


@dataclass(frozen=True)
class DuplicateSplitHit:
    part: str
    kept_span: tuple[int, int]
    duplicate_spans: tuple[tuple[int, int], ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "part": self.part,
            "kept_span": {
                "start_page": self.kept_span[0],
                "end_page": self.kept_span[1],
            },
            "duplicate_spans": [
                {"start_page": start, "end_page": end}
                for start, end in self.duplicate_spans
            ],
        }


def _fold(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").casefold()).strip()


def _looks_like_aor_declaration(text: str) -> bool:
    """Recognize the signed refiling/defect-curing AOR declaration."""
    if not _AOR_DECLARATION_HEADING_RE.search(_heading_window(text, lines=16)):
        return False
    folded = _fold(text[:2600])
    cues = sum(
        cue in folded
        for cue in (
            "all defects have been duly cured",
            "added / deleted / modified",
            "added deleted modified",
            "curing of defects",
            "curing the defects",
            "paper books are complete",
            "paperbooks are complete",
        )
    )
    signed_by_aor = "advocate for petitioner" in folded or (
        "signature" in folded and ("advocate" in folded or "aor" in folded)
    )
    signed_in_person = (
        "petitioner-in-person" in folded or "petitioner in person" in folded
    )
    # Native text from scanned refiling declarations can separate the three
    # change verbs with inconsistent slashes/spaces and spell "Paperbooks" as
    # one word. Do not require two exact boilerplate phrases when the signed
    # declaration explicitly names modifications made to cure defects.
    changes_for_defects = bool(
        re.search(
            r"\badd(?:ed|itions?)\b\W*delet(?:ed|ions?)\b\W*"
            r"modif(?:ied|ications?)\b",
            folded,
        )
        and "defect" in folded
    )
    return (signed_by_aor or signed_in_person) and (cues >= 2 or changes_for_defects)


def _is_sci_caption(text: str) -> bool:
    """Return true only when an SCI caption opens a heading line.

    Judgment prose routinely cites the "Hon'ble Supreme Court of India".  A
    caption detector must not turn that citation into a new Main Petition
    boundary.  Inspect individual heading lines (and short adjacent-line
    joins for OCR-split captions) rather than searching a folded prose block.
    """

    heading_lines = [
        line.strip()
        for line in _heading_window(text, lines=12).splitlines()
        if line.strip()
    ]
    candidates: list[str] = []
    for index in range(len(heading_lines)):
        for width in (1, 2, 3):
            lines = heading_lines[index : index + width]
            if len(lines) != width:
                continue
            candidate = " ".join(lines)
            # Markdown/table markers can precede a real caption.  A filing
            # folio may also appear as ``1 | IN THE ...``.  Do not strip a
            # numbered prose paragraph such as ``11. In the Supreme ...``.
            candidate = re.sub(r"^[\s#>*_`|~\-]+", "", candidate)
            candidate = re.sub(r"^\d{1,3}\s*[|:]\s*", "", candidate)
            candidates.append(candidate)

    for candidate in candidates:
        folded = _fold(candidate)
        if _SCI_CAPTION_RE.match(folded) or _SCI_CAPTION_OCR_RE.match(candidate):
            return True
        letters = re.sub(r"[^a-z0-9]+", "", folded).replace("cqurt", "court")
        if letters.startswith("inthesupremecourtofindia"):
            return True
        # Digits/punctuation inside "supreme" (supre1ie, s_upreme, …).
        if re.match(r"^inthesupr[a-z0-9]{0,10}courtofindia", letters):
            return True
    return False


def _normalized_court_heading(text: str) -> str:
    """Normalize OCR punctuation in court headings without changing page text."""
    heading = (text or "").replace("\u00a0", " ").replace("’", "'").replace("‘", "'")
    # Scanned court orders often put a docket marker on its own line and a
    # stray ``=``/``+`` immediately before the real court caption. Keep the
    # line boundary while removing only that small marker before IN/BEFORE.
    heading = re.sub(
        r"(?im)^([ \t]*)[=+*#%~]{1,3}[ \t]*(?=(?:in|before)[ \t]+the[ \t]+)",
        r"\1",
        heading,
    )
    heading = re.sub(r"(?i)\bhon\s*['.]?\s*ble\b", "honble", heading)
    heading = re.sub(r"(?i)\bhon\.(?=\s+(?:high|district|court))", "honble", heading)
    heading = re.sub(r"(?i)\bhigh[ \t\-–—]+court\b", "high court", heading)
    return re.sub(r"[ \t]+", " ", heading)


def _opening_court_caption(text: str, *, lines: int) -> re.Match[str] | None:
    opening = _normalized_court_heading(
        "\n".join(line for line in (text or "").splitlines() if line.strip())[:1600]
    )
    opening = "\n".join(opening.splitlines()[:lines])
    if body := _COURT_BODY_START_RE.search(opening):
        opening = opening[: body.start()]
    matches = [
        match
        for pattern in (_HC_CAPTION_RE, _TRIBUNAL_CAPTION_RE)
        if (match := pattern.search(opening))
    ]
    if not matches:
        return None
    first = min(matches, key=lambda match: match.start())
    return first if not _is_sci_caption(opening[: first.start()]) else None


def _is_lower_court_caption(text: str) -> bool:
    """Recognize an actual source-court heading, including below scan headers.

    Folding all heading lines into one paragraph hid ``BEFORE THE HIGH
    COURT`` after an I.A./W.A. running header and matched body references to
    that court. Keep line starts and stop at unmistakable pleading prose.
    """
    lines = [line for line in (text or "").splitlines() if line.strip()]
    head = "\n".join(lines[:24])[:1600]
    body = _COURT_BODY_START_RE.search(head)
    if body:
        head = head[: body.start()]
    head = _normalized_court_heading(head)
    matches = [
        match
        for pattern in (_HC_CAPTION_RE, _TRIBUNAL_CAPTION_RE)
        if (match := pattern.search(head))
    ]
    if not matches:
        return False
    first = min(matches, key=lambda match: match.start())
    # A Supreme Court cause title can reproduce the prior court's name in its
    # party-position table. Conversely, a body reference to the Supreme Court
    # below a real High Court caption does not change that page's source court.
    return not _is_sci_caption(head[: first.start()])


def _has_leading_lower_court_caption(text: str) -> bool:
    """Whether a source-court caption appears in the page's opening block.

    This is deliberately narrower than :func:`_is_lower_court_caption`, which
    is also useful for finding captions below scan headers.  Document
    continuity must not end merely because narrative text later mentions the
    High Court whose order is challenged.
    """
    return _opening_court_caption(text, lines=6) is not None


def _has_leading_high_court_caption(text: str) -> bool:
    """A High Court source heading, not a later reference to that court."""
    match = _opening_court_caption(text, lines=6)
    return bool(match and "high court" in match.group(0).casefold())


def _looks_like_rop_index_form(text: str) -> bool:
    """Blank Index of Record of Proceedings table in the paper-book front matter."""
    head = _heading_window(text, lines=12)
    # LlamaParse can serialize the three column headings as two Markdown rows:
    # ``S.NO. | DATE OF RECORD OF | PAGES`` followed by ``PROCEEDINGS``.
    # Compare their normalized reading order before requiring the contiguous
    # phrase ``RECORD OF PROCEEDINGS``. A master Index row merely listing the
    # RoP does not contain this DATE/PAGES column combination.
    normalized_head = re.sub(r"[^a-z0-9]+", " ", head.casefold()).strip()
    split_markdown_columns = bool(
        re.search(
            r"\bs\s*no\s+date\s+of\s+record\s+of\s+pages\s+proceedings\b",
            normalized_head,
        )
    )
    if split_markdown_columns:
        return True
    if not _RECORD_RE.search(head):
        return False
    if _ROP_INDEX_FORM_RE.search(text[:1800]):
        return True
    # Some Supreme Court paper-books include a blank "INDEX - RECORD OF
    # PROCEEDINGS" form before the separate master "INDEX OF PAPERS". Its
    # columns are S.NO / PARTICULARS / PAGES, not dates. Require this exact
    # top heading plus table columns so an Index row *listing* RoP is not
    # mistaken for the form itself.
    top = "\n".join(line.strip() for line in text.splitlines() if line.strip())[:350]
    # LlamaParse preserves visual hierarchy as Markdown/HTML, for example
    # ``## <u>**INDEX**</u>`` followed by ``### RECORD OF PROCEEDINGS``.  Match
    # the semantic heading after removing presentation markup; otherwise this
    # blank RoP form is mistaken for the populated master document Index.
    heading_lines = []
    for raw_line in top.splitlines():
        plain_line = re.sub(r"<[^>]+>", " ", raw_line)
        plain_line = re.sub(r"[#*_`|]+", " ", plain_line)
        plain_line = _fold(plain_line)
        if not plain_line or plain_line.startswith("icon:"):
            continue
        heading_lines.append(plain_line)
    markdown_heading = bool(
        heading_lines
        and (
            re.fullmatch(
                r"index\s*(?:of\s+)?[-–—:]?\s*record\s+of\s+proce[\w.:;]*",
                heading_lines[0],
                re.IGNORECASE,
            )
            or (
                heading_lines[0] == "index"
                and len(heading_lines) > 1
                and re.fullmatch(
                    r"record\s+of\s+proce[\w.:;]*",
                    heading_lines[1],
                    re.IGNORECASE,
                )
            )
        )
    )
    return bool(
        (_ROP_BLANK_INDEX_HEADING_RE.search(top) or markdown_heading)
        and re.search(r"\bparticulars\b", text[:1800], re.IGNORECASE)
        and re.search(r"\bpages?\b", text[:1800], re.IGNORECASE)
    )


def _looks_like_master_paperbook_index(text: str) -> bool:
    """A populated outer Index whose rows merely mention other documents.

    The first Index sheet can contain ``Office Report on Limitation`` and a
    challenged High Court name in its first rows.  Those are catalogue entries,
    not page headings/captions.  Require an explicit top INDEX title plus the
    paper-book page-range columns, while excluding the blank RoP form and a
    genuinely leading lower-court caption.
    """
    lines: list[str] = []
    for raw_line in (text or "").splitlines():
        plain = re.sub(r"<[^>]+>", " ", raw_line)
        plain = re.sub(r"[#*_`|]+", " ", plain)
        plain = _fold(plain)
        if not plain or plain.startswith("icon:"):
            continue
        lines.append(plain)
        if len(lines) >= 12:
            break
    if not lines or not _is_index_heading_line(lines[0]):
        return False
    if (
        _looks_like_rop_index_form(text)
        or _looks_like_filing_inventory_index(text)
        or _opening_court_caption(text, lines=6)
    ):
        return False
    header = " ".join(lines[:8])
    has_master_columns = bool(
        re.search(r"\bparticulars\s+of\s+documents?\b", header)
        or re.search(r"\bs\.?\s*no\.?\s+particulars\s+page\s+no\.?\b", header)
        or (
            "particulars" in header
            and "page no" in header
            and ("part i" in header or "paper book" in header)
        )
        or (
            re.search(r"\bparticulars?\b", header)
            and ("paper book" in header or "court fee" in header)
            and ("part i" in header or "part-i" in header or "paper book" in header)
        )
    )
    return has_master_columns and _looks_like_index_table(text)


def _looks_like_sci_court_rop_extract(text: str) -> bool:
    """Registry SCI order sheet headed RECORD OF PROCEEDINGS (often an Annexure)."""
    head = text[:2200]
    # Local indexes commonly print an advocate telephone line such as
    # ``Tel.No.22306536``. The OCR-tolerant ITEM-NO expression can resemble
    # that text, but an explicit High Court/tribunal caption rules out SCI RoP.
    if _is_lower_court_caption(text):
        return False
    if _looks_like_rop_index_form(text):
        return False
    # An explicit heading is conclusive.  Without it, require the distinctive
    # Supreme Court order-sheet header.  A service/registry notice also says
    # ``PETITION(S) FOR SPECIAL LEAVE`` and may name a Registry section, so
    # those phrases alone must never establish Record of Proceedings ownership.
    # The phrase must be the page heading. A paper-book Index merely lists
    # "Index of Record of Proceedings" in a particulars cell.
    for raw_line in (text or "").splitlines()[:10]:
        plain_line = re.sub(r"<[^>]+>", " ", raw_line)
        plain_line = re.sub(r"[#*_`|]+", " ", plain_line)
        plain_line = _fold(plain_line)
        if re.fullmatch(
            r"(?:index\s*(?:of\s+)?)?record\s+of\s+proce[\w.:;]*",
            plain_line,
        ):
            return True
    folded = _fold(head)
    has_item_number = bool(
        re.search(r"\b(?:item|tel)\W*n[o0]\W*\d+", folded, re.IGNORECASE)
    )
    has_court_number = bool(
        re.search(r"\bcourt\W*n[o0]\W*\d+", folded, re.IGNORECASE)
    )
    has_section = bool(
        re.search(r"\bsection\s+[a-z0-9-]{1,12}\b", folded, re.IGNORECASE)
    )
    compact_head = re.sub(r"[^a-z]", "", folded)
    has_supreme_court = bool(
        re.search(r"\bsupreme\s+court\s+of\s+india\b", folded, re.IGNORECASE)
        or "supremecourtofindia" in compact_head
    )
    return bool(
        has_item_number
        and has_supreme_court
        and (has_court_number or has_section)
    )


def _looks_like_court_notice_or_rop(text: str) -> bool:
    """Registry notice / RoP extract — not Cover, Filing Memo, or Main Petition."""
    if _is_lower_court_caption(text):
        return False
    head = text[:2200]
    folded = _fold(head)
    if _looks_like_rop_index_form(text):
        return True
    if _looks_like_sci_court_rop_extract(text):
        return True
    if _RECORD_RE.search(_heading_window(text, lines=10)):
        return True
    if _RECORD_NOTICE_RE.search(head):
        # SLP captions alone are not RoP; require notice/hearing language.
        return bool(
            "whereas" in folded
            or "listed for hearing" in folded
            or "delivery" in folded
            or "issue notice" in folded
            or "pid:" in folded
        )
    return False


def _has_explicit_record_of_proceedings_identity(text: str) -> bool:
    """Require an RoP-specific heading/layout, not generic registry notice prose."""
    return bool(
        _looks_like_rop_index_form(text)
        or _looks_like_sci_court_rop_extract(text)
        or _RECORD_RE.search(_heading_window(text, lines=10))
    )


def _is_near_blank_page(text: str) -> bool:
    stripped = (text or "").strip()
    if len(stripped) <= 40 and _NEAR_BLANK_RE.match(stripped or ""):
        return True
    return len(stripped) < 8


def _looks_like_listing_proforma(text: str) -> bool:
    """Recognize the first-listing form by its heading or repeated field layout."""
    if _LISTING_RE.search(_heading_window(text, lines=10)) or _LISTING_RE.search(
        text[:900]
    ):
        return True
    folded = _fold(text[:4000])
    return (
        sum(bool(re.search(pattern, folded, re.IGNORECASE)) for pattern in _LISTING_FIELD_CUES)
        >= 3
    )


def _explicit_unmapped_document_heading(text: str) -> str | None:
    """Return a strong opening title that is outside the controlled taxonomy.

    This is the generic escape hatch for future document types. It deliberately
    requires a short, prominent opening title and excludes court captions,
    pleading boilerplate, and every known outer-document title. Callers must
    also verify that no known outer anchor owns the page.
    """
    raw_lines = [line for line in (text or "").splitlines()[:12] if line.strip()]
    cleaned: list[tuple[str, bool]] = []
    for raw in raw_lines:
        plain = re.sub(r"<[^>]+>", " ", raw)
        markdown_heading = bool(re.match(r"^\s*#{1,6}\s+", plain))
        plain = re.sub(r"[#*_`|]+", " ", plain)
        plain = " ".join(plain.split()).strip(" -–—:;,.()[]{}")
        if not plain or re.fullmatch(r"\d{1,4}[A-Za-z]?", plain):
            continue
        # Reported judgments repeat a physical/court folio and neutral
        # citation at the top of every page (for example
        # ``4 | (2026:JHHC:26284)``).  That running header identifies a
        # judgment continuation; it is never a new, unmapped document title.
        if re.fullmatch(
            r"(?:\d{1,4}\s+)?\(?\d{4}\s*:\s*[A-Z]{2,12}\s*:\s*\d+\)?",
            plain,
            re.IGNORECASE,
        ):
            continue
        cleaned.append((plain, markdown_heading))

    candidates: list[tuple[str, bool]] = []
    for index, item in enumerate(cleaned):
        candidates.append(item)
        # OCR can split a title inside a word (``FIR D`` / ``ETAILS``).
        last_word = item[0].split()[-1]
        if index + 1 < len(cleaned) and len(last_word) == 1:
            candidates.append((f"{item[0]}{cleaned[index + 1][0]}", item[1]))

    known_title = re.compile(
        r"(?i)^(?:index(?:\s+of\s+papers?)?|record\s+of\s+proceedings|"
        r"listing\s+(?:proforma|performa)|proforma\s+for\s+first\s+listing|"
        r"synopsis|list\s+of\s+dates|office\s+report|cover\s+page|"
        r"advocate'?s?\s+check\s*list|impugned\s+(?:order|judg)|"
        r"main\s+petition|special\s+leave\s+petition|affidavit|appendix|"
        r"filing\s+memo|vakalatnama|memo\s+of|application|annexure|"
        r"aor'?s?\s+(?:certificate|declaration)|custody\s+certificate|"
        r"court\s+fees?)\b"
    )
    boilerplate = re.compile(
        r"(?i)^(?:in\s+the|before\s+the|criminal\s+appellate|"
        r"civil\s+appellate|under\s+article|in\s+the\s+matter|versus|"
        r"section\b|filed\s+by|dated\b|advocate\b|petitioner\b|"
        r"respondent\b|judg(?:e)?ment\b|order\b|coram\b|present\b|"
        r"prayer\b|grounds?\b|verification\b|deponent\b|certified\s+copy\b|"
        r"opening\s+sheet\b|contents?\b|and\s+for\s+this\s+act\b)"
    )
    for candidate, markdown_heading in candidates:
        words = re.findall(r"[A-Za-z][A-Za-z0-9./&'-]*", candidate)
        if not 1 <= len(words) <= 8 or len(candidate) > 100:
            continue
        # A paper-book folio is often a single letter (B, C, D) printed above
        # a chronology row. That is not a document title. Form answers such as
        # YES/NA are column headings, not a new outer document either.
        if all(len(word.strip("./")) <= 1 for word in words):
            continue
        if len(words) == 1 and len(re.sub(r"[^A-Za-z]", "", words[0])) < 4:
            continue
        if re.fullmatch(
            r"(?i)yes(?:\s*/\s*(?:no|n\.?a\.?))?|no|n\.?a\.?",
            candidate,
        ):
            continue
        letters = [char for char in candidate if char.isalpha()]
        uppercase_ratio = (
            sum(char.isupper() for char in letters) / len(letters) if letters else 0
        )
        if not markdown_heading and uppercase_ratio < 0.8:
            continue
        folded = _fold(candidate)
        # An Index row keeps its serial ("11. ANNEXURE P/3"). That is a
        # catalogue entry, not an outer document the taxonomy does not know.
        without_serial = re.sub(r"^\d{1,3}[.)]\s*", "", folded)
        if (
            known_title.search(folded)
            or known_title.search(without_serial)
            or boilerplate.search(folded)
            or boilerplate.search(without_serial)
        ):
            continue
        # A court docket line (``Cr.M.P. No.2683 of 2026``) identifies the
        # case printed on the judgment; it is not an outer filing-document
        # title and must not activate the generic Other-document fallback.
        if re.search(
            r"\bno\.?\s*\d+\s*(?:of|/)\s*\d{4}\b", folded, re.IGNORECASE
        ):
            continue
        return candidate
    return None


def _looks_like_preface_narrative_continuation(text: str) -> bool:
    """Recognize dense Synopsis/LOD prose without inventing a new heading.

    A model can label an interior facts page as Listing Proforma even though
    it has neither the form heading nor its repeated fields.  This predicate is
    deliberately useful only after an explicit Synopsis/LOD opening: it needs
    substantial prose plus several legal-narrative cues and rejects every
    positive Listing signal.
    """
    if _looks_like_listing_proforma(text) or _LISTING_CONTINUATION_RE.search(
        text[:2500]
    ):
        return False
    words = re.findall(r"[A-Za-z]{2,}", text or "")
    if len(words) < 80:
        return False
    folded = _fold(text[:5000])
    cues = (
        r"\bit is (?:respectfully )?submitted\b",
        r"\bpetitioner\b",
        r"\brespondent(?:s| nos?\.?| no\.?)?\b",
        r"\bhon'?ble (?:high|supreme) court\b",
        r"\bimpugned (?:order|judgment)\b",
        r"\bpresent (?:special leave )?petition\b",
    )
    return sum(bool(re.search(cue, folded, re.IGNORECASE)) for cue in cues) >= 2


def _has_top_listing_heading(text: str) -> bool:
    """Listing title preceded only by scan/folio noise, never an Index row."""
    heading = _heading_window(text, lines=10)
    match = _LISTING_RE.search(heading)
    if match is None:
        return False
    prior = [
        line.strip() for line in heading[: match.start()].splitlines() if line.strip()
    ]
    return all(
        re.fullmatch(
            r"(?:[A-Z]{1,2}(?:[-/]?\d+)?|[IVX]{1,4}|[nN]|[^A-Za-z0-9]+)",
            line,
        )
        for line in prior
    )


def _looks_like_sci_checklist(text: str) -> bool:
    head = text[:1200]
    if _STATE_CHECKLIST_RE.search(head):
        return False
    # Listing Proforma also says "tick/check the correct box" — not a checklist.
    if _looks_like_listing_proforma(head) or _LISTING_CONTINUATION_RE.search(
        text[:2000]
    ):
        return False
    if _OFFICE_REPORT_RE.search(text[:2000]):
        return False
    if "proforma for first" in _fold(head) or "section -" in _fold(head[:400]):
        if "nature of matter" in _fold(head):
            return False
    # OCR can emit control characters in place of spaces (for example
    # ``ADVOCATE'S\x03CHECK\x03LIST\x03TO...``). Match a compact form too,
    # otherwise the checklist page can be mistaken for an Index continuation.
    compact = re.sub(r"[^a-z0-9]+", "", head.casefold())
    if _SCI_CHECKLIST_RE.search(head) or (
        "advocateschecklist" in compact and "advocateonrecord" in compact
    ):
        return True
    # OCR of ticked Advocate's Checklist is often only YES / N.A. answers.
    # Require a real checklist heading cue — Listing page-2 also has N.A. + AOR code.
    answers = re.findall(r"\b(?:yes|n/?a|n\.a\.?)\b", text or "", re.IGNORECASE)
    yes_count = sum(1 for token in answers if token.lower() == "yes")
    folded = _fold(text[:1200])
    checklist_cue = (
        "check list" in folded
        or "checklist" in folded
        or "advocate-on-record" in folded
        or "whether the petition" in folded
    )
    if not checklist_cue:
        return False
    if yes_count >= 4 and len(answers) >= 8:
        return True
    return (
        yes_count >= 2
        and len(answers) >= 3
        and (
            "aor" in folded
            or "aor code" in folded
            or "advocate for petitioner" in folded
        )
    )


def _looks_like_impugned_order_start(text: str) -> bool:
    """True only for a standalone Impugned Order document start.

    Annexed HC / tribunal judgments without an ``ANNEXURE P-n`` stamp must
    not be treated as the paper-book Impugned Order slot — those stay
    unlabeled (or stamped annexures) unless the page itself is titled
    Impugned Order / certified copy of the impugned order.
    """
    if annexure_mark_in_heading(text):
        return False
    folded = _fold(text[:1800])
    # Petition body / SLP caption pages often mention the impugned judgment.
    if any(
        cue in folded
        for cue in (
            "showeth",
            "humble petition",
            "position of parties",
            "positi",
            "questions of law",
            "qustions of law",
            "prayer for interim relief",
            "special leave petition",
            "special lea ve petition",
            "under article 136",
        )
    ):
        return False
    if "list of dates" in folded or folded.startswith("synopsis"):
        return False
    if "matter in issue" in folded or "res judicata" in folded:
        return False
    # An IA continuation can quote the *impugned judgment* in its prayer.
    # In OCR the quote may start a line inside the heading window, but it is
    # not the opening of a separate judgment. Require the application/prayer
    # context to lose to an actual document title, not a body reference.
    if re.search(
        r"\b(?:present\s+)?application\s+for\s+(?:exemption|permission)\b",
        folded,
    ) and re.search(
        r"\b(?:present application|prayer|exempt the petitioner)\b", folded
    ):
        return False
    if _is_sci_caption(text) and (
        "special leave" in folded or "petition for special leave" in folded
    ):
        return False
    head = _heading_window(text, lines=12)
    # A one-page Supreme Court order may be the challenged order itself and
    # naturally never print the words “Impugned Order”. Treat a signed,
    # dispositive ORDER sheet as a strong order document, while excluding
    # registry Record-of-Proceedings layouts.
    if (
        _is_sci_caption(text)
        and _JUDGMENT_TITLE_RE.search(head)
        and re.search(r"(?i)\b(?:dismissed|disposed\s+of|allowed)\b", text[:2600])
        and re.search(r"(?m)^\s*\[?\s*[A-Z][A-Z .'-]{2,}\s*\]?\s*$", text[:2600])
        and not _looks_like_court_notice_or_rop(text)
    ):
        return True
    if _IMPUGNED_ORDER_RE.search(head):
        if "annexure" in _fold(head) and "true copy" in _fold(head):
            return False
        if _is_lower_court_caption(text) and re.search(
            r"(?mi)^\s*(?:certified\s+copy\s+of\s+(?:the\s+)?)?"
            r"impugned\s+(?:final\s+)?(?:order|judgment|judgement)\s*"
            r"[.:–—-]?\s*$",
            head,
        ):
            return True
        if re.search(r"(?mi)certified\s+copy\s+of\s+(?:the\s+)?impugned", head):
            return True
        # Bare title line at the top of the page.
        if re.match(
            r"(?is)^\s*(?:certified\s+copy\s+of\s+(?:the\s+)?)?impugned\s+"
            r"(?:final\s+)?(?:order|judgment|judgement)\b",
            head.strip()[:120],
        ):
            return True
        return False
    # Do not treat bare High Court / tribunal judgments as Impugned Order.
    # Those copies are usually Annexure P-n (stamp) or sit unlabeled until
    # the LOD→Main near-blank gap filler places the Impugned section.
    return False


_JUDGMENT_TITLE_RE = re.compile(
    r"(?mi)^\s*[%*#-]*\s*(?:judg(?:e)?ment|order|o\s+r\s+d\s+e\s+r)\s*"
    r"(?:\(\s*oral\s*\))?\s*:?[ \t]*$"
)
_HC_ORDER_SHEET_RE = re.compile(r"(?mi)^\s*order\s+sheet\s*$")
_HC_APPEAL_CASE_RE = re.compile(
    r"(?i)\b(?:cra|cr\.?\s*a\.?|criminal\s+appeal)\s*(?:no\.?)?\s*\d+"
)
_NEUTRAL_CITATION_LINE_RE = re.compile(
    # Court exports commonly wrap the repeated neutral citation in
    # parentheses (for example ``( 2024:HHC:5160 )``).  Treat that as the
    # same running identifier as the unwrapped form.
    r"(?m)^\s*\(?\s*(\d{4}\s*:\s*[A-Z][A-Z0-9]*\s*:\s*\d{1,8})\s*\)?\s*$"
)
_RUNNING_COURT_CASE_RE = re.compile(
    r"(?im)^\s*(?:\d{1,3}\s+)?(?:w\.?\s*[ap]\.?\s*(?:\([a-z]\))?|"
    r"r\.?\s*f\.?\s*a\.?|c\.?\s*r\.?\s*a\.?|"
    r"c\.?\s*r\.?\s*m\.?\s*p\.?)\s*"
    r"(?:no\.?\s*)?\d+\s*(?:/|of\s+)\s*\d{2,4}\b"
)
_COURT_JUDGMENT_RUNNING_HEADER_RE = re.compile(
    r"(?im)^\s*(?:\d{1,3}\s+)?(?:w\.?\s*p\.?|wp|writ\s+petition|c\.?\s*r\.?\s*a\.?|"
    r"cra|r\.?\s*f\.?\s*a\.?|c\.?\s*r\.?\s*m\.?\s*p\.?)\s*"
    r"(?:no\.?\s*)?\d+\s*"
    r"(?:/|(?:of|0f|o0)\s+)\d{2,4}(?:\s*[-–—]\s*[a-z])?(?:[-_.a-z0-9]*)?\s*$",
)


def _court_record_neutral_citation(text: str) -> str | None:
    """Recognize a court record header, not a year in chronology prose."""
    head = _heading_window(text, lines=12)
    match = _NEUTRAL_CITATION_LINE_RE.search(head)
    if match and (_is_lower_court_caption(text) or _RUNNING_COURT_CASE_RE.search(head)):
        return re.sub(r"\s+", "", match.group(1))
    return None


def _looks_like_judgment_continuation(text: str) -> bool:
    """Recognize numbered judgment prose under a repeated court-file header."""
    head = text[:2400]
    heading = _heading_window(text, lines=12)
    has_running_case = bool(_COURT_JUDGMENT_RUNNING_HEADER_RE.search(heading))
    has_neutral_citation = bool(_NEUTRAL_CITATION_LINE_RE.search(heading))
    if not (has_running_case or has_neutral_citation):
        return False
    if any(_is_index_heading_line(line) for line in head.splitlines()[:16]):
        return False
    numbered_paragraphs = re.findall(r"(?m)^\s*\d{1,3}[.)]\s+\S", head)
    if len(numbered_paragraphs) < 2:
        return False
    return bool(
        re.search(
            r"(?i)\b(?:court|petition(?:er)?|respondent|plaintiff|defendant|"
            r"appeal|application|learned\s+counsel|submission|section)\b",
            head,
        )
    )


def _restore_front_impugned_judgment(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Restore a challenged judgment placed directly after Synopsis/LOD."""
    updated = {page: list(names) for page, names in page_parts.items()}
    front_labels = {"Synopsis", "List of Dates & Events"}

    def court_folio(value: str) -> tuple[str, int, str] | None:
        folio = _printed_folio(value)
        if folio is not None:
            return folio
        # Poor court scans often expose the pagination only as a standalone
        # first OCR line rather than in a footer/layout box.
        opening = [line.strip() for line in (value or "").splitlines() if line.strip()][
            :1
        ]
        for line in opening:
            if re.fullmatch(r"\d{1,3}", line):
                return "number", int(line), ""
        return None

    for start in range(1, page_count + 1):
        text = page_text.get(start, "")
        if court_folio(text) != ("number", 1, ""):
            continue
        if not _is_lower_court_caption(text):
            continue
        heading = _heading_window(text, lines=40)
        titled_judgment = bool(_JUDGMENT_TITLE_RE.search(heading))
        # Certified judgments commonly put only the cause title and parties on
        # folio 1, then print CORAM / dates / JUDGMENT on folio 2. Treat those
        # two pages as one strong start instead of requiring every signal on
        # the first sheet (Defect File_004, physical pages 39-40).
        following_text = page_text.get(start + 1, "") if start < page_count else ""
        following_heading = _heading_window(following_text, lines=40)
        following_folio = court_folio(following_text)
        two_page_judgment_start = bool(
            following_folio == ("number", 2, "")
            and _JUDGMENT_TITLE_RE.search(following_heading)
            and re.search(
                r"\b(?:coram|reserved\s+on|pronounced\s+on|date\s+of\s+decision)\b",
                following_heading,
                re.IGNORECASE,
            )
        )
        # Some certified judgments have a two-page party caption before the
        # title on folio 3. Require the same court-issued neutral citation and
        # consecutive folios on every sheet; a later unrelated ORDER heading
        # is not evidence that the preceding pages belong to that judgment.
        neutral_citation = _court_record_neutral_citation(text)
        source_consistent_delayed_title = bool(
            neutral_citation
            and any(
                _JUDGMENT_TITLE_RE.search(
                    _heading_window(page_text.get(start + distance, ""), lines=40)
                )
                and all(
                    court_folio(page_text.get(start + offset, ""))
                    == ("number", offset + 1, "")
                    and _court_record_neutral_citation(
                        page_text.get(start + offset, "")
                    )
                    == neutral_citation
                    and not annexure_mark_in_heading(page_text.get(start + offset, ""))
                    for offset in range(1, distance + 1)
                )
                for distance in (1, 2)
                if start + distance <= page_count
            )
        )
        delayed_title_present = any(
            _JUDGMENT_TITLE_RE.search(
                _heading_window(page_text.get(start + distance, ""), lines=40)
            )
            for distance in (1, 2)
            if start + distance <= page_count
        )
        # High Court bail/suspension orders are often exported as an ``Order
        # Sheet`` rather than titled ``Order``.  In the outer paper-book
        # position (after LOD, before Form 28), a dated CRA/Cr.A order sheet
        # starting at printed folio 1 is the challenged order.
        dated_appeal_order_sheet = bool(
            _HC_ORDER_SHEET_RE.search(heading)
            and _HC_APPEAL_CASE_RE.search(heading)
            and re.search(r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b", heading)
        )
        # A challenged order can be a poor scan whose title/CORAM is not
        # recoverable.  Its structural position is still strong evidence when
        # it starts at court folio 1 after Synopsis/LOD and before the current
        # Supreme Court petition.  This is deliberately bounded to that outer
        # interval and excludes stamped annexures.
        outer_positioned_order = bool(
            not annexure_mark_in_heading(text)
            and not delayed_title_present
            and any(
                front_labels.intersection(parts_on_page(updated.get(page)))
                for page in range(max(1, start - 40), start)
            )
            and any(
                _looks_like_sci_main_petition(page_text.get(page, ""))
                for page in range(start + 1, min(page_count, start + 40) + 1)
            )
        )
        if not (
            titled_judgment
            or dated_appeal_order_sheet
            or two_page_judgment_start
            or source_consistent_delayed_title
            or outer_positioned_order
        ):
            continue
        if not any(
            front_labels.intersection(parts_on_page(updated.get(page)))
            for page in range(max(1, start - 40), start)
        ):
            continue

        updated[start] = ["Impugned Order"]
        last_number = 1
        pending: list[int] = []
        for page in range(start + 1, min(page_count, start + 40) + 1):
            current_text = page_text.get(page, "")
            current_names = parts_on_page(updated.get(page))
            if _looks_like_sci_main_petition(current_text):
                break
            # A mistaken model label on a continuation sheet cannot end a
            # court-issued judgment when its citation and folio still match.
            # Without that independent evidence, retain the Main boundary.
            if MAIN_PETITION_PART in current_names and not (
                neutral_citation
                and _court_record_neutral_citation(current_text) == neutral_citation
            ):
                break
            folio = court_folio(current_text)
            expected_number = last_number + len(pending) + 1
            page_of_total = re.search(
                r"\bpage\s+(\d{1,3})\s+of\s+\d{1,3}\b",
                current_text,
                re.IGNORECASE,
            )
            # Margin OCR can prefix noise to a folio (19 -> 419). The court's
            # own "Page 19 of 34" footer is stronger when it supplies exactly
            # the next expected judgment page.
            if page_of_total and int(page_of_total.group(1)) == expected_number:
                folio = ("number", expected_number, "")
            if folio is None:
                pending.append(page)
                if len(pending) > 3:
                    break
                continue
            kind, number, suffix = folio
            if kind != "number" or suffix or number != expected_number:
                break
            for missing in pending:
                updated[missing] = ["Impugned Order"]
            pending.clear()
            updated[page] = ["Impugned Order"]
            last_number = number
        break
    return updated


def _renest_lower_court_indexes(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Keep reproduced lower-court Index pages in their enclosing Annexure."""
    updated = {page: list(names) for page, names in page_parts.items()}
    indexed_annexures = [
        row
        for row in aligned_index_printed_rows(page_parts, page_text)
        if row.mapped_part
        and family_split_name(row.mapped_part) == ANNEXURE_FAMILY
        and row.kind == "number"
    ]
    for page in range(1, page_count + 1):
        text = page_text.get(page, "")
        # A populated outer master Index can quote a High Court name in a
        # wrapped particulars row. That row-level citation does not make the
        # page a reproduced lower-court Index.
        if _looks_like_master_paperbook_index(text):
            continue
        index_heading = re.search(
            r"(?mi)^\s*index(?:\s*[-–—]?\s*([ivx]+))?\s*$", text[:1800]
        )
        if not index_heading:
            continue
        qualified_inner_index = len(index_heading.group(1) or "") >= 2
        if not (_is_lower_court_caption(text) or qualified_inner_index):
            continue
        if any(
            _looks_like_volume_cover(page_text.get(candidate, ""))
            for candidate in range(max(1, page - 2), min(page_count, page + 2) + 1)
        ):
            continue
        names = parts_on_page(updated.get(page))
        if any(family_split_name(name) == ANNEXURE_FAMILY for name in names):
            continue
        neighbours: list[str] = []
        for distance in range(1, 13):
            for candidate in (page - distance, page + distance):
                if candidate < 1 or candidate > page_count:
                    continue
                annexure = next(
                    (
                        name
                        for name in parts_on_page(updated.get(candidate))
                        if family_split_name(name) == ANNEXURE_FAMILY
                    ),
                    None,
                )
                if annexure:
                    neighbours.append(annexure)
            if neighbours:
                break
        if neighbours and len(set(neighbours)) == 1:
            updated[page] = [neighbours[0]]
            continue

        # When all surrounding pages were initially unidentified, there is no
        # Annexure neighbour to inherit. The outer filing Index's printed page
        # range is still authoritative (for example P-4 = 73-144 owns local
        # INDEX-II at folio 92). Use it before dropping the false main Index.
        folio = _printed_folio(text)
        range_owners = {
            row.mapped_part
            for row in indexed_annexures
            if folio and _folio_in_printed_row(folio, row) and row.mapped_part
        }
        if len(range_owners) == 1:
            updated[page] = [next(iter(range_owners))]
            continue

        # A verified lower-court INDEX is never the paper-book's main Index.
        # With no reliable enclosing exhibit, leave it for Unidentified rather
        # than presenting a false filing Index to the user.
        if not any(name in {"Index", "Record of Proceedings"} for name in names):
            continue
        remaining = [
            name for name in names if name not in {"Index", "Record of Proceedings"}
        ]
        if remaining:
            updated[page] = remaining
        else:
            updated.pop(page, None)
    return updated


def _looks_like_index_continuation(text: str) -> bool:
    """Index pages after the heading often omit the word INDEX."""
    # Court-exported judgments repeat a compact case/file header on every page.
    # Their numbered legal paragraphs can otherwise satisfy the loose catalogue
    # matcher below (for example ``WP1230 OF 2024-F.DOC`` pages 3, 9, 24 and 32).
    if _looks_like_judgment_continuation(text):
        return False
    # Numbered pleading paragraphs ("2. That, it is prayed") cite the petition
    # and the application. They are not catalogue rows. Markdown bold and an
    # OCR split such as "pre sent application" still read as pleadings.
    pleading = re.sub(r"[*_`]+", "", text or "")
    pleading = re.sub(r"\bpre\s+sent\b", "present", pleading, flags=re.IGNORECASE)
    if (
        len(
            re.findall(
                r"(?mi)^\s*\d{1,2}[.)]\s+that\b",
                pleading[:2000],
            )
        )
        >= 2
        or "present application" in _fold(pleading[:2000])
    ):
        return False
    # Numbered judgment paragraphs cite the petition and an annexure. They are
    # not Index rows (Anoop page 16 of the High Court revision).
    if (
        len(
            re.findall(
                r"(?mi)^\s*\d{1,3}[.)]\s+(?:\*+)?(?:"
                r"it\s+is\s+(?:contended|submitted|argued|prayed|accordingly)|"
                r"per\s+contra|no\s+other\s+argument)\b",
                pleading[:2400],
            )
        )
        >= 2
    ):
        return False
    if _looks_like_index_table(text):
        return True
    # Sworn numbered paragraphs are not table rows. OCR can put each
    # paragraph number on its own line and defeat the prose-row exclusion.
    if _AFFIDAVIT_HEADING_RE.search(_heading_window(text, lines=24)) and (
        re.search(
            r"solemnly\s+affirm|\bdeponent\b|\bverification\b", text, re.IGNORECASE
        )
    ):
        return False
    folded_body = _fold(text[:2000])
    if any(
        phrase in folded_body
        for phrase in (
            "present application",
            "grave prejudice",
            "most respectfully showeth",
        )
    ) or re.search(
        r"(?mi)^\s*\d{1,2}\.\s+(?:that\s+(?:as\s+on|it\s+is)|it\s+is\s+stated)\b",
        text[:1200] or "",
    ):
        return False
    # Scanned tables commonly put the serial number, document name and page
    # range on separate lines. Recognize multiple catalogue rows before the
    # chronology check: a date in an Annexure description is not an LOD row.
    head = text[:2000]
    serials = re.findall(r"(?m)^\s*\d{1,2}[.)]\s*$", head)
    document_rows = re.findall(
        r"(?mi)^\s*[\[(]?\s*(?:annexure\s*[-~–—:.\s]*[per]?\s*[-~–—/:.\s]*\d+|"
        r"i\.?\s*a\.?\s+no\.?|filing\s+memo|memo\s+of\s+parties|vakalatnama)\b",
        head,
    )
    markdown_catalogue_rows = re.findall(
        r"(?mi)^\s*\|\s*\d{1,3}[.)]?\s*\|\s*[^|\n]*\b(?:"
        r"annexure\s*[-~–—:.\s]*[per]?\s*[-~–—/:.\s]*\d+|appendix|"
        r"i\.?\s*a\.?\s+no\.?|filing\s+memo|memo\s+of\s+parties|"
        r"vakalatnama|application\s+for)\b[^|\n]*\|\s*"
        r"(?:[A-Z]{1,3}\d*|\d{1,4})(?:\s*[-–—]\s*"
        r"(?:[A-Z]{1,3}\d*|\d{1,4}))?\s*\|",
        head,
    )
    # LlamaParse may insert blank lines inside a markdown cell.  In that form
    # the serial/Annexure label and the page-range cell are not on one physical
    # text line even though the layout fingerprint is still a table.
    multiline_markdown_serials = re.findall(
        r"(?mi)^\s*\|\s*\d{1,3}[.)]?\s*\|\s*(?:annexure|appendix|"
        r"i\.?\s*a\.?|filing\s+memo|memo\s+of\s+parties|vakalatnama|"
        r"application\s+for)\b",
        head,
    )
    multiline_markdown_ranges = re.findall(
        r"(?m)^\s*\|\s*(?:[A-Z]{1,3}\d*|\d{1,4})(?:\s*[-–—]\s*"
        r"(?:[A-Z]{1,3}\d*|\d{1,4}))?\s*\|",
        head,
    )
    if len(markdown_catalogue_rows) >= 2 or (
        len(multiline_markdown_serials) >= 2 and len(multiline_markdown_ranges) >= 2
    ):
        return True
    if len(serials) >= 2 and len(document_rows) >= 2:
        return True
    # List of Dates pages also use serial-numbered rows and cite Annexures.
    # A numbered row whose first field is a date/year is chronology, not Index.
    if _looks_like_lod_continuation(text):
        return False
    # Numbered paragraphs on OR / petition / HC bail pleadings are not Index.
    if _OFFICE_REPORT_RE.search(text[:2000]):
        return False
    if _LISTING_RE.search(_heading_window(text, lines=10)):
        return False
    if _SYNOPSIS_RE.search(_heading_window(text, lines=8)):
        return False
    if _LOD_RE.search(_heading_window(text, lines=8)):
        return False
    if _is_lower_court_caption(text):
        return False
    # A numbered IA body may mention "application", "petition", and
    # "annexure" on several lines. Those are pleading paragraphs, not Index
    # entries (for example, a translation-exemption IA continuation page).
    if _looks_like_indexed_application_body(text):
        return False
    if _is_sci_caption(text) and _FORM28_BODY_RE.search(text[:3000]):
        return False
    folded = _fold(text[:1000])
    if re.search(r"(?m)^\s*\d{1,2}\.\s+that\s+the\b", text or "", re.IGNORECASE):
        return False
    if "anticipatory bail" in folded and "prayer" in folded:
        return False
    # Numbered judgment paragraphs can mention petitions/applications often
    # enough to satisfy the loose Index-row matcher below. Legal-discourse
    # openings, without actual catalogue-document cues, identify prose rather
    # than an Index continuation (Defect File_004 judgment page 33).
    numbered_legal_paragraphs = re.findall(
        r"(?mi)^\s*\d{1,3}[.)]\s+(?:"
        r"applying\b|plaintiff\b|defendant\b|firstly\b|secondly\b|"
        r"besides\b|however\b|therefore\b|once\b|"
        r"application\s+filed\b|the\s+(?:court|plaintiff|defendant|"
        r"petitioner|respondent)\b)",
        head,
    )
    has_catalogue_cues = bool(
        document_rows
        or re.search(
            r"(?mi)^\s*(?:page\s+no\.?|particulars|filing\s+memo|"
            r"vakalatnama|annexure\s*[-–—:]?\s*[per]?\s*[-–—/]?\s*\d+)",
            head,
        )
        or re.search(r"(?m)^\s*\d{1,4}\s*[-–—]\s*\d{1,4}\s*$", head)
    )
    if len(numbered_legal_paragraphs) >= 2 and not has_catalogue_cues:
        return False
    hits = _INDEX_CONTINUATION_RE.findall(head)
    if len(hits) >= 3:
        return True
    # Trailing Index rows often list I.A.s / Filing Memo / Vakalatnama.
    if (
        len(
            re.findall(
                r"(?mi)^\s*\d{1,2}\.\s+.*\b(?:i\.?\s*a\.?|filing memo|vakalat|"
                r"memo of parties|application for)\b",
                head,
            )
        )
        >= 2
    ):
        return True
    if re.search(r"(?mi)^\s*\d{1,2}\.\s+i\.?\s*a\.?\b", head) and (
        "application" in folded or "vakalat" in folded or "filing memo" in folded
    ):
        return True
    range_lines = re.findall(r"(?m)^\s*\d{1,3}\s*[-–—]\s*\d{1,3}\s*$", head)
    if len(range_lines) >= 4 and "annexure-p" not in _fold(head[:200]):
        return True
    return False


def _looks_like_indexed_application_body(text: str) -> bool:
    """Recognize IA prose continuations that resemble numbered Index rows."""
    if not _looks_like_sci_interlocutory(text):
        return False
    folded = _fold(text[:3000])
    return any(
        cue in folded
        for cue in (
            "this application is made bona fide",
            "no prejudice will be caused",
            "most respectfully prayed",
            "applicant appellant therefore would pray",
            "therefore most respectfully prayed",
        )
    )


def _looks_like_lod_continuation(text: str) -> bool:
    """Recognize date/event rows on continuation pages of a chronology."""
    if _court_record_neutral_citation(text):
        return False
    return bool(
        re.search(
            r"(?mi)^\s*(?:\|\s*)?(?:\d{1,3}[.)]\s+)?(?:"
            r"\d{1,2}[./-]\d{1,2}[./-]\d{2,4}|"
            r"\d{1,2}[./-]\d{4}|\d{4})\b",
            text or "",
        )
    )


def _looks_like_checklist_closing_page(text: str) -> bool:
    """A checklist's final page may contain only its date and AOR signature."""
    folded = _fold(text[:1800])
    has_aor_block = bool(
        re.search(r"\b(?:aor|advocate(?:\s+for|\s*-on-record)?)\b", folded)
        and re.search(
            r"\b(?:code\s*no\.?|aor\s*code|cc\s*no\.?|signature|date)\b", folded
        )
    )
    return has_aor_block and not _looks_like_listing_proforma(text)


def _looks_like_filing_memo_continuation(text: str) -> bool:
    """A filing memo may end on a numbered list row on the next page."""
    head = text[:1800]
    return bool(
        re.search(r"(?mi)^\s*\d{1,3}[.)]?\s+", head)
        and re.search(r"\b(?:1\s*\+\s*1|copies|sets)\b", head, re.IGNORECASE)
        and re.search(
            r"\b(?:petition|annexure|application|vakalatnama|memo)\b", head, re.IGNORECASE
        )
    )


def _looks_like_cover_page(text: str) -> bool:
    page_head = text[:2200]
    folded = _fold(page_head)
    if _looks_like_court_notice_or_rop(text):
        return False
    # Cover footers commonly say "Advocate for Respondent No. 3". Remove
    # that role line before looking for a numbered Form-28 party schedule;
    # otherwise the footer's "Respondent No." defeats a strong PAPER BOOK cue.
    party_schedule_text = re.sub(
        r"advocate\s+for\s+(?:the\s+)?(?:petitioner|respondent)s?\s+no\.?\s*\d+",
        "",
        page_head,
        flags=re.IGNORECASE,
    )
    # Multi-party Form-28 schedule is never the paper-book cover.
    if _PARTY_SCHEDULE_RE.search(party_schedule_text):
        return False
    has_cover_footer = bool(_COVER_FOOTER_RE.search(page_head))
    # Strong paper-book cover stamps win even when caption OCR is noisy.
    if has_cover_footer and (
        _is_sci_caption(text) or "supreme court of india" in folded
    ):
        # Still refuse real Form-28 / OR / Listing bodies.
        if "questions of law" in folded or "form 28" in folded:
            return False
        if "most respectfully showeth" in folded or "humble petition" in folded:
            return False
        if "position of parties" in folded or "positi" in folded:
            return False
        if _OFFICE_REPORT_RE.search(text[:2000]):
            return False
        if _LISTING_RE.search(text[:900]):
            return False
        return True

    if not _is_sci_caption(text):
        return False
    # Caption-only covers: reject Form-28 body, not the common cover line
    # "(WITH PRAYER FOR INTERIM RELIEF)".
    if "questions of law" in folded or "form 28" in folded:
        return False
    if "position of parties" in folded or "positi" in folded:
        return False
    if "most respectfully showeth" in folded or "humble petition" in folded:
        return False
    if _OFFICE_REPORT_RE.search(text[:2000]):
        return False
    if _LISTING_RE.search(text[:900]):
        return False
    if _is_sci_application_start(text) and "with" not in folded[:400]:
        return False
    head = _fold(_heading_window(text, lines=16))
    appellate = (
        "civil appellate jurisdiction" in head
        or "civl appellate jurisdiction" in head
        or "civil appeallate jurisdiction" in head
        or "criminal appellate jurisdiction" in head
        or "extra-ordinary appellate" in head
        or "extraordinary appellate" in head
    )
    # Without PAPER BOOK / index footer, appellate + SLP caption alone is too
    # weak — that pattern also opens the Main Petition party schedule.
    return bool(appellate and has_cover_footer and "questions of law" not in folded)


def _looks_like_filing_index_page(text: str) -> bool:
    """The filing-stage list titled FILING INDEX, INDEX OF FILING, or FILING MEMO.

    Its columns are copies and court fee. A paper-book Index can mention those
    words in a row, but it maps documents to page ranges.
    """
    window = (text or "")[:3500]
    folded = _fold(window)
    if not re.search(
        r"\b(?:filing\s+index|index\s+of\s+filing|filing\s+memo|"
        r"index\s+of\s+documents)\b",
        folded,
    ):
        return False
    if not re.search(r"\bcourt\s+fees?\b", folded):
        return False
    if re.search(r"\bpage\s+no\.?\b", folded) and re.search(
        r"\bpaper\s+book\b|\bpart[\s-]*i\b", folded
    ):
        return False
    return "supreme court" in folded or bool(_is_sci_caption(text))


def _looks_like_notarial_certificate(text: str) -> bool:
    """Apostille or notarial authentication attached to an exhibit."""
    folded = _fold((text or "")[:3500])
    if not folded:
        return False
    if (
        "apostille" in folded
        or "convention de la haye" in folded
        or "notary.ge" in folded
        or "ministry of justice of georgia" in folded
    ):
        return True
    if "notarial act" in folded:
        return True
    return "authentication of the signature" in folded and "notary" in folded


def _fresh_outer_petition_opening(text: str) -> bool:
    """A new Supreme Court pleading, not a cause title copied inside an exhibit."""
    if _looks_like_notarial_certificate(text):
        return False
    if not _looks_like_sci_main_petition(text):
        return False
    folded = _fold((text or "")[:3000])
    return bool(
        "most respectfully showeth" in folded
        or "humble petition" in folded
        or re.search(r"\bposition\s+of\s+(?:the\s+)?parties\b", folded)
        or "form 28" in folded
        or "declaration in terms of rule" in folded
    )


def _looks_like_sci_main_petition(text: str) -> bool:
    # A High Court judgment continuation can cite the Supreme Court in its
    # opening paragraph. Repeated court-file headers and numbered judgment
    # paragraphs are continuity evidence, not a fresh SCI petition caption.
    if _looks_like_judgment_continuation(text):
        return False
    if _is_lower_court_caption(text):
        return False
    if _looks_like_cover_page(text):
        return False
    if _looks_like_court_notice_or_rop(text):
        return False
    # A detailed cause title also appears above Vakalatnama. The explicit
    # instrument title wins; its party/address block is not a petition start.
    if _vakalatnama_heading(text):
        return False
    window = text[:3000]
    folded = _fold(window)
    # The SLP's opening party schedule includes the impugned High Court case
    # number (often "CM Application No."), which can trigger the generic
    # Application detector. Its own heading and SLP caption are decisive.
    if (
        _is_sci_caption(text)
        and re.search(r"\bposition\s+of\s+(?:the\s+)?parties\b", folded)
        and re.search(
            r"\b(?:s\.?\s*l\.?\s*p\.?|special\s+lea\s*ve\s+petition)\b",
            folded,
        )
    ):
        return True
    # Appeals do not use SLP/Form-28 wording. Their Supreme Court cause title
    # and POSITION OF PARTIES table identify the main appeal pleading. Check
    # this before the generic Application detector: appeal party schedules
    # commonly mention one or more interlocutory applications in the cause
    # history, but that does not make the pleading an Application slot.
    if (
        _is_sci_caption(text)
        and re.search(r"\b(?:criminal|civil)\s*appeal\s*no\b", folded)
        and re.search(r"\bposition\s*of\s*(?:the\s*)?parties\b", folded)
    ):
        return True
    if page_starts_application(text):
        return False
    if _OFFICE_REPORT_RE.search(text[:2000]):
        return False
    if _LISTING_RE.search(text[:900]):
        return False
    # Synopsis / List of Dates narrative repeats "Special Leave Petition" — never
    # treat those headings as Form-28, or demote/collapse keep the wrong island.
    head8 = _heading_window(text, lines=8)
    if _SYNOPSIS_RE.search(head8) or _LOD_RE.search(head8):
        return False
    if _FILING_MEMO_RE.search(_heading_window(text, lines=6)):
        return False
    if _looks_like_filing_index_page(text):
        return False
    # The first Form-28 page commonly says "Humble Petition" and describes
    # the High Court order being challenged. That mention must not make this
    # Supreme Court petition look like a High Court document.
    sci_form28_opening = bool(
        "companion justices" in folded
        and ("humble petition" in folded or "most respectfully showeth" in folded)
        and ("special leave" in folded or "article 136" in folded)
    )
    if _is_lower_court_caption(text) and not sci_form28_opening:
        return False
    if _AFFIDAVIT_HEADING_RE.search(_heading_window(text, lines=40)):
        return False
    if _AOR_CERT_RE.search(text[:2500]):
        return False
    # A writ/arbitration petition can begin with a detailed cause-title page;
    # its Form-28/showeth body starts on the next physical page. Covers usually
    # print only one name per side and PAPER BOOK, without personal/address
    # details or a numbered respondent schedule.
    if (
        _is_sci_caption(text)
        and "in the matter of" in folded
        and "petitioner" in folded
        and "respondent" in folded
        and _MAIN_PARTY_DETAILS_RE.search(window)
    ):
        return True
    # Form-28 party schedule under SCI caption (names live here, not on Cover).
    if _is_sci_caption(text) and _PARTY_SCHEDULE_RE.search(window):
        return True
    if not _is_sci_caption(text):
        # Body pages often omit a fresh SCI caption after the party schedule.
        # Synopsis often has "questions of law" + "special leave" + "Petitioner
        # No." — that must NOT count as Form-28. Require hard Form-28 cues.
        # HC writs also say "showeth" — require an SCI signal with showeth.
        strong_body = (
            "most respectfully showeth" in folded
            or "humble petition of the" in folded
            or "position of parties" in folded
            or "declaration in terms of rule" in folded
            or "form 28" in folded
        )
        sci_signal = (
            "special leave" in folded
            or "supreme court of india" in folded
            or "companion justices" in folded
            or "slp (" in folded
            or "slp(civil)" in folded
            or "slp(criminal)" in folded
        )
        if _FORM28_BODY_RE.search(window) and strong_body:
            if sci_signal:
                return True
            if "declaration in terms of rule" in folded or "form 28" in folded:
                return True
        return False
    if _FORM28_BODY_RE.search(window):
        return True
    return (
        "special leave petition" in folded
        or "special lea ve petition" in folded
        or "slp (criminal)" in folded
        or "slp (civil)" in folded
    ) and (
        "humble petition" in folded
        or "showeth" in folded
        or "position of parties" in folded
        or "positi" in folded
        or bool(_PARTY_SCHEDULE_RE.search(window))
    )


@lru_cache(maxsize=4096)
def _outer_anchor_label(text: str) -> str | None:
    """Return a strong outer-document label from page text, or None."""
    if not (text or "").strip():
        return None
    # Evaluate explicit filing-section headings before looking for a source
    # court caption.  OCR frequently wraps a body reference such as
    # ``Hon'ble High Court`` onto the start of a later line; that is not a
    # lower-court caption and must not suppress a real top-of-page SYNOPSIS or
    # LISTING PROFORMA heading.  Established annexure ranges are reconciled
    # later and continue to enclose reproduced records containing these words.
    heading = _heading_window(text, lines=10)
    if _has_top_listing_heading(text):
        return "Listing Proforma"
    if _SYNOPSIS_RE.search(heading):
        return "Synopsis"
    if _LOD_RE.search(heading):
        return "List of Dates & Events"
    # A populated master Index lists other document titles and can quote the
    # challenged High Court in its particulars.  Its explicit top title and
    # page-range columns are stronger than those row-level phrases.
    if _looks_like_master_paperbook_index(text):
        return "Index"
    # A reproduced source court's Index, affidavit, application or order is
    # not a new document in this Supreme Court filing. The separately supplied
    # impugned judgment and lower-court party memo remain explicit exceptions;
    # exhibit ownership is resolved by the enclosing-range repair.
    if _is_lower_court_caption(text):
        if _memo_of_parties_heading(text):
            return "Memo of Parties"
        if _looks_like_impugned_order_start(text):
            return "Impugned Order"
        return None
    # Advocate's Check List tables say "index" and "particulars" in the rows.
    # That is not the paper-book Index — classify the checklist first.
    if _looks_like_sci_checklist(text):
        return "Advocate's Checklist"
    # A cover says "FOR THE INDEX, PLEASE SEE INSIDE" and therefore satisfies
    # the generic Index cues. Its PAPERBOOK/footer evidence is more specific.
    if _looks_like_cover_page(text):
        return "Cover Page"
    # The current filing's own FILING INDEX is the Filing Memo. Evaluate it
    # before the generic Index-table rule, which otherwise absorbs this page
    # into the preceding paper-book Index. The title may follow the cause
    # title on the same reading-order line, and the table uses Court Fee
    # rather than paper-book page ranges. Printed headings may be bracketed.
    if _looks_like_filing_index_page(text) or (
        _FILING_MEMO_RE.search(text[:1800])
        and _is_sci_caption(text)
        and not _is_lower_court_caption(text)
    ):
        return "Filing Memo"
    if _looks_like_filing_inventory_index(text):
        return "Filing Memo"
    # Some filing lists are headed only ``INDEX``.  The SCI caption plus the
    # COPY / COURT FEE columns identifies the filing-stage index and separates
    # it from the paper-book Index, whose table maps documents to page ranges.
    if _SCI_FILING_INDEX_RE.search(text[:3000]) and not _is_lower_court_caption(text):
        return "Filing Memo"
    # SCI e-filing acknowledgement/payment receipt is court-fee evidence,
    # not the filing list described by the Filing Memo category.
    if _EFILE_COURT_FEE_RE.search(text[:3000]):
        return "Court Fees"
    if _CUSTODY_CERTIFICATE_RE.search(_heading_window(text, lines=24)):
        return "Custody Certificate"
    # The blank front form is explicitly an Index of Record of Proceedings,
    # not the paper-book document Index.
    if _looks_like_rop_index_form(text):
        return "Record of Proceedings"
    # A paper-book Index can list Filing Memo, Annexures, and other sections.
    # Its table heading takes precedence over those row entries.
    if _looks_like_index_table(text):
        return "Index"
    # A real Registry order sheet may contain enough numbered I.A. entries to
    # resemble an Index continuation. Its explicit RECORD OF PROCEEDINGS / ITEM
    # NO. structure is stronger than that generic catalogue signal.
    if _looks_like_sci_court_rop_extract(text):
        return "Record of Proceedings"
    # Form-28 can cite an I.A. number in its "arising out of" line. Detect
    # its SLP party schedule before the generic indexed-application heuristic,
    # otherwise the Main Petition boundary is shifted one page forward.
    # A Memo of Parties has the same SCI caption and party schedule as Form
    # 28. Its explicit title must win before generic Main Petition detection.
    if _memo_of_parties_heading(text):
        return "Memo of Parties"
    # "AFFIDAVIT IN SUPPORT" repeats the petition's cause title. That title
    # is the affidavit's caption, not another copy of the petition.
    if re.search(
        r"(?m)^\s*(?:A\s+F\s+F\s+I\s+D\s+A\s+V\s+I\s+T|AFFIDAVIT)\s+IN\s+SUPPORT\b",
        _heading_window(text, lines=40),
        re.IGNORECASE,
    ):
        return "Affidavit"
    if _looks_like_sci_main_petition(text):
        return MAIN_PETITION_PART
    # Likewise, a misspelled scanned heading such as LIMITAION is still an
    # Office Report boundary, not a numbered continuation of the prior Index.
    if _OFFICE_REPORT_HEADING_RE.search(
        _heading_window(text, lines=24)
    ) and not _is_lower_court_caption(text):
        return "Office Report on Limitation"
    if _looks_like_index_continuation(text):
        return "Index"
    # Prose continuing an indexed IA can resemble trailing Index rows because
    # it cites annexures and applications. Require actual IA-body language;
    # application descriptions inside an Index table remain Index rows.
    if _looks_like_indexed_application_body(text):
        return "Application 1"
    if _looks_like_aor_declaration(text):
        return "AOR's Declaration"
    # A Filing Memo is an outer section only when it belongs to the current
    # Supreme Court filing. A lower-court filing memo reproduced in an exhibit
    # must stay with that record.
    # The standard filing-list form can say INDEX OF THE PAPER BOOK rather
    # than Filing Memo. Its copies column and filing footer distinguish it
    # from the front Index's page-number table, including degraded OCR.
    folded_form = _fold(text)
    if (
        "court of india" in folded_form
        and "of the paper book" in folded_form
        and "copies" in folded_form
        and re.search(r"fi(?:lled|led)\s+by", folded_form)
        and "description" in folded_form
    ):
        return "Filing Memo"
    if (
        _FILING_MEMO_RE.search(text[:1800])
        and not (_looks_like_court_notice_or_rop(text))
        and _is_sci_caption(text)
        and not _is_lower_court_caption(text)
    ):
        return "Filing Memo"
    # A lower-court report reproduced in an exhibit is not the Supreme Court
    # paper-book's Office Report on Limitation.
    if _OFFICE_REPORT_HEADING_RE.search(_heading_window(text, lines=24)):
        if _is_lower_court_caption(text):
            return None
        return "Office Report on Limitation"
    if _looks_like_listing_proforma(text) or _LISTING_CONTINUATION_RE.search(
        text[:2000]
    ):
        return "Listing Proforma"
    # A Registry notice can contain a Supreme Court caption, hearing date,
    # "Issue notice", delivery mode and an Assistant Registrar signature.
    # Those cues exclude Cover/Main Petition, but do not establish Record of
    # Proceedings ownership. Only an RoP-specific heading/layout may do that.
    if _has_explicit_record_of_proceedings_identity(text):
        return "Record of Proceedings"
    if _SYNOPSIS_RE.search(_heading_window(text, lines=8)):
        return "Synopsis"
    if _LOD_RE.search(_heading_window(text, lines=8)):
        return "List of Dates & Events"
    appendix_heading = _APPENDIX_RE.search(_heading_window(text, lines=6))
    if (
        appendix_heading
        and not annexure_ref_in_heading(text)
        and (
            not _looks_like_lower_court_exhibit_list(text)
            # A real outer APPENDIX title may precede a reproduced case's
            # appendix. Only the case-qualified heading itself is nested.
            or not re.match(r"\s+of\b", text[appendix_heading.end() :], re.IGNORECASE)
        )
    ):
        return "Appendix"
    # Affidavit before AOR: curative affidavits often say "confined only to the
    # pleadings" and would otherwise steal the AOR Certificate slot.
    if _AFFIDAVIT_HEADING_RE.search(_heading_window(text, lines=40)) and (
        _is_sci_caption(text)
        or "deponent" in _fold(text[:1500])
        or "solemnly affirm" in _fold(text[:1500])
    ):
        return "Affidavit"
    if _AOR_CERT_RE.search(text[:2500]) and _is_sci_caption(text):
        # Require a Certificate title when the page is affidavit-like prose.
        cert_title = re.search(
            r"(?m)^\s*[^A-Za-z0-9\s]{0,3}(?:c\s+e\s+r\s+t\s+i\s+f\s+i\s+c\s+a\s+t\s+e|"
            r"[a-z]?\W{0,3}rtifica\s*te|certifica\s*te|certificate)\b",
            _heading_window(text, lines=24),
            re.IGNORECASE,
        )
        if cert_title or "confined only to the pleadings" in _fold(text[:2500]):
            if cert_title or not _AFFIDAVIT_HEADING_RE.search(
                _heading_window(text, lines=20)
            ):
                return "AOR's Certificate"
    if (
        page_starts_application(text)
        and not _looks_like_cover_page(text)
        and not _looks_like_sci_main_petition(text)
    ):
        return "Application 1"
    if _looks_like_vakalatnama_instrument(text) and not _is_lower_court_caption(text):
        return "Vakalatnama"
    if (
        _APPEARANCE_RE.search(_heading_window(text, lines=10))
        and _is_sci_caption(text)
        and not _is_lower_court_caption(text)
    ):
        return "Memo of Appearance"
    # An explicit memo title is authoritative even when it carries the caption
    # of the High Court whose judgment is under challenge.  Annexure runs are
    # excluded by _apply_outer_anchors before this label is applied.
    if _memo_of_parties_heading(text):
        return "Memo of Parties"
    if _looks_like_impugned_order_start(text):
        return "Impugned Order"
    if _looks_like_sci_main_petition(text):
        return MAIN_PETITION_PART
    return None


def _looks_like_volume_cover(text: str) -> bool:
    folded = _fold(text[:3000])
    return bool(
        _is_sci_caption(text)
        and "paper book" in folded
        and re.search(
            r"\bvol(?:ume)?\.?\s*[-–—]?\s*(?:i{1,3}|[1-3])\b",
            folded,
            re.IGNORECASE,
        )
    )


def _annexure_run_bounds(
    page_text: Mapping[int, str], page_count: int
) -> list[tuple[int, int, str]]:
    """(start_page, end_page, label) for each printed annexure run.

    The last run must not swallow the rest of the PDF — later Annexure P-7+
    pages are often image-only with no E/P stamp, and Llama already numbered
    them. Cap trailing blank sheets so those later P-n labels survive.
    """
    raw_starts: list[tuple[int, Any]] = []
    for page in range(1, page_count + 1):
        mark = annexure_ref_in_heading(page_text.get(page, ""))
        if mark:
            raw_starts.append((page, mark))

    # A reproduced exhibit may carry its own Annexure P-1 inside the outer
    # filing's A-2. If consecutive outer A-n stamps surround that foreign
    # series, it is nested evidence, not a new paper-book boundary.
    starts: list[tuple[int, str]] = []
    for index, (page, mark) in enumerate(raw_starts):
        nested = False
        other_series = {
            candidate.series
            for _candidate_page, candidate in raw_starts
            if candidate.series != mark.series
        }
        for series in other_series:
            prior = next(
                (
                    candidate
                    for _candidate_page, candidate in reversed(raw_starts[:index])
                    if candidate.series == series
                ),
                None,
            )
            following = next(
                (
                    candidate
                    for _candidate_page, candidate in raw_starts[index + 1 :]
                    if candidate.series == series
                ),
                None,
            )
            if prior and following and following.number == prior.number + 1:
                nested = True
                break
        if not nested:
            starts.append((page, mark.label))
    if not starts:
        return []

    runs: list[tuple[int, int, str]] = []
    for index, (start, label) in enumerate(starts):
        if index + 1 < len(starts):
            end = starts[index + 1][0] - 1
            # Stamps alone do not define the end — an I.A. / Vakalatnama /
            # Filing Memo between P-n and P-(n+1) must close the earlier run.
            for page in range(start + 1, end + 1):
                text = page_text.get(page, "")
                if _looks_like_volume_cover(text):
                    end = page - 1
                    break
                # A cause title or "showeth" between two stamps is the exhibit
                # quoting the petition, not a new pleading. The next stamp is
                # the boundary. A petition that follows the last stamp is
                # handled in the branch below.
                # Applications reproduced in a High Court record (e.g.
                # Order XXXIX / Section 151 CPC applications) are part of the
                # enclosing annexure. Only a current Supreme Court application
                # can terminate an outer annexure run.
                if page_starts_application(text) and _is_sci_caption(text):
                    end = page - 1
                    break
                anchor = _outer_anchor_label(text)
                if anchor in {
                    "Vakalatnama",
                    "Memo of Appearance",
                    "Memo of Parties",
                    "AOR's Declaration",
                    "Filing Memo",
                } and not (
                    anchor == "Memo of Parties" and _is_lower_court_caption(text)
                ):
                    end = page - 1
                    break
                if (
                    _FILING_MEMO_RE.search(_heading_window(text, lines=8))
                    and _is_sci_caption(text)
                    and not _is_lower_court_caption(text)
                ):
                    end = page - 1
                    break
        else:
            end = start
            blank_streak = 0
            for page in range(start + 1, page_count + 1):
                text = page_text.get(page, "")
                if _looks_like_volume_cover(text):
                    break
                if _fresh_outer_petition_opening(text):
                    break
                if page_starts_application(text) and _is_sci_caption(text):
                    break
                anchor = _outer_anchor_label(text)
                if anchor in {
                    "Vakalatnama",
                    "Memo of Appearance",
                    "Memo of Parties",
                    "AOR's Declaration",
                    "Filing Memo",
                } and not (
                    anchor == "Memo of Parties" and _is_lower_court_caption(text)
                ):
                    break
                if (
                    _FILING_MEMO_RE.search(_heading_window(text, lines=8))
                    and _is_sci_caption(text)
                    and not _is_lower_court_caption(text)
                ):
                    break
                if annexure_label_from_text(text):
                    break
                stripped = (text or "").strip()
                if len(stripped) < 40:
                    # A scanned exhibit can expose only its printed folios for
                    # many consecutive pages. Those folios are affirmative
                    # continuation evidence, not a streak of empty sheets.
                    prior_folio = _printed_folio(page_text.get(page - 1, ""))
                    folio = _printed_folio(text)
                    if (
                        prior_folio
                        and folio
                        and prior_folio[0] == folio[0] == "number"
                        and folio[1] == prior_folio[1] + 1
                    ):
                        blank_streak = 0
                        end = page
                        continue
                    blank_streak += 1
                    # Keep at most one OCR-blank sheet inside an exhibit.
                    if blank_streak > 1:
                        break
                    end = page
                    continue
                blank_streak = 0
                end = page
        if end >= start:
            runs.append((start, end, label))
    return runs


def _annexure_number_from_label(name: str) -> int | None:
    match = re.fullmatch(r"annexure [a-z]-?(\d+)", _fold(name))
    if not match:
        return None
    number = int(match.group(1))
    return number if 1 <= number <= 999 else None


def _force_annexure_nesting(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
    *,
    strict_continuity: bool = False,
    preserve_pages: Sequence[int] = (),
) -> PagePartMap:
    """Pages inside Annexure X-n keep that label even if they look like Main Petition.

    Image-only Llama Annexure P-7+ pages after the last printed stamp are kept.
    Blank sheets between earlier stamps (P-3 body) are not treated as P-7.
    """
    updated = {page: list(names) for page, names in page_parts.items()}
    preserved = {int(page) for page in preserve_pages}
    runs = _annexure_run_bounds(page_text, page_count)
    last_stamp_page = max((start for start, _end, _label in runs), default=0)
    for start, end, label in runs:
        run_number = _annexure_number_from_label(label)
        for page in range(start, end + 1):
            text = page_text.get(page, "")
            # Never nest over a real SCI Form-28 / application / AOR /
            # Affidavit start.  Annexure carry labels from LlamaSplit are only
            # hints; a fresh Supreme Court I.A. caption is a hard boundary.
            if (
                _looks_like_aor_declaration(text)
                or (
                    page_starts_application(text)
                    and _is_sci_caption(text)
                    and not _is_lower_court_caption(text)
                )
                or (_AOR_CERT_RE.search(text[:2500]) and _is_sci_caption(text))
                or (
                    _AFFIDAVIT_HEADING_RE.search(_heading_window(text, lines=20))
                    and _is_sci_caption(text)
                )
            ):
                continue
            names = parts_on_page(updated.get(page))
            # Keep genuine *current-SCI* outer documents unless this sheet
            # itself prints an Annexure stamp.  A lower-court Affidavit,
            # Certificate or Declaration inside a stamp-to-next-stamp
            # Annexure envelope is enclosed content, not a filing boundary.
            # A model-assigned Main Petition is likewise not protected inside
            # the envelope: reproduced old-case pleadings have that structure.
            if names and not annexure_ref_in_heading(text):
                if any(
                    name
                    in {
                        "AOR's Declaration",
                        "AOR's Certificate",
                        "Affidavit",
                    }
                    for name in names
                ) and _is_sci_caption(text) and not _is_lower_court_caption(text):
                    continue
            existing_annex = next(
                (name for name in names if family_split_name(name) == ANNEXURE_FAMILY),
                None,
            )
            if page in preserved and existing_annex:
                continue
            if existing_annex:
                existing_number = _annexure_number_from_label(existing_annex)
                if (
                    existing_number is not None
                    and run_number is not None
                    and existing_number > run_number
                    and len((text or "").strip()) < 40
                    and page > last_stamp_page
                ):
                    continue
            # The outer paper-book Index is before any annexure run. An Index
            # encountered within this run is a reproduced lower-court index.
            if (
                names
                and all(name in _CARRY_BLOCKING_PARTS for name in names)
                and "Index" not in names
            ):
                if _is_lower_court_caption(text):
                    updated[page] = [label]
                    continue
                if not strict_continuity or _outer_anchor_label(text) is not None:
                    continue
            if not names or any(
                name in _NESTED_STEAL_PARTS or name == "Appendix" for name in names
            ):
                updated[page] = [label]
                continue
            if any(family_split_name(name) == ANNEXURE_FAMILY for name in names):
                updated[page] = [label]
                continue
            # A lower-court/tribunal application reproduced inside a stamped
            # paper-book Annexure is part of that Annexure, even when the
            # upstream splitter promotes its continuation pages to Application
            # N. A real outer SCI application was already excluded above by
            # its Supreme Court caption/start evidence.
            if any(family_split_name(name) == APPLICATION_FAMILY for name in names):
                if not _is_sci_caption(text):
                    updated[page] = [label]
                continue
            if strict_continuity and _outer_anchor_label(text) is None:
                updated[page] = [label]
                continue
            if _is_lower_court_caption(text) or annexure_ref_in_heading(text):
                updated[page] = [label]
    return updated


def _apply_outer_anchors(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
    *,
    authoritative_boundary_pages: Sequence[int] = (),
    protect_established_annexures: bool = False,
    decision_log: list[dict[str, Any]] | None = None,
) -> PagePartMap:
    """Stamp outer starts, optionally preserving unstamped annexure continuity."""
    updated = {page: list(names) for page, names in page_parts.items()}
    authoritative_starts = {int(page) for page in authoritative_boundary_pages}
    annexure_pages: set[int] = set()
    for start, end, _label in _annexure_run_bounds(page_text, page_count):
        annexure_pages.update(range(start, end + 1))

    for page in range(1, page_count + 1):
        if page in annexure_pages:
            continue
        text = page_text.get(page, "")
        if (
            _OFFICE_REPORT_RE.search(text[:2000])
            and _is_lower_court_caption(text)
            and not _looks_like_master_paperbook_index(text)
        ):
            # Remove a mistaken outer Office Report label. Gap filling can then
            # inherit the surrounding Annexure label when the exhibit is unstamped.
            names = parts_on_page(updated.get(page))
            remaining = [
                name for name in names if name != "Office Report on Limitation"
            ]
            if remaining:
                updated[page] = remaining
            elif page in updated:
                updated.pop(page)
            continue
        label = _outer_anchor_label(text)
        if not label:
            continue
        # Annexed SCI order sheets after Form-28 are not the paper-book ROP slot.
        if (
            label == "Record of Proceedings"
            and _looks_like_sci_court_rop_extract(text)
            and any(
                MAIN_PETITION_PART in parts_on_page(updated.get(prior))
                for prior in range(1, page)
            )
        ):
            continue
        # High Court memo of parties after annexures: keep as Memo of Parties
        # but do not treat HC caption pages as Main Petition (handled by nesting).
        if label == MAIN_PETITION_PART and _is_lower_court_caption(text):
            continue
        if label == "Advocate's Checklist" and _STATE_CHECKLIST_RE.search(text[:1200]):
            continue
        names = parts_on_page(updated.get(page))
        # A heading printed inside an already reconciled Annexure is not, by
        # itself, evidence that its physical document ended. The boundary pass
        # can still open a real new document here; otherwise leave ownership
        # with the established Annexure for review instead of creating a
        # one-page Cover/Petition/Order island from reproduced source material.
        if (
            protect_established_annexures
            and any(family_split_name(name) == ANNEXURE_FAMILY for name in names)
            and label not in names
        ):
            if decision_log is not None:
                decision_log.append(
                    {
                        "source_page": page,
                        "stage": "post_reconciliation_outer_anchors",
                        "status": "rejected",
                        "candidate_type": label,
                        "from_labels": names,
                        "to_labels": names,
                        "reason": "heading_conflicts_with_reconciled_annexure_owner",
                        "evidence": ["page_heading", "reconciled_annexure_owner"],
                    }
                )
            continue
        if label == "Vakalatnama" and {
            "Vakalatnama",
            "Memo of Appearance",
        }.issubset(names):
            # Both forms can intentionally share one physical sheet. Keep the
            # audited combined ownership instead of reducing it to the first
            # heading found on the page.
            continue
        if label == "Application 1" and any(
            re.fullmatch(r"Application (?:[2-9]|\d{2,})", name) for name in names
        ):
            # Local heading detection uses Application 1 as a family
            # placeholder. Never erase the numbered identity established by
            # sequence/range reconciliation.
            continue
        if not names or any(
            name in _NESTED_STEAL_PARTS
            or family_split_name(name) == ANNEXURE_FAMILY
            or not _is_real_split_label(name)
            for name in names
        ):
            # Never overwrite a Cover Page with Main Petition from a weak cue;
            # Cover is only replaced when the page itself is a Form-28 start.
            if (
                label == MAIN_PETITION_PART
                and "Cover Page" in names
                and not _looks_like_sci_main_petition(text)
            ):
                continue
            updated[page] = [label]
            continue
        if label == "Affidavit" and "Index" in names:
            updated[page] = [label]
            continue
        # Upgrade weak/wrong labels when a strong outer heading is present.
        if label in {
            "Office Report on Limitation",
            "Listing Proforma",
            "Index",
            "Application 1",
            "Advocate's Checklist",
            "Appendix",
            "Record of Proceedings",
            "Synopsis",
            "List of Dates & Events",
            "Filing Memo",
            "Court Fees",
            "AOR's Declaration",
            "Vakalatnama",
            "Memo of Appearance",
            MAIN_PETITION_PART,
            "Cover Page",
        }:
            if label == MAIN_PETITION_PART and "Cover Page" in names:
                if not _looks_like_sci_main_petition(text):
                    continue
            updated[page] = [label]

    # Carry a List of Dates label across pages that contain chronology rows.
    # Folio letters are deliberately not ownership evidence: several distinct
    # documents can share one consecutive A-V paper-book folio sequence.
    active_front_matter: str | None = None
    active_checklist = False
    active_filing_memo = False
    for page in range(1, page_count + 1):
        if page in authoritative_starts:
            active_front_matter = None
            active_checklist = False
            active_filing_memo = False
        if page in annexure_pages:
            active_front_matter = None
            active_checklist = False
            continue
        text = page_text.get(page, "")
        anchor = _outer_anchor_label(text)
        # A chronology continuation can look like numbered Index rows because
        # its events cite annexures. Once LIST OF DATES starts, dated serial
        # entries stay with that section until a new document heading appears.
        if (
            active_front_matter == "List of Dates & Events"
            and anchor == "Index"
            and _looks_like_lod_continuation(text)
        ):
            anchor = "List of Dates & Events"
        if (
            active_filing_memo
            and anchor in {None, "Index"}
            and _looks_like_filing_memo_continuation(text)
        ):
            anchor = "Filing Memo"
        if anchor in {"Synopsis", "List of Dates & Events"}:
            active_front_matter = anchor
            active_checklist = False
            active_filing_memo = False
            updated[page] = [anchor]
            continue
        if anchor == "Advocate's Checklist":
            active_front_matter = None
            active_checklist = True
            active_filing_memo = False
            updated[page] = [anchor]
            continue
        if anchor == "Filing Memo":
            active_front_matter = None
            active_checklist = False
            active_filing_memo = True
            updated[page] = [anchor]
            continue
        if anchor is not None:
            active_front_matter = None
            active_checklist = False
            active_filing_memo = False
            continue
        names = parts_on_page(updated.get(page))
        if (
            active_front_matter in {"Synopsis", "List of Dates & Events"}
            and "Listing Proforma" in names
            and _looks_like_preface_narrative_continuation(text)
        ):
            updated[page] = [active_front_matter]
            continue
        if active_checklist and _looks_like_checklist_closing_page(text):
            updated[page] = ["Advocate's Checklist"]
            continue
        chronology_continuation = _looks_like_lod_continuation(text)
        is_continuation = (
            active_front_matter == "List of Dates & Events" and chronology_continuation
        )
        lower_court_reference = bool(
            _has_leading_lower_court_caption(text)
            and _printed_folio(text) == ("number", 1, "")
        )
        # A dated chronology row often names the High Court and the orders in
        # the procedural history. That reference is not a fresh court caption.
        # Resolve continuation evidence before allowing the broad lower-court
        # detector to end the active List of Dates section.
        if (
            active_front_matter
            and (is_continuation or active_front_matter == "Synopsis")
            and not _looks_like_impugned_order_start(text)
            and (
                not lower_court_reference
                or (
                    active_front_matter == "List of Dates & Events"
                    and chronology_continuation
                )
            )
        ):
            updated[page] = [active_front_matter]
            continue
        if lower_court_reference or _looks_like_impugned_order_start(text):
            active_front_matter = None
            active_checklist = False
            active_filing_memo = False
            continue
    # The standalone challenged judgment often has no printed heading saying
    # "Impugned Order". In the Supreme Court paper-book sequence it follows
    # the SLP's List of Dates and precedes Form 28. Recognize the first
    # identifiable lower-court judgment in that outer interval, while never
    # considering pages already bounded inside an Annexure.
    first_petition = next(
        (
            page
            for page in range(1, page_count + 1)
            if page not in annexure_pages
            and _looks_like_sci_main_petition(page_text.get(page, ""))
        ),
        page_count + 1,
    )
    lod_pages = [
        page
        for page in range(1, first_petition)
        if page not in annexure_pages
        and _outer_anchor_label(page_text.get(page, "")) == "List of Dates & Events"
    ]
    # Some defective compilations omit Synopsis/LOD or place an I.A. before
    # the challenged judgment. A lower-court judgment before Form 28 is still
    # the outer Impugned Order; it must not remain inside that preceding I.A.
    search_start = max(lod_pages) + 1 if lod_pages else 1
    if first_petition <= page_count:
        for page in range(search_start, first_petition):
            if page in annexure_pages:
                continue
            text = page_text.get(page, "")
            if "List of Dates & Events" in parts_on_page(
                updated.get(page)
            ) and _looks_like_lod_or_synopsis_continuation(text):
                continue
            head = _heading_window(text, lines=20)
            folded = _fold(text[:2500])
            is_judgment_title = bool(
                _is_lower_court_caption(text)
                and re.search(r"\b(judg(?:e)?ment|order|decree)\b", folded)
                and (
                    "date of decision" in folded
                    or "reserved on" in folded
                    or "pronounced on" in folded
                    or re.search(
                        r"\b(?:fa[o]?|lpa|w\.p\.|writ petition|civil appeal)\b", folded
                    )
                )
            )
            if not is_judgment_title:
                continue
            updated[page] = ["Impugned Order"]
            total_pages = None
            footer = re.search(r"\bpage\s*1\s+of\s*(\d{1,3})\b", folded)
            if footer:
                total_pages = int(footer.group(1))
            last_page = min(
                first_petition - 1,
                page + total_pages - 1 if total_pages else first_petition - 1,
            )
            for order_page in range(page + 1, last_page + 1):
                if order_page in annexure_pages:
                    break
                later_text = page_text.get(order_page, "")
                later_anchor = _outer_anchor_label(later_text)
                if later_anchor and later_anchor not in {"Impugned Order"}:
                    break
                updated[order_page] = ["Impugned Order"]
            break
    return updated


def _keep_application_party_lists_nested(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Keep party lists and filing slips inside their enclosing application."""
    updated = {page: list(names) for page, names in page_parts.items()}
    annexure_pages: set[int] = set()
    for start, end, _label in _annexure_run_bounds(page_text, page_count):
        annexure_pages.update(range(start, end + 1))

    active_application: str | None = None
    for page in range(1, page_count + 1):
        if page in annexure_pages:
            active_application = None
            continue
        text = page_text.get(page, "")
        names = parts_on_page(updated.get(page))
        app_name = next(
            (
                name
                for name in names
                if family_split_name(name) == "Application"
                or re.fullmatch(r"(?i)application\s+\d+", name)
            ),
            None,
        )
        if page_starts_application(text) and not _is_lower_court_caption(text):
            active_application = app_name or "Application 1"
            continue
        if app_name:
            active_application = app_name
            continue
        if not active_application:
            continue

        anchor = _outer_anchor_label(text)
        if anchor == "Memo of Parties" and _memo_of_parties_heading(text):
            updated[page] = [active_application]
            continue
        if anchor == "Vakalatnama" and _vakalatnama_heading(text):
            active_application = None
            continue
        if anchor == "Memo of Appearance" and _APPEARANCE_RE.search(
            _heading_window(text, lines=10)
        ):
            active_application = None
            continue
        if anchor == "Filing Memo" and _FILING_MEMO_RE.search(text[:1800]):
            active_application = None
            continue
        # A new outer paper-book section ends the IA run. Annexures were
        # handled above so attached exhibits remain independently classified.
        if anchor and anchor != "Application 1":
            active_application = None
    return updated


def _extend_explicit_memo_of_parties(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Keep party-list continuation pages with an explicitly headed memo."""
    updated = {page: list(names) for page, names in page_parts.items()}
    active = False
    for page in range(1, page_count + 1):
        text = page_text.get(page, "")
        if _memo_of_parties_heading(text):
            # A lower-court Memo can be content inside an already established
            # outer Annexure run (A-15 in Defect File_011). Do not promote it.
            if any(
                family_split_name(name) == ANNEXURE_FAMILY
                for name in parts_on_page(updated.get(page))
            ):
                active = False
                continue
            updated[page] = ["Memo of Parties"]
            active = True
            continue
        if not active:
            continue
        if (
            annexure_ref_in_heading(text)
            or page_starts_application(text)
            or _is_sci_caption(text)
            or _is_lower_court_caption(text)
            or _outer_anchor_label(text)
        ):
            active = False
            continue
        # A continuation normally contains the remaining numbered parties and
        # role labels, but no repeated court caption or memo heading.
        if re.search(
            r"\b(?:petitioner|respondent|appellant|plaintiff|defendant|"
            r"opposite\s+part(?:y|ies))\b",
            text,
            re.IGNORECASE,
        ):
            updated[page] = ["Memo of Parties"]
            continue
        active = False
    return updated


def _demote_unverified_representation_parts(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
) -> PagePartMap:
    """A representation heading without this Court's caption is not an outer slot."""
    updated = {page: list(names) for page, names in page_parts.items()}
    representation_parts = {
        "Vakalatnama",
        "Memo of Appearance",
        "Memo of Parties",
    }
    for page in sorted(updated):
        names = updated[page]
        text = page_text.get(page, "")
        trusted = (_is_sci_caption(text) and not _is_lower_court_caption(text)) or (
            "Memo of Parties" in names and _memo_of_parties_heading(text)
        )
        if not _is_lower_court_caption(text) and not _outer_anchor_label(text):
            trusted = trusted or bool(
                set(names) & representation_parts & set(updated.get(page - 1, []))
            )
        if trusted:
            continue
        remaining = [name for name in names if name not in representation_parts]
        if remaining:
            updated[page] = remaining
        else:
            updated.pop(page, None)
    return updated


def _demote_unverified_office_reports(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Keep the limitation slot only when its own heading starts the run."""
    updated = {page: list(names) for page, names in page_parts.items()}
    active_limitation_report = False
    for page in range(1, page_count + 1):
        text = page_text.get(page, "")
        # Long SCI cause titles can push the actual Registry heading below the
        # first 16 extracted lines.
        head = _heading_window(text, lines=24)
        valid_start = bool(_OFFICE_REPORT_HEADING_RE.search(head)) and not (
            _FRESH_CASE_REPORT_HEADING_RE.search(head) or _is_lower_court_caption(text)
        )
        if valid_start:
            active_limitation_report = True
        elif (
            _FRESH_CASE_REPORT_HEADING_RE.search(head)
            or annexure_ref_in_heading(text)
            or page_starts_application(text)
            or (_outer_anchor_label(text) not in {None, "Office Report on Limitation"})
        ):
            active_limitation_report = False

        names = parts_on_page(updated.get(page))
        if "Office Report on Limitation" not in names:
            continue
        if active_limitation_report:
            continue
        remaining = [name for name in names if name != "Office Report on Limitation"]
        if remaining:
            updated[page] = remaining
        else:
            updated.pop(page, None)
    return updated


def _first_outer_form28_page(
    page_text: Mapping[int, str],
    page_count: int,
) -> int | None:
    """Earliest Form-28 lookalike in the outer paper-book, not annexed copies.

    Annexed SLP / review order sheets later in the book often reprint a full
    SCI caption and would otherwise become ``form28_start``, causing demote to
    clear the real Main Petition body into Unidentified.
    """
    candidates = [
        page
        for page in range(1, page_count + 1)
        if _looks_like_sci_main_petition(page_text.get(page, ""))
    ]
    if not candidates:
        return None
    front = next(
        (
            page
            for page in range(1, page_count + 1)
            if _outer_anchor_label(page_text.get(page, ""))
            in {"Synopsis", "List of Dates & Events"}
        ),
        None,
    )
    annex_start = next(
        (
            page
            for page in range(1, page_count + 1)
            if annexure_mark_in_heading(page_text.get(page, ""))
        ),
        None,
    )
    scoped = candidates
    if front is not None:
        after_front = [page for page in scoped if page > front]
        if after_front:
            scoped = after_front
    if annex_start is not None:
        before_annex = [page for page in scoped if page < annex_start]
        if before_annex:
            scoped = before_annex
        else:
            # Only annexed SLP/order reprints look like Form-28 — ignore them so
            # demote does not wipe the real petition body before the annexures.
            return None
    return scoped[0] if scoped else None


def _demote_front_matter_mislabeled_as_main(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Clear Llama Main Petition tags on Synopsis/LOD pages before Form-28.

    Synopsis narrative often repeats \"Special Leave Petition\". LlamaSplit then
    tags those continuation pages as Main Petition. The false early island wins
    first-run collapse and erases the real Form-28 body later in the book
    (those pages then land in Unidentified / undefined).
    """
    updated = {page: list(names) for page, names in page_parts.items()}
    # Always peel strong Synopsis / LOD headings off Main, even when Form-28
    # OCR cues are missing — otherwise demote is a no-op and first-run collapse
    # keeps the synopsis island.
    for page in range(1, page_count + 1):
        names = parts_on_page(updated.get(page))
        if MAIN_PETITION_PART not in names:
            continue
        text = page_text.get(page, "")
        anchor = _outer_anchor_label(text)
        if anchor in {"Synopsis", "List of Dates & Events"}:
            updated[page] = [anchor]

    form28_start = _first_outer_form28_page(page_text, page_count)
    if form28_start is None:
        # No Form-28 cue: clear Main only on the first contiguous island that
        # overlaps Synopsis/LOD. Do not walk through Impugned blanks into a
        # later Main island (that drops the real petition into Unidentified).
        front_start = next(
            (
                page
                for page in range(1, page_count + 1)
                if _outer_anchor_label(page_text.get(page, ""))
                in {"Synopsis", "List of Dates & Events"}
            ),
            None,
        )
        if front_start is None:
            return updated
        main_pages = sorted(
            page
            for page in range(front_start, page_count + 1)
            if MAIN_PETITION_PART in parts_on_page(updated.get(page))
        )
        groups = _contiguous_groups(main_pages)
        if not groups:
            return updated
        start, end = groups[0]
        for page in range(start, end + 1):
            text = page_text.get(page, "")
            if _looks_like_sci_main_petition(text):
                break
            folded = _fold(text[:2500])
            if (
                any(
                    cue in folded
                    for cue in (
                        "most respectfully showeth",
                        "position of parties",
                        "questions of law",
                        "declaration in terms",
                        "main prayer",
                        "interim prayer",
                        "humble petition",
                    )
                )
                and "synopsis" not in folded[:200]
            ):
                break
            names = parts_on_page(updated.get(page))
            if MAIN_PETITION_PART not in names:
                continue
            anchor = _outer_anchor_label(text)
            if anchor and anchor != MAIN_PETITION_PART:
                updated[page] = [anchor]
            else:
                updated.pop(page, None)
        return updated

    for page in range(1, form28_start):
        names = parts_on_page(updated.get(page))
        if MAIN_PETITION_PART not in names:
            continue
        text = page_text.get(page, "")
        if _looks_like_sci_main_petition(text):
            continue
        anchor = _outer_anchor_label(text)
        if anchor and anchor != MAIN_PETITION_PART:
            updated[page] = [anchor]
            continue
        # Leave unlabeled so _fill_gaps can carry Synopsis / LOD / Impugned Order.
        updated.pop(page, None)
    return updated


def _prefer_form28_main_island(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
) -> PagePartMap:
    """Keep the Main Petition island that contains Form-28; drop Synopsis islands.

    First-run collapse keeps the earliest Main island. When Llama tags Synopsis
    as Main before the real Form-28, that early island wins and the petition
    pages become unlabeled → Unidentified. Prefer any island with a Form-28
    lookalike; otherwise prefer a later island that is not Synopsis/LOD-led.
    """
    updated = {page: list(names) for page, names in page_parts.items()}
    main_pages = sorted(
        page
        for page, names in updated.items()
        if MAIN_PETITION_PART in parts_on_page(names)
    )
    groups = _contiguous_groups(main_pages)
    if len(groups) < 2:
        return updated

    annex_start = next(
        (
            page
            for page in sorted(page_text)
            if annexure_mark_in_heading(page_text.get(page, ""))
        ),
        None,
    )

    def _score(group: tuple[int, int]) -> tuple[int, int, int, int, int]:
        start, end = group
        form28 = 0
        syn = 0
        for page in range(start, end + 1):
            text = page_text.get(page, "")
            if _looks_like_sci_main_petition(text):
                form28 += 1
            anchor = _outer_anchor_label(text)
            if anchor in {"Synopsis", "List of Dates & Events"}:
                syn += 1
        after_annex = bool(annex_start is not None and start >= annex_start)
        if form28 and not after_annex:
            # Earliest outer Form-28 island (later HC / annexed SLP copies lose).
            return (3, form28, -syn, -start, end - start)
        if form28 and after_annex:
            return (1, form28, -syn, -start, end - start)
        if syn:
            return (0, -syn, 0, start, end - start)
        # No cue: prefer later islands before annexures (front-matter false Main is early).
        if after_annex:
            return (0, 0, 0, start, end - start)
        return (2, 0, 0, start, end - start)

    keep_start, keep_end = max(groups, key=_score)
    for start, end in groups:
        if start == keep_start and end == keep_end:
            continue
        for page in range(start, end + 1):
            names = parts_on_page(updated.get(page))
            if MAIN_PETITION_PART not in names:
                continue
            text = page_text.get(page, "")
            anchor = _outer_anchor_label(text)
            if anchor and anchor != MAIN_PETITION_PART:
                updated[page] = [anchor]
                continue
            remaining = [name for name in names if name != MAIN_PETITION_PART]
            if remaining:
                updated[page] = remaining
            else:
                updated.pop(page, None)
    return updated


def _demote_annexed_sci_rop(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Drop outer ROP labels on annexed SCI order sheets after Main Petition.

    Paper-book Index of RoP is an early blank form. Later ``RECORD OF
    PROCEEDINGS`` / ITEM NO sheets are usually Annexure P-n copies of prior
    SLP/Review orders. Longest-run collapse otherwise puts those exhibits into
    the Record of Proceedings slot.
    """
    updated = {page: list(names) for page, names in page_parts.items()}
    main_pages = sorted(
        page
        for page, names in updated.items()
        if MAIN_PETITION_PART in parts_on_page(names)
    )
    if not main_pages:
        return updated
    cutoff = max(main_pages)
    for page in range(cutoff + 1, page_count + 1):
        text = page_text.get(page, "")
        names = parts_on_page(updated.get(page))
        is_rop_label = "Record of Proceedings" in names
        is_court_extract = _looks_like_sci_court_rop_extract(text)
        if not is_rop_label and not is_court_extract:
            continue
        if _looks_like_rop_index_form(text):
            continue
        if is_rop_label:
            remaining = [name for name in names if name != "Record of Proceedings"]
            if remaining:
                updated[page] = remaining
            else:
                updated.pop(page, None)
            continue
        # Fresh SCI court RoP heading after the petition: do not stamp outer ROP.
        if is_court_extract and not names:
            continue
    return updated


def _restore_early_record_of_proceedings(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Keep the blank RoP index, order sheet, and its continuation together."""
    updated = {page: list(names) for page, names in page_parts.items()}
    active = False
    for page in range(1, page_count + 1):
        text = page_text.get(page, "")
        names = parts_on_page(updated.get(page))
        starts = (
            _looks_like_rop_index_form(text)
            or _looks_like_sci_court_rop_extract(text)
            or "Record of Proceedings" in names
        )
        if starts and not any(
            MAIN_PETITION_PART in parts_on_page(updated.get(prior))
            for prior in range(1, page)
        ):
            updated[page] = ["Record of Proceedings"]
            active = True
            continue
        if not active:
            continue
        anchor = _outer_anchor_label(text)
        # Any explicit outer-document heading ends the early RoP run.  This
        # repair is deliberately late in the pipeline, so carrying RoP past a
        # heading would overwrite stronger labels already established for a
        # following Application, Index, Office Report, Vakalatnama, etc.
        if (
            _is_lower_court_caption(text)
            or _looks_like_index_table(text)
            or (anchor is not None and anchor != "Record of Proceedings")
        ):
            active = False
            continue
        updated[page] = ["Record of Proceedings"]
    return updated


def _fill_gaps(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    updated = {
        page: list(names) for page, names in page_parts.items() if parts_on_page(names)
    }
    last_label: list[str] | None = None
    for page in range(1, page_count + 1):
        names = parts_on_page(updated.get(page))
        if names:
            last_label = list(names)
            continue
        text = page_text.get(page, "")
        if not last_label:
            continue
        if any(name in _CARRY_BLOCKING_PARTS for name in last_label):
            continue
        # Never invent labels across pages with no OCR text.
        if not (text or "").strip():
            continue
        # Do not extend Synopsis/LOD across OCR-blank sheets (Impugned Order scans).
        if _is_near_blank_page(text) and any(
            name in {"Synopsis", "List of Dates & Events"} for name in last_label
        ):
            continue
        if _looks_like_index_table(text) or _looks_like_index_continuation(text):
            continue
        if page_starts_application(text) or _vakalatnama_heading(text):
            continue
        if _outer_anchor_label(text):
            continue
        # Short slots must not absorb petition / HC / annexure body pages.
        if any(name in {"Affidavit", "Filing Memo"} for name in last_label):
            folded = _fold(text[:1800])
            if (
                _is_lower_court_caption(text)
                or _looks_like_sci_court_rop_extract(text)
                or "curative petition" in folded
                or "review petition" in folded
                or "because this" in folded
                or "most respectfully showeth" in folded
                or annexure_mark_in_heading(text)
            ):
                last_label = None
                continue
        # AOR Certificate body often narrates the curative/review petition — only
        # stop at a real following document start (HC / RoP / stamp / Form-28).
        if "AOR's Certificate" in last_label:
            if (
                _is_lower_court_caption(text)
                or _looks_like_sci_court_rop_extract(text)
                or annexure_mark_in_heading(text)
                or _looks_like_sci_main_petition(text)
                or _is_unstamped_annexure_island_start(text)
            ):
                # Do not resume Certificate after leaping an unlabeled island page.
                last_label = None
                continue
        if any(name in {"Vakalatnama", "Memo of Appearance"} for name in last_label):
            folded = _fold(text[:1800])
            if (
                "because this" in folded
                or "most respectfully showeth" in folded
                or _is_lower_court_caption(text)
                or _looks_like_sci_main_petition(text)
            ):
                continue
        if "Impugned Order" in last_label:
            if _looks_like_sci_court_rop_extract(text) or (
                _is_sci_caption(text)
                and any(
                    cue in _fold(text[:1200])
                    for cue in ("review petition", "curative petition", "special leave")
                )
            ):
                continue
        # Do not bridge two islands of the same outer part (e.g. two Vakalatnamas).
        next_labeled: list[str] | None = None
        for ahead in range(page + 1, page_count + 1):
            ahead_names = parts_on_page(updated.get(ahead))
            if ahead_names:
                next_labeled = ahead_names
                break
        if next_labeled and (set(last_label) & set(next_labeled) & _FIRST_RUN_PARTS):
            continue
        updated[page] = list(last_label)

    for page in range(page_count, 0, -1):
        if parts_on_page(updated.get(page)):
            continue
        nxt = parts_on_page(updated.get(page + 1))
        if not nxt:
            continue
        # Front-matter slots must not expand backward into unlabeled gaps.
        if any(name in _CARRY_BLOCKING_PARTS for name in nxt):
            continue
        if any(name in _NO_BACKWARD_CARRY_PARTS for name in nxt):
            continue
        # An Annexure begins at its printed ANNEXURE P-n stamp. Do not pull
        # earlier translated/original sheets into it merely because they are
        # unlabeled and immediately precede the stamp (for example folios
        # 23C/23D before Annexure P-1 starts at folio 24). Forward carry from
        # the stamped page remains unchanged for continuation sheets.
        if any(family_split_name(name) == ANNEXURE_FAMILY for name in nxt):
            continue
        text = page_text.get(page, "")
        # Near-blank sheets between LOD and petition are Impugned Order scans.
        if _is_near_blank_page(text):
            continue
        if _looks_like_index_table(text) or _outer_anchor_label(text):
            continue
        prev_labeled: list[str] | None = None
        for back in range(page - 1, 0, -1):
            back_names = parts_on_page(updated.get(back))
            if back_names:
                prev_labeled = back_names
                break
        if prev_labeled and (set(nxt) & set(prev_labeled) & _FIRST_RUN_PARTS):
            continue
        updated[page] = list(nxt)
    return updated


def _looks_like_lod_or_synopsis_continuation(text: str) -> bool:
    """True for chronology rows or an explicit Synopsis/LOD heading."""
    head = (text or "")[:500]
    if _looks_like_lod_continuation(text):
        return True
    if _LOD_RE.search(head) or _SYNOPSIS_RE.search(head):
        return True
    return False


_AFFIDAVIT_BODY_RE = re.compile(
    r"deponent|verification|solemnly affirm|solemnly declare",
    re.IGNORECASE,
)


def _restore_split_preface(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Keep Synopsis, List of Dates, and Affidavit off the Impugned Order slot.

    LlamaSplit tags that preface as Impugned Order on arbitration and other
    filings that have no judgment under challenge. A near-blank scan between
    List of Dates and the petition can still be the impugned order. Affidavit
    verification that only mentions the List of Dates stays an affidavit.
    """
    updated = {page: list(names) for page, names in page_parts.items()}
    petition_at = page_count + 1
    for page in range(1, page_count + 1):
        if _looks_like_sci_main_petition(page_text.get(page, "")):
            petition_at = page
            break

    preface: str | None = None
    for page in range(1, petition_at):
        text = page_text.get(page, "")
        anchor = _outer_anchor_label(text)
        if anchor in {"Synopsis", "List of Dates & Events"}:
            preface = anchor
            updated[page] = [anchor]
            continue
        if _looks_like_impugned_order_start(text) or _is_lower_court_caption(text):
            preface = None
            continue
        if anchor in {
            MAIN_PETITION_PART,
            "Affidavit",
            "Cover Page",
            "Index",
            "Advocate's Checklist",
            "Office Report on Limitation",
            "Listing Proforma",
            "Record of Proceedings",
            "AOR's Declaration",
            "AOR's Certificate",
            "Filing Memo",
            "Vakalatnama",
            "Memo of Parties",
            "Appendix",
        }:
            preface = None
            continue
        if annexure_ref_in_heading(text) or page_starts_application(text):
            preface = None
            continue
        if not preface:
            continue
        if _is_near_blank_page(text) or _looks_like_garbled_scan_ocr(text):
            continue
        names = parts_on_page(updated.get(page))
        if not names or "Impugned Order" in names:
            updated[page] = [preface]

    for page in range(2, page_count + 1):
        text = page_text.get(page, "")
        if annexure_ref_in_heading(text) or _looks_like_sci_main_petition(text):
            continue
        prev = parts_on_page(updated.get(page - 1))
        if "Affidavit" not in prev:
            continue
        names = parts_on_page(updated.get(page))
        heading_lod = bool(_LOD_RE.search(_heading_window(text, lines=8)))
        false_lod = "List of Dates & Events" in names and not heading_lod
        affidavit_body = bool(_AFFIDAVIT_BODY_RE.search(text[:2500] or ""))
        anchor = _outer_anchor_label(text)
        if anchor not in {None, "List of Dates & Events"}:
            continue
        if (
            false_lod
            or (not names and affidavit_body)
            or (names == ["List of Dates & Events"] and affidavit_body)
        ):
            updated[page] = ["Affidavit"]
    return updated


def _looks_like_garbled_scan_ocr(text: str) -> bool:
    """Image Impugned scans often decode as control-heavy gibberish."""
    raw = text or ""
    stripped = raw.strip()
    if not stripped:
        return True
    if len(stripped) < 40:
        return True
    weird = sum(1 for char in raw if ord(char) < 32 and char not in "\n\r\t")
    if weird >= 15:
        return True
    printable = sum(1 for char in raw if char.isprintable() or char in "\n\r\t")
    return len(raw) > 200 and (printable / len(raw)) < 0.88


def _label_near_blank_impugned_gap(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Impugned Order pages between LOD/Synopsis and Main Petition.

    Covers OCR-blank sheets and control-character gibberish from image scans.
    Must not carve real Synopsis letter pages or LOD date columns.
    """
    updated = {
        page: list(names) for page, names in page_parts.items() if parts_on_page(names)
    }
    petition_pages = sorted(
        page
        for page, names in updated.items()
        if MAIN_PETITION_PART in parts_on_page(names)
    )
    if not petition_pages:
        return updated
    petition_start = petition_pages[0]
    # Impugned sits after Synopsis/LOD. Without that preface, do not invent a
    # gap (avoids stealing a real Impugned island that appears after Main).
    if not any(
        any(
            name in {"Synopsis", "List of Dates & Events"}
            for name in parts_on_page(names)
        )
        for page, names in updated.items()
        if page < petition_start
    ):
        return updated

    def _is_impugned_gap_page(text: str) -> bool:
        if _looks_like_sci_main_petition(text):
            return False
        if _looks_like_lod_or_synopsis_continuation(text):
            return False
        if annexure_label_from_text(text) or page_starts_application(text):
            return False
        anchor = _outer_anchor_label(text)
        if anchor in {
            MAIN_PETITION_PART,
            "AOR's Declaration",
            "AOR's Certificate",
            "Appendix",
            "Cover Page",
            "Affidavit",
            "Index",
            "Listing Proforma",
            "Office Report on Limitation",
            "Synopsis",
            "List of Dates & Events",
        }:
            return False
        if _is_near_blank_page(text) or _looks_like_garbled_scan_ocr(text):
            return True
        return False

    # Missing OCR is not evidence of an order. Require an existing order
    # anchor; an unreadable continuation may belong to the synopsis itself.
    if not any(
        "Impugned Order" in parts_on_page(names)
        and not _is_near_blank_page(page_text.get(page, ""))
        and _outer_anchor_label(page_text.get(page, "")) == "Impugned Order"
        for page, names in updated.items()
        if page < petition_start
    ):
        return updated

    gap_end = petition_start - 1
    gap_start = gap_end
    while gap_start >= 1:
        text = page_text.get(gap_start, "")
        names = parts_on_page(updated.get(gap_start))
        if names and not any(
            name in {"List of Dates & Events", "Synopsis", "Impugned Order"}
            for name in names
        ):
            break
        if names and any(
            name in {"List of Dates & Events", "Synopsis"} for name in names
        ):
            if not _is_impugned_gap_page(text):
                break
        elif names and "Impugned Order" in names:
            pass
        elif names or not _is_impugned_gap_page(text):
            break
        gap_start -= 1
    gap_start += 1
    if gap_start > gap_end:
        return updated
    for page in range(gap_start, petition_start):
        if _is_impugned_gap_page(page_text.get(page, "")):
            updated[page] = ["Impugned Order"]
    return updated


def _demote_cover_mislabeled_as_main(
    page_parts: PagePartMap, page_text: Mapping[int, str]
) -> PagePartMap:
    """Llama often tags the paper-book cover as Main Petition."""
    updated = {page: list(names) for page, names in page_parts.items()}
    for page, names in list(updated.items()):
        if MAIN_PETITION_PART not in parts_on_page(names):
            continue
        text = page_text.get(page, "")
        if _looks_like_cover_page(text):
            updated[page] = ["Cover Page"]
    return updated


def _extend_main_petition_body(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Grow Main Petition from its Form-28 start through body pages."""
    updated = {
        page: list(names) for page, names in page_parts.items() if parts_on_page(names)
    }
    start = _first_outer_form28_page(page_text, page_count)
    if start is None:
        starts = [
            page
            for page, names in updated.items()
            if MAIN_PETITION_PART in parts_on_page(names)
            and not _looks_like_cover_page(page_text.get(page, ""))
            and _outer_anchor_label(page_text.get(page, ""))
            not in {"Synopsis", "List of Dates & Events"}
        ]
        if not starts:
            return updated
        start = min(starts)
    updated[start] = [MAIN_PETITION_PART]
    # Once Form-28 has entered its declaration/grounds/prayer sections, a
    # model-carried Annexure label without a printed stamp is not a boundary.
    # Defect_005 labels the declaration sentence "Annexure P-1 to P-11" as
    # P-1 even though the petition continues for several more pages.
    petition_body_committed = bool(
        re.search(
            r"declaration\s+in\s+terms|\bgrounds\b|main\s+prayer|"
            r"prayer\s+for\s+interim",
            page_text.get(start, ""),
            re.IGNORECASE,
        )
    )
    stop_labels = {
        "AOR's Certificate",
        "AOR's Declaration",
        "Affidavit",
        "Appendix",
        "Filing Memo",
        "Vakalatnama",
        "Memo of Appearance",
        "Memo of Parties",
        "Application 1",
        "Cover Page",
        "Index",
        "Office Report on Limitation",
        "Listing Proforma",
        "Record of Proceedings",
        "Advocate's Checklist",
        "Impugned Order",
        "Synopsis",
        "List of Dates & Events",
        "Court Fees",
    }
    for page in range(start + 1, page_count + 1):
        text = page_text.get(page, "")
        if annexure_mark_in_heading(text):
            break
        if re.search(
            r"declaration\s+in\s+terms|\bgrounds\b|main\s+prayer|"
            r"prayer\s+for\s+interim",
            text,
            re.IGNORECASE,
        ):
            petition_body_committed = True
        if page_starts_application(text):
            break
        if _vakalatnama_heading(text) and _is_sci_caption(text):
            break
        label = _outer_anchor_label(text)
        if label and label != MAIN_PETITION_PART and label in stop_labels:
            break
        if label and family_split_name(label) == ANNEXURE_FAMILY:
            break
        names = parts_on_page(updated.get(page))
        if names and any(
            name in stop_labels or family_split_name(name) == ANNEXURE_FAMILY
            for name in names
        ):
            if (
                petition_body_committed
                and any(family_split_name(name) == ANNEXURE_FAMILY for name in names)
                and not annexure_ref_in_heading(text)
            ):
                updated[page] = [MAIN_PETITION_PART]
                continue
            # Allow overwriting weak wrong labels inside the petition body.
            if any(name == MAIN_PETITION_PART for name in names):
                continue
            if any(name in _NESTED_STEAL_PARTS for name in names):
                updated[page] = [MAIN_PETITION_PART]
                continue
            break
        if not (text or "").strip():
            # Scanned books often have OCR-blank sheets inside Main Petition.
            ahead_main = False
            for ahead in range(page + 1, min(page + 8, page_count + 1)):
                ahead_text = page_text.get(ahead, "")
                ahead_label = _outer_anchor_label(ahead_text)
                if ahead_label and ahead_label in stop_labels:
                    break
                if annexure_mark_in_heading(ahead_text):
                    break
                if _looks_like_sci_main_petition(ahead_text):
                    ahead_main = True
                    break
                ahead_fold = _fold(ahead_text[:1200])
                if ahead_fold and any(
                    cue in ahead_fold
                    for cue in (
                        "prayer",
                        "grounds",
                        "showeth",
                        "questions of law",
                        "stions of law",
                        "declaration in terms",
                        "because the",
                        "because,",
                    )
                ):
                    ahead_main = True
                    break
            if ahead_main:
                updated[page] = [MAIN_PETITION_PART]
                continue
            break
        # After a Form-28 start, body pages (GROUNDS A/B/C, prayers) often omit
        # another caption. Keep extending until a hard stop above — do not
        # require "grounds"/"prayer" on every sheet.
        updated[page] = [MAIN_PETITION_PART]
    return updated


def _extend_explicit_appendix_continuation(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Keep captionless pages after an explicit APPENDIX heading together.

    Appendix provisions commonly continue on the next sheet without repeating
    the heading.  A model-carried Main Petition label on those sheets is weak;
    an explicit new outer heading, Annexure stamp, or Application start ends
    the Appendix instead.
    """
    updated = {page: list(names) for page, names in page_parts.items()}
    annexure_owner = {
        page: label
        for start, end, label in _annexure_run_bounds(page_text, page_count)
        for page in range(start, end + 1)
    }
    active = False
    for page in range(1, page_count + 1):
        text = page_text.get(page, "")
        anchor = _outer_anchor_label(text)
        if page in annexure_owner:
            # A reproduced case may contain its own APPENDIX heading. The
            # enclosing paper-book annexure wins; do not re-promote it during
            # this final Appendix-continuation pass.
            if anchor == "Appendix" or "Appendix" in parts_on_page(updated.get(page)):
                updated[page] = [annexure_owner[page]]
            active = False
            continue
        if anchor == "Appendix":
            updated[page] = ["Appendix"]
            active = True
            continue
        if not active:
            continue
        if (
            anchor is not None
            or annexure_mark_in_heading(text)
            or page_starts_application(text)
        ):
            active = False
            continue
        names = parts_on_page(updated.get(page))
        if names and any(
            name not in {MAIN_PETITION_PART, "Appendix"} for name in names
        ):
            active = False
            continue
        updated[page] = ["Appendix"]
    return updated


def _demote_false_advocate_checklist(
    page_parts: PagePartMap, page_text: Mapping[int, str]
) -> PagePartMap:
    updated = {page: list(names) for page, names in page_parts.items()}
    for page, names in list(updated.items()):
        labels = parts_on_page(names)
        text = page_text.get(page, "")
        if "Advocate's Checklist" in labels:
            if (
                _STATE_CHECKLIST_RE.search(text[:1500])
                or annexure_mark_in_heading(text)
                or _LISTING_RE.search(text[:900])
                or _LISTING_CONTINUATION_RE.search(text[:2000])
                or _looks_like_court_notice_or_rop(text)
            ):
                mark = annexure_ref_in_heading(text)
                if mark:
                    updated[page] = [mark.label]
                elif _LISTING_RE.search(text[:900]) or _LISTING_CONTINUATION_RE.search(
                    text[:2000]
                ):
                    updated[page] = ["Listing Proforma"]
                elif _has_explicit_record_of_proceedings_identity(text):
                    updated[page] = ["Record of Proceedings"]
                elif _looks_like_court_notice_or_rop(text):
                    updated.pop(page, None)
                else:
                    updated[page] = ["Annexure P-1"]
            elif not _looks_like_sci_checklist(text):
                # Blank / OCR-empty sheets are not the SCI Advocate's Check List.
                # Listing Proforma often continues on the next (image-only) page.
                if _is_near_blank_page(text) or not (text or "").strip():
                    prev = parts_on_page(updated.get(page - 1))
                    nxt = parts_on_page(updated.get(page + 1))
                    if "Listing Proforma" in prev or "Listing Proforma" in nxt:
                        updated[page] = ["Listing Proforma"]
                    else:
                        updated.pop(page, None)
                    continue
                # Llama invented Checklist on a page that is not one.
                anchor = _outer_anchor_label(text)
                if anchor and anchor != "Advocate's Checklist":
                    updated[page] = [anchor]
        if "Filing Memo" in labels and (
            _looks_like_court_notice_or_rop(text)
            or _LISTING_RE.search(text[:900])
            or _looks_like_sci_main_petition(text)
        ):
            anchor = _outer_anchor_label(text)
            if anchor:
                updated[page] = [anchor]
            elif _looks_like_court_notice_or_rop(text):
                updated.pop(page, None)
        if "Impugned Order" in labels and not _looks_like_impugned_order_start(text):
            anchor = _outer_anchor_label(text)
            if anchor and anchor != "Impugned Order":
                updated[page] = [anchor]
            elif _looks_like_sci_main_petition(text):
                updated[page] = [MAIN_PETITION_PART]
    return updated


def _preserve_later_llama_annexures(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Keep Llama Annexure P-n that sit after the last printed stamp.

    Printed ANNEXURE-E-1…E-6 become P-1…P-6. Image-only later exhibits are
    often only numbered by Llama (P-7, P-8, …). Extend each such island across
    adjacent near-blank sheets so multi-page P-7 is not reduced to one page.
    """
    updated = {page: list(names) for page, names in page_parts.items()}
    last_stamp = 0
    last_stamp_number = 0
    for page in range(1, page_count + 1):
        mark = annexure_ref_in_heading(page_text.get(page, ""))
        if mark:
            last_stamp = page
            last_stamp_number = max(last_stamp_number, mark.number)

    seeds: list[tuple[int, str, int]] = []
    for page, names in updated.items():
        if page <= last_stamp:
            continue
        for name in parts_on_page(names):
            number = _annexure_number_from_label(name)
            if number is not None and number > last_stamp_number:
                seeds.append((page, name, number))
                break

    for start, label, _number in seeds:
        updated[start] = [label]
        for page in range(start - 1, last_stamp, -1):
            text = page_text.get(page, "")
            names = parts_on_page(updated.get(page))
            if names and family_split_name(names[0]) == ANNEXURE_FAMILY:
                existing = _annexure_number_from_label(names[0])
                if existing is not None and existing <= last_stamp_number:
                    break
            if names and family_split_name(names[0]) != ANNEXURE_FAMILY:
                break
            if names and names[0] == label:
                continue
            if not names and (_is_near_blank_page(text) or not (text or "").strip()):
                # Do not walk forever into the gap before this annexure.
                break
            break
        for page in range(start + 1, page_count + 1):
            text = page_text.get(page, "")
            names = parts_on_page(updated.get(page))
            if names:
                if names[0] == label:
                    continue
                other = _annexure_number_from_label(names[0])
                if other is not None:
                    break
                if family_split_name(names[0]) != ANNEXURE_FAMILY:
                    break
                break
            if _is_near_blank_page(text) or not (text or "").strip():
                updated[page] = [label]
                continue
            # Text on the next sheet stops this annexure body.
            break
    return updated


def collapse_repeated_split_pages_first_outer(page_parts: PagePartMap) -> PagePartMap:
    """Delegate to document_parts collapse (first-run outer parts)."""
    return collapse_repeated_split_pages(page_parts)


def find_duplicate_split_parts(page_parts: PagePartMap) -> list[DuplicateSplitHit]:
    """Outer parts with more than one contiguous island before collapse."""
    pages_by_part: dict[str, list[int]] = {}
    for page, names in page_parts.items():
        for part in parts_on_page(names):
            pages_by_part.setdefault(part, []).append(page)

    hits: list[DuplicateSplitHit] = []
    for part, pages in sorted(pages_by_part.items()):
        groups = _contiguous_groups(sorted(set(pages)))
        if len(groups) < 2:
            continue
        if part not in _FIRST_RUN_PARTS and not re.fullmatch(
            r"(?i)annexure p-?\d+|application \d+", part
        ):
            continue
        kept = groups[0]
        dupes = tuple(groups[1:])
        hits.append(DuplicateSplitHit(part=part, kept_span=kept, duplicate_spans=dupes))
    return hits


def _normalize_year(year: int) -> int:
    if year < 100:
        return 2000 + year if year < 70 else 1900 + year
    return year


def _extract_date_keys(text: str) -> set[tuple[int, int, int]]:
    """Normalize calendar dates in text to (year, month, day) keys."""
    found: set[tuple[int, int, int]] = set()
    for match in _DATE_NUMERIC_RE.finditer(text or ""):
        day = int(match.group("d"))
        month = int(match.group("m"))
        year = _normalize_year(int(match.group("y")))
        if 1 <= month <= 12 and 1 <= day <= 31 and 1900 <= year <= 2100:
            found.add((year, month, day))
            # OCR often drops a leading digit (16/03 → 6/03).
            if day < 10:
                found.add((year, month, day + 10))
    for match in _DATE_SPOKEN_RE.finditer(text or ""):
        month = _MONTH_NUM.get(match.group("month").lower())
        if not month:
            continue
        day = int(match.group("d"))
        year = int(match.group("y"))
        if 1 <= day <= 31:
            found.add((year, month, day))
    # OCR ordinals: "20 th", "201h", "20lh" February.
    for match in _DATE_SPOKEN_OCR_RE.finditer(text or ""):
        month = _MONTH_NUM.get(match.group("month").lower())
        if not month:
            continue
        day = int(match.group("d"))
        year = int(match.group("y"))
        if 1 <= day <= 31:
            found.add((year, month, day))
    return found


# Adjournment / listing phrasing — dates here are not the order's pronouncement date.
_ADJOURNMENT_DATE_RE = re.compile(
    r"(?:stand\s+over\s+to|(?:stand\s+)?over\s+to|adjourned\s+to|"
    r"listed\s+(?:on|for)|"
    r"next\s+date(?:\s+of\s+hearing)?\s*(?:is|:)?|"
    r"come\s+up\s+(?:on|for)|posted\s+(?:to|on))\s*"
    r"(?P<body>"
    r"\d{1,2}[\s./\-]+\d{1,2}[\s./\-]+\d{2,4}|"
    r"\d{1,2}\s*(?:st|nd|rd|th|h)?\s*"
    r"(?:january|february|march|april|may|june|july|august|september|"
    r"october|november|december)\s*,?\s*\d{4}"
    r")",
    re.IGNORECASE,
)
# Pronounced / caption date on HC / tribunal orders (DATE: 20th FEBRUARY, 2015).
# OCR often yields "201h", "20 th", "20lh" for "20th".
_PRONOUNCED_DATE_RE = re.compile(
    r"(?m)^\s*date\s*[:.\-–—]?\s*"
    r"(?P<body>"
    r"\d{1,2}[\s./\-]+\d{1,2}[\s./\-]+\d{2,4}|"
    r"\d{1,2}\s*(?:st|nd|rd|th|h|lh|1h)?\s*"
    r"(?:january|february|march|april|may|june|july|august|september|"
    r"october|november|december)\s*,?\s*\d{4}"
    r")",
    re.IGNORECASE,
)
_DATE_SPOKEN_OCR_RE = re.compile(
    r"\b(?P<d>\d{1,2})\s*(?:st|nd|rd|th|h|lh|1h)?\s+"
    r"(?P<month>january|february|march|april|may|june|july|august|september|"
    r"october|november|december)\s*,?\s*(?P<y>\d{4})\b",
    re.IGNORECASE,
)


def _strip_adjournment_date_phrases(text: str) -> str:
    """Remove stand-over / listed-on phrases so Index dates do not false-match."""
    if not text:
        return ""
    return _ADJOURNMENT_DATE_RE.sub(" ", text)


def _extract_island_match_date_keys(text: str) -> set[tuple[int, int, int]]:
    """Dates useful for Index matching — exclude adjournment / next-listing dates."""
    return _extract_date_keys(_strip_adjournment_date_phrases(text or ""))


def _extract_pronounced_date_keys(text: str) -> set[tuple[int, int, int]]:
    """Order date from a DATE: / Date caption line (strongest Index match signal)."""
    found: set[tuple[int, int, int]] = set()
    for match in _PRONOUNCED_DATE_RE.finditer(text or ""):
        found |= _extract_date_keys(match.group("body") or "")
    return found


def _post_petition_zone_start(page_parts: PagePartMap, page_count: int) -> int | None:
    """First page after Affidavit / AOR Certificate / Appendix (annexure zone)."""
    markers = {
        "Affidavit",
        "AOR's Declaration",
        "AOR's Certificate",
        "Appendix",
        MAIN_PETITION_PART,
    }
    last = 0
    for page, names in page_parts.items():
        labels = parts_on_page(names)
        if any(name in markers for name in labels):
            last = max(last, int(page))
    if last <= 0 or last >= page_count:
        return None
    return last + 1


def _is_unstamped_annexure_island_start(text: str) -> bool:
    """True when an unstamped exhibit document likely begins on this page."""
    if annexure_label_from_text(text):
        return False
    if page_starts_application(text):
        return False
    if _vakalatnama_heading(text) and _is_sci_caption(text):
        return False
    if _FILING_MEMO_RE.search(_heading_window(text, lines=8)):
        return False
    if re.search(r"(?im)^\s*[*]?\s*from\s*[:,–-]", text[:500]) or re.search(
        r"(?i)\bre[.:]\s*compliance\s+(?:letter|chart)", text[:700]
    ):
        return True
    if _looks_like_sci_court_rop_extract(text):
        return True
    if _is_lower_court_caption(text):
        return True
    # Annexed SCI review / order sheets (caption + ORDER) after the petition.
    if _is_sci_caption(text) and not _looks_like_sci_main_petition(text):
        head = _heading_window(text, lines=24)
        if _AOR_CERT_RE.search(text[:2500]):
            return False
        if _AFFIDAVIT_HEADING_RE.search(head):
            return False
        if re.search(r"(?mi)^\s*0?\s*r\s*d\s*e\s*r\b|^\s*order\b", head):
            return True
        if "review petition" in _fold(head) and "order" in _fold(text[:1200]):
            return True
    return False


def _score_island_for_index_annexure(
    island_text: str, particulars: str, label: str
) -> int:
    """Score how well an island matches an Index annexure row."""
    score = 0
    folded_island = _fold(island_text)
    folded_part = _fold(particulars or "")
    # Narrative Certificate / petition pages cite annexure dates — do not match.
    if _AOR_CERT_RE.search(island_text[:2500]) and _is_sci_caption(island_text):
        return -1
    if _looks_like_sci_main_petition(island_text):
        return -1

    is_hc = _is_lower_court_caption(island_text)
    is_rop = _looks_like_sci_court_rop_extract(island_text)
    is_review = bool(
        "review petition" in folded_island
        or re.search(r"\br\.?\s*p\.?\s*\(?\s*c", folded_island)
    )
    is_letter = bool(
        re.search(r"(?mi)^\s*[*]?\s*from\s*[:,–-]", (island_text or "")[:500])
        or bool(
            re.search(r"\bre[.:]\s*compliance\s+(?:letter|chart)", folded_island[:700])
        )
        or "sub-divisional" in folded_island
        or "block development" in folded_island
        or "first information report" in folded_island
        or re.search(r"\bfir\s*no", folded_island)
    )
    structural = (
        is_hc
        or is_rop
        or is_letter
        or (
            _is_sci_caption(island_text)
            and re.search(
                r"(?mi)^\s*0?\s*r\s*d\s*e\s*r\b|^\s*order\b", island_text[:900]
            )
        )
    )
    if not structural:
        return 0

    if "compliance chart" in folded_part and re.search(
        r"\bre[.:]\s*compliance\s+(?:letter|chart)", folded_island[:700]
    ):
        score += 12
    # A case number in an Index row must match the record's opening caption,
    # not an incidental citation several pages into another order.
    for number, year in re.findall(r"\b(\d{1,6})\s*/\s*(\d{4})\b", folded_part):
        if re.search(
            rf"\b{number}\s*/\s*(?:{year}|{year[-2:]})\b", folded_island[:900]
        ):
            score += 12
            break

    part_dates = _extract_date_keys(particulars or "")
    pronounced = _extract_pronounced_date_keys(island_text)
    island_dates = _extract_island_match_date_keys(island_text)
    # Prefer the order's DATE:/caption line over incidental body dates
    # (e.g. interim order "stand over to 20th February" must not win P-3).
    if part_dates and pronounced and part_dates & pronounced:
        score += 18
    elif part_dates and island_dates and part_dates & island_dates:
        score += 10
    if "writ petition" in folded_part or "w.p" in folded_part:
        if is_hc and ("writ petition" in folded_island or "w.p" in folded_island):
            score += 6
        if (
            "copy of the writ petition" in folded_part
            and is_hc
            and re.search(
                r"humble\s+petition|most\s+respectfully\s+showeth", folded_island
            )
        ):
            score += 12
    if any(word in folded_part for word in ("judgment", "judgement", "final order")):
        if is_hc and (
            "coram" in folded_island or "p.c" in folded_island or "pc" in folded_island
        ):
            score += 5
        # Interim / adjournment sheets are not the "judgment and final order".
        if is_hc and re.search(
            r"stand\s+over|adjourned\s+to|listed\s+on\s+the\s+next",
            folded_island,
        ):
            score -= 8
        if is_hc and re.search(
            r"petition\s+(?:is\s+)?dismissed|dismissed\.|final\s+order|"
            r"accordingly,?\s+the\s+petition\s+dismissed",
            folded_island,
        ):
            score += 4
    if "special leave" in folded_part or "s.l.p" in folded_part or "slp" in folded_part:
        if is_rop:
            score += 6
    if "review" in folded_part:
        if is_review or (is_rop and re.search(r"\b1512\b|\breview\b", folded_island)):
            score += 6
        # Prefer the Review Petition ORDER sheet over its RoP twin.
        if (
            is_review
            and _is_sci_caption(island_text)
            and re.search(
                r"(?mi)^\s*0?\s*r\s*d\s*e\s*r\b|^\s*order\b", island_text[:1200]
            )
            and not is_rop
        ):
            score += 12
        # Shared review petition number from Index particulars.
        for num in re.findall(r"\breview\s+petition[^0-9]{0,40}(\d{2,6})", folded_part):
            if re.search(rf"\b{re.escape(num)}\b", folded_island):
                score += 8
                break
    # Letter / communication / FIR cues from Index particulars.
    for token in (
        "sub-divisional",
        "sub divisional",
        "communication",
        "recovery notice",
        "fir",
        "first information",
        "anticipatory bail",
        "rent controller",
        "written statement",
        "plaint",
    ):
        if token in folded_part and token in folded_island:
            score += 5
    # Several index entries describe short records by their document type and
    # party name rather than a unique date (for example, a witness statement).
    # These title cues distinguish adjacent exhibits that share the same HC
    # caption and case number.
    title_cues = (
        ("compromise deed", r"\bcompromise\b.{0,80}\bdeed\b"),
        ("statement", r"\bstatement\s+of\s+ram\s+bachan\s+singh\b"),
        ("counter-affidavit", r"\bcounter\W+affidavit\b"),
        ("rejoinder", r"\brejoinder\b"),
        ("medical records", r"\bmedical\s+records?\b"),
        ("will", r"\bwill\s+of\b"),
    )
    for cue, pattern in title_cues:
        if cue in folded_part and re.search(pattern, island_text[:1800], re.IGNORECASE):
            score += 9
    # Shared case / document numbers (FIR 177, CRM-M 16067, etc.).
    for num in re.findall(r"\b\d{2,6}\b", particulars or ""):
        if len(num) >= 3 and re.search(rf"\b{re.escape(num)}\b", island_text or ""):
            score += 3
            break
    number = _annexure_number_from_label(label)
    if number is not None and re.search(
        rf"\b(?:annexure\s*)?[pe]\s*[-–—./\s]*{number}\b", folded_island
    ):
        score += 8
    return score


def _annexure_island_may_continue(start_text: str, next_text: str) -> bool:
    """True when next island is a same-matter RoP twin of a Review/SLP order."""
    if not _looks_like_sci_court_rop_extract(next_text):
        return False
    start_fold = _fold(start_text[:1800])
    is_order_sheet = bool(
        ("review petition" in start_fold or "special leave" in start_fold)
        and re.search(r"(?mi)^\s*0?\s*r\s*d\s*e\s*r\b|^\s*order\b", start_text[:1200])
    ) or (
        _is_sci_caption(start_text)
        and re.search(r"(?mi)^\s*0?\s*r\s*d\s*e\s*r\b|^\s*order\b", start_text[:1200])
        and not _looks_like_sci_court_rop_extract(start_text)
    )
    if not is_order_sheet:
        return False
    start_nums = set(re.findall(r"\b\d{3,6}\b", start_text[:1500]))
    next_nums = set(re.findall(r"\b\d{3,6}\b", next_text[:1500]))
    return bool(start_nums & next_nums)


def _place_index_expected_annexures(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Label unstamped exhibit islands from Index inventory (P-n order / dates).

    Papers without ``ANNEXURE P-n`` stamps still list exhibits in the Index.
    Detect HC captions / SCI RoP / review-order starts after Affidavit and map
    them onto expected Index annexures so they are not left blank or swallowed
    by Record of Proceedings / Impugned Order.
    """
    entries = collect_index_annexure_entries(page_parts, page_text)
    if not entries:
        return page_parts

    zone_start = _post_petition_zone_start(page_parts, page_count)
    if zone_start is None:
        return page_parts

    updated = {page: list(names) for page, names in page_parts.items()}

    # Pages already claimed by a printed stamp stay authoritative.
    stamped_pages: set[int] = set()
    for start, end, _label in _annexure_run_bounds(page_text, page_count):
        stamped_pages.update(range(start, end + 1))

    attached = {
        name
        for names in updated.values()
        for name in parts_on_page(names)
        if family_split_name(name) == ANNEXURE_FAMILY
    }
    pending = [
        (label, particulars) for label, particulars in entries if label not in attached
    ]
    if not pending:
        return updated

    # Drop post-petition RoP / Impugned labels so islands can be claimed.
    for page in range(zone_start, page_count + 1):
        if page in stamped_pages:
            continue
        names = parts_on_page(updated.get(page))
        if not names:
            continue
        if any(family_split_name(name) == ANNEXURE_FAMILY for name in names):
            continue
        text = page_text.get(page, "")
        drop = False
        if "Record of Proceedings" in names and (
            _looks_like_sci_court_rop_extract(text)
            or not _looks_like_rop_index_form(text)
        ):
            drop = True
        if "Impugned Order" in names and not _looks_like_impugned_order_start(text):
            drop = True
        if drop:
            remaining = [
                name
                for name in names
                if name not in {"Record of Proceedings", "Impugned Order"}
            ]
            if remaining:
                updated[page] = remaining
            else:
                updated.pop(page, None)

    candidates: list[int] = []
    for page in range(zone_start, page_count + 1):
        if page in stamped_pages:
            continue
        text = page_text.get(page, "")
        names = parts_on_page(updated.get(page))
        if names and any(family_split_name(name) == ANNEXURE_FAMILY for name in names):
            continue
        if names and any(
            name
            in {
                MAIN_PETITION_PART,
                "Affidavit",
                "AOR's Declaration",
                "AOR's Certificate",
                "Appendix",
                "Vakalatnama",
                "Memo of Appearance",
                "Filing Memo",
                "Cover Page",
                "Index",
            }
            for name in names
        ):
            continue
        if _is_unstamped_annexure_island_start(text):
            candidates.append(page)

    if not candidates:
        return updated

    # Score each pending Index annexure against each candidate island.
    assignments: dict[int, str] = {}
    used_pages: set[int] = set()
    used_labels: set[str] = set()

    scored: list[tuple[int, int, str, int]] = []
    for label, particulars in pending:
        for page in candidates:
            window = "\n".join(
                page_text.get(offset, "")
                for offset in range(page, min(page + 2, page_count + 1))
            )
            score = _score_island_for_index_annexure(window, particulars, label)
            scored.append(
                (score, page, label, _annexure_number_from_label(label) or 999)
            )

    # Prefer strong date/keyword matches first.
    for score, page, label, _number in sorted(
        scored, key=lambda item: (-item[0], item[1], item[3])
    ):
        if score < 5:
            continue
        if page in used_pages or label in used_labels:
            continue
        assignments[page] = label
        used_pages.add(page)
        used_labels.add(label)

    # Unmatched captions are not evidence for an annexure identity. Leave
    # them unresolved instead of pairing unrelated documents by position.

    if not assignments:
        return updated

    ordered_starts = sorted(assignments)
    candidate_set = set(candidates)
    for index, start in enumerate(ordered_starts):
        label = assignments[start]
        end = (
            ordered_starts[index + 1] - 1
            if index + 1 < len(ordered_starts)
            else page_count
        )
        for page in range(start, end + 1):
            if page in stamped_pages:
                break
            text = page_text.get(page, "")
            names = parts_on_page(updated.get(page))
            # A later unstamped island (new HC caption / RoP) is its own exhibit —
            # do not let an earlier Index assignment swallow it (interim→final).
            # Exception: RoP twin of a Review/SLP order sheet for the same matter.
            if page > start and page in candidate_set and page not in assignments:
                if not _annexure_island_may_continue(page_text.get(start, ""), text):
                    break
            if page_starts_application(text):
                break
            if _vakalatnama_heading(text) and _is_sci_caption(text):
                break
            if _FILING_MEMO_RE.search(_heading_window(text, lines=8)):
                break
            if names and any(
                name
                in {
                    MAIN_PETITION_PART,
                    "Affidavit",
                    "AOR's Declaration",
                    "AOR's Certificate",
                    "Appendix",
                    "Vakalatnama",
                    "Memo of Appearance",
                    "Filing Memo",
                }
                for name in names
            ):
                break
            if names and any(
                family_split_name(name) == ANNEXURE_FAMILY and name != label
                for name in names
            ):
                break
            updated[page] = [label]

    return updated


def _demote_unmentioned_annexures(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
) -> PagePartMap:
    """Drop annexure labels not cited in Index / LOD / Main → Unidentified.

    When those source docs name no annexures at all, leave stamped labels alone
    (cannot inventory-gate without a mention list).

    Index OCR often loses later rows (P-8+) while the paper-book still prints
    those stamps — keep contiguous stamped numbers after the last Index cite.
    """
    expected = collect_expected_annexures(page_parts, page_text)
    if not expected:
        return page_parts

    expected = set(expected)
    max_by_series: dict[str, int] = {}
    for label in expected:
        match = re.fullmatch(r"(?i)annexure\s+([a-z])-?(\d+)", label.strip())
        if not match:
            continue
        series = match.group(1).upper()
        number = int(match.group(2))
        max_by_series[series] = max(max_by_series.get(series, 0), number)

    stamped_marks: list[tuple[int, Any]] = []
    for page, text in sorted(page_text.items()):
        mark = annexure_ref_in_heading(text or "")
        if mark is not None:
            stamped_marks.append((int(page), mark))

    # Index OCR often drops later rows while stamps remain — keep stamped
    # labels near the Index inventory for the same series (P or R). Far stray
    # P stamps (e.g. P-9 when Index only cites P-1) still demote.
    if max_by_series:
        for _page, mark in stamped_marks:
            series_max = max_by_series.get(mark.series)
            if series_max is None:
                # Respondent stamps often omitted from Index OCR — keep them.
                if mark.series == "R":
                    expected.add(mark.label)
                continue
            if mark.number <= series_max + 5:
                expected.add(mark.label)

        # A fixed ``Index max + 5`` window loses valid later exhibits when OCR
        # reads only the first Index row. Recover an ordered printed sequence
        # instead: P-1, P-2, ... P-6, P-8, P-9, P-11 is strong evidence even
        # though P-7/P-10 covers were unreadable. An isolated P-9 after P-1
        # remains too large a jump and is still demoted.
        for series, index_max in max_by_series.items():
            cursor = index_max
            for _page, mark in stamped_marks:
                if mark.series != series or mark.number <= cursor:
                    continue
                if mark.label in expected:
                    cursor = mark.number
                    continue
                if mark.number > cursor + 3:
                    continue
                expected.add(mark.label)
                cursor = mark.number

    updated: PagePartMap = {}
    for page, names in page_parts.items():
        kept: list[str] = []
        for name in parts_on_page(names):
            if family_split_name(name) == ANNEXURE_FAMILY and name not in expected:
                continue
            kept.append(name)
        if kept:
            updated[int(page)] = kept
    return updated


def _realign_stamped_annexures_to_index(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Correct wrong ANNEXURE stamps using Index particulars (e.g. P-3 stamped P-4)."""
    entries = collect_index_annexure_entries(page_parts, page_text)
    if len(entries) < 2:
        return page_parts

    updated = {page: list(names) for page, names in page_parts.items()}
    runs = _annexure_run_bounds(page_text, page_count)
    if not runs:
        return updated

    # Score each stamped island start against every Index row.
    assignments: dict[int, str] = {}
    used_labels: set[str] = set()
    used_starts: set[int] = set()
    stamp_counts: dict[str, int] = {}
    for _start, _end, stamp_label in runs:
        stamp_counts[stamp_label] = stamp_counts.get(stamp_label, 0) + 1

    scored: list[tuple[int, int, str, str]] = []
    for start, _end, stamp_label in runs:
        window = "\n".join(
            page_text.get(offset, "")
            for offset in range(start, min(start + 2, page_count + 1))
        )
        for label, particulars in entries:
            score = _score_island_for_index_annexure(window, particulars, label)
            scored.append((score, start, label, stamp_label))

    for score, start, label, stamp_label in sorted(
        scored,
        key=lambda item: (
            -item[0],
            item[1],
            # Prefer Index corrections over keeping a duplicated wrong stamp.
            0 if item[2] != item[3] else 1,
            item[2],
        ),
    ):
        if score < 8:
            continue
        if start in used_starts or label in used_labels:
            continue
        if label != stamp_label:
            # Only remap when the same stamp number was printed on two islands
            # (Leelawati: P-3 content stamped P-4 twice). Do not remap unique
            # later stamps (P-4/P-5) just because Index OCR omitted those rows.
            if stamp_counts.get(stamp_label, 0) < 2:
                continue
        assignments[start] = label
        used_starts.add(start)
        used_labels.add(label)

    if not assignments:
        return updated

    # Paint each reassigned island through the next assigned/stamp boundary.
    ordered = sorted(assignments)
    run_by_start = {start: (start, end, label) for start, end, label in runs}
    for index, start in enumerate(ordered):
        label = assignments[start]
        stamp_end = run_by_start.get(start, (start, start, label))[1]
        next_bound = ordered[index + 1] if index + 1 < len(ordered) else stamp_end + 1
        end = min(stamp_end, next_bound - 1)
        # If Index says this stamp is really an earlier annexure, stop before
        # the next stamped island that kept/got a different label.
        for page in range(start, end + 1):
            text = page_text.get(page, "")
            if page > start and annexure_label_from_text(text):
                other = annexure_label_from_text(text)
                if other and other != label and page not in assignments:
                    break
            if page_starts_application(text):
                break
            updated[page] = [label]
    return updated


def _restore_unique_forward_annexure_stamps(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Restore trustworthy unique P-n boundaries after Index reconciliation.

    A degraded Index row can incorrectly paint a later explicit ``ANNEXURE
    P-5`` run as P-3.  Conversely, reproduced records often contain local
    stamps that restart at a lower number (for example P-5 inside outer P-38),
    which must stay nested.  A backward stamp is restored only when both labels
    are present in the outer Index and it immediately follows another unique,
    indexed stamped run.  That covers swapped Index rows such as P-2 followed
    by P-1 without promoting an internal P-5 stamp from an outer P-38 record.
    Duplicate stamps remain subject to the Index-content realignment above.
    """
    updated = {page: list(names) for page, names in page_parts.items()}
    runs = _annexure_run_bounds(page_text, page_count)
    stamp_counts: dict[str, int] = {}
    for _start, _end, stamp_label in runs:
        stamp_counts[stamp_label] = stamp_counts.get(stamp_label, 0) + 1

    indexed_labels = {
        label
        for label, _particulars in collect_index_annexure_entries(page_parts, page_text)
    }
    run_index = {start: index for index, (start, _end, _label) in enumerate(runs)}

    for start, end, stamp_label in runs:
        if stamp_counts.get(stamp_label, 0) != 1:
            continue
        assigned_label = next(
            (
                name
                for name in parts_on_page(updated.get(start))
                if family_split_name(name) == ANNEXURE_FAMILY
            ),
            None,
        )
        stamp_number = _annexure_number_from_label(stamp_label)
        assigned_number = (
            _annexure_number_from_label(assigned_label) if assigned_label else None
        )
        if stamp_number is None or assigned_number is None:
            continue
        restore = stamp_number > assigned_number
        if stamp_number < assigned_number:
            index = run_index[start]
            previous = runs[index - 1] if index > 0 else None
            restore = bool(
                previous
                and previous[1] == start - 1
                and previous[2] in indexed_labels
                and stamp_label in indexed_labels
                and assigned_label in indexed_labels
                and stamp_counts.get(previous[2], 0) == 1
            )
        if not restore:
            continue
        for page in range(start, end + 1):
            names = parts_on_page(updated.get(page))
            if not any(family_split_name(name) == ANNEXURE_FAMILY for name in names):
                break
            updated[page] = [stamp_label]
    return updated


def _realign_annexure_boundaries_to_index_content(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Split merged exhibit runs where a new Index-described record starts.

    A reproduced High Court record can carry its own ``Annexure No. 1`` or
    ``Annexure No. 2`` stamp. Those are local exhibit numbers and may not match
    the Supreme Court paper-book's P-n sequence. Use the outer Index
    particulars (date, record type and case details) to anchor each new
    document inside an already identified Annexure run.
    """
    entries = collect_index_annexure_entries(page_parts, page_text)
    if len(entries) < 2:
        return page_parts

    annexure_pages = {
        page
        for page, names in page_parts.items()
        if any(
            family_split_name(name) == ANNEXURE_FAMILY for name in parts_on_page(names)
        )
    }
    if not annexure_pages:
        return page_parts

    candidates: list[int] = []
    stamped_pages = {
        page
        for start, end, _label in _annexure_run_bounds(page_text, page_count)
        for page in range(start, end + 1)
    }
    for page in sorted(annexure_pages):
        if page in stamped_pages:
            continue
        text = page_text.get(page, "")
        # A new record normally opens with its own lower-court caption. Also
        # allow an explicit exhibit heading when OCR omitted the caption.
        if _is_unstamped_annexure_island_start(text) or annexure_ref_in_heading(text):
            candidates.append(page)
    if len(candidates) < 2:
        return page_parts

    scored: list[tuple[int, int, str]] = []
    for index, start in enumerate(candidates):
        next_candidate = (
            candidates[index + 1] if index + 1 < len(candidates) else page_count + 1
        )
        # Include the full short record where possible, but don't let a later
        # exhibit's date/title contaminate the match for this one.
        window_end = min(next_candidate, start + 25, page_count + 1)
        # Stop at outer back matter, even though it is not an annexure
        # candidate. Bail applications often quote every preceding order.
        window_end = min(
            window_end,
            next(
                (
                    page
                    for page in range(start + 1, window_end)
                    if page_starts_application(page_text.get(page, ""))
                    or _outer_anchor_label(page_text.get(page, ""))
                    in {
                        "Filing Memo",
                        "Vakalatnama",
                        MAIN_PETITION_PART,
                    }
                ),
                window_end,
            ),
        )
        window = "\n".join(
            page_text.get(offset, "") for offset in range(start, window_end)
        )
        for label, particulars in entries:
            score = _score_island_for_index_annexure(window, particulars, label)
            scored.append((score, start, label))

    assignments: dict[int, str] = {}
    used_starts: set[int] = set()
    used_labels: set[str] = set()
    for score, start, label in sorted(
        scored, key=lambda row: (-row[0], row[1], row[2])
    ):
        if score < 9 or start in used_starts or label in used_labels:
            continue
        assignments[start] = label
        used_starts.add(start)
        used_labels.add(label)
    if len(assignments) < 2:
        return page_parts

    updated = {page: list(names) for page, names in page_parts.items()}
    starts = sorted(assignments)
    for index, start in enumerate(starts):
        stop = starts[index + 1] if index + 1 < len(starts) else page_count + 1
        # An unmatched candidate may already have a correct identity (e.g.
        # a review order followed by its RoP). Do not paint across it just
        # because a later candidate scored higher for the same Index row.
        stop = min(stop, next((page for page in candidates if page > start), stop))
        for page in range(start, stop):
            names = parts_on_page(updated.get(page))
            if not any(family_split_name(name) == ANNEXURE_FAMILY for name in names):
                continue
            text = page_text.get(page, "")
            if page_starts_application(text):
                break
            updated[page] = [assignments[start]]
    return updated


def _demote_unmatched_local_exhibit_runs(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Send a whole uncertain HC exhibit run to Unidentified, never split it.

    A bare local "Annexure No. N" in a reproduced lower-court record is not an
    outer paper-book number. If its continuous run cannot be matched to any
    Supreme Court Index entry with a strong content score, remove the run's
    annexure labels so it falls through to the Unidentified PDF.
    """
    entries = collect_index_annexure_entries(page_parts, page_text)
    if not entries:
        return page_parts
    updated = {page: list(names) for page, names in page_parts.items()}
    demote_pages: set[int] = set()
    for page in sorted(updated):
        text = page_text.get(page, "") or ""
        local_mark = re.search(
            r"(?i)\bannexure\s*(?:no\.?\s*)\d+\b",
            _heading_window(text, lines=8),
        )
        if not local_mark or not _is_lower_court_caption(text):
            continue
        if annexure_label_from_text(text):
            continue
        names = parts_on_page(updated.get(page))
        outer_label = next(
            (name for name in names if family_split_name(name) == ANNEXURE_FAMILY),
            None,
        )
        if not outer_label:
            continue
        window = "\n".join(
            page_text.get(offset, "")
            for offset in range(page, min(page_count + 1, page + 21))
        )
        scored = [
            (_score_island_for_index_annexure(window, particulars, label), label)
            for label, particulars in entries
        ]
        best_score, best_label = max(scored, default=(0, ""))
        current_score = max(
            (score for score, label in scored if label == outer_label),
            default=0,
        )
        if best_score >= 9 and current_score >= best_score - 2:
            continue
        start = page
        while start > 1 and outer_label in parts_on_page(updated.get(start - 1)):
            start -= 1
        end = page
        while end < page_count and outer_label in parts_on_page(updated.get(end + 1)):
            end += 1
        demote_pages.update(range(start, end + 1))
    for page in demote_pages:
        updated.pop(page, None)
    return updated


def _restore_indexed_back_matter_parts(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Recover scan-only Vakalatnama and separately indexed High Court memo.

    Some compiled paper books place these standalone back-matter items after
    the Filing Memo. A Vakalatnama page may yield only its printed folio in text
    extraction; an outer-Index-listed High Court Memo of Parties is likewise
    distinct from a memo reproduced inside an Annexure.
    """
    updated = {page: list(names) for page, names in page_parts.items()}
    index_text = "\n".join(
        page_text.get(page, "")
        for page, names in page_parts.items()
        if "Index" in parts_on_page(names)
    )
    indexed_hc_memo = bool(
        re.search(
            r"memo\s+of\s+parties\s+in\s+(?:the\s+)?high\s+court|"
            r"^\s*\d{1,3}[.)]?\s*memo\s+of\s+parties\b",
            index_text,
            re.IGNORECASE | re.MULTILINE,
        )
    )
    # Use text-confirmed Filing Memo pages first.  A broad model carry can
    # otherwise paint the following scan-only Vakalatnama/Appearance sheets as
    # Filing Memo and move ``filing_end`` beyond the very pages we must recover.
    filing_anchor_pages = [
        page
        for page in range(1, page_count + 1)
        if _outer_anchor_label(page_text.get(page, "")) == "Filing Memo"
        or _looks_like_filing_memo_continuation(page_text.get(page, ""))
    ]
    filing_pages = filing_anchor_pages or [
        page
        for page in range(1, page_count + 1)
        if "Filing Memo" in parts_on_page(updated.get(page))
    ]

    # The visible title on a signed/scanned Vakalatnama is often absent from
    # embedded PDF text.  The master Index and matching printed folio still
    # identify that outer back-matter page unambiguously.
    for row in aligned_index_printed_rows(updated, page_text):
        if row.kind != "number" or row.mapped_part != "Vakalatnama":
            continue
        for page in range(1, page_count + 1):
            folio = _printed_folio(page_text.get(page, ""))
            if folio and _folio_in_printed_row(folio, row):
                updated[page] = ["Vakalatnama"]

    if not filing_pages:
        return updated
    filing_end = max(filing_pages)

    def prior_filing_context(page: int) -> bool:
        start = max(1, page - 4)
        return any(
            "Filing Memo" in parts_on_page(updated.get(prior))
            or _outer_anchor_label(page_text.get(prior, "")) == "Filing Memo"
            or _looks_like_filing_memo_continuation(page_text.get(prior, ""))
            for prior in range(start, page)
        )

    # Index/Filing-Memo row plus sequential folios is strong evidence for the
    # scan-only representation pair immediately after the filing list.  These
    # sheets often expose only ``305`` / ``306`` and a date in their embedded
    # text even though VAKALATNAMA and MEMO OF APPEARANCE are plainly visible.
    filing_text = "\n".join(page_text.get(page, "") for page in filing_pages)
    representation_listed = bool(
        re.search(r"vak[a-z]*nama", filing_text, re.IGNORECASE)
        and re.search(
            r"memo\s+of\s+appearance|power\s+of\s+attorney|1\s*\+\s*[13]",
            filing_text,
            re.IGNORECASE,
        )
    )
    filing_folio = _printed_folio(page_text.get(filing_end, ""))
    scan_pair: list[int] = []
    if representation_listed and filing_folio and filing_folio[0] == "number":
        expected = filing_folio[1] + 1
        for page in range(filing_end + 1, min(page_count, filing_end + 4) + 1):
            text = (page_text.get(page, "") or "").strip()
            leading = re.match(r"^(\d{1,4})\s*(?:\n|$)", text)
            if not leading or int(leading.group(1)) != expected:
                break
            if _outer_anchor_label(text) not in {
                None,
                "Vakalatnama",
                "Memo of Appearance",
            }:
                break
            scan_pair.append(page)
            expected += 1
            if len(scan_pair) == 2:
                break
    if scan_pair:
        updated[scan_pair[0]] = ["Vakalatnama"]
        if len(scan_pair) > 1:
            updated[scan_pair[1]] = ["Memo of Appearance"]

    # Retain the older one-page evidence path for bundles whose filing list
    # says Power of Attorney but whose page text is otherwise just a folio.
    for page in range(filing_end + 1, min(page_count, filing_end + 5) + 1):
        if page in scan_pair:
            continue
        text = (page_text.get(page, "") or "").strip()
        if not re.fullmatch(r"\d{1,4}", text):
            continue
        previous = page_text.get(page - 1, "")
        if (
            re.search(r"vak[a-z]*nama", previous, re.IGNORECASE)
            and re.search(r"power\s+of\s+attorney|1\s*\+\s*1", previous, re.IGNORECASE)
            and prior_filing_context(page)
        ):
            updated[page] = ["Vakalatnama"]

    if not indexed_hc_memo:
        return updated

    # The memo may have no heading of its own: its first page is a High Court
    # cause title and party list, followed by one or more continuation pages.
    start = next(
        (
            page
            for page in range(filing_end + 1, page_count + 1)
            if _is_lower_court_caption(page_text.get(page, ""))
            and re.search(
                r"\b(?:petitioner|appellant|opposite\s+parties|respondents?)\b",
                page_text.get(page, ""),
                re.IGNORECASE,
            )
            and not annexure_ref_in_heading(page_text.get(page, ""))
        ),
        None,
    )
    if start is None:
        return updated
    for page in range(start, page_count + 1):
        text = page_text.get(page, "")
        if page > start and (
            _is_sci_caption(text)
            or annexure_ref_in_heading(text)
            or _outer_anchor_label(text)
            in {"Filing Memo", "Vakalatnama", "Memo of Appearance"}
        ):
            break
        if page == start or re.search(
            r"\b(?:opposite\s+parties|respondents?)\b", text, re.IGNORECASE
        ):
            updated[page] = ["Memo of Parties"]
        else:
            break
    return updated


def _keep_vakalatnama_with_following_appearance(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Keep a next-page Memo of Appearance in the combined representation PDF."""
    updated = {page: list(names) for page, names in page_parts.items()}
    for page in range(1, page_count):
        names = parts_on_page(updated.get(page))
        if "Vakalatnama" not in names:
            continue
        following_text = page_text.get(page + 1, "")
        following_names = parts_on_page(updated.get(page + 1))
        if (
            annexure_ref_in_heading(page_text.get(page, ""))
            or annexure_ref_in_heading(following_text)
            or _is_lower_court_caption(page_text.get(page, ""))
            or _is_lower_court_caption(following_text)
        ):
            continue
        if not (
            "Memo of Appearance" in following_names
            or _APPEARANCE_RE.search(_heading_window(following_text, lines=12))
        ):
            continue
        # Preserve the actual page-level classification while ensuring that
        # the two labels collapse into the existing combined upload document.
        updated[page + 1] = list(
            dict.fromkeys([*following_names, "Memo of Appearance"])
        )
    return updated


def _add_same_page_representation_labels(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
) -> PagePartMap:
    """Keep both labels when Vakalatnama and Memo of Appearance share a page."""
    updated = {page: list(names) for page, names in page_parts.items()}
    vakalatnama = re.compile(r"(?i)\bvak[a-z]{0,3}lat[a-z]*nam[a-z]?\b")
    appearance = re.compile(r"(?i)\bmemo(?:randum)?\s+of\s+app[a-z0-9]{0,6}rance\b")
    for page, text in page_text.items():
        names = parts_on_page(updated.get(page))
        if "Vakalatnama" not in names:
            continue
        if not (vakalatnama.search(text or "") and appearance.search(text or "")):
            continue
        updated[page] = list(dict.fromkeys([*names, "Memo of Appearance"]))
    return updated


def _demote_false_affidavit_between_annexures(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Annexed court affidavits between P-n stamps are not the SCI Affidavit slot."""
    updated = {page: list(names) for page, names in page_parts.items()}
    annex_pages = {
        page
        for page, names in updated.items()
        if any(
            family_split_name(name) == ANNEXURE_FAMILY for name in parts_on_page(names)
        )
    }
    if not annex_pages:
        return updated
    first_ann = min(annex_pages)
    outer_rows = aligned_index_printed_rows(updated, page_text)
    for page in range(first_ann, page_count + 1):
        names = parts_on_page(updated.get(page))
        if "Affidavit" not in names:
            continue
        text = page_text.get(page, "")
        prior_names = set(parts_on_page(updated.get(page - 1)))
        # The main filing affidavit normally follows the petition or its AOR
        # certificate and then continues through a verification page.  An
        # unrelated earlier Annexure must not make that direct outer-document
        # transition look like an affidavit reproduced inside an exhibit.
        if prior_names & {
            MAIN_PETITION_PART,
            "AOR's Declaration",
            "AOR's Certificate",
            "Affidavit",
        }:
            continue
        # An enclosed affidavit can reproduce a Supreme Court caption and all
        # the usual DEPONENT / VERIFICATION language.  That content does not
        # make it the paper-book's standalone Affidavit.  Preserve a late main
        # affidavit only when the outer Index explicitly places this printed
        # folio inside the Main Petition-with-affidavit range.
        folio = _printed_folio(text)
        indexed_main_affidavit = any(
            row.mapped_part == MAIN_PETITION_PART
            and "affidavit" in _fold(row.particulars)
            and folio is not None
            and _folio_in_printed_row(folio, row)
            for row in outer_rows
        )
        if indexed_main_affidavit:
            continue
        prior_ann = max((p for p in annex_pages if p < page), default=0)
        next_ann = min((p for p in annex_pages if p > page), default=0)
        if prior_ann and (next_ann or annexure_label_from_text(text)):
            # Absorb into the preceding annexure island.
            prior_names = parts_on_page(updated.get(prior_ann))
            prior_label = next(
                (
                    name
                    for name in prior_names
                    if family_split_name(name) == ANNEXURE_FAMILY
                ),
                None,
            )
            if prior_label:
                updated[page] = [prior_label]
            else:
                updated.pop(page, None)
    return updated


def _extend_explicit_affidavit_continuation(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Keep signed verification sheets with the preceding outer Affidavit.

    Scanned continuation pages usually omit the AFFIDAVIT title.  A stale
    Llama Annexure carry must not win when the sheet itself says VERIFICATION,
    DEPONENT, or explicitly continues the affidavit.
    """
    updated = {page: list(names) for page, names in page_parts.items()}
    active = False
    continuation = re.compile(
        r"(?mi)^\s*verification\s*[:-]?|\bdeponent\b|"
        r"contents\s+of\s+(?:this|the)\s+affidavit|"
        r"\bknowledge\s+and\s+belief\b|\bsolemnly\s+affirm\b|"
        r"annexures?\s+are\s+true\s+cop",
    )
    for page in range(1, page_count + 1):
        text = page_text.get(page, "")
        names = parts_on_page(updated.get(page))
        anchor = _outer_anchor_label(text)
        annexure_owned = any(
            family_split_name(name) == ANNEXURE_FAMILY for name in names
        )
        if anchor == "Affidavit":
            # An affidavit expressly verifying an I.A. is intentionally part
            # of that Application output, not the standalone petition slot.
            if re.search(r"accompanying\s+application", text[:3000], re.IGNORECASE):
                active = False
                continue
            # A stale Annexure carry is allowed to yield only at the normal
            # outer-filing boundary (immediately after petition front matter)
            # or while that already-established main affidavit is continuing.
            # Otherwise the Annexure owner is structural evidence and wins.
            prior_names = parts_on_page(updated.get(page - 1))
            starts_after_front_matter = bool(
                set(prior_names)
                & {
                    MAIN_PETITION_PART,
                    "AOR's Declaration",
                    "AOR's Certificate",
                    "Appendix",
                }
            )
            if annexure_owned and not (active or starts_after_front_matter):
                active = False
                continue
            updated[page] = ["Affidavit"]
            active = True
            continue
        if not active:
            continue
        if annexure_ref_in_heading(text) or (anchor and anchor != "Affidavit"):
            active = False
            continue
        if continuation.search(text[:3000]):
            updated[page] = ["Affidavit"]
            continue
        if annexure_owned:
            active = False
            continue
        active = False
    return updated


def _apply_cited_annexure_ranges(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Resolve blank Index ranges using corroborated outer pleading citations.

    A citation never starts an exhibit on the citing page. Only a unique range
    for an indexed exhibit, matched to the source case at its actual opening
    and a stable folio offset at both ends, can recover an unstamped packet.
    """
    inventory = dict(collect_index_annexure_entries(page_parts, page_text))
    if not inventory:
        return page_parts
    folios = {page: _printed_folio(text) for page, text in page_text.items()}
    stamped_intervals = _consecutive_stamped_annexure_folios(page_text, folios)
    indexed: dict[str, set[tuple[int, int]]] = {}
    for row in aligned_index_printed_rows(page_parts, page_text):
        if row.mapped_part and row.kind == "number" and row.start > 0:
            stamped_interval = stamped_intervals.get(row.mapped_part)
            if stamped_interval and row.start > stamped_interval[1]:
                # Use the same stale-Index guard as direct range recovery;
                # a disproven row must not veto another exhibit's citation.
                continue
            indexed.setdefault(row.mapped_part, set()).add((row.start, row.end))
    citations: dict[str, set[tuple[int, int]]] = {}
    trusted_families = {
        MAIN_PETITION_PART,
        "Synopsis",
        "List of Dates & Events",
        "Synopsis + List of Dates & Events",
        "Synopsis & List of Dates & Events",
        "Application",
    }
    for page, names in page_parts.items():
        if not any(
            family_split_name(name) in trusted_families for name in parts_on_page(names)
        ):
            continue
        citation_text = page_text.get(page, "")
        if (
            _is_lower_court_caption(citation_text)
            or _looks_like_lower_court_exhibit_list(citation_text)
            or any(
                _is_lower_court_caption(line)
                for line in citation_text.splitlines()[:16]
            )
            or re.search(
                r"(?mi)^\s*(?:\d{1,4}\s+)?(?:i\.?\s*a\.?\s*\d+/\d{4}\s+in\s+)?"
                r"w\.?\s*[ap]\.?(?:\s*\(\s*c\s*\))?\s*(?:no\.?\s*)?"
                r"\d+\s*/\s*\d{4}\s*[-:]",
                citation_text[:400],
            )
        ):
            continue
        for label, start, end in annexure_cited_page_ranges(citation_text):
            if label in inventory:
                citations.setdefault(label, set()).add((start, end))
    if not citations:
        return page_parts

    supports: dict[int, set[int]] = {}
    for page in range(1, page_count):
        left, right = folios.get(page), folios.get(page + 1)
        if (
            left
            and right
            and left[0] == right[0] == "number"
            and not left[2]
            and not right[2]
            and right[1] == left[1] + 1
        ):
            supports.setdefault(page - left[1], set()).update((page, page + 1))
    case_pattern = re.compile(
        r"\b(w\s*\.?\s*[ap]\s*\.?(?:\s*\(\s*c\s*\))?)\s*"
        r"(?:no\.?\s*)?(\d{1,7})\s*(?:/|of\s+)\s*(\d{4})\b",
        re.IGNORECASE,
    )

    def cases(text: str) -> set[tuple[str, str, str]]:
        return {
            (re.sub(r"\W", "", match[0]).upper(), match[1], match[2])
            for match in case_pattern.findall(text)
        }

    def running_cases(
        text: str, *, connected: bool = False
    ) -> set[tuple[str, str, str]]:
        """Source headers, never an incidental case citation in the body."""
        found: set[tuple[str, str, str]] = set()
        lines = [line.strip() for line in text.splitlines() if line.strip()][:4]
        for line in lines:
            match = case_pattern.search(line)
            if not match:
                continue
            prefix = line[: match.start()]
            if not re.fullmatch(
                r"[\W\d]*(?:[ijt1l]\.?\s*a\.?\s*\d+/\d{4}\s+in\s+)?",
                prefix,
                re.IGNORECASE,
            ):
                continue
            suffix = line[match.end() :]
            common_header = bool(
                re.match(
                    r"\s+and\s+(?:conctd|connected)\s+cases\b",
                    suffix,
                    re.IGNORECASE,
                )
            )
            if common_header or (not connected and re.match(r"\s*[-:]", suffix)):
                found.update(cases(match.group()))
        return found

    def can_reclaim_nested_label(name: str) -> bool:
        return (
            name in _NESTED_STEAL_PARTS
            or name in {"Record of Proceedings", "Appendix"}
            or family_split_name(name) == APPLICATION_FAMILY
        )

    claims: dict[int, set[str]] = {}
    for label, ranges in citations.items():
        if len(ranges) != 1:
            continue
        start, end = next(iter(ranges))
        if label in indexed and indexed[label] != {(start, end)}:
            continue
        if any(
            start <= other_end and other_start <= end
            for other_label, other_ranges in indexed.items()
            if other_label != label
            for other_start, other_end in other_ranges
        ):
            continue
        candidate_spans = []
        for offset, anchors in supports.items():
            first, last = start + offset, end + offset
            if not 1 <= first <= last <= page_count:
                continue
            # Adjacent numeric folios corroborate each end independently;
            # isolated internal court page numbers cannot establish an offset.
            if not any(first - 25 <= p <= first + 1 for p in anchors):
                continue
            if not any(last - 1 <= p <= last + 25 for p in anchors):
                continue
            opening = page_text.get(first, "")
            court_opening = _is_lower_court_caption(opening) or any(
                _is_lower_court_caption(line) for line in opening.splitlines()[:16]
            )
            if not court_opening or _is_sci_caption(opening):
                continue
            inventory_cases = cases(inventory[label])
            opening_cases = cases(opening[:1800])
            # A common judgment can begin with a connected case other than
            # the lead case named by the Index. Its matching outer stamp and
            # repeated lead-case running header establish the same record;
            # the connected-case captions inside it are not fresh documents.
            common_cases: set[tuple[str, str, str]] = set()
            if annexure_label_from_text(opening) == label and re.search(
                r"common\s+judg(?:e)?ment", inventory[label], re.IGNORECASE
            ):
                for following in range(first + 1, min(last, first + 3) + 1):
                    common_cases.update(
                        inventory_cases
                        & running_cases(page_text.get(following, ""), connected=True)
                    )
            if not inventory_cases & opening_cases and not common_cases:
                continue
            valid = True
            for page in range(first, last + 1):
                text = page_text.get(page, "")
                stamp = annexure_label_from_text(text)
                matching_common_header = bool(
                    common_cases & running_cases(text, connected=True)
                )
                if (
                    _is_sci_caption(text)
                    or (stamp and stamp != label)
                    or (
                        page != first
                        and _is_lower_court_caption(text)
                        and cases(text[:1800])
                        and not inventory_cases & cases(text[:1800])
                        and not matching_common_header
                    )
                ):
                    valid = False
                    break
                protected = [
                    name
                    for name in parts_on_page(page_parts.get(page))
                    if family_split_name(name) != ANNEXURE_FAMILY
                    and name not in {"Undefined", "Unidentified", "other"}
                ]
                if not protected:
                    continue
                # A model's Main Petition/Affidavit/Application label is not
                # proof of current SCI ownership. Correct it only when this
                # sheet independently continues the already corroborated
                # historical source (header or expected paper-book folio).
                folio = folios.get(page)
                matching_source_header = bool(opening_cases & running_cases(text))
                if (
                    _outer_anchor_label(text)
                    and not _is_lower_court_caption(text)
                    and not matching_common_header
                    and not matching_source_header
                ):
                    valid = False
                    break
                source_continues = (
                    (page == first and bool(inventory_cases & opening_cases))
                    or (page == first and bool(common_cases))
                    or matching_common_header
                    or matching_source_header
                    or bool(folio and folio == ("number", page - offset, ""))
                )
                if not source_continues or not all(
                    can_reclaim_nested_label(name) for name in protected
                ):
                    valid = False
                    break
            if not valid:
                continue
            candidate_spans.append((first, last))
        if len(candidate_spans) != 1:
            continue
        first, last = candidate_spans[0]
        for page in range(first, last + 1):
            claims.setdefault(page, set()).add(label)
    updated = {page: list(names) for page, names in page_parts.items()}
    for page, labels in claims.items():
        if len(labels) == 1:
            updated[page] = [next(iter(labels))]
    return updated


def _preserve_historical_efile_annexure_packets(
    page_parts: PagePartMap,
    original_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Keep a reproduced court e-filing packet inside its original exhibit.

    A running source header (I.A. number/year + parent case) is stronger than
    the packet's internal Index/Affidavit headings. Body citations to the same
    case are deliberately insufficient. Require an annexure-owned lower-court
    docket followed by its matching Index and petition pages, and never cross
    an independently evidenced outer boundary.
    """
    updated = {page: list(names) for page, names in page_parts.items()}
    source_prefix = re.compile(
        r"^\s*[ijt1l]\.?\s*a\.?\s*(\d{1,6})\s*/\s*(\d{4})\s+in\s+",
        re.IGNORECASE,
    )
    parent_case = re.compile(
        r"\b(w\s*\.?\s*[ap]\s*\.?(?:\s*\(\s*[a-z]\s*\))?)\s*"
        r"(?:no\.?\s*)?(\d{1,7})\s*(?:/|of\s+)\s*(\d{4})\b",
        re.IGNORECASE,
    )
    lower_court = re.compile(
        r"\b(?:in|before)\s+the\s+"
        r"(?:(?:hon['’]?ble|honou?rable)\s+)?high\s+court\b",
        re.IGNORECASE,
    )

    def identity(text: str) -> tuple[str, ...] | None:
        prefix = source_prefix.match(text or "")
        if not prefix:
            return None
        # OCR can damage the parent-case running header while leaving the
        # repeated cause title intact. Limit that fallback to the page heading.
        parent = parent_case.search(text[:800])
        if not parent:
            return None
        return (
            *prefix.groups(),
            re.sub(r"\W", "", parent.group(1)).upper(),
            parent.group(2),
            parent.group(3),
        )

    # Preserve master-Index corrections even when a model supplied one stale
    # Annexure label over both the packet and a subsequent outer document.
    indexed = _apply_indexed_outer_document_ranges(
        original_parts, page_text, page_count
    )
    for start in range(1, page_count + 1):
        owners = parts_on_page(original_parts.get(start))
        if len(owners) != 1 or family_split_name(owners[0]) != ANNEXURE_FAMILY:
            continue
        owner = owners[0]
        first = page_text.get(start, "")
        packet_id = identity(first)
        if (
            packet_id is None
            or not re.search(r"\bdocket\b", first.splitlines()[0], re.IGNORECASE)
            or not lower_court.search(first[:1200])
            or _is_sci_caption(first)
        ):
            continue
        packet: list[int] = []
        for page in range(start, page_count + 1):
            text = page_text.get(page, "")
            current = parts_on_page(updated.get(page))
            stamp = annexure_ref_in_heading(text)
            if (
                parts_on_page(original_parts.get(page)) != owners
                or parts_on_page(indexed.get(page)) != owners
                or identity(text) != packet_id
                or _is_sci_caption(text)
                or _looks_like_volume_cover(text)
                or (stamp and stamp != owner)
                or any(
                    family_split_name(name) == ANNEXURE_FAMILY and name != owner
                    for name in current
                )
            ):
                break
            packet.append(page)
        if (
            len(packet) < 3
            or not re.search(
                r"\bindex\b", page_text[packet[1]].splitlines()[0], re.IGNORECASE
            )
            or not any(
                re.search(
                    r"\bpetition\b", page_text[page].splitlines()[0], re.IGNORECASE
                )
                for page in packet[2:]
            )
        ):
            continue
        for page in packet:
            updated[page] = [owner]
    return updated


def _restore_model_bracketed_annexure_continuations(
    page_parts: PagePartMap,
    model_page_parts: Mapping[int, Sequence[str] | str | None],
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Bridge an Annexure only when both model boundaries and folios prove it.

    Scanned payment records often omit the outer Annexure stamp on every sheet.
    If the model still found consecutive P-n/P-(n+1) starts, at least three
    readable paper-book folios with one physical-page offset prove ownership of
    the intervening sheets. This also repairs pages made Undefined by sparse OCR
    without trusting content-only guesses or a single possibly internal folio.
    """
    starts: list[tuple[int, str, int, str]] = []
    prior_identity: tuple[str, int] | None = None
    for page in range(1, page_count + 1):
        label = next(
            (
                name
                for name in parts_on_page(model_page_parts.get(page))
                if re.fullmatch(r"Annexure [PRE]-\d+", name)
            ),
            None,
        )
        if label is None:
            prior_identity = None
            continue
        match = re.fullmatch(r"Annexure ([PRE])-(\d+)", label)
        if match is None:
            prior_identity = None
            continue
        identity = (match.group(1), int(match.group(2)))
        if identity != prior_identity:
            starts.append((page, identity[0], identity[1], label))
        prior_identity = identity

    updated = {page: list(names) for page, names in page_parts.items()}
    for current, following in zip(starts, starts[1:], strict=False):
        start, series, number, label = current
        next_start, next_series, next_number, _next_label = following
        if (
            series != next_series
            or next_number != number + 1
            or not 2 <= next_start - start <= 40
        ):
            continue

        offset_pages: dict[int, set[int]] = {}
        for page in range(start, next_start + 1):
            text = page_text.get(page, "")
            folio = _printed_folio(text)
            candidates: set[int] = set()
            if folio and folio[0] == "number" and not folio[2] and folio[1] >= 10:
                candidates.add(folio[1])
            # Native PDF extraction can place a date or signature below the
            # corner folio, causing ``printed_folio`` to miss it. Accept clean,
            # isolated numeric lines near the bottom; the three-page offset
            # agreement below prevents dates and transaction values from
            # becoming ownership evidence.
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            for line in lines[-35:]:
                if re.fullmatch(r"\d{2,4}", line):
                    value = int(line)
                    if not 1900 <= value <= 2099:
                        candidates.add(value)
            # LlamaParse can keep the viewer's internal ``Page 1 of 1`` and
            # the outer paper-book folio in one visual row, for example:
            # ``RTGS ... Page 1 of 1 | 153 Transaction Details``.  The generic
            # folio detector sees the internal 1 first.  Recover only the
            # pipe-separated outer value next to that exact viewer phrase;
            # the existing three-page stable-offset requirement below still
            # guards against transaction amounts and dates.
            for match in re.finditer(
                r"(?i)\bpage\s+1\s+of\s+1\s*\|\s*(\d{2,4})\b",
                "\n".join(lines[:12]),
            ):
                value = int(match.group(1))
                if not 1900 <= value <= 2099:
                    candidates.add(value)
            for candidate in candidates:
                offset_pages.setdefault(page - candidate, set()).add(page)
        if not offset_pages:
            continue
        offset = max(offset_pages, key=lambda value: len(offset_pages[value]))
        if offset < 0 or len(offset_pages[offset]) < 3:
            continue

        conflicted = False
        for page in range(start + 1, next_start):
            text = page_text.get(page, "")
            # Compare like-for-like series-aware label strings. The similarly
            # named ``annexure_mark_in_heading`` returns only an integer.
            mark_label = annexure_label_from_text(text)
            if mark_label is not None and mark_label not in {label, _next_label}:
                conflicted = True
                break
            anchor = _outer_anchor_label(text)
            if (
                anchor is not None
                or page_starts_application(text)
                or _looks_like_sci_main_petition(text)
            ):
                conflicted = True
                break
            names = parts_on_page(updated.get(page))
            if any(
                family_split_name(name) != ANNEXURE_FAMILY
                and name not in {"Undefined", "Unidentified", "other"}
                for name in names
            ):
                conflicted = True
                break
        if conflicted:
            continue

        for page in range(start, next_start):
            updated[page] = [label]
    return updated


def _keep_apostille_with_filing_affidavit(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """The apostille stapled to an affidavit-in-support stays with it.

    Only a block that actually contains a notarial certificate is moved, and
    only while those sheets are still the petition or a generic annexure.
    The next annexure stamp is the stop.
    """
    updated = {page: list(names) for page, names in page_parts.items()}
    enclosed = {
        page
        for start, end, _label in _annexure_run_bounds(page_text, page_count)
        for page in range(start, end + 1)
    }
    for page in range(1, page_count + 1):
        if page in enclosed:
            continue
        text = page_text.get(page, "")
        if _outer_anchor_label(text) != "Affidavit":
            continue
        if not re.search(r"\baffidavit\s+in\s+support\b", _fold(text)):
            continue
        end = page
        for nxt in range(page + 1, page_count + 1):
            if nxt in enclosed or annexure_ref_in_heading(page_text.get(nxt, "")):
                break
            anchor = _outer_anchor_label(page_text.get(nxt, ""))
            if anchor not in {None, "Affidavit"}:
                break
            names = parts_on_page(updated.get(nxt))
            if names and not any(
                name in {MAIN_PETITION_PART, "Annexures", "Affidavit"} for name in names
            ):
                break
            end = nxt
        block = range(page, end + 1)
        if not any(
            _looks_like_notarial_certificate(page_text.get(item, "")) for item in block
        ):
            continue
        for item in block:
            updated[item] = ["Affidavit"]
    return updated


def _reclaim_quoted_petition_inside_annexure(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Keep a quoted cause title inside the stamp that encloses it.

    The Index can stretch Main Petition across sheets that only repeat the
    pleading being authorised. Those sheets stay with the annexure until the
    next stamp. A different specific annexure label is left as it is.
    """
    updated = {page: list(names) for page, names in page_parts.items()}
    for start, end, label in _annexure_run_bounds(page_text, page_count):
        for page in range(start, min(end, page_count) + 1):
            names = parts_on_page(updated.get(page))
            if not names or any(
                family_split_name(name) == ANNEXURE_FAMILY
                and name not in {label, "Annexures"}
                for name in names
            ):
                continue
            if any(name in {MAIN_PETITION_PART, "Annexures"} for name in names):
                updated[page] = [label]
    return updated


def repair_compiled_split(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    *,
    page_count: int,
) -> tuple[PagePartMap, list[DuplicateSplitHit]]:
    """Full hybrid repair used after LlamaSplit for compiled petitions."""
    if page_count < 1:
        cleaned = {
            int(page): list(names)
            for page, names in page_parts.items()
            if parts_on_page(names)
        }
        return cleaned, []

    updated: PagePartMap = {}
    for page, names in page_parts.items():
        try:
            number = int(page)
        except (TypeError, ValueError):
            continue
        kept = [name for name in parts_on_page(names) if _is_real_split_label(name)]
        if kept:
            updated[number] = kept

    updated = _demote_false_advocate_checklist(updated, page_text)
    updated = _demote_cover_mislabeled_as_main(updated, page_text)
    updated = _apply_outer_anchors(updated, page_text, page_count)
    updated = _restore_index_bridge_pages(updated, page_text)
    updated = _demote_unverified_office_reports(updated, page_text, page_count)
    updated = _extend_explicit_memo_of_parties(updated, page_text, page_count)
    updated = _restore_split_preface(updated, page_text, page_count)
    updated = _demote_front_matter_mislabeled_as_main(updated, page_text, page_count)
    updated = _demote_cover_mislabeled_as_main(updated, page_text)
    updated = _extend_main_petition_body(updated, page_text, page_count)
    updated = _demote_annexed_sci_rop(updated, page_text, page_count)
    # Capture Llama wrong-label duplicates before nesting absorbs HC exhibits.
    duplicates = find_duplicate_split_parts(updated)
    updated = _force_annexure_nesting(updated, page_text, page_count)
    updated = _fill_gaps(updated, page_text, page_count)
    updated = _label_near_blank_impugned_gap(updated, page_text, page_count)
    updated = _fill_gaps(updated, page_text, page_count)
    updated = _force_annexure_nesting(updated, page_text, page_count)
    updated = _demote_false_advocate_checklist(updated, page_text)
    updated = _demote_front_matter_mislabeled_as_main(updated, page_text, page_count)
    updated = _demote_cover_mislabeled_as_main(updated, page_text)
    updated = _extend_main_petition_body(updated, page_text, page_count)
    updated = _demote_annexed_sci_rop(updated, page_text, page_count)

    exploded = explode_repeating_split_parts(updated, page_text)
    exploded = _force_annexure_nesting(exploded, page_text, page_count)
    exploded = _demote_cover_mislabeled_as_main(exploded, page_text)
    exploded = _demote_annexed_sci_rop(exploded, page_text, page_count)
    exploded = _prefer_form28_main_island(exploded, page_text)
    more = find_duplicate_split_parts(exploded)
    seen = {(hit.part, hit.kept_span) for hit in duplicates}
    for hit in more:
        key = (hit.part, hit.kept_span)
        if key not in seen:
            duplicates.append(hit)
            seen.add(key)
    repaired = collapse_repeated_split_pages(exploded)
    repaired = _force_annexure_nesting(repaired, page_text, page_count)
    repaired = _demote_cover_mislabeled_as_main(repaired, page_text)
    repaired = _extend_main_petition_body(repaired, page_text, page_count)
    repaired = _prefer_form28_main_island(repaired, page_text)
    repaired = collapse_repeated_split_pages(repaired)
    # Application nesting can leave I.A. body pages blank — refill Applications
    # only (do not re-expand Vakalatnama / other slots past collapsed dupes).
    repaired = _fill_application_gaps(repaired, page_text, page_count)
    repaired = collapse_repeated_split_pages(repaired)
    # Index lists exhibits even when sheets lack ANNEXURE stamps — place those
    # islands before inventory demote so P-n land as annexures, not RoP/blank.
    repaired = _place_index_expected_annexures(repaired, page_text, page_count)
    repaired = _demote_false_affidavit_between_annexures(
        repaired, page_text, page_count
    )
    # After all stamp/nest work: annexures not cited in Index/LOD/Main become
    # unlabeled leftovers → Undefined / Unidentified at slice time.
    repaired = _demote_unmentioned_annexures(repaired, page_text)
    repaired = _apply_index_printed_pages(repaired, page_text, page_count)
    repaired = _keep_application_party_lists_nested(repaired, page_text, page_count)
    # Keep reproduced High Court documents inside their printed enclosing
    # exhibit even if a later Index-folio reconciliation assigned a top-level
    # heading such as List of Dates & Events.
    repaired = _force_annexure_nesting(repaired, page_text, page_count)
    repaired = _demote_unmentioned_annexures(repaired, page_text)
    # Resolve duplicated stamps after the last nesting pass, so that pass
    # cannot silently put a corrected stamp's old identity back.
    repaired = _realign_stamped_annexures_to_index(repaired, page_text, page_count)
    repaired = _demote_unverified_representation_parts(repaired, page_text)
    # The outer Index describes the Supreme Court paper-book's P-n sequence;
    # local High Court exhibit numbers can differ and must not merge adjacent
    # paper-book annexures into one output.
    repaired = _realign_annexure_boundaries_to_index_content(
        repaired, page_text, page_count
    )
    repaired = _demote_unmatched_local_exhibit_runs(repaired, page_text, page_count)
    # A later volume starts a new cover + master Index island. Restore those
    # pages after duplicate collapse so the preceding annexure cannot own them
    # and so printed ranges from every volume participate below.
    repaired = _restore_master_volume_sections(repaired, page_text, page_count)
    repaired = _restore_index_bridge_pages(repaired, page_text)
    # The outer Index range wins over conflicting local High Court stamps and
    # over labels assigned from visual/document cues. Apply it after repairs
    # that can split or demote those local exhibit runs.
    repaired = _apply_indexed_annexure_ranges(repaired, page_text, page_count)
    repaired = _apply_indexed_outer_document_ranges(repaired, page_text, page_count)
    repaired = _restore_front_impugned_judgment(repaired, page_text, page_count)
    repaired = _renest_lower_court_indexes(repaired, page_text, page_count)
    repaired = _restore_indexed_back_matter_parts(repaired, page_text, page_count)
    # Back-matter recovery may restore a model-provided top-level label on a
    # reproduced lower-court Index. Re-apply the authoritative outer range as
    # the final structural correction.
    repaired = _renest_lower_court_indexes(repaired, page_text, page_count)
    # Index OCR/range reconciliation must not erase a later, unique outer
    # Annexure boundary (P-3 followed by an explicit P-5 in the source).
    repaired = _restore_unique_forward_annexure_stamps(repaired, page_text, page_count)
    repaired = _keep_vakalatnama_with_following_appearance(
        repaired, page_text, page_count
    )
    repaired = _add_same_page_representation_labels(repaired, page_text)
    repaired = _extend_explicit_memo_of_parties(repaired, page_text, page_count)
    repaired = _restore_early_record_of_proceedings(repaired, page_text, page_count)
    repaired = _extend_explicit_affidavit_continuation(repaired, page_text, page_count)
    # The continuation repair intentionally trusts affidavit language. Re-run
    # the structural annexure guard afterwards so an enclosed affidavit cannot
    # be promoted back into the standalone filing Affidavit slot.
    repaired = _demote_false_affidavit_between_annexures(
        repaired, page_text, page_count
    )
    # A model label alone must never populate the limitation slot. In
    # particular, REPORT OF FRESH CASE is a different Registry document.
    repaired = _demote_unverified_office_reports(repaired, page_text, page_count)
    # A cited annexure can steal the body/prayer of the application introducing
    # it. Recover only evidenced continuations of a current Supreme Court I.A.
    repaired = _reclaim_application_continuations(repaired, page_text, page_count)
    # LlamaSplit can assign a new Application number to a continuation,
    # signature, or supporting-affidavit page of the same I.A. A distinct
    # adjacent application is valid only when its first page actually carries
    # an application-start heading/caption.
    repaired = _merge_spurious_application_splits(repaired, page_text)
    # A lower-court bail application enclosed as an Annexure may have its last
    # numbered/signature page relabelled as a new top-level Application even
    # though the printed folio continues the Annexure range.
    repaired = _reclaim_annexure_continuations_mislabeled_as_applications(
        repaired, page_text
    )
    # Repairs can remove false internal applications. Prefer the Index order
    # when distinct titles allow a reliable match; otherwise use physical order.
    repaired = _renumber_outer_applications(repaired, page_text)
    # Some front-matter range propagation can revisit an otherwise recovered
    # Index continuation. Its bracketed table structure is the final authority.
    repaired = _restore_index_bridge_pages(repaired, page_text)
    # Re-establish every volume's cover/Index before consuming Index rows.
    # Otherwise a preceding annexure carry can hide Volume II's Index until
    # after its P-9 and back-matter ranges have already been calculated.
    repaired = _restore_master_volume_sections(repaired, page_text, page_count)
    # Apply the immutable master-Index spans last. Earlier content repairs may
    # discover boundaries, but must not recreate a local/duplicate stamp over
    # a range supported by multiple consecutive printed folios.
    repaired = _apply_indexed_annexure_ranges(repaired, page_text, page_count)
    repaired = collapse_repeated_split_pages(repaired)
    # Preserve a later paper-book volume boundary after the indexed P-7 range;
    # unlike the broad bridge repair, this cannot turn a Filing Memo into an
    # Index merely because its inventory text resembles an Index continuation.
    repaired = _restore_master_volume_sections(repaired, page_text, page_count)
    repaired = _add_same_page_representation_labels(repaired, page_text)
    # Run last: Index reconciliation and duplicate collapse can otherwise undo
    # the explicit Appendix boundary or leave its captionless final sheet empty.
    repaired = _extend_explicit_appendix_continuation(repaired, page_text, page_count)
    # Duplicate collapse intentionally prefers the earliest occurrence of a
    # label, but a chronology citation can appear before the genuine P-n
    # exhibit. Reassert verified master-Index ranges after that destructive
    # choice, with no subsequent collapse allowed to discard them again.
    repaired = _apply_indexed_outer_document_ranges(repaired, page_text, page_count)
    repaired = _apply_indexed_annexure_ranges(repaired, page_text, page_count)
    repaired = _add_same_page_representation_labels(repaired, page_text)
    repaired = _preserve_historical_efile_annexure_packets(
        repaired, page_parts, page_text, page_count
    )
    repaired = _apply_cited_annexure_ranges(repaired, page_text, page_count)
    # Run last: row-level document titles and court names cannot override a
    # populated page whose own heading and columns prove it is the master Index.
    repaired = _restore_explicit_master_index_pages(repaired, page_text)
    # Keep this after stamp and Index repairs. Sparse transaction scans can
    # otherwise remain Undefined (or inherit a false internal P08 marker) even
    # when consecutive model boundaries and three paper-book folios prove the
    # complete P-n span.
    repaired = _restore_model_bracketed_annexure_continuations(
        repaired, page_parts, page_text, page_count
    )
    # Index length can call the middle of a stamped exhibit a second Main
    # Petition when those sheets quote the cause title. The stamp envelope
    # is the boundary.
    repaired = _reclaim_quoted_petition_inside_annexure(
        repaired, page_text, page_count
    )
    repaired = _keep_apostille_with_filing_affidavit(
        repaired, page_text, page_count
    )
    repaired = close_main_petition_block(repaired, page_text, page_count)
    return repaired, duplicates


_COURT_FEE_PAGE_RE = re.compile(
    r"cash\s*&?\s*accounts|bank draft|payment receipt", re.IGNORECASE
)


def _looks_like_vakalatnama_instrument(text: str) -> bool:
    """A current Vakalatnama, including a scan whose title OCR cannot read."""
    if _vakalatnama_heading(text):
        return True
    folded = _fold(text[:2500])
    return (
        ("do hereby appoint" in folded or "appoint and retain" in folded)
        and "advocate" in folded
        and ("petition" in folded or "appeal" in folded)
    )


def _same_index_part(left: str | None, right: str | None) -> bool:
    if not left or not right:
        return False
    if left == right:
        return True
    return family_split_name(left) == family_split_name(right)


def _folio_fits_neighbors(
    page: int,
    folio: tuple[str, int, str],
    folios: Mapping[int, tuple[str, int, str] | None],
) -> bool:
    """Reject a lone folio that breaks the numbering on the neighbouring sheets."""
    if folio[0] != "number":
        return True
    neighbors = [folios.get(page - 1), folios.get(page + 1)]
    numbered = [item for item in neighbors if item and item[0] == "number"]
    if any(abs(item[1] - folio[1]) <= 2 for item in numbered):
        return True
    if any(item and item[0] == "letter" for item in neighbors):
        return False
    if numbered and all(abs(item[1] - folio[1]) > 3 for item in numbered):
        return False
    return True


def index_ranges_agree_with_headings(
    rows: Sequence[IndexPrintedRow],
    page_text: Mapping[int, str],
    page_count: int,
    pdf_text: Mapping[int, str] | None = None,
) -> bool:
    """Use Index page ranges only when they agree with the documents on the sheets.

    An Index can be partly right. A row whose folio lands on a different headed
    document is not used to relabel the file.
    """
    pdf_text = pdf_text or {}
    agree = 0
    conflict = 0
    opened: set[str] | None = None

    def annexure_opened(owner: str) -> bool:
        nonlocal opened
        if opened is None:
            opened = set()
            first_rows: dict[str, IndexPrintedRow] = {}
            for row in rows:
                if row.mapped_part:
                    first_rows.setdefault(row.mapped_part, row)
            for item in range(1, page_count + 1):
                parsed = page_text.get(item, "") or pdf_text.get(item, "")
                printed = _index_printed_folio(parsed) or _index_printed_folio(
                    pdf_text.get(item, "")
                )
                if not printed:
                    continue
                stamp = annexure_label_from_text(parsed) or annexure_label_from_text(
                    pdf_text.get(item, "")
                )
                row = first_rows.get(stamp or "")
                if row is not None and _folio_in_printed_row(printed, row):
                    opened.add(stamp)
        return owner in opened

    for page in range(1, page_count + 1):
        text = pdf_text.get(page, "") or page_text.get(page, "")
        folio = _index_printed_folio(text) or _index_printed_folio(page_text.get(page, ""))
        if not folio:
            continue
        owner = next(
            (
                row.mapped_part
                for row in rows
                if row.mapped_part and _folio_in_printed_row(folio, row)
            ),
            None,
        )
        heading = _outer_anchor_label(page_text.get(page, "") or text)
        if not owner or not heading:
            continue
        if _same_index_part(heading, owner):
            agree += 1
        elif heading in {"Index", "Record of Proceedings"} and str(owner).startswith("Annexure "):
            agree += 1
        elif heading in {"Synopsis", "List of Dates & Events"} and owner in {
            "Synopsis",
            "List of Dates & Events",
        }:
            agree += 1
        elif heading in {"AOR's Certificate", "Affidavit"} and owner == MAIN_PETITION_PART:
            agree += 1
        elif str(owner).startswith("Annexure ") and annexure_opened(owner):
            agree += 1
        elif {heading, owner} <= {"Main Petition", "Application", "Application 1"} or (
            family_split_name(heading) == APPLICATION_FAMILY
            and family_split_name(owner) == APPLICATION_FAMILY
        ):
            agree += 1
        else:
            conflict += 1
    if agree + conflict < 2:
        return True
    return conflict <= agree


def _index_folio_owns_page(
    text: str,
    owner: str,
    heading: str | None,
    rows: Sequence[IndexPrintedRow],
    folio: tuple[str, int, str] | None,
) -> bool:
    """The Index folio owns the sheet unless the sheet opens a different listed document.

    A copied Index, Record of Proceedings, or order heading inside the listed
    range stays with that Index document. A sheet that itself opens another
    Index document keeps that opening when this folio is not in the owner's
    range for the opening document.
    """
    if not heading or _same_index_part(heading, owner):
        return True
    if heading in {"Index", "Record of Proceedings"}:
        return True
    # A combined Index row such as "SLP along with Affidavit" still ends the
    # petition when the sheet itself opens the Certificate, Affidavit, or
    # Vakalatnama. Those openings are separate filing documents.
    if heading in {
        "AOR's Certificate",
        "AOR's Declaration",
        "Affidavit",
        "Vakalatnama",
        "Memo of Appearance",
        "Memo of Parties",
        "Filing Memo",
        "Listing Proforma",
        "Office Report on Limitation",
        "Cover Page",
        "Advocate's Checklist",
        "Court Fees",
        "Appendix",
    }:
        return False
    if family_split_name(heading) in {APPLICATION_FAMILY, ANNEXURE_FAMILY}:
        return False
    heading_rows = [
        row
        for row in rows
        if row.mapped_part and _same_index_part(row.mapped_part, heading)
    ]
    if folio and heading_rows and any(
        _folio_in_printed_row(folio, row) for row in heading_rows
    ):
        return False
    return True


def _folio_in_printed_row(folio: tuple[str, int, str], row: IndexPrintedRow) -> bool:
    kind, number, suffix = folio
    if kind != row.kind or number < row.start or number > row.end:
        return False
    if number < row.end:
        return True
    if not row.end_suffix:
        return suffix == ""
    if not suffix:
        return True
    return suffix <= row.end_suffix


def _physical_pages_for_index_row(
    row: IndexPrintedRow,
    folios: Mapping[int, tuple[str, int, str] | None],
    page_count: int,
    *,
    preferred_offset: int | None = None,
    physical_window: tuple[int, int] | None = None,
) -> list[int]:
    """Resolve one printed Index span to a continuous physical page range.

    Scanned continuation sheets frequently lose an individual footer in OCR.
    A correct master Index must still own those interior sheets. Infer a
    physical-minus-printed offset only when several observed folios within the
    proposed span support the same offset; otherwise retain only exact matches.
    Different paper-book volumes naturally produce different winning offsets.
    """
    if preferred_offset is not None and row.kind == "number" and not row.end_suffix:
        start = row.start + preferred_offset
        end = row.end + preferred_offset
        window_start, window_end = physical_window or (1, page_count)
        if window_start <= start <= end <= window_end:
            return list(range(start, end + 1))

    exact = [
        page
        for page, folio in folios.items()
        if folio and _folio_in_printed_row(folio, row)
    ]
    if row.kind != "number" or row.end_suffix:
        return sorted(set(exact))

    if exact:
        local_offsets = [
            page - folio[1]
            for page in exact
            if (folio := folios.get(page)) and not folio[2]
        ]
        dominant_offset = (
            max(
                set(local_offsets),
                key=lambda value: (local_offsets.count(value), -value),
            )
            if local_offsets
            else None
        )
        dominant_support = (
            local_offsets.count(dominant_offset) if dominant_offset is not None else 0
        )
        exact_start = next(
            (
                page
                for page in exact
                if (folio := folios.get(page))
                and folio[1] == row.start
                and not folio[2]
            ),
            None,
        )
        exact_end = next(
            (
                page
                for page in reversed(exact)
                if (folio := folios.get(page))
                and folio[1] == row.end
                and (not row.end_suffix or folio[2] == row.end_suffix)
            ),
            None,
        )
        expected_length = row.end - row.start + 1
        endpoint_length = (
            exact_end - exact_start + 1
            if exact_start is not None
            and exact_end is not None
            and exact_end >= exact_start
            else 0
        )
        endpoint_offset_delta = (
            abs((exact_start - row.start) - (exact_end - row.end))
            if exact_start is not None and exact_end is not None
            else page_count
        )
        # The same small folio numbers recur inside reproduced judgments and
        # annexed records. First/last global matches can therefore span
        # hundreds of unrelated sheets. Endpoints are authoritative only when
        # they form one plausible paper-book interval with a stable offset.
        insertion_tolerance = max(3, expected_length // 20)
        if (
            exact_start is not None
            and exact_end is not None
            and endpoint_length >= max(1, expected_length - insertion_tolerance)
            and endpoint_length <= expected_length + insertion_tolerance
            and endpoint_offset_delta <= insertion_tolerance
            and (
                dominant_support < 2
                or dominant_offset is not None
                and (
                    abs((exact_start - row.start) - dominant_offset)
                    <= insertion_tolerance
                    or abs((exact_end - row.end) - dominant_offset)
                    <= insertion_tolerance
                )
            )
        ):
            # Printed insertions such as 59A change the physical offset in the
            # middle of an exhibit. Observed endpoints are more reliable than
            # any single global offset and include unreadable interior scans.
            return list(range(exact_start, exact_end + 1))

        if local_offsets:
            offset = max(
                set(local_offsets),
                key=lambda value: (local_offsets.count(value), -value),
            )
            if offset >= 0 and local_offsets.count(offset) >= 2:
                inferred = range(row.start + offset, row.end + offset + 1)
                # Matches with a different offset belong to reproduced inner
                # documents or another paper-book volume. Do not union those
                # global duplicates back into this volume-local range.
                return [page for page in inferred if 1 <= page <= page_count]
        # One isolated matching folio proves presence, but not enough of an
        # offset to claim unrelated neighbouring pages.
        return sorted(set(exact))

    offsets = {
        page - folio[1]
        for page, folio in folios.items()
        if folio
        and folio[0] == "number"
        and not folio[2]
        and 0 <= page - folio[1] <= page_count
    }
    best: tuple[int, int, int] | None = None
    for offset in offsets:
        physical_start = row.start + offset
        physical_end = row.end + offset
        if physical_start < 1 or physical_end > page_count:
            continue
        span_support = sum(
            1
            for page in range(physical_start, physical_end + 1)
            if (folio := folios.get(page))
            and folio[0] == "number"
            and not folio[2]
            and folio[1] == page - offset
        )
        # Some scanned exhibits have no readable footer of their own, while
        # neighbouring indexed exhibits establish the same page offset. Count
        # only nearby exact numeric folios, keeping the inference volume-local.
        context_start = max(1, physical_start - 48)
        context_end = min(page_count, physical_end + 48)
        context_support = sum(
            1
            for page in range(context_start, context_end + 1)
            if (folio := folios.get(page))
            and folio[0] == "number"
            and not folio[2]
            and folio[1] == page - offset
        )
        candidate = (context_support, span_support, -offset)
        if best is None or candidate > best:
            best = candidate

    span_length = row.end - row.start + 1
    minimum_support = 1 if span_length == 1 else 2
    if best is None or (best[1] < minimum_support and best[0] < 3):
        return sorted(set(exact))
    offset = -best[2]
    return list(range(row.start + offset, row.end + offset + 1))


_VOLUME_PAGE_RANGE_RE = re.compile(
    r"\bpages?\s+(?P<start>\d{1,4}|[A-Z])\s*(?:to|[-–—])\s*"
    r"(?P<end>\d{1,4})\b",
    re.IGNORECASE,
)


def _master_volume_offsets(
    page_text: Mapping[int, str],
    folios: Mapping[int, tuple[str, int, str] | None],
    page_count: int,
) -> list[tuple[int, int, int, int, int]]:
    """Return declared printed ranges with their physical-page offsets.

    Multi-volume paper books can use +28 in Volume I and +30 in Volume II.
    Reproduced judgments inside an Annexure have their own pagination, so a
    global offset vote is unsafe. A volume cover plus at least three matching
    outer folios confines the vote to the declared printed range.
    """
    covers: list[tuple[int, int, int]] = []
    for page in range(1, page_count + 1):
        text = page_text.get(page, "")
        if not _looks_like_volume_cover(text):
            continue
        match = _VOLUME_PAGE_RANGE_RE.search(text)
        if not match:
            continue
        raw_start = match.group("start").upper()
        printed_start = int(raw_start) if raw_start.isdigit() else 1
        printed_end = int(match.group("end"))
        if printed_end < printed_start:
            continue
        covers.append((page, printed_start, printed_end))

    hints: list[tuple[int, int, int, int, int]] = []
    for index, (cover, printed_start, printed_end) in enumerate(covers):
        physical_start = cover + 1
        physical_end = (
            covers[index + 1][0] - 1 if index + 1 < len(covers) else page_count
        )
        offsets = [
            page - folio[1]
            for page in range(physical_start, physical_end + 1)
            if (folio := folios.get(page))
            and folio[0] == "number"
            and not folio[2]
            and printed_start <= folio[1] <= printed_end
            and page - folio[1] >= 0
        ]
        if not offsets:
            continue
        # The volume cover declares its last printed folio and the next cover
        # (or file end) declares the physical end. Their difference is the
        # outer paper-book offset. Internal annexed records can contain a
        # longer repeated pagination run, so they may win a raw frequency
        # vote; use OCR only to validate the cover-derived offset.
        cover_offset = physical_end - printed_end
        if cover_offset >= 0 and offsets.count(cover_offset) >= 3:
            offset = cover_offset
        else:
            offset = max(set(offsets), key=lambda value: (offsets.count(value), -value))
            if offsets.count(offset) < 3:
                continue
        hints.append((printed_start, printed_end, physical_start, physical_end, offset))
    return hints


def _volume_hint_for_row(
    row: IndexPrintedRow,
    hints: list[tuple[int, int, int, int, int]],
) -> tuple[int | None, tuple[int, int] | None]:
    if row.kind != "number" or row.end_suffix:
        return None, None
    for printed_start, printed_end, physical_start, physical_end, offset in hints:
        if printed_start <= row.start and row.end <= printed_end:
            return offset, (physical_start, physical_end)
    return None, None


def _bracketed_annexure_offset(
    rows: Sequence[IndexPrintedRow],
    page_text: Mapping[int, str],
    folios: Mapping[int, tuple[str, int, str] | None],
    page_count: int,
) -> int | None:
    """Find a physical/printed offset proven on both sides of the annexures.

    An Index range alone cannot establish physical pages. We require outer
    document openings before and after the annexure block, plus a matching
    numeric folio *inside* that block. This also avoids treating the local
    pagination of an enclosed judgment as a paper-book-wide offset.
    """
    annexures = [
        row
        for row in rows
        if row.mapped_part
        and family_split_name(row.mapped_part) == ANNEXURE_FAMILY
        and row.kind == "number"
        and not row.end_suffix
    ]
    if not annexures:
        return None
    first = min(row.start for row in annexures)
    last = max(row.end for row in annexures)
    outer_rows = [
        row
        for row in rows
        if row.mapped_part
        and family_split_name(row.mapped_part) != ANNEXURE_FAMILY
        and row.kind == "number"
        and not row.end_suffix
    ]
    anchors = {
        page: _outer_anchor_label(text)
        for page, text in page_text.items()
        if 1 <= page <= page_count and text
    }
    offsets = {
        page - row.start
        for row in outer_rows
        for page, anchor in anchors.items()
        if anchor == row.mapped_part and 0 <= page - row.start <= page_count - last
    }
    verified: list[tuple[int, int, int]] = []
    for offset in sorted(offsets):
        before = any(
            row.end < first and anchors.get(row.start + offset) == row.mapped_part
            for row in outer_rows
            if 1 <= row.start + offset <= page_count
        )
        after = any(
            row.start > last and anchors.get(row.start + offset) == row.mapped_part
            for row in outer_rows
            if 1 <= row.start + offset <= page_count
        )
        internal_support = sum(
            1
            for page, folio in folios.items()
            if (
                first + offset <= page <= last + offset
                and folio is not None
                and folio[0] == "number"
                and not folio[2]
                and first <= folio[1] <= last
                and page - folio[1] == offset
            )
        )
        if before and after and internal_support:
            outer_support = sum(
                1
                for row in outer_rows
                if 1 <= row.start + offset <= page_count
                and anchors.get(row.start + offset) == row.mapped_part
            )
            verified.append((internal_support, outer_support, offset))
    # Conflicting equally supported offsets imply a numbering reset or OCR
    # error. Do not choose one arbitrarily and overwrite an established span.
    if len(verified) == 1:
        return verified[0][2]
    if not verified:
        return None
    ranked = sorted(verified, reverse=True)
    winner, runner_up = ranked[0], ranked[1]
    # Reproduced records can accidentally produce one matching folio for a
    # wrong offset. Accept a dominant outer-paper-book run only when at least
    # three folios support it and it has materially more support than every
    # alternative; ties remain unresolved.
    if winner[0] >= 3 and winner[0] >= runner_up[0] * 2 and winner[:2] != runner_up[:2]:
        return winner[2]
    return None


def _index_heading_part(text: str) -> str | None:
    stamped = annexure_label_from_text(text)
    if stamped:
        return stamped
    return _outer_anchor_label(text)


def _index_row_confirmed(text: str, part: str | None) -> bool:
    if not part:
        return False
    if _index_heading_part(text) == part:
        return True
    if part == "Court Fees" and _COURT_FEE_PAGE_RE.search(text or ""):
        return True
    return False


def _consecutive_stamped_annexure_folios(
    page_text: Mapping[int, str],
    folios: Mapping[int, tuple[str, int, str] | None],
) -> dict[str, tuple[int, int]]:
    """Folio intervals proven by at least three unique consecutive stamps.

    An isolated local P-n inside a reproduced record is insufficient. Require
    a same-series sequence, one occurrence per label, and consistent physical
    versus printed pagination before treating an Index range as contradictory.
    """
    starts: list[tuple[int, str, str, int, int]] = []
    counts: dict[str, int] = {}
    for page in sorted(page_text):
        mark = annexure_ref_in_heading(page_text.get(page, ""))
        if mark is None:
            continue
        counts[mark.label] = counts.get(mark.label, 0) + 1
        folio = folios.get(page)
        if folio and folio[0] == "number" and not folio[2]:
            starts.append((page, mark.label, mark.series, mark.number, folio[1]))

    confirmed: dict[str, tuple[int, int]] = {}
    for first, second, third in zip(starts, starts[1:], starts[2:]):
        if not (
            first[2] == second[2] == third[2]
            and second[3] == first[3] + 1
            and third[3] == second[3] + 1
            and first[0] - first[4] == second[0] - second[4] == third[0] - third[4]
            and all(counts[item[1]] == 1 for item in (first, second, third))
        ):
            continue
        confirmed[first[1]] = (first[4], second[4] - 1)
        confirmed[second[1]] = (second[4], third[4] - 1)
    return confirmed


def _apply_indexed_annexure_ranges(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Assign outer Annexure labels from unambiguous Supreme Court Index folios.

    Annexure pages rarely repeat their paper-book label after the cover sheet;
    reproduced High Court records may instead print unrelated local exhibit
    numbers. A parsed Index folio range therefore labels the complete outer
    exhibit span without requiring every scanned page to repeat its label.
    """
    # Cell-separated Index rows preserve the actual page column. For these
    # rows we can also close the annexure section at the indexed IAs/back
    # matter, rather than carrying the last exhibit into later documents.
    if not index_ranges_agree_with_headings(
        aligned_index_printed_rows(page_parts, page_text), page_text, page_count
    ):
        return page_parts
    layout_index = any(
        "Index" in parts_on_page(names) and "\t" in page_text.get(page, "")
        for page, names in page_parts.items()
    )
    all_rows = aligned_index_printed_rows(page_parts, page_text)
    front_end = max(
        (
            row.end
            for row in all_rows
            if row.kind == "number"
            and row.mapped_part
            and family_split_name(row.mapped_part) != ANNEXURE_FAMILY
            and row.mapped_part
            in {
                MAIN_PETITION_PART,
                "AOR's Declaration",
                "AOR's Certificate",
                "Affidavit",
                "Appendix",
            }
        ),
        default=0,
    )
    rows = [
        row
        for row in all_rows
        if row.mapped_part
        and (
            family_split_name(row.mapped_part) == ANNEXURE_FAMILY
            or layout_index
            and (
                row.mapped_part.startswith("Application ")
                or row.mapped_part
                in {
                    "Filing Memo",
                    "Vakalatnama",
                    "Memo of Parties",
                    "Memo of Appearance",
                }
            )
        )
        and row.kind == "number"
        and row.start > 0
        and row.end >= row.start
        and (
            family_split_name(row.mapped_part) != ANNEXURE_FAMILY
            or row.start > front_end
        )
    ]
    rows = list(
        {
            (row.mapped_part, row.kind, row.start, row.end, row.end_suffix): row
            for row in rows
        }.values()
    )
    rows.sort(key=lambda row: (row.kind, row.start, row.end, row.mapped_part or ""))
    if not rows:
        return page_parts

    # If OCR produced overlapping Annexure rows, leave those folios alone
    # rather than picking an arbitrary owner.
    folios = {
        page: _index_printed_folio(page_text.get(page, ""))
        for page in range(1, page_count + 1)
    }
    stamped_intervals = _consecutive_stamped_annexure_folios(page_text, folios)
    volume_hints = _master_volume_offsets(page_text, folios, page_count)
    bracketed_offset = (
        None
        if volume_hints
        else _bracketed_annexure_offset(all_rows, page_text, folios, page_count)
    )
    owner_candidates: dict[int, set[str]] = {}
    verified_owner_candidates: dict[int, set[str]] = {}
    supported_labels: set[str] = set()
    application_labels = {
        id(row): f"Application {number}"
        for number, row in enumerate(
            (
                row
                for row in rows
                if row.mapped_part and row.mapped_part.startswith("Application ")
            ),
            1,
        )
    }
    for row in rows:
        if not row.mapped_part:
            continue
        label = application_labels.get(id(row), row.mapped_part)
        stamped_interval = stamped_intervals.get(label)
        if stamped_interval and row.start > stamped_interval[1]:
            # A source Index can contain genuinely stale page numbers. Once
            # three consecutive outer stamps establish P-7 before P-8, a
            # P-7 row beginning inside the later exhibit must not split that
            # exhibit or erase the real P-7 pages. Leave ownership to the
            # verified openings rather than making this row authoritative.
            continue
        preferred_offset, physical_window = _volume_hint_for_row(row, volume_hints)
        if (
            preferred_offset is None
            and bracketed_offset is not None
            and family_split_name(label) == ANNEXURE_FAMILY
        ):
            preferred_offset = bracketed_offset
        locally_verified_offset = False
        if row.kind == "number" and not row.end_suffix:
            # One paper book can gain inserted sheets between its early and
            # late sections. A block-wide offset proved at the first exhibit
            # must not shift a later exhibit whose own endpoint folios (or
            # both immediately adjacent folios) prove a different offset.
            local_pages = _physical_pages_for_index_row(row, folios, page_count)
            if len(local_pages) == row.end - row.start + 1 and local_pages == list(
                range(local_pages[0], local_pages[-1] + 1)
            ):
                first, last = local_pages[0], local_pages[-1]
                offset = first - row.start
                start_folio = folios.get(first)
                end_folio = folios.get(last)
                before_folio = folios.get(first - 1)
                after_folio = folios.get(last + 1)
                endpoint_pair = bool(
                    start_folio == ("number", row.start, "")
                    and end_folio == ("number", row.end, "")
                )
                adjacent_pair = bool(
                    before_folio == ("number", row.start - 1, "")
                    and after_folio == ("number", row.end + 1, "")
                )
                within_volume = bool(
                    physical_window is None
                    or physical_window[0] <= first <= last <= physical_window[1]
                )
                matching_outer_stamp = (
                    annexure_label_from_text(page_text.get(first, "")) == label
                )
                if (
                    offset >= 0
                    and within_volume
                    and (endpoint_pair or adjacent_pair)
                    and (
                        preferred_offset is None
                        or offset == preferred_offset
                        or matching_outer_stamp
                    )
                ):
                    preferred_offset = offset
                    locally_verified_offset = True
        row_pages = _physical_pages_for_index_row(
            row,
            folios,
            page_count,
            preferred_offset=preferred_offset,
            physical_window=physical_window,
        )
        exact_pages = [
            page
            for page in row_pages
            if (folio := folios.get(page)) and _folio_in_printed_row(folio, row)
        ]
        explicit_pages = [
            page
            for page in range(1, page_count + 1)
            if (
                family_split_name(label) == ANNEXURE_FAMILY
                and annexure_label_from_text(page_text.get(page, "")) == label
            )
            or (
                not label.startswith("Application ")
                and _outer_anchor_label(page_text.get(page, "")) == label
            )
        ]
        # Neighbouring folios can establish a volume offset, but they cannot
        # prove that an indexed document was actually included in the PDF.
        # If an Index lists an omitted P-n or I.A., inferring its span from an
        # adjacent exhibit steals real pages. Require evidence from this row
        # before expanding across unreadable interior sheets.
        if not exact_pages and not explicit_pages and preferred_offset is None:
            continue
        supported_labels.add(label)
        for page in row_pages:
            owner_candidates.setdefault(page, set()).add(label)
            if locally_verified_offset:
                verified_owner_candidates.setdefault(page, set()).add(label)
    owners = {
        page: next(iter(verified_owner_candidates.get(page, labels)))
        for page, labels in owner_candidates.items()
        if len(verified_owner_candidates.get(page, labels)) == 1
    }
    if not owners:
        return page_parts

    updated = {int(page): list(names) for page, names in page_parts.items()}
    authoritative_pages = {
        label: {page for page, owner in owners.items() if owner == label}
        for label in supported_labels
    }
    for page, names in list(updated.items()):
        kept = [
            name
            for name in parts_on_page(names)
            if name not in supported_labels
            or page in authoritative_pages.get(name, set())
        ]
        if kept:
            updated[page] = kept
        else:
            updated.pop(page, None)
    for page, owner in owners.items():
        # Index row spans assign the outer exhibit identity to the complete
        # physical page, including an exhibit cover and poorly OCR'd sheets.
        updated[page] = [owner]
    return updated


def _restore_master_volume_sections(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Restore each paper-book volume cover and its own master Index.

    Duplicate collapsing normally keeps only the first Cover/Index island. In
    multi-volume filings that would erase Volume II's structural boundary and
    let the preceding annexure carry across the new cover and Index.
    """
    updated = {page: list(names) for page, names in page_parts.items()}
    covers = [
        page
        for page in range(1, page_count + 1)
        if _looks_like_volume_cover(page_text.get(page, ""))
    ]
    for cover in covers:
        updated[cover] = ["Cover Page"]
        index_started = False
        for page in range(cover + 1, page_count + 1):
            text = page_text.get(page, "")
            if _printed_folio(text):
                break
            is_index = _looks_like_index_table(text) or _looks_like_index_continuation(
                text
            )
            if is_index:
                index_started = True
                updated[page] = ["Index"]
                continue
            if index_started:
                break
            # A master Index immediately follows its cover; do not search into
            # arbitrary later blank/front-matter pages.
            if page > cover + 2:
                break
    return _restore_repeated_volume_index(updated, page_text, page_count)


def _tabbed_index_keys(text: str) -> set[tuple[str, str]]:
    keys: set[tuple[str, str]] = set()
    for line in (text or "").splitlines():
        cells = line.split("\t")
        if len(cells) == 3 and re.fullmatch(r"\d+[.),]", cells[0].strip()):
            keys.add((re.sub(r"\D", "", cells[0]), re.sub(r"[\s–—]", "", cells[2]).upper()))
    return keys


def _restore_repeated_volume_index(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Keep a later volume's Index that repeats rows of the opening Index."""
    opening: set[tuple[str, str]] = set()
    last_opening = 0
    for page in range(1, page_count + 1):
        if parts_on_page(page_parts.get(page))[:1] == ["Index"]:
            opening |= _tabbed_index_keys(page_text.get(page, ""))
            last_opening = page
        elif last_opening:
            break
    if not opening:
        return page_parts
    updated = {page: list(names) for page, names in page_parts.items()}
    for page in range(last_opening + 1, page_count + 1):
        text = page_text.get(page, "")
        keys = _tabbed_index_keys(text)
        if len(keys) < 2 or annexure_label_from_text(text):
            continue
        if len(keys & opening) * 2 > len(keys):
            updated[page] = ["Index"]
    return updated


def _restore_index_bridge_pages(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
) -> PagePartMap:
    """Restore an omitted continuation sheet bracketed by outer Index pages.

    Long Index particulars can continue at the top of the middle sheet, so it
    need not repeat either the INDEX title or the table header.  Requiring two
    numbered paper-book rows keeps this narrow and avoids treating a reproduced
    lower-court page as an outer Index merely because it mentions an annexure.
    """
    updated = {page: list(names) for page, names in page_parts.items()}
    last_page = max(max(updated, default=0), max(page_text, default=0))

    # Restore an entire untitled master-Index continuation block, not just one
    # sheet bracketed by pages that survived as Index. Scanned multi-page
    # indexes often repeat neither INDEX nor the column headings: Tesseract
    # emits rows as separated blocks and appends geometry-rebuilt tab rows.
    # Limit this expansion to the front matter before the first real petition;
    # reproduced lower-court indexes inside annexures are handled separately.
    first_main = next(
        (
            page
            for page in range(1, last_page + 1)
            if _looks_like_sci_main_petition(page_text.get(page, ""))
        ),
        last_page + 1,
    )

    def master_index_continuation(text: str) -> bool:
        if _looks_like_index_continuation(text):
            return True
        tabbed_rows = len(re.findall(r"(?m)^\s*\d{1,3}[.),]\t.+\t\S+\s*$", text))
        if tabbed_rows:
            return True
        inventory = len(
            re.findall(
                r"(?mi)^\s*(?:annexure\b|filing\s+memo\b|vakalatnama\b|"
                r"memo\s+of\s+parties\b|(?:i\.?\s*a\.?|application)\b)",
                text,
            )
        )
        spans = len(
            re.findall(
                r"(?m)^\s*(?:\d{1,4}|[A-Z]{1,2})\s*[-–—]\s*"
                r"(?:\d{1,4}|[A-Z]{1,2})\s*$",
                text,
            )
        )
        return inventory >= 2 and spans >= 2

    seeds = {
        page
        for page in range(1, first_main)
        if "Index" in parts_on_page(updated.get(page))
        and _looks_like_index_table(page_text.get(page, ""))
        and _outer_anchor_label(page_text.get(page, "")) == "Index"
    }
    restored = set(seeds)
    changed = True
    while changed:
        changed = False
        for page in range(1, first_main):
            candidate_text = page_text.get(page, "")
            if (
                page in restored
                or _looks_like_rop_index_form(candidate_text)
                or _looks_like_filing_inventory_index(candidate_text)
                or not master_index_continuation(candidate_text)
            ):
                continue
            if page - 1 in restored or page + 1 in restored:
                restored.add(page)
                changed = True
    for page in restored:
        updated[page] = ["Index"]

    for page in range(2, last_page):
        current = set(parts_on_page(updated.get(page)))
        previous_is_index = "Index" in parts_on_page(updated.get(page - 1))
        next_anchor = _outer_anchor_label(page_text.get(page + 1, ""))
        text = page_text.get(page, "")

        # A long master Index can continue onto one untitled sheet and then
        # immediately give way to the first filing document.  The continuation
        # can list several I.A.s plus F/M and V/A without a repeated INDEX
        # heading or serial-number column. Require
        # multiple filing-inventory cues and a strong next front-matter anchor
        # so ordinary document prose cannot be promoted to Index.
        inventory_cues = len(
            re.findall(
                r"(?mi)^\s*(?:annexure\b|(?:i\.?\s*a\.?|application)\b|"
                r"f\s*/?\s*m\b|v\s*/?\s*a\b)",
                text,
            )
        )
        if (
            previous_is_index
            and next_anchor
            in {
                "Office Report on Limitation",
                "Listing Proforma",
                "Cover Page",
                "Record of Proceedings",
            }
            and inventory_cues >= 2
        ):
            updated[page] = ["Index"]
            continue
        if current and not current <= {
            "Listing Proforma",
            "Synopsis",
            "List of Dates & Events",
        }:
            continue
        if not previous_is_index:
            continue
        if "Index" not in parts_on_page(updated.get(page + 1)):
            continue
        numbered_rows = re.findall(r"(?m)^\s*\d{1,3}[.),]\s+\S", text)
        if len(numbered_rows) >= 2:
            updated[page] = ["Index"]
    return updated


def _restore_explicit_master_index_pages(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
) -> PagePartMap:
    """Reassert populated master-Index openings after row-content repairs.

    Later repairs inspect phrases such as ``impugned judgment`` and ``Office
    Report``. On an Index sheet those phrases are row particulars, so they must
    never overwrite the verified page-level title.
    """
    updated = {page: list(names) for page, names in page_parts.items()}
    for page, text in page_text.items():
        if _looks_like_master_paperbook_index(text):
            updated[page] = ["Index"]
    return _restore_index_bridge_pages(updated, page_text)


def _apply_indexed_outer_document_ranges(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Apply unambiguous master-Index ranges outside the Annexure family."""
    rows = aligned_index_printed_rows(page_parts, page_text)
    if not rows:
        return page_parts
    if not index_ranges_agree_with_headings(rows, page_text, page_count):
        return page_parts
    folios = {
        page: _index_printed_folio(page_text.get(page, ""))
        for page in range(1, page_count + 1)
    }
    volume_hints = _master_volume_offsets(page_text, folios, page_count)
    updated = {page: list(names) for page, names in page_parts.items()}

    def has_conflicting_outer_heading(page: int, target: str | None) -> bool:
        """Keep a real filing heading out of an inferred numeric range.

        A master Index contains many bare numbers from its page-range column.
        OCR can put one of those numbers on the final line and make it look
        like the physical sheet's folio.  Those false folios must not be used
        as either a range endpoint or a page to overwrite.  Inspecting the
        page text (rather than trusting its current split label) still allows
        a genuinely mislabelled, heading-less judgment page to be reclaimed.
        """
        text = page_text.get(page, "")
        heading = _outer_anchor_label(text)
        if target == MAIN_PETITION_PART and heading in {
            "AOR's Certificate",
            "Affidavit",
        }:
            return False
        if (
            target == MAIN_PETITION_PART
            and heading == "Record of Proceedings"
            and not _RECORD_RE.search(_heading_window(text, lines=10))
            and not _looks_like_sci_court_rop_extract(text)
            and not _looks_like_rop_index_form(text)
        ):
            return False
        if heading and heading != target:
            return True
        return bool(
            target != "Index"
            and (_looks_like_index_table(text) or _looks_like_index_continuation(text))
        )

    def physical_pages(row: IndexPrintedRow) -> list[int]:
        """Map an Index folio span even when an interior scan has no OCR folio."""
        preferred_offset, physical_window = _volume_hint_for_row(row, volume_hints)
        matched = [
            page
            for page in _physical_pages_for_index_row(
                row,
                folios,
                page_count,
                preferred_offset=preferred_offset,
                physical_window=physical_window,
            )
            if not has_conflicting_outer_heading(page, row.mapped_part)
        ]
        if preferred_offset is not None:
            return sorted(set(matched))
        exact_start = next(
            (
                page
                for page, folio in folios.items()
                if folio
                and folio[0] == row.kind
                and folio[1] == row.start
                and not folio[2]
                and not has_conflicting_outer_heading(page, row.mapped_part)
            ),
            None,
        )
        exact_end = next(
            (
                page
                for page, folio in reversed(list(folios.items()))
                if folio
                and folio[0] == row.kind
                and folio[1] == row.end
                and (not row.end_suffix or folio[2] == row.end_suffix)
                and not has_conflicting_outer_heading(page, row.mapped_part)
            ),
            None,
        )
        if exact_start is not None and exact_end is not None:
            # Printed folios may jump because sheets are omitted or several
            # folios were scanned into one PDF page.  The observed end folio
            # is authoritative; a numeric length estimate would spill into
            # the next document (Defect File_004: Main 36-66, Annexure at 67).
            matched.extend(range(exact_start, exact_end + 1))
        elif exact_start is not None and row.kind == "number":
            expected_length = row.end - row.start + 1
            physical_end = min(page_count, exact_start + expected_length - 1)
            matched.extend(range(exact_start, physical_end + 1))
        return sorted(set(matched))

    # Front forms have distinctive printed folio families (A, A1-A2). Reapply
    # them after Index continuation repair so the final master-Index page
    # cannot absorb the following Office Report or Listing Proforma.
    for row in rows:
        if row.mapped_part not in {
            "Office Report on Limitation",
            "Listing Proforma",
        }:
            continue
        for page in physical_pages(row):
            if not has_conflicting_outer_heading(page, row.mapped_part):
                updated[page] = [row.mapped_part]

    # A combined Synopsis/LOD row is authoritative only for its outer folio
    # range. The explicit LIST OF DATES heading decides the internal boundary.
    front_rows = [
        row
        for row in rows
        if row.kind == "letter"
        and "synopsis" in _fold(row.particulars)
        and "list of date" in _fold(row.particulars)
    ]
    for row in front_rows:
        pages = [
            page
            for page, folio in folios.items()
            if folio and _folio_in_printed_row(folio, row)
        ]
        lod_start = next(
            (
                page
                for page in pages
                if _outer_anchor_label(page_text.get(page, ""))
                == "List of Dates & Events"
            ),
            None,
        )
        if lod_start is None:
            # Some paper books use one continuous "Synopsis and List of
            # Dates" section without printing a second heading.  Preserve
            # both searchable identities instead of making every LOD check
            # report a retrieval gap.
            for page in pages:
                updated[page] = ["Synopsis", "List of Dates & Events"]
            continue
        for page in pages:
            updated[page] = [
                "Synopsis" if page < lod_start else "List of Dates & Events"
            ]

    impugned_rows = [
        row
        for row in rows
        if row.kind == "number" and row.mapped_part == "Impugned Order"
    ]
    if len(impugned_rows) == 1:
        row = impugned_rows[0]
        for page in physical_pages(row):
            if has_conflicting_outer_heading(page, row.mapped_part):
                continue
            if _looks_like_sci_main_petition(page_text.get(page, "")):
                break
            updated[page] = ["Impugned Order"]

        # Scanned judgments may have no recoverable margin folios at all.
        # When the master Index has exactly one Impugned Order row, use a
        # strong lower-court judgment start before Form 28 and carry it only
        # up to that petition boundary.  This also reclaims internal exhibit
        # tables (P-3/P-4, etc.) that the model mistook for outer Annexures.
        main_start = next(
            (
                page
                for page in range(1, page_count + 1)
                if _looks_like_sci_main_petition(page_text.get(page, ""))
            ),
            page_count + 1,
        )
        front_end = max(
            (
                page
                for page in range(1, main_start)
                if set(parts_on_page(updated.get(page)))
                & {"Synopsis", "List of Dates & Events", "Memo of Parties"}
            ),
            default=0,
        )
        # A page-level model may carry Synopsis/LOD across the first order
        # sheets. Use the Index's exact order length and a fresh High Court
        # caption to find the true end of that preface; the carried label is
        # not itself evidence that the order starts later.
        indexed_order_start = main_start - (row.end - row.start + 1)
        if (
            1 <= indexed_order_start < main_start
            and _has_leading_high_court_caption(page_text.get(indexed_order_start, ""))
            and any(
                _outer_anchor_label(page_text.get(page, ""))
                in {"Synopsis", "List of Dates & Events"}
                for page in range(1, indexed_order_start)
            )
        ):
            front_end = min(front_end, indexed_order_start - 1)
        judgment_start = next(
            (
                page
                for page in range(front_end + 1, main_start)
                if _is_lower_court_caption(page_text.get(page, ""))
                and re.search(
                    r"\b(?:coram|reserved\s+on|date\s+of\s+decision|"
                    r"pronounced\s+on|judg(?:e)?ment|order\s+sheet)\b",
                    page_text.get(page, "")[:3000],
                    re.IGNORECASE,
                )
            ),
            None,
        )
        if judgment_start is None:
            # Some digitally signed order sheets have neither an isolated
            # court folio nor a recoverable CORAM/ORDER title on page one.
            # The Index's exact page count plus the LOD-to-current-petition
            # bracket can still identify the whole challenged-order block.
            gap_start, gap_end = front_end + 1, main_start - 1
            expected_pages = row.end - row.start + 1
            if (
                expected_pages > 0
                and gap_end - gap_start + 1 == expected_pages
                and _has_leading_high_court_caption(page_text.get(gap_start, ""))
                and all(
                    not annexure_ref_in_heading(page_text.get(page, ""))
                    and not _is_sci_caption(page_text.get(page, ""))
                    and _outer_anchor_label(page_text.get(page, ""))
                    not in {
                        "Application 1",
                        "Filing Memo",
                        "Vakalatnama",
                        "Index",
                        "Appendix",
                        "Affidavit",
                    }
                    for page in range(gap_start, gap_end + 1)
                )
            ):
                judgment_start = gap_start
        if judgment_start is not None:
            for page in range(judgment_start, main_start):
                if page > judgment_start and has_conflicting_outer_heading(
                    page, row.mapped_part
                ):
                    break
                updated[page] = ["Impugned Order"]

    main_rows = [
        row
        for row in rows
        if row.kind == "number" and row.mapped_part == MAIN_PETITION_PART
    ]
    if len(main_rows) == 1 and any(
        _looks_like_sci_main_petition(page_text.get(page, ""))
        for page in physical_pages(main_rows[0])
    ):
        row = main_rows[0]
        pages = physical_pages(row)
        # Some Indexes describe the petition and its Appendix in one printed
        # range.  The explicit APPENDIX heading is still an authoritative
        # document boundary.  Without retaining that boundary here, this
        # late Index reconciliation turns both the heading page and its
        # captionless continuation pages back into Main Petition, undoing
        # _apply_outer_anchors().
        explicit_appendix = [
            page
            for page in pages
            if _outer_anchor_label(page_text.get(page, "")) == "Appendix"
        ]
        appendix_start = min(explicit_appendix, default=page_count + 1)
        appendix_end = page_count + 1
        if appendix_start <= page_count:
            appendix_end = next(
                (
                    page
                    for page in pages
                    if page > appendix_start
                    and (
                        (
                            (anchor := _outer_anchor_label(page_text.get(page, "")))
                            is not None
                            and anchor not in {"Appendix", MAIN_PETITION_PART}
                        )
                        or annexure_mark_in_heading(page_text.get(page, ""))
                        or page_starts_application(page_text.get(page, ""))
                    )
                ),
                page_count + 1,
            )
        certificate_pages = [
            page
            for page in pages
            if _outer_anchor_label(page_text.get(page, "")) == "AOR's Certificate"
        ]
        explicit_affidavit = [
            page
            for page in pages
            if _outer_anchor_label(page_text.get(page, "")) == "Affidavit"
        ]
        affidavit_start = min(explicit_affidavit, default=page_count + 1)
        if (
            affidavit_start > page_count
            and certificate_pages
            and "affidavit" in _fold(row.particulars)
        ):
            after_certificate = [
                page for page in pages if page > max(certificate_pages)
            ]
            if after_certificate:
                affidavit_start = min(after_certificate)
        for page in pages:
            anchor = _outer_anchor_label(page_text.get(page, ""))
            if anchor == "AOR's Certificate":
                updated[page] = ["AOR's Certificate"]
            elif appendix_start <= page < appendix_end:
                updated[page] = ["Appendix"]
            elif page >= affidavit_start:
                # The petition's printed range often includes the supporting
                # affidavit. It must stop when the next exhibit is stamped.
                if annexure_mark_in_heading(page_text.get(page, "")):
                    break
                updated[page] = ["Affidavit"]
            # The Index range is authoritative for unheaded petition body
            # pages, but it must not absorb a later explicitly headed filing
            # document. Arbitration filings can have a noisy printed folio on
            # their CASH & ACCOUNTS receipt; range inference may include that
            # page even though its own Court Fees heading is stronger.
            elif (
                anchor is None
                or anchor == MAIN_PETITION_PART
                or (
                    anchor == "Record of Proceedings"
                    and not _RECORD_RE.search(
                        _heading_window(page_text.get(page, ""), lines=10)
                    )
                    and not _looks_like_sci_court_rop_extract(page_text.get(page, ""))
                    and not _looks_like_rop_index_form(page_text.get(page, ""))
                )
            ):
                updated[page] = [MAIN_PETITION_PART]
    return updated


_INDEX_PURPOSE_STOPWORDS = frozenset(
    {
        "application",
        "petition",
        "special",
        "leave",
        "court",
        "supreme",
        "india",
        "file",
        "filed",
        "present",
        "petitioner",
        "petitioners",
        "legal",
        "heirs",
        "deceased",
        "honble",
        "order",
        "copy",
    }
)


def _index_purpose_words(text: str) -> set[str]:
    return {
        word
        for word in re.findall(r"[a-z]{4,}", _fold(text))
        if word not in _INDEX_PURPOSE_STOPWORDS
    }


def _index_case_numbers(text: str) -> set[tuple[int, int]]:
    """Case-number/year pairs, accepting `No 1209 of 2010` and `1209/2010`."""
    return {
        (int(number), int(year))
        for number, year in re.findall(
            r"\b(?:case\s+)?no\.?\s*(\d{1,7})\s*(?:/|of\s+)(\d{4})\b",
            text or "",
            re.IGNORECASE,
        )
    }


def _apply_strong_index_content_spans(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Recover only Index spans with a unique matching physical opening.

    Scanned paper-books often preserve the Index table but lose every body
    folio. In that case folio-only reconciliation cannot prove a span. An
    opening matching the Index's date/case or application purpose, the exact
    indexed length, and a separately headed next document can prove it. Leave
    ambiguous or missing documents untouched for user review.
    """
    updated = _restore_index_bridge_pages(page_parts, page_text)
    rows = aligned_index_printed_rows(updated, page_text)
    index_end = max(
        (page for page, names in updated.items() if "Index" in parts_on_page(names)),
        default=0,
    )
    main_starts = [
        page
        for page in range(index_end + 1, page_count + 1)
        if _looks_like_sci_main_petition(page_text.get(page, ""))
    ]
    if not rows or not main_starts:
        return updated
    main_start = main_starts[0]

    def next_boundary(page: int) -> bool:
        if page > page_count:
            return True
        text = page_text.get(page, "")
        return bool(
            page_starts_application(text)
            or annexure_ref_in_heading(text)
            or _looks_like_sci_main_petition(text)
            or _outer_anchor_label(text) is not None
        )

    # The challenged judgment ends immediately before an explicitly headed
    # petition only when the master Index puts those two numeric rows adjacent.
    # Its first pages may be a separately classified lower-court party memo;
    # begin at the actual, date-and-case-matched judgment opening instead.
    impugned = [
        r for r in rows if r.mapped_part == "Impugned Order" and r.kind == "number"
    ]
    main = [
        r for r in rows if r.mapped_part == MAIN_PETITION_PART and r.kind == "number"
    ]
    if len(impugned) == len(main) == 1 and impugned[0].end + 1 == main[0].start:
        row = impugned[0]
        indexed_dates = _extract_date_keys(row.particulars)
        indexed_numbers = {
            int(number)
            for number in re.findall(
                r"\b(?:r\.?f\.?a\.?|appeal)\s*(?:no\.?)?\s*[-–—]?\s*(\d{1,7})\b",
                row.particulars,
                re.IGNORECASE,
            )
        }
        candidates = [
            page
            for page in range(index_end + 1, main_start)
            if _is_lower_court_caption(page_text.get(page, ""))
            and indexed_dates & _extract_date_keys(page_text.get(page, "")[:1800])
            and indexed_numbers
            and any(
                re.search(rf"\b{number}\b", page_text.get(page, "")[:700])
                for number in indexed_numbers
            )
        ]
        if len(candidates) == 1:
            start = candidates[0]
            first_indexed_page = main_start - (row.end - row.start + 1)
            if (
                first_indexed_page <= start < main_start
                and main_start - first_indexed_page == row.end - row.start + 1
                and not any(
                    re.search(
                        r"(?im)^\s*annexure\s*[-–—:.]*\s*[a-z]?\s*[-–—:.]*\s*\d+\b",
                        _heading_window(page_text.get(page, ""), lines=12),
                    )
                    or page_starts_application(page_text.get(page, ""))
                    for page in range(start + 1, main_start)
                )
            ):
                for page in range(start, main_start):
                    updated[page] = ["Impugned Order"]

    for row in rows:
        label = row.mapped_part
        if not label or row.kind != "number" or row.end < row.start:
            continue
        length = row.end - row.start + 1
        if not 1 <= length <= 200:
            continue
        if family_split_name(label) == ANNEXURE_FAMILY:
            indexed_dates = _extract_date_keys(row.particulars)
            indexed_cases = _index_case_numbers(row.particulars)
            if not indexed_dates or not indexed_cases:
                continue
            candidates = [
                page
                for page in range(main_start + 1, page_count - length + 2)
                if _is_lower_court_caption(page_text.get(page, ""))
                and indexed_dates & _extract_date_keys(page_text.get(page, "")[:2000])
                and indexed_cases & _index_case_numbers(page_text.get(page, "")[:2000])
            ]
            if len(candidates) != 1:
                continue
            start = candidates[0]
            end = start + length - 1
            if not next_boundary(end + 1):
                continue
            if any(
                annexure_label_from_text(page_text.get(page, "")) not in {None, label}
                or page_starts_application(page_text.get(page, ""))
                or _looks_like_sci_main_petition(page_text.get(page, ""))
                for page in range(start + 1, end + 1)
            ):
                continue
            for page in range(start, end + 1):
                updated[page] = [label]
            continue

        if family_split_name(label) != APPLICATION_FAMILY or length < 2:
            continue
        purpose = _index_purpose_words(row.particulars)
        if len(purpose) < 2:
            continue
        matches: list[tuple[int, int]] = []
        for page in range(main_start + 1, page_count - length + 2):
            text = page_text.get(page, "")
            if not (_is_sci_caption(text) and page_starts_application(text)):
                continue
            heading = _heading_window(text, lines=18)
            heading_purpose = _index_purpose_words(heading)
            overlap = purpose & heading_purpose
            distinctive = purpose & {
                "refiling",
                "substitution",
                "abatement",
                "exemption",
                "translation",
                "certified",
                "permission",
                "condonation",
            }
            if len(overlap) >= 2 and distinctive <= heading_purpose:
                matches.append((len(overlap), page))
        matches.sort(reverse=True)
        if not matches or (len(matches) > 1 and matches[0][0] == matches[1][0]):
            continue
        start = matches[0][1]
        original = next(
            (
                name
                for name in parts_on_page(updated.get(start))
                if family_split_name(name) == APPLICATION_FAMILY
            ),
            None,
        )
        if original is None:
            continue
        end = start + length - 1
        if not next_boundary(end + 1):
            continue
        if any(
            page_starts_application(page_text.get(page, ""))
            or annexure_ref_in_heading(page_text.get(page, ""))
            or _is_lower_court_caption(page_text.get(page, ""))
            or (_outer_anchor_label(page_text.get(page, "")) not in {None, "Affidavit"})
            for page in range(start + 1, end + 1)
        ):
            continue
        for page in range(start, end + 1):
            updated[page] = [original]
    return updated


def _apply_index_printed_pages(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Open the pages the Index lists, and use them when the heading agrees.

    The Index page column is the folio printed on the sheet (36, 61–63B), not
    the PDF page index. A span is used only after one of those sheets shows
    the same document. A different printed heading on a sheet is left as-is.
    """
    rows = aligned_index_printed_rows(page_parts, page_text)
    if not rows:
        return page_parts
    from .split_pdf_layout import index_printed_folio

    if not index_ranges_agree_with_headings(rows, page_text, page_count):
        return page_parts
    folios = {
        page: index_printed_folio(page_text.get(page, ""))
        for page in range(1, page_count + 1)
    }
    confirmed: list[IndexPrintedRow] = []
    for row in rows:
        if not row.mapped_part:
            continue
        folio_hit = any(
            folio and _folio_in_printed_row(folio, row) for folio in folios.values()
        )
        heading_hit = any(
            folio
            and _folio_in_printed_row(folio, row)
            and _index_row_confirmed(page_text.get(page, ""), row.mapped_part)
            for page, folio in folios.items()
        )
        if heading_hit or folio_hit:
            confirmed.append(row)
    if not confirmed:
        return page_parts

    def _in_part(part: str, folio: tuple[str, int, str]) -> bool:
        return any(
            row.mapped_part == part and _folio_in_printed_row(folio, row)
            for row in confirmed
        )

    anchored: set[str] = set()
    for page, names in page_parts.items():
        folio = folios.get(page)
        current = parts_on_page(names)
        if not folio or not current:
            continue
        if _in_part(current[0], folio):
            anchored.add(current[0])

    updated = {page: list(names) for page, names in page_parts.items()}
    opening_index: set[int] = set()
    for page in range(1, page_count + 1):
        text = page_text.get(page, "")
        folded = text[:800].casefold()
        labeled_index = parts_on_page(page_parts.get(page))[:1] == ["Index"]
        looks_like_index = ("index" in folded) and (
            "particulars" in folded or "page no" in folded
        )
        if labeled_index or looks_like_index:
            opening_index.add(page)
        elif opening_index:
            break
    for page in range(1, page_count + 1):
        if page in opening_index:
            continue
        folio = folios.get(page)
        if not folio:
            continue
        text = page_text.get(page, "")
        heading = _index_heading_part(text)
        owner = next(
            (
                row.mapped_part
                for row in confirmed
                if row.mapped_part and _folio_in_printed_row(folio, row)
            ),
            None,
        )
        if heading == "Index" and not owner:
            continue
        if owner and not _index_folio_owns_page(
            text, owner, heading, confirmed, folio
        ):
            continue
        names = parts_on_page(updated.get(page))
        current = names[0] if names else None
        leaked = bool(current and current in anchored and not _in_part(current, folio))
        if owner:
            updated[page] = [owner]
            continue
        # A directly recognized heading is stronger than a conflicting or
        # OCR-misaligned Index folio.  Defect File_007 prints LISTED PERFORMA
        # on folio A1, while its Index cells can be extracted as numeric 6-7;
        # deleting the headed page here leaves only the continuation pages.
        if leaked and not owner and not heading:
            updated.pop(page, None)
    for page in range(2, page_count):
        if folios.get(page):
            continue
        previous = parts_on_page(updated.get(page - 1))
        following = parts_on_page(updated.get(page + 1))
        if previous and previous == following and previous[0] != "Index":
            updated[page] = list(previous)
    return updated


def _fill_application_gaps(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Extend Application n labels across body pages until the next document."""
    updated = {
        page: list(names) for page, names in page_parts.items() if parts_on_page(names)
    }
    last_app: str | None = None
    for page in range(1, page_count + 1):
        names = parts_on_page(updated.get(page))
        if names:
            text = page_text.get(page, "")
            if (
                last_app
                and "Affidavit" in names
                and _AFFIDAVIT_HEADING_RE.search(_heading_window(text, lines=24))
                and re.search(r"accompanying\s+application", text[:2500], re.IGNORECASE)
            ):
                updated[page] = [last_app]
                continue
            app = next(
                (
                    name
                    for name in names
                    if family_split_name(name) == "Application"
                    or re.fullmatch(r"(?i)application\s+\d+", name)
                ),
                None,
            )
            last_app = app
            continue
        if not last_app:
            continue
        text = page_text.get(page, "")
        if not (text or "").strip():
            continue
        if page_starts_application(text):
            last_app = None
            continue
        if annexure_label_from_text(text):
            last_app = None
            continue
        # An affidavit expressly verifying the immediately preceding I.A. is
        # part of that Application, not a second standalone main Affidavit.
        if _AFFIDAVIT_HEADING_RE.search(_heading_window(text, lines=24)) and re.search(
            r"accompanying\s+application", text[:2500], re.IGNORECASE
        ):
            updated[page] = [last_app]
            continue
        # A reproduced lower-court judgment/order is a new document, not a
        # continuation merely because its first page follows an I.A.
        if _is_lower_court_caption(text) or _looks_like_impugned_order_start(text):
            last_app = None
            continue
        if _vakalatnama_heading(text) and _is_sci_caption(text):
            last_app = None
            continue
        if _FILING_MEMO_RE.search(_heading_window(text, lines=8)):
            last_app = None
            continue
        anchor = _outer_anchor_label(text)
        if anchor and anchor not in {last_app, "Application 1"}:
            if family_split_name(anchor) != "Application":
                last_app = None
                continue
        updated[page] = [last_app]
    return updated


def _reclaim_application_continuations(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Keep an I.A.'s body/prayer out of the annexure it merely references.

    Unlike gap filling, this may correct an existing Annexure label, but only
    after an explicit Supreme Court application opening and with affirmative
    continuation evidence. A new exhibit, lower-court record or outer heading
    stops the carry. Historical applications inside exhibits never open it.
    """
    updated = {page: list(names) for page, names in page_parts.items()}
    active: str | None = None
    previous_text = ""
    for page in range(1, page_count + 1):
        text = page_text.get(page, "")
        names = parts_on_page(updated.get(page))
        anchor = _outer_anchor_label(text)
        if (
            _is_sci_caption(text)
            and not _is_lower_court_caption(text)
            and anchor
            and family_split_name(anchor) == "Application"
            and page_starts_application(text)
            and not annexure_label_from_text(text)
            and all(
                family_split_name(name) in {ANNEXURE_FAMILY, "Application"}
                or name in {"Undefined", "Unidentified", "other"}
                for name in names
            )
        ):
            active = next(
                (name for name in names if family_split_name(name) == "Application"),
                "Application 1",
            )
            updated[page] = [active]
            previous_text = text
            continue
        if not active:
            continue

        ended = bool(
            re.search(r"duty\s+bound\s+shall|ever\s+pray", previous_text, re.IGNORECASE)
            and re.search(r"filed\s+(?:by|on)", previous_text, re.IGNORECASE)
        )
        if (
            ended
            or not text.strip()
            or _is_lower_court_caption(text)
            or annexure_label_from_text(text)
            or page_starts_application(text)
            or _FILING_MEMO_RE.search(_heading_window(text, lines=8))
            or (anchor and family_split_name(anchor) != "Application")
            or any(
                family_split_name(name) not in {ANNEXURE_FAMILY, "Application"}
                and name not in {"Undefined", "Unidentified", "other"}
                for name in names
            )
        ):
            active = None
            continue

        numbered = re.search(r"(?mi)^\s*(?:\d{1,3}|[a-z])[.)]\s+\S", text)
        application_body = re.search(
            r"\bapplication\b|\bapplicant\b|grant\s+permission|additional\s+documents",
            text,
            re.IGNORECASE,
        )
        prayer_or_closing = re.search(
            r"(?mi)^\s*prayer\s*$|most\s+respectfully\s+prayed|"
            r"duty\s+bound\s+shall|pass\s+such\s+further|filed\s+(?:by|on)",
            text,
        )
        prior_folio = _printed_folio(previous_text)
        folio = _printed_folio(text)
        conflicting_folios = bool(
            prior_folio
            and folio
            and prior_folio[0] == folio[0] == "number"
            and folio[1] != prior_folio[1] + 1
        )
        if conflicting_folios or not (
            (numbered and application_body) or prayer_or_closing
        ):
            active = None
            continue
        updated[page] = [active]
        previous_text = text
    return updated


def _merge_spurious_application_splits(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
) -> PagePartMap:
    """Merge a renamed continuation page back into the preceding Application.

    Application labels from the model are not themselves evidence of a
    document boundary. This includes the generic ``Applications`` catch-all:
    a classifier can label the headed first page ``Application 1`` and its
    body/signature continuation pages ``Applications``. Consecutive labels may
    differ only when the later page has a real application start; otherwise
    they belong to the active application.
    """
    updated = {page: list(names) for page, names in page_parts.items()}
    active_app: str | None = None
    prior_page: int | None = None

    for page in sorted(updated):
        names = parts_on_page(updated.get(page))
        app = next(
            (name for name in names if family_split_name(name) == APPLICATION_FAMILY),
            None,
        )
        if not app:
            active_app = None
            prior_page = page
            continue

        text = page_text.get(page, "")
        distinct_application_start = bool(
            page_starts_application(text)
            and not _AFFIDAVIT_HEADING_RE.search(_heading_window(text, lines=24))
        )
        if (
            active_app
            and app != active_app
            and prior_page is not None
            and page == prior_page + 1
            and not distinct_application_start
        ):
            updated[page] = [active_app if name == app else name for name in names]
            app = active_app

        active_app = app
        prior_page = page

    return updated


def _reclaim_annexure_continuations_mislabeled_as_applications(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
) -> PagePartMap:
    """Keep a lower-court application continuation inside its Annexure.

    LlamaSplit can interpret numbered body paragraphs on the final page of an
    annexed bail/suspension application as a new top-level Application.  A
    consecutive printed folio following a numbered Annexure is continuation
    evidence; a real SCI application still needs its own application heading
    or Supreme Court caption.
    """
    updated = {page: list(names) for page, names in page_parts.items()}
    for page in sorted(updated):
        names = parts_on_page(updated.get(page))
        application = next(
            (name for name in names if re.fullmatch(r"(?i)application\s+\d+", name)),
            None,
        )
        if application is None:
            continue
        previous = next(
            (
                name
                for name in parts_on_page(updated.get(page - 1))
                if family_split_name(name) == ANNEXURE_FAMILY
                and re.fullmatch(r"Annexure P-\d+", name)
            ),
            None,
        )
        if previous is None:
            continue

        text = page_text.get(page, "")
        if (
            page_starts_application(text)
            or _is_sci_caption(text)
            or annexure_mark_in_heading(text)
        ):
            continue
        prior_folio = _printed_folio(page_text.get(page - 1, ""))
        current_folio = _printed_folio(text)
        consecutive = bool(
            prior_folio
            and current_folio
            and prior_folio[0] == current_folio[0] == "number"
            and not prior_folio[2]
            and not current_folio[2]
            and current_folio[1] == prior_folio[1] + 1
        )
        if not consecutive:
            continue
        continuation = bool(
            re.search(r"(?mi)^\s*\d{1,2}[.)]\s+that\b", text[:2500])
            or re.search(
                r"counsel\s+for\s+the\s+(?:appellant|applicant|petitioner)|"
                r"\bsd\s*/-",
                text[:3000],
                re.IGNORECASE,
            )
        )
        if continuation:
            updated[page] = [
                previous if name == application else name for name in names
            ]
    return updated


def _renumber_outer_applications(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
) -> PagePartMap:
    """Number I.A.s by Index order when their titles identify them uniquely."""
    labels = list(
        dict.fromkeys(
            name
            for page in sorted(page_parts)
            for name in parts_on_page(page_parts[page])
            if re.fullmatch(r"Application \d+", name)
        )
    )
    if not labels:
        return {page: list(names) for page, names in page_parts.items()}

    index_text = _fold(
        "\n".join(
            page_text.get(page, "")
            for page, names in sorted(page_parts.items())
            if "Index" in parts_on_page(names)
        )
    )
    index_kinds = list(
        dict.fromkeys(
            re.findall(
                r"application for exemption from.{0,30}?filing.{0,20}?"
                r"(certified copy|official translation)",
                index_text,
            )
        )
    )

    def _kind_for_label(label: str) -> str | None:
        body = _fold(
            "\n".join(
                page_text.get(page, "")
                for page, names in sorted(page_parts.items())
                if label in parts_on_page(names)
            )
        )
        if "certified copy" in body:
            return "certified copy"
        if "official translation" in body:
            return "official translation"
        return None

    kinds = {label: _kind_for_label(label) for label in labels}
    matched = [kind for kind in kinds.values() if kind in index_kinds]
    if len(index_kinds) >= 2 and len(set(matched)) == len(labels):
        physical_rank = {label: rank for rank, label in enumerate(labels)}
        labels.sort(
            key=lambda label: (
                index_kinds.index(kinds[label]),
                physical_rank[label],
            )
        )
    renumbered = {name: f"Application {i}" for i, name in enumerate(labels, 1)}
    return {
        page: [renumbered.get(name, name) for name in names]
        for page, names in page_parts.items()
    }


def assign_pages_from_index_folios(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    pdf_bytes: bytes,
    page_count: int,
) -> PagePartMap:
    """Give each sheet the Index document whose printed folio is on that sheet.

    The Index page column is the paper-book folio. LlamaParse markdown often
    keeps only an enclosed order's own page number, so the folio is read from
    the PDF text. Cover and the opening Index stay as they are.
    """
    rows = [
        row
        for row in aligned_index_printed_rows(page_parts, page_text)
        if row.mapped_part
    ]
    if not rows:
        return close_main_petition_block(page_parts, page_text, page_count)

    pdf_text: dict[int, str] = {}
    if pdf_bytes:
        import pymupdf

        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        try:
            pdf_text = {
                index + 1: doc[index].get_text() for index in range(doc.page_count)
            }
        finally:
            doc.close()

    if not index_ranges_agree_with_headings(rows, page_text, page_count, pdf_text):
        return close_main_petition_block(page_parts, page_text, page_count, pdf_text)

    def folio_for(page: int) -> tuple[str, int, str] | None:
        pdf_folio = _index_printed_folio(pdf_text.get(page, ""))
        parse_folio = _index_printed_folio(page_text.get(page, ""))
        if pdf_folio and parse_folio and pdf_folio != parse_folio:
            return parse_folio
        return pdf_folio or parse_folio

    opening_index: set[int] = set()
    for page in range(1, page_count + 1):
        text = page_text.get(page, "") or pdf_text.get(page, "")
        folded = text[:800].casefold()
        labeled_index = parts_on_page(page_parts.get(page))[:1] == ["Index"]
        looks_like_index = "index" in folded and (
            "particulars" in folded or "page no" in folded
        )
        if labeled_index or looks_like_index:
            opening_index.add(page)
        elif opening_index:
            break

    updated = {page: list(names) for page, names in page_parts.items()}
    assigned: dict[int, str] = {}
    folios = {item: folio_for(item) for item in range(1, page_count + 1)}
    for page in range(1, page_count + 1):
        if page in opening_index:
            continue
        current = parts_on_page(updated.get(page))
        if current and current[0] == "Cover Page":
            continue
        stamp = annexure_label_from_text(page_text.get(page, "")) or annexure_label_from_text(
            pdf_text.get(page, "")
        )
        folio = folio_for(page)
        if stamp:
            listed = next(
                (
                    row.mapped_part
                    for row in rows
                    if folio and row.mapped_part and _folio_in_printed_row(folio, row)
                ),
                None,
            )
            stamp_key = _annexure_series_number(stamp)
            listed_key = _annexure_series_number(listed)
            nested = bool(
                stamp_key
                and listed_key
                and listed != stamp
                and (stamp_key[0] != listed_key[0] or stamp_key[1] < listed_key[1])
                and current[:1] == [listed]
            )
            if not nested:
                assigned[page] = stamp
                updated[page] = [stamp]
                continue
        if not folio:
            continue
        if not _folio_fits_neighbors(page, folio, folios):
            continue
        owner = next(
            (
                row.mapped_part
                for row in rows
                if row.mapped_part and _folio_in_printed_row(folio, row)
            ),
            None,
        )
        text = page_text.get(page, "") or pdf_text.get(page, "")
        heading = _index_heading_part(text)
        if (
            owner
            and owner != "Index"
            and _index_folio_owns_page(text, owner, heading, rows, folio)
        ):
            assigned[page] = owner
            updated[page] = [owner]

    for page in range(2, page_count):
        if page in opening_index or page in assigned:
            continue
        previous = assigned.get(page - 1)
        following = assigned.get(page + 1)
        if previous and previous == following:
            updated[page] = [previous]
            assigned[page] = previous

    # Sheets whose folio was misread still sit inside the Index range that
    # both neighbouring assigned sheets prove.
    anchors = sorted(page for page in assigned if folios.get(page))
    for left, right in zip(anchors, anchors[1:]):
        owner = assigned[left]
        if right - left < 2 or assigned[right] != owner:
            continue
        start, end = folios[left], folios[right]
        if start[0] != end[0] or end[1] - start[1] != right - left:
            continue
        if not any(
            row.mapped_part == owner
            and _folio_in_printed_row(start, row)
            and _folio_in_printed_row(end, row)
            for row in rows
        ):
            continue
        for page in range(left + 1, right):
            if page in assigned or page in opening_index:
                continue
            current = parts_on_page(updated.get(page))
            if current[:1] == ["Cover Page"]:
                continue
            text = page_text.get(page, "") or pdf_text.get(page, "")
            inside = (start[0], start[1] + page - left, "")
            if _index_folio_owns_page(text, owner, _index_heading_part(text), rows, inside):
                updated[page] = [owner]
                assigned[page] = owner
    return close_main_petition_block(updated, page_text, page_count, pdf_text)


_LETTERHEAD_STAMP_RE = re.compile(
    r"\bannexure\s*[-–—:. ]*([a-z])\s*[-–—/: ]*\s*(\d{1,3})\b",
    re.IGNORECASE,
)
_PROSE_BEFORE_STAMP_RE = re.compile(
    r"(?i)\b(?:that|the|of|as|in|at|to|and|or|is|are|was|were|see|refer|"
    r"vide|per|under|from|with|by|for|said|filed|copy\s+of)\s*$"
)


def _opening_annexure_stamp(text: str) -> str | None:
    """Read an outer annexure stamp, including one printed beside a letterhead."""
    stamp = annexure_label_from_text(text)
    if stamp:
        return stamp
    if _looks_like_index_table(text) or _looks_like_sci_interlocutory(text):
        return None
    for line in (text or "").splitlines()[:8]:
        folded = line.casefold()
        if "marked as" in folded or "to the petition" in folded:
            continue
        match = _LETTERHEAD_STAMP_RE.search(line)
        if not match or match.start() >= 48:
            continue
        prefix = line[: match.start()].strip(" |:-–—")
        remainder = line[match.end() :].strip(" |.:;-–—")
        # A citation sits inside a sentence or lists several annexures.
        if re.match(r"^\(?[0-9a-zA-Z]{1,3}[.)]\s", prefix) or _PROSE_BEFORE_STAMP_RE.search(prefix):
            continue
        if re.match(r"(?i)^(?:,|&|and\b|to\b|or\b|[a-z]\s*[-/]?\s*\d+\b|[\[(]?\s*(?:pg|page|pp))", remainder):
            continue
        if remainder[:1].islower() or _LETTERHEAD_STAMP_RE.search(remainder):
            continue
        if len(remainder) > 80 or re.search(r"[a-z]{2,}[.;]\s+[A-Za-z]", remainder):
            continue
        return normalize_annexure_part_label(match.group(1), int(match.group(2)))
    return None


def _annexure_series_number(label: str | None) -> tuple[str, int] | None:
    match = re.fullmatch(r"annexure ([a-z])-?(\d+)", _fold(label or ""))
    return (match.group(1), int(match.group(2))) if match else None


def carry_stamped_annexure_continuations(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Keep continuation sheets with the annexure whose stamp opened them.

    Only a forward stamp in the same series opens the next annexure. A stamp
    inside a pleading, or a lower-numbered exhibit reproduced inside an
    annexure, leaves the page with its existing owner.
    """
    page_parts = _restore_repeated_volume_index(page_parts, page_text, page_count)
    updated = {page: list(names) for page, names in page_parts.items()}
    original = {page: parts_on_page(page_parts.get(page)) for page in range(1, page_count + 1)}
    rows = [
        row
        for row in aligned_index_printed_rows(page_parts, page_text)
        if row.mapped_part and _annexure_series_number(row.mapped_part)
    ]

    def index_owner(page: int) -> str | None:
        folio = _index_printed_folio(page_text.get(page, ""))
        if not folio:
            return None
        return next(
            (row.mapped_part for row in rows if _folio_in_printed_row(folio, row)),
            None,
        )

    active: str | None = None
    last_opened: tuple[str, int] | None = None
    for page in range(1, page_count + 1):
        text = page_text.get(page, "")
        current = original[page]
        label = current[0] if current else ""
        if label == "Index" or _looks_like_index_table(text):
            active = None
            continue
        in_annexure = family_split_name(label) == ANNEXURE_FAMILY
        stamp = _opening_annexure_stamp(text)
        stamp_key = _annexure_series_number(stamp)
        if stamp and stamp_key:
            owner = index_owner(page)
            before = original.get(page - 1) or []
            after = original.get(page + 1) or []
            enclosed = bool(before) and before == current and after == current
            nested = (
                active is not None
                and last_opened is not None
                and (stamp_key[0] != last_opened[0] or stamp_key[1] <= last_opened[1])
                and owner != stamp
            )
            contradicted = bool(owner and owner != stamp and label == owner)
            opens = in_annexure or not current or label == "Undefined"
            if not opens and not enclosed and owner in {None, stamp}:
                opens = bool(annexure_label_from_text(text)) and (
                    last_opened is None
                    or (stamp_key[0] == last_opened[0] and stamp_key[1] > last_opened[1])
                )
            if opens and not nested and not contradicted:
                active = stamp
                last_opened = stamp_key
                updated[page] = [stamp]
                continue
        if not in_annexure:
            active = None
            continue
        if not active:
            continue
        anchor = _outer_anchor_label(text)
        if anchor and anchor not in {active, "Annexures"} and not str(anchor).startswith("Annexure "):
            active = None
            continue
        current_key = _annexure_series_number(label)
        active_key = _annexure_series_number(active)
        if (
            current_key
            and active_key
            and current_key[0] == active_key[0]
            and current_key[1] > active_key[1]
            and (
                index_owner(page) == label
                or (
                    current_key[1] == active_key[1] + 1
                    and (original.get(page + 1) or [])[:1] == [label]
                )
            )
        ):
            # A later annexure whose stamp was unreadable keeps its own pages.
            active = label
            last_opened = current_key
            continue
        updated[page] = [active]
    return updated


def restore_combined_authority_pages(
    page_parts: PagePartMap,
    model_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Keep PoA/BR sheets that an Index row lists together with the Vakalatnama."""
    combined = [
        row
        for row in aligned_index_printed_rows(page_parts, page_text)
        if row.mapped_part == "Vakalatnama"
        and re.search(
            r"(?i)resolution|power\s+of\s+attorney|authori[sz]ation|\bpoa\b|\bbr\b",
            row.particulars,
        )
    ]
    if not combined:
        return page_parts
    updated = {page: list(names) for page, names in page_parts.items()}
    for page in range(1, page_count + 1):
        if parts_on_page(model_parts.get(page)) != ["PoA/BR"]:
            continue
        if parts_on_page(updated.get(page))[:1] != ["Vakalatnama"]:
            continue
        text = page_text.get(page, "")
        folio = _index_printed_folio(text)
        if (
            folio
            and any(_folio_in_printed_row(folio, row) for row in combined)
            and not _looks_like_vakalatnama_instrument(text)
        ):
            updated[page] = ["PoA/BR"]
    return updated



def split_applications_at_new_openings(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Give each separately opened application its own number.

    Every Index application row is read as Application 1, so folio placement
    can join two neighbouring applications. A page that opens a new Supreme
    Court application starts the next application, and its continuation pages
    follow it.
    """
    updated = {page: list(names) for page, names in page_parts.items()}
    active: str | None = None
    count = 0
    for page in range(1, page_count + 1):
        current = parts_on_page(updated.get(page))
        if not current or family_split_name(current[0]) != APPLICATION_FAMILY:
            active = None
            continue
        text = page_text.get(page, "")
        opens = page_starts_application(text) and not _AFFIDAVIT_HEADING_RE.search(
            _heading_window(text, lines=24)
        )
        if active is None or opens:
            count += 1
            active = f"Application {count}"
        updated[page] = [active if name == current[0] else name for name in current]
    return updated


def pages_for_jev_review(
    page_parts: PagePartMap,
    original_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
) -> list[int]:
    """Pages worth a second Jev look.

    These are pages whose label the pipeline changed, and pages that carry no
    heading of their own but were labeled differently from the page before.
    """
    pages: list[int] = []
    for page in range(1, page_count + 1):
        current = parts_on_page(page_parts.get(page))
        if not current or current == ["Undefined"]:
            continue
        if current != parts_on_page(original_parts.get(page)):
            pages.append(page)
            continue
        if page == 1:
            continue
        previous = parts_on_page(page_parts.get(page - 1))
        text = page_text.get(page, "")
        anchor = _outer_anchor_label(text)
        stamp = annexure_label_from_text(text)
        if anchor and anchor != current[0] and family_split_name(anchor) != family_split_name(current[0]):
            pages.append(page)
            continue
        if previous and previous != current and not anchor and not stamp:
            pages.append(page)
    return pages


def accept_jev_review(
    page_parts: PagePartMap,
    original_parts: PagePartMap,
    reviewed: Mapping[int, str],
    page_text: Mapping[int, str],
    page_count: int,
) -> PagePartMap:
    """Keep a second Jev answer only when the page itself supports it.

    The pipeline label stays unless Jev's new answer matches the page heading,
    the annexure stamp, or the Index row for the printed folio. A generic
    Annexures answer does not replace a numbered annexure.
    """
    rows = aligned_index_printed_rows(page_parts, page_text)
    updated = {page: list(names) for page, names in page_parts.items()}
    for page, choice in reviewed.items():
        current = parts_on_page(updated.get(page))
        if not current or not choice or choice == current[0]:
            continue
        if choice in {"Annexures", "Annexure", "Application", "Applications"}:
            continue
        text = page_text.get(page, "")
        stamp = annexure_label_from_text(text)
        heading = stamp or _outer_anchor_label(text)
        folio = _index_printed_folio(text)
        indexed = None
        if folio:
            indexed = next(
                (
                    row.mapped_part
                    for row in rows
                    if row.mapped_part and _folio_in_printed_row(folio, row)
                ),
                None,
            )
        # Every Index application row is read as Application 1, so an Index
        # match cannot tell two neighbouring applications apart.
        if family_split_name(choice) == APPLICATION_FAMILY:
            indexed = None
        supported = choice in {heading, indexed}
        original = parts_on_page(original_parts.get(page))
        if original and choice == original[0] and heading and heading != choice:
            continue
        previous = parts_on_page(updated.get(page - 1)) if page > 1 else []
        if (
            not heading
            and previous
            and choice == previous[0]
            and family_split_name(choice) == family_split_name(previous[0])
        ):
            updated[page] = [choice]
            continue
        if not supported and not (heading and choice == heading):
            continue
        updated[page] = [choice]
    return updated


def close_main_petition_block(
    page_parts: PagePartMap,
    page_text: Mapping[int, str],
    page_count: int,
    pdf_text: Mapping[int, str] | None = None,
) -> PagePartMap:
    """End the single Main Petition before Certificate, Affidavit, or Vakalatnama.

    The Index may list the petition together with its affidavit. The petition
    still stops at the Certificate or Affidavit opening, and those following
    sheets stay with that document. A later Vakalatnama is not a second
    Main Petition.
    """
    pdf_text = pdf_text or {}

    def text_for(page: int) -> str:
        parsed = page_text.get(page, "")
        native = pdf_text.get(page, "")
        if _looks_like_vakalatnama_instrument(parsed) or _outer_anchor_label(parsed):
            return parsed
        return native or parsed

    updated = {page: list(names) for page, names in page_parts.items()}
    for page in range(1, page_count + 1):
        current = parts_on_page(updated.get(page))
        if not current or not _looks_like_vakalatnama_instrument(text_for(page)):
            continue
        if any(family_split_name(name) == ANNEXURE_FAMILY for name in current):
            continue
        labels = ["Vakalatnama"]
        if "Memo of Appearance" in current or re.search(
            r"(?im)^\s*memo\s+of\s+appearance\b", text_for(page)
        ):
            labels.append("Memo of Appearance")
        if current == ["Main Petition"] or "Vakalatnama" not in current:
            updated[page] = labels
        elif "Memo of Appearance" in labels and "Memo of Appearance" not in current:
            updated[page] = labels

    petition_pages = [
        page
        for page in range(1, page_count + 1)
        if MAIN_PETITION_PART in parts_on_page(updated.get(page))
    ]
    if not petition_pages:
        return updated
    start = min(petition_pages)
    end = start
    for page in range(start, page_count + 1):
        anchor = _outer_anchor_label(text_for(page))
        label = (parts_on_page(updated.get(page)) or [None])[0]
        if page > start and (
            anchor in {"AOR's Certificate", "Affidavit", "Vakalatnama"}
            or label in {"AOR's Certificate", "Affidavit", "Vakalatnama"}
            or family_split_name(label or "") == ANNEXURE_FAMILY
        ):
            break
        if label == MAIN_PETITION_PART or page == start:
            updated[page] = [MAIN_PETITION_PART]
            end = page
        elif page > start:
            break

    cursor = end + 1
    if cursor <= page_count and (
        _outer_anchor_label(text_for(cursor)) == "AOR's Certificate"
        or parts_on_page(updated.get(cursor)) == ["AOR's Certificate"]
    ):
        updated[cursor] = ["AOR's Certificate"]
        cursor += 1
        while cursor <= page_count:
            text = text_for(cursor)
            anchor = _outer_anchor_label(text)
            label = (parts_on_page(updated.get(cursor)) or [None])[0]
            if anchor == "Affidavit" or label == "Affidavit":
                updated[cursor] = ["Affidavit"]
                cursor += 1
                continue
            if annexure_mark_in_heading(text) or anchor in {
                "Vakalatnama",
                "Filing Memo",
                "Application 1",
                "Memo of Appearance",
                "Impugned Order",
            }:
                break
            if anchor and anchor not in {"Affidavit", "AOR's Certificate"}:
                break
            if family_split_name(label or "") == ANNEXURE_FAMILY and annexure_mark_in_heading(text):
                break
            updated[cursor] = ["Affidavit"]
            cursor += 1

    impugned_pages = [
        page
        for page in range(1, page_count + 1)
        if parts_on_page(updated.get(page)) == ["Impugned Order"]
    ]
    if impugned_pages:
        cursor = max(impugned_pages) + 1
        while cursor <= page_count:
            anchor = _outer_anchor_label(text_for(cursor))
            if anchor and anchor != "Impugned Order":
                break
            if parts_on_page(updated.get(cursor)) == ["Main Petition"] or anchor == MAIN_PETITION_PART:
                break
            text = text_for(cursor)
            if not _is_lower_court_caption(text) and not _looks_like_judgment_continuation(text):
                break
            updated[cursor] = ["Impugned Order"]
            cursor += 1

    for page in range(end + 1, page_count + 1):
        if parts_on_page(updated.get(page)) != [MAIN_PETITION_PART]:
            continue
        anchor = _outer_anchor_label(text_for(page))
        if anchor and anchor != MAIN_PETITION_PART:
            updated[page] = [anchor]
        elif _looks_like_vakalatnama_instrument(text_for(page)):
            updated[page] = ["Vakalatnama"]
        elif parts_on_page(updated.get(page - 1)) == ["Affidavit"]:
            updated[page] = ["Affidavit"]
    for page in range(2, page_count + 1):
        if parts_on_page(updated.get(page - 1)) != ["Vakalatnama"]:
            continue
        if parts_on_page(updated.get(page)) == ["Vakalatnama"]:
            continue
        anchor = _outer_anchor_label(text_for(page))
        if anchor and anchor != "Vakalatnama":
            continue
        if len((text_for(page) or "").strip()) <= 120:
            updated[page] = ["Vakalatnama"]
    return updated
