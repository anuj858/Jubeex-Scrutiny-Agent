"""Conservative comparison of explicit values quoted from filing evidence."""

from __future__ import annotations

import html
import re
import unicodedata
from datetime import UTC, datetime
from typing import Any

# Court identities, not defect ids. Presentation and location are separate:
# an omitted bench is unspecified; two explicitly different benches conflict.
_COURT_NAMES = {
    "madhya pradesh": "madhya pradesh",
    "m p": "madhya pradesh",
    "mp": "madhya pradesh",
    "bombay": "bombay",
    "mumbai": "bombay",
    "madras": "madras",
    "chennai": "madras",
    "calcutta": "calcutta",
    "kolkata": "calcutta",
    "allahabad": "allahabad",
    "delhi": "delhi",
    "rajasthan": "rajasthan",
    "punjab and haryana": "punjab and haryana",
    "gujarat": "gujarat",
    "patna": "patna",
    "kerala": "kerala",
    "karnataka": "karnataka",
    "telangana": "telangana",
    "andhra pradesh": "andhra pradesh",
    "orissa": "orissa",
    "odisha": "orissa",
    "gauhati": "gauhati",
    "jharkhand": "jharkhand",
    "chhattisgarh": "chhattisgarh",
    "uttarakhand": "uttarakhand",
    "himachal pradesh": "himachal pradesh",
    "jammu and kashmir and ladakh": "jammu and kashmir and ladakh",
    "sikkim": "sikkim",
    "manipur": "manipur",
    "meghalaya": "meghalaya",
    "tripura": "tripura",
}
_BENCHES = (
    "indore",
    "jabalpur",
    "gwalior",
    "lucknow",
    "allahabad",
    "nagpur",
    "aurangabad",
    "goa",
    "panaji",
    "jaipur",
    "jodhpur",
    "dharwad",
    "kalaburagi",
    "bengaluru",
    "bangalore",
    "madurai",
    "chennai",
    "delhi",
    "mumbai",
    "shimla",
    "chandigarh",
    "ernakulam",
    "hyderabad",
    "amaravati",
)


def court_identities(text: str) -> list[tuple[str, str | None]]:
    text = html.unescape(re.sub(r"<[^>]+>", " ", text)).casefold()
    text = re.sub(r"[*_#.]", " ", text)
    text = " ".join(text.split())
    pattern = (
        r"\bhigh\s+court\s+(?:of\s+judicature\s+)?(?:of\s+|at\s+|for\s+)?("
        + "|".join(
            re.escape(name) for name in sorted(_COURT_NAMES, key=len, reverse=True)
        )
        + r")\b"
    )
    identities = []
    for match in re.finditer(pattern, text):
        tail = text[match.end() : match.end() + 65].lstrip(" ,:-")
        bench = re.match(
            r"\s*(?:(?:bench\s+)?at\s+)(" + "|".join(_BENCHES) + r")\b", tail
        )
        trailing_bench = re.match(r"(" + "|".join(_BENCHES) + r")\s+bench\b", tail)
        if re.match(r"\s*(?:bench\s+)?at\b", tail) and bench is None:
            identities.append((_COURT_NAMES[match[1]], "unresolved-bench"))
        else:
            identities.append(
                (
                    _COURT_NAMES[match[1]],
                    bench[1]
                    if bench
                    else trailing_bench[1]
                    if trailing_bench
                    else None,
                )
            )
    return identities


def equivalent_court_references(quotes: list[str]) -> bool:
    identified = [court_identities(quote) for quote in quotes]
    identified = [items for items in identified if items]
    if len(identified) < 2:
        return False
    courts = {court for items in identified for court, _ in items}
    benches = {bench for items in identified for _, bench in items if bench}
    return len(courts) == 1 and len(benches) <= 1 and "unresolved-bench" not in benches


def apply_court_identity_policy(defect, response, *, scope_complete):
    """Correct only equivalent court-name failures, never case/date/bench conflicts."""
    from .rules import check_requirement
    from .schema import _set_accuracy_outcome

    wording = check_requirement(defect).casefold()
    if not re.search(
        r"court appealed from|particulars of (?:the )?impugned|court that passed|copy of (?:the )?impugned",
        wording,
    ):
        return response
    failed = [e for e in response.elements if e.state in {"missing", "incomplete"}]
    if not failed or any(
        not re.search(r"\bcourt\b", e.name, re.IGNORECASE) for e in failed
    ):
        return response
    quotes = [ref.quote for ref in response.evidence if ref.page is not None]
    if not equivalent_court_references(quotes):
        return response
    # A named conflicting court/bench in the claim must also be considered;
    # two harmless references cannot disprove a third contradictory identity.
    claimed = [e.detail for e in failed]
    if not equivalent_court_references(quotes + claimed):
        return response
    for element in failed:
        element.state = "present"
        element.detail = "The cited descriptions identify the same High Court without an explicit conflicting bench."
    response.observed = "The cited court descriptions identify the same High Court. Their wording does not establish a different court or bench."
    remaining = [e for e in response.elements if e.state != "present"]
    if scope_complete and len(response.elements) >= 2 and not remaining:
        return _set_accuracy_outcome(
            response,
            status="compliant",
            summary="The court-name variation does not identify a different court.",
            observed=response.observed,
            conclusion="The compared court identity and the other evaluated requirement elements are consistent.",
        )
    response.status = "needs_review"
    response.gap = "ambiguous"
    response.review_reason = response.gap_detail = (
        "The remaining required "
        + (
            ", ".join(e.name for e in remaining)
            if remaining
            else "endorsement or judgment particulars"
        )
        + " were not verified in this run. The court-name wording itself does not establish a mismatch."
    )
    response.conclusion = ""
    return response


def plain_value(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def value_is_quoted(value: str, quote: str) -> bool:
    value, quote = plain_value(value), plain_value(quote)
    return bool(value and re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", quote))


def normalize_value(value: str, kind: str) -> Any:
    text = plain_value(value)
    if not text:
        return None
    if kind == "party_name":
        text = re.sub(r"^(?:(?:mr|mrs|ms|dr|col|colonel|shri|smt)\.?\s+)+", "", text)
        return "".join(character for character in text if character.isalnum()) or None
    if kind in {"integer", "page_number"}:
        return int(text) if re.fullmatch(r"[+-]?\d+", text) else None
    if kind == "legal_date":
        text = re.sub(r"(?<=\d)(?:st|nd|rd|th)\b", "", text).replace(",", "")
        for fmt in (
            "%d.%m.%Y",
            "%d/%m/%Y",
            "%d-%m-%Y",
            "%Y-%m-%d",
            "%d %B %Y",
            "%d %b %Y",
        ):
            try:
                return datetime.strptime(text, fmt).replace(tzinfo=UTC).date()
            except ValueError:
                continue
        return None
    if kind == "normalized_text":
        return text
    # Complex case identities/sequences require semantic interpretation. Do
    # not approximate them by comparing numbers or sorting names.
    return None


def compare_values(values: list[str], kind: str, operator: str) -> bool | None:
    normalized = [normalize_value(value, kind) for value in values]
    if len(normalized) < 2 or any(value is None for value in normalized):
        return None
    if operator in {"equals", "all_equal"}:
        return all(value == normalized[0] for value in normalized[1:])
    if kind in {"legal_date", "integer", "page_number"} and len(normalized) == 2:
        if operator == "same_or_after":
            return normalized[0] >= normalized[1]
        if operator == "same_or_before":
            return normalized[0] <= normalized[1]
    return None
