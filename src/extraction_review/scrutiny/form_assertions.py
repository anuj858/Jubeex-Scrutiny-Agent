"""Distinguish completed assertions from printed filing-form alternatives."""

from __future__ import annotations

import re

_ROLE = r"(?:petitioner|appellant|respondent|intervenor)(?:\(s\)|\[s\]|s)?"
_REPRESENTED_SIDE = re.compile(
    r"\b(?:advocate(?:[ -]on[ -]record)?\s+for|counsel\s+for|on\s+behalf\s+of)"
    r"\s+(?:the\s+)?(?P<role>" + _ROLE + r")(?!\w)",
    re.IGNORECASE,
)
_OPTION_CONTINUATION = re.compile(
    r"\s*(?:[/|,]|\bor\b)\s*(?:the\s+)?" + _ROLE, re.IGNORECASE
)
_PARTY_APPOINTMENT = re.compile(
    r"\babove[ -]named\s+(?P<role>" + _ROLE + r")(?!\w)"
    r"(?P<appointment>.{0,300}?\b(?:do\s+)?hereby\s+appoint\s+"
    r"[A-Z][A-Z .'-]{2,120},?\s+Advocate\b)",
    re.IGNORECASE | re.DOTALL,
)


def asserted_represented_sides(quote: str) -> set[str]:
    """Only explicit counsel designations, excluding unselected option lists.

    A cause title names both sides without saying counsel represents both.
    Likewise, `on behalf of the Petitioner/Respondent` is a printed choice,
    rather than two assertions. These strings cannot establish a conflict.
    """
    sides = set()
    for match in _REPRESENTED_SIDE.finditer(quote):
        if _OPTION_CONTINUATION.match(quote[match.end() :]):
            continue
        role = re.sub(r"(?:\(s\)|\[s\]|s)$", "", match.group("role").casefold())
        sides.add(role)
    for match in _PARTY_APPOINTMENT.finditer(quote):
        if _OPTION_CONTINUATION.match(match.group("appointment")):
            continue
        role = re.sub(r"(?:\(s\)|\[s\]|s)$", "", match.group("role").casefold())
        sides.add(role)
    return sides


def has_printed_limitation_alternatives(text: str) -> bool:
    """Recognise numbered template branches without deciding which applies."""
    return bool(
        re.search(
            r"\b1\s*[.)]\s*The\s+(?:Special\s+Leave\s+)?(?:Petition|Appeal)\s+"
            r"is(?:\s*/?\s*are)?\s+within\s+(?:time|limitation)",
            text,
            re.IGNORECASE,
        )
        and re.search(
            r"\b2\s*[.)]\s*The\s+(?:Special\s+Leave\s+)?(?:Petition|Appeal)\s+"
            r"is(?:\s*/?\s*are)?\s+barred\s+by\s+time",
            text,
            re.IGNORECASE,
        )
    )
