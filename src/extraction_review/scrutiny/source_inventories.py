"""Source-linked reading aids for multirow Index entries and volume triggers."""

import re
from itertools import pairwise

from ..document_parts import parts_on_page
from .citations import excerpt_label
from .rules import check_requirement

_ANNEXURE_REFERENCE = re.compile(
    r"\bANNEXURE\s*[-:–]?\s*([PAR](?:\s*[-/]\s*[IVX]+)?)[\s./–-]*(\d+)\b",
    re.IGNORECASE,
)


def annexure_references(text):
    """Explicit references only; dates and unmarked narrative are not annexures."""
    return {
        re.sub(r"\W", "", match[1]).upper() + str(int(match[2]))
        for match in _ANNEXURE_REFERENCE.finditer(text)
    }


def record_declaration_proof(layout):
    """Read a Rule-5 declaration through continuations in the Main Petition.

    Preserve each page's literal quotation. Only affirmative complete wording
    resolves compliance; absent/partial matches never establish a defect.
    """
    heading = re.compile(r"declaration\s+in\s+terms\s+of\s+rule\s*5\b", re.IGNORECASE)
    stop = re.compile(r"(?im)^\s*(?:[#*_<>/a-z]*\s*)?5[.)]?\s+GROUNDS\b")
    proof = []
    started = False
    previous = None
    previous_slot = None
    for number, page in sorted((layout or {}).items()):
        if not isinstance(page, dict):
            continue
        if "Main Petition" not in parts_on_page(page.get("document_part")):
            if started:
                break
            continue
        raw = str(page.get("text") or page.get("markdown") or "")
        match = heading.search(raw)
        if not started:
            if not match:
                continue
            started = True
            raw = raw[match.start() :]
        elif number != previous + 1 or page.get("slot_id") != previous_slot:
            break
        end = stop.search(raw)
        quote = raw[: end.start()] if end else raw
        if quote.strip():
            proof.append((number, quote.strip()))
        previous, previous_slot = number, page.get("slot_id")
        if end or len(proof) >= 3:
            break
    text = " ".join(re.sub(r"<[^>]+>|[*_#]", " ", q) for _, q in proof)
    text = " ".join(text.split())
    if re.search(
        r"\b(?:not\s+(?:true|part)|except|unless|proposed|will\s+be)\b",
        text,
        re.IGNORECASE,
    ):
        return []
    checks = [
        r"\bannexures?\b",
        r"\btrue\s+(?:and\s+correct\s+)?copies\b",
        r"\b(?:part\s+of|form(?:ing|ed)?\s+part\s+of|comprise)\b.{0,120}\b(?:record|records|pleadings)\b",
        r"\b(?:court|tribunal|high\s+court)\b.{0,40}\bbelow\b",
    ]
    return proof if all(re.search(p, text, re.IGNORECASE) for p in checks) else []


def comparison_recheck_batches(defect, chunks, layout, max_chars=60_000):
    """Keep the comparison's source documents together in bounded rechecks.

    These are focused second readings, not substitutes for the exhaustive first
    pass. Split labels are routing hints, never proof of a printed mark or folio.
    Return (item names, source chunks) so a skipped item cannot become compliance.
    """
    wording = str(getattr(defect, "requirement", "")).casefold()
    annexures = all(
        term in wording for term in ("annexure", "index", "description", "page")
    )
    judgment = "cause title" in wording and bool(
        re.search(r"impugned\s+(?:judg(?:e)?ment|order)", wording)
    )
    affidavit_alternative = (
        "uncertified" in wording
        and "true copies" in wording
        and bool(re.search(r"affirm|affidavit", wording))
    )
    if not (annexures or judgment or affidavit_alternative):
        return []
    pages = [
        c
        for c in chunks
        if c.get("page") is not None and c.get("chunk_kind") != "summary"
    ]
    if not pages:
        return []
    groups = {}
    for chunk in pages:
        source = (layout or {}).get(int(chunk["page"]), {})
        key = (
            source.get("slot_id")
            or chunk.get("slot_id")
            or str(chunk.get("document_part"))
        )
        groups.setdefault(key, []).append(chunk)
    packets = []
    if affidavit_alternative:
        sources = []
        for group in groups.values():
            labels = parts_on_page(group[0].get("document_part"))
            if {"Affidavit", "AOR's Certificate"}.intersection(labels):
                sources.extend(group)
        packets = [([], _unique_chunks(sources))] if sources else []
    elif annexures:
        references = []
        filed = {}
        for group in groups.values():
            group = sorted(group, key=lambda c: int(c["page"]))
            labels = parts_on_page(group[0].get("document_part"))
            if "Index" in labels or any("List of Dates" in p for p in labels):
                references.extend(group)
            elif any(p.startswith("Annexure") for p in labels):
                # Do not select the first reference inside an annexed judgment.
                # Its split label routes the packet; actual marks must be quoted.
                marks = annexure_references(" ".join(labels))
                key = (
                    next(iter(marks))
                    if len(marks) == 1
                    else f"unresolved annexure at physical page {group[0]['page']}"
                )
                filed.setdefault(key, []).extend(_unique_chunks(group[:2] + group[-1:]))
        marks = set(filed)
        for chunk in references:
            marks.update(annexure_references(str(chunk.get("text") or "")))
        for mark in sorted(marks):
            related = [
                c
                for c in references
                if mark in annexure_references(str(c.get("text") or ""))
            ]
            actual = sorted(filed.get(mark, []), key=lambda c: int(c["page"]))
            # Keep both opening pages (continued descriptions) and the closing
            # page (range endpoint). Full bodies were read by the first pass.
            packets.append(([mark], _unique_chunks(related + actual)))
    else:
        anchors = []
        mentions = []
        for group in groups.values():
            group = sorted(group, key=lambda c: int(c["page"]))
            labels = parts_on_page(group[0].get("document_part"))
            if set(labels).intersection(
                {"Impugned Order", "Main Petition", "Cover Page", "Memo of Parties"}
            ):
                anchors.extend(group[:3])
            mentions.extend(
                c
                for c in group
                if re.search(
                    r"impugned|arising out of|pronounced on|date of (?:judg(?:e)?ment|order)",
                    str(c.get("text") or ""),
                    re.IGNORECASE,
                )
            )
        # Repeat the actual cause-title opening/continuation across every
        # request. Ordinary page-count batching separated it from the comparison.
        anchor_ids = {id(c) for c in anchors}
        for chunk in mentions:
            if id(chunk) not in anchor_ids:
                packets.append(([], _unique_chunks(anchors + [chunk])))
        if not packets:
            packets = [([], _unique_chunks(anchors))]
    batches = []
    names, current = [], []
    for labels, packet in packets:
        combined = _unique_chunks(current + packet)
        # At most two annexures per focused request: three source quotations
        # per item fit the ordinary six-citation response budget. The merged
        # inventory retains every packet's evidence rather than six samples.
        if current and (
            _evidence_cost(combined) > max_chars or (annexures and len(names) >= 2)
        ):
            batches.append((names, current))
            names, current = [], []
            combined = packet
        # Never silently clip an oversized packet or pretend it was verified.
        # The caller preserves its original review outcome in this case.
        if not packet or _evidence_cost(combined) > max_chars:
            return []
        names.extend(labels)
        current = combined
    if current:
        batches.append((names, current))
    return batches


def _unique_chunks(chunks):
    seen, result = set(), []
    for chunk in chunks:
        identity = (
            chunk.get("record_id"),
            chunk.get("page"),
            chunk.get("complete_page_slice"),
            chunk.get("text"),
        )
        if identity not in seen:
            seen.add(identity)
            result.append(dict(chunk))
    return result


def _evidence_cost(chunks):
    return sum(len(str(c.get("text") or "")) + 300 for c in chunks)


def cause_title_pages(layout):
    """Locate affirmative cause-title text, without deciding party correspondence."""
    groups = {}
    for number, page in sorted((layout or {}).items()):
        if "Impugned Order" in parts_on_page(page.get("document_part")):
            groups.setdefault(page.get("slot_id") or "order", []).append((number, page))
    found = []
    for pages in groups.values():
        opening = pages[:2]
        text = "\n".join(
            str(p.get("markdown") or p.get("text") or "") for _, p in opening
        )
        if (
            re.search(r"\bversus\b|\bv[.]?\s", text, re.IGNORECASE)
            and re.search(r"\b(?:petitioner|appellant)s?\b", text, re.IGNORECASE)
            and re.search(r"\brespondents?\b", text, re.IGNORECASE)
        ):
            found.extend(int(n) for n, _ in opening)
    return found


def filing_representation_context(layout):
    pages = []
    for number, page in (layout or {}).items():
        if "Main Petition" not in parts_on_page(page.get("document_part")):
            continue
        text = re.sub(
            r"<[^>]+>|[*_#]", "", str(page.get("markdown") or page.get("text") or "")
        )
        if re.search(r"(?im)^\s*(?:petitioner|party)[ -]+in[ -]+person\s*$", text):
            pages.append(str(number))
    if not pages:
        return ""
    return (
        "The current Main Petition expressly identifies Petitioner-in-Person in its "
        "execution block on physical page(s) " + ", ".join(pages) + ". Establish the "
        "applicable signer role before testing an AOR-specific template. An actual "
        "petitioner-in-person signature and date can satisfy the applicable execution "
        "requirement; a typed role alone is not a signature. This does not waive form "
        "completion, affidavit formalities or permission-to-appear requirements. "
        "Resolve any conflicting current-filing representation evidence explicitly."
    )


def current_petitioner_in_person_proof(layout):
    """Prove the current signer route, ignoring counsel in annexed proceedings.

    A document labelled AOR's Certificate can be signed in person. Conversely,
    an actual current Vakalatnama or an advocate execution block prevents this
    shortcut. Unknown/empty petition pages are not affirmative proof.
    """
    if current_advocate_proof(layout):
        return None
    petition = []
    proof = None
    for number, page in sorted((layout or {}).items()):
        labels = set(parts_on_page(page.get("document_part")))
        current = labels.intersection(
            {
                "Main Petition",
                "Cover Page",
                "Vakalatnama",
                "Memo of Appearance",
                "AOR's Certificate",
            }
        )
        if not current:
            continue
        text = re.sub(
            r"<[^>]+>|[*_#]", " ", str(page.get("markdown") or page.get("text") or "")
        )
        if "Main Petition" in labels:
            petition.append(text.strip())
            found = re.search(
                r"(?im)^\s*(?:petitioner|party)[ -]+in[ -]+person\s*$", text
            )
            if found:
                proof = (int(number), found.group().strip())
        # An affirmative appointment/execution is stronger than a role string.
        if labels.intersection({"Vakalatnama", "Memo of Appearance"}) and text.strip():
            return None
        if re.search(
            r"(?im)^\s*(?:drawn|filed|settled)\s+by\s*:?\s*\n[^\n]{0,100}\b(?:advocate|AOR)\b|"
            r"^\s*(?:advocate[ -]+on[ -]+record|counsel\s+for\s+(?:the\s+)?petitioner)\s*$",
            text,
        ):
            return None
    return proof if petition and all(petition) else None


def current_advocate_proof(layout):
    """A current, named AOR execution/registration, never historic counsel."""
    for number, page in sorted((layout or {}).items()):
        if not set(parts_on_page(page.get("document_part"))).intersection(
            {
                "Main Petition",
                "Cover Page",
                "Advocate's Checklist",
                "AOR's Certificate",
                "Memo of Appearance",
                "Vakalatnama",
            }
        ):
            continue
        text = re.sub(
            r"<[^>]+>|[*_#]", " ", str(page.get("markdown") or page.get("text") or "")
        )
        for line in text.splitlines():
            if re.search(
                r"\b[A-Z][a-z]+\s+[A-Z][a-z]+.{0,80}\badvocate[ -]+on[ -]+record\b.{0,35}\b(?:code|reg(?:istration)?)\s*[:.#-]?\s*\d{2,}",
                line,
                re.IGNORECASE,
            ):
                return int(number), line.strip()
    return None


def index_entries(chunks):
    entries = []
    for chunk in chunks:
        if "Index" not in parts_on_page(chunk.get("document_part")):
            continue
        current = None
        for line in str(chunk.get("text") or "").splitlines():
            if not line.lstrip().startswith("|"):
                current = None
                continue
            cells = [
                re.sub(r"<[^>]+>|[*_]", "", c).strip()
                for c in line.strip().strip("|").split("|")
            ]
            if not cells or all(re.fullmatch(r"[-: ]*", c) for c in cells):
                continue
            joined = " ".join(c for c in cells if c)
            mark = re.search(r"\b([PA])\s*[-–]\s*(\d+)\b", joined, re.IGNORECASE)
            if mark and re.search(r"annexure", joined, re.IGNORECASE):
                current = {
                    "mark": f"{mark[1].upper()}-{mark[2]}",
                    "page": chunk.get("page"),
                    "source": excerpt_label(chunk),
                    "text": joined,
                }
                entries.append(current)
            elif current is not None and not cells[0]:
                current["text"] += " " + joined
            elif cells[0]:
                current = None
    return entries


def format_index_inventory(chunks, max_chars=12_000):
    entries = index_entries(chunks)
    if not entries:
        return ""
    lines = [
        "INDEX TABLE READING AID (not a complete inventory): blank-serial continuation rows belong to the preceding entry. Reconstructions are derived; quote the original excerpts, not this aid."
    ]
    used = len(lines[0])
    for entry in entries:
        line = f"{entry['mark']} [source {entry['source']}, physical page {entry['page']}]: {entry['text']}"
        used += len(line) + 1
        if used > min(12_000, max_chars):
            break
        lines.append(line)
    return "\n".join(lines) if len(lines) > 1 else ""


def volume_refs(layout):
    """Volume evidence from filing Covers/Indexes, not volumes in annexed records."""
    found = []
    for number, page in (layout or {}).items():
        if not {"Index", "Cover Page"}.intersection(
            parts_on_page(page.get("document_part"))
        ):
            continue
        text = str(page.get("markdown") or page.get("text") or "")
        for line in text.splitlines():
            clean = re.sub(r"<[^>]+>|[*_#]", "", line).strip()
            if re.search(
                r"\b(?:INDEX\s+)?VOLUME\s*[-.:]?\s*(?:II|III|IV|V|[2-9]|\d{2,})\b",
                clean,
                re.IGNORECASE,
            ):
                found.append((number, line))
                break
    return found


def matches_matter_title(text, layout):
    """Require both candidate parties in the opening Main Petition pages."""
    opening = [
        p
        for _, p in sorted((layout or {}).items())
        if "Main Petition" in parts_on_page(p.get("document_part"))
    ][:3]
    corpus = re.sub(
        r"\W+",
        "",
        " ".join(
            str(p.get("markdown") or p.get("text") or "") for p in opening
        ).casefold(),
    )
    parties = []
    roles = set()
    previous = ""
    for line in text.splitlines():
        clean = re.sub(r"<[^>]+>|[*_#]", "", line).strip().lstrip("- ")
        if not clean:
            continue
        labelled = re.match(
            r"(?:\.{2,}|…)?\s*(Petitioner|Appellant|Respondent)s?\s*:\s*(.+)",
            clean,
            re.IGNORECASE,
        )
        role_only = re.fullmatch(
            r"(?:\.{2,}|…|–|—)\s*(Petitioner|Appellant|Respondent)s?\.?",
            clean,
            re.IGNORECASE,
        )
        match = re.match(
            r"(.+?)\s*(?:\.{2,}|…|–|—)\s*(Petitioner|Appellant|Respondent)s?\b",
            clean,
            re.IGNORECASE,
        )
        if labelled or match or (role_only and previous):
            name, role = (
                (labelled[2], labelled[1])
                if labelled
                else (previous, role_only[1])
                if role_only and previous
                else (match[1], match[2])
                if match
                else (previous, role_only[1])
            )
            name = re.sub(r"^(?:versus\s+|the\s+)", "", name, flags=re.IGNORECASE)
            name = re.sub(
                r"\s*(?:&|and)?\s*\b(?:ors|others)\.?\s*$",
                "",
                name,
                flags=re.IGNORECASE,
            )
            parties.append(re.sub(r"\W+", "", name.casefold()))
            roles.add("respondent" if role.casefold() == "respondent" else "petitioner")
        previous = clean
    return (
        roles == {"petitioner", "respondent"}
        and len(parties) >= 2
        and all(len(name) >= 5 and name in corpus for name in parties)
    )


def party_status_position_context(defect, layout):
    """Expose original word positions when Markdown split a cause-title table.

    This is a reading aid, not an invented replacement table or a verdict.
    Empty cells still need inspection; no role is inferred from a party name.
    """
    wording = check_requirement(defect).casefold()
    if not ("cause title" in wording and "status" in wording):
        return ""
    blocks = []
    for n, p in sorted((layout or {}).items()):
        text = str(p.get("markdown") or p.get("text") or "")
        if "Main Petition" not in parts_on_page(
            p.get("document_part")
        ) or not re.search(
            r"position\s+of\s+parties|before.{0,40}court", text, re.IGNORECASE
        ):
            continue
        rows = {}
        for word in p.get("words") or []:
            if not isinstance(word, dict) or not all(
                isinstance(word.get(k), (int, float)) for k in ("x", "y")
            ):
                continue
            rows.setdefault(round(word["y"], 2), []).append(word)
        lines = [
            f"y={y:.2f}: "
            + " | ".join(
                f"x={w['x']:.2f} {w.get('t', '')}"
                for w in sorted(words, key=lambda w: w["x"])
            )
            for y, words in sorted(rows.items())
        ]
        if lines:
            blocks.append(f"Physical page {n}:\n" + "\n".join(lines))
    return (
        (
            "Original cause-title word positions (normalized page coordinates). "
            "A parser may put Respondent/Petitioner values in a new table header. "
            "Read the roles at their original columns beside each party; a Markdown blank is not proof of a blank PDF cell. "
            "Quote the actual filing words, not this derived aid.\n" + "\n".join(blocks)
        )[:10000]
        if blocks
        else ""
    )


def positioned_party_status_rows(page):
    """Prove nonempty status cells only when both table and coordinates agree.

    Unknown column/party mapping returns no proof. No role is inferred from
    the party identity, the impugned order, or another party's row.
    """
    text = str(page.get("markdown") or page.get("text") or "")
    if not re.search(r"position\s+of\s+parties", text, re.IGNORECASE):
        return []
    words = [
        w
        for w in page.get("words") or []
        if isinstance(w, dict)
        and all(isinstance(w.get(k), (int, float)) for k in ("x", "y"))
    ]
    headers = [w for w in words if str(w.get("t", "")).casefold() == "before"]
    if (
        not 2 <= len(headers) <= 4
        or max(w["y"] for w in headers) - min(w["y"] for w in headers) > 0.04
    ):
        return []
    columns = sorted(w["x"] for w in headers)
    if any(b - a < 0.08 for a, b in pairwise(columns)):
        return []
    left = [
        w
        for w in words
        if w["x"] < columns[0] - 0.02 and w["y"] > max(h["y"] for h in headers)
    ]
    token = lambda value: re.sub(r"\W", "", str(value).casefold())
    left_tokens = [token(w.get("t", "")) for w in left]
    names = []
    for line in text.splitlines():
        if not line.lstrip().startswith("|"):
            continue
        cell = line.strip().strip("|").split("|")[0].strip()
        name = re.split(r"<br\s*/?>", cell, maxsplit=1, flags=re.IGNORECASE)[0]
        name = re.sub(r"<[^>]+>|[*_#]", "", name).strip()
        tokens = [token(v) for v in name.split()]
        if (
            not tokens
            or all(re.fullmatch(r"[-:]*", t) for t in tokens)
            or "before" in tokens
            or name.casefold() in {"versus", "position of parties"}
        ):
            continue
        found = next(
            (
                i
                for i in range(len(left_tokens) - len(tokens) + 1)
                if left_tokens[i : i + len(tokens)] == tokens
            ),
            None,
        )
        if found is None:
            return []
        names.append((name, left[found]["y"]))
    if len(names) < 2 or len({y for _, y in names}) != len(names):
        return []
    names.sort(key=lambda item: item[1])
    result = []
    for i, (name, top) in enumerate(names):
        bottom = names[i + 1][1] if i + 1 < len(names) else top + 0.14
        values = []
        for x in columns:
            roles = [
                w
                for w in words
                if top <= w["y"] < bottom
                and abs(w["x"] - x) < 0.025
                and re.fullmatch(
                    r"(?:petitioner|respondent|appellant|applicant|defendant|plaintiff)s?(?:\s+No\.\s*\d+)?",
                    str(w.get("t", "")),
                    re.IGNORECASE,
                )
            ]
            if len(roles) != 1:
                return []
            values.append(str(roles[0]["t"]))
        result.append((name, values))
    return result


def application_annexure_scope(defect, layout):
    """Return owned annexure pages, or None when ownership is unresolved.

    Absence is established only from complete labelled applications through
    their prayers. Unknown ownership retains the broader evidence scope.
    """
    wording = check_requirement(defect).casefold()
    if not layout or not re.search(
        r"application\s+and\s+(?:its|their)\s+annexures|annexures\s+to\s+the\s+application",
        wording,
    ):
        return None
    groups = {}
    for page in layout.values():
        labels = parts_on_page(page.get("document_part"))
        if not labels:
            return None
        if any(re.match(r"Application\b", label, re.IGNORECASE) for label in labels):
            groups.setdefault(page.get("slot_id") or tuple(labels), []).append(page)
    if not groups:
        return None
    owned = set()
    for slot, pages in groups.items():
        content = re.sub(
            r"<[^>]+>|[*_#]",
            "",
            "\n".join(str(p.get("markdown") or p.get("text") or "") for p in pages),
        )
        if any(
            not str(p.get("markdown") or p.get("text") or "").strip() for p in pages
        ):
            return None
        if (
            not re.search(r"(?im)^\s*APPLICATION\b", content)
            or not re.search(r"\bprayer\b|\bprayed\b", content, re.IGNORECASE)
            or re.search(r"\[(?:unreadable|illegible|unparsed)", content, re.IGNORECASE)
        ):
            return None
        explicit = {
            n
            for n, p in layout.items()
            if str(p.get("application_slot_id") or p.get("parent_slot_id") or "")
            == str(slot)
            and any(
                label.startswith("Annexure")
                for label in parts_on_page(p.get("document_part"))
            )
        }
        if re.search(
            r"\bannex\w*|\battach\w*|\benclos\w*|\bexhibits?\b|\bschedules?\b",
            content,
            re.IGNORECASE,
        ):
            refs = annexure_references(content)
            available = set()
            for n in explicit:
                available.update(
                    annexure_references(
                        " ".join(parts_on_page(layout[n].get("document_part")))
                    )
                )
            if not explicit or not refs or not refs.issubset(available):
                return None
        owned.update(explicit)
    return owned
