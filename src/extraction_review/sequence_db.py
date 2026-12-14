"""Workspace filing sequences for split-weave.

The catalogue database is read-only. This table is a different database.
Set ``FILING_SEQUENCE_DATABASE_URL`` to a role that can read the rows and
update ``description``. Do not point it at the catalogue role.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

SEQUENCE_TABLE = "workspace_filing_slots"


@dataclass(frozen=True)
class SequenceSlot:
    doc_name: str
    sort_order: int
    description: str


def filing_sequence_database_url() -> str:
    url = (os.getenv("FILING_SEQUENCE_DATABASE_URL") or "").strip()
    if not url:
        raise RuntimeError(
            "FILING_SEQUENCE_DATABASE_URL is required "
            f"(SELECT and UPDATE on {SEQUENCE_TABLE})"
        )
    return url


def _connect():
    import psycopg

    return psycopg.connect(filing_sequence_database_url(), connect_timeout=10)


def load_sequence(
    workspace_id: str,
    court_type: str,
    filing_type: str,
) -> list[SequenceSlot]:
    query = (
        f"SELECT doc_name, sort_order, description FROM {SEQUENCE_TABLE} "
        "WHERE workspace_id = %s AND court_type = %s AND filing_type = %s "
        "ORDER BY sort_order ASC, doc_name ASC"
    )
    with _connect() as conn:
        rows = conn.execute(
            query,
            (workspace_id, court_type, filing_type),
        ).fetchall()
    slots: list[SequenceSlot] = []
    for doc_name, sort_order, description in rows:
        name = str(doc_name or "").strip()
        if not name:
            continue
        try:
            order = int(sort_order)
        except (TypeError, ValueError):
            order = 0
        slots.append(
            SequenceSlot(
                doc_name=name,
                sort_order=order,
                description=str(description or ""),
            )
        )
    return slots


def save_description(
    workspace_id: str,
    court_type: str,
    filing_type: str,
    doc_name: str,
    description: str,
) -> None:
    query = (
        f"UPDATE {SEQUENCE_TABLE} SET description = %s "
        "WHERE workspace_id = %s AND court_type = %s "
        "AND filing_type = %s AND doc_name = %s"
    )
    with _connect() as conn:
        conn.execute(
            query,
            (description, workspace_id, court_type, filing_type, doc_name),
        )
        conn.commit()


def build_slot_description(
    doc_name: str,
    court_type: str,
    filing_type: str,
    example: str,
) -> str:
    """Write one category description in the configured split shape."""
    court = " ".join((court_type or "").replace("_", " ").split()) or "the court"
    filing = " ".join((filing_type or "").replace("_", " ").split()) or "the filing"
    name = " ".join((doc_name or "").split()) or "Document"
    sample = " ".join((example or "").split())
    sample_bit = f" Use the same boundary shape as: {sample[:280]}" if sample else ""
    return (
        f"IDENTITY: {name} in a {filing} before {court}.\n"
        f"START: An independent opening of {name}, supported by its heading and body.\n"
        f"CONTINUE: Keep the body, continuation pages, tables, signatures, and "
        f"certificates of this {name} together.\n"
        f"END: Before the next independently established document.\n"
        f"DO NOT SPLIT: A mention of {name} inside another document does not start "
        f"this document.{sample_bit}\n"
        f"REPEAT: A separately presented {name} starts a new segment."
    )


def fill_missing_descriptions(
    slots: list[SequenceSlot],
    *,
    court_type: str,
    filing_type: str,
    example: str,
    save,
) -> list[SequenceSlot]:
    """Fill empty descriptions once and leave rows that already have text."""
    filled: list[SequenceSlot] = []
    for slot in slots:
        if slot.description.strip():
            filled.append(slot)
            continue
        text = build_slot_description(
            slot.doc_name,
            court_type,
            filing_type,
            example,
        )
        save(slot.doc_name, text)
        filled.append(
            SequenceSlot(
                doc_name=slot.doc_name,
                sort_order=slot.sort_order,
                description=text,
            )
        )
    return filled
