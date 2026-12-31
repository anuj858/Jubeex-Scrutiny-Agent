from __future__ import annotations

import os
from pathlib import Path
from uuid import uuid4

import psycopg
from psycopg.rows import dict_row

OPERATIONS = frozenset(
    {
        "parsing",
        "extraction",
        "split",
        "scrutiny",
        "template_generation",
        "translation",
        "typed_copy",
    }
)


class CreditError(RuntimeError):
    pass


def connect():
    url = os.getenv("CREDITS_DATABASE_URL") or os.getenv("CATALOGUE_DATABASE_URL")
    if not url or url == "local":
        raise CreditError("CREDITS_DATABASE_URL must point to PostgreSQL")
    return psycopg.connect(url, row_factory=dict_row, connect_timeout=10)


def migrate():
    with connect() as conn:
        conn.execute(Path(__file__).with_name("schema.sql").read_text())


def rates():
    with connect() as conn:
        return conn.execute(
            "SELECT * FROM credit_meter.rates ORDER BY operation"
        ).fetchall()


def summarize_jobs(
    organization_id: str, job_ids: list[str], resource_ids: list[str] | None = None
):
    """Read actual ledger usage for a bounded set of application-owned jobs."""
    ids = sorted(set(job_ids))
    resources = sorted(set(resource_ids or []))
    if not ids and not resources:
        return []
    with connect() as conn:
        return conn.execute(
            "SELECT job_id,resource_id,operation,status,sum(pages) AS pages,sum(credits) AS credits "
            "FROM credit_meter.usage WHERE organization_id=%s "
            "AND (job_id=ANY(%s) OR resource_id=ANY(%s)) "
            "GROUP BY job_id,resource_id,operation,status ORDER BY job_id,operation,status",
            (organization_id, ids, resources),
        ).fetchall()


def set_rate(operation: str, value: int):
    if operation not in OPERATIONS or type(value) is not int or value < 0:
        raise CreditError("Invalid operation or credits_per_page")
    with connect() as conn:
        return conn.execute(
            "UPDATE credit_meter.rates SET credits_per_page=%s, revision=revision+1, updated_at=now() WHERE operation=%s RETURNING *",
            (value, operation),
        ).fetchone()


def wallet(conn, organization_id, owner_type, owner_id):
    if (
        owner_type not in {"user", "team"}
        or not organization_id.strip()
        or not owner_id.strip()
    ):
        raise CreditError("organization_id and a user/team wallet owner are required")
    conn.execute(
        "INSERT INTO credit_meter.wallets(id,organization_id,owner_type,owner_id) VALUES(%s,%s,%s,%s) ON CONFLICT DO NOTHING",
        (uuid4(), organization_id, owner_type, owner_id),
    )
    return conn.execute(
        "SELECT *, balance-reserved AS available FROM credit_meter.wallets WHERE organization_id=%s AND owner_type=%s AND owner_id=%s FOR UPDATE",
        (organization_id, owner_type, owner_id),
    ).fetchone()


def get_wallet(organization_id, owner_type, owner_id):
    with connect() as conn:
        row = wallet(conn, organization_id, owner_type, owner_id)
        consumed = conn.execute(
            "SELECT coalesce(sum(credits),0) AS credits FROM credit_meter.usage "
            "WHERE wallet_id=%s AND status='consumed'",
            (row["id"],),
        ).fetchone()["credits"]
        row["consumed_total"] = int(consumed)
        row["allocated_total"] = row["balance"] + row["consumed_total"]
        return row


def top_up(organization_id, owner_type, owner_id, credits, reference):
    if type(credits) is not int or credits <= 0 or not reference.strip():
        raise CreditError("Positive credits and a reference are required")
    reference = "topup:" + reference
    with connect() as conn:
        row = wallet(conn, organization_id, owner_type, owner_id)
        prior = conn.execute(
            "SELECT * FROM credit_meter.ledger WHERE wallet_id=%s AND reference=%s",
            (row["id"], reference),
        ).fetchone()
        if prior:
            if prior["delta"] != credits:
                raise CreditError(
                    "Top-up reference already used for a different amount"
                )
            return row
        updated = conn.execute(
            "UPDATE credit_meter.wallets SET balance=balance+%s WHERE id=%s RETURNING *,balance-reserved AS available",
            (credits, row["id"]),
        ).fetchone()
        conn.execute(
            "INSERT INTO credit_meter.ledger(id,wallet_id,delta,balance_after,reference) VALUES(%s,%s,%s,%s,%s)",
            (uuid4(), row["id"], credits, updated["balance"], reference),
        )
        return updated


def reserve(
    *, organization_id, user_id, team_id, job_id, operation, resource_id, pages
):
    if operation not in OPERATIONS or type(pages) is not int or pages <= 0:
        raise CreditError(
            "A known operation and positive physical page count are required"
        )
    if not all(
        str(v or "").strip() for v in (organization_id, user_id, job_id, resource_id)
    ):
        raise CreditError(
            "Credit metering requires organization_id, user_id, job_id and resource_id"
        )
    with connect() as conn:
        # Serialize the logical stage even if a malformed retry changes its wallet.
        key = f"{organization_id}:{job_id}:{operation}:{resource_id}"
        conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s,0))", (key,))
        row = wallet(
            conn, organization_id, "team" if team_id else "user", team_id or user_id
        )
        prior = conn.execute(
            "SELECT * FROM credit_meter.usage WHERE organization_id=%s AND job_id=%s AND operation=%s AND resource_id=%s FOR UPDATE",
            (organization_id, job_id, operation, resource_id),
        ).fetchone()
        if prior:
            if (
                prior["pages"] != pages
                or prior["wallet_id"] != row["id"]
                or prior["user_id"] != user_id
            ):
                raise CreditError("Retry changed the billing identity or page count")
            if prior["status"] != "released":
                return str(prior["id"])
            rate, revision = prior["credits_per_page"], prior["rate_revision"]
        else:
            pricing = conn.execute(
                "SELECT * FROM credit_meter.rates WHERE operation=%s", (operation,)
            ).fetchone()
            if not pricing:
                raise CreditError("No credit rate configured")
            rate, revision = pricing["credits_per_page"], pricing["revision"]
        credits = pages * rate
        if row["available"] < credits:
            raise CreditError(
                f"Insufficient credits for {operation}: required={credits}, available={row['available']}"
            )
        conn.execute(
            "UPDATE credit_meter.wallets SET reserved=reserved+%s WHERE id=%s",
            (credits, row["id"]),
        )
        if prior:
            conn.execute(
                "UPDATE credit_meter.usage SET status='reserved', updated_at=now() WHERE id=%s",
                (prior["id"],),
            )
            return str(prior["id"])
        usage_id = uuid4()
        conn.execute(
            "INSERT INTO credit_meter.usage(id,wallet_id,organization_id,user_id,team_id,job_id,operation,resource_id,pages,credits_per_page,rate_revision,credits,status) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'reserved')",
            (
                usage_id,
                row["id"],
                organization_id,
                user_id,
                team_id,
                job_id,
                operation,
                resource_id,
                pages,
                rate,
                revision,
                credits,
            ),
        )
        return str(usage_id)


def finish(usage_id, success):
    with connect() as conn:
        # Same wallet -> usage lock order as reserve avoids deadlocks.
        item = conn.execute(
            "SELECT wallet_id FROM credit_meter.usage WHERE id=%s", (usage_id,)
        ).fetchone()
        if not item:
            raise CreditError("Unknown credit reservation")
        conn.execute(
            "SELECT id FROM credit_meter.wallets WHERE id=%s FOR UPDATE",
            (item["wallet_id"],),
        )
        usage = conn.execute(
            "SELECT * FROM credit_meter.usage WHERE id=%s FOR UPDATE", (usage_id,)
        ).fetchone()
        if usage["status"] != "reserved":
            return
        credits = usage["credits"]
        updated = conn.execute(
            "UPDATE credit_meter.wallets SET reserved=reserved-%s,balance=balance-%s WHERE id=%s RETURNING balance",
            (credits, credits if success else 0, usage["wallet_id"]),
        ).fetchone()
        conn.execute(
            "UPDATE credit_meter.usage SET status=%s,updated_at=now() WHERE id=%s",
            ("consumed" if success else "released", usage_id),
        )
        if success:
            conn.execute(
                "INSERT INTO credit_meter.ledger(id,wallet_id,usage_id,delta,balance_after,reference) VALUES(%s,%s,%s,%s,%s,%s)",
                (
                    uuid4(),
                    usage["wallet_id"],
                    usage_id,
                    -credits,
                    updated["balance"],
                    "usage:" + str(usage_id),
                ),
            )


def release_job(organization_id, job_id):
    with connect() as conn:
        rows = conn.execute(
            "SELECT id FROM credit_meter.usage WHERE organization_id=%s AND job_id=%s AND status='reserved'",
            (organization_id, job_id),
        ).fetchall()
    for row in rows:
        finish(row["id"], False)


def report(
    organization_id,
    *,
    user_id=None,
    team_id=None,
    job_id=None,
    limit=50,
    offset=0,
    operation=None,
    usage_status=None,
    since=None,
    until=None,
    owner_type=None,
):
    clauses, args = ["organization_id=%s"], [organization_id]
    for column, value in (
        ("user_id", user_id),
        ("team_id", team_id),
        ("job_id", job_id),
        ("operation", operation),
        ("status", usage_status),
    ):
        if value:
            clauses.append(column + "=%s")
            args.append(value)
    if owner_type is not None:
        if owner_type not in {"user", "team"}:
            raise CreditError("Invalid wallet owner type")
        clauses.append(
            "team_id IS NULL" if owner_type == "user" else "team_id IS NOT NULL"
        )
    if since is not None:
        clauses.append("created_at >= %s")
        args.append(since)
    if until is not None:
        clauses.append("created_at < %s")
        args.append(until)
    where = " AND ".join(clauses)
    with connect() as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        rows = conn.execute(
            "SELECT * FROM credit_meter.usage WHERE "
            + where
            + " ORDER BY created_at DESC,id DESC LIMIT %s OFFSET %s",
            (*args, limit, offset),
        ).fetchall()
        summary = conn.execute(
            "SELECT operation,status,sum(pages) AS pages,sum(credits) AS credits FROM credit_meter.usage WHERE "
            + where
            + " GROUP BY operation,status ORDER BY operation,status",
            args,
        ).fetchall()
        total = conn.execute(
            "SELECT count(*) AS count FROM credit_meter.usage WHERE " + where, args
        ).fetchone()["count"]
        members = conn.execute(
            "SELECT user_id,sum(pages) AS pages,sum(credits) AS credits,count(*) AS runs "
            "FROM credit_meter.usage WHERE " + where + " AND status='consumed' "
            "GROUP BY user_id ORDER BY credits DESC,user_id",
            args,
        ).fetchall()
        daily = conn.execute(
            "SELECT (created_at AT TIME ZONE 'UTC')::date AS day, operation, "
            "sum(credits) AS credits FROM credit_meter.usage WHERE "
            + where
            + " AND status='consumed' GROUP BY day,operation ORDER BY day,operation",
            args,
        ).fetchall()
    return {
        "items": rows,
        "summary": summary,
        "members": members,
        "daily": daily,
        "total": total,
        "limit": limit,
        "offset": offset,
    }


def settle(organization_id, usage_id, success):
    with connect() as conn:
        row = conn.execute(
            "SELECT id FROM credit_meter.usage WHERE id=%s AND organization_id=%s",
            (usage_id, organization_id),
        ).fetchone()
    if not row:
        raise CreditError("Reservation not found in this organization")
    finish(usage_id, success)
