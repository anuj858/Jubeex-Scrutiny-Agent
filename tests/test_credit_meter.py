"""Run DB cases with CREDITS_TEST_DATABASE_URL pointing to a disposable DB."""

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest

from extraction_review.billing import meter, store


@pytest.fixture
def credit_db(monkeypatch):
    url = os.getenv("CREDITS_TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set CREDITS_TEST_DATABASE_URL to run PostgreSQL credit tests")
    monkeypatch.setenv("CREDITS_DATABASE_URL", url)
    store.migrate()
    org = "test-" + str(uuid4())
    yield org
    with store.connect() as conn:
        conn.execute(
            "DELETE FROM credit_meter.ledger WHERE wallet_id IN (SELECT id FROM credit_meter.wallets WHERE organization_id=%s)",
            (org,),
        )
        conn.execute("DELETE FROM credit_meter.usage WHERE organization_id=%s", (org,))
        conn.execute(
            "DELETE FROM credit_meter.wallets WHERE organization_id=%s", (org,)
        )
        conn.execute("UPDATE credit_meter.rates SET credits_per_page=1")


def reserve(org, *, job="job", team=None, pages=4, operation="parsing", user="alice"):
    return store.reserve(
        organization_id=org,
        user_id=user,
        team_id=team,
        job_id=job,
        operation=operation,
        resource_id="file",
        pages=pages,
    )


def test_stage_rate_snapshots_and_idempotency(credit_db):
    org = credit_db
    store.top_up(org, "user", "alice", 100, "payment-1")
    store.top_up(org, "user", "alice", 100, "payment-1")
    first = reserve(org)
    assert reserve(org) == first
    assert store.get_wallet(org, "user", "alice")["available"] == 96
    store.set_rate("parsing", 5)
    store.finish(first, True)
    store.finish(first, True)
    second = reserve(org, job="job-2")
    store.finish(second, True)
    assert store.get_wallet(org, "user", "alice")["balance"] == 76
    records = store.report(org)["items"]
    assert sorted(row["credits"] for row in records) == [4, 20]
    with pytest.raises(store.CreditError, match="different amount"):
        store.top_up(org, "user", "alice", 200, "payment-1")


def test_team_spend_is_attributed_to_acting_user(credit_db):
    org = credit_db
    store.top_up(org, "team", "team-a", 40, "team-payment")
    first = reserve(org, team="team-a")
    second = reserve(org, team="team-a", user="bob", job="bob-job")
    store.finish(first, True)
    store.finish(second, True)
    assert store.get_wallet(org, "team", "team-a")["balance"] == 32
    assert store.get_wallet(org, "user", "alice")["balance"] == 0
    assert store.report(org, user_id="alice")["total"] == 1
    assert store.report(org, team_id="team-a")["total"] == 2
    assert store.report("other-org", team_id="team-a")["total"] == 0
    with pytest.raises(store.CreditError, match="Retry changed"):
        reserve(org, user="bob", team="team-a")
    with pytest.raises(store.CreditError, match="not found"):
        store.settle("other-org", first, False)


def test_concurrent_jobs_never_overspend(credit_db):
    org = credit_db
    store.top_up(org, "user", "alice", 10, "payment")

    def spend(index):
        try:
            reservation = reserve(org, job=f"job-{index}", pages=4)
            store.finish(reservation, True)
            return True
        except store.CreditError:
            return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(spend, range(12))) == 2
    wallet = store.get_wallet(org, "user", "alice")
    assert (wallet["balance"], wallet["reserved"]) == (2, 0)


def test_concurrent_duplicate_is_charged_once(credit_db):
    org = credit_db
    store.top_up(org, "user", "alice", 10, "payment")

    def spend(_):
        reservation = reserve(org, pages=4)
        store.finish(reservation, True)
        return reservation

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert len(set(pool.map(spend, range(12)))) == 1
    assert store.get_wallet(org, "user", "alice")["balance"] == 6


def test_failure_releases_only_unfinished_stages(credit_db):
    org = credit_db
    store.top_up(org, "user", "alice", 10, "payment")
    parsing = reserve(org)
    store.finish(parsing, True)
    extraction = reserve(org, operation="extraction")
    store.release_job(org, "job")
    wallet = store.get_wallet(org, "user", "alice")
    assert (wallet["balance"], wallet["reserved"]) == (6, 0)
    assert reserve(org, operation="extraction") == extraction
    store.finish(extraction, True)
    assert store.get_wallet(org, "user", "alice")["balance"] == 2


def test_page_validation_and_free_operations(credit_db):
    org = credit_db
    for pages in [0, -1, True, 1.5]:
        with pytest.raises(store.CreditError):
            reserve(org, pages=pages)
    store.set_rate("typed_copy", 0)
    item = reserve(org, operation="typed_copy")
    store.finish(item, True)
    assert store.report(org)["items"][0]["credits"] == 0


@pytest.mark.asyncio
async def test_middleware_context_propagates_and_releases_on_error(monkeypatch):
    monkeypatch.setenv("CREDITS_ENABLED", "true")
    calls = []

    def record(**kwargs):
        calls.append(kwargs)
        return "reservation"

    monkeypatch.setattr(store, "reserve", record)
    monkeypatch.setattr(store, "finish", lambda *args: calls.append(args))
    meter.configure(
        "job", {"organization_id": "org", "user_id": "alice", "team_id": "team"}
    )

    async def child():
        async with meter.stage("translation", 12):
            raise ValueError("provider failed")

    with pytest.raises(ValueError):
        await asyncio.create_task(child())
    assert calls[0]["team_id"] == "team"
    assert calls[0]["pages"] == 12
    assert calls[1] == ("reservation", False)
    monkeypatch.setenv("CREDITS_ENABLED", "false")
    meter.configure("other", {})
    assert await meter.begin("parsing", 0) is None


@pytest.mark.asyncio
async def test_missing_context_fails_closed(monkeypatch):
    monkeypatch.setenv("CREDITS_ENABLED", "false")
    meter.configure("job", {})
    monkeypatch.setenv("CREDITS_ENABLED", "true")
    with pytest.raises(store.CreditError, match="context is missing"):
        await meter.begin("parsing", 1)


@pytest.mark.asyncio
async def test_cancellation_waits_for_reservation_and_releases_it(monkeypatch):
    import threading

    monkeypatch.setenv("CREDITS_ENABLED", "true")
    started = threading.Event()
    unblock = threading.Event()
    finished = []

    def slow_reserve(**kwargs):
        started.set()
        assert unblock.wait(2)
        return "pending"

    monkeypatch.setattr(store, "reserve", slow_reserve)
    monkeypatch.setattr(store, "finish", lambda *args: finished.append(args))
    meter.configure("job", {"organization_id": "org", "user_id": "alice"})
    task = asyncio.create_task(meter.begin("parsing", 4))
    assert await asyncio.to_thread(started.wait, 2)
    task.cancel()
    unblock.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert finished == [("pending", False)]


def test_usage_period_filters_and_member_totals_cover_all_pages(credit_db):
    from datetime import UTC, datetime, timedelta

    org = credit_db
    store.top_up(org, "team", "team-a", 100, "fund-team")
    old = reserve(org, team="team-a", job="old", pages=3)
    store.finish(old, True)
    first = reserve(org, team="team-a", job="first", pages=5, operation="scrutiny")
    store.finish(first, True)
    second = reserve(
        org, team="team-a", job="second", pages=7, operation="scrutiny", user="bob"
    )
    store.finish(second, True)
    reserve(org, team="team-a", job="pending", pages=2, operation="scrutiny")
    now = datetime.now(UTC)
    with store.connect() as conn:
        conn.execute(
            "UPDATE credit_meter.usage SET created_at=%s WHERE id=%s",
            (now - timedelta(days=40), old),
        )
    report = store.report(
        org,
        team_id="team-a",
        since=now - timedelta(days=7),
        usage_status="consumed",
        operation="scrutiny",
        limit=1,
    )
    assert len(report["items"]) == 1
    assert report["total"] == 2
    assert report["summary"] == [
        {"operation": "scrutiny", "status": "consumed", "pages": 12, "credits": 12}
    ]
    assert {row["user_id"]: row["credits"] for row in report["members"]} == {
        "alice": 5,
        "bob": 7,
    }
    assert store.report(org, until=now - timedelta(days=7))["total"] == 1


def test_chart_totals_are_wallet_scoped_and_not_paginated(credit_db):
    org = credit_db
    store.top_up(org, "user", "alice", 1000, "personal-funding")
    store.top_up(org, "team", "team-a", 1000, "team-funding")
    store.finish(reserve(org, pages=94), True)
    store.finish(reserve(org, job="second", pages=6, operation="scrutiny"), True)
    store.finish(reserve(org, job="failed", pages=10, operation="extraction"), False)
    store.finish(reserve(org, job="team-job", team="team-a", pages=50), True)
    report = store.report(org, user_id="alice", owner_type="user", limit=1)
    assert len(report["items"]) == 1
    assert sum(row["credits"] for row in report["daily"]) == 100
    assert {row["operation"] for row in report["daily"]} == {"parsing", "scrutiny"}
    wallet = store.get_wallet(org, "user", "alice")
    assert (
        wallet["available"],
        wallet["consumed_total"],
        wallet["allocated_total"],
    ) == (900, 100, 1000)
    assert (
        sum(row["credits"] for row in store.report(org, team_id="team-a")["daily"])
        == 50
    )
