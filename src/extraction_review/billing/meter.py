"""Workflow middleware. Set context before spawning workflow/worker tasks."""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from . import store


@dataclass(frozen=True)
class BillingContext:
    job_id: str
    organization_id: str
    user_id: str
    team_id: str | None


_context: ContextVar[BillingContext | None] = ContextVar("credit_context", default=None)


def enabled():
    return os.getenv("CREDITS_ENABLED", "false").strip().lower() in {"true", "1", "yes"}


def validate(event):
    values = event if isinstance(event, dict) else event.model_dump()
    org = str(values.get("organization_id") or values.get("org_id") or "").strip()
    user = str(values.get("user_id") or "").strip()
    team = str(values.get("team_id") or "").strip() or None
    if not org or not user:
        raise store.CreditError("Credit metering requires organization_id and user_id")
    return org, user, team


def configure(job_id, event):
    _context.set(None)
    if enabled():
        org, user, team = validate(event)
        _context.set(BillingContext(job_id, org, user, team))


async def _transaction(function, *args, **kwargs):
    task = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        # Never let a database thread outlive workflow settlement/retry handling.
        await task
        raise


async def begin(operation, pages, resource_id="document"):
    if not enabled():
        return None
    context = _context.get()
    if context is None:
        raise store.CreditError("Billing context is missing; use the API or SQS worker")
    task = asyncio.create_task(
        asyncio.to_thread(
            store.reserve,
            **context.__dict__,
            operation=operation,
            pages=pages,
            resource_id=resource_id,
        )
    )
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        reservation = await task
        await _transaction(store.finish, reservation, False)
        raise


async def complete(reservation):
    if reservation:
        await _transaction(store.finish, reservation, True)


async def release(reservation):
    if reservation:
        await _transaction(store.finish, reservation, False)


async def cleanup():
    context = _context.get()
    if context:
        await _transaction(store.release_job, context.organization_id, context.job_id)


@asynccontextmanager
async def stage(operation, pages, resource_id="document"):
    reservation = await begin(operation, pages, resource_id)
    try:
        yield
    except BaseException:
        await release(reservation)
        raise
    else:
        await complete(reservation)
