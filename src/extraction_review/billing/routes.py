"""Internal service API. Call through the application's authorized backend."""

import os
import secrets
from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from pydantic import BaseModel, Field

from . import store


class RateIn(BaseModel):
    credits_per_page: int = Field(ge=0, strict=True, le=1_000_000)


class WalletIn(BaseModel):
    organization_id: str = Field(min_length=1, max_length=200)
    owner_type: Literal["user", "team"]
    owner_id: str = Field(min_length=1, max_length=200)
    credits: int = Field(gt=0, strict=True, le=1_000_000_000)
    reference: str = Field(min_length=1, max_length=200)


class ReservationIn(BaseModel):
    organization_id: str = Field(min_length=1, max_length=200)
    user_id: str = Field(min_length=1, max_length=200)
    team_id: str | None = Field(default=None, min_length=1, max_length=200)
    job_id: str = Field(min_length=1, max_length=200)
    operation: Literal[
        "parsing",
        "extraction",
        "split",
        "scrutiny",
        "template_generation",
        "translation",
        "typed_copy",
    ]
    resource_id: str = Field(min_length=1, max_length=200)
    pages: int = Field(gt=0, le=10_000_000, strict=True)


class SettlementIn(BaseModel):
    organization_id: str = Field(min_length=1, max_length=200)
    success: bool = Field(strict=True)


class UsageSummaryIn(BaseModel):
    organization_id: str = Field(min_length=1, max_length=200)
    job_ids: list[Annotated[str, Field(min_length=1, max_length=200)]] = Field(
        max_length=2000
    )
    resource_ids: list[Annotated[str, Field(min_length=1, max_length=200)]] = Field(
        default_factory=list, max_length=2000
    )


def require_admin(x_credits_admin_key: str | None = Header(default=None)):
    expected = os.getenv("CREDITS_ADMIN_KEY", "")
    if not expected:
        raise HTTPException(503, "CREDITS_ADMIN_KEY is not configured")
    if not secrets.compare_digest(x_credits_admin_key or "", expected):
        raise HTTPException(403, "Credit administrator authentication required")


def router(require_api_key):
    result = APIRouter(
        prefix="/v1/credits", tags=["credits"], dependencies=[Depends(require_api_key)]
    )

    @result.get("/rates")
    def rates():
        return store.rates()

    @result.get("/pricing")
    def pricing():
        from .meter import enabled

        return {
            "metering_enabled": enabled(),
            "metered_operations": [
                "parsing",
                "extraction",
                "split",
                "scrutiny",
                "translation",
            ],
            "rates": store.rates(),
        }

    @result.post("/usage/summary")
    def usage_summary(body: UsageSummaryIn):
        options = {"resource_ids": body.resource_ids} if body.resource_ids else {}
        return {
            "items": store.summarize_jobs(body.organization_id, body.job_ids, **options)
        }

    @result.put("/rates/{operation}", dependencies=[Depends(require_admin)])
    def update_rate(operation: str, body: RateIn):
        try:
            return store.set_rate(operation, body.credits_per_page)
        except store.CreditError as exc:
            raise HTTPException(422, str(exc)) from exc

    @result.post("/wallets/top-up", dependencies=[Depends(require_admin)])
    def top_up(body: WalletIn):
        try:
            return store.top_up(**body.model_dump())
        except store.CreditError as exc:
            raise HTTPException(409, str(exc)) from exc

    @result.get("/wallets/{owner_type}/{owner_id}")
    def wallet(
        owner_type: Literal["user", "team"],
        owner_id: str,
        organization_id: str = Query(min_length=1),
    ):
        return store.get_wallet(organization_id, owner_type, owner_id)

    @result.get("/usage")
    def usage(
        organization_id: str = Query(min_length=1),
        user_id: str | None = None,
        team_id: str | None = None,
        job_id: str | None = None,
        limit: int = Query(50, ge=1, le=200),
        offset: int = Query(0, ge=0),
        operation: Literal[
            "parsing",
            "extraction",
            "split",
            "scrutiny",
            "template_generation",
            "translation",
            "typed_copy",
        ]
        | None = None,
        usage_status: Literal["reserved", "consumed", "released"] | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        owner_type: Literal["user", "team"] | None = None,
    ):
        if any(value is not None and value.tzinfo is None for value in (since, until)):
            raise HTTPException(422, "Usage timestamps must include a timezone")
        if since and until and since >= until:
            raise HTTPException(422, "since must be earlier than until")
        return store.report(
            organization_id,
            user_id=user_id,
            team_id=team_id,
            job_id=job_id,
            limit=limit,
            offset=offset,
            operation=operation,
            usage_status=usage_status,
            since=since,
            until=until,
            owner_type=owner_type,
        )

    @result.post("/reservations")
    def reserve(body: ReservationIn):
        try:
            return {"reservation_id": store.reserve(**body.model_dump())}
        except store.CreditError as exc:
            raise HTTPException(409, str(exc)) from exc

    @result.post("/reservations/{reservation_id}/settle")
    def settle(reservation_id: UUID, body: SettlementIn):
        try:
            store.settle(body.organization_id, reservation_id, body.success)
            return {"settled": True}
        except store.CreditError as exc:
            raise HTTPException(409, str(exc)) from exc

    return result
