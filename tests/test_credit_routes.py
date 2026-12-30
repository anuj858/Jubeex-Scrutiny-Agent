from fastapi import FastAPI, Header, HTTPException
from fastapi.testclient import TestClient

from extraction_review.billing import store
from extraction_review.billing.routes import router


def test_live_pricing_is_read_only_and_reports_metering_status(monkeypatch):
    api = client(monkeypatch)
    monkeypatch.setenv("CREDITS_ENABLED", "false")
    monkeypatch.setattr(
        store,
        "rates",
        lambda: [{"operation": "translation", "credits_per_page": 5, "revision": 3}],
    )
    assert api.get("/v1/credits/pricing").status_code == 401
    response = api.get("/v1/credits/pricing", headers={"X-API-Key": "service-secret"})
    assert response.json()["rates"][0]["credits_per_page"] == 5
    assert response.json()["metering_enabled"] is False
    assert "translation" in response.json()["metered_operations"]
    assert "typed_copy" not in response.json()["metered_operations"]


def test_job_summary_requires_service_auth_but_not_write_admin_auth(monkeypatch):
    api = client(monkeypatch)
    calls = []
    monkeypatch.setattr(
        store, "summarize_jobs", lambda org, jobs: calls.append((org, jobs)) or []
    )
    body = {"organization_id": "org", "job_ids": ["first", "rerun"]}
    assert api.post("/v1/credits/usage/summary", json=body).status_code == 401
    response = api.post(
        "/v1/credits/usage/summary", json=body, headers={"X-API-Key": "service-secret"}
    )
    assert response.status_code == 200
    assert calls == [("org", ["first", "rerun"])]
    body["job_ids"] = ["job"] * 2001
    assert (
        api.post(
            "/v1/credits/usage/summary",
            json=body,
            headers={"X-API-Key": "service-secret"},
        ).status_code
        == 422
    )


def client(monkeypatch):
    monkeypatch.setenv("CREDITS_ADMIN_KEY", "admin-secret")

    def require_key(x_api_key: str | None = Header(default=None)):
        if x_api_key != "service-secret":
            raise HTTPException(401)

    app = FastAPI()
    app.include_router(router(require_key))
    return TestClient(app)


def test_credit_writes_require_admin_and_service_keys(monkeypatch):
    api = client(monkeypatch)
    assert api.get("/v1/credits/rates").status_code == 401
    assert (
        api.put(
            "/v1/credits/rates/parsing",
            headers={"X-API-Key": "service-secret"},
            json={"credits_per_page": 5},
        ).status_code
        == 403
    )
    calls = []
    monkeypatch.setattr(
        store,
        "set_rate",
        lambda operation, value: (
            calls.append((operation, value)) or {"credits_per_page": value}
        ),
    )
    headers = {"X-API-Key": "service-secret", "X-Credits-Admin-Key": "admin-secret"}
    assert (
        api.put(
            "/v1/credits/rates/parsing", headers=headers, json={"credits_per_page": 5}
        ).status_code
        == 200
    )
    for value in [-1, True, 1.5]:
        assert (
            api.put(
                "/v1/credits/rates/parsing",
                headers=headers,
                json={"credits_per_page": value},
            ).status_code
            == 422
        )
    assert calls == [("parsing", 5)]


def test_reservation_insufficient_balance_is_conflict(monkeypatch):
    api = client(monkeypatch)

    def reject(**kwargs):
        raise store.CreditError("Insufficient credits")

    monkeypatch.setattr(store, "reserve", reject)
    body = {
        "organization_id": "org",
        "user_id": "user",
        "job_id": "job",
        "operation": "typed_copy",
        "resource_id": "file",
        "pages": 5,
    }
    response = api.post(
        "/v1/credits/reservations", headers={"X-API-Key": "service-secret"}, json=body
    )
    assert response.status_code == 409
    assert "Insufficient" in response.json()["detail"]
    body["pages"] = 0
    assert (
        api.post(
            "/v1/credits/reservations",
            headers={"X-API-Key": "service-secret"},
            json=body,
        ).status_code
        == 422
    )


def test_usage_query_requires_scope_and_valid_pagination(monkeypatch):
    api = client(monkeypatch)
    headers = {"X-API-Key": "service-secret"}
    assert api.get("/v1/credits/usage", headers=headers).status_code == 422
    assert (
        api.get(
            "/v1/credits/usage?organization_id=org&limit=201", headers=headers
        ).status_code
        == 422
    )
    monkeypatch.setattr(
        store,
        "report",
        lambda organization_id, **kwargs: {"org": organization_id, **kwargs},
    )
    result = api.get(
        "/v1/credits/usage?organization_id=org&team_id=team&user_id=user",
        headers=headers,
    )
    assert result.json()["team_id"] == "team"
    assert result.json()["user_id"] == "user"


def test_usage_filters_are_validated_and_forwarded(monkeypatch):
    api = client(monkeypatch)
    headers = {"X-API-Key": "service-secret"}
    monkeypatch.setattr(
        store,
        "report",
        lambda organization_id, **kwargs: {"org": organization_id, **kwargs},
    )
    result = api.get(
        "/v1/credits/usage?organization_id=org&operation=scrutiny&usage_status=consumed&since=2026-12-01T00:00:00Z",
        headers=headers,
    )
    assert result.status_code == 200
    assert result.json()["operation"] == "scrutiny"
    assert result.json()["usage_status"] == "consumed"
    for query in [
        "operation=unknown",
        "usage_status=failed",
        "since=2026-12-03T00:00:00Z&until=2026-12-01T00:00:00Z",
    ]:
        assert (
            api.get(
                "/v1/credits/usage?organization_id=org&" + query, headers=headers
            ).status_code
            == 422
        )
