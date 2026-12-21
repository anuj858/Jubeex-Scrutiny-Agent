"""Completed check ids are excluded from the defect select for one run."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest

from extraction_review.scrutiny import rules
from extraction_review.scrutiny.catalogue_db import (
    load_catalogue_from_db,
    load_defects_excluding,
)
from extraction_review.scrutiny.rules import (
    defects_for_filing_type,
    get_catalogue,
    normalize_check_id,
    normalize_completed_checks,
    refresh_catalogue,
)
from extraction_review.scrutiny.schema import ScrutinyReport, summarize
from extraction_review.scrutiny_workflow import (
    _defects_for_special_categories,
    resolve_run_defects,
)


def test_check_ids_normalize_to_the_catalogue_form() -> None:
    assert normalize_check_id("D- 12") == "D-12"
    assert normalize_check_id("d-12") == "D-12"
    assert normalize_check_id("D-012") == "D-12"
    assert normalize_completed_checks(["D- 12", "d-44", "D-55", "D-12", "", "  "]) == [
        "D-12",
        "D-44",
        "D-55",
    ]
    with pytest.raises(ValueError, match="array"):
        normalize_completed_checks("D-12")


@pytest.fixture
def local_catalogue(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CATALOGUE_DATABASE_URL", "local")
    monkeypatch.delenv("SCRUTINY_CATALOGUE_SOURCE", raising=False)
    previous = (
        rules._catalogue_cache.value,
        rules._catalogue_cache.source,
        rules._catalogue_cache.revision,
    )
    rules._catalogue_cache.clear()
    catalogue = refresh_catalogue()
    try:
        yield catalogue
    finally:
        (
            rules._catalogue_cache.value,
            rules._catalogue_cache.source,
            rules._catalogue_cache.revision,
        ) = previous


def test_json_run_omits_completed_ids_and_keeps_the_cache(local_catalogue) -> None:
    full = resolve_run_defects(
        "SLP_CIVIL",
        special_categories=[],
        court=None,
        completed_checks=[],
        catalogue=local_catalogue,
    )
    aliases = {"D-55", "D-84", "D-57", "D-85"}
    target = next(defect.check_id for defect in full if defect.check_id not in aliases)
    run = resolve_run_defects(
        "SLP_CIVIL",
        special_categories=[],
        court=None,
        completed_checks=[target, "NOT-A-REAL-DEFECT"],
        catalogue=local_catalogue,
    )
    assert target not in {defect.check_id for defect in run}
    assert len(run) == len(full) - 1
    assert any(defect.check_id == target for defect in get_catalogue().defects)


def test_omitted_completed_checks_runs_the_full_selected_set(local_catalogue) -> None:
    expected = [
        defect.check_id
        for defect in _defects_for_special_categories(
            "SLP_CIVIL",
            special_categories=[],
            court=None,
        )
    ]
    selected = [
        defect.check_id
        for defect in resolve_run_defects(
            "SLP_CIVIL",
            special_categories=[],
            court=None,
            completed_checks=[],
            catalogue=local_catalogue,
        )
    ]
    assert selected
    assert selected == expected


def test_excluding_every_selected_defect_returns_an_empty_run(local_catalogue) -> None:
    run = resolve_run_defects(
        "SLP_CIVIL",
        special_categories=[],
        court=None,
        completed_checks=[defect.check_id for defect in local_catalogue.defects],
        catalogue=local_catalogue,
    )
    assert run == []


def test_no_applicable_defects_still_raises_when_ids_are_completed(
    local_catalogue, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "extraction_review.scrutiny_workflow.defects_for_filing_type",
        lambda *_args, **_kwargs: [],
    )
    with pytest.raises(ValueError, match="No defect checks apply"):
        resolve_run_defects(
            "SLP_CIVIL",
            special_categories=[],
            court=None,
            completed_checks=["D-1"],
            catalogue=local_catalogue,
        )


def test_database_run_checks_only_rows_from_the_excluding_select(
    local_catalogue, monkeypatch: pytest.MonkeyPatch
) -> None:
    selected = defects_for_filing_type("SLP_CIVIL")
    target = selected[0].check_id
    kept = [defect for defect in selected if defect.check_id != target]
    seen: dict[str, list[str]] = {}

    def fake_load(completed: list[str]) -> list:
        seen["ids"] = list(completed)
        return kept

    monkeypatch.setattr(
        "extraction_review.scrutiny_workflow.catalogue_uses_database",
        lambda: True,
    )
    monkeypatch.setattr(
        "extraction_review.scrutiny.catalogue_db.load_defects_excluding",
        fake_load,
    )
    run = resolve_run_defects(
        "SLP_CIVIL",
        special_categories=[],
        court=None,
        completed_checks=[target],
        catalogue=local_catalogue,
    )
    assert seen["ids"] == [target]
    assert target not in {defect.check_id for defect in run}
    assert any(defect.check_id == target for defect in get_catalogue().defects)


def test_excluding_select_compares_check_id_exactly(
    local_catalogue, monkeypatch
) -> None:
    executed: list[tuple[object, object]] = []
    row = {
        "check_id": "D-99",
        "defect": "Kept",
        "requirement": "Keep it",
        "main_category": "General/Global",
        "where_to_look": ["Petition"],
        "how_to_cure": ["Fix"],
        "legal_verification_status": "not_required",
        "is_enabled": True,
        "release_stage": "production",
        "remediation_config": {},
        "requirement_ai": "Keep it",
        "evaluation_config": {"version": 1, "modes": []},
        "decision_profile": None,
        "defect_version": 1,
    }
    columns = list(row)

    class Cursor:
        def __init__(self) -> None:
            self.description = [SimpleNamespace(name=name) for name in columns]

        def execute(self, sql: str, params: object = None) -> None:
            executed.append((sql, params))

        def fetchall(self) -> list[tuple[object, ...]]:
            return [tuple(row[name] for name in columns)]

    class CursorContext:
        def __enter__(self) -> Cursor:
            return Cursor()

        def __exit__(self, *_args: object) -> bool:
            return False

    class Connection:
        def cursor(self) -> CursorContext:
            return CursorContext()

    class Connect:
        def __enter__(self) -> Connection:
            return Connection()

        def __exit__(self, *_args: object) -> bool:
            return False

    monkeypatch.setattr(
        "extraction_review.scrutiny.catalogue_db._connect",
        lambda: Connect(),
    )
    loaded = load_defects_excluding(["D-12", "D-44"])
    assert executed == [
        (
            "SELECT * FROM v_parse_defects WHERE check_id <> ALL(%s::text[])",
            (["D-12", "D-44"],),
        )
    ]
    assert [defect.check_id for defect in loaded] == ["D-99"]
    assert "<> ALL" not in inspect.getsource(load_catalogue_from_db)
    assert any(defect.check_id == "D-1" for defect in get_catalogue().defects)


def test_report_echoes_completed_checks_for_debug() -> None:
    report = ScrutinyReport(
        catalogue_id="sci_registry_defects",
        catalogue_version="test",
        findings=[],
        summary=summarize([]),
        completed_checks=["D-12", "D-44"],
    )
    assert report.completed_checks == ["D-12", "D-44"]
    assert report.findings == []
