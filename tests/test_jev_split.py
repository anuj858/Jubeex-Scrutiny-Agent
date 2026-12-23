"""Jev page labels become the same segment exchange LlamaSplit returns."""

from __future__ import annotations

import pytest

from extraction_review.jev_split import (
    exchange_from_segments,
    page_parts_from_segments,
    segments_from_labels,
    split_pages_with_jev,
)
from extraction_review.process_file import split_engine


def test_split_engine_defaults_to_llama(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPLIT_ENGINE", raising=False)
    assert split_engine() == "llama"


def test_split_engine_reads_llama_or_jev(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPLIT_ENGINE", "JEV")
    assert split_engine() == "jev"
    monkeypatch.setenv("SPLIT_ENGINE", "llama")
    assert split_engine() == "llama"


def test_split_engine_rejects_unknown_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPLIT_ENGINE", "weave")
    with pytest.raises(ValueError, match="SPLIT_ENGINE must be llama or jev"):
        split_engine()


def test_consecutive_pages_become_one_segment() -> None:
    labels = {1: "Cover Page", 2: "Cover Page", 3: "Index"}
    segments = segments_from_labels(labels, page_count=3)
    assert segments == [
        {"category": "Cover Page", "pages": [1, 2]},
        {"category": "Index", "pages": [3]},
    ]
    assert page_parts_from_segments(segments) == {
        1: ["Cover Page"],
        2: ["Cover Page"],
        3: ["Index"],
    }
    exchange = exchange_from_segments(
        segments, categories=[("Cover Page", "cover"), ("Index", "index")]
    )
    assert exchange["returned"]["result"]["segments"][0]["pages"] == [1, 2]


@pytest.mark.asyncio
async def test_jev_labels_each_page(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    class _Response:
        status_code = 200
        text = ""

        def json(self) -> dict:
            return {
                "answers": {
                    "category_1": {"choice": "Cover Page"},
                    "category_2": {"choice": "Index"},
                },
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.01},
            }

    class _Client:
        async def post(self, *_args, **_kwargs):
            return _Response()

        async def aclose(self) -> None:
            return None

    page_parts, job_id, exchange, usage = await split_pages_with_jev(
        {1: "IN THE SUPREME COURT", 2: "INDEX"},
        categories=[("Cover Page", "cover sheet"), ("Index", "contents")],
        page_count=2,
        client=_Client(),  # type: ignore[arg-type]
    )
    assert job_id == "jev"
    assert page_parts == {1: ["Cover Page"], 2: ["Index"]}
    assert exchange["returned"]["result"]["segments"] == [
        {"category": "Cover Page", "pages": [1]},
        {"category": "Index", "pages": [2]},
    ]
    assert usage.calls == 1


@pytest.mark.asyncio
async def test_jev_labels_a_petition_in_one_call(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    calls = {"count": 0}

    class _Response:
        status_code = 200
        text = ""

        def json(self) -> dict:
            return {
                "answers": {
                    f"category_{page}": {"choice": "Index" if page == 2 else "Cover Page"}
                    for page in range(1, 9)
                },
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.01},
            }

    class _Client:
        async def post(self, *_args, **_kwargs):
            calls["count"] += 1
            return _Response()

        async def aclose(self) -> None:
            return None

    page_texts = {page: f"page {page}" for page in range(1, 9)}
    page_texts[2] = "INDEX\nParticulars\nPage No.\n1. Application 1-4"
    await split_pages_with_jev(
        page_texts,
        categories=[("Cover Page", "cover sheet"), ("Index", "contents")],
        page_count=8,
        client=_Client(),  # type: ignore[arg-type]
    )
    assert calls["count"] == 1
