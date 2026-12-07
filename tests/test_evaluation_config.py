from types import SimpleNamespace

import pytest

from extraction_review.scrutiny.rules import normalize_evaluation_config
from extraction_review.scrutiny_workflow import _defect_requires_visual_evidence


def test_evaluation_config_is_strict_and_canonical() -> None:
    config = normalize_evaluation_config(
        {
            "modes": ["VISUAL", "comparison", "visual"],
            "require_complete_scope": True,
            "comparison": {
                "minimum_grounded_values": 3,
                "require_distinct_sources": False,
            },
            "visual": {"require_rendered_pages": True},
        }
    )

    assert config["modes"] == ["visual", "comparison"]
    assert config["comparison"]["minimum_grounded_values"] == 3
    with pytest.raises(ValueError, match="must be a boolean"):
        normalize_evaluation_config({"require_complete_scope": "false"})
    with pytest.raises(ValueError, match="comparison and visual"):
        normalize_evaluation_config({"modes": ["automatic"]})


def test_hub_visual_mode_controls_visual_evidence_planning() -> None:
    defect = SimpleNamespace(
        evaluation_config={"modes": ["visual"]},
        defect="A text-only title",
        requirement="A text-only requirement",
        requirement_ai=None,
        ai_note=None,
    )

    assert _defect_requires_visual_evidence(defect) is True
