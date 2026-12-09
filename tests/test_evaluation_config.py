import pytest

from extraction_review.scrutiny import rules as rules_mod
from extraction_review.scrutiny.rules import (
    DECISION_PROFILES,
    default_evaluation_config,
    normalize_evaluation_config,
)


def test_evaluation_config_is_non_restrictive_by_default() -> None:
    config = default_evaluation_config()
    assert config["modes"] == []
    assert config["require_complete_scope"] is False


def test_evaluation_config_accepts_all_hub_modes_without_defect_ids() -> None:
    config = normalize_evaluation_config(
        {"modes": ["comparison", "visual", "conditional"]}
    )
    assert config["modes"] == ["comparison", "visual", "conditional"]
    assert config["comparison"]["minimum_grounded_values"] == 2


def test_evaluation_config_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="supports only"):
        normalize_evaluation_config({"modes": ["D-76"]})


def test_accuracy_decision_profiles_are_hub_configurable() -> None:
    assert {
        "official_translation_exemption",
        "government_service_address",
        "vakalatnama_execution",
        "authority_gated_document_requirement",
    } <= DECISION_PROFILES


def test_high_risk_checks_have_explicit_proof_contracts() -> None:
    catalogue = rules_mod._load_file_catalogue()
    by_id = {defect.check_id: defect for defect in catalogue.defects}

    for check_id in ("D-72", "D-112", "D-181"):
        config = by_id[check_id].evaluation_config
        assert "visual" in config["modes"]
        assert "conditional" in config["modes"]
        assert config["require_complete_scope"] is True

    for check_id in ("D-361", "D-362", "D-363"):
        config = by_id[check_id].evaluation_config
        assert "comparison" in config["modes"]
        assert "conditional" in config["modes"]
        assert config["require_complete_scope"] is True
        assert config["comparison"]["require_distinct_sources"] is True

    assert by_id["D-112"].decision_profile == "petitioner_in_person_representation"
