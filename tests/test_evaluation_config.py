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
        {"modes": ["standard", "comparison", "visual", "conditional"]}
    )
    assert config["modes"] == [
        "standard",
        "comparison",
        "visual",
        "conditional",
    ]
    assert config["comparison"]["minimum_grounded_values"] == 2


def test_evaluation_config_normalizes_conditional_document_prerequisites() -> None:
    config = normalize_evaluation_config(
        {
            "modes": ["comparison", "conditional"],
            "conditional": {
                "required_documents": [
                    "Office Report on Limitation",
                    "Application for Condonation of Delay",
                    "Office Report on Limitation",
                ],
                "on_missing": "not_applicable",
            },
        }
    )

    assert config["conditional"] == {
        "required_documents": [
            "Office Report on Limitation",
            "Application for Condonation of Delay",
        ],
        "on_missing": "not_applicable",
        "activation": {
            "document_parts": [],
            "any_terms": [],
            "all_terms": [],
            "none_terms": [],
        },
        "target_documents": [],
        "target_any_terms": [],
        "on_activation_false": "not_applicable",
        "on_activation_unknown": "needs_review",
        "on_target_missing": "needs_review",
        "on_target_present": "compliant",
    }


def test_evaluation_config_normalizes_conditional_activation_and_target() -> None:
    config = normalize_evaluation_config(
        {
            "modes": ["conditional"],
            "conditional": {
                "activation": {
                    "document_parts": ["Main Petition", "Impugned Order"],
                    "any_terms": ["regular bail", "section 483"],
                    "none_terms": ["anticipatory bail"],
                },
                "target_documents": ["Custody Certificate"],
                "on_target_missing": "defect_found",
            },
        }
    )

    assert config["version"] == 3
    assert config["conditional"]["activation"]["any_terms"] == [
        "regular bail",
        "section 483",
    ]
    assert config["conditional"]["target_documents"] == ["Custody Certificate"]
    assert config["conditional"]["on_target_missing"] == "defect_found"


def test_evaluation_config_normalizes_semantic_comparison_contract() -> None:
    config = normalize_evaluation_config(
        {
            "modes": ["comparison"],
            "comparison": {
                "operands": [
                    {
                        "id": "order_date",
                        "source_document": "Impugned Order",
                        "field": "order_date",
                    },
                    {
                        "id": "petition_order_date",
                        "source_document": "Main Petition",
                        "field": "order_date",
                    },
                ],
                "normalization": "legal_date",
                "operator": "equals",
            },
        }
    )

    assert config["version"] == 2
    assert config["comparison"]["minimum_grounded_values"] == 2
    assert config["comparison"]["operands"][0]["required"] is True
    assert config["comparison"]["outcomes"] == {
        "on_missing": "needs_review",
        "on_pass": "compliant",
        "on_fail": "defect_found",
    }


def test_evaluation_config_rejects_incomplete_or_duplicate_operands() -> None:
    with pytest.raises(ValueError, match="at least two"):
        normalize_evaluation_config(
            {
                "modes": ["comparison"],
                "comparison": {
                    "operands": [
                        {
                            "id": "order_date",
                            "source_document": "Impugned Order",
                            "field": "order_date",
                        }
                    ]
                },
            }
        )

    duplicate = {
        "id": "order_date",
        "source_document": "Impugned Order",
        "field": "order_date",
    }
    with pytest.raises(ValueError, match="duplicate"):
        normalize_evaluation_config(
            {
                "modes": ["comparison"],
                "comparison": {"operands": [duplicate, duplicate]},
            }
        )


def test_evaluation_config_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="supports only"):
        normalize_evaluation_config({"modes": ["D-76"]})


def test_accuracy_decision_profiles_are_hub_configurable() -> None:
    assert {
        "official_translation_exemption",
        "government_service_address",
        "memo_side_representation",
        "vakalatnama_execution",
        "authority_gated_document_requirement",
        "authoritative_filing_date",
    } <= DECISION_PROFILES


def test_high_risk_checks_have_explicit_proof_contracts() -> None:
    catalogue = rules_mod._load_file_catalogue()
    by_id = {defect.check_id: defect for defect in catalogue.defects}

    for check_id in ("D-72", "D-181"):
        config = by_id[check_id].evaluation_config
        assert "visual" in config["modes"]
        assert "conditional" in config["modes"]
        assert config["require_complete_scope"] is True

    assert by_id["D-112"].evaluation_config["modes"] == [
        "standard",
        "conditional",
    ]
    assert by_id["D-112"].evaluation_config["require_complete_scope"] is True

    for check_id in ("D-361", "D-362", "D-363"):
        config = by_id[check_id].evaluation_config
        assert "comparison" in config["modes"]
        assert "conditional" in config["modes"]
        assert config["require_complete_scope"] is (check_id != "D-362")
        assert config["comparison"]["require_distinct_sources"] is True

    assert by_id["D-112"].decision_profile == "petitioner_in_person_representation"
    assert by_id["D-63"].decision_profile == "government_service_address"
    assert by_id["D-117"].decision_profile == "memo_side_representation"
