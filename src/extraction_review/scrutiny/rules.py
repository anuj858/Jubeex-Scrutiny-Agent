"""Loader for the SCI registry defect catalogue.

Defects match the API payload shape (check_id from spreadsheet NEW CODES,
Main Category, Defect/Objection, Requirement, Where to Look, How to cure,
rule, source). The JSON is validated into Pydantic models at first use.
"""

from __future__ import annotations

import json
import logging
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote, urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

logger = logging.getLogger(__name__)

CATALOGUE_FILENAME = "sci_registry_defects.v1.json"
SCHEMA_FILENAME = "sci_registry_defects.schema.v1.json"
CASE_TYPES_FILENAME = "sci_case_types.v1.json"

DEFAULT_ENABLED_DEFECTS: tuple[str, ...] = ()

EVALUATION_MODES = frozenset({"standard", "comparison", "visual", "conditional"})
COMPARISON_NORMALIZATIONS = frozenset(
    {
        "normalized_text",
        "legal_date",
        "integer",
        "case_number",
        "party_name",
        "page_number",
        "document_sequence",
    }
)
COMPARISON_OPERATORS = frozenset(
    {
        "equals",
        "all_equal",
        "same_or_after",
        "same_or_before",
        "running_sequence",
        "chronological_order",
        "matches_filing",
    }
)
COMPARISON_OUTCOMES = frozenset(
    {"defect_found", "compliant", "not_applicable", "needs_review"}
)
DECISION_PROFILES = frozenset(
    {
        "office_report_delay",
        "petitioner_in_person_memo",
        "affidavit_particulars",
        "paper_book_sequence",
        "certified_copy_endorsement",
        "volume_cover_requirement",
        "petitioner_in_person_representation",
        "condonation_application",
        "surrender_exemption",
        "official_translation_exemption",
        "government_service_address",
        "memo_side_representation",
        "vakalatnama_execution",
        "authority_gated_document_requirement",
        "authoritative_filing_date",
        "notarial_authority",
        "coaccused_disclosure",
        "current_bail_application_history",
        "high_court_award_particulars",
        "appeal_relief_particulars",
    }
)


def default_evaluation_config() -> dict[str, Any]:
    """Safe, non-restrictive evaluation policy for an ordinary defect."""
    return {
        "version": 1,
        "modes": [],
        "require_complete_scope": False,
        "comparison": {
            "minimum_grounded_values": 2,
            "require_distinct_sources": True,
            "operands": [],
            "normalization": "normalized_text",
            "operator": "equals",
            "outcomes": {
                "on_missing": "needs_review",
                "on_pass": "compliant",
                "on_fail": "defect_found",
            },
        },
        "visual": {"require_rendered_pages": True},
        "conditional": {
            "required_documents": [],
            "on_missing": "needs_review",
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
        },
    }


def _strict_bool(value: object, *, field: str) -> bool:
    if isinstance(value, bool):
        return value
    if value in (0, 1):
        return bool(value)
    raise ValueError(f"{field} must be a boolean")


def _comparison_operands(value: object) -> list[dict[str, Any]]:
    if value in (None, []):
        return []
    if not isinstance(value, list):
        raise TypeError("evaluation_config.comparison.operands must be a list")
    normalized: list[dict[str, Any]] = []
    ids: set[str] = set()
    for index, raw in enumerate(value):
        if not isinstance(raw, dict):
            raise TypeError(f"comparison operand {index + 1} must be an object")
        operand_id = str(raw.get("id") or "").strip().lower()
        if not re.fullmatch(r"[a-z][a-z0-9_]{1,63}", operand_id):
            raise ValueError(f"comparison operand {index + 1} id must be snake_case")
        if operand_id in ids:
            raise ValueError(f"duplicate comparison operand id: {operand_id}")
        ids.add(operand_id)
        source_document = str(raw.get("source_document") or "").strip()
        field_name = str(raw.get("field") or "").strip().lower()
        if not source_document:
            raise ValueError(
                f"comparison operand {operand_id} requires source_document"
            )
        if not re.fullmatch(r"[a-z][a-z0-9_]{1,79}", field_name):
            raise ValueError(
                f"comparison operand {operand_id} field must be snake_case"
            )
        normalized.append(
            {
                "id": operand_id,
                "source_document": source_document,
                "field": field_name,
                "required": _strict_bool(
                    raw.get("required", True),
                    field=f"comparison operand {operand_id}.required",
                ),
            }
        )
    if normalized and len(normalized) < 2:
        raise ValueError("comparison operands must contain at least two entries")
    return normalized


def _comparison_outcomes(value: object) -> dict[str, str]:
    defaults = {
        "on_missing": "needs_review",
        "on_pass": "compliant",
        "on_fail": "defect_found",
    }
    if value in (None, {}):
        return defaults
    if not isinstance(value, dict):
        raise TypeError("evaluation_config.comparison.outcomes must be an object")
    result: dict[str, str] = {}
    for key, default in defaults.items():
        outcome = str(value.get(key) or default).strip().lower()
        if outcome not in COMPARISON_OUTCOMES:
            raise ValueError(f"comparison.outcomes.{key} is not a valid status")
        result[key] = outcome
    if result["on_missing"] != "needs_review":
        raise ValueError("comparison.outcomes.on_missing must be needs_review")
    return result


def normalize_evaluation_config(value: object) -> dict[str, Any]:
    """Validate the Hub-owned policy without inferring modes from defect ids."""
    if value is None or value == {}:
        return default_evaluation_config()
    if not isinstance(value, dict):
        raise TypeError("evaluation_config must be an object")
    raw_modes = value.get("modes") or []
    if not isinstance(raw_modes, list):
        raise TypeError("evaluation_config.modes must be a list")
    modes: list[str] = []
    for raw in raw_modes:
        mode = str(raw).strip().lower()
        if mode not in EVALUATION_MODES:
            raise ValueError(
                "evaluation_config supports only standard, comparison, visual and conditional"
            )
        if mode not in modes:
            modes.append(mode)
    comparison = value.get("comparison") or {}
    visual = value.get("visual") or {}
    conditional = value.get("conditional") or {}
    if (
        not isinstance(comparison, dict)
        or not isinstance(visual, dict)
        or not isinstance(conditional, dict)
    ):
        raise TypeError("evaluation_config mode settings must be objects")
    required_documents_raw = conditional.get("required_documents") or []
    if not isinstance(required_documents_raw, list):
        raise TypeError("conditional.required_documents must be a list")
    required_documents = list(
        dict.fromkeys(
            str(item).strip() for item in required_documents_raw if str(item).strip()
        )
    )
    activation = conditional.get("activation") or {}
    if not isinstance(activation, dict):
        raise TypeError("conditional.activation must be an object")

    def _conditional_string_list(key: str, source: dict[str, Any]) -> list[str]:
        raw = source.get(key) or []
        if not isinstance(raw, list):
            raise TypeError(f"conditional.{key} must be a list")
        return list(
            dict.fromkeys(str(item).strip() for item in raw if str(item).strip())
        )

    activation_parts = _conditional_string_list("document_parts", activation)
    activation_any = _conditional_string_list("any_terms", activation)
    activation_all = _conditional_string_list("all_terms", activation)
    activation_none = _conditional_string_list("none_terms", activation)
    target_documents = _conditional_string_list("target_documents", conditional)
    target_any_terms = _conditional_string_list("target_any_terms", conditional)
    on_missing = str(conditional.get("on_missing") or "needs_review").strip().lower()
    if on_missing not in {"needs_review", "not_applicable"}:
        raise ValueError(
            "conditional.on_missing must be needs_review or not_applicable"
        )
    conditional_outcomes = {
        "on_activation_false": "not_applicable",
        "on_activation_unknown": "needs_review",
        "on_target_missing": "needs_review",
        "on_target_present": "compliant",
    }
    for key, default in tuple(conditional_outcomes.items()):
        outcome = str(conditional.get(key) or default).strip().lower()
        if outcome not in COMPARISON_OUTCOMES:
            raise ValueError(f"conditional.{key} is not a valid status")
        conditional_outcomes[key] = outcome
    try:
        minimum = int(comparison.get("minimum_grounded_values", 2))
    except (TypeError, ValueError) as exc:
        raise ValueError("minimum_grounded_values must be an integer") from exc
    if not 2 <= minimum <= 6:
        raise ValueError("minimum_grounded_values must be between 2 and 6")
    operands = _comparison_operands(comparison.get("operands"))
    normalization = (
        str(comparison.get("normalization") or "normalized_text").strip().lower()
    )
    if normalization not in COMPARISON_NORMALIZATIONS:
        raise ValueError(
            "comparison.normalization must be one of: "
            + ", ".join(sorted(COMPARISON_NORMALIZATIONS))
        )
    operator = str(comparison.get("operator") or "equals").strip().lower()
    if operator not in COMPARISON_OPERATORS:
        raise ValueError(
            "comparison.operator must be one of: "
            + ", ".join(sorted(COMPARISON_OPERATORS))
        )
    return {
        "version": 3
        if (activation_parts or target_documents or target_any_terms)
        else 2
        if operands
        else 1,
        "modes": modes,
        "require_complete_scope": _strict_bool(
            value.get("require_complete_scope", False),
            field="require_complete_scope",
        ),
        "comparison": {
            "minimum_grounded_values": max(minimum, len(operands)),
            "require_distinct_sources": _strict_bool(
                comparison.get("require_distinct_sources", True),
                field="require_distinct_sources",
            ),
            "operands": operands,
            "normalization": normalization,
            "operator": operator,
            "outcomes": _comparison_outcomes(comparison.get("outcomes")),
        },
        "visual": {
            "require_rendered_pages": _strict_bool(
                visual.get("require_rendered_pages", True),
                field="require_rendered_pages",
            )
        },
        "conditional": {
            "required_documents": required_documents,
            "on_missing": on_missing,
            "activation": {
                "document_parts": activation_parts,
                "any_terms": activation_any,
                "all_terms": activation_all,
                "none_terms": activation_none,
            },
            "target_documents": target_documents,
            "target_any_terms": target_any_terms,
            **conditional_outcomes,
        },
    }


_DRIVE_FILE_MARKER = "/file/d/"


def _drive_file_id(url: str | None) -> str | None:
    if not url or _DRIVE_FILE_MARKER not in url:
        return None
    return url.split(_DRIVE_FILE_MARKER, 1)[1].split("/", 1)[0] or None


def _url_filename(url: str | None) -> str | None:
    """Basename of a source URL when it is a real file, not a Drive viewer path."""
    if not url:
        return None
    name = unquote(urlparse(url).path).rstrip("/").rsplit("/", 1)[-1].strip()
    if not name or "." not in name:
        return None
    lowered = name.lower()
    if lowered in {"view", "preview", "edit", "usp=sharing"}:
        return None
    return name


def source_match_tokens(source: CatalogueSource) -> tuple[str, ...]:
    """Filenames and shorthands that mean this catalogue source."""
    tokens: list[str] = []
    seen: set[str] = set()

    def add(raw: str | None) -> None:
        text = (raw or "").strip()
        if not text:
            return
        key = text.casefold()
        if key in seen:
            return
        seen.add(key)
        tokens.append(text)

    for alias in source.filename_aliases:
        add(alias)
    for url in source.urls():
        add(_url_filename(url))
    return tuple(tokens)


def rewrite_location_source(text: str, sources: list[CatalogueSource]) -> str:
    """Replace opaque PDF names with catalogue source_ids. Longest alias first."""
    raw = text or ""
    replacements: list[tuple[str, str]] = []
    for source in sources:
        for token in source_match_tokens(source):
            if token.casefold() == source.source_id.casefold():
                continue
            replacements.append((token, source.source_id))
    replacements.sort(key=lambda item: len(item[0]), reverse=True)
    rewritten = raw
    for token, source_id in replacements:
        rewritten = re.sub(re.escape(token), source_id, rewritten, flags=re.IGNORECASE)
    return rewritten


# Pipeline classify labels (SLP_CIVIL) vs catalogue Main Category ("SLP (Civil)").
# Family keys (slp, transfer_petition) apply to both civil and criminal of that family.
_CATEGORY_ALIASES = {
    "slp": "slp",
    "special leave petition": "slp",
    "slp (civil)": "slp_civil",
    "slp civil": "slp_civil",
    "slp_civil": "slp_civil",
    "special leave petition (civil)": "slp_civil",
    "special leave petition civil": "slp_civil",
    "slp (criminal)": "slp_criminal",
    "slp criminal": "slp_criminal",
    "slp_criminal": "slp_criminal",
    "special leave petition (criminal)": "slp_criminal",
    "special leave petition criminal": "slp_criminal",
    "transfer petition": "transfer_petition",
    "transfer_petition": "transfer_petition",
    "transfer petition (civil)": "transfer_petition_civil",
    "transfer petition civil": "transfer_petition_civil",
    "transfer_petition_civil": "transfer_petition_civil",
    "tp (civil)": "transfer_petition_civil",
    "tp civil": "transfer_petition_civil",
    "tp_civil": "transfer_petition_civil",
    "transfer petition (criminal)": "transfer_petition_criminal",
    "transfer petition criminal": "transfer_petition_criminal",
    "transfer_petition_criminal": "transfer_petition_criminal",
    "tp (criminal)": "transfer_petition_criminal",
    "tp criminal": "transfer_petition_criminal",
    "tp_criminal": "transfer_petition_criminal",
    "writ petition": "writ_petition",
    "writ_petition": "writ_petition",
    "writ petition (civil)": "writ_petition_civil",
    "writ petition civil": "writ_petition_civil",
    "writ_petition_civil": "writ_petition_civil",
    "writ petition (criminal)": "writ_petition_criminal",
    "writ petition criminal": "writ_petition_criminal",
    "writ_petition_criminal": "writ_petition_criminal",
    "arbitration petition": "arbitration_petition",
    "arbitration_petition": "arbitration_petition",
    "civil appeal": "civil_appeal",
    "civil_appeal": "civil_appeal",
    "criminal appeal": "criminal_appeal",
    "criminal_appeal": "criminal_appeal",
    "review petition": "review_petition",
    "review_petition": "review_petition",
    "review petition (civil)": "review_petition_civil",
    "review petition civil": "review_petition_civil",
    "review_petition_civil": "review_petition_civil",
    "review petition (criminal)": "review_petition_criminal",
    "review petition criminal": "review_petition_criminal",
    "review_petition_criminal": "review_petition_criminal",
    "contempt petition": "contempt_petition",
    "contempt_petition": "contempt_petition",
    "contempt petition (civil)": "contempt_petition_civil",
    "contempt petition civil": "contempt_petition_civil",
    "contempt_petition_civil": "contempt_petition_civil",
    "contempt petition (criminal)": "contempt_petition_criminal",
    "contempt petition criminal": "contempt_petition_criminal",
    "contempt_petition_criminal": "contempt_petition_criminal",
    "election petition": "election_petition",
    "election_petition": "election_petition",
    "election petition (civil)": "election_petition_civil",
    "election petition civil": "election_petition_civil",
    "election_petition_civil": "election_petition_civil",
    "curative petition": "curative_petition",
    "curative_petition": "curative_petition",
    "curative petition (civil)": "curative_petition_civil",
    "curative petition civil": "curative_petition_civil",
    "curative_petition_civil": "curative_petition_civil",
    "curative petition (criminal)": "curative_petition_criminal",
    "curative petition criminal": "curative_petition_criminal",
    "curative_petition_criminal": "curative_petition_criminal",
    "original suit": "original_suit",
    "original_suit": "original_suit",
    "original suit (civil)": "original_suit_civil",
    "original suit civil": "original_suit_civil",
    "original_suit_civil": "original_suit_civil",
    "miscellaneous application": "miscellaneous_application",
    "miscellaneous_application": "miscellaneous_application",
    "m.a.": "miscellaneous_application",
    "appeals": "appeals",
    "appeal": "appeals",
    "contempt matters": "contempt_petition",
    "election petition(civil)": "election_petition_civil",
    "refiling defects": "refiling_defect",
    "re-filing defect": "refiling_defect",
    "re-filing defects": "refiling_defect",
    "refiling defect": "refiling_defect",
    "rp (civil)": "review_petition_civil",
    "r.p. (civil)": "review_petition_civil",
    "rp (criminal)": "review_petition_criminal",
    "r.p. (criminal)": "review_petition_criminal",
    "general/global": "global",
    "global/general": "global",
    "global / general": "global",
    "general / global": "global",
    "general": "global",
    "global": "global",
}

_SIDE_SUFFIXES = ("_civil", "_criminal")

_EMPTY_SPECIAL_TOKENS = {
    "",
    "n/a",
    "na",
    "n.a.",
    "n.a",
    "none",
    "null",
    "nothing",
    "nil",
    "-",
    "not applicable",
}

_SPECIAL_ALIASES = {
    "motor vehical act": "motor_vehicle_act",
    "motor vehicle act": "motor_vehicle_act",
    "demolition matters": "demolition_matters",
    "eviction matters": "eviction_matters",
    "interlocutory applications": "interlocutory_applications",
    "interlocutory application": "interlocutory_applications",
    "miscellaneous application": "miscellaneous_application",
    "matters involving/pertaining to minors": "minors",
    "matters involving pertaining to minors": "minors",
    "re-filing defect": "refiling_defect",
    "refiling defects": "refiling_defect",
    "re-filing defects": "refiling_defect",
    "refiling defect": "refiling_defect",
    "indigent person": "indigent_person",
    "jail petition": "jail_petition",
    "bail applications/bail matters": "bail_matters",
    "bail applications": "bail_matters",
    "bail matters": "bail_matters",
    "civil appeal with high court certificate": "civil_appeal_high_court_certificate",
    "criminal appeal with high court certificate": "criminal_appeal_high_court_certificate",
    "appeal (armed forces)": "appeal_armed_forces",
    "pil": "pil",
    "advocates act, 1961": "advocates_act",
    "advocates act 1961": "advocates_act",
    "consumer protection act, 1986": "consumer_protection_act",
    "consumer protection act 1986": "consumer_protection_act",
    "consumer protection act, 2019": "consumer_protection_act",
    "consumer protection act 2019": "consumer_protection_act",
    "caveat": "caveat",
    "tax matters": "tax_matters",
    "transfer petition": "transfer_petition",
}

_OVERLAY_SPECIALS = frozenset({"miscellaneous_application", "refiling_defect"})


def _fold_special_phrase(value: str) -> str:
    """Lowercase and drop punctuation so caps and parentheses do not matter.

    "Appeal (Armed Forces)" and "appeal armed forces" become the same phrase.
    This is exact after folding. It does not guess a nearby label.
    """
    text = re.sub(r"[^a-z0-9]+", " ", (value or "").casefold())
    return re.sub(r"\s+", " ", text).strip()


def _special_lookup() -> dict[str, str]:
    """Folded known labels only. Unknown phrases are not mapped."""
    lookup: dict[str, str] = {}
    for label, key in _SPECIAL_ALIASES.items():
        phrase = _fold_special_phrase(label)
        if not phrase:
            continue
        existing = lookup.get(phrase)
        if existing and existing != key:
            raise ValueError(
                f"Special-category phrase {phrase!r} maps to both "
                f"{existing!r} and {key!r}"
            )
        lookup[phrase] = key
    return lookup


_SPECIAL_BY_PHRASE = _special_lookup()


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DefectCategory(_Strict):
    """Shared scrutiny-area prompt. Identified by label only — no category id."""

    label: str
    prompt: str


class CatalogueSource(_Strict):
    """Official document the Location/Source field can point at."""

    source_id: str
    title: str
    authority_type: str
    url: str | None = None
    issued_date: str | None = None
    effective_date: str | None = None
    checksum: str | None = None
    locators: dict[str, str] = Field(default_factory=dict)
    alternate_urls: list[str] = Field(default_factory=list)
    filename_aliases: list[str] = Field(default_factory=list)

    def urls(self) -> list[str]:
        return [u for u in [self.url, *self.alternate_urls] if u]


class Defect(_Strict):
    check_id: str
    main_category: str
    special_category: str | None = None
    parent_check_id: str | None = None
    overlap_note: str | None = None
    defect: str
    requirement: str
    # Operational text for the defect check. Findings still publish requirement.
    requirement_ai: str | None = None
    trigger_words: str | None = None
    where_to_look: list[str]
    inspect_parts: list[str] = Field(default_factory=list)
    # Documents whose absence makes this check inapplicable. inspect_parts are
    # evidence/retrieval targets and are not dependencies by themselves.
    dependency_parts: list[str] = Field(default_factory=list)
    context_parts: list[str] = Field(default_factory=list)
    exclude_parts: list[str] | None = None
    manifest_absence_proves_defect: bool = False
    legal_verification_status: Literal[
        "not_required", "needs_verification", "verified", "unsupported"
    ] = "not_required"
    how_to_cure: list[str]
    remediation_config: dict[str, Any] = Field(default_factory=dict)
    evaluation_config: dict[str, Any] = Field(default_factory=default_evaluation_config)
    decision_profile: str | None = None
    applicable_rule: str | None = None
    location_source: str
    notes: str | None = None
    ivan_comment: str | None = None
    notes_2: str | None = None
    # Spreadsheet Location/Source before filenames are rewritten to source ids.
    location_text: str = ""
    # Set by the database loader. The JSON catalogue leaves these at defaults
    # and selection derives them from main_category / special_category.
    applies_to_all_petition_types: bool = False
    agent_filing_types: list[str] = Field(default_factory=list)
    special_category_mode: str | None = None
    is_enabled: bool = True
    is_global: bool = False
    release_stage: str = "production"
    court_code: str | None = None
    ai_note: str | None = None
    inspect_part_groups: list[str] = Field(default_factory=list)
    defect_version: int = 1
    use_explicit_applicability: bool = False
    selection_source: str = "file"
    # Normalized special key (refiling_defect, miscellaneous_application).
    # Kept separate so overlay defects can keep their original special_category text.
    special_category_key: str = ""

    @field_validator(
        "special_category",
        "trigger_words",
        "parent_check_id",
        "overlap_note",
        "applicable_rule",
        "notes",
        "ivan_comment",
        "notes_2",
        "ai_note",
        "requirement_ai",
        "court_code",
        "decision_profile",
        mode="before",
    )
    @classmethod
    def _blank_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("evaluation_config", mode="before")
    @classmethod
    def _validated_evaluation_config(cls, value: object) -> dict[str, Any]:
        return normalize_evaluation_config(value)

    @field_validator("decision_profile", mode="after")
    @classmethod
    def _validated_decision_profile(cls, value: str | None) -> str | None:
        if value is None:
            return None
        profile = value.strip().lower()
        if profile not in DECISION_PROFILES:
            raise ValueError(
                "decision_profile must be one of: "
                + ", ".join(sorted(DECISION_PROFILES))
            )
        return profile

    @field_validator("main_category", mode="before")
    @classmethod
    def _main_category_as_string(cls, value: object) -> object:
        if isinstance(value, (list, tuple)):
            parts = [str(item).strip() for item in value if str(item).strip()]
            return ", ".join(parts)
        return value

    @property
    def main_categories(self) -> tuple[str, ...]:
        return split_main_categories(self.main_category)

    @field_validator(
        "where_to_look",
        "how_to_cure",
        "inspect_parts",
        "dependency_parts",
        "context_parts",
        "exclude_parts",
        mode="before",
    )
    @classmethod
    def _as_string_list(cls, value: object) -> object:
        if value is None:
            return value
        if isinstance(value, str):
            parts = [p.strip() for p in re.split(r"\n+", value) if p.strip()]
            return parts or [value.strip()]
        return value

    @property
    def title(self) -> str:
        return self.defect


def normalize_check_id(value: object) -> str:
    """Canonical catalogue code.

    ``D- 12``, ``d-12``, and ``D-012`` all become ``D-12``. Any other id is
    the trimmed text in uppercase. A blank value becomes an empty string.
    """
    raw = value.strip() if isinstance(value, str) else str(value or "").strip()
    if not raw:
        return ""
    match = re.fullmatch(r"D-\s*(\d+)", raw, flags=re.IGNORECASE)
    if match:
        return f"D-{int(match.group(1))}"
    return raw.upper()


def normalize_completed_checks(value: object) -> list[str]:
    """Normalize a request array of check ids. A non-array is rejected."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("completed_checks must be an array")
    chosen: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        normalized = normalize_check_id(item)
        if normalized and normalized not in chosen:
            chosen.append(normalized)
    return chosen


def check_requirement(defect: object) -> str:
    """Text the defect check uses.

    Published findings still copy ``requirement``. A blank ``requirement_ai``
    falls back to that column so the JSON catalogue keeps working.
    """
    ai = getattr(defect, "requirement_ai", None)
    if isinstance(ai, str) and ai.strip():
        return ai.strip()
    official = getattr(defect, "requirement", None)
    return official if isinstance(official, str) else str(official or "")


def split_main_categories(main_category: str | list[str] | None) -> tuple[str, ...]:
    """Split a catalogue Main Category into one or more petition-type labels.

    Accepts a JSON list, or a string split on commas and slashes
    (e.g. "Civil Appeal/SLP (Criminal)"). Leaves "General/Global" as one label.
    """
    if main_category is None:
        return ()
    if isinstance(main_category, (list, tuple)):
        parts = [str(item).strip() for item in main_category]
    else:
        cleaned = re.sub(
            r"\s*-\s*leave it for the user to select\s*$",
            "",
            str(main_category).strip(),
            flags=re.IGNORECASE,
        )
        # "General/Global" is one label. Every other slash separates petition types,
        # including "Civil Appeal/SLP (Criminal)" where the slash does not follow ")".
        if re.fullmatch(
            r"general\s*/\s*global|global\s*/\s*general", cleaned, flags=re.IGNORECASE
        ):
            parts = [cleaned]
        else:
            parts = [
                part.strip()
                for part in re.split(r"\s*,\s*|\s*/\s*", cleaned)
                if part.strip()
            ]
    return tuple(part for part in parts if part)


class Catalogue(_Strict):
    catalogue_id: str
    schema_version: str
    catalogue_version: str
    jurisdiction: str
    disclaimer: str | None = None
    sources: list[CatalogueSource] = Field(default_factory=list)
    categories: list[DefectCategory] = Field(default_factory=list)
    defects: list[Defect] = Field(default_factory=list)
    # Filing-type key -> special-category labels. Empty means use sci_case_types.
    petition_specials: dict[str, list[str]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _unique_normalized_defect_codes(self) -> "Catalogue":
        seen: dict[str, str] = {}
        for defect in self.defects:
            raw = defect.check_id.strip()
            normalized = normalize_check_id(raw)
            prior = seen.get(normalized)
            if prior is not None:
                raise ValueError(
                    "Duplicate catalogue code after normalization: "
                    f"{prior!r} and {raw!r} both resolve to {normalized}"
                )
            seen[normalized] = raw
        return self

    @property
    def defect_order(self) -> list[str]:
        return [d.check_id for d in self.defects]

    def defect_by_id(self, check_id: str) -> Defect | None:
        return next((d for d in self.defects if d.check_id == check_id), None)

    def defect(self, check_id: str) -> Defect:
        found = self.defect_by_id(check_id)
        if found is None:
            raise KeyError(f"Unknown defect {check_id}")
        return found

    def category_for(self, defect: Defect) -> DefectCategory | None:
        if defect.special_category:
            key = defect.special_category.strip().lower()
            return next(
                (c for c in self.categories if c.label.lower() == key),
                None,
            )
        return None

    def source(self, source_id: str) -> CatalogueSource | None:
        return next((s for s in self.sources if s.source_id == source_id), None)

    def sources_cited_by(self, defect: Defect) -> list[CatalogueSource]:
        text = defect.location_source
        folded = text.casefold()
        cited: list[CatalogueSource] = []
        for source in self.sources:
            if source.source_id and source.source_id in text:
                cited.append(source)
                continue
            if any(url in text for url in source.urls()):
                cited.append(source)
                continue
            if any(
                (file_id := _drive_file_id(url)) and file_id in text
                for url in source.urls()
            ):
                cited.append(source)
                continue
            if any(token.casefold() in folded for token in source_match_tokens(source)):
                cited.append(source)
        return cited


def _candidate_rule_dirs() -> list[Path]:
    override = os.getenv("SCRUTINY_RULES_DIR")
    dirs: list[Path] = [Path(override)] if override else []
    package_dir = Path(__file__).resolve().parent.parent
    dirs.append(package_dir / "_rules")
    repo_root = Path(__file__).resolve().parents[3]
    dirs.append(repo_root / "scrutiny_harness" / "rules")
    dirs.append(Path.cwd() / "scrutiny_harness" / "rules")
    return dirs


def _locate(filename: str) -> Path:
    tried: list[str] = []
    for directory in _candidate_rule_dirs():
        candidate = directory / filename
        tried.append(str(candidate))
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not locate {filename}. Looked in: {', '.join(tried)}. "
        f"Set SCRUTINY_RULES_DIR to override."
    )


def catalogue_path() -> Path:
    return _locate(CATALOGUE_FILENAME)


def catalogue_schema_path() -> Path:
    return _locate(SCHEMA_FILENAME)


def case_types_path() -> Path:
    return _locate(CASE_TYPES_FILENAME)


@lru_cache(maxsize=1)
def get_case_types() -> dict[str, dict[str, object]]:
    path = case_types_path()
    with path.open(encoding="utf-8") as fh:
        raw = json.load(fh)
    by_key: dict[str, dict[str, object]] = {}
    for row in raw.get("case_types") or []:
        filing_type = str(row.get("filing_type") or "").strip()
        if filing_type:
            by_key[filing_type] = row
    return by_key


class _CatalogueCache:
    def __init__(self) -> None:
        self.value: Catalogue | None = None
        self.revision: int | None = None
        self.source: str | None = None

    def clear(self) -> None:
        self.value = None
        self.revision = None
        self.source = None


_catalogue_cache = _CatalogueCache()


def _stamp_explicit_applicability(catalogue: Catalogue) -> Catalogue:
    """Turn main_category text into the same fields the database stores."""
    from .applicability import derive_applicability

    stamped: list[Defect] = []
    for defect in catalogue.defects:
        note = defect.ai_note or ""
        status = defect.legal_verification_status
        if (
            status == "not_required"
            and "Legal-source gate — This obligation is marked unverified." in note
        ):
            status = "needs_verification"
        if note:
            # Structured dependency_parts is the source of truth. Catalogue
            # notes are edited separately and can retain an obsolete prose
            # dependency, which then tells the evaluator to skip the wrong
            # check. Keep the prompt synchronized at load time for JSON and DB
            # catalogues alike.
            dependency_line = (
                "Primary dependency: " + ", ".join(defect.dependency_parts) + "."
                if defect.dependency_parts
                else ""
            )
            note = re.sub(
                r"(?m)^Primary dependency:.*(?:\n|$)",
                dependency_line + ("\n" if dependency_line else ""),
                note,
                count=1,
            )
            # Authority verification is structured policy. Let the model decide
            # the filing evidence first, then apply the authority gate in Python.
            note = re.sub(
                r"(?ims)^\s*legal-source gate\s*[:.—-].*?"
                r"(?=^\s*(?:documents? and portions? to inspect|inspection|"
                r"what the requirement means|defect found|compliant|"
                r"not applicable|needs review|evidence to record)\s*[:.—-]|"
                r"\n\s*\n|\Z)",
                "",
                note,
                count=1,
            )
            note = note.replace(
                ", the Legal-source gate is satisfied, and ",
                ", ",
            )
            note = re.sub(
                r"\s*Apply Defect Found only after the Legal-source gate has been "
                r"satisfied\.",
                "",
                note,
            )
            note = re.sub(
                r"^Legal status: Needs legal verification\..*?"
                r"Also return needs_review when any prerequisite evidence is unavailable\.\s*",
                "",
                note,
                count=1,
                flags=re.DOTALL,
            )
            note = note.replace("After legal verification is completed, ", "")
            note = re.sub(
                r"\s*Apply this outcome only after the Legal-source gate has been "
                r"satisfied; otherwise return Need Review\.",
                "",
                note,
            )
            note = note.replace(
                " This is also the required result while the Legal-source gate remains unsatisfied.",
                "",
            )
        defect = defect.model_copy(
            update={"ai_note": note or None, "legal_verification_status": status}
        )
        if defect.use_explicit_applicability:
            stamped.append(defect)
            continue
        resolved = derive_applicability(defect)
        original_location = defect.location_text or defect.location_source
        stamped.append(
            defect.model_copy(
                update={
                    "applies_to_all_petition_types": resolved.applies_to_all,
                    "agent_filing_types": sorted(resolved.filing_types),
                    "special_category_mode": resolved.special_mode,
                    "special_category_key": resolved.special_key,
                    "use_explicit_applicability": True,
                    "location_text": original_location,
                    "location_source": rewrite_location_source(
                        original_location, catalogue.sources
                    ),
                }
            )
        )
    return catalogue.model_copy(update={"defects": stamped})


def _load_file_catalogue() -> Catalogue:
    path = catalogue_path()
    with path.open(encoding="utf-8") as fh:
        raw = json.load(fh)
    catalogue = _stamp_explicit_applicability(Catalogue.model_validate(raw))
    logger.info(
        "[Scrutiny] Loaded catalogue %s v%s (%s defects) from %s",
        catalogue.catalogue_id,
        catalogue.catalogue_version,
        len(catalogue.defects),
        path,
    )
    return catalogue


def get_catalogue() -> Catalogue:
    source = (
        "file"
        if _use_json_catalogue()
        else ((os.getenv("SCRUTINY_CATALOGUE_SOURCE") or "db").strip().lower())
    )
    if _catalogue_cache.value is None or _catalogue_cache.source != source:
        return refresh_catalogue()
    return _catalogue_cache.value


get_catalogue.cache_clear = _catalogue_cache.clear  # type: ignore[attr-defined]


def _use_json_catalogue() -> bool:
    """The word local, and only that word, selects the checked-in JSON catalogue."""
    return (os.getenv("CATALOGUE_DATABASE_URL") or "").strip().casefold() == "local"


def catalogue_uses_database() -> bool:
    """True when this process loads defects from Postgres."""
    if _use_json_catalogue():
        return False
    source = (os.getenv("SCRUTINY_CATALOGUE_SOURCE") or "db").strip().lower()
    return source == "db"


def refresh_catalogue() -> Catalogue:
    """Load the configured catalogue. DB remains the production default.

    CATALOGUE_DATABASE_URL=local reads scrutiny_harness/rules/sci_registry_defects.v1.json
    and does not open a database connection.
    """
    if _use_json_catalogue():
        catalogue = _load_file_catalogue()
        _catalogue_cache.value = catalogue
        _catalogue_cache.source = "file"
        _catalogue_cache.revision = None
        return catalogue

    source = (os.getenv("SCRUTINY_CATALOGUE_SOURCE") or "db").strip().lower()
    if source == "json":
        catalogue = _load_file_catalogue()
        _catalogue_cache.value = catalogue
        _catalogue_cache.source = "json"
        _catalogue_cache.revision = None
        return catalogue
    if source != "db":
        raise ValueError("SCRUTINY_CATALOGUE_SOURCE must be 'db' or 'json'")
    from .catalogue_db import fetch_catalogue_revision, load_catalogue_from_db

    try:
        revision = fetch_catalogue_revision()
        if (
            _catalogue_cache.value is not None
            and _catalogue_cache.source == "db"
            and _catalogue_cache.revision == revision
        ):
            return _catalogue_cache.value
        catalogue = load_catalogue_from_db(revision)
    except RuntimeError:
        raise
    except Exception as exc:
        logger.exception("[Scrutiny] Database catalogue unavailable")
        raise RuntimeError(
            "Defect catalogue could not be loaded from the database. "
            "Check CATALOGUE_DATABASE_URL connectivity and the catalogue reader's "
            "database permissions; see the preceding error for the exact cause."
        ) from exc

    _catalogue_cache.value = catalogue
    _catalogue_cache.source = "db"
    _catalogue_cache.revision = revision
    logger.info(
        "[Scrutiny] Loaded catalogue %s %s (%s defects) from the database",
        catalogue.catalogue_id,
        catalogue.catalogue_version,
        len(catalogue.defects),
    )
    return catalogue


def normalize_filing_type(filing_type: str | None) -> str:
    """Map classify labels and API Main Category onto one key."""
    raw = (filing_type or "").strip().lower()
    raw = re.sub(r"\s+", " ", raw)
    if not raw:
        return ""
    if raw in _CATEGORY_ALIASES:
        return _CATEGORY_ALIASES[raw]
    # "SLP(Civil)" → "slp (civil)" so the spaced aliases hit.
    spaced = re.sub(r"\s*\(\s*", " (", raw)
    spaced = re.sub(r"\s*\)\s*", ")", spaced).strip()
    if spaced in _CATEGORY_ALIASES:
        return _CATEGORY_ALIASES[spaced]
    collapsed = (
        spaced.replace(" ", "_").replace("-", "_").replace("(", "").replace(")", "")
    )
    collapsed = re.sub(r"_+", "_", collapsed).strip("_")
    return _CATEGORY_ALIASES.get(collapsed, collapsed)


def normalize_court(court: str | None) -> str:
    """Map a court name or code onto the catalogue court code."""
    raw = re.sub(r"\s+", " ", (court or "").strip().lower())
    if not raw:
        return ""
    if raw in {"sci", "supreme", "supreme court", "supreme court of india"}:
        return "sci"
    return raw.replace(" ", "_")


def categories_for_filing_type(filing_type: str | None) -> frozenset[str]:
    """Normalized main_category keys that run for this petition type.

    When sci_case_types.v1.json lists the type, use that sheet's
    Rules Applicable labels. Otherwise fall back to global + family + side.
    """
    normalized = normalize_filing_type(filing_type)
    if not normalized:
        return frozenset()
    spec = get_case_types().get(normalized)
    if spec:
        keys = {"global", normalized}
        for label in spec.get("rules_applicable") or []:
            key = normalize_filing_type(str(label))
            if key:
                keys.add(key)
        return frozenset(keys)
    keys = {"global", normalized}
    for suffix in _SIDE_SUFFIXES:
        if normalized.endswith(suffix):
            parent = normalized[: -len(suffix)]
            if parent:
                keys.add(parent)
            break
    return frozenset(keys)


def _special_label_displays() -> dict[str, str]:
    """Folded phrase to the label scrutiny should keep.

    Case-type and front labels win over the lowercase alias keys, so
    ``Bail Applications/Bail Matters`` stays one category and is not split
    on the slash.
    """
    from ..config import FRONT_SPECIAL_CATEGORIES

    ordered: list[str] = []
    for spec in get_case_types().values():
        for label in spec.get("special_categories") or []:
            text = str(label).strip()
            if text:
                ordered.append(text)
    ordered.extend(FRONT_SPECIAL_CATEGORIES)
    ordered.extend(_SPECIAL_ALIASES)
    by_phrase: dict[str, str] = {}
    for label in ordered:
        phrase = _fold_special_phrase(label)
        if phrase and phrase not in by_phrase:
            by_phrase[phrase] = label
    return by_phrase


def split_special_category_list(value: str | None) -> list[str]:
    """Split a comma-separated request into known special categories.

    A label that itself contains a comma, such as ``Advocates Act, 1961``,
    stays whole. A slash inside one label, such as
    ``Bail Applications/Bail Matters``, is not a separator.
    """
    text = re.sub(r"\s+", " ", (value or "").strip())
    if not text or text.casefold() in _EMPTY_SPECIAL_TOKENS:
        return []
    displays = _special_label_displays()
    labels = sorted(displays.values(), key=len, reverse=True)
    found: list[str] = []
    index = 0
    while index < len(text):
        while index < len(text) and text[index] in " ,;":
            index += 1
        if index >= len(text):
            break
        rest = text[index:]
        matched: str | None = None
        for label in labels:
            if not rest.casefold().startswith(label.casefold()):
                continue
            after = rest[len(label) :]
            if after and after[0] not in " ,;":
                continue
            matched = displays[_fold_special_phrase(label)]
            index += len(label)
            break
        if matched:
            if matched not in found:
                found.append(matched)
            continue
        comma = rest.find(",")
        if comma < 0:
            break
        index += comma + 1
    return found


def normalize_special_category(value: str | None) -> str:
    """Map a frontend or catalogue special-category label onto one key.

    Case, spaces, hyphens, slashes, and parentheses do not matter
    ("APPEAL (ARMED FORCES)" == "appeal armed forces"). Empty, N/A, and
    any phrase that is not a known label return "" — unknown text is never
    assigned to a nearby special.
    """
    raw = re.sub(r"\s+", " ", (value or "").strip().lower())
    if raw in _EMPTY_SPECIAL_TOKENS:
        return ""
    phrase = _fold_special_phrase(value or "")
    if not phrase or phrase in {"n a", "na"}:
        return ""
    return _SPECIAL_BY_PHRASE.get(phrase, "")


def allowed_special_keys(filing_type: str | None) -> frozenset[str]:
    normalized = normalize_filing_type(filing_type)
    spec = get_case_types().get(normalized)
    if not spec:
        return frozenset()
    keys: set[str] = set()
    for label in spec.get("special_categories") or []:
        key = normalize_special_category(str(label))
        if key:
            keys.add(key)
    return frozenset(keys)


def special_categories_for_catalog() -> dict[str, list[str]]:
    """Display labels per API filing type (SLP_CIVIL, …) for the frontend."""
    from extraction_review.config import JUBEEX_FILING_TYPES

    listed: dict[str, list[str]] = {}
    for filing_type in JUBEEX_FILING_TYPES:
        spec = get_case_types().get(normalize_filing_type(filing_type))
        labels = [
            str(label).strip()
            for label in (spec or {}).get("special_categories") or []
            if str(label).strip()
        ]
        listed[filing_type] = labels
    return listed


def _overlay_special_key(defect: Defect) -> str:
    """Main-category labels that also act as a frontend special overlay."""
    if defect.special_category:
        return ""
    for category in defect.main_categories:
        key = normalize_filing_type(category)
        if key in _OVERLAY_SPECIALS:
            return key
        special_key = normalize_special_category(category)
        if special_key in _OVERLAY_SPECIALS:
            return special_key
    return ""


def check_id_sort_key(check_id: str | None) -> tuple[int, str]:
    """Sort spreadsheet NEW CODES: D-1 before D-2 before D-10. Do not invent suffixes."""
    text = str(check_id or "").strip().upper()
    match = re.fullmatch(r"D-?(\d+)([A-Z]*)", text)
    if not match:
        return (10**9, text)
    return (int(match.group(1)), match.group(2))


def enabled_defect_ids() -> tuple[str, ...]:
    raw = os.getenv("SCRUTINY_DEFECTS")
    if not raw or not raw.strip():
        return DEFAULT_ENABLED_DEFECTS
    if raw.strip().lower() == "all":
        return tuple(get_catalogue().defect_order)
    ids = tuple(part.strip().upper() for part in raw.split(",") if part.strip())
    return ids or DEFAULT_ENABLED_DEFECTS


def _applies_to_filing(defect: Defect, normalized_filing_type: str) -> bool:
    if not normalized_filing_type:
        return False
    applicable = categories_for_filing_type(normalized_filing_type)
    for category in defect.main_categories:
        key = normalize_filing_type(category)
        if key and key in applicable:
            return True
    return False


def _applies_to_special(
    defect: Defect,
    filing_type: str | None,
    special_category: str | None,
) -> bool:
    """Gate tagged specials on the frontend value.

    Null / omitted / N/A skips every defect that has a special_category.
    Generic (untagged) defects still run when main_category matches.
    """
    requested = normalize_special_category(special_category)
    tagged = normalize_special_category(defect.special_category)
    overlay = _overlay_special_key(defect)
    allowed = allowed_special_keys(filing_type)

    if tagged:
        return bool(requested) and requested == tagged and requested in allowed

    if overlay == "refiling_defect":
        return bool(requested) and requested == overlay and requested in allowed

    if overlay == "miscellaneous_application":
        if _applies_to_filing(defect, normalize_filing_type(filing_type)):
            return True
        return bool(requested) and requested == overlay and requested in allowed

    return True


def order_parent_then_children(defects: list[Defect]) -> list[Defect]:
    """Run each parent immediately before its children.

    Consecutive OpenRouter calls then share a longer prompt prefix (same
    petition-type system prompt) so the child can reuse the cached parent
    prefix.
    """
    by_id = {d.check_id: d for d in defects}
    children: dict[str, list[Defect]] = {}
    for defect in defects:
        parent_id = defect.parent_check_id
        if parent_id and parent_id in by_id:
            children.setdefault(parent_id, []).append(defect)
    for kids in children.values():
        kids.sort(key=lambda d: (check_id_sort_key(d.check_id), d.check_id))

    roots = [
        d for d in defects if not d.parent_check_id or d.parent_check_id not in by_id
    ]
    roots.sort(key=lambda d: (check_id_sort_key(d.check_id), d.check_id))

    ordered: list[Defect] = []
    seen: set[str] = set()

    def emit(defect: Defect) -> None:
        if defect.check_id in seen:
            return
        seen.add(defect.check_id)
        ordered.append(defect)
        for child in children.get(defect.check_id, []):
            emit(child)

    for root in roots:
        emit(root)
    for defect in defects:
        emit(defect)
    return ordered


def _allowed_check_ids(catalogue: Catalogue) -> set[str]:
    """Database catalogues use is_enabled, narrowed by SCRUTINY_DEFECTS when it is a list."""
    if catalogue.schema_version == "db":
        enabled = {
            defect.check_id.upper() for defect in catalogue.defects if defect.is_enabled
        }
        raw = (os.getenv("SCRUTINY_DEFECTS") or "").strip()
        if not raw or raw.lower() == "all":
            return enabled
        listed = {part.strip().upper() for part in raw.split(",") if part.strip()}
        return enabled & listed
    return {check_id.upper() for check_id in enabled_defect_ids()}


def _specials_allowed(catalogue: Catalogue, filing_type: str | None) -> frozenset[str]:
    if catalogue.petition_specials:
        labels = catalogue.petition_specials.get(normalize_filing_type(filing_type), [])
        return frozenset(
            key
            for key in (normalize_special_category(label) for label in labels)
            if key
        )
    return allowed_special_keys(filing_type)


def _database_layer_matches(
    defect: Defect,
    filing_type: str | None,
    special_category: str | None,
    court: str | None,
) -> bool:
    """Special category, then petition type, then global. Court applies to all three."""
    from .applicability import normalize_special_category

    if (defect.release_stage or "production") != "production":
        return False
    court_code = (defect.court_code or "").strip().lower()
    requested_court = (court or "").strip().lower()
    if requested_court and court_code != requested_court:
        return False
    if defect.special_category:
        requested = normalize_special_category(special_category)
        return bool(
            requested
            and requested == normalize_special_category(defect.special_category)
        )
    if defect.is_global:
        return True
    normalized = normalize_filing_type(filing_type)
    return bool(normalized and normalized in set(defect.agent_filing_types))


def defects_for_filing_type(
    filing_type: str | None,
    special_category: str | None = None,
    court: str | None = None,
    defects: list[Defect] | None = None,
) -> list[Defect]:
    from .applicability import defect_applies, derive_applicability

    catalogue = get_catalogue()
    allowed = _allowed_check_ids(catalogue)
    specials = _specials_allowed(catalogue, filing_type)
    court_code = normalize_court(court) or (
        "sci" if catalogue.schema_version == "db" else ""
    )
    pool = catalogue.defects if defects is None else defects

    selected = []
    for defect in pool:
        if defect.check_id.upper() not in allowed:
            continue
        if defect.selection_source == "db":
            matches = _database_layer_matches(
                defect, filing_type, special_category, court_code
            )
        else:
            matches = defect_applies(
                derive_applicability(defect),
                filing_type,
                special_category,
                specials,
            )
        if matches:
            selected.append(defect)
    selected = order_parent_then_children(selected)

    unknown = allowed - {d.check_id for d in catalogue.defects}
    if unknown:
        logger.warning(
            "[Scrutiny] SCRUTINY_DEFECTS lists unknown check ids: %s",
            ", ".join(sorted(unknown)),
        )
    logger.info(
        "[Scrutiny] Petition type %s special %s selected %s defect(s) from main_category {%s}",
        filing_type or "(missing)",
        special_category or "(none)",
        len(selected),
        ", ".join(sorted(categories_for_filing_type(filing_type))),
    )
    return selected


def is_supported_filing_type(filing_type: str | None) -> bool:
    return bool(defects_for_filing_type(filing_type))
