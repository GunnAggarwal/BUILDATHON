"""
JEDAI Validation Utilities

Generic validation functions for range checks, schema conformance,
and parameter sanity testing used across agents and services.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ValidationError

from src.utils.logger import get_logger

log = get_logger(__name__)


def validate_range(
    value: float,
    min_val: float,
    max_val: float,
    name: str = "value",
) -> bool:
    """
    Check if a value is within [min_val, max_val].

    Args:
        value: The value to check.
        min_val: Minimum acceptable value (inclusive).
        max_val: Maximum acceptable value (inclusive).
        name: Human-readable name for error messages.

    Returns:
        True if within range.

    Raises:
        ValueError: If out of range.
    """
    if not (min_val <= value <= max_val):
        raise ValueError(
            f"{name} = {value} is out of range [{min_val}, {max_val}]"
        )
    return True


def validate_positive(value: float, name: str = "value") -> bool:
    """Check that a value is strictly positive."""
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return True


def validate_non_negative(value: float, name: str = "value") -> bool:
    """Check that a value is >= 0."""
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return True


def safe_validate_model(
    model_class: type[BaseModel],
    data: dict[str, Any],
) -> tuple[BaseModel | None, list[str]]:
    """
    Attempt to validate data against a Pydantic model.

    Returns:
        Tuple of (validated_model_or_None, list_of_error_strings).
        If validation succeeds, errors list is empty.
    """
    try:
        instance = model_class.model_validate(data)
        return instance, []
    except ValidationError as e:
        errors = []
        for err in e.errors():
            loc = " -> ".join(str(x) for x in err["loc"])
            errors.append(f"{loc}: {err['msg']}")
        log.warning(
            "schema_validation_failed",
            model=model_class.__name__,
            error_count=len(errors),
        )
        return None, errors


def validate_recommendations(
    recommendations: list[dict[str, Any]],
    valid_parameters: set[str],
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    Validate a list of raw recommendation dicts.

    Checks:
    - Required fields present (parameter, current_value, recommended_value, reason, confidence)
    - Parameter name is in the valid set
    - Confidence is between 0 and 1
    - Values are numeric

    Returns:
        Tuple of (valid_recommendations, rejection_reasons).
    """
    valid = []
    rejections = []

    required_fields = {"parameter", "current_value", "recommended_value", "reason", "confidence"}

    for i, rec in enumerate(recommendations):
        missing = required_fields - set(rec.keys())
        if missing:
            rejections.append(f"Recommendation {i}: missing fields {missing}")
            continue

        if rec["parameter"] not in valid_parameters:
            rejections.append(
                f"Recommendation {i}: unknown parameter '{rec['parameter']}'"
            )
            continue

        try:
            conf = float(rec["confidence"])
            if not (0 <= conf <= 1):
                rejections.append(
                    f"Recommendation {i}: confidence {conf} not in [0, 1]"
                )
                continue
        except (ValueError, TypeError):
            rejections.append(
                f"Recommendation {i}: confidence '{rec['confidence']}' is not numeric"
            )
            continue

        try:
            float(rec["current_value"])
            float(rec["recommended_value"])
        except (ValueError, TypeError):
            rejections.append(
                f"Recommendation {i}: values must be numeric"
            )
            continue

        valid.append(rec)

    return valid, rejections
