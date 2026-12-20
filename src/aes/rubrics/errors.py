"""Error types for rubric extraction, validation and condition generation."""

from __future__ import annotations


class RubricError(ValueError):
    """Base class for rubric pipeline failures."""


class RubricExtractionError(RubricError):
    """Raised when the source DOCX cannot be parsed as the documented rubric."""


class RubricSourceHashError(RubricExtractionError):
    """Raised when the source DOCX SHA-256 does not match the documented value."""


class RubricValidationError(RubricError):
    """Raised when canonical rubric or condition payload content is invalid."""


class RubricMappingError(RubricValidationError):
    """Raised when a shuffle mapping is missing, non-bijective or has fixed points."""
