"""Project-specific exceptions."""

from __future__ import annotations


class CampusSocialError(Exception):
    """Base error for campus_social."""


class DataValidationError(CampusSocialError):
    """Raised when input data does not match the expected schema."""


class NativeUnavailableWarning(RuntimeWarning):
    """Warning category used when the native extension is unavailable."""
