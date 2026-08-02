"""Tests for the core exceptions module."""

import pytest

from privacypark.core.exceptions import (
    ModelClassFormatError,
    ModelNotFoundError,
    PrivacyParkError,
    ProviderNotFoundError,
)


def test_base_exception() -> None:
    """Test base exception functionality."""
    with pytest.raises(PrivacyParkError, match="Base error"):
        raise PrivacyParkError("Base error")

    # Subclass catching
    with pytest.raises(PrivacyParkError):
        raise ModelNotFoundError("model")


def test_model_not_found_error() -> None:
    """Test ModelNotFoundError initialization and message."""
    with pytest.raises(ModelNotFoundError, match="Model not found: test_model"):
        raise ModelNotFoundError("test_model")


def test_model_class_format_error() -> None:
    with pytest.raises(ModelClassFormatError, match=r"provider:model.*bad-model"):
        raise ModelClassFormatError("bad-model")


@pytest.mark.parametrize(
    ("provider", "available", "expected"),
    [
        ("test_provider", None, "Provider not found: test_provider"),
        (
            "test_provider",
            ["provider1", "provider2"],
            "Provider not found: test_provider.*Available providers: provider1, provider2",
        ),
    ],
)
def test_provider_not_found_error(provider: str, available: list[str] | None, expected: str) -> None:
    """Test ProviderNotFoundError with different configurations."""
    with pytest.raises(ProviderNotFoundError, match=expected):
        raise ProviderNotFoundError(provider, available)


@pytest.mark.parametrize(
    "exception_class",
    [
        ModelClassFormatError,
        ModelNotFoundError,
        ProviderNotFoundError,
    ],
)
def test_exception_hierarchy(exception_class: type[PrivacyParkError]) -> None:
    """Test that all exceptions inherit from PrivacyParkError."""
    assert issubclass(exception_class, PrivacyParkError)
