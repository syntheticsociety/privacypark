"""Tests for the core exceptions module."""

import pytest

from privacypark.core.exceptions import (
    ExceptionGroup,
    ModelClassFormatError,
    ModelNotFoundError,
    PrivacyParkError,
    ProviderNotFoundError,
    is_expected_failure,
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


def test_our_own_errors_are_expected_failures() -> None:
    assert is_expected_failure(ModelNotFoundError("model"))
    assert not is_expected_failure(ValueError("something we did not foresee"))


def test_expected_failures_are_followed_through_wrappers() -> None:
    ours = ModelNotFoundError("model")
    theirs = ValueError("unforeseen")

    assert is_expected_failure(ExceptionGroup("all ours", [ours, ModelNotFoundError("other")]))
    assert not is_expected_failure(ExceptionGroup("one is not", [ours, theirs]))
    # modules/base/module.py reports subtask failures as RuntimeError raised *from* the real cause
    wrapped_ours = RuntimeError("Task 'x' failed")
    wrapped_ours.__cause__ = ExceptionGroup("subtasks", [ours])
    assert is_expected_failure(wrapped_ours)

    wrapped_theirs = RuntimeError("Task 'x' failed")
    wrapped_theirs.__cause__ = theirs
    assert not is_expected_failure(wrapped_theirs)

    assert not is_expected_failure(RuntimeError("no cause at all"))
