"""Custom exceptions for privacypark"""

import sys

from pathlib import Path


if sys.version_info >= (3, 11):
    from builtins import BaseExceptionGroup, ExceptionGroup  # noqa: F401
else:
    from exceptiongroup import BaseExceptionGroup, ExceptionGroup  # noqa: F401


class PrivacyParkError(Exception):
    """Base class for all privacypark exceptions."""


class ModelClassFormatError(PrivacyParkError):
    """Error when a model class is not formatted correctly."""

    def __init__(self, model_class: str) -> None:
        super().__init__(f"Model name must be in the format 'provider:model', but received: {model_class}")


class ModelNotFoundError(PrivacyParkError):
    """Error when a requested model is not found."""

    def __init__(self, model_name: str) -> None:
        super().__init__(f"Model not found: {model_name}")


class UnknownParameterError(PrivacyParkError):
    """Error when an actor receives a parameter that it does not accept."""

    def __init__(self, section: str, unknown: list[str], accepted: list[str], hook_name: str) -> None:
        unknown_msg = ", ".join(repr(name) for name in unknown)
        accepted_msg = (
            f"accepts: {', '.join(accepted)}" if accepted else "declares no parameters (they must be keyword-only)"
        )
        super().__init__(f"Unknown {section} {unknown_msg}: {hook_name} {accepted_msg}.")


_RESUME_ADVICE = "Continuing would mix results from two configurations. Delete the output directory or restore the previous configuration."


class CheckpointConfigMismatchError(PrivacyParkError, ValueError):
    """Error when a run would reuse results written from a different configuration."""

    def __init__(self, manifest_path: Path, differences: list[str]) -> None:
        changes = "\n".join(f"  - {difference}" for difference in differences)
        super().__init__(
            f"The workflow configuration changed since the results in {manifest_path.parent} were started:\n"
            f"{changes}\n{_RESUME_ADVICE} The previous configuration is recorded in {manifest_path.name}."
        )


class UnrecordedCheckpointsError(PrivacyParkError, ValueError):
    """Error when results exist but no manifest records the configuration that produced them."""

    def __init__(self, manifest_path: Path) -> None:
        super().__init__(
            f"{manifest_path.parent} already holds results, but no {manifest_path.name} records the "
            f"configuration that produced them. {_RESUME_ADVICE}"
        )


class CPUOnlyProviderError(PrivacyParkError, ValueError):
    """Raised when a generator reserves a GPU from a provider that cannot use one."""

    def __init__(self, generator: str, provider: str, requested: float) -> None:
        super().__init__(
            f"Generator '{generator}' sets num_gpus={requested:g}, but provider '{provider}' is CPU-only "
            f"and cannot use a GPU. Remove 'num_gpus' or set it to 0."
        )


class ProviderNotFoundError(PrivacyParkError):
    """Error when a requested provider is not found."""

    def __init__(self, provider_name: str, available_providers: list[str] | None = None) -> None:
        message = f"Provider not found: {provider_name}"
        if available_providers:
            message += f". Available providers: {', '.join(available_providers)}"
        super().__init__(message)


def is_expected_failure(error: BaseException) -> bool:
    """Check if an exception is an expected failure raised by privacypark."""
    if isinstance(error, PrivacyParkError):
        return True
    if isinstance(error, BaseExceptionGroup):
        return bool(error.exceptions) and all(is_expected_failure(nested) for nested in error.exceptions)
    return error.__cause__ is not None and is_expected_failure(error.__cause__)
