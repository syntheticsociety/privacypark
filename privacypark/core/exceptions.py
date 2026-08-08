"""Custom exceptions for privacypark"""

import sys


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
        accepted_msg = f"accepts: {', '.join(accepted)}" if accepted else "accepts no parameters"
        super().__init__(f"Unknown {section} {unknown_msg}: {hook_name} {accepted_msg}.")


class ProviderNotFoundError(PrivacyParkError):
    """Error when a requested provider is not found."""

    def __init__(self, provider_name: str, available_providers: list[str] | None = None) -> None:
        message = f"Provider not found: {provider_name}"
        if available_providers:
            message += f". Available providers: {', '.join(available_providers)}"
        super().__init__(message)
