"""Custom exceptions for privacypark"""


class PrivacyParkError(Exception):
    """Base class for all privacypark exceptions."""


class ConfigurationError(PrivacyParkError):
    """Error in the workflow configuration."""


class RegistryError(PrivacyParkError):
    """Error in the registry."""


class ModelClassFormatError(PrivacyParkError):
    """Error when a model class is not formatted correctly."""

    def __init__(self, model_class: str) -> None:
        super().__init__(f"Model name must be in the format 'provider:model', but received: {model_class}")


class ModelNotFoundError(PrivacyParkError):
    """Error when a requested model is not found."""

    def __init__(self, model_name: str) -> None:
        super().__init__(f"Model not found: {model_name}")


class ProviderNotFoundError(PrivacyParkError):
    """Error when a requested provider is not found."""

    def __init__(self, provider_name: str, available_providers: list[str] | None = None) -> None:
        message = f"Provider not found: {provider_name}"
        if available_providers:
            message += f". Available providers: {', '.join(available_providers)}"
        super().__init__(message)


class DatasetError(PrivacyParkError):
    """Error related to dataset processing."""


class PreprocessingError(PrivacyParkError):
    """Error during data preprocessing."""


class GenerationError(PrivacyParkError):
    """Error during synthetic data generation."""


class ModuleError(PrivacyParkError):
    """Error in a module execution."""
