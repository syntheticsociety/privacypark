"""Tests for the core exceptions module."""

import pytest

from privacypark.core.exceptions import (
    ConfigurationError,
    DatasetError,
    GenerationError,
    ModelNotFoundError,
    ModuleError,
    PreprocessingError,
    PrivacyParkError,
    ProviderNotFoundError,
)


def test_base_exception():
    """Test that the base exception can be raised and caught."""
    # Direct raise
    with pytest.raises(PrivacyParkError):
        raise PrivacyParkError("Base error")

    # Subclass catching
    with pytest.raises(PrivacyParkError):
        raise ModelNotFoundError("model")


def test_model_not_found_error():
    """Test ModelNotFoundError initialization and message."""
    error = ModelNotFoundError("test_model")
    assert "Model not found: test_model" in str(error)

    # Can be caught as PrivacyParkError
    with pytest.raises(PrivacyParkError):
        raise error


def test_provider_not_found_error():
    """Test ProviderNotFoundError initialization and message."""
    # Basic error
    error = ProviderNotFoundError("test_provider")
    assert "Provider not found: test_provider" in str(error)

    # With available providers
    error = ProviderNotFoundError("test_provider", ["provider1", "provider2"])
    assert "Provider not found: test_provider" in str(error)
    assert "Available providers: provider1, provider2" in str(error)


def test_configuration_error():
    """Test ConfigurationError."""
    error = ConfigurationError("Invalid configuration")
    assert "Invalid configuration" in str(error)


def test_dataset_error():
    """Test DatasetError."""
    error = DatasetError("Dataset error")
    assert "Dataset error" in str(error)


def test_preprocessing_error():
    """Test PreprocessingError."""
    error = PreprocessingError("Preprocessing error")
    assert "Preprocessing error" in str(error)


def test_generation_error():
    """Test GenerationError."""
    error = GenerationError("Generation error")
    assert "Generation error" in str(error)


def test_module_error():
    """Test ModuleError."""
    error = ModuleError("Module error")
    assert "Module error" in str(error)


def test_exception_hierarchy():
    """Test that the exception hierarchy works correctly."""
    # All exceptions should be subclasses of PrivacyParkError
    assert issubclass(ModelNotFoundError, PrivacyParkError)
    assert issubclass(ProviderNotFoundError, PrivacyParkError)
    assert issubclass(ConfigurationError, PrivacyParkError)
    assert issubclass(DatasetError, PrivacyParkError)
    assert issubclass(PreprocessingError, PrivacyParkError)
    assert issubclass(GenerationError, PrivacyParkError)
    assert issubclass(ModuleError, PrivacyParkError)
