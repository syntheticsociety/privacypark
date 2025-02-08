from enum import Enum
import logging

from pydantic import BaseModel, Field, model_validator


log = logging.getLogger(__name__)


class FeatureType(str, Enum):
    continuous = "continuous"
    ordinal = "ordinal"
    nominal = "nominal"


class NominalEncoderType(str, Enum):
    OneHotEncoder = "OneHotEncoder"
    OrdinalEncoder = "OrdinalEncoder"


class MissingOrdinalCategories(str, Enum):
    warn = "warn"
    error = "error"
    ignore = "ignore"


class PreprocessingConfig(BaseModel):
    nominal_encoder: NominalEncoderType = Field(default=NominalEncoderType.OneHotEncoder)
    missing_ordinal_categories: MissingOrdinalCategories = Field(
        default=MissingOrdinalCategories.ignore
    )


class DomainConfig(BaseModel):
    """
    Configuration for a domain, including:
        - features: Maps column names to feature types
        - features_ordinal_categories: Maps ordinal columns to their ordered categories
        - preprocessing: Configuration options including:
            - nominal_encoder: "OneHotEncoder" or "OrdinalEncoder"
            - missing_ordinal_categories: "warn", "ignore", "error" (default: "ignore")
    """
    features: dict[str, FeatureType]
    features_ordinal_categories: dict[str, list[str]] | None = Field(default_factory=dict)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)

    @staticmethod
    def _format_ordinal_categories_message(missing_cols: list[str]) -> str:
        return (
            f"[DomainConfig] Missing category ordering for ordinal features: {missing_cols}. "
            "Ensure you provide an ordered list of categories for proper ordinal encoding."
        )

    @model_validator(mode="after")
    def check_features_ordinal_keys(self):
        missing_keys = set(self.features_ordinal_categories) - set(self.features)
        if missing_keys:
            msg = f"[DomainConfig] Keys {missing_keys} in features_ordinal_categories are not present in features"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_ordinal_categories(self):
        missing_ordinal_cats = [
            col for col in self.features if self.features[col] == FeatureType.ordinal
            and col not in self.features_ordinal_categories
        ]
        if missing_ordinal_cats:
            msg = self._format_ordinal_categories_message(missing_ordinal_cats)
            if self.preprocessing.missing_ordinal_categories == MissingOrdinalCategories.error:
                raise ValueError(msg)
            if self.preprocessing.missing_ordinal_categories == MissingOrdinalCategories.warn:
                log.warning(msg)
        return self
