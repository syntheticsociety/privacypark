from enum import Enum
import logging

import pandas as pd

from pydantic import BaseModel, Field, model_validator


log = logging.getLogger(__name__)


class FeatureType(str, Enum):
    continuous = "continuous"
    ordinal = "ordinal"
    nominal = "nominal"


class NominalEncoderType(str, Enum):
    OneHotEncoder = "OneHotEncoder"
    OrdinalEncoder = "OrdinalEncoder"


class Action(str, Enum):
    warn = "warn"
    error = "error"
    ignore = "ignore"


class PreprocessingConfig(BaseModel):
    missing_ordinal_categories: Action = Field(default=Action.ignore)
    missing_ordinal_categories_in_data: Action = Field(default=Action.error)
    continuous_binning: int = 32


class DomainConfig(BaseModel):
    """
    Configuration for a domain, including:
        - features: Maps column names to feature types
        - features_categories: Maps ordinal columns to their ordered categories
        - preprocessing: Configuration options including:
            - missing_ordinal_categories: "warn", "ignore", "error" (default: "ignore")
            - missing_ordinal_categories_in_data: "warn", "ignore", "error" (default: "error")
            - continuous_binning: Number of bins for continuous features (default: 32)
    """
    features: dict[str, FeatureType]
    features_categories: dict[str, list[str]] | None = Field(default_factory=dict)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)

    @staticmethod
    def _format_ordinal_categories_message(missing_cols: list[str]) -> str:
        return (
            f"[DomainConfig] Missing category ordering for ordinal features: {missing_cols}. "
            "Ensure you provide an ordered list of categories for proper ordinal encoding."
        )

    @model_validator(mode="after")
    def check_features_keys(self):
        missing_keys = set(self.features_categories) - set(self.features)
        if missing_keys:
            msg = f"[DomainConfig] Keys {missing_keys} in features_categories are not present in features"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_ordinal_categories(self):
        missing_ordinal_cats = [
            col for col in self.features if self.features[col] == FeatureType.ordinal
            and col not in self.features_categories
        ]
        if missing_ordinal_cats:
            msg = self._format_ordinal_categories_message(missing_ordinal_cats)
            if self.preprocessing.missing_ordinal_categories == Action.error:
                raise ValueError(msg)
            if self.preprocessing.missing_ordinal_categories == Action.warn:
                log.warning(msg)
        return self


    def validate_dataset(self, df: pd.DataFrame) -> None:
        """
        Check that the columns in the DataFrame match the features in the domain configuration.
        """
        df_columns = set(df.columns)
        domain_columns = set(self.features.keys())
        if df_columns != domain_columns:
            msg = (
                f"The domain configuration ({len(domain_columns)} features) and DataFrame columns "
                f"({len(df_columns)}) do not match. Mismatched columns: {df_columns.symmetric_difference(domain_columns)}."
            )
            if df_columns - domain_columns:
                msg += f" The following features are missing in the domain configuration: {df_columns - domain_columns}."
            if domain_columns - df_columns:
                msg += f" The following features are missing in the DataFrame: {domain_columns - df_columns}."
            raise ValueError(msg)

        if self.features_categories:
            for col, categories in self.features_categories.items():
                unique_values = df[col].unique()
                if set(categories) != set(unique_values):
                    msg = (
                        f"The ordinal categories for feature '{col}' in the domain configuration "
                        f"do not match the unique values in the DataFrame. "
                        f"Domain categories: {categories}, DataFrame unique values: {unique_values}."
                    )
                    if self.preprocessing.missing_ordinal_categories_in_data == Action.warn:
                        log.warning(msg)
                    elif self.preprocessing.missing_ordinal_categories_in_data == Action.ignore:
                        continue
                    else:
                        raise ValueError(msg)
