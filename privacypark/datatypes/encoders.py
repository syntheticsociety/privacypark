"""Encoder type definitions for type checking."""

from typing import Literal


NominalEncoderType = Literal["passthrough", "OrdinalEncoder"]
ContinuousEncoderType = Literal["minmax", "kbin", "passthrough"]
