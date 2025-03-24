from dataclasses import dataclass, field
from typing import Any

from yarl import Query


@dataclass
class Settings:
    nprocs: int = 1
    seed: int | None = None
    modules: list[str] = field(default_factory=list)


@dataclass
class Dataset:
    filename: str = ""
    secret_attr: str | None = None
    secret_val: int | str | None = None
    domain: str | None = None


@dataclass
class Generator:
    model: str
    model_params: dict[str, Any] = field(default_factory=dict)
    gen_params: dict[str, Any] = field(default_factory=dict)
    fit_params: dict[str, Any] = field(default_factory=dict)
    runtime_env: dict[str, Any] | None = None
    name: str | None = None  # TODO: deprecate this field in the future

    def __post_init__(self):
        if self.model.count(":") != 1:
            raise ValueError("model must be in the format 'module:Class'")


@dataclass
class EvaluationModule:
    reps: int = 1
    symlink_orig: bool = False
    orig_count: int | None = None
    synth_count: int | None = None
    output_path: str = "./evaluation/"


@dataclass
class MembershipInferenceModule:
    reps: int = 1
    orig_count: int = 1000
    ref_count: int = 1000
    synth_count: int = 500
    output_path: str = "./membership_inference/"
    classifier: dict[str, Any] = field(default_factory=dict)
    target_size: int = 1000


@dataclass
class QueryConfig:
    k: int = 3
    count: int = 1000

@dataclass
class AttributeInferenceModule:
    orig_count: int = 1000
    reps: int = 1
    output_path: str = "./attribute_inference/"
    queries: QueryConfig = field(default_factory=QueryConfig)

@dataclass
class Modules:
    evaluation: EvaluationModule | None = None
    membership_inference: MembershipInferenceModule | None = None
    attribute_inference: AttributeInferenceModule | None = None


@dataclass
class WorkflowConfig:
    settings: Settings = field(default_factory=Settings)
    dataset: Dataset = field(default_factory=Dataset)
    generators: dict[str, Generator] = field(default_factory=dict)
    modules: Modules = field(default_factory=Modules)
