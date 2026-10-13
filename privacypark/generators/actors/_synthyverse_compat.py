"""Small fixes for Synthyverse 0.2.7."""

from types import MethodType
from typing import Any


def _make_tabdiff_diffusion(generator: Any) -> Any:
    from synthyverse.generators.tabdiff_generator.transformer import Tokenizer

    diffusion = type(generator)._make_diffusion(generator)  # noqa: SLF001
    for module in diffusion.modules():
        if isinstance(module, Tokenizer) and not module.category_ends.numel():
            # Empty categories produce an offset [0], but no categorical tokens.
            module.category_offsets = module.category_offsets[:0]
    return diffusion


def fix_tabdiff(generator: Any) -> None:
    """Remove the spurious categorical offset from numeric-only tokenizers."""
    generator._make_diffusion = MethodType(_make_tabdiff_diffusion, generator)  # noqa: SLF001
