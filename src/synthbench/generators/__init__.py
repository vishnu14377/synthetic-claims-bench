"""Generator registry: name -> factory."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from synthbench.data import Schema
from synthbench.generators.base import Generator
from synthbench.generators.diffusion import DiffusionConfig, DiffusionGenerator
from synthbench.generators.sdv_models import CTGANGenerator, GaussianCopulaGenerator, TVAEGenerator

Factory = Callable[..., Generator]


def _diffusion(schema: Schema, seed: int = 7, **params: Any) -> Generator:
    return DiffusionGenerator(schema, seed, DiffusionConfig(**params))


REGISTRY: dict[str, Factory] = {
    "gaussian_copula": GaussianCopulaGenerator,
    "ctgan": CTGANGenerator,
    "tvae": TVAEGenerator,
    "diffusion": _diffusion,
}


def make_generator(name: str, schema: Schema, seed: int = 7, **params: Any) -> Generator:
    if name not in REGISTRY:
        raise KeyError(f"unknown generator {name!r}; choose from {sorted(REGISTRY)}")
    return REGISTRY[name](schema, seed, **params)


__all__ = ["Generator", "REGISTRY", "make_generator"]
