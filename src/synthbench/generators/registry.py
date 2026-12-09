"""Name -> generator class registry. New generators register with `@register` and become available
to configs, the CLI, SageMaker jobs, and the inference service without touching any of them."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypeVar

from synthbench.data.schema import Schema
from synthbench.exceptions import GeneratorError
from synthbench.generators.base import Generator, read_metadata

_REGISTRY: dict[str, type[Generator]] = {}
G = TypeVar("G", bound=type[Generator])


def register(cls: G) -> G:
    if cls.name in _REGISTRY:
        raise GeneratorError(f"generator {cls.name!r} registered twice")
    _REGISTRY[cls.name] = cls
    return cls


def available() -> list[str]:
    return sorted(_REGISTRY)


def get(name: str) -> type[Generator]:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise GeneratorError(f"unknown generator {name!r}; available: {available()}") from None


def create(name: str, schema: Schema, seed: int = 7, **params: Any) -> Generator:
    return get(name)(schema, seed, **params)


def load(directory: Path) -> Generator:
    """Load any saved generator; the class is resolved from the artifact's metadata."""
    return get(read_metadata(directory)["generator"]).load(directory)
