"""Synthetic data generators. Importing this package registers all built-in generators."""

from synthbench.generators import diffusion, sdv_models  # noqa: F401  (import registers the classes)
from synthbench.generators.base import Generator, GeneratorParams
from synthbench.generators.registry import available, create, get, load, register

__all__ = ["Generator", "GeneratorParams", "available", "create", "get", "load", "register"]
