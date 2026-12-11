"""Exception hierarchy. Callers catch `SynthBenchError` to handle any library failure in one place."""

from __future__ import annotations


class SynthBenchError(Exception):
    """Base class for all errors raised by synthbench."""


class ConfigError(SynthBenchError):
    """A configuration file or value is invalid."""


class DataContractError(SynthBenchError):
    """Input data violates the declared schema contract."""

    def __init__(self, violations: list[str]) -> None:
        self.violations = violations
        super().__init__("data contract violated:\n  - " + "\n  - ".join(violations))


class GeneratorError(SynthBenchError):
    """A generator failed to fit, sample, save or load."""


class GeneratorOutputError(GeneratorError):
    """A fitted generator produced rows that break the data contract: a model fault, not a caller's."""


class GeneratorNotFittedError(GeneratorError):
    """`sample` or `save` was called before `fit`."""


class TargetCollapsedError(SynthBenchError):
    """A training table contains only one target class, so no classifier can be trained on it."""


class ArtifactError(SynthBenchError):
    """A persisted model artifact is missing, corrupt, or incompatible with this version."""
