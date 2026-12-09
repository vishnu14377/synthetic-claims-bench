"""Experiment tracking interface and the run manifest recorded for lineage and reproducibility."""

from __future__ import annotations

import math
import platform
import shutil
import subprocess
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any, Protocol

TRACKED_PACKAGES = ("synthbench", "sdv", "torch", "scikit-learn", "pandas", "numpy")


@dataclass(frozen=True)
class RunManifest:
    """Everything needed to explain where a result came from: code, config, data, and environment."""

    run_id: str
    started_at: str
    config_fingerprint: str
    data_fingerprint: str
    git_commit: str | None
    git_dirty: bool | None  # uncommitted changes when the run started: the commit alone does not reproduce it
    python: str
    packages: dict[str, str]
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(cls, config_fingerprint: str, data_fingerprint: str, **extra: Any) -> RunManifest:
        started = datetime.now(UTC)
        return cls(
            run_id=f"{started:%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}",
            started_at=started.isoformat(),
            config_fingerprint=config_fingerprint,
            data_fingerprint=data_fingerprint,
            git_commit=_git("rev-parse", "HEAD"),
            git_dirty=_dirty(),
            python=platform.python_version(),
            packages={p: _version(p) for p in TRACKED_PACKAGES},
            extra=extra,
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class Tracker(Protocol):
    """Minimal tracking surface the pipeline depends on; backends: local filesystem, MLflow."""

    @property
    def run_dir(self) -> Path: ...

    def start(self, manifest: RunManifest, params: dict[str, Any]) -> None: ...

    def log_metrics(self, metrics: dict[str, float], prefix: str = "") -> None: ...

    def log_artifact(self, path: Path) -> None: ...

    def finish(self, status: str) -> None: ...


def flatten(tree: dict[str, Any], prefix: str = "") -> dict[str, float]:
    """Flatten nested metric dicts to dotted keys, keeping only finite numbers."""
    out: dict[str, float] = {}
    for key, value in tree.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, f"{name}."))
        elif isinstance(value, int | float) and math.isfinite(value):  # bools are ints: logged as 0/1
            out[name] = float(value)
    return out


def _git(*args: str) -> str | None:
    git = shutil.which("git")
    if git is None:
        return None
    try:
        result = subprocess.run([git, *args], capture_output=True, text=True, timeout=5, check=True)  # noqa: S603
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def _dirty() -> bool | None:
    status = _git("status", "--porcelain", "--untracked-files=no")
    return None if status is None else bool(status)


def _version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "not-installed"
