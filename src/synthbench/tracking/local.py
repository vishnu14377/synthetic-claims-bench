"""Filesystem tracker: one directory per run, readable without any tracking server.

runs/<run_id>/
  manifest.json    code, config and data fingerprints, package versions
  config.json      the fully resolved config
  metrics.jsonl    one line per logged metric batch (append-only)
  status.json      running | succeeded | failed
  ...              artifacts (generators/, samples/, report.md, metrics.json)
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

from synthbench.tracking.base import RunManifest


class LocalTracker:
    def __init__(self, root: Path) -> None:
        self._root = root
        self._run_dir: Path | None = None

    @property
    def run_dir(self) -> Path:
        if self._run_dir is None:
            raise RuntimeError("tracker not started")
        return self._run_dir

    def start(self, manifest: RunManifest, params: dict[str, Any]) -> None:
        self._run_dir = self._root / manifest.run_id
        self._run_dir.mkdir(parents=True, exist_ok=False)
        _write_json(self._run_dir / "manifest.json", manifest.as_dict())
        _write_json(self._run_dir / "config.json", params)
        self._status("running")

    def log_metrics(self, metrics: dict[str, float], prefix: str = "") -> None:
        line = {"ts": time.time(), **{f"{prefix}{k}": v for k, v in metrics.items()}}
        with (self.run_dir / "metrics.jsonl").open("a") as fh:
            fh.write(json.dumps(line) + "\n")

    def log_artifact(self, path: Path) -> None:
        if path.resolve().is_relative_to(self.run_dir.resolve()):
            return  # already written inside the run directory
        target = self.run_dir / path.name
        if path.is_dir():
            shutil.copytree(path, target, dirs_exist_ok=True)
        else:
            shutil.copy2(path, target)

    def finish(self, status: str) -> None:
        self._status(status)

    def _status(self, status: str) -> None:
        _write_json(self.run_dir / "status.json", {"status": status, "updated_at": time.time()})


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str))
    tmp.replace(path)
