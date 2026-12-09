from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import pytest

from synthbench.config import TrackingConfig
from synthbench.exceptions import ConfigError
from synthbench.logging_config import JsonFormatter, TextFormatter, configure_logging
from synthbench.tracking import LocalTracker, RunManifest, create_tracker, flatten


def test_flatten_keeps_finite_numbers_only() -> None:
    tree = {"a": 1, "b": {"c": 0.5, "d": float("nan"), "e": "text"}, "ok": True, "inf": float("inf")}
    assert flatten(tree) == {"a": 1.0, "b.c": 0.5, "ok": 1.0}


def test_manifest_records_lineage() -> None:
    manifest = RunManifest.create("cfg123", "data456", train_rows=10)
    assert manifest.config_fingerprint == "cfg123" and manifest.data_fingerprint == "data456"
    assert manifest.packages["synthbench"] != "not-installed"
    assert manifest.as_dict()["extra"] == {"train_rows": 10}


def test_local_tracker_writes_run_directory(tmp_path: Path) -> None:
    tracker = LocalTracker(tmp_path)
    with pytest.raises(RuntimeError, match="not started"):
        _ = tracker.run_dir
    tracker.start(RunManifest.create("c", "d"), {"seed": 7})
    tracker.log_metrics({"score": 0.7}, prefix="ctgan.")
    external = tmp_path / "notes.txt"
    external.write_text("hi")
    tracker.log_artifact(external)
    tracker.finish("succeeded")
    run = tracker.run_dir
    assert json.loads((run / "status.json").read_text())["status"] == "succeeded"
    assert json.loads((run / "metrics.jsonl").read_text().splitlines()[0])["ctgan.score"] == 0.7
    assert (run / "notes.txt").exists() and (run / "manifest.json").exists()


def test_create_tracker_defaults_to_local(tmp_path: Path) -> None:
    assert isinstance(create_tracker(TrackingConfig(output_dir=tmp_path)), LocalTracker)


def test_mlflow_backend_without_extra_is_a_config_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "mlflow", None)  # makes `import mlflow` raise ImportError
    with pytest.raises(ConfigError, match="synthbench\\[mlflow\\]"):
        create_tracker(TrackingConfig(output_dir=tmp_path, backend="mlflow"))


def _record(msg: str, **extra: object) -> logging.LogRecord:
    record = logging.LogRecord("synthbench.test", logging.INFO, __file__, 1, msg, None, None)
    record.__dict__.update(extra)
    return record


def test_json_formatter_includes_structured_fields() -> None:
    payload = json.loads(JsonFormatter().format(_record("model finished", generator="ctgan", score=0.7)))
    assert payload["msg"] == "model finished" and payload["generator"] == "ctgan" and payload["level"] == "INFO"


def test_text_formatter_appends_fields() -> None:
    assert TextFormatter().format(_record("done", rows=5)).endswith("done rows=5")


def test_configure_logging_installs_single_handler() -> None:
    configure_logging("DEBUG", "json")
    root = logging.getLogger()
    assert len(root.handlers) == 1 and isinstance(root.handlers[0].formatter, JsonFormatter)
    configure_logging()
