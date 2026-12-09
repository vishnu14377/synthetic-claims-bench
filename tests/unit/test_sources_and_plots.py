from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest

from synthbench.data.sources import _extract
from synthbench.exceptions import ConfigError
from synthbench.plots import render


def _zip(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def test_extract_finds_csv_in_nested_archive() -> None:
    inner = _zip({"dataset/diabetic_data.csv": b"a,b\n1,2\n"})
    assert _extract(_zip({"outer/inner.zip": inner}), "diabetic_data.csv") == b"a,b\n1,2\n"


def test_extract_reports_missing_member() -> None:
    with pytest.raises(ConfigError, match="not found in archive"):
        _extract(_zip({"readme.txt": b"x"}), "diabetic_data.csv")


def test_render_skips_baseline_and_failed_models(tmp_path: Path) -> None:
    model = {"score": 0.7, "marginal": 0.9, "pairwise": 0.95, "detection_auc": 0.8, "utility_ratio": 0.7}
    metrics = {"models": {"copy_of_train": model, "ctgan": model, "broken": {"status": "failed"}}}
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    assert render(tmp_path).stat().st_size > 0
