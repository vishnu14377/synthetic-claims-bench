"""MLflow tracker. Also writes everything locally, so a run is inspectable even if the server is down.

Works with a self-hosted MLflow server or SageMaker managed MLflow (set `mlflow_tracking_uri` to the
tracking server ARN and install `sagemaker-mlflow`). Requires `pip install synthbench[mlflow]`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from synthbench.exceptions import ConfigError
from synthbench.tracking.base import RunManifest
from synthbench.tracking.local import LocalTracker


class MlflowTracker:
    def __init__(self, root: Path, experiment: str, tracking_uri: str | None) -> None:
        try:
            import mlflow
        except ImportError as err:
            raise ConfigError("tracking.backend=mlflow requires `pip install synthbench[mlflow]`") from err
        self._mlflow = mlflow
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment)
        self._local = LocalTracker(root)

    @property
    def run_dir(self) -> Path:
        return self._local.run_dir

    def start(self, manifest: RunManifest, params: dict[str, Any]) -> None:
        self._local.start(manifest, params)
        self._mlflow.start_run(run_name=manifest.run_id)
        self._mlflow.set_tags(
            {
                "config_fingerprint": manifest.config_fingerprint,
                "data_fingerprint": manifest.data_fingerprint,
                "git_commit": manifest.git_commit or "unknown",
            }
        )
        self._mlflow.log_params({k: str(v)[:500] for k, v in flatten_params(params).items()})

    def log_metrics(self, metrics: dict[str, float], prefix: str = "") -> None:
        self._local.log_metrics(metrics, prefix)
        self._mlflow.log_metrics({_safe(f"{prefix}{k}"): v for k, v in metrics.items()})

    def log_artifact(self, path: Path) -> None:
        self._local.log_artifact(path)
        if path.is_dir():
            self._mlflow.log_artifacts(str(path), artifact_path=path.name)
        else:
            self._mlflow.log_artifact(str(path))

    def finish(self, status: str) -> None:
        self._local.finish(status)
        self._mlflow.end_run(status="FINISHED" if status == "succeeded" else "FAILED")


def flatten_params(tree: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in tree.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten_params(value, f"{name}."))
        else:
            out[name] = value
    return out


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-/ " else "_" for ch in name)


__all__ = ["MlflowTracker", "flatten_params"]
