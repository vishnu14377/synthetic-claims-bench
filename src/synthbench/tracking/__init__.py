"""Run tracking: manifests for lineage, plus local-filesystem and MLflow backends."""

from __future__ import annotations

from synthbench.config import TrackingConfig
from synthbench.tracking.base import RunManifest, Tracker, flatten
from synthbench.tracking.local import LocalTracker


def create_tracker(config: TrackingConfig) -> Tracker:
    if config.backend == "mlflow":
        from synthbench.tracking.mlflow_tracker import MlflowTracker

        return MlflowTracker(config.output_dir, config.experiment, config.mlflow_tracking_uri)
    return LocalTracker(config.output_dir)


__all__ = ["LocalTracker", "RunManifest", "Tracker", "create_tracker", "flatten"]
