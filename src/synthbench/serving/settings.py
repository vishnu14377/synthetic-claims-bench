"""Service settings, read from environment variables so the same image runs locally and on SageMaker."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

SAGEMAKER_MODEL_DIR = "/opt/ml/model/generator"  # model.tar.gz from a training job holds generator/


@dataclass(frozen=True)
class ServiceSettings:
    model_dir: Path
    max_rows_per_request: int = 50_000
    sample_batch_size: int = 10_000
    log_level: str = "INFO"
    log_format: str = "json"

    @classmethod
    def from_env(cls) -> ServiceSettings:
        return cls(
            model_dir=Path(os.environ.get("SYNTHBENCH_MODEL_DIR", SAGEMAKER_MODEL_DIR)),
            max_rows_per_request=int(os.environ.get("SYNTHBENCH_MAX_ROWS", "50000")),
            sample_batch_size=int(os.environ.get("SYNTHBENCH_SAMPLE_BATCH", "10000")),
            log_level=os.environ.get("SYNTHBENCH_LOG_LEVEL", "INFO"),
            log_format=os.environ.get("SYNTHBENCH_LOG_FORMAT", "json"),
        )
