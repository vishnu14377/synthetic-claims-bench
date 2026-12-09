from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from synthbench.aws.training import main as train_main
from synthbench.cli import EXIT_ERROR, EXIT_OK, main
from synthbench.data import Split

pytestmark = pytest.mark.integration
REPO = Path(__file__).resolve().parents[2]
ROLE = "arn:aws:iam::123456789012:role/SageMakerExecutionRole"


def test_validate_config(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["validate-config", str(REPO / "configs" / "benchmark.yaml")]) == EXIT_OK
    assert capsys.readouterr().out.startswith("ok:")


def test_validate_config_catches_bad_hyperparameters(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("models: [{name: ctgan, params: {epochs: -1}}]\n")
    assert main(["validate-config", str(path)]) == EXIT_ERROR


def test_run_from_local_csv_then_generate(tmp_path: Path, table: pd.DataFrame) -> None:
    from tests.unit.test_data import raw_rows

    raw = pd.concat([raw_rows().assign(patient_nbr=i, readmitted="<30" if i % 5 == 0 else "NO") for i in range(200)])
    source = tmp_path / "raw.csv"
    raw.to_csv(source, index=False)
    config = tmp_path / "c.yaml"
    config.write_text(
        f"data: {{source: {source}, max_rows: null}}\nmodels: [{{name: gaussian_copula}}]\n"
        f"tracking: {{output_dir: {tmp_path / 'runs'}}}\n"
    )
    assert main(["run", "--config", str(config), "--set", "evaluation.augment_multiplier=0"]) == EXIT_OK
    run_dir = next((tmp_path / "runs").iterdir())
    out = tmp_path / "synth.csv"
    rc = main(
        ["generate", "--model-dir", str(run_dir / "generators" / "gaussian_copula"), "--rows", "20", "--out", str(out)]
    )
    assert rc == EXIT_OK and len(pd.read_csv(out)) == 20


def test_bad_override_is_reported(tmp_path: Path) -> None:
    assert main(["run", "--config", str(REPO / "configs" / "smoke.yaml"), "--set", "no-equals-sign"]) == EXIT_ERROR


@pytest.mark.parametrize(
    "argv",
    [
        ["train", "--model", "ctgan", "--params", '{"epochs": 300}'],
        ["tune", "--model", "diffusion", "--max-jobs", "8", "--parallel", "2"],
        [
            "register",
            "--model",
            "diffusion",
            "--model-data",
            "s3://b/m.tar.gz",
            "--image-uri",
            "1.dkr.ecr/x:1",
            "--deploy",
        ],
    ],
)
def test_sagemaker_dry_runs_print_specs_without_aws(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["sagemaker", *argv, "--bucket", "ml-artifacts", "--role", ROLE, "--dry-run"])
    assert rc == EXIT_OK
    assert json.loads(capsys.readouterr().out)


def test_sagemaker_train_rejects_bad_params_before_submitting() -> None:
    argv = [
        "sagemaker",
        "train",
        "--model",
        "ctgan",
        "--params",
        '{"batch_size": 505}',
        "--bucket",
        "b-1",
        "--role",
        ROLE,
    ]
    assert main([*argv, "--dry-run"]) == EXIT_ERROR


def test_training_entry_point_writes_model_and_metrics(tmp_path: Path, split_data: Split,
                                                       capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    split_data.train.to_csv(tmp_path / "train.csv", index=False)
    split_data.holdout.to_csv(tmp_path / "holdout.csv", index=False)
    model_dir = tmp_path / "model"
    metrics = train_main(["--model", "gaussian_copula", "--train-dir", str(tmp_path), "--holdout-dir", str(tmp_path),
                          "--model-dir", str(model_dir), "--default_distribution", "norm"])  # fmt: skip
    assert (model_dir / "generator" / "generator.json").exists()
    assert json.loads((model_dir / "metrics.json").read_text())["params"] == {"default_distribution": "norm"}
    assert f"synth_score={metrics['synth_score']:.6f};" in capsys.readouterr().out
