from __future__ import annotations

import io
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from synthbench.data import TARGET
from synthbench.generators.sdv_models import GaussianCopulaGenerator
from synthbench.serving import ServiceSettings, create_app

pytestmark = pytest.mark.integration


@pytest.fixture
def client(saved_copula: Path) -> Iterator[TestClient]:
    with TestClient(create_app(ServiceSettings(model_dir=saved_copula, max_rows_per_request=500))) as c:
        yield c


def test_ping_and_model_metadata(client: TestClient) -> None:
    assert client.get("/ping").status_code == 200
    info = client.get("/v1/model").json()
    assert info["generator"] == "gaussian_copula" and info["target"] == "readmit_30d"


def test_generate_returns_csv_by_default_with_request_id(client: TestClient) -> None:
    response = client.post("/v1/generate", json={"n_rows": 25}, headers={"x-request-id": "abc"})
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/csv")
    assert response.headers["x-request-id"] == "abc"
    assert len(pd.read_csv(io.StringIO(response.text))) == 25


def test_sagemaker_invocations_conditional_json(client: TestClient) -> None:
    response = client.post("/invocations", json={"n_rows": 10, "label": "1"}, headers={"accept": "application/json"})
    rows = response.json()
    assert response.status_code == 200 and len(rows) == 10 and {r["readmit_30d"] for r in rows} == {"1"}


@pytest.mark.parametrize(
    ("path", "body", "status"),
    [
        ("/v1/generate", {"n_rows": 501}, 413),  # over the per-request limit
        ("/v1/generate", {"n_rows": 0}, 422),  # schema validation
        ("/v1/generate", {"n_rows": 5, "label": "7"}, 422),  # unknown target label
        ("/v1/generate", {"n_rows": 5, "extra": 1}, 422),  # unknown field
    ],
)
def test_bad_requests_get_clear_status_codes(
    client: TestClient, path: str, body: dict[str, object], status: int
) -> None:
    assert client.post(path, json=body).status_code == status


def test_malformed_invocation_body_is_400(client: TestClient) -> None:
    assert client.post("/invocations", content=b"not json").status_code == 400


def test_model_output_that_breaks_the_contract_is_a_logged_server_error(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    original = GaussianCopulaGenerator._sample

    def bad_label(self: GaussianCopulaGenerator, n: int) -> pd.DataFrame:
        return original(self, n).assign(**{TARGET: "2"})

    monkeypatch.setattr(GaussianCopulaGenerator, "_sample", bad_label)
    with caplog.at_level("ERROR"):
        response = client.post("/v1/generate", json={"n_rows": 5})
    assert response.status_code == 500  # the model is at fault, not the request
    logged = [r for r in caplog.records if r.getMessage() == "generator output broke the data contract"]
    assert logged and "unexpected" in logged[0].error  # the violations reach the server log


def test_service_reports_unhealthy_when_model_is_missing(tmp_path: Path) -> None:
    with TestClient(create_app(ServiceSettings(model_dir=tmp_path / "missing"))) as c:
        assert c.get("/ping").status_code == 503
        assert c.post("/v1/generate", json={"n_rows": 1}).status_code == 503
