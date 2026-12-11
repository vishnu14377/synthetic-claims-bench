"""HTTP service that generates synthetic rows from a saved generator.

Implements the SageMaker hosting contract (`GET /ping`, `POST /invocations` on port 8080), so the
same container image serves a real-time endpoint, a Batch Transform job, or a local process.

    POST /v1/generate   {"n_rows": 1000, "label": "1"}   -> CSV (default) or JSON (Accept header)
    GET  /v1/model                                         -> generator metadata
"""

from __future__ import annotations

import io
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from synthbench import __version__, generators
from synthbench.exceptions import ArtifactError, GeneratorError, GeneratorOutputError
from synthbench.generators import Generator
from synthbench.generators.base import read_metadata
from synthbench.serving.settings import ServiceSettings

logger = logging.getLogger(__name__)

CSV = "text/csv"
JSON = "application/json"


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n_rows: int = Field(..., ge=1, description="number of synthetic rows to generate")
    label: str | None = Field(None, description="if set, every row has this target value")


class ModelInfo(BaseModel):
    generator: str
    synthbench_version: str
    trained_with_version: str
    saved_at: str
    params: dict[str, Any]
    columns: list[str]
    target: str
    target_labels: list[str]


class _State:
    generator: Generator | None = None
    metadata: dict[str, Any] = {}


def create_app(settings: ServiceSettings | None = None) -> FastAPI:
    settings = settings or ServiceSettings.from_env()
    state = _State()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            state.generator = generators.load(settings.model_dir)
            state.metadata = read_metadata(settings.model_dir)
            logger.info("model loaded", extra={"generator": state.generator.name, "model_dir": str(settings.model_dir)})
        except ArtifactError:
            # Start anyway so /ping reports unhealthy instead of the container crash-looping.
            logger.exception("model failed to load", extra={"model_dir": str(settings.model_dir)})
        yield

    app = FastAPI(title="synthbench generator service", version=__version__, lifespan=lifespan)

    @app.middleware("http")
    async def request_context(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        t0 = time.perf_counter()
        response = await call_next(request)
        response.headers["x-request-id"] = request_id
        logger.info(
            "request",
            extra={
                "request_id": request_id,
                "path": request.url.path,
                "status": response.status_code,
                "ms": round((time.perf_counter() - t0) * 1000, 1),
            },
        )
        return response

    def require_model() -> Generator:
        if state.generator is None:
            raise HTTPException(status_code=503, detail="model not loaded")
        return state.generator

    @app.get("/ping")
    def ping() -> Response:
        """SageMaker health check: 200 only when the model is loaded and ready to serve."""
        return Response(status_code=200 if state.generator is not None else 503)

    @app.get("/v1/model", response_model=ModelInfo)
    def model_info() -> ModelInfo:
        require_model()
        meta, schema = state.metadata, state.metadata["schema"]
        return ModelInfo(
            generator=meta["generator"],
            synthbench_version=__version__,
            trained_with_version=meta["synthbench_version"],
            saved_at=meta["saved_at"],
            params=meta["params"],
            columns=[*schema["numeric"], *schema["categorical"]],
            target=schema["target"],
            target_labels=schema["target_labels"],
        )

    @app.post("/v1/generate")
    def generate(body: GenerateRequest, request: Request) -> Response:
        return _generate(require_model(), body, request.headers.get("accept", CSV), settings)

    @app.post("/invocations")
    async def invocations(request: Request) -> Response:
        """SageMaker inference entry point; accepts the same JSON body as /v1/generate."""
        try:
            body = GenerateRequest.model_validate_json(await request.body())
        except ValueError as err:
            raise HTTPException(status_code=400, detail=f"invalid request: {err}") from err
        return _generate(require_model(), body, request.headers.get("accept", CSV), settings)

    @app.exception_handler(GeneratorError)
    async def generator_error(_: Request, err: GeneratorError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(err)})

    @app.exception_handler(GeneratorOutputError)
    async def generator_output_error(_: Request, err: GeneratorOutputError) -> JSONResponse:
        # The request was fine; the model is broken. A 5xx puts this on server-error alarms, not client ones.
        logger.error("generator output broke the data contract", extra={"error": str(err)})
        return JSONResponse(status_code=500, content={"detail": "generator produced invalid output"})

    return app


def _generate(gen: Generator, body: GenerateRequest, accept: str, settings: ServiceSettings) -> Response:
    if body.n_rows > settings.max_rows_per_request:
        raise HTTPException(status_code=413, detail=f"n_rows exceeds limit of {settings.max_rows_per_request}")
    batch = settings.sample_batch_size
    if body.label is None:
        frame = gen.sample(body.n_rows, batch_size=batch)
    else:
        frame = gen.sample_conditional(body.label, body.n_rows, batch_size=batch)
    return _render(frame, accept)


def _render(frame: pd.DataFrame, accept: str) -> Response:
    if JSON in accept:
        return Response(frame.to_json(orient="records"), media_type=JSON)
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False)
    return Response(buffer.getvalue(), media_type=CSV)
