# ADR 0004: One serving image for every SageMaker inference mode

**Status:** accepted

## Context

Synthetic data is consumed in three ways: on-demand rows for a test environment (low traffic, bursty),
scheduled bulk generation (large, offline), and occasional interactive use. Those map to a serverless
endpoint, Batch Transform, and a real-time endpoint.

## Decision

Ship one container (`docker/Dockerfile`) that implements SageMaker's hosting contract: `GET /ping` and
`POST /invocations` on port 8080. It loads the generator that a training job wrote to `model.tar.gz`.
The service uses CPU-only torch, because sampling is inference-only. It runs as a non-root user, logs
JSON, and validates requests with a per-request row limit.

## Consequences

- Serverless is the default deployment mode. Endpoints cost nothing when idle, which suits bursty
  test-data requests.
- Real-time deployments enable data capture (20%) for audit.
- `/ping` returns 503 until the model loads, so a bad artifact fails the endpoint health check instead of
  serving errors.
