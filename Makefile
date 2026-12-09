.DEFAULT_GOAL := help
PY ?= python
IMAGE ?= synthbench-serve:latest

help:  ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

install:  ## editable install with dev tooling and git hooks
	$(PY) -m pip install -e ".[dev]"
	pre-commit install

lint:  ## ruff lint + format check
	ruff check src tests sagemaker
	ruff format --check src tests sagemaker

typecheck:  ## mypy (strict)
	mypy src

test:  ## fast unit + integration tests with coverage gate
	pytest -m "not slow" --cov --cov-report=term-missing

test-all:  ## everything, including slow neural-model tests
	pytest --cov --cov-report=term-missing

check: lint typecheck test  ## everything CI runs

smoke:  ## ~1 minute end-to-end run on a 3K-row sample
	synthbench run --config configs/smoke.yaml

benchmark:  ## full benchmark (README numbers)
	synthbench run --config configs/benchmark.yaml

docker-build:  ## build the serving image
	docker build -f docker/Dockerfile -t $(IMAGE) .

docker-run:  ## serve a saved generator locally: make docker-run MODEL=runs/<id>/generators/diffusion
	docker run --rm -p 8080:8080 -v $(abspath $(MODEL)):/opt/ml/model/generator:ro $(IMAGE)

.PHONY: help install lint typecheck test test-all check smoke benchmark docker-build docker-run
