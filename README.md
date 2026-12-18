# synthetic-claims-bench

[![ci](https://github.com/vishnu14377/synthetic-claims-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/vishnu14377/synthetic-claims-bench/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![types](https://img.shields.io/badge/types-mypy%20strict-informational)
![coverage](https://img.shields.io/badge/coverage-%E2%89%A580%25%20enforced-success)

A production-style pipeline for **synthetic healthcare claims data**. It trains four generators (Gaussian
Copula, CTGAN, TVAE, and a conditional **TabDDPM-style diffusion model** implemented here in PyTorch),
scores each on fidelity, downstream utility, and privacy, and serves the chosen model from a container
that runs on Amazon SageMaker endpoints.

The data is the public [UCI Diabetes 130-US Hospitals](https://archive.ics.uci.edu/dataset/296) set (~100K
inpatient encounters, 1999–2008). It is reshaped into a claims-style table: payer (Medicare, Medicaid,
commercial), diagnosis group, utilization counts, and medications. The prediction target is the standard payer
question: **will this patient be readmitted within 30 days?**

Every model is judged on the three questions a data owner asks before releasing synthetic data:

1. **Fidelity.** Does it look like the real data? Checked per column, for every column pair, and with a
   classifier that tries to tell real rows from synthetic ones.
2. **Utility.** Does a model trained on it work on real patients? Train on synthetic, test on real (TSTR),
   measured as the share of the real model's lift over chance that survives.
3. **Privacy.** Did the generator copy training records? Distance to closest record versus unseen real
   patients, checked at the median, for exact copies, and in the closest tail, and used as a hard **gate**
   rather than averaged into the score ([ADR 0001](docs/adr/0001-privacy-as-gate.md)).

## Results

![scores](results/scores.png)

Train rows: 21,000 · holdout rows: 9,000 · 30-day readmission rate: 8.8%

| Model | Score | Marginals | Pairwise | Detection AUC ↓ | TSTR AUC | Utility kept | DCR ratio | Privacy | Fit (s) |
|---|---|---|---|---|---|---|---|---|---|
| copy of train (sanity check) | 0.990 | 0.993 | 0.991 | 0.502 | 0.633 | 0.98 | 0.00 | **FAIL** | 0 |
| gaussian_copula | 0.478 | 0.842 | 0.942 | 0.999 | 0.517 | 0.12 | 1.58 | pass | 7 |
| ctgan | 0.654 | 0.916 | 0.957 | 0.905 | 0.575 | 0.55 | 1.14 | pass | 292 |
| tvae | 0.452 | 0.860 | 0.935 | 0.993 | 0.500 (target collapsed) | 0.00 | 0.79 | **FAIL** | 74 |
| diffusion | 0.728 | 0.920 | 0.895 | 0.814 | 0.599 | 0.73 | 1.13 | pass | 179 |

Real-data ceiling (TRTR): ROC AUC 0.636, PR AUC 0.157, recall@top10% 0.217

Minority augmentation (real train + conditionally generated readmissions):

| Model | ROC AUC | PR AUC | Recall @ top 10% |
|---|---|---|---|
| real only | 0.636 | 0.157 | 0.217 |
| + gaussian_copula | 0.633 | 0.152 | 0.226 |
| + ctgan | 0.595 | 0.120 | 0.157 |
| + tvae | n/a (no positive rows generated) | | |
| + diffusion | 0.624 | 0.140 | 0.191 |

Setup: 30,000 patients sampled from the cleaned table (one row per patient), 70/30 stratified split, seed 7.
CTGAN and TVAE ran 150 epochs; diffusion ran 600 epochs (~12K optimizer steps). Trained on an Apple-silicon laptop.
"Utility kept" is the share of the real-data model's lift over chance (AUC 0.5) that training on synthetic data
retains ([ADR 0002](docs/adr/0002-utility-lift-over-chance.md)). Run `20261209T042425Z-1195c0` from commit
`763e422`; its [manifest](results/manifest.json) records the config and data fingerprints and
package versions, and [`configs/benchmark.yaml`](configs/benchmark.yaml) reproduces it.
The privacy gate gained its tail check after this run. Applying the current gate to the run's stored distances
gives the same pass/fail for every model; the three passing models have 0–2.4% of rows in the tail.

### What the numbers say

- **Diffusion ranks first** once it gets a fair training budget. It keeps 73% of the real
  model's predictive lift and passes the privacy gate. Across repeated runs with the same seed it kept 69–73%:
  GPU training on Apple silicon is not bit-for-bit deterministic, so the range is the honest number. In an
  earlier run at 100 epochs (~2K steps) it ranked last; diffusion models need more optimizer steps than GANs.
- **CTGAN preserves column relationships best** (pairwise 0.957) but keeps less of the predictive
  signal (55%).
- **Gaussian Copula trains about 43x faster than CTGAN** but keeps almost
  none of the readmission signal (12%). It suits test fixtures, not modeling.
- **TVAE collapsed the 9% minority class.** It generated zero readmissions, *and* its rows sit closer to training
  records than unseen real patients do (DCR ratio 0.79). 21% of its rows are closer to a training record than
  95% of unseen real patients are (fresh data lands near 5%), so it fails the privacy gate on both counts.
  Its marginals (0.86) look respectable; without the gate and the collapse check, both problems
  would have stayed hidden.
- **No generator is indistinguishable yet.** The best detection AUC is 0.81, so a classifier can
  still tell synthetic rows apart. That is the main target for SageMaker HPO.
- **Augmentation did not help here.** Adding synthetic readmissions to real training data raised ROC AUC for
  no model. Gradient boosting already copes with 9%
  prevalence, and imperfect synthetic positives add noise. Augmentation has to be measured per task, which is why
  it has its own table.

## Architecture

```mermaid
flowchart LR
    CFG[YAML config] --> RUN[pipeline runner]
    SRC[UCI · CSV · S3] --> PREP[prepare + data contract] --> SPLIT[train / holdout]
    SPLIT --> RUN
    RUN --> GEN[generator registry<br/>copula · CTGAN · TVAE · diffusion]
    GEN --> EVAL[fidelity · utility · privacy gate]
    RUN --> TRACK[run tracking<br/>manifest · metrics · artifacts]
    TRACK --> SVC[FastAPI service<br/>SageMaker /ping · /invocations]
```

| Layer | Path | What it does |
|---|---|---|
| Config | [`config.py`](src/synthbench/config.py), [`configs/`](configs) | One validated YAML file describes a run; unknown keys are errors; the resolved config is fingerprinted |
| Data | [`data/`](src/synthbench/data) | Sources (UCI, file, `s3://`), preparation, schema, and a **data contract** checked at ingest, generator input, generator output, and training channels |
| Generators | [`generators/`](src/synthbench/generators) | One interface (`fit`, `sample`, `sample_conditional`, `save`, `load`), typed hyperparameters per model, a registry, batched sampling, versioned artifacts |
| Evaluation | [`evaluation/`](src/synthbench/evaluation) | Fidelity, utility, and privacy metrics with bounded cost on large tables |
| Pipeline | [`pipeline/`](src/synthbench/pipeline) | Runs each model in isolation (one failure doesn't stop the run), flushes results after every model |
| Tracking | [`tracking/`](src/synthbench/tracking) | Run manifest (git commit, config + data fingerprints, package versions), metrics, artifacts; local or MLflow |
| Serving | [`serving/`](src/synthbench/serving), [`docker/`](docker) | FastAPI app implementing the SageMaker hosting contract; non-root container, JSON logs, request limits |
| AWS | [`aws/`](src/synthbench/aws) | Training, Bayesian HPO, Model Registry, and endpoint specs, testable without credentials; thin SDK layer |

More detail: [architecture](docs/architecture.md) · [modeling and cost tradeoffs](docs/tradeoffs.md) ·
[decision records](docs/adr) · [how AI-generated code was reviewed](docs/ai-assisted-development.md)

## Quick start

```bash
make install            # editable install + dev tools + pre-commit hooks
make smoke              # ~1 minute end-to-end run on a 3K-row sample
make benchmark          # the full run behind the results above
make check              # ruff, mypy --strict, pytest with coverage gate
```

The first run downloads the UCI archive (~3 MB) into `data/`. Each run writes a self-contained directory:

```
runs/<run_id>/
  manifest.json        git commit, config + data fingerprints, package versions
  config.json          fully resolved config
  metrics.json         all results;  report.md: the tables above
  generators/<name>/   saved models, loadable with synthbench.generators.load()
  samples/<name>.csv   synthetic rows for inspection
```

### Generate and serve

```bash
synthbench generate --model-dir runs/<id>/generators/diffusion --rows 5000 --label 1 --out readmissions.csv

make docker-build
make docker-run MODEL=runs/<id>/generators/diffusion
curl -s localhost:8080/ping
curl -s localhost:8080/invocations -H 'content-type: application/json' -d '{"n_rows": 100, "label": "1"}'
```

### On Amazon SageMaker

```bash
pip install -e ".[aws]"
synthbench sagemaker prepare --bucket <bucket> --role <role-arn>                     # split + upload to S3
synthbench sagemaker tune --model diffusion --bucket <bucket> --role <role-arn> --max-jobs 20 --parallel 4
synthbench sagemaker register --model diffusion --bucket <bucket> --role <role-arn> \
    --model-data s3://<bucket>/.../model.tar.gz --image-uri <ecr-image> --deploy --mode serverless
```

Add `--dry-run` to any of these to print the full job specification without calling AWS. Training uses
Managed Spot by default. A single training job (`synthbench sagemaker train`) checkpoints to its own S3 prefix,
so an interrupted diffusion fit resumes where it stopped. Tuning is Bayesian and its objective is the composite
`synth_score`. Early stopping is off, because that score needs a full evaluation and is only reported once
training ends. Models register as `PendingManualApproval` with their metrics attached, so a reviewer
checks `privacy_pass` before anything is deployed. Serverless is the default endpoint mode;
real-time endpoints get 20% data capture.

For tables far larger than this benchmark, [`scale_pipeline/`](scale_pipeline) is a separate reference for the
S3 → PySpark → CTGAN → sharded generation → S3 flow. It was tested locally on fake data on a CPU laptop; its
SageMaker launcher has not been run against AWS.

## Engineering standards

- `mypy --strict` across the package. Pydantic models validate configs, hyperparameters, and API requests.
- ruff with security (bandit), pylint, and simplification rule sets; formatting enforced in CI.
- Unit and integration tests cover the data contract on input and generated output, every metric (each with a
  negative test), generator save/load round trips, checkpoint resume (a resumed diffusion fit must match an
  uninterrupted one), the pipeline's failure isolation, the HTTP service, the CLI, and the SageMaker entry point
  run with the flags a tuning trial receives. CI fails below 80% branch coverage.
- CI runs on Python 3.11 and 3.12 and builds the serving image on every push.

## Limitations

- The diffusion model diffuses one-hot categoricals with Gaussian noise rather than TabDDPM's multinomial
  diffusion ([ADR 0003](docs/adr/0003-own-diffusion-implementation.md)).
- DCR is a heuristic privacy check, not a formal guarantee. Data leaving an organization should also get a
  membership-inference test or differentially private training.
- The published numbers come from a laptop run on a 30K-patient sample with fixed seeds. The SageMaker path
  is specified and tested in dry-run mode; tuning on GPUs should move the absolute numbers. The evaluation
  harness and the ranking method are the reusable parts.

## License

MIT. The dataset is distributed by the UCI Machine Learning Repository under CC BY 4.0.
