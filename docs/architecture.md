# Architecture

## Components

```mermaid
flowchart LR
    subgraph data[data layer]
        SRC[sources<br/>UCI · local CSV · S3] --> PREP[prepare<br/>1 row/patient, ICD-9 groups]
        PREP --> CONTRACT{data contract}
        CONTRACT --> SPLIT[stratified split]
    end
    subgraph gen[generators]
        REG[(registry)] --- GC[Gaussian Copula]
        REG --- CT[CTGAN]
        REG --- TV[TVAE]
        REG --- DF[conditional diffusion]
    end
    subgraph eval[evaluation]
        FID[fidelity] --- UTIL[utility TSTR/TRTR] --- PRIV[privacy DCR gate]
    end
    CFG[YAML config<br/>Pydantic-validated] --> RUN[pipeline runner]
    SPLIT --> RUN
    RUN --> gen
    gen --> eval
    RUN --> TRK[tracking<br/>local · MLflow]
    TRK --> ART[(run dir<br/>manifest · metrics · generators)]
    ART --> SVC[FastAPI service<br/>/ping · /invocations]
```

| Layer | Module | Responsibility |
|---|---|---|
| Config | `config.py` | One YAML file fully describes a run. Unknown keys are rejected; the resolved config is hashed into the run manifest. |
| Data | `data/` | Sources (UCI, file, `s3://`), preparation, schema, and a **data contract** checked at every boundary: ingest, generator input, generator output, training channels. |
| Generators | `generators/` | One `Generator` interface (`fit`, `sample`, `sample_conditional`, `save`, `load`). Hyperparameters are typed per generator. A registry maps names to classes, so a new generator needs no changes elsewhere. |
| Evaluation | `evaluation/` | Fidelity, utility, and privacy, each with its own bounded-cost metric. Privacy is a gate, not a weight. |
| Pipeline | `pipeline/` | Runs every configured model in isolation: a failure is recorded and the run continues. Results are flushed after each model. |
| Tracking | `tracking/` | A run manifest (git commit, config and data fingerprints, package versions) plus metrics and artifacts. Local filesystem by default; MLflow (including SageMaker managed MLflow) via config. |
| Serving | `serving/` | FastAPI app implementing the SageMaker hosting contract. The same image runs a real-time endpoint, a serverless endpoint, Batch Transform, or a local container. |
| AWS | `aws/` | Job specs as plain data (testable without credentials), a thin SDK submission layer, and the in-container training entry point. |

## Lifecycle on AWS

```mermaid
sequenceDiagram
    participant Dev as engineer / CI
    participant S3
    participant Train as SageMaker Training (Spot)
    participant HPO as Automatic Model Tuning
    participant Reg as Model Registry
    participant EP as Endpoint
    Dev->>S3: synthbench sagemaker prepare (train/holdout CSV)
    Dev->>HPO: synthbench sagemaker tune --model diffusion
    HPO->>Train: Bayesian trials (objective reported at the end)
    Train->>Train: fit → save generator → evaluate
    Train-->>HPO: synth_score and privacy_pass metrics via CloudWatch
    Train->>S3: model.tar.gz (generator/ + metrics.json)
    Dev->>Reg: synthbench sagemaker register (PendingManualApproval)
    Note over Reg: reviewer checks privacy_pass and utility before approving
    Dev->>EP: --deploy (serverless or real-time + data capture)
```

## Design rules

- **Fail fast at boundaries.** Configs, hyperparameters, raw data, generator output, and HTTP requests
  are validated where they enter, with every violation reported at once.
- **Isolation over all-or-nothing.** One generator failing (an out-of-memory error, a collapsed class)
  is recorded with its error; the other generators still run and report.
- **Reproducible by construction.** Seeds are set per sampling batch. Every run records which code,
  config, and data produced it, and saved generators carry a format version that `load` checks.
- **Bounded cost.** Sampling is batched. Evaluation metrics cap the rows they score. HTTP requests have
  a row limit. Spot training has `max_run`, and a single training job checkpoints the diffusion model to
  its own S3 prefix, so an interruption resumes instead of starting over.
- **Cloud-agnostic core.** Nothing outside `aws/` imports the SageMaker SDK. The core runs the same on a
  laptop, in CI, or inside a training container.

## Decision records

- [ADR 0001: Privacy is a gate, not a score component](adr/0001-privacy-as-gate.md)
- [ADR 0002: Measure utility as lift retained over chance](adr/0002-utility-lift-over-chance.md)
- [ADR 0003: Implement the diffusion model rather than depend on a research codebase](adr/0003-own-diffusion-implementation.md)
- [ADR 0004: One serving image for every SageMaker inference mode](adr/0004-single-serving-image.md)
