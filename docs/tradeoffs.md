# Engineering and modeling tradeoffs

Notes on the decisions behind this benchmark, written the way I'd explain them in a design review.

## 1. Which generator family, and when

| | Gaussian Copula | CTGAN | TVAE | Diffusion (TabDDPM-style) |
|---|---|---|---|---|
| Core idea | Fit each marginal, tie them with a Gaussian dependence matrix | Conditional GAN with mode-specific normalization and training-by-sampling | Variational autoencoder over the same encoding | Learn to reverse a gradual noising process |
| Strength | Fast, stable, cheap to retrain, easy to explain | Multi-modal numerics and rare categories; native conditional sampling | Stabler training than GANs, strong on small/medium tables | Usually the best fidelity on complex joint distributions; no adversarial instability |
| Weakness | Only linear (copula) dependence; misses interactions | Unstable training, hyperparameter-sensitive, mode collapse risk | Smooths tails; rare values under-represented | Slow to train and especially to sample (hundreds of network calls per row batch) |
| Cost profile | Seconds on CPU | GPU helps; minutes to hours | GPU helps; usually faster than CTGAN | GPU strongly preferred; sampling cost scales with timesteps |
| Use it when | Baseline, quick test data, frequent regeneration | Imbalanced targets that need conditional upsampling | Smaller tables, you need stable training | Fidelity matters more than turnaround (e.g. data shared with external analysts) |

Every new model has to beat the Gaussian Copula baseline on the composite score. If it can't, the extra
cost and operational risk aren't justified.

## 2. How the diffusion model here differs from TabDDPM

TabDDPM uses Gaussian diffusion for numeric features and *multinomial* diffusion for categoricals. To keep
the implementation small and readable, `generators/diffusion.py` diffuses one-hot vectors with Gaussian
noise and decodes with argmax. That is a known simplification. It works well for low-cardinality
columns, but it can blur rare categories. The next step would be multinomial diffusion for categorical
blocks, which is a contained change inside `_loss` and `_sample_labels`.

Other choices:
- **Quantile-to-normal transform** for numerics. Count data such as `number_inpatient` is heavily skewed and
  zero-inflated. Mapping to a standard normal matches the noise distribution the model is learning to reverse.
- **Cosine noise schedule.** A linear schedule destroys signal too early for low-dimensional data.
- **Classifier-free guidance.** The label is dropped 10% of the time in training, so one network learns both
  the conditional and the unconditional score. `guidance_scale > 1` trades diversity for label purity when
  generating minority-class rows.

## 3. Sampling strategy follows the use case

- **Testing and vendor sharing:** unconditional sampling, so the synthetic table mirrors the real population,
  including the ~9% readmission rate.
- **Training a classifier on a rare outcome:** conditional sampling of the positive class only, added to real
  training data (the "augmentation" table in the README). The synthetic rows stay out of the test set; the
  holdout is always 100% real.
- **Rejection of invalid rows:** SDV enforces min/max and rounding, and the diffusion decoder clips to the
  observed quantile range. `Generator._checked_output` then checks every sampled batch against the data
  contract: missing columns, nulls, non-numeric or infinite counts and unknown target labels raise
  `GeneratorOutputError` instead of being coerced (the service returns 500, since the model is at fault).
  Slightly negative counts are allowed; `conform` rounds counts and clips them at zero.

## 4. Evaluating synthetic data: why three axes and not one number

1. **Fidelity.** Per-column marginals (1-KS / 1-TVD) are necessary but easy to game. Pairwise association
   (Spearman, Cramér's V, correlation ratio) catches models that get columns right but relationships wrong.
   The **detection AUC** is the strictest test: a gradient-boosted classifier tries to tell real rows from
   synthetic ones. 0.5 means it can't.
2. **Utility.** Train on synthetic, test on real (TSTR), compared with train on real, test on real (TRTR). The
   comparison is measured from chance, (TSTR − 0.5) / (TRTR − 0.5): a plain ratio gives a useless generator
   ~0.8 because random guessing already scores AUC 0.5. I also report recall in the top 10% of risk scores,
   because that's how a care-management team uses a readmission model: they can only call so many patients.
3. **Privacy.** Distance to closest record (DCR) against the training set, benchmarked against real holdout
   rows the model never saw. A model that memorizes produces synthetic rows *closer* to training rows than
   fresh real patients are. The gate checks the median distance, exact copies, and the closest tail: at most
   10% of synthetic rows may sit closer to a training record than 95% of unseen real rows do (fresh data
   lands near 5%). The median alone can look healthy while a minority of rows are near-copies. The
   `copy_of_train` row in the results is a deliberate failure case that proves the gate fires.

The composite `synth_score` averages fidelity and utility only. Privacy is a hard **gate**: a model that
copies records must not be rescued by an average. That composite is also the SageMaker HPO objective.

DCR is a heuristic, not a formal guarantee. For data leaving the organization I would add a membership
inference attack and consider differentially private training (e.g. DP-CTGAN), which trades fidelity for
a provable privacy budget.

## 5. Operating it on AWS

- **Spot vs. on-demand.** Managed Spot cuts training cost substantially. The diffusion model saves its model,
  optimizer, scheduler and RNG state to `/opt/ml/checkpoints` every 25 epochs. A single training job gets
  its own `checkpoint_s3_uri` prefix, named after the job, so a Spot restart resumes its own progress. On
  CPU a resumed fit matches an uninterrupted one exactly, and a test checks that. A checkpoint is only resumed
  by the same fit (same data, parameters and seed). SDV models don't expose their training loop, so they
  restart, which costs minutes. Tuning trials don't checkpoint: the tuner gives every trial the same
  checkpoint URI, so trials would overwrite each other's checkpoints.
- **Instance choice.** Gaussian Copula is CPU-bound and gains nothing from a GPU. CTGAN, TVAE and diffusion go
  on `ml.g4dn.xlarge`, the cheapest NVIDIA option that still gives a large speed-up for these MLP-sized models.
- **HPO.** Bayesian search, 20 jobs and 4 in parallel by default. Higher parallelism finishes sooner but
  learns less between rounds. Early stopping is off. SageMaker's automatic early stopping compares the
  objective a trial reports during training, but `synth_score` needs a full evaluation (sampling, a
  detection classifier, TSTR), so it is reported once at the end. Turning it on would only suggest
  savings that never happen. Making it useful would mean a cheap per-epoch proxy metric as the objective.
- **Guardrails.** `max_run` caps runaway jobs. Every generator declares its hyperparameters as a Pydantic model that rejects
  unknown keys and out-of-range values, so a typo in a tuning range fails the first job (or the local
  `--dry-run`) instead of silently tuning nothing.
- **Promotion.** Trained models register in the SageMaker Model Registry as `PendingManualApproval`
  with their evaluation metrics attached; nothing reaches an endpoint without a sign-off. Real-time
  endpoints capture 20% of requests to S3 for audit.
- **Observability.** Metrics are printed as `name=value;` and parsed by `metric_definitions` into CloudWatch.
  Jobs are tagged `project` and `model` for Cost Explorer.
- **SDK version.** The launcher uses the SageMaker Python SDK v2 Estimator/Tuner API, which AWS has put on a
  deprecation path in favor of v3. Job specs are built as plain dicts in `aws/jobs.py` and only handed to the SDK
  in `aws/submit.py`, so moving to v3 means rewriting that one module.

## 6. Data choices

- **One row per patient** (first encounter). Keeping repeat encounters would leak patients across the
  train/holdout split and inflate both utility and the apparent privacy risk.
- **Code grouping.** ICD-9 diagnoses are grouped into clinical chapters, and medical specialty is reduced to the
  top 12 plus "Other". High-cardinality codes are where tabular generators struggle most, and analysts
  rarely need the full code for population-level work.
- **Payer code is kept**, including Medicare (MC) and Medicaid (MD), because payer mix is central to claims
  analytics and is a sensitive attribute the generator has to reproduce faithfully.
