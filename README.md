# synthetic-claims-bench

Benchmarks four ways to generate **synthetic healthcare encounter data**: Gaussian Copula, CTGAN, TVAE, and a
conditional **TabDDPM-style diffusion model** implemented here in PyTorch. Each is scored on the three questions a
data owner asks before releasing synthetic data:

1. **Fidelity.** Does it look like the real data? Checked per column, for every column pair, and with a classifier
   that tries to tell real from synthetic.
2. **Utility.** Does a model trained on it work on real patients? Train on synthetic, test on real (TSTR).
3. **Privacy.** Did the generator copy training records? Distance to closest record, used as a hard gate.

The task is the standard payer-analytics question: **will this patient be readmitted within 30 days?** It uses the
public [UCI Diabetes 130-US Hospitals](https://archive.ics.uci.edu/dataset/296) data (~100K inpatient
encounters, 1999–2008), reshaped into a claims-style table with payer (Medicare/Medicaid/commercial), diagnosis group,
utilization counts, and medications.

Everything runs locally, or on **Amazon SageMaker** with Managed Spot training and Bayesian hyperparameter tuning
([`sagemaker/`](sagemaker)).

## Results

![scores](results/scores.png)

Train rows: 21,000 · holdout rows: 9,000 · 30-day readmission rate: 8.8%

| Model | Score | Marginals | Pairwise | Detection AUC ↓ | TSTR AUC | Utility kept | DCR ratio | Privacy | Fit (s) |
|---|---|---|---|---|---|---|---|---|---|
| copy of train (sanity check) | 0.990 | 0.993 | 0.992 | 0.502 | 0.633 | 0.98 | 0.00 | **FAIL** | 0 |
| diffusion | 0.729 | 0.920 | 0.897 | 0.814 | 0.599 | 0.73 | 1.13 | pass | 208 |
| ctgan | 0.668 | 0.921 | 0.964 | 0.892 | 0.578 | 0.57 | 1.13 | pass | 299 |
| gaussian_copula | 0.477 | 0.842 | 0.938 | 0.999 | 0.517 | 0.12 | 1.58 | pass | 7 |
| tvae | 0.445 | 0.837 | 0.934 | 0.995 | 0.500 (target collapsed) | 0.00 | 0.76 | **FAIL** | 74 |

Real-data ceiling (TRTR): ROC AUC 0.636, PR AUC 0.157, recall@top10% 0.217

Minority augmentation (real train + conditionally generated readmissions):

| Model | ROC AUC | PR AUC | Recall @ top 10% |
|---|---|---|---|
| real only | 0.636 | 0.157 | 0.217 |
| + diffusion | 0.619 | 0.137 | 0.192 |
| + ctgan | 0.596 | 0.125 | 0.168 |
| + gaussian_copula | 0.633 | 0.152 | 0.226 |
| + tvae | n/a (no positive rows generated) | | |

Setup: 30,000 patients sampled from the cleaned table (one row per patient), 70/30 stratified split, seed 7.
CTGAN and TVAE ran 150 epochs; diffusion ran 600 epochs (~12K optimizer steps). Trained on an Apple-silicon laptop.
"Utility kept" is the share of the real-data model's lift over chance (AUC 0.5) that training on synthetic
data retains. Full metrics are in [`results/metrics.json`](results/metrics.json).

### What the numbers say

- **Diffusion ranks first** once it gets a fair training budget. It keeps 73% of the real model's predictive
  lift and passes the privacy gate. At 100 epochs (~2K steps) it ranked last; diffusion models are hungrier
  for training steps than GANs.
- **CTGAN preserves column relationships best** (pairwise 0.96) but keeps less of the predictive signal (57%).
- **Gaussian Copula trains about 40x faster than CTGAN** but keeps almost none of the readmission signal (12%). It is fine for
  test fixtures and not for modeling.
- **TVAE collapsed the 9% minority class.** It generated zero readmissions, *and* its rows sit closer to
  training records than real unseen patients do (DCR ratio 0.76), so it fails the privacy gate. Without the
  gate and the collapse check, its respectable marginals (0.84) would have hidden both problems.
- **No generator is indistinguishable yet.** The best detection AUC is 0.81, so a classifier can still tell
  synthetic rows apart. That is the main target for SageMaker HPO.
- **Augmentation did not help here.** Adding synthetic readmissions to real training data slightly lowered ROC
  AUC for every model. Gradient boosting already copes with 9% prevalence, and imperfect synthetic positives
  add noise. Augmentation is not a free win; it has to be measured per task, which is why it is a separate table.


## How it works

```
UCI encounters ──► prepare (1 row/patient, ICD-9 → chapters, payer, target)
                      │
                      ├──► train split ──► generator.fit ──► sample N rows ──┐
                      │                     (copula/CTGAN/TVAE/diffusion)     │
                      └──► holdout split (never seen by a generator) ◄────────┤
                                                                              ▼
                       fidelity: 1-KS/1-TVD · pairwise association · detection AUC
                       utility:  TSTR vs TRTR (ROC AUC, PR AUC, recall@top-10%)
                       privacy:  DCR vs holdout baseline → pass/fail gate
                       augment:  real + conditionally generated readmissions
```

| Path | What it is |
|---|---|
| [`src/synthbench/data.py`](src/synthbench/data.py) | Download, clean, ICD-9 grouping, stratified split |
| [`src/synthbench/generators/`](src/synthbench/generators) | Common `Generator` interface; SDV wrappers; [diffusion model](src/synthbench/generators/diffusion.py) |
| [`src/synthbench/evaluation/`](src/synthbench/evaluation) | Fidelity, utility, privacy metrics and the composite score |
| [`sagemaker/train.py`](sagemaker/train.py) | SageMaker training entry point; prints metrics for CloudWatch and HPO |
| [`sagemaker/launch.py`](sagemaker/launch.py) | Launch a training job or Bayesian HPO (Spot, early stopping, tags) |
| [`docs/tradeoffs.md`](docs/tradeoffs.md) | Model selection, sampling strategy, evaluation, and cost tradeoffs |
| [`docs/ai-assisted-development.md`](docs/ai-assisted-development.md) | How AI-generated code in this repo was reviewed, and what review caught |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
synthbench run --max-rows 30000 \
  --params '{"ctgan":{"epochs":150},"tvae":{"epochs":150},"diffusion":{"epochs":600}}'
python -m synthbench.plots results
pytest
```

The first run downloads the UCI archive (~3 MB) into `data/`.

### On SageMaker

```bash
pip install -e ".[sagemaker]"
python sagemaker/launch.py prepare --bucket <bucket>                     # writes + uploads train/holdout
python sagemaker/launch.py train --model diffusion --bucket <bucket> --role <execution-role-arn>
python sagemaker/launch.py tune  --model ctgan --bucket <bucket> --role <execution-role-arn> --max-jobs 20 --parallel 4
python sagemaker/launch.py tune  --model ctgan --bucket <bucket> --dry-run  # inspect the config, no AWS calls
```

The HPO objective is the composite `synth_score` (maximize). Privacy is emitted as a separate `privacy_pass`
metric and should be checked on the best job before using its data. The search spaces live in
`tuning_ranges()`.

## Limitations

- The diffusion model treats one-hot categoricals with Gaussian noise, not TabDDPM's multinomial diffusion. See
  [tradeoffs](docs/tradeoffs.md#2-how-the-diffusion-model-here-differs-from-tabddpm).
- DCR is a heuristic privacy check, not a formal guarantee. Data leaving an organization should also get a
  membership-inference test or differentially private training.
- Local results use CPU/Apple-silicon training on a 30K-patient sample with fixed seeds. Absolute numbers will move
  with more epochs and tuning; the evaluation harness is the reusable part.

## License

MIT. The dataset is distributed by the UCI Machine Learning Repository under CC BY 4.0.
