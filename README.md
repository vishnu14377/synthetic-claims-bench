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

<!-- RESULTS -->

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
