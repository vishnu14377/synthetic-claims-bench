Train rows: 21,000 · holdout rows: 9,000 · 30-day readmission rate: 8.8%

| Model | Score | Marginals | Pairwise | Detection AUC ↓ | TSTR AUC | Utility kept | DCR ratio | Privacy | Fit (s) |
|---|---|---|---|---|---|---|---|---|---|
| copy of train (sanity check) | 0.990 | 0.993 | 0.991 | 0.502 | 0.633 | 0.98 | 0.00 | **FAIL** | 0 |
| gaussian_copula | 0.478 | 0.842 | 0.942 | 0.999 | 0.517 | 0.12 | 1.58 | pass | 6 |
| ctgan | 0.654 | 0.916 | 0.957 | 0.905 | 0.575 | 0.55 | 1.14 | pass | 256 |
| tvae | 0.445 | 0.837 | 0.933 | 0.995 | 0.500 (target collapsed) | 0.00 | 0.76 | **FAIL** | 69 |
| diffusion | 0.716 | 0.919 | 0.895 | 0.818 | 0.593 | 0.69 | 1.13 | pass | 174 |

Real-data ceiling (TRTR): ROC AUC 0.636, PR AUC 0.157, recall@top10% 0.217

Minority augmentation (real train + conditionally generated readmissions):

| Model | ROC AUC | PR AUC | Recall @ top 10% |
|---|---|---|---|
| real only | 0.636 | 0.157 | 0.217 |
| + gaussian_copula | 0.633 | 0.152 | 0.226 |
| + ctgan | 0.595 | 0.120 | 0.157 |
| + tvae | n/a (no positive rows generated) | | |
| + diffusion | 0.622 | 0.136 | 0.179 |
