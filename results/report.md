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
