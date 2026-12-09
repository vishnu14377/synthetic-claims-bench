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
