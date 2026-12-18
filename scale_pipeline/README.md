# scale_pipeline

A small reference implementation of an S3 to SageMaker pipeline: train CTGAN on a sample of a large claims-like table, then generate synthetic rows in shards.
The local test ran on fake data on a CPU laptop. The SageMaker launcher was written from the docs (sagemaker 3.33.0) and has not been run against AWS.

| Script | What it does |
|---|---|
| `make_fake_data.py` | Writes fake claims-like Parquet (fake ids only, fixed seed). |
| `preprocess_spark.py` | PySpark: hash-split by member (sha2 of the normalised id), deterministic member-level stratified sample, keep-list of categories learned on the train SAMPLE and applied to every split, width/memory pre-flight, `profile.json` (written last). |
| `train_ctgan.py` | CTGAN training in SageMaker script mode (`SM_CHANNEL_TRAIN`, `SM_MODEL_DIR`). Pre-flight width/RAM check, `[plan]` line, `--target_steps` / `--max_minutes` / `--checkpoint_every`, snapshot on SIGTERM; prints `[metric]` lines (last batch of each epoch). |
| `generate_shard.py` | Generates one shard in seeded chunks (chunk size capped by the model's encoded width) and writes its checksummed shard manifest last. Aborts if library versions differ from training. |
| `evaluate_synthetic.py` | Compares synthetic rows with validation/holdout (category TVD, quantile gaps, copies of train rows). The launcher gates publish on it. |
| `publish_manifest.py` | Validates all shards (quota, sizes, Parquet footer rows, optional sha256), writes `manifest.json` with lineage, then an empty `_SUCCESS` last. Local path or `s3://`. |
| `launch_sagemaker.py` | Starts the jobs with the SageMaker SDK. Needs `CTGANLAB_ROLE_ARN` and `CTGANLAB_BUCKET` (optional `CTGANLAB_KMS_KEY_ARN`); `--dry-run` makes no AWS calls. Install `requirements-local.txt` first (it includes `six`, which the SDK needs but does not declare). |
| `run_local_test.sh` | Whole pipeline locally: 20,000-row sample, 3 epochs (with a snapshot), 2 shards, 50,000 rows, evaluate, publish. Set `PYTHON=` to a venv with `requirements-local.txt` installed; needs Java 17. |

S3 layout: `raw/` (input), `staged/<run_id>/` (train_sample, validation, holdout, profile.json), `model/<run_id>/` (the SDK's `<job>/output/model.tar.gz` plus `model_uri.txt`), `synthetic/<run_id>/` (part files, shard manifests, `manifest.json`, `_SUCCESS`).

Behaviour to know before a real run:
- `min_category_count` counts rows in the training SAMPLE (it used to count the whole train split), so it collapses far more categories at the same value. On the fake table the encoded width fell from about 960 to 269. Choose it from the data-use agreement's small-cell rule.
- The sample is member-level: all rows of a sampled member are in or out together, chosen by a hash, so it does not change with cluster size. Small strata are over-sampled, so the class prior of the sample differs from the real one; `profile.json` has `train_rows_by_stratum`, `sample_rows_by_stratum` and the fractions.
- Training sizes itself from `--target_steps` (epochs = ceil(steps / steps per epoch)); run a 2-epoch pilot on the real extract first and read `[plan]`/`[report]`. The launcher stops training at 90 % of the 24 h cap and a stopped job still uploads a model marked `"partial": true` in `train_meta.json`.
- Generation is not re-runnable over a published prefix: the launcher refuses when `_SUCCESS` exists. Re-run failed shards with `--stage generate --only-shards 3 5` and the same `--run-id`, `--base-seed`, `--chunk-rows`.
- `evaluate_synthetic.py` thresholds are placeholders; set them from a pilot run.

Tested: the local test above, the publish checks (local, and S3 through a mock), the launcher dry run, the launcher's job assembly against fakes.
Not tested: any SageMaker job or real S3; the Spark container (the pinned image tag was only resolved offline); GPU training; the pip install of `constraints.txt` inside the containers; the evaluation step reading S3 through pyarrow; network isolation and KMS (commented options and the optional key); production-scale volume (memory and file sizes need a pilot run).
Saved models are pickles: load only your own. A shard reproduces on CPU only, with the same model, seed, library versions and the effective `chunk_rows` recorded in its manifest.
