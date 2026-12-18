#!/usr/bin/env bash
# End-to-end local test on FAKE data, CPU only, tiny configuration:
#   fake data -> Spark preprocess (20,000-row training sample) -> CTGAN, 3 epochs (snapshot after epoch 2)
#   -> 2 shards, 50,000 rows -> evaluate vs validation/holdout -> publish
# Usage: PYTHON=/path/to/venv/bin/python [WORK_DIR=/some/dir] ./run_local_test.sh
# Needs: Java 17 (PySpark), and the packages in requirements.txt plus pyspark, boto3 and pandas.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
WORK_DIR="${WORK_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/ctganlab.XXXXXX")}"
SAMPLE_ROWS=20000
EPOCHS=3
SHARDS=2
TOTAL_ROWS=50000
CHUNK_ROWS=10000  # smaller than a shard, so the chunked path runs too
# A 3-epoch toy model is not expected to pass real quality thresholds: these only prove the gate runs and fails
# on bad data (tests do that). Real thresholds come from a pilot run on real data.
EVAL_MAX_TVD="${EVAL_MAX_TVD:-0.5}"
EVAL_MAX_QUANTILE_GAP="${EVAL_MAX_QUANTILE_GAP:-1.0}"
STEP_TIMEOUT_SECONDS=1800

if command -v timeout >/dev/null 2>&1; then
  limited() { timeout "${STEP_TIMEOUT_SECONDS}" "$@"; }
else
  echo "warning: no 'timeout' command found; steps run without a time limit" >&2
  limited() { "$@"; }
fi
step() { printf '\n== %s\n' "$1"; }

cd "${HERE}"
unset SM_CHANNEL_TRAIN SM_MODEL_DIR  # use the local --train-dir / --model-dir fallbacks
export SPARK_LOCAL_IP=127.0.0.1
export PYSPARK_PYTHON="${PYTHON}"
export PYSPARK_SUBMIT_ARGS="--master local[2] --driver-memory 2g --conf spark.ui.enabled=false --conf spark.ui.showConsoleProgress=false pyspark-shell"
echo "work dir: ${WORK_DIR}"

step "1/6 fake data (200,000 rows)"
limited "${PYTHON}" make_fake_data.py --output "${WORK_DIR}/raw/claims_fake.parquet"

step "2/6 Spark preprocess"
limited "${PYTHON}" preprocess_spark.py --input "${WORK_DIR}/raw" --output "${WORK_DIR}/staged" \
  --config schema.json --sample-size "${SAMPLE_ROWS}"
cat "${WORK_DIR}/staged/profile.json"; echo

step "3/6 train CTGAN (${EPOCHS} epochs)"
limited "${PYTHON}" train_ctgan.py --train-dir "${WORK_DIR}/staged/train_sample" --model-dir "${WORK_DIR}/model" \
  --epochs "${EPOCHS}" --checkpoint_every 2 --enable_gpu false | tee "${WORK_DIR}/train.log"
metric_lines="$(grep -c '^\[metric\] epoch=' "${WORK_DIR}/train.log" || true)"
[ "${metric_lines}" -eq "${EPOCHS}" ] || { echo "expected ${EPOCHS} metric lines, got ${metric_lines}" >&2; exit 1; }
grep -q '"partial": false' "${WORK_DIR}/model/train_meta.json" || { echo "final model is marked partial" >&2; exit 1; }

step "4/6 generate ${TOTAL_ROWS} rows in ${SHARDS} shards"
for ((shard = 0; shard < SHARDS; shard++)); do
  limited "${PYTHON}" generate_shard.py --shard-index "${shard}" --num-shards "${SHARDS}" --total-rows "${TOTAL_ROWS}" \
    --chunk-rows "${CHUNK_ROWS}" --model-dir "${WORK_DIR}/model" --output-dir "${WORK_DIR}/synthetic"
done

step "5/6 evaluate synthetic rows against validation and holdout"
limited "${PYTHON}" evaluate_synthetic.py --schema schema.json --synthetic "${WORK_DIR}/synthetic" \
  --validation "${WORK_DIR}/staged/validation" --train-sample "${WORK_DIR}/staged/train_sample" \
  --holdout "${WORK_DIR}/staged/holdout" --max-tvd "${EVAL_MAX_TVD}" --max-quantile-gap "${EVAL_MAX_QUANTILE_GAP}"

step "6/6 publish manifest"
limited "${PYTHON}" publish_manifest.py --location "${WORK_DIR}/synthetic" --total-rows "${TOTAL_ROWS}" \
  --num-shards "${SHARDS}" --verify-checksums
[ -f "${WORK_DIR}/synthetic/_SUCCESS" ] || { echo "_SUCCESS is missing" >&2; exit 1; }
echo "local test passed; output kept in ${WORK_DIR}"
