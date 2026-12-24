#!/bin/bash
### Cached classification of one corpus against a serve_vlm.sbatch job, on CPU
### nodes. One array task is one shard of the corpus's problems; a task first
### warms the classification cache with its share of the distinct images
### (benchmark/warm_classification_cache.py, one flat queue), then writes its
### problems' inferred files (benchmark/infer_image_subset.py), which reads
### every frame from the cache. Resumable: a stored image is not sent again and
### a problem that holds its .masking_info is skipped.
###
### Submit from the checkout root, one array per domain:
###   VIP_VLM_ENDPOINT_FILE=<logs/vlm_endpoint-<id>.txt> VIP_DOMAIN=<domain> VIP_CORPUS=<corpus folder name> \
###     sbatch --array=0-3 scripts/cluster_image/classify_cached.sbatch
### The array's size is the shard count unless VIP_SHARDS names it.
### Knobs: VIP_VENDOR (default vllm_think), VIP_WARM_WORKERS (images in flight
### per task, default 8), VIP_PROBLEM_WORKERS (default 4), VIP_WORKERS (frames
### of one problem read together, default 4), VIP_SKIP_GT (default init_final),
### VIP_CLAIM_TIMEOUT (seconds, default 1800), VIP_PROBLEMS_FILE (a list of
### problem folder names instead of the whole pool), VIP_STAGE (warm | infer |
### both, default both), VIP_START_AT (epoch seconds; the task sleeps until
### then, so tasks submitted apart start their requests together).
### Memory: measured peaks are 0.8 to 2.3 GB per task.
#SBATCH --partition main
#SBATCH --job-name vip-classify-cached
#SBATCH --output logs/%x-%A_%a.out
#SBATCH --time 1-00:00:00
#SBATCH --gpus=0
#SBATCH --mem 4G
#SBATCH --cpus-per-task 4

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
module load anaconda
source activate "${VIP_ENV:-vip_venv11}"

DOMAIN="${VIP_DOMAIN:?set VIP_DOMAIN=<domain>}"
VENDOR="${VIP_VENDOR:-vllm_think}"
DATA_DIR="benchmark/data/${DOMAIN}/${VIP_CORPUS:?set VIP_CORPUS=<corpus folder name>}"
ENDPOINT_FILE="${VIP_VLM_ENDPOINT_FILE:?set VIP_VLM_ENDPOINT_FILE=<logs/vlm_endpoint-<id>.txt of the serving job>}"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"
SHARDS="${VIP_SHARDS:-${SLURM_ARRAY_TASK_COUNT:-1}}"
SKIP_GT="${VIP_SKIP_GT:-init_final}"
CLAIM_TIMEOUT="${VIP_CLAIM_TIMEOUT:-1800}"
STAGE="${VIP_STAGE:-both}"
POOL="${DATA_DIR}/training/image_trajectories"

for _ in $(seq 1 2880); do
  if [ -s "${ENDPOINT_FILE}" ]; then
    export VIP_LLM_BASE_URL="http://$(cat "${ENDPOINT_FILE}")/v1"
    curl -sf -m 10 "${VIP_LLM_BASE_URL}/models" >/dev/null && break
  fi
  sleep 30
done
curl -sf -m 10 "${VIP_LLM_BASE_URL:-http://unset}/models" >/dev/null || { echo "the server of ${ENDPOINT_FILE} never answered" >&2; exit 1; }

# This shard's problems: every SHARDS-th folder of the selection, in pool order.
SELECTION="logs/classify_${DOMAIN}_${SLURM_JOB_ID}_shard${SHARD}.txt"
if [ -n "${VIP_PROBLEMS_FILE:-}" ]; then
  cat "${VIP_PROBLEMS_FILE}"
else
  python -m benchmark.infer_image_subset --domain "${DOMAIN}" --data-dir "${DATA_DIR}" --all --list-only 2>/dev/null
fi | while IFS= read -r NAME; do
  # Only pool folders: an import of the listing command prints to stdout.
  if [ -n "${NAME}" ] && [ -d "${POOL}/${NAME}" ]; then echo "${NAME}"; fi
done | awk -v n="${SHARDS}" -v i="${SHARD}" '(NR - 1) % n == i' > "${SELECTION}"

echo "node=$(hostname) commit=$(cat PINNED_COMMIT 2>/dev/null || echo unpinned) domain=${DOMAIN} vendor=${VENDOR} base_url=${VIP_LLM_BASE_URL} data_dir=${DATA_DIR} shard=${SHARD}/${SHARDS} problems=$(wc -l < "${SELECTION}") stage=${STAGE}"

if [ -n "${VIP_START_AT:-}" ] && [ "$(date +%s)" -lt "${VIP_START_AT}" ]; then
  sleep "$(( VIP_START_AT - $(date +%s) ))"
fi
echo "requests start at $(date +%H:%M:%S)"

if [ "${STAGE}" != "infer" ]; then
  WARM_FROM=(--all)
  if [ -n "${VIP_PROBLEMS_FILE:-}" ]; then WARM_FROM=(--problems-file "${VIP_PROBLEMS_FILE}"); fi
  python -m benchmark.warm_classification_cache --domain "${DOMAIN}" --data-dir "${DATA_DIR}" \
    --vendor "${VENDOR}" "${WARM_FROM[@]}" --shard "${SHARD}/${SHARDS}" \
    --classification-cache on --skip-gt-frames "${SKIP_GT}" --claim-timeout "${CLAIM_TIMEOUT}" \
    --workers "${VIP_WARM_WORKERS:-8}"
fi
if [ "${STAGE}" != "warm" ]; then
  python -m benchmark.infer_image_subset --domain "${DOMAIN}" --data-dir "${DATA_DIR}" \
    --vendor "${VENDOR}" --problems-file "${SELECTION}" \
    --classification-cache on --skip-gt-frames "${SKIP_GT}" --claim-timeout "${CLAIM_TIMEOUT}" \
    --inference-workers "${VIP_WORKERS:-4}" --problem-workers "${VIP_PROBLEM_WORKERS:-4}"
fi
echo "shard ${SHARD}/${SHARDS} of ${DOMAIN} done; stale claims: $(find "${DATA_DIR}/classification_cache" -name '*.claim*' 2>/dev/null | wc -l)"
