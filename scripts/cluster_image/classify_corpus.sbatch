#!/bin/bash
### VLM classification of an existing image corpus in place
### (benchmark/infer_image_subset.py --all), one array task per domain, on CPU
### nodes: the model is a serve_vlm.sbatch job. Resumable: a problem folder
### that holds its .masking_info is skipped. Submit from the checkout root:
###   VIP_VLM_ENDPOINT_FILE=<path to logs/vlm_endpoint-<id>.txt> VIP_CORPUS=<corpus folder name> \
###     sbatch scripts/cluster_image/classify_corpus.sbatch
### The corpus of a domain is benchmark/data/<domain>/$VIP_CORPUS.
### Knobs: VIP_VENDOR (default vllm_think), VIP_WORKERS (frames of one problem
### in flight, default 12), VIP_PROBLEM_WORKERS (default 1), VIP_DOMAINS
### (space-separated, default the five image domains; the array index picks one).
#SBATCH --partition main
#SBATCH --job-name vip-classify
#SBATCH --output logs/%x-%A_%a.out
#SBATCH --time 0-12:00:00
#SBATCH --gpus=0
#SBATCH --mem 8G
#SBATCH --cpus-per-task 4
#SBATCH --array=0-4

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
module load anaconda
source activate "${VIP_ENV:-vip_venv11}"

DOMAINS=(${VIP_DOMAINS:-blocksworld hanoi npuzzle depot gripper})
DOMAIN="${DOMAINS[$SLURM_ARRAY_TASK_ID]}"
VENDOR="${VIP_VENDOR:-vllm_think}"
DATA_DIR="benchmark/data/${DOMAIN}/${VIP_CORPUS:?set VIP_CORPUS=<corpus folder name>}"
ENDPOINT_FILE="${VIP_VLM_ENDPOINT_FILE:?set VIP_VLM_ENDPOINT_FILE=<logs/vlm_endpoint-<id>.txt of the serving job>}"

# Re-read on every poll: a preempted serving job is requeued under the same id
# and may come back on another node.
for _ in $(seq 1 240); do
  if [ -s "${ENDPOINT_FILE}" ]; then
    export VIP_LLM_BASE_URL="http://$(cat "${ENDPOINT_FILE}")/v1"
    curl -sf -m 10 "${VIP_LLM_BASE_URL}/models" >/dev/null && break
  fi
  sleep 30
done
curl -sf -m 10 "${VIP_LLM_BASE_URL:-http://unset}/models" >/dev/null || { echo "the server of ${ENDPOINT_FILE} never answered" >&2; exit 1; }

echo "node=$(hostname) commit=$(cat PINNED_COMMIT 2>/dev/null || echo unpinned) domain=${DOMAIN} vendor=${VENDOR} base_url=${VIP_LLM_BASE_URL} data_dir=${DATA_DIR}"
python -m benchmark.infer_image_subset --domain "${DOMAIN}" --data-dir "${DATA_DIR}" \
  --vendor "${VENDOR}" --all \
  --inference-workers "${VIP_WORKERS:-12}" --problem-workers "${VIP_PROBLEM_WORKERS:-1}"
python -m benchmark.infer_image_subset --domain "${DOMAIN}" --data-dir "${DATA_DIR}" --summary
