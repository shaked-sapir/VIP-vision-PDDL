#!/bin/bash
### The 331-frame VLM pre-check against the serve_qwen4.sbatch server, through
### scripts/cluster_image/qwen4_precheck.py. CPU job. Submit from the checkout root:
###   VIP_VLM_JOB=<serve job id> sbatch --array=0-4 scripts/cluster_image/qwen4_precheck.sbatch
###       one array task per domain, all at once (accuracy run; the card is shared)
###   VIP_VLM_JOB=<id> VIP_LEVELS="8 1" sbatch scripts/cluster_image/qwen4_precheck.sbatch
###       no array: every level and domain one after the other (timing run)
### Knobs: VIP_VENDOR (default vllm_qwen4_think), VIP_LABEL (default precheck),
### VIP_WORKERS (calls in flight of an array task, default 1), VIP_PROBLEMS (default 5),
### VIP_DOMAINS (default the five image domains).
#SBATCH --partition main
#SBATCH --job-name vip-qwen4-precheck
#SBATCH --output logs/%x-%A_%a.out
#SBATCH --time 0-12:00:00
#SBATCH --gpus=0
#SBATCH --mem 8G
#SBATCH --cpus-per-task 4

set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
module load anaconda
source activate "${VIP_ENV:-vip_venv11}"

VENDOR="${VIP_VENDOR:-vllm_qwen4_think}"
LABEL="${VIP_LABEL:-precheck}"
DOMAINS=(${VIP_DOMAINS:-blocksworld hanoi npuzzle depot gripper})
ENDPOINT_FILE="logs/vlm_endpoint-${VIP_VLM_JOB:?set VIP_VLM_JOB=<serve_qwen4 job id>}.txt"

# Re-read on every call: a preempted serving job comes back on another node.
wait_for_server() {
  for _ in $(seq 1 240); do
    if [ -s "${ENDPOINT_FILE}" ]; then
      export VIP_LLM_BASE_URL="http://$(cat "${ENDPOINT_FILE}")/v1"
      curl -sf -m 10 "${VIP_LLM_BASE_URL}/models" >/dev/null && return 0
    fi
    sleep 30
  done
  echo "server of job ${VIP_VLM_JOB} never answered" >&2
  return 1
}

run_one() {  # domain, calls in flight, label
  case "$1" in
    depot|gripper) FRAMES="src/domains/$1/problems" ;;
    *) FRAMES="benchmark/data/$1/precheck_frames__seed7/training/image_trajectories" ;;
  esac
  wait_for_server || exit 1
  echo "=== $(date '+%F %T') domain=$1 workers=$2 label=$3 vendor=${VENDOR} base_url=${VIP_LLM_BASE_URL}"
  python -m scripts.cluster_image.qwen4_precheck --domain "$1" --vendor "${VENDOR}" \
    --frames-root "${FRAMES}" --problems "${VIP_PROBLEMS:-5}" \
    --inference-workers "$2" --label "$3"
  echo "=== $(date '+%F %T') done domain=$1 workers=$2 exit=$?"
}

if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  run_one "${DOMAINS[$SLURM_ARRAY_TASK_ID]}" "${VIP_WORKERS:-1}" "${LABEL}"
else
  for LEVEL in ${VIP_LEVELS:-8 1}; do
    for DOMAIN in "${DOMAINS[@]}"; do
      run_one "${DOMAIN}" "${LEVEL}" "${LABEL}_w${LEVEL}"
    done
  done
fi
