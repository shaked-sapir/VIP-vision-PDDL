#!/bin/bash
### Throughput of one served VLM on the pre-check frames: every domain at
### several concurrency levels, one run at a time so the card is never shared
### between measurements. CPU job; the model is the serve_vlm.sbatch job named
### by VIP_VLM_JOB. Submit from the checkout root:
###   VIP_VLM_JOB=<id> sbatch scripts/cluster_image/throughput.sbatch
### Knobs: VIP_VENDOR (default vllm_think), VIP_DOMAINS (default the five image
### domains), VIP_LEVELS (default "all 32 8 1"; `all` = the five problems
### together through throughput_probe.py, a number = vlm_precheck.py with that
### many --inference-workers), VIP_PROBLEMS (default 5).
#SBATCH --partition main
#SBATCH --job-name vip-throughput
#SBATCH --output logs/%x-%j.out
#SBATCH --time 1-00:00:00
#SBATCH --gpus=0
#SBATCH --mem 8G
#SBATCH --cpus-per-task 4

set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
module load anaconda
source activate "${VIP_ENV:-vip_venv11}"

VENDOR="${VIP_VENDOR:-vllm_think}"
ENDPOINT_FILE="logs/vlm_endpoint-${VIP_VLM_JOB:?set VIP_VLM_JOB=<serve_vlm job id>}.txt"

# Re-read on every call: a preempted serving job is requeued under the same id
# and may come back on another node.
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

for LEVEL in ${VIP_LEVELS:-all 32 8 1}; do
  for DOMAIN in ${VIP_DOMAINS:-blocksworld gripper depot hanoi npuzzle}; do
    case "${DOMAIN}" in
      depot|gripper) FRAMES="src/domains/${DOMAIN}/problems" ;;
      *) FRAMES="benchmark/data/${DOMAIN}/precheck_frames__seed7/training/image_trajectories" ;;
    esac
    wait_for_server || exit 1
    echo "=== $(date '+%F %T') domain=${DOMAIN} level=${LEVEL} base_url=${VIP_LLM_BASE_URL}"
    if [ "${LEVEL}" = "all" ]; then
      python -m scripts.cluster_image.throughput_probe --domain "${DOMAIN}" --vendor "${VENDOR}" \
        --frames-root "${FRAMES}" --problems "${VIP_PROBLEMS:-5}" \
        --inference-workers 32 --label "throughput_all"
    else
      python -m benchmark.vlm_precheck --domain "${DOMAIN}" --vendor "${VENDOR}" \
        --frames-root "${FRAMES}" --problems "${VIP_PROBLEMS:-5}" \
        --inference-workers "${LEVEL}" --label "throughput_w${LEVEL}"
    fi
    echo "=== $(date '+%F %T') done domain=${DOMAIN} level=${LEVEL} exit=$?"
  done
done
