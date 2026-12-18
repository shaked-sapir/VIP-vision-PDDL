#!/bin/bash
### A Gemma 4 model behind vLLM's OpenAI-compatible server, on one GPU node.
### The weights are downloaded to the node's local disk (nothing is written to
### the home HF cache) and the job ends by itself when the server is idle.
###
### Submit from the checkout root, picking the card on the command line:
###   VIP_VLM_MODEL=google/gemma-4-E4B-it VIP_VLM_NAME=gemma-4-e4b-it VIP_VLM_PORT=8021 \
###     sbatch --constraint "rtx_3090|rtx_4090|titan_rtx" scripts/cluster_image/serve_gemma4.sbatch
###   VIP_VLM_MODEL=google/gemma-4-12B-it VIP_VLM_NAME=gemma-4-12b-it VIP_VLM_PORT=8022 \
###     sbatch --constraint "rtx_6000|l40s" scripts/cluster_image/serve_gemma4.sbatch
### Environment knobs:
###   VIP_VLM_MODEL    Hugging Face model id                     (required)
###   VIP_VLM_NAME     --served-model-name                       (required)
###   VIP_VLM_PORT     port on the node                          (default 8020)
###   VIP_VLM_ENV      conda env with vllm                       (default vip_vllm)
###   VIP_VLM_MAXLEN   context length in tokens                  (default 16384)
###   VIP_VLM_MAXSEQS  concurrent sequences                      (default 32)
###   VIP_VLM_GPUUTIL  --gpu-memory-utilization                  (default 0.92)
###   VIP_VLM_EXTRA    extra `vllm serve` arguments
###   VIP_VLM_IDLE_MIN minutes without a request before the job ends (default 30)
###   VIP_VLM_WAIT_FIRST_MIN minutes the server waits for its first request (default 90)
###   VIP_VLM_REASONING  vLLM reasoning parser (default gemma4; glm45 for GLM-4.1V)
###   VIP_VLM_WORK     a script the job runs once the server answers (argument: the port);
###                    client work started this way needs no CPU-queue slot
### A file logs/vlm_hold-<jobid> touched within the idle window counts as activity.
### The node and port land in logs/vlm_endpoint-<jobid>.txt; GPU memory, host
### memory and request counters once a minute in logs/vlm_usage-<jobid>.txt.
#SBATCH --partition main
#SBATCH --job-name vip-gemma4
#SBATCH --output logs/%x-%j.out
#SBATCH --time 0-12:00:00
#SBATCH --gpus=1
#SBATCH --mem 24G
#SBATCH --tmp=40G

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs

export PIP_CONFIG_FILE=/dev/null
module load anaconda
source activate "${VIP_VLM_ENV:-vip_vllm}"
python -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__)"

MODEL="${VIP_VLM_MODEL:?set VIP_VLM_MODEL=<hugging face id>}"
NAME="${VIP_VLM_NAME:?set VIP_VLM_NAME=<served model name>}"
PORT="${VIP_VLM_PORT:-8020}"
IDLE_MIN="${VIP_VLM_IDLE_MIN:-30}"
WAIT_FIRST_MIN="${VIP_VLM_WAIT_FIRST_MIN:-90}"

LOCAL_ROOT="/scratch/${SLURM_JOB_USER}/${SLURM_JOB_ID}"
[ -d "${LOCAL_ROOT}" ] || LOCAL_ROOT="${TMPDIR:-/tmp}/vip-gemma4-${SLURM_JOB_ID}"
SERVE_FROM="${LOCAL_ROOT}/model"
mkdir -p "${SERVE_FROM}"
export HF_HOME="${LOCAL_ROOT}/hf_home"
df -h "${LOCAL_ROOT}" | tail -1
DOWNLOAD_STARTED=$(date +%s)
HF_HUB_DISABLE_XET=1 hf download "${MODEL}" --local-dir "${SERVE_FROM}" > /dev/null
echo "downloaded ${MODEL} in $(( $(date +%s) - DOWNLOAD_STARTED )) s: $(du -shL "${SERVE_FROM}" | cut -f1)"

echo "node=$(hostname) job=${SLURM_JOB_ID} model=${MODEL} served_as=${NAME} port=${PORT} idle_min=${IDLE_MIN}"
nvidia-smi -L
nvidia-smi --query-gpu=driver_version,memory.total --format=csv,noheader

vllm serve "${SERVE_FROM}" \
  --served-model-name ${NAME} \
  --host 0.0.0.0 --port "${PORT}" \
  --dtype bfloat16 \
  --max-model-len "${VIP_VLM_MAXLEN:-16384}" \
  --gpu-memory-utilization "${VIP_VLM_GPUUTIL:-0.92}" \
  --limit-mm-per-prompt '{"image": 4, "audio": 0}' \
  --enable-prefix-caching \
  --reasoning-parser "${VIP_VLM_REASONING:-gemma4}" \
  --max-num-seqs "${VIP_VLM_MAXSEQS:-32}" \
  ${VIP_VLM_EXTRA:-} &
SERVER_PID=$!

CGROUP="/sys/fs/cgroup$(awk -F: '$1 == "0" {print $3}' /proc/self/cgroup)"
host_memory() {
  # Current and peak memory of the job's cgroup, in MiB (blank when unreadable).
  local now peak
  now=$(cat "${CGROUP}/memory.current" 2>/dev/null || true)
  peak=$(cat "${CGROUP}/memory.peak" 2>/dev/null || true)
  echo "host_mib=${now:+$(( now / 1048576 ))} host_peak_mib=${peak:+$(( peak / 1048576 ))} rss_mib=$(ps -o rss= -p "${SERVER_PID}" --ppid "${SERVER_PID}" 2>/dev/null | awk '{s += $1} END {print int(s / 1024)}')"
}
metric_sum() {
  # Sum of one Prometheus metric over its label sets (0 when absent).
  curl -s -m 10 "http://localhost:${PORT}/metrics" | awk -v m="$1" 'index($1, m) == 1 {s += $NF} END {printf "%d\n", s}'
}

USAGE="logs/vlm_usage-${SLURM_JOB_ID}.txt"
HOLD="logs/vlm_hold-${SLURM_JOB_ID}"
READY_AT=""
LAST_ACTIVE=$(date +%s)
LAST_DONE=0
SEEN_REQUEST=0
while kill -0 "${SERVER_PID}" 2>/dev/null; do
  sleep 60
  NOW=$(date +%s)
  if [ -z "${READY_AT}" ]; then
    echo "$(date '+%F %T') loading $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) $(host_memory)" >> "${USAGE}"
    if curl -sf -m 10 "http://localhost:${PORT}/v1/models" > /dev/null; then
      READY_AT=${NOW}
      LAST_ACTIVE=${NOW}
      echo "$(hostname):${PORT}" > "logs/vlm_endpoint-${SLURM_JOB_ID}.txt"
      echo "server ready at $(date '+%F %T'), $(( NOW - DOWNLOAD_STARTED )) s after the download began"
      if [ -n "${VIP_VLM_WORK:-}" ]; then
        bash "${VIP_VLM_WORK}" "${PORT}" > "logs/vlm_work-${SLURM_JOB_ID}.out" 2>&1 &
      fi
    fi
    continue
  fi
  DONE=$(metric_sum "vllm:request_success_total")
  BUSY=$(( $(metric_sum "vllm:num_requests_running") + $(metric_sum "vllm:num_requests_waiting") ))
  echo "$(date '+%F %T') gpu=$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader) done=${DONE} busy=${BUSY} $(host_memory)" >> "${USAGE}"
  if [ "${DONE}" -ne "${LAST_DONE}" ] || [ "${BUSY}" -gt 0 ]; then
    LAST_ACTIVE=${NOW}; LAST_DONE=${DONE}; SEEN_REQUEST=1
  fi
  if [ -e "${HOLD}" ] && [ $(( NOW - $(stat -c %Y "${HOLD}") )) -lt $(( IDLE_MIN * 60 )) ]; then
    LAST_ACTIVE=${NOW}
  fi
  LIMIT=$(( IDLE_MIN * 60 ))
  [ "${SEEN_REQUEST}" -eq 0 ] && LIMIT=$(( WAIT_FIRST_MIN * 60 ))
  if [ $(( NOW - LAST_ACTIVE )) -ge "${LIMIT}" ]; then
    echo "idle for $(( (NOW - LAST_ACTIVE) / 60 )) min (requests served: ${DONE}); shutting the server down at $(date '+%F %T')"
    rm -f "logs/vlm_endpoint-${SLURM_JOB_ID}.txt"
    kill -TERM "${SERVER_PID}"
    break
  fi
done
wait "${SERVER_PID}" || true
echo "server ended at $(date '+%F %T'); $(host_memory)"
