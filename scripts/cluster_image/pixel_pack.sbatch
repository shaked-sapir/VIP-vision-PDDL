#!/bin/bash
### One task = one pack of a pixel pack manifest
### (scripts/cluster_image/make_pixel_pack_manifest.py): every run of the pack
### (one arm on one cell each) trains at the same time on the task's one GPU,
### each as its own backfill_baseline process into its own output cell. A run
### whose row exists does nothing, so a requeued or resubmitted pack resumes.
### Runs of a pack share the card: their seconds are not timings.
###
### Submit from the project root, the small packs on any card that holds the
### small budget and the large packs on 48 GB cards:
###   VIP_PX_OUT_PREFIX=benchmark/running_results_small10_pixel26_ep5000 \
###   VIP_PX_ARGS="--epochs 5000 --budget-mode fixed --learn-timeout 1000000 --row-tag budget=none" \
###   sbatch --constraint "rtx_4090|rtx_6000" --array=0-40 scripts/cluster_image/pixel_pack.sbatch <manifest>
###
### Rows land under ${VIP_PX_OUT_PREFIX}_<domain>_<arm>/; each run also writes
### <out root>/hardware/<cell>.json with the pack size (shared_processes).
###   VIP_PX_SOURCE_ROOT  frozen source tree (default benchmark/running_results_image_src)
###   VIP_PX_DATA_ROOT    prefix of the manifest's data_dir (default: none)
###   VIP_PX_THREADS      CPU threads per run (default 2)
###   VIP_PX_MPS=0        do not start an NVIDIA MPS daemon for the pack (default: start one;
###                       without it the runs of a pack take turns on the card)
###   VIP_ENV             conda env (default vip_venv11)
### Cluster limits for GPU jobs (IT, 2026-12-06): at most 24 GB host memory per GPU and the default 6 CPUs per GPU.
### Measured: a pack of 6 runs peaked at 10.7 GB host memory and used under 5 cores.
#SBATCH --partition main
#SBATCH --job-name vip-pxp
#SBATCH --output logs/%x-%A_%a.out
#SBATCH --time 1-00:00:00
#SBATCH --gpus=1
#SBATCH --mem 24G

set -uo pipefail

cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs

MANIFEST="${1:?usage: pixel_pack.sbatch <pixel pack manifest csv>}"
OUT_PREFIX="${VIP_PX_OUT_PREFIX:?set VIP_PX_OUT_PREFIX}"
SOURCE_ROOT="${VIP_PX_SOURCE_ROOT:-benchmark/running_results_image_src}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"
TAG="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-0}}_${TASK}"

ROWS="$(tail -n +2 "$MANIFEST" | tr -d '\r' | awk -F, -v pack="$TASK" '$1 == pack')"
COUNT="$(printf '%s\n' "$ROWS" | grep -c . || true)"
if [ "$COUNT" -lt 1 ]; then
    echo "ERROR: no manifest row for pack ${TASK} in ${MANIFEST}" >&2
    exit 1
fi

echo "SLURM_JOBID=${SLURM_JOB_ID:-?} node=${SLURM_JOB_NODELIST:-?} commit=$(cat PINNED_COMMIT 2>/dev/null || echo unpinned) restarts=${SLURM_RESTART_COUNT:-0}"
echo "pack=${TASK}: ${COUNT} runs, cpus=${SLURM_CPUS_PER_TASK:-?}, extra_args=${VIP_PX_ARGS:-}"

module load anaconda
source activate "${VIP_ENV:-vip_venv11}"
export OMP_NUM_THREADS="${VIP_PX_THREADS:-2}" MKL_NUM_THREADS="${VIP_PX_THREADS:-2}"

GPU_LOG="logs/${SLURM_JOB_NAME:-vip-pxp}-gpu-${TAG}.csv"
CARD="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
echo "$CARD"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 15 > "$GPU_LOG" &
GPU_LOG_PID=$!
trap 'kill "$GPU_LOG_PID" 2>/dev/null || true' EXIT

MPS=0
if [ "${VIP_PX_MPS:-1}" = "1" ] && [ "$COUNT" -gt 1 ]; then
    export CUDA_MPS_PIPE_DIRECTORY="/tmp/mps_pipe_${SLURM_JOB_ID}" CUDA_MPS_LOG_DIRECTORY="/tmp/mps_log_${SLURM_JOB_ID}"
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    if nvidia-cuda-mps-control -d; then
        MPS=1
        trap 'kill "$GPU_LOG_PID" 2>/dev/null || true; echo quit | nvidia-cuda-mps-control 2>/dev/null || true' EXIT
    else
        unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
    fi
fi
echo "mps=${MPS}"

STARTED="$(date +%s)"
PIDS=(); NAMES=(); HARDWARE=()
while IFS=, read -r _PACK _CARD DOMAIN DATA_DIR EXPERIMENT CELL ARM RESIZE ESTIMATE; do
    DATA_DIR="${VIP_PX_DATA_ROOT:+${VIP_PX_DATA_ROOT}/}${DATA_DIR}"
    OUT_ROOT="${OUT_PREFIX}_${DOMAIN}_${ARM}"
    RUN_LOG="logs/${SLURM_JOB_NAME:-vip-pxp}-${TAG}__${DOMAIN}__${ARM}__${CELL}.log"
    echo "run: domain=${DOMAIN} arm=${ARM} cell=${CELL} resize=${RESIZE} estimated_mib=${ESTIMATE} log=${RUN_LOG}"
    python -m benchmark.backfill_baseline \
        --experiment-dir "${SOURCE_ROOT}/${DOMAIN}/${EXPERIMENT}" \
        --data-dir "$DATA_DIR" \
        --baselines "$ARM" \
        --cells "$CELL" \
        --resize "$RESIZE" \
        --out-root "$OUT_ROOT" \
        --device cuda \
        --workers 1 ${VIP_PX_ARGS:-} > "$RUN_LOG" 2>&1 &
    PIDS+=($!)
    NAMES+=("${DOMAIN} ${ARM} ${CELL}")
    HARDWARE+=("${OUT_ROOT}/hardware/${CELL}.json|${DOMAIN}|${ARM}|${CELL}|${OUT_ROOT}/${DOMAIN}/${EXPERIMENT}/testing/${CELL}|${RUN_LOG}")
done <<< "$ROWS"

FAILED=0
RCS=()
for INDEX in "${!PIDS[@]}"; do
    RC=0
    wait "${PIDS[$INDEX]}" || RC=$?
    IFS='|' read -r _ _ _ _ _ PACK_RUN_LOG <<< "${HARDWARE[$INDEX]}"
    if [ "$RC" = "0" ] && grep -q "no seed produced a model" "$PACK_RUN_LOG"; then
        echo "ERROR: ${NAMES[$INDEX]} trained no model (see ${PACK_RUN_LOG})" >&2
        RC=3
    fi
    RCS+=("$RC")
    echo "run done: ${NAMES[$INDEX]} rc=${RC}"
    [ "$RC" = "0" ] || FAILED=$((FAILED + 1))
done
WALL="$(( $(date +%s) - STARTED ))"
PEAK="$(awk -F', ' '{gsub(/ MiB/,"",$2); if ($2+0>m) m=$2+0} END{print m+0}' "$GPU_LOG")"

for INDEX in "${!HARDWARE[@]}"; do
    IFS='|' read -r FILE DOMAIN ARM CELL OUT_CELL RUN_LOG <<< "${HARDWARE[$INDEX]}"
    rm -rf "${OUT_CELL}/temp_rosame_workspace" 2>/dev/null || true
    # A run that found its row already written trained nothing: keep its first record.
    if [ "${RCS[$INDEX]}" = "0" ] && ! grep -q "all requested baselines already present" "$RUN_LOG"; then
        mkdir -p "$(dirname "$FILE")"
        printf '{"domain": "%s", "arm": "%s", "cell": "%s", "node": "%s", "card": "%s", "shared_processes": %s, "mps": %s, "pack_peak_gpu_memory_mib": %s, "pack_wall_seconds": %s, "job": "%s", "restarts": %s}\n' \
            "$DOMAIN" "$ARM" "$CELL" "${SLURM_JOB_NODELIST:-?}" "$CARD" "$COUNT" "$MPS" "$PEAK" "$WALL" "${SLURM_JOB_ID:-?}" "${SLURM_RESTART_COUNT:-0}" > "$FILE"
    fi
done
echo "peak_gpu_memory_used=${PEAK} MiB wall_seconds=${WALL}"
echo "pack: ${TASK} runs=${COUNT} failed=${FAILED}"
[ "$FAILED" = "0" ]
