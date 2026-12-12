#!/bin/bash
### One task = one row (domain, arm, cell) of a per-run pixel manifest
### (scripts/cluster_image/make_pixel_cell_manifest.py): one pixel arm on one
### cell's frozen observations and frames, alone on one GPU
### (benchmark/backfill_baseline.py --out-root). A task whose row already
### exists does nothing, so a requeued or resubmitted task resumes.
###
### Submit from the project root, one array per (domain, arm), picking the GPU
### type on the command line:
###   VIP_PX_OUT_PREFIX=benchmark/running_results_small10_pixel26_ep5000 \
###   VIP_PX_ARGS="--epochs 5000 --budget-mode fixed --learn-timeout 1000000 --row-tag budget=none" \
###   sbatch --constraint rtx_6000 --array=0-29 scripts/cluster_image/pixel_cell.sbatch <manifest>
###
### Rows land under ${VIP_PX_OUT_PREFIX}_<domain>_<arm>/, so two arms never
### write the same output cell. Each task also writes
### <out root>/hardware/<cell>.json (node, card, peak GPU memory, wall seconds).
###   VIP_PX_SOURCE_ROOT  frozen source tree (default benchmark/running_results_image_src)
###   VIP_PX_DATA_ROOT    prefix of the manifest's data_dir (default: none, the checkout)
###   VIP_PX_DEVICE       torch device (default cuda)
###   VIP_PX_ARGS         further backfill_baseline flags
###   VIP_ENV             conda env (default vip_venv11)
### Cluster limits for GPU jobs (IT, 2026-12-06): at most 24 GB host memory per GPU and the default 6 CPUs per GPU.
### Measured: one run peaks at 1.5 to 3.6 GB host memory and uses about one core.
#SBATCH --partition main
#SBATCH --job-name vip-pxc
#SBATCH --output logs/%x-%A_%a.out
#SBATCH --time 12:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task 4
#SBATCH --mem 12G

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs

MANIFEST="${1:?usage: pixel_cell.sbatch <pixel cell manifest csv>}"
OUT_PREFIX="${VIP_PX_OUT_PREFIX:?set VIP_PX_OUT_PREFIX}"
SOURCE_ROOT="${VIP_PX_SOURCE_ROOT:-benchmark/running_results_image_src}"
DEVICE="${VIP_PX_DEVICE:-cuda}"

TASK="${SLURM_ARRAY_TASK_ID:-0}"
LINE="$(sed -n "$((TASK + 2))p" "$MANIFEST" | tr -d '\r')"
if [ -z "$LINE" ]; then
    echo "ERROR: no manifest row for array index ${TASK} in ${MANIFEST}" >&2
    exit 1
fi
IFS=, read -r DOMAIN DATA_DIR EXPERIMENT CELL ARM RESIZE <<< "$LINE"
DATA_DIR="${VIP_PX_DATA_ROOT:+${VIP_PX_DATA_ROOT}/}${DATA_DIR}"
SOURCE_EXP="${SOURCE_ROOT}/${DOMAIN}/${EXPERIMENT}"
OUT_ROOT="${OUT_PREFIX}_${DOMAIN}_${ARM}"

echo "SLURM_JOBID=${SLURM_JOB_ID:-?} node=${SLURM_JOB_NODELIST:-?} commit=$(cat PINNED_COMMIT 2>/dev/null || echo unpinned) restarts=${SLURM_RESTART_COUNT:-0}"
echo "task=${TASK}: domain=${DOMAIN} arm=${ARM} cell=${CELL} resize=${RESIZE} experiment=${EXPERIMENT}"
echo "source=${SOURCE_EXP} out_root=${OUT_ROOT} device=${DEVICE} extra_args=${VIP_PX_ARGS:-}"

if [ ! -d "$SOURCE_EXP/testing/$CELL" ]; then
    echo "ERROR: no source cell ${SOURCE_EXP}/testing/${CELL}" >&2
    exit 1
fi
if [ ! -d "$DATA_DIR/gt_trajectories" ]; then
    echo "ERROR: no gt_trajectories/ under ${DATA_DIR}" >&2
    exit 1
fi

module load anaconda
source activate "${VIP_ENV:-vip_venv11}"

GPU_LOG="logs/${SLURM_JOB_NAME:-vip-pxc}-gpu-${SLURM_JOB_ID:-0}.csv"
CARD="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
echo "$CARD"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 15 > "$GPU_LOG" &
GPU_LOG_PID=$!
trap 'kill "$GPU_LOG_PID" 2>/dev/null || true' EXIT

STARTED="$(date +%s)"
RUN_RC=0
python -m benchmark.backfill_baseline \
    --experiment-dir "$SOURCE_EXP" \
    --data-dir "$DATA_DIR" \
    --baselines "$ARM" \
    --cells "$CELL" \
    --resize "$RESIZE" \
    --out-root "$OUT_ROOT" \
    --device "$DEVICE" \
    --workers 1 ${VIP_PX_ARGS:-} || RUN_RC=$?
WALL="$(( $(date +%s) - STARTED ))"

find "${OUT_ROOT}/${DOMAIN}/${EXPERIMENT}/testing/${CELL}" -maxdepth 1 -type d -name temp_rosame_workspace -exec rm -rf {} + 2>/dev/null || true

PEAK="$(awk -F', ' '{gsub(/ MiB/,"",$2); if ($2+0>m) m=$2+0} END{print m+0}' "$GPU_LOG")"
echo "peak_gpu_memory_used=${PEAK} MiB wall_seconds=${WALL}"
# A resumed task that found its row already written trained nothing: keep the first record.
if [ "$RUN_RC" = "0" ] && [ "$WALL" -gt 300 ]; then
    mkdir -p "${OUT_ROOT}/hardware"
    printf '{"domain": "%s", "arm": "%s", "cell": "%s", "node": "%s", "card": "%s", "peak_gpu_memory_mib": %s, "task_wall_seconds": %s, "job": "%s", "restarts": %s}\n' \
        "$DOMAIN" "$ARM" "$CELL" "${SLURM_JOB_NODELIST:-?}" "$CARD" "$PEAK" "$WALL" "${SLURM_JOB_ID:-?}" "${SLURM_RESTART_COUNT:-0}" \
        > "${OUT_ROOT}/hardware/${CELL}.json"
fi
echo "task: domain=$DOMAIN arm=$ARM cell=$CELL rc=$RUN_RC"
exit "$RUN_RC"
