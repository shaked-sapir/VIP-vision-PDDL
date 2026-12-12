#!/bin/bash
### Score the rows a --defer-evaluation pixel run left unscored
### (benchmark/backfill_baseline.py --evaluate-pending), on a CPU node. One task
### = the same array index as the GPU task whose rows it scores: a row of a
### per-run manifest (pixel_cell.sbatch) or a pack of a pack manifest
### (pixel_pack.sbatch); the manifest's first column name tells which.
###
### Submit from the project root after the GPU array, with the same out prefix
### and the same runner arguments:
###   VIP_PX_OUT_PREFIX=<prefix> VIP_PX_ARGS="<the GPU tasks' args>" \
###   sbatch --array=<same indices> --dependency=aftercorr:<gpu array job> \
###     scripts/cluster_image/pixel_eval.sbatch <manifest>
###   VIP_PX_SOURCE_ROOT  frozen source tree (default benchmark/running_results_image_src)
###   VIP_PX_DATA_ROOT    prefix of the manifest's data_dir (default: none)
###   VIP_ENV             conda env (default vip_venv11)
#SBATCH --partition main
#SBATCH --job-name vip-pxe
#SBATCH --output logs/%x-%A_%a.out
#SBATCH --time 12:00:00
#SBATCH --gpus=0
#SBATCH --cpus-per-task 4
#SBATCH --mem 8G

set -uo pipefail

cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs

MANIFEST="${1:?usage: pixel_eval.sbatch <pixel cell or pack manifest csv>}"
OUT_PREFIX="${VIP_PX_OUT_PREFIX:?set VIP_PX_OUT_PREFIX}"
SOURCE_ROOT="${VIP_PX_SOURCE_ROOT:-benchmark/running_results_image_src}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"

if [ "$(head -1 "$MANIFEST" | cut -d, -f1)" = "pack" ]; then
    ROWS="$(tail -n +2 "$MANIFEST" | tr -d '\r' | awk -F, -v pack="$TASK" '$1 == pack' | cut -d, -f3-8)"
else
    ROWS="$(sed -n "$((TASK + 2))p" "$MANIFEST" | tr -d '\r')"
fi
if [ -z "$ROWS" ]; then
    echo "ERROR: no manifest row for array index ${TASK} in ${MANIFEST}" >&2
    exit 1
fi

echo "SLURM_JOBID=${SLURM_JOB_ID:-?} node=${SLURM_JOB_NODELIST:-?} commit=$(cat PINNED_COMMIT 2>/dev/null || echo unpinned)"
module load anaconda
source activate "${VIP_ENV:-vip_venv11}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

FAILED=0
while IFS=, read -r DOMAIN DATA_DIR EXPERIMENT CELL ARM RESIZE; do
    DATA_DIR="${VIP_PX_DATA_ROOT:+${VIP_PX_DATA_ROOT}/}${DATA_DIR}"
    echo "score: domain=${DOMAIN} arm=${ARM} cell=${CELL}"
    python -m benchmark.backfill_baseline \
        --experiment-dir "${SOURCE_ROOT}/${DOMAIN}/${EXPERIMENT}" \
        --data-dir "$DATA_DIR" \
        --baselines "$ARM" \
        --cells "$CELL" \
        --resize "$RESIZE" \
        --out-root "${OUT_PREFIX}_${DOMAIN}_${ARM}" \
        --workers 1 ${VIP_PX_ARGS:-} --evaluate-pending || FAILED=$((FAILED + 1))
done <<< "$ROWS"
echo "eval: task=${TASK} failed=${FAILED}"
[ "$FAILED" = "0" ]
