#!/bin/bash
### One task = one row (domain, fold, training size) of a symbolic cell manifest
### (scripts/cluster_image/make_image_manifests.py --split-sizes): every arm of
### the row's run config on that one cell, through benchmark/benchmark_runner.py
### --only-fold --only-num-trajectories.
###
### Submit from the project root, one array per domain, after the setup pass
### (freeze_folds.sbatch) of that domain has ended and its test states have
### been copied into the live experiment (copy_frozen_test_states.sh):
###   sbatch --array=0-24 scripts/cluster_image/symbolic_cell.sbatch scripts/cluster_image/image_large_qwen_symbolic_cell_manifest.csv
###
### Writes benchmark/running_results/<domain>/<experiment>/. A task refuses to
### start when the live experiment lacks the fold's test states.
###   VIP_SYM_FROZEN_ROOT  the setup pass's tree (default benchmark/running_results_image_src)
###   VIP_ENV              conda env (default vip_venv11)
### Memory: measured cgroup peaks are 1.0 to 1.6 GB per task (gripper, sizes 10 to 2,000); submit size 2,000 with --mem 12G.
#SBATCH --partition main
#SBATCH --job-name vip-img-cell
#SBATCH --output logs/%x-%A_%a.out
#SBATCH --time 2-00:00:00
#SBATCH --cpus-per-task 6
#SBATCH --constraint cpu256
#SBATCH --gpus=0
#SBATCH --mem 8G

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs

MANIFEST="${1:?usage: symbolic_cell.sbatch <symbolic cell manifest csv>}"
FROZEN_ROOT="${VIP_SYM_FROZEN_ROOT:-benchmark/running_results_image_src}"

TASK="${SLURM_ARRAY_TASK_ID:-0}"
LINE="$(sed -n "$((TASK + 2))p" "$MANIFEST" | tr -d '\r')"
if [ -z "$LINE" ]; then
    echo "ERROR: no manifest row for array index ${TASK} in ${MANIFEST}" >&2
    exit 1
fi
IFS=, read -r DOMAIN DATA_DIR EXPERIMENT FOLD CONFIG SIZE <<< "$LINE"
LIVE_EXP="benchmark/running_results/${DOMAIN}/${EXPERIMENT}"
FROZEN_EXP="${FROZEN_ROOT}/${DOMAIN}/${EXPERIMENT}"
CELL="fold${FOLD}_numtrajs${SIZE}_gtrate0"

echo "SLURM_JOBID=${SLURM_JOB_ID:-?} node=${SLURM_JOB_NODELIST:-?} commit=$(cat PINNED_COMMIT 2>/dev/null || echo unpinned)"
echo "task=${TASK}: domain=${DOMAIN} fold=${FOLD} size=${SIZE} experiment=${EXPERIMENT} config=${CONFIG}"
echo "cpu_model=$(awk -F': ' '/^model name/{print $2; exit}' /proc/cpuinfo)"

if [ ! -f "${FROZEN_EXP}/testing/${CELL}/fold_info.json" ]; then
    echo "ERROR: ${FROZEN_EXP} holds no frozen cell ${CELL}; run freeze_folds.sbatch ${CONFIG} ${DOMAIN} first." >&2
    exit 1
fi
if ! compgen -G "${LIVE_EXP}/testing/fold${FOLD}_gtrate*_shared/predictive_power_test_states/*" > /dev/null; then
    echo "ERROR: ${LIVE_EXP} lacks fold ${FOLD}'s test states; run scripts/cluster_image/copy_frozen_test_states.sh first." >&2
    exit 1
fi

module load anaconda
source activate "${VIP_ENV:-vip_venv11}"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

RUN_RC=0
python -m benchmark.benchmark_runner \
    --config "$CONFIG" \
    --domains "$DOMAIN" \
    --only-fold "$FOLD" \
    --only-num-trajectories "$SIZE" || RUN_RC=$?

INSTANCE="${LIVE_EXP}/testing/${CELL}"
if [ -f "$INSTANCE/fold_result.json" ]; then
    rm -rf "$INSTANCE/temp_rosame_workspace"
fi
CGROUP_REL="$(awk -F: '{print $3}' /proc/self/cgroup | head -1)"
PEAK="$(cat "/sys/fs/cgroup${CGROUP_REL%/step_*}/memory.peak" 2>/dev/null || echo 0)"
echo "task: domain=$DOMAIN cell=$CELL finished=$([ -f "$INSTANCE/fold_result.json" ] && echo 1 || echo 0) cgroup_peak_mb=$(( PEAK / 1048576 )) rc=$RUN_RC"
exit "$RUN_RC"
