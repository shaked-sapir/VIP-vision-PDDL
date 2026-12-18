#!/bin/bash
### One task = one row (domain, noise, seed, fold) of a simulated manifest
### (scripts/cluster_image/make_simulated_manifest.py): that fold's whole
### training-size sweep and every arm of the row's run config, through
### benchmark/benchmark_runner.py --only-noise --only-seed --only-fold.
###
### Submit from the project root, one array per manifest block (the generator
### prints the ranges):
###   sbatch --array=0-14 scripts/cluster_image/simulated_fold.sbatch scripts/cluster_image/sim_small10_manifest.csv
###
### Writes benchmark/running_results/<domain>/<experiment>/. Two tasks never
### share a cell folder as long as one manifest row is submitted once.
###   VIP_ENV   conda env (default vip_venv11)
#SBATCH --partition main
#SBATCH --job-name vip-sim
#SBATCH --output logs/%x-%A_%a.out
#SBATCH --time 0-08:00:00
#SBATCH --cpus-per-task 6
#SBATCH --constraint cpu256
#SBATCH --gpus=0
#SBATCH --mem 24G

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs

MANIFEST="${1:?usage: simulated_fold.sbatch <simulated manifest csv>}"

TASK="${SLURM_ARRAY_TASK_ID:-0}"
LINE="$(sed -n "$((TASK + 2))p" "$MANIFEST" | tr -d '\r')"
if [ -z "$LINE" ]; then
    echo "ERROR: no manifest row for array index ${TASK} in ${MANIFEST}" >&2
    exit 1
fi
IFS=, read -r DOMAIN DATA_DIR EXPERIMENT FOLD CONFIG NOISE SEED <<< "$LINE"
LIVE_EXP="benchmark/running_results/${DOMAIN}/${EXPERIMENT}"

echo "SLURM_JOBID=${SLURM_JOB_ID:-?} node=${SLURM_JOB_NODELIST:-?} commit=$(cat PINNED_COMMIT 2>/dev/null || echo unpinned)"
echo "task=${TASK}: domain=${DOMAIN} noise=${NOISE} seed=${SEED} fold=${FOLD} experiment=${EXPERIMENT} config=${CONFIG}"
echo "cpu_model=$(awk -F': ' '/^model name/{print $2; exit}' /proc/cpuinfo)"

if [ ! -f "$CONFIG" ]; then
    echo "ERROR: run config ${CONFIG} not found" >&2
    exit 1
fi
if [ ! -d "$DATA_DIR/training/trajectories" ] || [ ! -d "$DATA_DIR/gt_trajectories" ]; then
    echo "ERROR: ${DATA_DIR} lacks training/trajectories/ or gt_trajectories/" >&2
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
    --only-noise "$NOISE" \
    --only-seed "$SEED" \
    --only-fold "$FOLD" || RUN_RC=$?

# The ROSAME arms leave a copy of the fold's trajectories in each finished cell.
for INSTANCE in "${LIVE_EXP}/testing/fold${FOLD}"_numtrajs*_gtrate*; do
    [ -f "$INSTANCE/fold_result.json" ] || continue
    rm -rf "$INSTANCE/temp_rosame_workspace"
done

FINISHED="$( (compgen -G "${LIVE_EXP}/testing/fold${FOLD}_numtrajs*_gtrate*/fold_result.json" || true) | wc -l | tr -d ' ')"
echo "task: domain=$DOMAIN noise=$NOISE seed=$SEED fold=$FOLD finished_cells=$FINISHED rc=$RUN_RC"
exit "$RUN_RC"
