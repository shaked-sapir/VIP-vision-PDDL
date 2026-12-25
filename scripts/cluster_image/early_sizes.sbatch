#!/bin/bash
### Start a domain's small training sizes while its classification still runs.
### Waits for a marker line in a warm client's log, writes the inferred files of
### the listed problems from the cache, and freezes only the sizes given.
### The test-state copy and the arms (copy_frozen_test_states.sh,
### symbolic_cell.sbatch) are submitted with a dependency on this job. The full
### run of the domain later skips what is inferred, frozen and learned here.
###
### Required (environment):
###   VIP_EARLY_DOMAIN     config domain key
###   VIP_EARLY_DATA_DIR   the corpus
###   VIP_EARLY_CONFIG     the image run config of the full run
###   VIP_EARLY_SIZES      training sizes, space separated
###   VIP_EARLY_PROBLEMS   file with one problem folder name per line
###   VIP_EARLY_VENDOR     config.yaml vendor block of the classification
###   VIP_EARLY_ENDPOINT   file holding the server's host:port
###   VIP_EARLY_WAIT_JOB   id of the client job; VIP_EARLY_WAIT_LOG its log;
###   VIP_EARLY_WAIT_TEXT  the marker line's beginning
### Optional: VIP_EARLY_OUT (freeze tree, default benchmark/running_results_image_src),
###   VIP_EARLY_FREEZE_ARGS (default --test-states; an empty string skips the test states)
#SBATCH --partition main
#SBATCH --job-name vip-early-sizes
#SBATCH --output logs/%x-%j.out
#SBATCH --time 3-00:00:00
#SBATCH --cpus-per-task 2
#SBATCH --gpus=0
#SBATCH --mem 8G
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
module load anaconda
source activate "${VIP_ENV:-vip_venv11}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

marker() { grep -qF -- "${VIP_EARLY_WAIT_TEXT}" "${VIP_EARLY_WAIT_LOG}" 2>/dev/null; }
MISSED=0
until marker; do
  if [ -z "$(squeue -h -j "${VIP_EARLY_WAIT_JOB}" -o %T 2>/dev/null)" ]; then
    MISSED=$((MISSED + 1))
    if [ "${MISSED}" -ge 5 ]; then
      echo "ERROR: job ${VIP_EARLY_WAIT_JOB} is gone and its log has no '${VIP_EARLY_WAIT_TEXT}'" >&2
      exit 1
    fi
  else
    MISSED=0
  fi
  sleep 60
done
echo "=== $(date '+%F %T') marker seen"

VIP_LLM_BASE_URL="http://$(cat "${VIP_EARLY_ENDPOINT}")/v1"
export VIP_LLM_BASE_URL
python -m benchmark.infer_image_subset --domain "${VIP_EARLY_DOMAIN}" --data-dir "${VIP_EARLY_DATA_DIR}" \
  --vendor "${VIP_EARLY_VENDOR}" --problems-file "${VIP_EARLY_PROBLEMS}" --inference-workers 4 --problem-workers 2 \
  --classification-cache on --skip-gt-frames init_final --claim-timeout 7200
echo "=== $(date '+%F %T') inferred files written"

EARLY_CONFIG="logs/early_sizes-${SLURM_JOB_ID}.yaml"
python - "${VIP_EARLY_CONFIG}" "${EARLY_CONFIG}" "${VIP_EARLY_DOMAIN}" "${VIP_EARLY_DATA_DIR}" ${VIP_EARLY_SIZES} <<'PY'
import sys, yaml
source, target, domain, data_dir, *sizes = sys.argv[1:]
config = yaml.safe_load(open(source))
sizes = [int(size) for size in sizes]
missing = set(sizes) - set(config["shared"]["num_trajectories"])
if missing:
    raise SystemExit(f"sizes {sorted(missing)} are not in {source}")
config["shared"]["num_trajectories"] = sizes
config["domains"] = [{"domain_key": domain, "data_dir": data_dir}]
yaml.safe_dump(config, open(target, "w"), sort_keys=False)
PY
python -m benchmark.freeze_image_folds --config "${EARLY_CONFIG}" --domains "${VIP_EARLY_DOMAIN}" \
  --out-root "${VIP_EARLY_OUT:-benchmark/running_results_image_src}" ${VIP_EARLY_FREEZE_ARGS---test-states}
echo "=== $(date '+%F %T') frozen: sizes ${VIP_EARLY_SIZES}"
