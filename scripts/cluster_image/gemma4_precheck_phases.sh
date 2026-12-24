#!/bin/bash
### Pre-check phases against a Gemma 4 server, run inside the serving job
### (serve_gemma4.sbatch, VIP_VLM_WORK=scripts/cluster_image/gemma4_precheck_phases.sh).
### Argument: the server's port. VIP_PHASES lists the phases, separated by ";":
###   label:vendor:calls in flight per domain:problems:domains (space-separated)
### The domains of a phase run together; the phases run one after the other.
### Every chat response is summarised in logs/raw-<job>-<label>-<domain>.jsonl.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
module load anaconda
source activate "${VIP_ENV:-vip_venv11}"
export VIP_LLM_BASE_URL="http://${VIP_VLM_HOST:-localhost}:${1:?port}/v1"
JOB="${SLURM_JOB_ID}"

run_one() {  # label vendor workers problems domain
  case "$5" in
    depot|gripper) FRAMES="src/domains/$5/problems" ;;
    *) FRAMES="benchmark/data/$5/precheck_frames__seed7/training/image_trajectories" ;;
  esac
  echo "=== $(date '+%F %T') domain=$5 vendor=$2 workers=$3 label=$1"
  VIP_RAW_LOG="logs/raw-${JOB}-$1-$5.jsonl" python -m scripts.cluster_image.vlm_precheck_raw \
    --domain "$5" --vendor "$2" --frames-root "${FRAMES}" --problems "$4" \
    --inference-workers "$3" --label "$1"
  echo "=== $(date '+%F %T') done domain=$5 label=$1 exit=$?"
}

IFS=';' read -ra PHASES <<< "${VIP_PHASES:?set VIP_PHASES}"
for PHASE in "${PHASES[@]}"; do
  IFS=: read -r LABEL VENDOR WORKERS PROBLEMS DOMAINS <<< "${PHASE}"
  echo "##### phase ${LABEL} start $(date '+%F %T')"
  for DOMAIN in ${DOMAINS}; do
    run_one "${LABEL}" "${VENDOR}" "${WORKERS}" "${PROBLEMS}" "${DOMAIN}" > "logs/phase-${JOB}-${LABEL}-${DOMAIN}.out" 2>&1 &
  done
  wait
  echo "##### phase ${LABEL} end $(date '+%F %T')"
done
echo "##### all phases done $(date '+%F %T')"
