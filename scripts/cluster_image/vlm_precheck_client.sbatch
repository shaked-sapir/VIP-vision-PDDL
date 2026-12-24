#!/bin/bash
### Pre-check phases from a CPU node against a model server that is already running.
###   VIP_SERVER_JOB=<serving job id> VIP_PHASES="label:vendor:workers:problems:domains" \
###     sbatch scripts/cluster_image/vlm_precheck_client.sbatch
### The node and port come from logs/vlm_endpoint-<serving job id>.txt; full
### replies are kept in logs/raw-<this job>-<label>-<domain>.jsonl.
#SBATCH --partition main
#SBATCH --job-name vip-precheck-client
#SBATCH --output logs/%x-%j.out
#SBATCH --time 0-06:00:00
#SBATCH --cpus-per-task 6
#SBATCH --mem 16G
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
ENDPOINT=$(cat "logs/vlm_endpoint-${VIP_SERVER_JOB:?set VIP_SERVER_JOB}.txt")
export VIP_VLM_HOST="${ENDPOINT%%:*}" VIP_RAW_TAIL_CHARS=100000
curl -sf -m 20 "http://${ENDPOINT}/v1/models" > /dev/null || { echo "server ${ENDPOINT} does not answer"; exit 1; }
bash scripts/cluster_image/gemma4_precheck_phases.sh "${ENDPOINT##*:}"
