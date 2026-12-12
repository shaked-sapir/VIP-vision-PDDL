#!/bin/bash
### The ICAPS-26 pixel arms' corpus image statistic, computed once per corpus on
### a CPU node (benchmark/rosame26_norm_cache.py) and cached under
### $VIP_NORM_CACHE, so no GPU job decodes a whole corpus. Submit from the
### project root:
###   VIP_NORM_DOMAIN=gripper VIP_NORM_DATA_DIR=<corpus> sbatch scripts/cluster_image/norm_cache.sbatch
###   VIP_NORM_RESIZE   backfill_baseline --resize value (default native)
###   VIP_NORM_CACHE    cache folder (default benchmark/norm_cache)
#SBATCH --partition main
#SBATCH --job-name vip-norm
#SBATCH --output logs/%x-%j.out
#SBATCH --time 0-06:00:00
#SBATCH --gpus=0
#SBATCH --cpus-per-task 2
#SBATCH --mem 8G

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
module load anaconda
source activate "${VIP_ENV:-vip_venv11}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

python -m benchmark.rosame26_norm_cache \
    --domain "${VIP_NORM_DOMAIN:?}" --data-dir "${VIP_NORM_DATA_DIR:?}" \
    --resize "${VIP_NORM_RESIZE:-native}" --cache-dir "${VIP_NORM_CACHE:-benchmark/norm_cache}"
