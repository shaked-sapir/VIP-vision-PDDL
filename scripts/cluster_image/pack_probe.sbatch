#!/bin/bash
### Throughput of 1, 2 and 4 concurrent pixel-arm runs on one GPU: for each
### level, that many copies of one arm train on one cell for
### $VIP_PROBE_SECONDS, each into its own out root, and the level's total
### epochs per second, peak GPU memory and mean utilisation are printed.
### Submit from the project root, picking the GPU type on the command line:
###   VIP_PROBE_DOMAIN=depot VIP_PROBE_CELL=fold1_numtrajs3_gtrate0 VIP_PROBE_RESIZE=420 \
###   VIP_PROBE_DATA_DIR=<corpus> VIP_PROBE_EXPERIMENT=<experiment> \
###   sbatch --constraint rtx_6000 scripts/cluster_image/pack_probe.sbatch
###   VIP_PROBE_LEVELS   concurrency levels (default "1 2 4")
###   VIP_PROBE_SECONDS  learn timeout of each run (default 180)
###   VIP_PROBE_ARM      registry key (default rosame_i_26)
###   VIP_PX_SOURCE_ROOT frozen source tree (default benchmark/running_results_image_src)
###   VIP_PROBE_OUT      scratch out prefix (default benchmark/running_results_pack_probe)
###   VIP_PROBE_MPS=1    run the levels under an NVIDIA MPS daemon started by this job
### Cluster limits for GPU jobs (IT, 2026-12-06): at most 24 GB host memory per GPU and the default 6 CPUs per GPU.
#SBATCH --partition main
#SBATCH --job-name vip-pack-probe
#SBATCH --output logs/%x-%j.out
#SBATCH --time 01:30:00
#SBATCH --gpus=1
#SBATCH --mem 24G

set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs

DOMAIN="${VIP_PROBE_DOMAIN:?}"; CELL="${VIP_PROBE_CELL:?}"; RESIZE="${VIP_PROBE_RESIZE:-native}"
DATA_DIR="${VIP_PROBE_DATA_DIR:?}"; EXPERIMENT="${VIP_PROBE_EXPERIMENT:?}"
ARM="${VIP_PROBE_ARM:-rosame_i_26}"; SECONDS_EACH="${VIP_PROBE_SECONDS:-180}"
SOURCE_EXP="${VIP_PX_SOURCE_ROOT:-benchmark/running_results_image_src}/${DOMAIN}/${EXPERIMENT}"
OUT="${VIP_PROBE_OUT:-benchmark/running_results_pack_probe}/${DOMAIN}_${SLURM_JOB_ID}"

module load anaconda
source activate "${VIP_ENV:-vip_venv11}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

echo "node=$(hostname) domain=${DOMAIN} cell=${CELL} arm=${ARM} resize=${RESIZE} seconds=${SECONDS_EACH} cpus=${SLURM_CPUS_PER_TASK:-?}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [ "${VIP_PROBE_MPS:-0}" = "1" ]; then
  export CUDA_MPS_PIPE_DIRECTORY="/tmp/mps_pipe_${SLURM_JOB_ID}" CUDA_MPS_LOG_DIRECTORY="/tmp/mps_log_${SLURM_JOB_ID}"
  mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
  nvidia-cuda-mps-control -d && echo "MPS daemon started" || echo "MPS daemon failed to start"
  trap 'echo quit | nvidia-cuda-mps-control 2>/dev/null || true' EXIT
fi

for LEVEL in ${VIP_PROBE_LEVELS:-1 2 4}; do
  GPU_LOG="${OUT}/gpu_L${LEVEL}.csv"; mkdir -p "${OUT}"
  nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits -l 5 > "$GPU_LOG" &
  SMI=$!
  PIDS=()
  for I in $(seq 1 "$LEVEL"); do
    python -m benchmark.backfill_baseline --experiment-dir "$SOURCE_EXP" --data-dir "$DATA_DIR" \
      --baselines "$ARM" --cells "$CELL" --resize "$RESIZE" --out-root "${OUT}/L${LEVEL}_p${I}" \
      --device cuda --workers 1 --epochs 5000 --budget-mode fixed --learn-timeout "$SECONDS_EACH" \
      --planning-timeout 5 --row-tag probe > "${OUT}/L${LEVEL}_p${I}.log" 2>&1 &
    PIDS+=($!)
  done
  FAILED=0
  for PID in "${PIDS[@]}"; do wait "$PID" || FAILED=$((FAILED + 1)); done
  kill "$SMI" 2>/dev/null
  python - "$OUT" "$LEVEL" "$FAILED" "$GPU_LOG" <<'PY'
import json, sys
from pathlib import Path
out, level, failed, gpu_log = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
rates = []
for result in sorted(out.glob(f"L{level}_p*/*/*/testing/*/fold_result.json")):
    for row in json.loads(result.read_text()):
        spec = row["algorithm_specific"]
        rates.append(len(spec["loss_history"]) / spec["training_seconds"])
samples = [line.split(", ") for line in gpu_log.read_text().splitlines() if line.strip()]
memory = max((int(s[0]) for s in samples), default=0)
busy = [int(s[1]) for s in samples if int(s[0]) > 1000]
util = sum(busy) / len(busy) if busy else 0
print(f"LEVEL {level}: runs_scored={len(rates)} failed={failed} "
      f"epochs_per_s_each={[round(r, 2) for r in rates]} total_epochs_per_s={sum(rates):.2f} "
      f"peak_gpu_mib={memory} mean_util_pct={util:.0f}")
PY
done
