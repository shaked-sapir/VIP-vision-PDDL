#!/bin/bash
#SBATCH --partition main
#SBATCH --job-name vip-rate-probe
#SBATCH --output logs/%x-%j.out
#SBATCH --time 02:00:00
#SBATCH --gpus=1
#SBATCH --mem 24G
# Training rate of one pixel-arm cell with 1, 2, 4 ... copies sharing the card.
#
# Every copy trains a fixed number of epochs with a 1-second time-limit
# snapshot. The snapshot row is taken after the first epoch, so its time is the
# loading cost; the remaining epochs over the remaining time is the training
# rate. Rows are deferred, never scored.
#
#   VIP_PROBE_DOMAIN, VIP_PROBE_CELL, VIP_PROBE_DATA_DIR, VIP_PROBE_EXPERIMENT,
#   VIP_PROBE_ARM (rosame_i_26), VIP_PROBE_RESIZE (icaps26),
#   VIP_PROBE_EPOCHS (60), VIP_PROBE_LEVELS ("1 2 4"), VIP_PROBE_BATCH (128),
#   VIP_PROBE_NORM_CACHE, VIP_PROBE_MPS (0), VIP_PX_SOURCE_ROOT, VIP_PROBE_OUT
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
DOMAIN="${VIP_PROBE_DOMAIN:?}"; CELL="${VIP_PROBE_CELL:?}"; RESIZE="${VIP_PROBE_RESIZE:-icaps26}"
DATA_DIR="${VIP_PROBE_DATA_DIR:?}"; EXPERIMENT="${VIP_PROBE_EXPERIMENT:?}"
ARM="${VIP_PROBE_ARM:-rosame_i_26}"; EPOCHS="${VIP_PROBE_EPOCHS:-60}"; BATCH="${VIP_PROBE_BATCH:-128}"
SOURCE_EXP="${VIP_PX_SOURCE_ROOT:-benchmark/running_results_image_src}/${DOMAIN}/${EXPERIMENT}"
OUT="${VIP_PROBE_OUT:-benchmark/running_results_rate_probe}/${DOMAIN}_${ARM}_${CELL}_${SLURM_JOB_ID}"
NORM_ARGS=()
[ -n "${VIP_PROBE_NORM_CACHE:-}" ] && NORM_ARGS=(--norm-cache-dir "$VIP_PROBE_NORM_CACHE")
module load anaconda
source activate "${VIP_ENV:-vip_venv11}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "node=$(hostname) domain=${DOMAIN} cell=${CELL} arm=${ARM} resize=${RESIZE} epochs=${EPOCHS} batch=${BATCH} cpus=${SLURM_CPUS_PER_TASK:-?} commit=$(cat PINNED_COMMIT 2>/dev/null || echo unpinned)"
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
  STARTED="$(date +%s)"
  PIDS=()
  for I in $(seq 1 "$LEVEL"); do
    /usr/bin/time -f "max_rss_kb=%M" python -m benchmark.backfill_baseline \
      --experiment-dir "$SOURCE_EXP" --data-dir "$DATA_DIR" \
      --baselines "$ARM" --cells "$CELL" --resize "$RESIZE" --out-root "${OUT}/L${LEVEL}_p${I}" \
      --device cuda --workers 1 --epochs "$EPOCHS" --budget-mode fixed --learn-timeout 1000000 \
      --snapshot-seconds 1 --batch-size "$BATCH" "${NORM_ARGS[@]}" --defer-evaluation --row-tag probe \
      > "${OUT}/L${LEVEL}_p${I}.log" 2>&1 &
    PIDS+=($!)
  done
  FAILED=0
  for PID in "${PIDS[@]}"; do wait "$PID" || FAILED=$((FAILED + 1)); done
  WALL="$(( $(date +%s) - STARTED ))"
  kill "$SMI" 2>/dev/null
  python - "$OUT" "$LEVEL" "$FAILED" "$GPU_LOG" "$WALL" <<'PY'
import json, re, sys
from pathlib import Path
out, level, failed, gpu_log, wall = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]), sys.argv[5]
runs = []
for pending in sorted(out.glob(f"L{level}_p*/*/*/testing/*/pending_rows.json")):
    specs = [e.get("algorithm_specific") or {} for e in json.loads(pending.read_text())]
    for s in specs:
        s.setdefault("ran_epochs", len(s.get("loss_history", [])))
    timed = sorted((s for s in specs if s["ran_epochs"] and "training_seconds" in s), key=lambda s: s["ran_epochs"])
    if len(timed) < 2:
        continue
    snap, final = timed[0], timed[-1]
    epochs = final["ran_epochs"] - snap["ran_epochs"]
    seconds = final["training_seconds"] - snap["training_seconds"]
    runs.append((snap["training_seconds"], epochs / seconds if seconds > 0 else 0.0,
                 final.get("steps_per_epoch"), final.get("effective_batch_size")))
rss = [int(m) for log in sorted(out.glob(f"L{level}_p*.log")) for m in re.findall(r"max_rss_kb=(\d+)", log.read_text())]
samples = [line.split(", ") for line in gpu_log.read_text().splitlines() if line.strip()]
memory = max((int(s[0]) for s in samples), default=0)
busy = [int(s[1]) for s in samples if int(s[0]) > 1000]
util = sum(busy) / len(busy) if busy else 0
rates = [r[1] for r in runs]
print(f"LEVEL {level}: runs={len(runs)} failed={failed} wall_s={wall} "
      f"load_plus_first_epoch_s={[round(r[0]) for r in runs]} epochs_per_s_each={[round(r, 3) for r in rates]} "
      f"total_epochs_per_s={sum(rates):.3f} steps_per_epoch={runs[0][2] if runs else None} batch={runs[0][3] if runs else None} "
      f"peak_gpu_mib={memory} mean_util_pct={util:.0f} max_rss_gb_each={[round(k / 1048576, 1) for k in rss]}")
PY
done
