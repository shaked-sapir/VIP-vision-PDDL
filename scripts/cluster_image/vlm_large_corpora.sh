#!/bin/bash
### Work run inside a VLM serving job (serve_gemma4.sbatch, VIP_VLM_WORK=<this file>):
### the five large corpora staged from the Qwen ones, each distinct interior image
### classified once (warm_classification_cache.py), then every problem's inferred
### files written from the cache, then interior rates.
### Argument: the server's port. VIP_SMALL_VENDOR = config.yaml vendor block,
### VIP_SMALL_TAG = model tag (large2500__vlm=<tag>__...), VIP_LARGE_SOURCE = folder
### holding the Qwen large corpora (default ../VIP-large-img).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
PORT="${1:?port}"
module load anaconda
source activate "${VIP_ENV:-vip_venv11}"
export VIP_LLM_BASE_URL="http://localhost:${PORT}/v1"
VENDOR="${VIP_SMALL_VENDOR:?set VIP_SMALL_VENDOR}"
TAG="${VIP_SMALL_TAG:?set VIP_SMALL_TAG}"
SOURCE="${VIP_LARGE_SOURCE:-../VIP-large-img}"
SRC="large2500__vlm=qwen3.8-27b__reason=on__fs=shared__setup=init_final"
DST="large2500__vlm=${TAG}__reason=on__fs=shared__setup=init_final"
CACHE=(--classification-cache on --skip-gt-frames init_final --claim-timeout 3600)
echo "##### large corpora ${TAG} start $(date '+%F %T')"
for D in ${VIP_LARGE_DOMAINS:-blocksworld depot gripper hanoi npuzzle}; do
  (
    T="benchmark/data/${D}/${DST}"
    if [ ! -d "${T}" ]; then
      python -m benchmark.stage_image_corpus --source "${SOURCE}/benchmark/data/${D}/${SRC}" --target "${T}" || exit 1
    fi
    echo "=== $(date '+%F %T') warm ${D}"
    python -m benchmark.warm_classification_cache --domain "${D}" --data-dir "${T}" --vendor "${VENDOR}" --all \
      --workers "${VIP_WARM_WORKERS:-8}" "${CACHE[@]}"
    echo "=== $(date '+%F %T') per-problem pass ${D}"
    python -m benchmark.infer_image_subset --domain "${D}" --data-dir "${T}" --vendor "${VENDOR}" --all \
      --inference-workers 4 --problem-workers 4 "${CACHE[@]}"
    echo "=== $(date '+%F %T') classify ${D} exit=$?"
    DONE=$(find "${T}/training/image_trajectories" -name "*.masking_info" | wc -l)
    ALL=$(find "${T}/training/image_trajectories" -mindepth 1 -maxdepth 1 -type d | wc -l)
    if [ "${DONE}" -lt "${ALL}" ]; then
      echo "ERROR: ${D}: ${DONE} of ${ALL} problems classified" >&2
      echo "##### large corpora ${TAG} ${D} FAILED: ${DONE} of ${ALL}" >> "logs/vlm_work_status-${SLURM_JOB_ID}.txt"
    fi
    python -m benchmark.infer_image_subset --domain "${D}" --data-dir "${T}" --summary
    python -m benchmark.image_interior_rates --domain "${D}" --data-dir "${T}"
  ) > "logs/large-${TAG}-${D}.out" 2>&1 &
done
wait
echo "##### large corpora ${TAG} done $(date '+%F %T')"
