#!/bin/bash
### Work run inside a VLM serving job (serve_gemma4.sbatch, VIP_VLM_WORK=<this file>):
### the pre-check phases (gemma4_precheck_phases.sh, VIP_PHASES; none when unset), then the five
### small corpora staged from the Qwen ones and classified.
### Argument: the server's port. VIP_SMALL_VENDOR = config.yaml vendor block,
### VIP_SMALL_TAG = model tag in the corpus name (small10__vlm=<tag>__...).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
PORT="${1:?port}"
if [ -n "${VIP_PHASES:-}" ]; then bash scripts/cluster_image/gemma4_precheck_phases.sh "${PORT}"; fi
module load anaconda
source activate "${VIP_ENV:-vip_venv11}"
export VIP_LLM_BASE_URL="http://localhost:${PORT}/v1"
VENDOR="${VIP_SMALL_VENDOR:?set VIP_SMALL_VENDOR}"
TAG="${VIP_SMALL_TAG:?set VIP_SMALL_TAG}"
SRC="small10__vlm=qwen3.8-27b__reason=on__fs=shared__setup=init_final"
DST="small10__vlm=${TAG}__reason=on__fs=shared__setup=init_final"
echo "##### small corpora ${TAG} start $(date '+%F %T')"
for D in blocksworld hanoi npuzzle depot gripper; do
  (
    T="benchmark/data/${D}/${DST}"
    if [ ! -d "${T}" ]; then
      python -m benchmark.stage_image_corpus --source "../VIP-small10/benchmark/data/${D}/${SRC}" --target "${T}" || exit 1
    fi
    echo "=== $(date '+%F %T') classify ${D}"
    python -m benchmark.infer_image_subset --domain "${D}" --data-dir "${T}" --vendor "${VENDOR}" --all \
      --inference-workers 12 --problem-workers 1 \
      --classification-cache on --skip-gt-frames init_final
    echo "=== $(date '+%F %T') classify ${D} exit=$?"
    DONE=$(find "${T}/training/image_trajectories" -name "*.masking_info" | wc -l)
    ALL=$(find "${T}/training/image_trajectories" -mindepth 1 -maxdepth 1 -type d | wc -l)
    if [ "${DONE}" -lt "${ALL}" ]; then
      echo "ERROR: ${D}: ${DONE} of ${ALL} problems classified" >&2
      echo "##### small corpora ${TAG} ${D} FAILED: ${DONE} of ${ALL}" >> "logs/vlm_work_status-${SLURM_JOB_ID}.txt"
    fi
    python -m benchmark.infer_image_subset --domain "${D}" --data-dir "${T}" --summary
    python -m benchmark.image_interior_rates --domain "${D}" --data-dir "${T}"
  ) > "logs/small-${TAG}-${D}.out" 2>&1 &
done
wait
echo "##### small corpora ${TAG} done $(date '+%F %T')"
