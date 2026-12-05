#!/bin/bash
### Qwen4-35B-A3B behind vLLM's OpenAI-compatible server, on one GPU node, in
### its own conda env (vLLM 0.34.0; the shared vip_vllm env holds 0.33.0).
### Flags follow the model's vLLM recipe (recipes.vllm.ai/Qwen/Qwen4-35B-A3B)
### except the KV-cache dtype: the recipe's nvfp4 needs a Blackwell card.
###
### Submit from the checkout root, picking the GPU on the command line:
###   sbatch --constraint rtx_6000 scripts/cluster_image/serve_qwen4.sbatch
### Environment knobs (all optional):
###   VIP_VLM_ENV      conda env with vllm            (default vip_vllm_qwen4)
###   VIP_VLLM_VERSION vllm version installed into a new env (default 0.34.0)
###   VIP_VLM_MODEL    Hugging Face model id          (default Qwen/Qwen4-35B-A3B-FP8)
###   VIP_VLM_NAME     --served-model-name            (default qwen4-35b-a3b)
###   VIP_VLM_PORT     port on the node               (default 8014)
###   VIP_VLM_MAXLEN   context length in tokens       (default 16384)
###   VIP_VLM_MAXSEQS  concurrent sequences           (default 32)
###   VIP_VLM_GPUUTIL  --gpu-memory-utilization       (default 0.95)
###   VIP_VLM_KV       --kv-cache-dtype               (default fp8)
###   VIP_VLM_SPEC     --speculative-config JSON, "" to switch MTP drafting off
###   VIP_VLM_RUST     VLLM_USE_RUST_FRONTEND         (default 0; the recipe's 1 gives up when
###                    the engine takes over 10 minutes to load)
###   VIP_VLM_EXTRA    extra `vllm serve` arguments
###   VIP_VLM_LOCAL_FILL=1  copy the cached files and download the rest to the node's local disk
###   VIP_PREPARE_ONLY=1  build the env and download the weights, then exit
### The node and port land in logs/vlm_endpoint-<jobid>.txt.
#SBATCH --partition main
#SBATCH --job-name vip-qwen4
#SBATCH --output logs/%x-%j.out
#SBATCH --time 2-00:00:00
#SBATCH --gpus=1
#SBATCH --mem 60G
#SBATCH --cpus-per-task 6
#SBATCH --tmp=70G

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"   # submit from the checkout root
mkdir -p logs

export PIP_CONFIG_FILE=/dev/null
module load anaconda
ENV="${VIP_VLM_ENV:-vip_vllm_qwen4}"
if ! conda env list | awk '{print $1}' | grep -qx "${ENV}"; then
  echo "creating ${ENV} (first run)"
  conda create -y -n "${ENV}" python=3.12
fi
source activate "${ENV}"
if ! python -c "import vllm" 2>/dev/null; then
  echo "installing vllm into ${ENV}"
  pip install --upgrade pip
  pip install "vllm==${VIP_VLLM_VERSION:-0.34.0}"
fi
python -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__)"

MODEL="${VIP_VLM_MODEL:-Qwen/Qwen4-35B-A3B-FP8}"
NAME="${VIP_VLM_NAME:-qwen4-35b-a3b-think qwen4-35b-a3b}"
PORT="${VIP_VLM_PORT:-8014}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

if [ -n "${VIP_PREPARE_ONLY:-}" ]; then
  hf download "${MODEL}"
  du -shL "${HF_HOME}/hub/models--${MODEL//\//--}"
  exit 0
fi

# VIP_VLM_LOCAL_FILL=1: serve from a directory on the node's local disk that
# copies the files already in the home HF cache and downloads the missing ones
# (the home quota does not hold the whole 60 GB repo).
SERVE_FROM="${MODEL}"
if [ -n "${VIP_VLM_LOCAL_FILL:-}" ]; then
  LOCAL_ROOT="/scratch/${SLURM_JOB_USER}/${SLURM_JOB_ID}"
  [ -d "${LOCAL_ROOT}" ] || LOCAL_ROOT="${TMPDIR:-/tmp}/vip-qwen4-${SLURM_JOB_ID}"
  SERVE_FROM="${LOCAL_ROOT}/model"
  mkdir -p "${SERVE_FROM}"
  df -h "${LOCAL_ROOT}" | tail -1
  HF_HUB_DISABLE_XET=1 python - "${MODEL}" "${SERVE_FROM}" <<'PY'
import os, shutil, sys, time
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

repo, target = sys.argv[1], Path(sys.argv[2])
cache = Path(os.environ["HF_HOME"]) / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots"
cached = {p.relative_to(s).as_posix(): p for s in cache.iterdir() for p in s.rglob("*") if p.exists() and not p.is_dir()}
started = time.time()
for name in HfApi().list_repo_files(repo):
    if name in cached:
        copy = target / name
        copy.parent.mkdir(parents=True, exist_ok=True)
        if not copy.exists():
            shutil.copyfile(cached[name].resolve(), copy)
    else:
        hf_hub_download(repo, name, local_dir=target)
        print(f"downloaded {name} ({time.time() - started:.0f}s)", flush=True)
PY
  du -shL "${SERVE_FROM}"
fi

echo "node=$(hostname) job=${SLURM_JOB_ID} model=${MODEL} served_as=${NAME} port=${PORT}"
nvidia-smi -L
nvidia-smi --query-gpu=driver_version,memory.total --format=csv,noheader
echo "$(hostname):${PORT}" > "logs/vlm_endpoint-${SLURM_JOB_ID}.txt"

# GPU memory once a minute, for the report.
( while sleep 60; do
    echo "$(date '+%F %T') $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
  done > "logs/vip-qwen4-gpu-${SLURM_JOB_ID}.txt" ) &

export VLLM_USE_RUST_FRONTEND="${VIP_VLM_RUST:-0}"
DEFAULT_SPEC='{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
SPEC="${VIP_VLM_SPEC-${DEFAULT_SPEC}}"
SPEC_ARGS=()
[ -n "${SPEC}" ] && SPEC_ARGS=(--speculative-config "${SPEC}")

exec vllm serve "${SERVE_FROM}" \
  --served-model-name ${NAME} \
  --host 0.0.0.0 --port "${PORT}" \
  --trust-remote-code \
  --enable-prefix-caching \
  --tensor-parallel-size 1 \
  --max-model-len "${VIP_VLM_MAXLEN:-16384}" \
  --gpu-memory-utilization "${VIP_VLM_GPUUTIL:-0.95}" \
  --disable-flashinfer-autotune \
  --kv-cache-dtype "${VIP_VLM_KV:-fp8}" \
  --attention-config.indexer_kv_dtype fp8 \
  --reasoning-parser qwen4 \
  --limit-mm-per-prompt '{"image": 4}' \
  --max-num-seqs "${VIP_VLM_MAXSEQS:-32}" \
  "${SPEC_ARGS[@]}" \
  ${VIP_VLM_EXTRA:-}
