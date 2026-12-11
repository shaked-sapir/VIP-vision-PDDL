# Image experiments with Gemma 4-12B and Gemma 4-E4B

Started 2026-12-11. The pipeline that was run with Qwen3.8-27B
(`docs/image-experiments-small-qwen.md`, `docs/image-experiments-large-qwen.md`,
pre-check in `docs/image-experiments-week1-plan.md` section 5.3) is repeated
with two more VLMs, to see how a VLM's mask and flip profile affects the
learners. Setup: "Setup fixed on 2026-12-04" in
`docs/image-experiments-action-items.md`. This file is the step log and the
report.

- Models: `google/gemma-4-12B-it` and `google/gemma-4-E4B-it`.
- Vendor blocks: `vllm_gemma4_12b_think`, `vllm_gemma4_e4b_think` (served
  names `gemma-4-12b-think`, `gemma-4-e4b-think`).
- Corpora: `benchmark/data/<domain>/{small10,large2500}__vlm=gemma-4-{12b,e4b}__reason=on__fs=shared__setup=init_final`
- Experiments: `TO=600__image-small10__vlm=gemma-4-{12b,e4b}__reason=on__fs=shared__setup=init_final`,
  `large-corpora__image__vlm=gemma-4-{12b,e4b}__reason=on__fs=shared__setup=init_final`
- Cluster folders: `bgu:projects/VIP-gemma4` (pre-check and small corpora) and
  `bgu:projects/VIP-gemma4-large` (large corpora; its `config.yaml` names
  gripper's 5-ball example, as the Qwen large run did).
- The image arms (ROSAME-I 26) do not read the VLM's output and are not rerun.

## 1. What the model cards and the vLLM recipe say (read 2026-12-11)

Sources: huggingface.co/google/gemma-4-12B-it, huggingface.co/google/gemma-4-E4B-it,
docs.vllm.ai/projects/recipes/en/latest/Google/Gemma4.html, and the Hub's file
listing.

| | Gemma 4-12B ("12B Unified") | Gemma 4-E4B |
|---|---|---|
| Repo | `google/gemma-4-12B-it` | `google/gemma-4-E4B-it` |
| Parameters | 11.95 B, 48 layers, no separate vision or audio encoder (image patches are projected straight into the LLM) | 4.5 B effective, 8 B with embeddings, 42 layers; vision encoder about 150 M, audio encoder about 300 M |
| Weights on disk (Hub listing) | 23.9 GB, one BF16 safetensors file | 16.0 GB, one BF16 safetensors file |
| Licence, access | Apache 2.0, not gated | Apache 2.0, not gated |
| Context | 256 K tokens | 128 K tokens |
| Image input | variable aspect ratio and resolution; image token budget 70, 140, 280, 560 or 1,120 (the recipe: default 280, `max_soft_tokens`) | the same |
| Thinking | `enable_thinking` in the chat template (it puts `<|think|>` at the start of the system prompt); no effort or budget levels; the thinking text comes before the answer and vLLM returns it in the `reasoning` field | the same |
| Recommended sampling | temperature 1.0, top_p 0.95, top_k 64; nothing said for or against temperature 0 (the recipe's offline examples use 0.0) | the same |
| GPU memory (recipe) | one card of 40 GB or more at BF16 | one card of 24 GB or more at BF16 |
| vLLM | no minimum version stated; the recipe installs a nightly wheel. `--reasoning-parser gemma4` | the same |

Checked on the cluster: the existing env `vip_vllm` (vLLM 0.33.0, torch 2.14.0,
transformers 5.20.2) already holds `Gemma4UnifiedForConditionalGeneration`,
`Gemma4ForConditionalGeneration` and the `gemma4` reasoning parser, so no new
environment is built unless that version fails to serve the models.

Settings taken from this:

- **Thinking: on**, `chat_template_kwargs: {enable_thinking: true}` on every
  request. Gemma 4 has no effort setting (Qwen3.8 ran at `reasoning_effort:
  medium`), so "on" is the whole setting.
- **Temperature 0**, as for Qwen. The card recommends 1.0 / 0.95 / 64 and does
  not forbid 0.
- **Image token budget**: the server default (280) is the main setting. The
  pre-check is also run at 1,120 (vendor blocks `*_v1120`, a per-request
  `mm_processor_kwargs`); the bulk runs use the default unless the pre-check
  shows the larger budget is clearly better, and the choice is stated with the
  pre-check table.
- **Cards**: E4B on a 24 GB card (16 GB of weights), 12B on a 48 GB card
  (24 GB of weights do not fit a 24 GB card). Host memory 24 GB and the
  default CPUs per GPU, as IT asked.
- **Weights** are downloaded by each serving job to the node's local disk
  (`--tmp=40G`); nothing is added to the home directory.
- **Automatic shutdown**: `scripts/cluster_image/serve_gemma4.sbatch` ends the
  job when the server has had no request for 30 minutes (90 minutes before its
  first request), reading vLLM's own request counters.

## 2. Plan and ETA (written 2026-12-11 10:30, before any GPU work)

GPU state at 09:25: the other session's ROSAME-I jobs hold every GPU slot of
the account and more are queued behind the account's limit. My two serving
jobs are put first among the account's pending jobs with `scontrol top` (my
own jobs only), so each starts when one of the running jobs ends. At most two
slots are taken at a time. If neither has a slot after about three hours, the
coordinator is told; the other session's jobs are not touched.

| Step | Needs | Duration once it can start |
|---|---|---|
| Deploy, queue both servers | nothing | 30 min |
| Pre-check, 331 frames per model, default budget and 1,120 | the model's server | 1 to 2 h |
| Small corpora: stage from the Qwen ones, classify (473 frames), rates | the server | 1 h |
| Small corpora: freeze, four arms (25 CPU tasks per model), merge | CPU | 2 h |
| Large pilot, every domain: calls = distinct images, one fingerprint | the server | 1 h |
| Large classification: 17,342 distinct interior images per model | the server | measured on the pre-check first; the GPU-hours per model are reported before this step |
| Large: freeze (5 CPU jobs per model), arms (125 CPU tasks per model, one array per domain) | CPU | 8 to 12 h |
| Pull, report tables, dashboard | arms | 3 h |

Order on the GPUs: pre-check, then the small corpora, then the large pilot and
the large classification on the same server while it is up (the weights load
once). The CPU work of one model starts as soon as its classification ends
and runs beside the other model's.

ETA: about two days after the servers get their cards, if the large
classification is within a day per model.

## 3. Step log
