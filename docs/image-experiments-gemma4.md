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

## 2. Plan and ETA (written 2026-12-11 about 09:30, before any GPU work)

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

### 2026-12-11: servers and pre-check

- 09:33: serving jobs submitted from `projects/VIP-gemma4` (commit
  `e430119fc`): 25423659 (`vip-gemma4-12b`, constraint `rtx_6000|l40s`) and
  25423684 (`vip-gemma4-e4b`, `rtx_3090|rtx_4090`), 1 GPU, 24 GB host memory,
  default CPUs (6), 40 GB node-local disk, 12 h limit. Both moved to the top
  of the account's pending jobs with `scontrol top`.
- **Failure:** the first E4B submission was rejected ("Invalid feature
  specification": `titan_rtx` is not a node feature on this cluster), and the
  three pre-check jobs that named it as a dependency were rejected with it.
  Resubmitted without that feature.
- 11:59: both servers started (queued 2 h 26 min): 12B on `ise-cpu256-12`
  (RTX 6000 Ada, 49,140 MiB), E4B on `ise-3090-01` (RTX 3090, 24,576 MiB).
  Download to `/scratch`: 400 s (12B, 23 GB) and 404 s (E4B, 15 GB). Ready
  761 s and 764 s after the download began (12:12). vLLM 0.33.0 from the
  existing `vip_vllm` env serves both; no new environment.
- Host memory: the job's cgroup peaked at 24,540 MiB (12B) and 24,494 MiB
  (E4B) while loading, of the 24,576 MiB limit, and neither job was killed;
  the server processes hold about 6 GB afterwards (the rest of the cgroup is
  file cache).
- GPU memory while serving: 45,330 MiB (12B, `--gpu-memory-utilization 0.92`
  of a 48 GB card) and 22,600 to 22,700 MiB (E4B, of a 24 GB card).
- **Problem: CPU client tasks wait in the queue.** The cluster had about
  5,000 pending jobs; the 12B pre-check array (25423664) got its five tasks
  between 11:59 and 12:27, the E4B array (25423685) one task of five by
  12:43, with a scheduler estimate of 20:15 for the rest, while both servers
  held a GPU. From 12:44 the remaining client work runs inside the serving
  jobs' own allocations (`srun --jobid=<server> --overlap`, scripts
  `logs/precheck_in_server.sh` and `logs/small_in_server.sh` in the cluster
  folder): it needs no CPU-queue slot and nothing from the laptop. My pending
  CPU pre-check jobs were cancelled (25423685 tasks 1 to 4, 25423686,
  25423687, 25423665, 25423667).
- **Failure (mine):** the first launch of those steps put a `cd ... &&` chain
  in the background, so the 12B step was started from the wrong folder and
  did not run; relaunched two minutes later.
- Chain per server, all on the cluster: pre-check at the default image budget
  (five domains together, one call each) -> the same at 1,120 tokens -> E4B
  only: timing run, one domain at a time, 8 calls in flight -> small corpora
  staged and classified. E4B's blocksworld task started 17 minutes before its
  other four domains, so its first problems ran with the card to itself.

### 2026-12-11 afternoon to 2026-12-12 noon: what the first servers finished

The laptop lost the cluster from the afternoon of 2026-12-11 until the
morning of 2026-12-12 (the waiter never returned); the chains ran on the
cluster by themselves. Established on 2026-12-12 12:00 from `sacct` and the
logs:

| Chain step | E4B (server 25423684) | 12B (server 25423659) |
|---|---|---|
| Pre-check, default budget, 1 call per domain | done, 12:26 to 14:11 (blocksworld from 12:26, the others from 12:44) | done, 11:59 to 21:23 (9 h 23 min; hanoi was the last) |
| Pre-check at 1,120 tokens | **failed in 7 s**, every request refused | **failed in 9 s**, every request refused |
| Timing run, 8 calls in flight, one domain at a time | done, 14:11 to 14:49 | not planned in the chain |
| Small corpora: stage and classify | done, 14:49 to 15:09, 50 of 50 problems, interior rates computed | **cut off by the 12 h limit at 23:59**: blocksworld 10 of 10, gripper 5, npuzzle 1, depot 1, hanoi 0 |
| Server end | shut itself down at 15:39 after 30 idle minutes (1,135 requests) | TIMEOUT at 23:59 with 18 requests in flight |

Failures:

1. **The 1,120-token pre-check did not run for either model.** vLLM refuses
   a per-request `mm_processor_kwargs` unless the server is started with
   `--trust-request-mm-kwargs` ("Per-request mm_processor_kwargs are disabled
   by default"). I had not tested the block against a server. The `*_v1120`
   output folders hold only error rows.
2. **Gemma 4-12B at temperature 0 does not finish its thinking in many
   calls.** The response ends on the context limit (16,384 tokens), not on a
   stop: 16 of 78 calls in blocksworld, 25 of 47 in depot, 10 of 68 in
   gripper, 65 of 89 in hanoi, 68 of 75 in npuzzle. vLLM then returns
   `content: null` with the text in `reasoning`. The pre-check launcher (the
   Qwen4 one, reused) reads the answer from the `reasoning` field in that
   case, so those frames were scored from whatever scored lines the
   unfinished thinking held. E4B: 0 such calls in 331 + 331.
3. **12B small corpora: 7 problems failed** before the time limit, on
   `AttributeError: 'NoneType' object has no attribute 'strip'` (the same
   empty answer, which the pipeline's backend could not read) and on
   `APITimeoutError` (a call that runs to the context limit takes 370 to 700
   s; the client gives up at 600 s). Fixed in the backend: an answer with no
   content is an empty string, which the classifier retries and then masks
   (`openai_image_llm_backend.py`, test `test_empty_answer.py`, commit
   `fb945c9b5`).
4. The 12B server ran out of its 12 h limit because its pre-check took
   9 h 23 min instead of the 4 h estimated from the first problems.
5. The laptop waiter died with the connection; nothing on the cluster
   depended on it.

## 4. Pre-check on the 331 frames (default image budget, temperature 0)

Protocol of week plan section 5.3: five problems per domain, held-out scored
example, frame 0 classified like every frame, five domain tasks sharing the
card with one call each. Flip is over unmasked atoms. Qwen3.8-27B column:
section 5.3 as quoted in `docs/qwen4-precheck.md`. Aggregates:
`docs/gemma4-data/precheck_agg.json`, `timing_agg.json`.

| Domain | Qwen3.8-27B mask / flip | Gemma 4-12B mask / flip | Gemma 4-E4B mask / flip |
|---|---|---|---|
| blocksworld | 0.0 / 0.3 | 2.60 / 1.50 | 9.83 / 6.13 |
| depot | 0.0 / 2.1 | 0.00 / 2.86 | 0.04 / 8.68 |
| gripper | 0.0 / 0.0 | 2.20 / 6.91 | 4.84 / 6.81 |
| hanoi | 0.6 / 4.3 | 8.77 / 5.01 | 7.89 / 11.51 |
| npuzzle | 0.0 / 0.0 | 17.13 / 1.48 | 12.61 / 1.34 |

The 12B column is not a clean reading of the model: 184 of its 357 calls
ended on the context limit (failure 2), most of them in hanoi and npuzzle.

Gripper, true `carry` facts read correctly of 46: Qwen3.8-27B 46, Gemma 4-12B
**0** (41 read false, 5 masked; 38 false `carry` facts read true), Gemma 4-E4B
**6** (36 read false, 4 masked; 16 false ones read true).

Worst predicate per domain (masked plus flipped atoms over the predicate's
atoms; false positives / false negatives / masked):

| Domain | Gemma 4-12B | Gemma 4-E4B |
|---|---|---|
| blocksworld | `clear` 6.85% (11 / 1 / 8 of 292) | `handempty` 20.55% (15 / 0 / 0 of 73) |
| depot | `clear` 7.23% (34 / 0 / 0 of 470) | `empty-crane` 19.15% (18 / 0 / 0 of 94) |
| gripper | `free` 37.69% (23 / 21 / 5 of 130) | `free` 32.31% (29 / 9 / 4 of 130) |
| hanoi | `clear-peg` 25.57% (33 / 2 / 21 of 219) | `on-peg` 40.33% (102 / 72 / 91 of 657) |
| npuzzle | `empty` 25.72% (12 / 0 / 157 of 657) | `at` 18.59% (55 / 42 / 880 of 5,256) |

Speed, tokens, memory. Order: blocksworld / depot / gripper / hanoi / npuzzle.

| Measure | Qwen3.8-27B | Gemma 4-12B | Gemma 4-E4B |
|---|---|---|---|
| Card | RTX 6000 Ada, 48 GB | RTX 6000 Ada, 48 GB | RTX 3090, 24 GB |
| Seconds per call, shared card, 1 call per domain | 28 / 73 / 42 / 80 / 131 (per frame) | 182 / 337 / 157 / 371 / 373 | 20 / 39 / 27 / 39 / 72 |
| Output tokens per call (thinking included) | 789 / 1,941 / 1,083 / 2,119 / 3,392 | 5,631 / 10,511 / 4,823 / 11,873 / 11,834 | 1,330 / 2,424 / 1,716 / 2,459 / 4,615 |
| Input tokens per call | 1,331 / 2,523 / 2,091 / 2,810 / 3,681 | 1,461 / 2,236 / 1,725 / 2,855 / 4,390 | the same as 12B |
| Calls for the 331 frames | 331 | 357 (retries) | 331 |
| Output tokens per second, one stream | not measured | 31 to 32 | 63 to 66 |
| Frames per hour, alone, 8 in flight | 749 / 255 / 546 / 273 / 201 | not measured | 1,125 / 449 / 835 / 610 / 297 |
| Highest card output rate seen (32 running) | 137 to 189 tokens/s at 8 in flight | 781 tokens/s | 1,577 tokens/s |
| GPU memory in use while serving | 28.8 GiB of weights | 45,330 MiB of 49,140 | 22,600 to 22,720 MiB of 24,576 |
| Host memory | 48 GB job, peak 36.7 GB | 24 GB job; cgroup peak 24,540 MiB, server processes about 6.5 GB | 24 GB job; cgroup peak 24,494 MiB, about 6.5 GB |

E4B's timing run (8 in flight, a second classification of the same frames)
gave mask / flip 14.55 / 5.03, 0.16 / 8.89, 9.62 / 7.29, 7.31 / 11.72,
11.70 / 1.14: the same profile, with blocksworld's and gripper's mask rate
moving by 5 points between two runs at temperature 0.

### Large-corpora classification cost, from these measurements

17,342 distinct interior images (865 / 342 / 1,856 / 81 / 14,198) times the
output tokens per call above, at the highest card rate seen:

| Model | Output tokens | Card rate | GPU-hours |
|---|---|---|---|
| Gemma 4-E4B | 71 M (npuzzle 66 M) | 1,500 tokens/s | about 13 (npuzzle 12) |
| Gemma 4-12B as measured at temperature 0 | 186 M (npuzzle 168 M) | 750 tokens/s | about 69, and half the answers would be unfinished |

The 12B figure is not a plan: the model is first tried with the card's own
sampling settings (below).

## 5. Second servers (2026-12-12)

- Submitted 12:20: 25489171 (E4B, 30 h limit) and 25489172 (12B, 12 h limit),
  both with `--trust-request-mm-kwargs`, idle shutdown after 60 minutes, top
  of the account's pending jobs. The client work is now part of the serving
  job itself (`VIP_VLM_WORK=scripts/cluster_image/gemma4_precheck_phases.sh`,
  phases in `VIP_PHASES`), so it starts when the server answers, with nothing
  submitted from the laptop. Every chat response is summarised (finish
  reason, tokens, tails of answer and thinking) by
  `scripts/cluster_image/vlm_precheck_raw.py`.
- E4B phases: pre-check at 1,120 tokens; at the card's sampling settings
  (temperature 1.0, top_p 0.95, top_k 64); both together. 8 calls in flight
  per domain, five domains together.
- 12B phases: one hanoi and one blocksworld problem at temperature 0 with the
  raw log (to see what the unfinished thinking is); the 331 frames at the
  card's sampling settings; the same at 1,120 tokens.
- E4B small corpora: freeze jobs 25489176 / 78 / 80 / 82 / 84 and arm arrays
  25489177 / 79 / 81 / 83 / 85 (one per domain, each after its freeze),
  configs `benchmark/run_config_small_image_gemma4_{e4b,12b}.yaml` (the Qwen
  config with the model's name), commit `1ce00bdd3`.

## 6. What the second servers found (read 2026-12-14 by the coordinator)

Session K stopped at its usage limit on 2026-12-12 before reading these; the
coordinator took the Gemma work over on 2026-12-14. Both servers ended
normally (12B 25489172: 13:11-18:33; E4B 25489171: 17:19-19:36).

**Why 12B's thinking does not finish at temperature 0.** Raw dump, one hanoi
and one blocksworld problem: blocksworld 15 of 15 calls finished, hanoi 7 of
34. Every cut call ends at the 16,384-token context (13,529 completion
tokens) with an empty answer after 34,000-47,000 characters of thinking. The
thinking has the answer and keeps verifying it ("Correct." after each fact,
"Let's re-verify on_disc", "Wait, the order in the example is ..."): a
self-checking loop that greedy decoding does not leave.

**Calls cut by the context, by setting (12B):**

| Domain | Card sampling, default image | Card sampling, 1,120 image tokens |
|---|---|---|
| blocksworld | 0 / 73 | 0 / 73 |
| depot | 0 / 47 | 0 / 47 |
| gripper | 0 / 65 | 0 / 65 |
| hanoi | 2 / 75 | 9 / 79 |
| npuzzle | 29 / 81 | 71 / 105 |

npuzzle's cut calls end at prompt + output = 16,384 (`--max-model-len`, the
`VIP_VLM_MAXLEN` default): its prompt is about 4,400 tokens and its finished
answers already use a median of 11,200 output tokens.

**Mask / flip (%) on the 331 pre-check frames, every setting run** (flip over
unmasked atoms; a cut call masks the whole frame):

| Domain | Qwen3.8-27B | 12B t=0 | 12B sampled | 12B sampled, 1,120 | E4B t=0 | E4B 1,120 | E4B sampled | E4B sampled, 1,120 |
|---|---|---|---|---|---|---|---|---|
| blocksworld | 0.0 / 0.3 | 2.60 / 1.50 | 0.00 / 0.00 | 0.00 / 0.19 | 9.83 / 6.13 | 21.68 / 6.63 | 12.61 / 7.03 | 17.67 / 5.51 |
| depot | 0.0 / 2.1 | 0.00 / 2.86 | 0.00 / 2.29 | 0.00 / 2.13 | 0.04 / 8.68 | 0.25 / 6.11 | 1.88 / 9.09 | 0.70 / 7.75 |
| gripper | 0.0 / 0.0 | 2.20 / 6.91 | 2.03 / 6.00 | 0.00 / 0.00 | 4.84 / 6.81 | 2.03 / 4.99 | 10.22 / 6.85 | 6.81 / 7.19 |
| hanoi | 0.6 / 4.3 | 8.77 / 5.01 | 0.20 / 1.44 | 2.09 / 0.40 | 7.89 / 11.51 | 9.13 / 8.51 | 5.77 / 12.15 | 5.81 / 9.87 |
| npuzzle | 0.0 / 0.0 | 17.13 / 1.48 | 12.87 / 0.31 | 24.56 / 0.00 | 12.61 / 1.34 | 20.35 / 1.51 | 23.80 / 1.86 | 27.25 / 2.44 |

12B with the card's sampling (temperature 1.0, top_p 0.95, top_k 64) and 1,120
image tokens is as clean as Qwen in four domains; its npuzzle mask rate is the
cut calls. E4B stays noisy at every setting.

**Confirmation run (submitted 2026-12-14):** 12B, card sampling, 1,120 image
tokens, `seed: 7` in the request (vendor block
`vllm_gemma4_12b_think_sampled_v1120_seed7`, added to the cluster's
`config.yaml`; backup `config.yaml.before_seed_block`), context 32,768
(`VIP_VLM_MAXLEN`), the 331 frames of all five domains: job 25558240, first in
the account's queue. If npuzzle's calls finish, this is 12B's setting for the
small and large corpora; E4B keeps temperature 0 and the default image size,
the setting its small corpora were classified with.

## 7. GLM-4.1V-9B-Thinking (2026-12-18)

- The user's first job (25557942, submitted 2026-12-14 from `VIP-gemma4`,
  constraint `rtx_4090|rtx_3090|rtx_6000`) landed on an RTX 3090: 19.3 GB of
  weights left 0.3 GB of KV cache, below the 0.62 GB one 16,384-token request
  needs, and vLLM refused to start. The job reads COMPLETED because the script
  exits 0. It also used the Gemma reasoning parser and named no client work, so
  no frame was classified. The Kimi-VL job (25557943) was cancelled before it ran.
- Resubmitted as server 25644193 on `rtx_6000|l40s`, 24 h, context 32,768,
  reasoning parser `glm45` (`serve_gemma4.sbatch` now reads `VIP_VLM_REASONING`),
  vendor block `vllm_glm41v_think` (temperature 0). Work inside the job
  (`vlm_precheck_then_small.sh`): the 331-frame pre-check (8 calls in flight per
  domain), then the five small corpora staged from the Qwen ones and classified
  with the per-image cache and the init+final endpoint frames unclassified, as
  Qwen's were. Then per domain a freeze job (`frz-glm-<d>`, afterany on the
  server) and the four VLM arms (`sym-glm-<d>`, 5 folds): blocksworld 25644194 /
  95, hanoi 96 / 97, npuzzle 98 / 99, depot 25644200 / 01, gripper 02 / 03.
  Run config `benchmark/run_config_small_image_glm41v.yaml`. Queued at nice 8,
  behind the 64x64 image runs.
- Note: the Gemma 4-E4B small corpora were classified without the cache and
  with the endpoint frames classified (no `image_inference` block in the
  folder's config). The arms are unaffected (fold preparation writes the GT
  endpoint states) and the rates count interior frames only.

**GLM failure and rerun (2026-12-22).** Server 25644193 ran on 2026-12-21
(07:37, 2 h 16 min) but classified nothing: the two GLM vendor blocks in the
cluster's `config.yaml` had no `api_key` field, which
`ImageLLMBackendFactory.create` requires even for a local vLLM server, so every
call raised `Missing configuration key for vendor 'vllm_glm41v_think'`. The
pre-check ended in 13 s and the small corpora in 45 s, all 50 problems failed,
`infer_image_subset` still exited 0, and all five freeze jobs (25644194-202,
even ids) failed on missing trajectories; the arm arrays never ran. Mine: the
block was not checked against the factory before submitting. Fixed: `api_key`
added to both GLM blocks from the Gemma block (backup
`config.yaml.before_glm_api_key`), the backend created on the login node for
both model types; `vlm_precheck_then_small.sh` now records a domain with
unclassified problems (commit `4302152c9`). Resubmitted: server 25783827, freeze
25783828 / 30 / 32 / 34 / 36 and arms 25783829 / 31 / 33 / 35 / 37 (blocksworld,
hanoi, npuzzle, depot, gripper).

## 8. GLM-4.1V and Gemma 4-12B on the small and large corpora (submitted 2026-12-22)

User's request: both models on the small and the large corpora, every domain,
after the 64x64 npuzzle runs. What existed: GLM had nothing classified;
Gemma 4-12B had a temperature-0 small corpus partly classified on 2026-12-11
(`small10__vlm=gemma-4-12b`: blocksworld 10/10, gripper 5, depot 1, npuzzle 1,
hanoi 0), at the setting whose thinking loops, so it is left as it is and not
reused. Gemma 4-12B runs at the card's sampling, 1,120 image tokens, seed 7,
context 32,768 (block `vllm_gemma4_12b_think_sampled_v1120_seed7`, tag
`gemma-4-12b-sampled`); GLM at temperature 0, context 32,768, parser `glm45`.
Commit `79426dfde`. All servers at nice 8, behind the 64x64 npuzzle packs.

| Chain | Folder | Server | Then |
|---|---|---|---|
| Gemma 4-12B confirmation pre-check | VIP-gemma4 | 25558240 (queued 2026-12-14) | |
| Gemma 4-12B small | VIP-gemma4 | 25783987 (after 25558240) | freeze 25783988/90/92/94/96, arms 25783989/91/93/95/97 |
| GLM small | VIP-gemma4 | 25783827 | freeze 25783828-36 (even), arms 25783829-37 (odd) |
| GLM large | VIP-large-vlm | 25783998 (after 25783827) | per domain: freeze, test-state copy, arms (sizes 10-500 at 8 GB, size 2,000 at 12 GB): 25783999-25784018 |
| Gemma 4-12B large | VIP-large-vlm | 25784019 (after 25783987) | same: 25784020-25784039 |

`VIP-large-vlm` is a fresh folder (commit `79426dfde`) with `VIP-gemma4`'s
config and gripper's `example_dir` set to `example_large_corpus`, as Qwen's
large run had. `vlm_large_corpora.sh` stages the five large corpora from
`../VIP-large-img` (Qwen's) and classifies each distinct interior image once
(warm pass, 8 in flight per domain), then writes every problem's inferred files
from the cache and the interior rates. Rough GPU time per model: small corpora
1-2 h; large corpora tens of hours (npuzzle's 14,198 distinct images dominate).
