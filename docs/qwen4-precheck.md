# Qwen4-35B-A3B against Qwen3.8-27B on the 331 pre-check frames

Run 2026-12-04 and 2026-12-05 on the BGU cluster. Same frames and protocol as
the Qwen3.8-27B reference (week plan section 5.3 and `docs/qwen-throughput.md`):
five problems per domain, 331 frames, held-out scored example (`__fs=shared`),
frame 0 classified like every frame, temperature 0, `--problems 5`.

## 1. Recommendation

**Keep Qwen3.8-27B.** Qwen4-35B-A3B with thinking on is served on the same
48 GB card and is 1.1 to 3.6 times faster in frames per hour, but it is less
accurate where it matters: on gripper it reads 27 to 30 of the 46 true `carry`
facts (Qwen3.8: 46) and flips 2.4 to 2.9 % of atoms (Qwen3.8: 0), on
blocksworld it flips 1.2 to 1.7 % (Qwen3.8: 0.0 to 0.3 %), and npuzzle is no
longer exact (0.1 %). It is better only on hanoi (0.1 to 0.5 % flips against
1.3 to 4.3 %) and equal on depot. Its highest effort and the card's
recommended sampling settings do not fix gripper (section 5). It also needs a
nightly vLLM build, a client-side workaround for answers that come back in the
reasoning field, and 60 GB of disk the home quota does not have. A reason to
revisit: a hanoi-only use, or a later vLLM release that changes the gripper
result.

## 2. Comparison table (thinking on)

Qwen4: effort `high` (the model's default). Cells are mask % / flip %, flip
over unmasked atoms. Qwen4 has three full runs: A = five domain tasks sharing
the card, one call each (the reference condition); B = the same, repeated;
C = one domain at a time, 8 calls in flight. Blocksworld in run A covers one
problem only (section 7, failure 7), so it is left out.

| Domain | Qwen3.8-27B, section 5.3 | Qwen3.8-27B, 2026-12-04 runs | Qwen4 run A | Qwen4 run B | Qwen4 run C |
|---|---|---|---|---|---|
| blocksworld | 0.0 / 0.3 | 0.0 / 0.0 to 0.19 | (15 frames: 0.0 / 0.0) | 0.14 / 1.70 | 0.09 / 1.18 |
| depot | 0.0 / 2.1 | 0.0 / 2.09 to 2.17 | 0.0 / 2.05 | 0.0 / 2.09 | 0.0 / 2.41 |
| gripper | 0.0 / 0.0 | 0.0 / 0.0 | 0.16 / 2.81 | 0.0 / 2.86 | 0.66 / 2.43 |
| hanoi | 0.6 / 4.3 | 0.0 to 1.79 / 1.33 to 2.48 | 0.88 / 0.46 | 0.59 / 0.10 | 0.20 / 0.13 |
| npuzzle | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.11 | 0.0 / 0.11 | 0.0 / 0.06 |

Gripper, true `carry` facts read correctly of 46: Qwen3.8-27B 46; Qwen4 27
(run A), 30 (run B), 28 (run C). In run B the 16 misses are all read false,
and 16 `carry` facts that are false are read true: the ball is put in the
other gripper.

Worst predicate per domain (masked plus flipped atoms over the predicate's
atoms). Qwen3.8 figures are from its 2026-12-04 run with one problem's frames
in flight (`throughput_w32`), Qwen4 from run B.

| Domain | Qwen3.8-27B | Qwen4-35B-A3B |
|---|---|---|
| blocksworld | `on` 0.34 % (4 of 1,168, all true read false) | `on` 3.08 % (14 false read true, 19 true read false, 3 masked) |
| depot | `clear` 6.38 % (30 false read true) | `clear` 6.38 % (30 false read true) |
| gripper | none (0 errors) | `free` 12.3 % (8 + 8 of 130); `carry` 4.1 % (16 + 16 of 780) |
| hanoi | `smaller-disc` 11.4 % (36 + 33 flipped, 6 masked, of 657) | `clear-disc` 1.83 % (4 of 219) |
| npuzzle | none (0 errors) | `at` 0.25 % (13 of 5,256) |

## 3. Speed, tokens, memory

Both models on one RTX 6000 Ada (49,140 MiB). "Shared card" is the reference
condition of section 5.3: the five domain tasks run together, one call each.
"Alone" means one domain at a time with the card to itself. Qwen3.8 figures at
8 in flight are from `docs/qwen-throughput.md`; it was never measured at 1 in
flight. Qwen4 at 1 in flight covers the first two problems of each domain
(18 to 33 frames). Order: blocksworld / depot / gripper / hanoi / npuzzle.

| Measure | Qwen3.8-27B | Qwen4-35B-A3B |
|---|---|---|
| Seconds per frame, shared card, 1 call per domain | 28 / 73 / 42 / 80 / 131 | 6.3 / 36 / 27 / 34 / 39 (run B) |
| Seconds per call, alone, 1 in flight | not measured | 3.8 / 22.9 / 16.2 / 16.3 / 26.8 |
| Frames per hour, alone, 1 in flight | not measured | 917 / 155 / 220 / 218 / 134 |
| Seconds per call, alone, 8 in flight | 30.9 / 75.1 / 41.8 / 80.0 / 130.1 | 8.5 / 39.5 / 29.4 / 36.5 / 50.6 |
| Frames per hour, alone, 8 in flight | 749 / 255 / 546 / 273 / 201 (npuzzle: 15 frames) | 2,723 / 383 / 588 / 575 / 470 |
| Output tokens per call (reasoning included), 8 in flight | 789 / 1,941 / 1,083 / 2,119 / 3,392 | 807 / 4,078 / 2,914 / 3,491 / 5,462 |
| Input tokens per call | 1,331 / 2,523 / 2,091 / 2,810 / 3,681 | 1,345 / 2,538 / 2,106 / 2,495 / 3,697 |
| Card output tokens per second, 8 in flight | 137 to 189 | 434 to 712 |
| Weights on the GPU | 28.8 GiB | 37.2 GiB |
| GPU memory in use while serving (`nvidia-smi`, peak) | not recorded | 46,094 MiB of 49,140 |
| KV cache | 147,456 tokens (12 requests of 12,288) | 98,304 tokens (6 requests of 16,384) |
| Host RAM | 48 GB job | 60 GB job (the 20.5 GB n-gram table stays on the CPU) |

Qwen4 writes 1.0 to 2.7 times as many output tokens per call and still
finishes sooner: the card produces 3 to 4 times as many tokens per second
(3 B active parameters plus the recipe's MTP draft tokens).

## 4. What the model card and the vLLM recipe say

- Repos: `Qwen/Qwen4-35B-A3B` (BF16) and `Qwen/Qwen4-35B-A3B-FP8`. The card
  gives 35 B parameters with 3 B active, plus a 20 B n-gram embedding and a
  2 B MTP head, which is the 57 B the Hub shows. License Apache 2.0.
- vLLM: the card says only `pip install vllm`; the recipe
  (recipes.vllm.ai/Qwen/Qwen4-35B-A3B) names the container
  `vllm/vllm-openai:qwen4`. Neither gives a version. Measured here: the PyPI
  release 0.34.0 does not load the model; the nightly wheel
  `0.35.0rc1.dev294+g1bd0ced15` does.
- Memory (recipe): weights on the GPU 39.7 GB at FP8 and 72.7 GB at BF16; the
  n-gram table goes to host RAM, 20.5 GB at FP8 and 41 GB at BF16. The recipe
  lists H100 and larger cards. Measured here: FP8 fits one 48 GB card; BF16
  does not fit any card of the cluster's 48 GB class.
- Thinking: on by default at `reasoning_effort: high`; levels `xhigh`, `high`,
  `low`, `off`. There is no `medium`. `enable_thinking: false` equals `off`.
  The card passes it in `chat_template_kwargs`, the recipe as a top-level
  `reasoning_effort` with `none` for off. Measured here: both forms work and
  give the same token counts.
- Sampling: thinking `temperature 1.0, top_p 0.95, top_k 20`; non-thinking
  `temperature 0.7, top_p 0.80, top_k 20, presence_penalty 1.5`. Neither page
  says anything for or against temperature 0, which is what we use.
- Images: no pixel or count limit stated on either page. Context 1,048,576
  tokens; we serve 16,384.

## 5. Other settings tried

All Qwen4, shared card, same frames. Cells are mask % / flip %.

| Domain | thinking off | effort `low` | effort `high` (run B) | effort `xhigh` | `high` at temperature 1.0, top_p 0.95, top_k 20 |
|---|---|---|---|---|---|
| blocksworld | 0.0 / 3.78 | 0.0 / 1.75 | 0.14 / 1.70 | 0.0 / 0.05 | 0.28 / 2.32 |
| depot | 0.0 / 4.26 | 0.25 / 3.40 | 0.0 / 2.09 | not run | not run |
| gripper | 0.49 / 6.57 | 1.37 / 6.63 | 0.0 / 2.86 | 0.49 / 2.76 | 2.03 / 2.08 |
| hanoi | 0.0 / 10.37 | 0.20 / 1.70 | 0.59 / 0.10 | not run | not run |
| npuzzle | 0.83 / 5.64 | 0.0 / 0.30 | 0.0 / 0.11 | not run | not run |
| gripper `carry` read of 46 | 3 | 1 | 30 | 27 | 26 |
| Output tokens per call | 232 / 626 / 352 / 538 / 2,684 | 416 / 1,140 / 600 / 1,048 / 3,559 | 663 / 3,995 / 2,866 / 3,989 / 5,528 | 898 (blocksworld), 3,471 (gripper) | 711 (blocksworld), 4,356 (gripper) |

Thinking off and effort `low` are worse than Qwen3.8-27B with thinking on in
every domain except hanoi at `low`. Effort `xhigh` repairs blocksworld (1 flip
in 2,117 atoms) and leaves gripper where it was. The card's sampling settings
change neither: gripper reads 26 `carry` facts and masks more, blocksworld
flips 2.3 %. The `xhigh` and temperature-1.0 runs had 4 calls in flight per
domain; one run each.

## 6. Serving command and environment

- Job script: `scripts/cluster_image/serve_qwen4.sbatch` (new). Cluster folder
  `~/projects/VIP-qwen4` (a copy of the laptop checkout's `src`, `scripts`,
  `benchmark` code, the three `precheck_frames__seed7` folders and
  `config.yaml`).
- Environment: conda env `vip_vllm_qwen4` (new, python 3.12; the shared
  `vip_vllm` env is untouched): vLLM `0.35.0rc1.dev294+g1bd0ced15` from
  `https://wheels.vllm.ai/nightly`, torch 2.14.0+cu130, transformers 5.22.2,
  flashinfer 0.7.6.post1.
- Submit: `sbatch --export=ALL,VIP_VLM_LOCAL_FILL=1 --constraint "rtx_6000|l40s" scripts/cluster_image/serve_qwen4.sbatch`
  (1 GPU, 60 GB RAM, 6 CPUs, 70 GB node-local disk).
- The command it runs:

```bash
export VLLM_USE_RUST_FRONTEND=0
vllm serve /scratch/$USER/$SLURM_JOB_ID/model \
  --served-model-name qwen4-35b-a3b-think qwen4-35b-a3b \
  --host 0.0.0.0 --port 8014 \
  --trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 \
  --max-model-len 16384 --gpu-memory-utilization 0.95 \
  --disable-flashinfer-autotune \
  --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 \
  --reasoning-parser qwen4 \
  --limit-mm-per-prompt '{"image": 4}' --max-num-seqs 32 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
```

- Differences from the recipe: `--kv-cache-dtype fp8` instead of `nvfp4`
  (the recipe says `nvfp4` needs a Blackwell card), the Python front end
  instead of the Rust one (failure 6), `--max-model-len 16384` instead of
  `auto`, no tool-call parser.
- Weights: the home quota holds 27 of the 33 weight shards (41 GB). With
  `VIP_VLM_LOCAL_FILL=1` the job copies those to the node's `/scratch` and
  downloads the other files there (7 minutes), then serves from `/scratch`.
  Job start to first answer: 14 minutes.
- Vendor blocks added to `config.yaml` and `config.example.yaml`:
  `vllm_qwen4_think` (effort `high`), `vllm_qwen4_think_low`, `vllm_qwen4`
  (thinking off). The `xhigh` and temperature-1.0 blocks exist only in the
  cluster folder's `config.yaml`.
- Client: `scripts/cluster_image/qwen4_precheck.py` and
  `qwen4_precheck.sbatch` (both new). The launcher runs
  `benchmark/vlm_precheck.py` unchanged and reads the answer from the
  response's `reasoning` field when `content` is empty (failure 7).
- **Server left running**: job `25140290`, node `ise-cpu256-26`, endpoint
  `http://ise-cpu256-26.auth.ad.bgu.ac.il:8014/v1`, model names
  `qwen4-35b-a3b-think` and `qwen4-35b-a3b`, time limit until
  2026-12-07 10:08. It holds one of the account's GPU slots; `scancel 25140290`
  frees it. A main-partition job can be preempted.
- Outputs on the cluster: `~/projects/VIP-qwen4/benchmark/data/<domain>/{precheck_think-*,timing_w*}__model=qwen4-35b-a3b*`,
  the table source `logs/qwen4_agg.json` (built by `logs/agg.py`; a copy, with the
  Qwen3.8 per-predicate figures, is in `docs/qwen4-precheck-data/`), server log
  `logs/vip-qwen4-25140290.out`.

## 7. Failures

1. **Download job 25131021 timed out after 3 hours** with 9 GB of 60 GB: the
   Hub's default transfer ran under 1 MB/s on that node. Rerun with
   `HF_HUB_DISABLE_XET=1` at about 24 MB/s.
2. **Server job 25131124 never ran**: it was queued behind job 1 with
   `afterok`. Cancelled by me.
3. **Download job 25133295 failed with "Disk quota exceeded"** at 41 GB: the
   home directory reached its quota. The partial files were removed by the
   downloader and a 4 GB test write succeeded afterwards. Whether a job of
   another session failed a write in those minutes was not checked. Server
   job 25133298, queued behind it, was cancelled by SLURM. **The home
   directory is now close to its quota**: the Qwen4 cache holds 41 GB and the
   new env 8.7 GB. Deleting
   `~/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8` frees the 41 GB
   and does not affect the running server.
4. **VPN/SSH outage** from the late evening of 2026-12-04 to 09:30 on
   2026-12-05; the laptop could not reach the cluster and nothing was
   submitted in that window.
5. **Server job 25133559 failed at start**: vLLM 0.34.0 does not know the
   model type `qwen4_moe`. Fixed by installing the nightly wheel into the new
   env (CPU job 25139603).
6. **Server job 25139604 failed after 18 minutes**: the Rust front end gives
   up when the engine has not answered in 10 minutes, and loading the weights
   over NFS took longer. Fixed with the Python front end and weights copied to
   node-local disk (load: 95 seconds).
7. **Run A, blocksworld: four of five problems failed** with
   `AttributeError: 'NoneType' object has no attribute 'strip'`. On some
   frames the model writes the scored list without closing its thinking
   block; vLLM's `qwen4` parser then returns the list in `reasoning` and
   `content: null`, which `OpenAIImageLLMBackend.generate_text` cannot read.
   The new launcher falls back to the `reasoning` field. It was needed in 2 of
   331 calls in run B, 4 of 331 in run C, 16 of 73 blocksworld calls at effort
   `low`, 13 of 73 blocksworld calls at temperature 1.0, and never with thinking off. Using Qwen4 in the pipeline would need
   this fallback in the backend itself.
8. My first debug script for failure 7 died on a circular import; fixed by
   import order and rerun.
9. Five calls ended with a finish reason other than `stop` (one depot call in
   run B, one in run C, two gripper calls at `xhigh`, one gripper call at
   temperature 1.0); the reason itself was
   not logged. The runs completed; the gripper `xhigh` and temperature-1.0 runs each made
   66 calls for 65 frames.
10. The `xhigh` array was submitted seconds before its vendor block was
    written (my script's check failed first); the block was in place before
    the tasks read the config and both tasks completed.
11. A 214 MB vLLM wheel is left in `/tmp/shaksa_vllm_nightly` on one of the
    login nodes; a later login landed on another node and could not remove it.
12. A second server (job 25141268, `ise-6000-02`) ran for 1 h 41 min for the
    thinking-off, `low` and `xhigh` runs and was cancelled by me afterwards.

## 8. Not done

- One call in flight was measured on two problems per domain, not five.
- The 32-in-flight level of `docs/qwen-throughput.md` was not measured.
- The BF16 checkpoint was not served (72.7 GB of weights; no card of that size
  was free, and the 96 GB cards were in use by others).
- The recipe's Rust front end and `nvfp4` KV cache were not used, so the
  numbers are not the recipe's configuration.
