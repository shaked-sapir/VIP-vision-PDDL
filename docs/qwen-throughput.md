# Qwen3.8-27B, thinking on: throughput on the cluster and time estimate

Measured 2026-12-04 on one RTX 6000 Ada (48 GB), node `ise-6000-01`.
The measurement was stopped early at the coordinator's request (to free the
GPU for the ROSAME-I runs): three of the four planned concurrency levels
finished, the one-call-in-flight level never ran. Both jobs are cancelled; **no
server is running**.

## 1. Result in one paragraph

With the server's 32 sequences kept full, one card classifies about 2,070
blocksworld, 1,660 gripper, 770 hanoi, 750 depot and 320 npuzzle frames per
hour. The five small corpora (373 interior frames) take about half a GPU-hour.
The large corpora take about 46 GPU-hours with each distinct image classified
once (44 of them npuzzle) and about 232 GPU-hours with every interior frame
classified. The earlier "420 GPU-hours" figure is not supported: it is about
twice the every-frame figure and nine times the distinct-image figure.

## 2. Setup

- Code: commit `f152c7527` of `large-image-mini-experiment`, deployed with
  `git archive` to a new pinned folder `~/projects/VIP-qwen-tp` (file
  `PINNED_COMMIT`), plus the laptop's `config.yaml` and the gym domains'
  `precheck_frames__seed7`. Two files that are not in the commit were copied
  in afterwards: `scripts/cluster_image/throughput_probe.py` and
  `scripts/cluster_image/throughput.sbatch`.
- Server: `Qwen/Qwen3.8-27B-FP8`, vLLM 0.33.0, served as `qwen3.8-27b-think`,
  port 8001, `--max-num-seqs 32`, `--max-model-len 12288`, prefix caching on,
  `--reasoning-parser qwen3`. Load time from job start to first answer: about
  3 minutes (weights already in the Hugging Face cache).
- Client: vendor block `vllm_think` (`reasoning_effort: medium`,
  `enable_thinking: true`, temperature 0), held-out one-shot example
  (`__fs=shared`), frame 0 classified like every frame.
- Frames: the 331 pre-check frames, five problems per domain (blocksworld 73,
  depot 47, gripper 65, hanoi 73, npuzzle 73).
- One run at a time, so the card was never shared between measurements.

### Concurrency levels

`benchmark/vlm_precheck.py` classifies one problem after another, and
`--inference-workers N` only bounds the calls within one problem. A pre-check
problem has 9 to 20 frames, so `--inference-workers 32` puts at most 9 to 20
calls in flight, never 32. To fill the server, `throughput_probe.py` runs the
same per-problem step for all five problems at once (47 to 73 calls submitted
together; the server runs 32 and queues the rest). The levels are therefore:

| Level | What ran | Calls in flight |
|---|---|---|
| full | `throughput_probe.py`, five problems at once, 32 workers each | 32 (server limit) |
| 32 | `vlm_precheck.py --inference-workers 32` | one problem's frames, 9 to 20 |
| 8 | `vlm_precheck.py --inference-workers 8` | 8 |
| 1 | `vlm_precheck.py --inference-workers 1` | 1 |

## 3. Measurements

Frames per hour is frames divided by wall time (for "full", the wall time of
the whole batch; otherwise the sum of the problems' wall times). Seconds per
call is the mean time one request took, queueing on the server included, so it
grows with the level while throughput also grows. Output tokens include the
reasoning tokens. Flip rate is over unmasked atoms.

| Domain | Level | Frames | Wall s | Frames/hour | s/call | Output tokens/call | Input tokens/call | Card output tokens/s | Mask % | Flip % |
|---|---|---|---|---|---|---|---|---|---|---|
| blocksworld | full | 73 | 127 | 2,074 | 78.9 | 763 | 1,331 | 439 | 0.0 | 0.14 |
| blocksworld | 32 | 73 | 201 | 1,309 | 34.7 | 764 | 1,331 | 278 | 0.0 | 0.19 |
| blocksworld | 8 | 73 | 351 | 749 | 30.9 | 789 | 1,331 | 164 | 0.0 | 0.00 |
| blocksworld | 1 | not measured | | | | | | | | |
| depot | full | 47 | 226 | 750 | 141.2 | 1,980 | 2,523 | 412 | 0.0 | 2.09 |
| depot | 32 | 47 | 534 | 317 | 79.1 | 1,954 | 2,523 | 172 | 0.0 | 2.13 |
| depot | 8 | 47 | 664 | 255 | 75.1 | 1,941 | 2,523 | 137 | 0.0 | 2.17 |
| depot | 1 | not measured | | | | | | | | |
| gripper | full | 65 | 141 | 1,658 | 95.0 | 1,073 | 2,091 | 494 | 0.0 | 0.00 |
| gripper | 32 | 65 | 285 | 822 | 46.1 | 1,075 | 2,091 | 245 | 0.0 | 0.00 |
| gripper | 8 | 65 | 429 | 546 | 41.8 | 1,083 | 2,091 | 164 | 0.0 | 0.00 |
| gripper | 1 | not measured | | | | | | | | |
| hanoi | full | 73 | 342 | 770 | 188.2 | 2,086 | 2,810 | 446 | 0.0 | 2.41 |
| hanoi | 32 | 73 | 644 | 408 | 91.1 | 2,179 | 2,810 | 247 | 1.17 | 2.48 |
| hanoi | 8 | 73 | 962 | 273 | 80.0 | 2,119 | 2,810 | 161 | 1.79 | 1.33 |
| hanoi | 1 | not measured | | | | | | | | |
| npuzzle | full | 73 | 813 | 323 | 354.8 | 3,860 | 3,681 | 346 | 0.0 | 0.00 |
| npuzzle | 32 | 73 | 1,080 | 243 | 156.3 | 3,647 | 3,681 | 247 | 0.0 | 0.00 |
| npuzzle | 8 | 15 (problem0 only; cancelled during problem1) | 269 | 201 | 130.1 | 3,392 | 3,681 | 189 | 0.0 | 0.00 |
| npuzzle | 1 | not measured | | | | | | | | |

What the table says:

- **Throughput follows the number of calls in flight.** Full is 1.3 to 2.4
  times level 32 and 1.6 to 3 times level 8. The card's total output rate goes
  from about 140 to 190 tokens per second at 8 in flight to 350 to 490 at 32.
  Whether more than 32 sequences would go faster was not tried
  (`--max-num-seqs` above 32 needs a server restart and more KV cache).
- **Cost per frame is output tokens.** Blocksworld needs about 760 output
  tokens per frame and npuzzle about 3,860, and the frames per hour differ by
  about the same factor.
- **No call failed** in any run (no error rows, no retries logged).

### Mask and flip rates against section 5.3 of the week plan

| Domain | Section 5.3 (mask / flip %) | Here: full | Here: 32 | Here: 8 |
|---|---|---|---|---|
| blocksworld | 0.0 / 0.3 | 0.0 / 0.14 | 0.0 / 0.19 | 0.0 / 0.00 |
| depot | 0.0 / 2.1 | 0.0 / 2.09 | 0.0 / 2.13 | 0.0 / 2.17 |
| gripper | 0.0 / 0.0 | 0.0 / 0.00 | 0.0 / 0.00 | 0.0 / 0.00 |
| hanoi | 0.6 / 4.3 | 0.0 / 2.41 | 1.17 / 2.48 | 1.79 / 1.33 |
| npuzzle | 0.0 / 0.0 | 0.0 / 0.00 | 0.0 / 0.00 | 0.0 / 0.00 (15 frames) |

Differences:

- **Hanoi differs from section 5.3 and from run to run**: flip 1.3 to 2.5 %
  here against 4.3 % there, mask 0 to 1.8 % against 0.6 %. The three runs here
  used the same frames, prompt and temperature 0, so the model's output is not
  reproducible at temperature 0 when requests are batched differently. One
  hanoi run is not a stable estimate of its rates.
- **Blocksworld** is 0 to 4 flipped atoms out of 2,117 (0.0 to 0.19 %) against
  0.3 %: the same order, also varying by run.
- Depot, gripper and npuzzle match.

## 4. Time estimate

Rates used: the "full" level of each domain (2,074 / 750 / 1,658 / 770 / 323
frames per hour for blocksworld / depot / gripper / hanoi / npuzzle), which is
the best level measured in every domain. GPU-hours = frames / rate. "1 card"
wall-clock equals the GPU-hours. "5 cards" assumes the frames are spread
evenly over five servers (GPU-hours / 5); with one domain per card instead,
the wall-clock is the largest domain's row. Add about 3 to 5 minutes of model
load per server job, and queue time.

### (a) Five small corpora, 10 problems each, interior frames only

| Domain | Interior frames | GPU-hours |
|---|---|---|
| blocksworld | 47 | 0.02 |
| depot | 79 | 0.11 |
| gripper | 110 | 0.07 |
| hanoi | 74 | 0.10 |
| npuzzle | 63 | 0.20 |
| **Total** | **373** | **0.49** |

Wall-clock: about 30 minutes on 1 card; about 12 minutes on 5 cards with one
domain per card (npuzzle is the longest), 6 minutes if spread evenly. Frame
counts are from the existing small corpora (blocksworld 67, hanoi 94, npuzzle
83 frames) and the ten shipped depot and gripper problems (99 and 130 frames),
minus two endpoint frames per problem.

### (b) Large corpora, interior frames

| Domain | Distinct images | GPU-hours, each distinct image once | Every interior frame | GPU-hours, every frame |
|---|---|---|---|---|
| blocksworld | 865 | 0.4 | 26,425 | 12.7 |
| depot | 342 | 0.5 | 37,579 | 50.1 |
| gripper | 1,856 | 1.1 | 36,428 | 22.0 |
| hanoi | 81 | 0.1 | 34,920 | 45.4 |
| npuzzle | 14,198 | 44.0 | 32,828 | 101.6 |
| **Total** | **17,342** | **46.1** | **168,180** | **231.8** |

| Scope | GPU-hours | Wall-clock, 1 card | Wall-clock, 5 cards (spread evenly) | Wall-clock, 5 cards (one domain per card) |
|---|---|---|---|---|
| Small corpora | 0.5 | 0.5 h | 0.1 h | 0.2 h |
| Large, each distinct image once | 46 | 46 h (1.9 days) | 9.2 h | 44 h |
| Large, every interior frame | 232 | 232 h (9.7 days) | 46 h (1.9 days) | 102 h (4.2 days) |

### How far to trust it

- **npuzzle decides the distinct-image total** (44 of 46 GPU-hours). Its rate,
  323 frames per hour, is the measured "full" level: 73 frames of five
  problems, one run, 813 s. It is not extrapolated from a lower level. The
  uncertainty is about ±25 %: output tokens per call ranged from 3,390 to
  3,860 across the three npuzzle runs, and the card's output rate in this run
  (346 tokens/s) was lower than in the other domains (412 to 494), which may
  be the longer prompt or run-to-run noise. So npuzzle distinct-once is
  roughly 33 to 55 GPU-hours.
- **The batches were short** (47 to 73 frames), so each includes the ramp-up
  and a tail with fewer than 32 calls in flight. A long queue kept full should
  be somewhat faster than these rates; the estimate is on the slow side for
  that reason.
- **Reaching these rates needs 32 calls in flight.** The current drivers put
  one problem's frames in flight at a time; a large-corpus problem with fewer
  than 32 interior frames, classified alone, runs at the lower rates of level
  32 or 8 (2 to 3 times slower). The distinct-image run should send the
  images as one flat queue.
- The large corpora's frames are assumed to cost what the pre-check frames of
  the same domain cost (same renderer, same prompt). Not checked.
- Main-partition GPU jobs can be preempted; a preempted server loses the
  calls in flight and comes back after reload. Not included.

## 5. Commands and job ids

Deploy (laptop):

```bash
git archive f152c75273185105f1413b1ebebcae8fdb99e39b -- . ':!benchmark/data' | ssh bgu "tar -x -C projects/VIP-qwen-tp"
```

then `config.yaml` by `scp`, the three `benchmark/data/<d>/precheck_frames__seed7`
folders by `rsync -az`, and the two new scripts by `scp`.

Server, job **25129757** (`vip-vlm`, `ise-6000-01`, 17:08:40 to 19:23:00,
cancelled on request), from `~/projects/VIP-qwen-tp`:

```bash
VIP_VLM_MODEL=Qwen/Qwen3.8-27B-FP8 VIP_VLM_NAME=qwen3.8-27b-think VIP_VLM_PORT=8001 VIP_VLM_EXTRA="--reasoning-parser qwen3" sbatch --parsable --time 2-00:00:00 --constraint rtx_6000 scripts/cluster_image/serve_vlm.sbatch
```

Endpoint while it ran: `http://ise-6000-01.auth.ad.bgu.ac.il:8001/v1`
(`logs/vlm_endpoint-25129757.txt`).

Measurement, job **25129790** (`vip-throughput`, CPU node `ise-cpu-intl-25`,
17:12:08 to 19:11:52, cancelled on request during npuzzle level 8):

```bash
VIP_VLM_JOB=25129757 sbatch --parsable scripts/cluster_image/throughput.sbatch
```

It runs, per level and domain, one of:

```bash
python -m scripts.cluster_image.throughput_probe --domain <d> --vendor vllm_think --frames-root <frames> --problems 5 --inference-workers 32 --label throughput_all
```

```bash
python -m benchmark.vlm_precheck --domain <d> --vendor vllm_think --frames-root <frames> --problems 5 --inference-workers <N> --label throughput_w<N>
```

with `<frames>` = `benchmark/data/<d>/precheck_frames__seed7/training/image_trajectories`
for the gym domains and `src/domains/<d>/problems` for depot and gripper.

Outputs on the cluster, under `~/projects/VIP-qwen-tp`:
`benchmark/data/<d>/throughput_{all,w32,w8}__model=qwen3.8-27b-think__fs=shared__04-12-2026T*/precheck_summary.json`
(the npuzzle `w8` folder holds one finished problem and one partial),
`logs/vip-throughput-25129790.out`, `logs/vip-vlm-25129757.out`, and the
table's source `logs/throughput_agg.json` (built by `logs/agg.py`).

Object-detection check on the same server (50 problems, all exact): see
`docs/object-detection-quality.md` section 3.

## 6. What failed or did not run

- **Level 1 (one call in flight) was not measured in any domain**, and
  npuzzle level 8 covers only problem0 (15 frames): the measurement job was
  cancelled at 19:11:52 on the coordinator's instruction, with the user's
  approval as relayed by the coordinator.
- **The server is not left running.** The original task asked for it to stay
  up; the same instruction asked for job 25129757 to be cancelled after the
  object-detection check, to free its GPU.
- **`--inference-workers 32` does not give 32 calls in flight** with the
  pre-check driver (section 2). `throughput_probe.py` was written to cover the
  level the task meant.
- The first status monitor on the laptop reported another session's pending
  job as an event of this one; it was replaced by a filter on the two job ids.
  No job was affected.
- The client's prompt-cache counter reads 0 % in every run although the
  server log reports a 74 % prefix-cache hit rate at the end: vLLM does not
  return cached-token counts in the usage block the client reads. The
  "cache hit" numbers of `precheck_summary.json` are therefore not usable for
  this vendor.
- The object-detection check took 10 minutes, not "a few": calls go one at a
  time and thinking makes each 7 to 20 s.
- No call errors, no preemption, no SSH or VPN drop during the session.
