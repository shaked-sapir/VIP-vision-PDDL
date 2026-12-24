# Image experiments: action-items tracker

Last updated: 2026-12-04

Source: the action items from the last meeting with Roni (slides "small image
experiments", 2026-11-12). This file is the single place to follow progress;
every step taken is recorded in the tables and in the log at the bottom.

Status words: **Done**, **Ready to show** (can go to Roni for checking),
**Blocked** (names the blocker), **Not started**, **Dropped**.

## Rules for all runs from now on (decided 2026-11-20)

1. Images at their original size. No 64 px rows.
2. Init+final is the only GT setup.
3. The one-shot example comes from another trajectory of the same batch
   (its frame 0), never from the trajectory being classified.
4. Ten problems in every small corpus, depot and gripper included.

## Setup fixed on 2026-12-04 (replaces any earlier rule it contradicts)

- VLM: Qwen3.8-27B with thinking on, temperature 0. No other model in this round.
- Small corpora first, 10 problems in every domain. The large corpora wait
  until the small results are judged sufficient.
- Original image size for the VLM and the pixel arms. No 64 px runs.
- GT setup: init + final only. The two endpoint frames are not classified;
  mask and flip rates are reported on interior frames.
- One fixed held-out example per corpus (depot and gripper get a rendered
  example, so problem 9 returns to the corpus).
- Each distinct image is classified once and reused (Roni agreed; he asked for
  the distribution of how often an image repeats).
- Arms on the VLM trajectory: PI-SAM, NPI-SAM, ROSAME, ROSAME+MILP (init and
  final fixed in the MILP). Arms on the image trajectory: ROSAME-I 26 and
  ROSAME-I 26+MILP only. No ROSAME-I 24 arm, no CDPS.
- Pixel-arm budget: 600 s per cell; record the epochs each run completed.
- ROSAME on depot is reported as is.
- New runs get one new experiment-name family; the dashboard lists only those.
- Decisions D1, D2, D4 and D5 below are closed by this list.

## Open decisions

| # | Decision | Whose | Blocks |
|---|---|---|---|
| D1 | Example rule: one fixed peer for the whole corpus, or rotate per trajectory | Shaked | 1.2 and everything after it |
| D2 | Pixel-arm budget: 600 s as run, or the paper's 5,000 epochs | Shaked | 3.5 |
| D3 | OK to pay for a pilot on the large corpora (about 20 problems per domain) | Shaked | 4.7 |
| D4 | Classify each distinct image once on the large corpora (errors then repeat across trajectories) | **Decided 2026-11-25 (Shaked): yes, once** | Requires D1 = one fixed example per corpus |
| D5 | Should every arm drop actions it never observed, as PI-SAM does? | Roni | 2.3 |
| D6 | Go or no-go for the large run, and up to which training size | Roni | 4.11 |

## Status at a glance

| Point | Ready to show now | Still blocked |
|---|---|---|
| 1. VLM rates per domain | Interim per-predicate rates (old example rule, 9 problems in depot and gripper) | Final table with Qwen in all domains: needs D1, then re-classification |
| 2. Two data questions | Both answers | Optional follow-ups only |
| 3. ROSAME-I + MILP, short trajectories | Native init+final rows for blocksworld, hanoi, npuzzle; explanations of the two odd results | Depot and gripper reruns: need the 10-problem corpora and D2 |
| 4. Long trajectories and VLM cost | Counts, cost without reasoning, optimizations, Bedrock | Cost with reasoning; the large run itself (D3, D4, D6) |

## Point 1: flip and mask rate per domain, gpt-5.2 and Qwen

| # | Step | Status | Notes |
|---|---|---|---|
| 1.1 | Per-predicate mask and flip rates on the existing corpora | Done (interim) | gpt-5.2 reasoning off and medium in five domains; Qwen thinking off and on in gripper only. Old example rule, frame 0 included, depot and gripper have 9 problems. |
| 1.2 | Peer-example rule in the classifier | Blocked on D1 | Today the classifier takes one fixed held-out folder per domain. |
| 1.3 | Put problem 9 back into the depot and gripper corpora | Not started | Needs 1.2. Frames and GT exist in the older corpora. |
| 1.4 | Re-classify the five small corpora with four classifiers (gpt-5.2 off, gpt-5.2 medium, Qwen off, Qwen thinking) | Not started | Needs 1.2 and 1.3. Qwen needs one GPU server job. gpt-5.2 without reasoning cost $6.81 last time; the reasoning run will be logged (feeds 4.6). |
| 1.5 | Four symbolic arms under init+final on the new corpora | Not started | Needs 1.4. Minutes per domain. |
| 1.6 | Final table per domain: rates on interior frames, worst predicate, solve rates, simulated columns | Not started | Needs 1.5. |
| 1.7 | Pre-check of gpt-5.4, GPT-5.6 Sol and GPT-5.6 Luna on the 331 pre-check frames, reasoning off | Done 2026-11-26 | Table below. Run through the OpenAI API (no AWS credentials on the laptop); old example rule, as the gpt-5.2 and Qwen pre-check. |
| 1.8 | Same 331 frames with medium reasoning: gpt-5.2 and GPT-5.6 Luna | Done 2026-12-04 | Table below. For reference only: this round's VLM is Qwen3.8-27B with thinking on. With reasoning the API accepts only temperature 1, so answers are not deterministic; one run each. |

Interim result of 1.1 (flip rate of the worst predicate):

| Domain | Worst predicate | gpt-5.2 reasoning off | gpt-5.2 reasoning medium |
|---|---|---|---|
| blocksworld | `on` | 1.1% | 0.2% |
| depot | `clear` (on pallets, all false positives) | 5.8% | 6.3% |
| gripper | `free` / `carry` | 37.6% + 17.2% masked / 7.9% | 3.1% + 19.3% masked / 0.4% |
| hanoi | `smaller-disc` (static) | 20.3% + 21.5% masked | 2.3% + 11.6% masked |
| npuzzle | `empty` / `at` | 1.6% / 0.8% | 0 / 0 (only `neighbor` left, 0.2%) |

Gripper with Qwen: thinking off 35.3% (`free`) and 7.0% (`carry`); thinking on, zero errors.

Result of 1.7: mask % / flip % on the same 331 frames (five problems per
domain), every model without reasoning except the last column. The gpt-5.2
and Qwen columns are the earlier pre-check (week plan section 5.3).

| Domain | gpt-5.2 | gpt-5.4 | GPT-5.6 Sol | GPT-5.6 Luna | Qwen3.8-27B thinking off | Qwen3.8-27B thinking on |
|---|---|---|---|---|---|---|
| blocksworld | 0.1 / 0.3 | 0.0 / 0.4 | 0.0 / 0.0 | 0.2 / 1.1 | 1.0 / 0.6 | 0.0 / 0.3 |
| depot | 0.0 / 1.8 | 0.1 / 2.0 | 0.0 / 1.8 | 0.0 / 4.8 | 0.0 / 3.6 | 0.0 / 2.1 |
| gripper | 3.4 / 5.4 | 0.4 / 6.6 | 0.0 / 0.2 | 1.5 / 5.4 | 0.0 / 4.6 | 0.0 / 0.0 |
| hanoi | 5.2 / 6.0 | 0.1 / 6.7 | 0.0 / 4.4 | 10.1 / 8.0 | 2.6 / 10.8 | 0.6 / 4.3 |
| npuzzle | 0.2 / 0.6 | 8.1 / 0.1 | 0.0 / 0.0 | 0.6 / 1.0 | 22.6 / 3.8 | 0.0 / 0.0 |

Gripper, true `carry` facts read correctly (46 in the five problems): gpt-5.4
5, Sol 45, Luna 4 (Qwen thinking off 24, thinking on 46). gpt-5.4 puts 36 in
the other hand, Luna 19 in the other hand and 23 as false.

Measured cost of the 331 frames at OpenAI prices (Bedrock in-Region prices are
10% higher): gpt-5.4 $5.44, Sol $8.48, Luna $0.45. Seconds per call, four in
flight: 2-6 (19 on npuzzle) for gpt-5.4, 2-4 (13) for Sol, 2-5 (17) for Luna.

Result of 1.8: the same frames with medium reasoning, beside the best
no-reasoning model and Qwen with thinking on (earlier pre-check).

| Domain | gpt-5.2, medium | GPT-5.6 Luna, medium | GPT-5.6 Sol, none | Qwen3.8-27B, thinking on |
|---|---|---|---|---|
| blocksworld | 0.0 / 0.1 | 0.0 / 0.3 | 0.0 / 0.0 | 0.0 / 0.3 |
| depot | 0.0 / 1.6 | 0.0 / 2.5 | 0.0 / 1.8 | 0.0 / 2.1 |
| gripper | 5.9 / 0.6 | 0.0 / 0.4 | 0.0 / 0.2 | 0.0 / 0.0 |
| hanoi | 2.8 / 1.0 | 0.3 / 0.8 | 0.0 / 4.4 | 0.6 / 4.3 |
| npuzzle | 0.0 / 0.1 | 0.0 / 0.5 | 0.0 / 0.0 | 0.0 / 0.0 |
| Cost of the 331 frames | $8.71 | $0.52 | $8.48 | GPU time |
| Classify-once on the large corpora, from these per-call costs | ~$810 | ~$58 | ~$980 | GPU time |
| Seconds per call (npuzzle) | 7-24 (34) | 4-10 (19) | 2-4 (13) | 28-80 (131), shared card |

Gripper, true `carry` facts read correctly of 46: gpt-5.2 medium 22 (22
masked, 2 other hand), Luna medium 44 (2 other hand), Sol none 45, Qwen
thinking on 46.

Cost of reasoning per call: Luna x1.2 over its no-reasoning run on the same
frames ($0.52 against $0.45). gpt-5.2 against its no-reasoning logs on other
frames: x1.2 blocksworld and npuzzle, x2.0 depot and hanoi, x3.0 gripper.

Output: `benchmark/data/<domain>/precheck__model=<model>__fs=shared__26-11-2026T*/`
and `precheck_reason-medium__model=<model>__fs=shared__04-12-2026T*/`.
Vendor blocks `openai_gpt54`, `openai_gpt56_sol`, `openai_gpt56_luna` in
`config.yaml` (reasoning effort set to none; the 5.6 models default to medium).

## Point 2: the two questions

| # | Step | Status | Notes |
|---|---|---|---|
| 2.1 | Why PI-SAM succeeds where ROSAME fails (depot) | Ready to show | See answer below. |
| 2.2 | Why npuzzle is slow for the MILP arms | Ready to show | See answer below. |
| 2.3 | Re-score ROSAME on depot with unobserved actions removed | Blocked on D5 | Evaluation only, no learning. Expected to bring ROSAME to about 100%. |
| 2.4 | Split logged solve time into model translation and solver time | Not started | Needs a timing line in the encoder. Optional. |

**2.1 answer.** The action `stack` never occurs in the small depot corpus.
PI-SAM leaves an unobserved action out. ROSAME emits its untrained schema for
it (no preconditions, eleven add effects), the planner uses it in every plan,
and every plan is invalid. Same outcome on clean simulated depot data
(ROSAME 0%, PI-SAM 100%), so the VLM is not the cause. ROSAME+MILP's 96-100%
on image data is not a fix: on clean simulated data it solves 40%. In the
large depot corpus 1,881 of 2,500 plans use `stack`.

**2.2 answer.** Grounding size, not solver difficulty. Every solve in every
domain ended optimal, far from its time limit, and solve time is linear in
encoding size.

| | blocksworld | depot | gripper | hanoi | npuzzle |
|---|---|---|---|---|---|
| Grounded propositions | 36 | 49 | 28 | 55 | 153 |
| Grounded actions | 50 | 122 | 50 | 120 | 576 |
| NPI-SAM, seconds per solve | 0.21 | 0.41 | 0.29 | 0.56 | 1.31 |
| ROSAME-I 26 without MILP, seconds per epoch | 0.11 | 0.25 | 0.11 | 0.25 | 1.13 |

Symbolic ROSAME+MILP is fast on npuzzle only because it stops after one solve.

## Point 3: ROSAME-I + MILP on the short trajectories

| # | Step | Status | Notes |
|---|---|---|---|
| 3.1 | Audit which pixel rows exist | Done | Only the base experiment holds independently run pixel rows; the reasoning-medium and init+final experiments hold copies of them. |
| 3.2 | Explain the two odd ROSAME-I+MILP 26 results | Ready to show | Inferred from logs, not tested. See below. |
| 3.3 | Blocksworld, hanoi, npuzzle: native init+final rows | Ready to show | 30 of 30 cells for ROSAME-I+MILP 24, ROSAME-I 26, ROSAME-I+MILP 26. Valid under the new rules (same folds, same frames). |
| 3.4 | ROSAME-I 24 without MILP under init+final, all domains | Not started | Left out of the merge config. Check which anchors the existing runs used, then merge or rerun. |
| 3.5 | Depot and gripper: rerun every pixel arm at native size on 10 problems | Blocked on 1.3 and D2 | New folds (30 cells). The 26 arms need the 96 GB cards. |
| 3.6 | Re-merge the reasoning-medium staged rows | Dropped | Superseded: init-only experiments are no longer used. |

**3.2, gripper (scores constant across training sizes).** The solver returns
the same reduced model from the first solve in every cell: `free` is unused
and `at-robby` is not required for pick and drop. Complete plans start and
end with both hands free, so the two fixed endpoint states do not contradict
it.

**3.2, npuzzle (0% solved, worse than without MILP).** The solver's model is
nearly right (1 of 6 bindings wrong), but 600 s allows only about 200
training steps after warm-up, too few for the network to absorb it. The
emitted model is the network's, not the solver's.

Caveats that still apply: one seed per cell; budget of 600 s, not 5,000
epochs (only blocksworld without MILP reached 5,000); the 26 data loader
holds a whole corpus in RAM, which will not scale to the large corpora.

## Point 4: long trajectories and the VLM cost

| # | Step | Status | Notes |
|---|---|---|---|
| 4.1 | Trajectory counts and frames per training size | Ready to show | Table below. |
| 4.2 | Cost per frame, gpt-5.2 without reasoning | Ready to show | Blocksworld and hanoi measured; depot, gripper, npuzzle extrapolated from the small corpora. |
| 4.3 | Distinct images and object lists in the large corpora | Ready to show | One object list per corpus, so classify-once is technically valid. |
| 4.4 | Why large blocksworld got no cache hits | Done | Its shared prompt prefix is at or below the 1,024-token minimum. Nothing worth fixing. |
| 4.5 | Bedrock availability and prices | Ready to show | gpt-5.2 is not on Bedrock. gpt-5.4 priced on 2026-11-25, table below. |
| 4.6 | Cost per frame with reasoning | Probe done 2026-11-26 | 10 frames each in blocksworld, gripper, npuzzle, reasoning medium. Cost per call against no reasoning: gpt-5.2 x1.6 / x2.8 / x1.2; gpt-5.4 x1.4 / x1.5 / x1.0; Sol x1.1 / x1.1 / x1.0; Luna x1.3 / x1.2 / x1.0. Depot and hanoi not probed. Reasoning needs temperature 1 (0 is rejected). |
| 4.7 | Paid pilot on large depot, gripper, npuzzle | Blocked on D3 | Replaces the three extrapolated costs with measured ones. |
| 4.8 | One-page cost breakdown for Roni | Not started | Can be drafted now with 4.6 marked open. |
| 4.9 | Roni's decisions D4 and D6 | Blocked on 4.8 | |
| 4.10 | Implement the chosen optimizations (classification cache, batch path) | Not started | Classification cache is decided (D4). Neither exists in the code today. Needs D1 fixed first: the cache key is image plus prompt. |
| 4.11 | Classify the large corpora and run the larger training sizes | Blocked on D6 | |
| 4.12 | Resubmit the large hanoi symbolic arms (cancelled 2026-11-12) | On hold | Its 450 problems were classified under the old example rule. |

Problems and frames needed per training size (five folds, union):

| Training size | Problems | blocksworld | depot | gripper | hanoi | npuzzle |
|---|---|---|---|---|---|---|
| 10 | 50 | 632 | 855 | 816 | 839 | 761 |
| 50 | 238 | 2,996 | 4,047 | 3,895 | 3,845 | 3,533 |
| 100 | 450 | 5,670 | 7,640 | 7,378 | 7,226 | 6,811 |
| 500 | 1,697 | 21,335 | 28,896 | 28,068 | 27,049 | 25,666 |
| 2,000 | 2,500 | 31,425 | 42,579 | 41,428 | 39,920 | 37,828 |

Cost of the full corpora, gpt-5.2 without reasoning ($1.75 input, $0.175
cached input, $14 output per million tokens):

| Domain | Frames | Distinct images | $ per frame | Every frame | Each distinct image once |
|---|---|---|---|---|---|
| blocksworld | 31,425 | 865 | 0.0076 | $238 | $7 |
| depot | 42,579 | 342 | ~0.010 | ~$420 | ~$3 |
| gripper | 41,428 | 1,856 | ~0.008 | ~$345 | ~$15 |
| hanoi | 39,920 | 81 | 0.0122 | $487 | $1 |
| npuzzle | 37,828 | 15,038 | ~0.040 | ~$1,500 | ~$600 |
| Total | 193,180 | 18,182 | | ~$3,000 | ~$630 |

- OpenAI Batch or Flex tier: half price on all of the above; needs a new code path.
- Output tokens are 65-90% of the bill; a shorter answer format would cut it but changes the protocol.
- Bedrock: the oldest GPT there is 5.4, at higher prices and with no batch tier.
  The only vision Qwen is Qwen3 VL 235B ($0.53 / $2.66 per million tokens, US regions).
  Whether AWS credits cover these models is unchecked.
- gpt-5.4 on Bedrock, priced 2026-11-25: table below.
- Qwen3.8-27B on the cluster: about 200 GPU-hours (thinking off) or 420 (thinking on)
  for all frames on one card.

Cost of the full corpora on gpt-5.4 through Bedrock, without reasoning
(in-Region: $2.75 input, $0.275 cached input, $16.50 output per million
tokens; AWS model card, read 2026-11-25). Same token volumes as the gpt-5.2
logs; gpt-5.4 itself has not been run, so its token use and its mask and flip
rates are unknown.

| Domain | Frames | gpt-5.2 OpenAI | gpt-5.4, no caching | gpt-5.4, caching | gpt-5.4, each distinct image once |
|---|---|---|---|---|---|
| blocksworld | 31,425 | $238 | $313 | $312 | $9 |
| depot | 42,579 | ~$470 | ~$755 | ~$590 | ~$6 |
| gripper | 41,428 | ~$345 | ~$510 | ~$455 | ~$23 |
| hanoi | 39,920 | $487 | $849 | $596 | $2 |
| npuzzle | 37,828 | ~$1,525 | ~$2,060 | ~$1,835 | ~$820 |
| Total | 193,180 | ~$3,065 | ~$4,490 | ~$3,790 | ~$860 |

- The classifier calls Chat Completions. On Bedrock gpt-5.4 caches only
  through the Responses API, so the "no caching" column is what the code as
  it stands would pay. The "caching" column needs a Responses-API path.
- Training size 100 only (450 problems per domain): about $810 without
  caching, $680 with, against $550 on gpt-5.2.
- No batch or flex tier for gpt-5.4 on Bedrock, so OpenAI's half-price batch
  for gpt-5.2 (~$1,530 for everything) has no counterpart there.

Model options, input / output per million tokens (pages read 2026-11-26;
cached input is 10% of input for all; OpenAI batch is half price, Bedrock has
no batch for these models), and the cost of our frames without reasoning:

| Model | OpenAI direct | Bedrock | Every frame | Each distinct image once |
|---|---|---|---|---|
| gpt-5.2 | $1.75 / $14 | not offered | ~$3,065 | ~$690 |
| gpt-5.4 | $2.50 / $15 | $2.75 / $16.50 | ~$3,450 (OpenAI), ~$4,490 (Bedrock, no caching) | ~$780 / ~$860 |
| GPT-5.6 Sol | $4.00 / $20 (promotional until 2026-11-30) | $4.00-4.40 / $20-22 | ~$4,770-5,250 | ~$1,080-1,190 |
| GPT-5.6 Terra | $2.00 / $12 | $2.00-2.20 / $12.00-13.20 | ~$2,760-3,030 | ~$620-690 |
| GPT-5.6 Luna | $0.20 / $1.20 | $0.20-0.22 / $1.20-1.32 | ~$275-305 | ~$60-70 |

Mask and flip rates of gpt-5.4, Sol and Luna on our frames: point 1, step 1.7.

Prompt tokens per call and what caches today (gpt-5.2 logs; large corpora for
blocksworld and hanoi, small for the rest):

| Domain | Prompt | Fixed prefix | Cached today | Output | Output share of cost |
|---|---|---|---|---|---|
| blocksworld | 1,500 | ~1,100 | 0% (31% on the small corpus) | 350 | 65% |
| gripper | 2,260 | ~1,100 | 23% | 370 | 62% |
| depot | 2,680 | ~1,790 | 58% | 630 | 80% |
| hanoi | 3,120 | ~2,560 | 82% | 770 | 88% |
| npuzzle | 3,600 | ~2,560 | 67% | 2,700 | 94% |

Blocksworld and gripper sit at the 1,024-token caching minimum, so their hits
are unreliable.
- Depot here uses cost per call ($0.0110); the gpt-5.2 table above rounds it
  to ~$0.010.

## Next steps, in order

1. D1 (example rule). Then 1.2, 1.3, 1.4.
2. In parallel with 1.4: 4.8 (cost page for Roni), 3.4 (ROSAME-I 24 anchors check).
3. After 1.4: 1.5, 1.6, 4.6, and 3.5 once D2 is answered.
4. After Roni sees 4.8: D4, D6, then 4.10 and 4.11.

## Log

- **2026-12-22** GLM-4.1V and Gemma 4-12B queued on the small and large corpora
  (classification, folds, the four VLM arms), behind the 64x64 npuzzle runs.
  GLM's first run classified nothing (config block without `api_key`; fixed).
  `docs/image-experiments-gemma4.md` sections 7-8.
- **2026-12-14** Gemma work taken over by the coordinator (session K stopped at
  its usage limit). 12B's unfinished thinking is a self-checking loop at
  temperature 0; with the card's sampling and 1,120 image tokens it is as clean
  as Qwen except npuzzle, which overflows the 16,384-token context.
  Confirmation run at 32,768 with a fixed seed: job 25558240.
  `docs/image-experiments-gemma4.md` section 6.
- **2026-12-14** 64x64 probes measured (after a fix: the first ten lost their
  rows to a JSON error); 250 runs submitted as 148 packs, about 700
  card-hours, ETA around 21-22 December. Details in
  `docs/image-experiments-large-qwen-pixel.md`.
- **2026-12-12** Large-corpora image arms switched to the ICAPS-26 image
  preparation (`--resize icaps26`, a bilinear 64x64 square on the [0, 1] tensor,
  equal to the authors' `TraceResize`) with batch 128, at all five training
  sizes: 250 runs, measured first (`rate_probe.sbatch`). The original-size
  size-100 runs stay queued at the lowest priority. Details:
  `docs/image-experiments-large-qwen-pixel.md`, last section.
- **2026-11-20** Plan drafted from the meeting's action items.
- **2026-11-20** Free checks run on existing data: 1.1, 2.1, 2.2, 3.1, 3.2, 4.1-4.5.
  Nothing in the repo or on the cluster was changed. Analysis scripts are in the
  session scratchpad, not in the repo.
- **2026-11-20** Four rules fixed (native size, init+final only, peer example,
  10 problems everywhere). Consequence: the small corpora are re-classified and
  depot and gripper are rerun on all arms.
- **2026-11-20** This tracker created.
- **2026-11-26** Reasoning cost probed on 30 frames per model (4.6); about $2.70 spent.
  Vendor blocks for gpt-5.4, GPT-5.6 Sol and Luna (reasoning off and medium) added to the config.
- **2026-12-06** Simulated counterpart of the small Qwen image experiment run
  and reported (`docs/image-experiments-small-qwen-simulated.md`): same
  problems, folds, sizes, test states, four symbolic arms and init + final
  setup, random flips at the VLM's interior rate per domain and at 5 / 10 /
  20 %, 3 noise seeds, 290 CPU tasks, none failed. The simulated path now
  takes `gt_setup` and a noise-seed axis (commit `785155fd2`). At the same
  flip rate the VLM's errors were not harder than random flips for any arm.
- **2026-12-05** Small-corpora run with Qwen3.8-27B thinking on is complete
  except depot and gripper at original size (queued for 96 GB cards, estimate
  2026-12-06). Report: `docs/image-experiments-small-qwen.md`. NPI-SAM solves
  1.00 in all five domains; PI-SAM 1.00 except hanoi 0.60; ROSAME 0.80 / 0.00 /
  1.00 / 0.90 / 1.00 and ROSAME+MILP 1.00 / 1.00 / 1.00 / 0.97 / 1.00
  (blocksworld / depot / gripper / hanoi / npuzzle); ROSAME-I 26 0.28 / 0 / 0 /
  0.53 / 0.48 and ROSAME-I 26+MILP 0.72 / 0 / 0 / 0.45 / 0.00 (depot and
  gripper at 70% size). Every ROSAME-I run stopped on the 600 s clock. Qwen4
  pre-check: first jobs failed, being rerun on a newer vLLM.
- **2026-12-04 (evening)** PRs #9 (classification cache) and #10 (test-state
  fix) merged after review fixes. Qwen3.8 throughput (`docs/qwen-throughput.md`):
  0.5 GPU-hours for the small corpora, about 46 for the large corpora with each
  distinct image once (44 of them npuzzle), 232 for every interior frame.
  Object detection with Qwen3.8 thinking on: exact in all 50 problems. Small
  10-problem corpora classified (`docs/image-experiments-small-qwen.md`):
  nothing masked; interior flip rates 0.13 / 2.78 / 0.00 / 0.82 / 0.15 %
  (blocksworld / depot / gripper / hanoi / npuzzle). Symbolic arms done; the
  ROSAME-I 26 arms are running, depot and gripper waiting for 96 GB cards
  (scheduler estimate 2026-12-06). Qwen4 pre-check in preparation.
- **2026-12-04** Session results so far:
  - Image repetition (`docs/image-repetition-stats.md`): 168,180 interior
    frames, 17,342 distinct images; a cache saves 89.7% of the calls (56.8% in
    npuzzle, 94.9-99.8% elsewhere). Earlier counts reproduced exactly.
  - Object detection (`docs/object-detection-quality.md`): the classifier has
    always been given the problem's true object list; the detector makes no
    VLM call. Run for real with gpt-5.2 it is exact in four domains and misses
    the fourth disc in 3 of 10 hanoi problems. Qwen numbers still to run.
  - Classification cache: PR #9, off by default, tested with fake backends
    only.
  - Qwen throughput and the test-state fix: still running.
- **2026-12-04** Setup fixed with Shaked (section at the top). Work split into
  sessions: image repetition statistics, object detection quality, Qwen
  throughput, classification cache, test-state generator fix, then the small
  corpora with Qwen.
- **2026-12-04** Classification cache built (branch `claude/classification-cache-752469`):
  each distinct image is classified once per corpus and classifier
  configuration, results in `<corpus>/classification_cache/`; switched on by
  `image_inference.classification_cache: true` in `config.yaml` or
  `infer_image_subset --classification-cache on`. Also
  `skip_frames_of_gt_setup: init_final`, which leaves the two endpoint frames
  unclassified (their states are written fully masked; fold preparation
  replaces them with ground truth) and reports the usage row's rates on
  interior frames; the setting is recorded in `corpus_variant.json`, and fold
  preparation raises under a GT setup that does not give those frames. Tested
  with fake backends only; no VLM call was made.
- **2026-12-04** gpt-5.2 and GPT-5.6 Luna run with medium reasoning on the 331
  frames (1.8), $9.23 on the OpenAI account. Reference only; the round's VLM
  stays Qwen3.8-27B with thinking on.
- **2026-12-04** Test-state generator fixed (`docs/test-states-coverage.md`):
  short walks continue past the goal (`test_states_rule: min_distinct`, the
  default for new folds), every test problem of the five small image corpora
  now yields 8 or more states, a fold without states is `no_test_states`.
  The dashboard configs set `no_test_states_folds: exclude` (decided the same
  day; takes effect at the next rebuild). Open: re-scoring the existing image
  results on new states.
- **2026-11-26** Pre-check of gpt-5.4, GPT-5.6 Sol and GPT-5.6 Luna run (1.7),
  about $14.50 on the OpenAI account. Sol without reasoning is the only one
  that removes the gripper hand swap.
- **2026-11-26** Prices of gpt-5.4, GPT-5.6 Sol, Terra and Luna read from the
  OpenAI and AWS pages; cost and caching tables added under point 4.
- **2026-11-25** D4 decided: each distinct image is classified once. The
  budget to quote is therefore the "each distinct image once" column.
- **2026-11-25** gpt-5.4 on Bedrock priced from the existing usage logs (4.5).
  No model was run. Also on 2026-11-15: predictive metrics computed for the
  1,260 pixel rows that lacked them (blocksworld, hanoi, npuzzle), and
  `docs/image-experiments-gripper-carry-analysis.md` written (gripper `carry`
  table; open points on problem 9 and on npuzzle fold 1's missing test states).

### 2026-12-24: 64x64 large-corpus results in the deck

- `docs/towards-large-image-experiments-17.12.26.pptx` slides 22-27: solving ratio and predictive applicability graphs; tables of solving ratio, false plans / no plan, training time (NPI-SAM row added; yellow = best per domain and size), Qwen translation time per training size, Qwen mask/flip per training size.
- Qwen translation time is an estimate: distinct classified images in the training set (mean of 5 folds) x measured completion tokens per image of the domain / 437 tokens/s (first pass, one 48 GB RTX 6000 Ada). The corpora were classified once for all 2,500 problems, so no per-size timing exists.
- Per-size mask/flip: from each fold's `realised_corruption`, interior frames only (later frames minus the GT final frame); flat across sizes.
- `docs/image-64x64-large-corpus-all-runs.csv`: 625 rows (NPI-SAM 125, each image arm 125 x {5,000 epochs, 3,600 s snapshot}), 35 columns incl. per-fold Qwen rates; built by `docs/slides-2026-12-17-collect64.py`.
- Slide 28: NPI-SAM's learner input. In all 125 large-corpus folds the best round's `learner_input_size` is 4 (m=4): PI-SAM learns the final model from the 4 repaired trajectories in `final_observations/`, at every training size. Mask/flip on those 4 before repair (Qwen) and after, interior frames, pooled over 5 folds (`docs/slides-2026-12-17-npisam-rates.py`): the repair removes every flip in blocksworld, gripper, hanoi, npuzzle; depot keeps 0.34-1.05% (from 2.6-3.0%).

### 2026-12-24: Gemma 4-12B large, four domains released

- Freeze jobs for blocksworld, depot, gripper and hanoi no longer wait for the n-puzzle classification; blocksworld and depot started at once. Details: `docs/image-experiments-gemma4.md` section 8.

### 2026-12-24 (evening): GLM-4.1V pre-check after the text fix, and the tolerant parser

- Job 25850823 (one node failure and four preemptions first). Strict parser: mask / flip blocksworld 42% / 13%, gripper 16% / 8%, npuzzle 85% / 15%; hanoi (3 problems) 35% / 15%, depot (1 problem) 32% / 6%. All replies ended with `stop`.
- Cause of the masking, measured on the reply tails: spaces inside arguments hide facts in depot (776 read, 1,279 present), npuzzle (1,411 / 2,035) and gripper (3,225 / 3,700); literal `\n` in 36% of hanoi's replies; blocksworld leaves facts out (3,924 / 3,992 read). `<answer>` tags and bracketed lists were always read.
- Left-out facts are not taken as false: 16% (gripper), 26% (depot) and 39% (hanoi) of the masked facts are true.
- `answer_format: tolerant` (commit 80180b5bb), cluster config block `vllm_glm41v_think_tolerant`, pre-check rerun as CPU job 25874106 against the same server, full replies kept. GLM's small and large corpora stay unsubmitted until its rates are read.
- Gemma 4-12B large (25784019): blocksworld, depot, gripper, hanoi classified; npuzzle 437 of 14,198 images at about 67 per hour, 8.5 days for the rest against 4 d 11 h of server time. Awaiting the user's decision.
- Gemma n-puzzle, user's decision: 32 images in flight instead of 8, the images for sizes 10 to 100 first, no size dropped. Second client 25874595 submitted by the side chat "btw: Jobs", started 23:43. Measured: 170 images/hour (about 70 before); projected: sizes 10 to 100 around 23:00 on 25 Dec, all images on the morning of 28 Dec. Open: its n-puzzle arms start only when server 25784019 ends.

### 2026-12-25: GLM's tolerant pre-check, Gemma large

- GLM job 25874106 (strict -> tolerant, whole run each, mask / flip): blocksworld 29.7 / 10.7 -> 29.7 / 12.0%; depot 47.6 / 9.8 -> 6.8 / 10.6% (4 and 3 of 5 problems; two tolerant problems lost a frame to request timeouts); gripper 21.5 / 9.0 -> 7.7 / 8.0%; hanoi 34.8 / 19.8 -> 15.9 / 20.7%; npuzzle 81.5 / 15.4 -> 68.3 / 19.9%. The flips do not improve; no GLM corpus run submitted.
- Gemma 4-12B large: folds and test states done for blocksworld, depot, gripper, hanoi; the arms are running. Those four chains were released on 12-24 22:26 by someone other than this session.
- Npuzzle: a second client on the same server (25874595, not submitted by this session, running since 12-24 23:43) raised the rate from 67 to 155 images per hour: 900 of 14,198 at 02:00, about 3.6 days for the rest against 4 d 8 h of server time.
