# Image experiments: summary for Roni and Yarin, December 2026

Written 2026-12-05 from the working documents listed at the end. Every number
is copied from one of them; the tag after a table or sentence names it:

| Tag | Document |
|---|---|
| [T] | `docs/image-experiments-action-items.md` (tracker) |
| [W] | `docs/image-experiments-week1-plan.md`, section 5.3 |
| [SQ] | `docs/image-experiments-small-qwen.md` |
| [LQ] | `docs/image-experiments-large-qwen.md` |
| [R] | `docs/image-repetition-stats.md` |
| [OD] | `docs/object-detection-quality.md` |
| [TP] | `docs/qwen-throughput.md` |
| [Q4] | `docs/qwen4-precheck.md` |
| [GC] | `docs/image-experiments-gripper-carry-analysis.md` |
| [TS] | `docs/test-states-coverage.md` |

"Not in the sources" means no working document gives the figure. Where two
documents disagree, both figures are shown and section 9 lists the
disagreement.

Arms: PI-SAM; NPI-SAM (PI-SAM with a MILP repair loop); ROSAME; ROSAME+MILP
(these four learn from the VLM's trajectory); ROSAME-I 26 and ROSAME-I 26+MILP
(these two learn from the images).

---

## 1. The setup now in force

Fixed on 2026-12-04 [T].

| Item | Earlier runs | Now |
|---|---|---|
| VLM | gpt-5.2, no reasoning (some with medium reasoning) | Qwen3.8-27B, thinking on, temperature 0 |
| Image size | Original size and 64 px rows | Original size only, for the VLM and the pixel arms |
| Ground-truth states | Initial state only (some init+final) | Initial + final state only; the two endpoint frames are ground truth |
| Rates reported on | All frames, frame 0 included | Interior frames (all but the first and last) |
| One-shot example | First the trajectory's own frame 0, later one held-out example per domain (depot and gripper used their problem 9) | One fixed held-out example per corpus; depot and gripper get a rendered example |
| Problems per small corpus | 10, but 9 in depot and gripper (problem 9 was the example) | 10 in every domain |
| Repeated images | Every frame classified | Each distinct image classified once and reused (agreed with Roni) |
| Arms on the VLM trajectory | PI-SAM, NPI-SAM, ROSAME, ROSAME+MILP, CDPS | The same four, no CDPS; ROSAME+MILP fixes init and final in the MILP |
| Arms on the images | ROSAME-I 24 and 26, each with and without MILP | ROSAME-I 26 and ROSAME-I 26+MILP only |
| Pixel-arm budget | 600 s | 600 s per cell, epochs completed recorded |
| ROSAME on depot | Open question (drop unobserved actions?) | Reported as is |

Conclusions:

- One VLM, one GT setup, one example rule, ten problems everywhere: every
  domain is now run under the same conditions.
- Two points of the small run differ from the list above; see section 9,
  items 1 and 2 (all frames were sent to the VLM, one call per frame) [SQ].

Two defects found and fixed while preparing the corpora [SQ]:

- The held-out examples of blocksworld and npuzzle were pixel-identical to
  frames of their own corpora (6 and 3 frames). Both were replaced.
- The hanoi example turn was wrong in every earlier run under the held-out
  example: it scored every predicate 0, the true ones included. Fixed.
  **Earlier hanoi rates under that protocol are therefore not comparable with
  the new ones.**

---

## 2. VLM choice

### 2.1 Mask % / flip % on the same 331 frames

Five problems per domain, held-out example, frame 0 classified like every
frame. Flip is over unmasked atoms. [T] for the GPT columns, [W] and [T] for
Qwen3.8, [Q4] for Qwen4 (its run B, effort `high`).

| Domain | gpt-5.2, none | gpt-5.2, medium | gpt-5.4, none | GPT-5.6 Sol, none | GPT-5.6 Luna, none | GPT-5.6 Luna, medium | Qwen3.8-27B, thinking off | Qwen3.8-27B, thinking on | Qwen4-35B-A3B, thinking on |
|---|---|---|---|---|---|---|---|---|---|
| blocksworld | 0.1 / 0.3 | 0.0 / 0.1 | 0.0 / 0.4 | 0.0 / 0.0 | 0.2 / 1.1 | 0.0 / 0.3 | 1.0 / 0.6 | 0.0 / 0.3 | 0.14 / 1.70 |
| depot | 0.0 / 1.8 | 0.0 / 1.6 | 0.1 / 2.0 | 0.0 / 1.8 | 0.0 / 4.8 | 0.0 / 2.5 | 0.0 / 3.6 | 0.0 / 2.1 | 0.0 / 2.09 |
| gripper | 3.4 / 5.4 | 5.9 / 0.6 | 0.4 / 6.6 | 0.0 / 0.2 | 1.5 / 5.4 | 0.0 / 0.4 | 0.0 / 4.6 | 0.0 / 0.0 | 0.0 / 2.86 |
| hanoi | 5.2 / 6.0 | 2.8 / 1.0 | 0.1 / 6.7 | 0.0 / 4.4 | 10.1 / 8.0 | 0.3 / 0.8 | 2.6 / 10.8 | 0.6 / 4.3 | 0.59 / 0.10 |
| npuzzle | 0.2 / 0.6 | 0.0 / 0.1 | 8.1 / 0.1 | 0.0 / 0.0 | 0.6 / 1.0 | 0.0 / 0.5 | 22.6 / 3.8 | 0.0 / 0.0 | 0.0 / 0.11 |

Caveats:

- With reasoning the OpenAI API accepts only temperature 1, so those two
  columns are one non-deterministic run each [T].
- The hanoi row was measured with the broken example turn (section 1) for
  every model except possibly Qwen4 (section 9, item 5).
- Qwen3.8 thinking on was rerun three times on 2026-12-04 on the same frames:
  blocksworld flip 0.0 to 0.19, hanoi mask 0.0 to 1.79 and flip 1.33 to 2.48;
  depot, gripper and npuzzle reproduce [TP]. Its hanoi output is not
  reproducible at temperature 0 when requests are batched differently.
- Qwen4 runs A and C: depot 2.05 and 2.41, gripper 2.81 and 2.43, hanoi 0.46
  and 0.13, npuzzle 0.11 and 0.06, blocksworld 1.18 (run C) flip % [Q4].

### 2.2 The gripper hand-swap check

True `carry` facts read correctly, of the 46 in the five gripper problems
[T], [Q4].

| Model | Read correctly of 46 | What happens to the rest |
|---|---|---|
| gpt-5.2, none | not in the sources for these 46 (on the 9-problem corpus: 5 of 84 [GC]) | on the 9-problem corpus: 43 other hand, 24 false, 12 masked [GC] |
| gpt-5.2, medium | 22 | 22 masked, 2 other hand |
| gpt-5.4, none | 5 | 36 other hand |
| GPT-5.6 Sol, none | 45 | |
| GPT-5.6 Luna, none | 4 | 19 other hand, 23 false |
| GPT-5.6 Luna, medium | 44 | 2 other hand |
| Qwen3.8-27B, thinking off | 24 | |
| Qwen3.8-27B, thinking on | 46 | |
| Qwen4-35B-A3B, thinking on | 27 / 30 / 28 (runs A / B / C) | run B: the 16 misses are read false and 16 false `carry` facts are read true (ball in the other gripper) |

Why it matters [GC]: on gripper the gpt-5.2 trajectories without reasoning
have a lower overall flip rate than a simulated cell (5.8% against 9.4%), yet
no symbolic arm solves a test problem on them, while NPI-SAM solves every
problem on the simulated cell. The errors are not random: they sit on the
true `carry` facts and half are the same mistake (ball in the other hand).

### 2.3 Prices and cost

Prices per million tokens, input / output; cached input is 10% of input; the
OpenAI batch tier is half price; Bedrock has no batch tier for these models
[T].

| Model | OpenAI direct | Bedrock | Cost of the 331 frames | Large corpora, every frame, no reasoning | Large corpora, each distinct image once, no reasoning |
|---|---|---|---|---|---|
| gpt-5.2 | $1.75 / $14 | not offered | none: not in the sources; medium: $8.71 | ~$3,065 | ~$690 |
| gpt-5.4 | $2.50 / $15 | $2.75 / $16.50 | $5.44 | ~$3,450 (OpenAI), ~$4,490 (Bedrock, no caching) | ~$780 / ~$860 |
| GPT-5.6 Sol | $4.00 / $20 (promotional until 2026-11-30) | $4.00-4.40 / $20-22 | $8.48 | ~$4,770-5,250 | ~$1,080-1,190 |
| GPT-5.6 Terra (not run) | $2.00 / $12 | $2.00-2.20 / $12.00-13.20 | not run | ~$2,760-3,030 | ~$620-690 |
| GPT-5.6 Luna | $0.20 / $1.20 | $0.20-0.22 / $1.20-1.32 | none: $0.45; medium: $0.52 | ~$275-305 | ~$60-70 |
| Qwen3.8-27B | cluster GPU | | GPU time | 232 GPU-hours [TP] | 46 GPU-hours [TP] |
| Qwen4-35B-A3B | cluster GPU | | GPU time | not in the sources | not in the sources |

- The large-corpora dollar columns are extrapolated from gpt-5.2 token
  volumes; depot, gripper and npuzzle are extrapolated from the small corpora
  [T]. A second estimate, from the measured per-call cost of the 331 frames,
  gives classify-once at ~$810 (gpt-5.2 medium), ~$58 (Luna medium) and ~$980
  (Sol none) [T]. The two Sol figures differ (section 9, item 7).
- Reasoning costs x1.2 per call for Luna (same frames). For gpt-5.2 the
  sources give two sets of multipliers (section 9, item 8) [T].
- Spent on these pre-checks: about $14.50 (2026-11-26), about $2.70 (reasoning
  probe), $9.23 (2026-12-04) [T].

### 2.4 Speed

Seconds per frame, blocksworld / depot / gripper / hanoi / npuzzle.

| Model | Condition | Seconds per frame | Source |
|---|---|---|---|
| gpt-5.2, none | one call per domain task | 3.6 / 8.2 / 4.6 / 6.1 / 27.0 | [W] |
| gpt-5.2, medium | four calls in flight | 7-24 (34 on npuzzle) | [T] |
| gpt-5.4, none | four calls in flight | 2-6 (19 on npuzzle) | [T] |
| GPT-5.6 Sol, none | four calls in flight | 2-4 (13) | [T] |
| GPT-5.6 Luna, none / medium | four calls in flight | 2-5 (17) / 4-10 (19) | [T] |
| Qwen3.8-27B, thinking off | five tasks sharing one 48 GB card | 9.5 / 25.2 / 15.5 / 20.7 / 143 | [W] |
| Qwen3.8-27B, thinking on | five tasks sharing one 48 GB card | 28.1 / 72.9 / 41.6 / 79.7 / 131 | [W] |
| Qwen4-35B-A3B, thinking on | five tasks sharing one 48 GB card | 6.3 / 36 / 27 / 34 / 39 | [Q4] |

Qwen3.8 thinking on, frames per hour on one card with the server's 32
sequences kept full: 2,074 / 750 / 1,658 / 770 / 323 [TP]. Throughput follows
the number of calls in flight (full is 1.6 to 3 times the 8-in-flight level),
and cost per frame is output tokens (about 760 per blocksworld frame, 3,860
per npuzzle frame) [TP].

### 2.5 Why Qwen3.8-27B with thinking on

- It is the only model with zero `carry` errors on gripper (46 of 46) and it
  is exact on npuzzle; its flip rate is at or below gpt-5.2's in every domain
  except depot (2.1 against 1.8; section 9, item 13) and it masks almost
  nothing [W], [T].
- GPT-5.6 Sol without reasoning is the closest (45 of 46; exact on blocksworld
  and npuzzle) but costs about $1,000 for classify-once on the large corpora
  [T]. Luna with medium reasoning is close on gripper (44 of 46) and cheap,
  but non-deterministic (temperature 1) [T].
- Qwen costs GPU time on the cluster, not dollars, and runs at temperature 0.
- Qwen4-35B-A3B is 1.1 to 3.6 times faster but worse where it matters:
  gripper `carry` 27 to 30 of 46 and 2.4 to 2.9% flips, blocksworld 1.2 to
  1.7% flips, npuzzle no longer exact. Its highest effort and the model
  card's sampling settings do not fix gripper. It also needs a nightly vLLM
  build and a client workaround. Recommendation of that check: keep
  Qwen3.8-27B [Q4].
- The price is speed: 5 to 13 times gpt-5.2's time per frame on one shared
  card [W].

---

## 3. Rates of the chosen model on the 10-problem small corpora

Qwen3.8-27B thinking on, interior frames, against the corpus ground truth
[SQ].

| Domain | Interior frames | Atoms | Mask | Flip | Worst predicate (flip rate; false positives / false negatives) |
|---|---|---|---|---|---|
| blocksworld | 47 | 1,591 | 0.00% | 0.13% | `on` (0.22%; 0 / 2) |
| depot | 79 | 4,108 | 0.00% | 2.78% | `clear` (8.48%; 64 / 3) |
| gripper | 110 | 3,080 | 0.00% | 0.00% | none |
| hanoi | 74 | 4,662 | 0.00% | 0.82% | `clear-disc` (2.36%; 4 / 3) |
| npuzzle | 63 | 10,206 | 0.00% | 0.15% | `neighbor` (0.29%; 13 / 2), static |

Conclusions:

- Nothing is masked: the model never answered "uncertain". All its errors are
  flips, which a learner has to repair.
- Gripper is exact: 92 of 92 true `carry` facts read correctly, no false
  positive among 1,320 `carry` atoms.
- Depot is the noisy domain. Besides `clear` (almost all false positives, as
  with gpt-5.2: 5.8% on the old corpus [T]): `in-truck` 8.44% (20 of 90 true
  facts read false), `on` 3.66% (26 false positives), `at` 0.21%.
- Hanoi: every predicate has some flips (0.51% to 2.36%).

Classification cost [SQ]: 473 frames, one call per frame, about 37 minutes of
one RTX 6000 Ada with the five domains sharing the card; 50 of 50 problems
classified, no failed or unparsed reply.

---

## 4. The two questions from the meeting

### 4.1 Why does PI-SAM succeed where ROSAME fails on depot?

Answer [T]: the action `stack` never occurs in the small depot corpus.

- PI-SAM leaves an unobserved action out of its model.
- ROSAME emits its untrained schema for it (no preconditions, eleven add
  effects). The planner uses it in every plan, and every plan is invalid.
- The VLM is not the cause: on clean simulated depot data ROSAME solves 0%
  and PI-SAM 100%.
- ROSAME+MILP's high score on image data is not a fix: on clean simulated
  data it solves 40%.
- In the large depot corpus 1,881 of 2,500 plans use `stack`.

Still true in the new run: ROSAME 0%, PI-SAM 100%, ROSAME+MILP 100% on depot
(section 5). Decided: ROSAME on depot is reported as is [T].

### 4.2 Why is npuzzle slow for the MILP arms?

Answer [T]: grounding size, not solver difficulty. Every solve in every domain
ended optimal, far from its time limit, and solve time is linear in the
encoding size.

| | blocksworld | depot | gripper | hanoi | npuzzle |
|---|---|---|---|---|---|
| Grounded propositions | 36 | 49 | 28 | 55 | 153 |
| Grounded actions | 50 | 122 | 50 | 120 | 576 |
| NPI-SAM, seconds per solve | 0.21 | 0.41 | 0.29 | 0.56 | 1.31 |
| ROSAME-I 26 without MILP, seconds per epoch | 0.11 | 0.25 | 0.11 | 0.25 | 1.13 |

Symbolic ROSAME+MILP is fast on npuzzle only because it stops after one solve
[T]. These timings are from the earlier runs (measured 2026-11-20).

---

## 5. Small-corpora results, all six arms

Qwen3.8-27B thinking on, init+final, 10 problems per domain, 5 folds (8
training / 2 test problems), training sizes 3 to 8, 30 cells per domain, one
seed [SQ].

### 5.1 Share of test problems solved

Mean over the 30 cells (in brackets: the 5 cells of training size 8) [SQ].

| Arm | blocksworld | depot | gripper | hanoi | npuzzle |
|---|---|---|---|---|---|
| PI-SAM | 100% (100%) | 100% (100%) | 100% (100%) | 60% (20%) | 100% (100%) |
| NPI-SAM | 100% (100%) | 100% (100%) | 100% (100%) | 100% (100%) | 100% (100%) |
| ROSAME | 80% (80%) | 0% (0%) | 100% (100%) | 90% (100%) | 100% (100%) |
| ROSAME+MILP | 100% (100%) | 100% (100%) | 100% (100%) | 97% (100%) | 100% (100%) |
| ROSAME-I 26 | 28% (10%) | 0% (0%), 70% size | 0% (0%), 70% size | 53% (100%) | 48% (60%) |
| ROSAME-I 26+MILP | 72% (70%) | 0% (0%), 70% size | 0% (0%), 70% size | 45% (50%) | 0% (0%) |

Conclusions:

- NPI-SAM is the only arm that solves everything in all five domains.
- PI-SAM without repair fails on hanoi only (60%, and 20% at the largest
  size); the MILP repair brings it to 100%. The sources do not explain the
  hanoi drop.
- On the VLM trajectory the MILP helps ROSAME everywhere it was not already at
  100% (blocksworld, depot, hanoi).
- The pixel arms are far behind the arms on the VLM trajectory, under the
  caveats below.

### 5.2 Model precision / recall against the reference domain

Mean over cells [SQ].

| Arm | blocksworld | depot | gripper | hanoi | npuzzle |
|---|---|---|---|---|---|
| PI-SAM | 0.94 / 1.00 | 0.89 / 0.84 | 0.92 / 1.00 | 0.70 / 0.95 | 0.78 / 1.00 |
| NPI-SAM | 0.94 / 1.00 | 0.92 / 0.83 | 0.92 / 1.00 | 0.73 / 1.00 | 0.78 / 1.00 |
| ROSAME | 0.98 / 1.00 | 0.85 / 0.90 | 1.00 / 1.00 | 0.83 / 1.00 | 0.88 / 1.00 |
| ROSAME+MILP | 1.00 / 1.00 | 0.79 / 0.84 | 1.00 / 1.00 | 0.84 / 1.00 | 0.88 / 1.00 |
| ROSAME-I 26 | 0.76 / 0.53 | 0.56 / 0.62 | 0.78 / 0.54 | 0.78 / 0.78 | 0.70 / 0.46 |
| ROSAME-I 26+MILP | 0.93 / 0.84 | 0.74 / 0.58 | 1.00 / 0.70 | 0.79 / 0.79 | 0.95 / 0.29 |

Predictive metrics (applicability and effects precision / recall) are in [SQ]
per domain, under both test-state rules; they are not repeated here.

### 5.3 Caveats on the pixel arms

Epochs completed in 600 s, of the 5,000 asked for (min / median / max over 30
runs), and models flagged degenerate (empty effects) [SQ].

| Domain | Image size, card | ROSAME-I 26 epochs | Degenerate | ROSAME-I 26+MILP epochs | Degenerate |
|---|---|---|---|---|---|
| blocksworld | original 480x480, 48 GB Ada | 1,599 / 2,477 / 4,258 | 0 | 1,058 / 1,338 / 1,954 | 0 |
| depot | 70% (560x420), 48 GB Ada | 1,191 / 1,562 / 2,338 | 0 | 634 / 728 / 888 | 0 |
| gripper | 70% (560x420), 48 GB Ada | 928 / 1,588 / 2,887 | 1 | 622 / 846 / 1,191 | 0 |
| hanoi | original 630x224, RTX 4090 | 1,571 / 1,834 / 2,138 | 2 | 596 / 640 / 680 | 0 |
| npuzzle | original 187x187, RTX 4090 | 515 / 532 / 545 | 11 | 235 / 248 / 257 | 0 |

- **600 s budget.** Every one of the 300 pixel runs was stopped by the clock;
  none reached 5,000 epochs. Npuzzle is the extreme: a median of 532 epochs
  without MILP and 248 with it.
- **Depot and gripper at 70% size.** At original size (800x600) they need the
  96 GB cards (gripper peaks at 52 to 65 GB); those arrays are still queued
  (scheduler estimate 2026-12-06 15:55). The 70% runs were a stopgap decided
  on 2026-12-04, so they do not follow the "original size" rule.
- **Degenerate models.** 14 ROSAME-I 26 models have empty effects (npuzzle 11,
  hanoi 2, gripper 1). They are scored as they are.
- **One seed** per cell.
- **Different cards.** Epochs in 600 s depend on the card; domains ran on
  different cards.
- **Explanations of the two odd MILP results are from the earlier runs and
  were inferred from logs, not tested** [T]: gripper, the solver returns a
  reduced model that the two fixed endpoint states do not contradict;
  npuzzle, the solver's model is nearly right but 600 s leaves too few
  training steps for the network to absorb it, and the emitted model is the
  network's.

### 5.4 Test states (predictive metrics only)

The folds were frozen under the old test-state rule, under which npuzzle fold
1 has no test state (6 of 30 cells undefined for every arm). All 900 rows were
re-scored under the new rule (`min_distinct`: a short walk continues past the
goal); every row is then defined. The dashboard shows the new scoring; only
the predictive fields differ between the two [SQ], [TS]. Solve rates and
precision / recall above are not affected.

### 5.5 Rerun with 5,000 epochs and no time limit

Purpose: check that the pixel arms' failures (depot and gripper at 0%, npuzzle
with MILP at 0%) are not an artefact of the 600 s clock, and measure how long
5,000 epochs take [SQ].

Same folds, inputs and image sizes as the 600 s rows, one seed, 300 runs.
Submitted 2026-12-05 11:08. Estimate written at 12:05: everything by about
14:00 to 20:00 on 2026-12-06.

Only fact available so far [SQ]: the first rows (depot sizes 3 and 4, hanoi
sizes 3 to 6, fold 0) completed 5,000 epochs each in 1,434 to 1,658 s.

> **PLACEHOLDER: results of the 5,000-epoch rerun.**
> Not in the source document as of 2026-12-05. To fill in when
> `docs/image-experiments-small-qwen.md` has them: solved share per domain
> for both arms beside the 600 s figures of 5.1, time for 5,000 epochs per
> domain (unshared fold-0 runs only), degenerate models.

> **PLACEHOLDER: depot and gripper at original size (600 s).**
> Arrays 25130910 and 25130881 are queued for the 96 GB cards. Not run yet.

---

## 6. Image repetition, caching, and object detection

### 6.1 How often an image repeats (large corpora, 2,500 trajectories each)

Interior frames; an image is identified by the hash of its file [R].

| Domain | Interior frames | Distinct images | Calls saved by a cache | Median repeats of an image | Median trajectories holding an image |
|---|---|---|---|---|---|
| blocksworld | 26,425 | 865 | 96.7% | 29 | 16 |
| depot | 37,579 | 342 | 99.1% | 111 | 74 |
| gripper | 36,428 | 1,856 | 94.9% | 18 | 13 |
| hanoi | 34,920 | 81 | 99.8% | 446 | 263 |
| npuzzle | 32,828 | 14,198 | 56.8% | 2 | 1 |
| Total | 168,180 | 17,342 | 89.7% | | |

Conclusions:

- Classifying each distinct image once removes 89.7% of the VLM calls; 97.7%
  without npuzzle.
- Npuzzle is the exception: 43% of its interior images occur once, and it
  holds 82% of all distinct images.
- The other side of caching: one wrong classification is repeated in every
  trajectory that holds the image (last column).
- The saving grows with the training size. At 100 training problems per fold
  it is 84% / 95% / 74% / 99% / 45% (blocksworld / depot / gripper / hanoi /
  npuzzle).
- Equal images mean equal states in four domains. In depot five images each
  stand for two states that differ only in `(clear pile1)` / `(clear pile2)`,
  because the source `problem0` does not list them in its initial state;
  four interior frames of 37,579 are affected. Not fixed.

The classification cache is implemented (off by default, switched on in the
config; keyed on the image content and the full classifier configuration) and
merged (PR #9) [T]. The small run did not use it (section 9, item 2).

### 6.2 Object detection

What the classifier is actually given [OD]:

- In every image run so far, the fluent classifier was given the **true object
  list of the problem**. The "detector" never calls the VLM; it returns the
  objects declared in the problem file. This holds for all five domains.
- So object detection has contributed no error to any reported result, and no
  object-detection call is made or paid for.

Quality when the detector is switched on for real (one call per problem,
frame 0, no example) [OD]:

| Domain | gpt-5.2: exact problems | gpt-5.2: recall | Qwen3.8-27B thinking on: exact problems | Qwen3.8: recall |
|---|---|---|---|---|
| blocksworld | 10/10 | 1.000 | 10/10 | 1.000 |
| depot | 9/9 | 1.000 | 10/10 | 1.000 |
| gripper | 9/9 | 1.000 | 10/10 | 1.000 |
| hanoi | 7/10 | 0.957 | 10/10 | 1.000 |
| npuzzle | 10/10 | 1.000 | 10/10 | 1.000 |

- Precision is 1.000 everywhere: neither model invents or mistypes an object.
- gpt-5.2 misses the fourth disc in 3 of 10 hanoi problems (4 of 10 with the
  3-disc example). Qwen3.8 is exact in all 50 problems.
- Limit: within a domain the problems have almost the same objects, so this
  does not show the detector generalises to other object counts.
- A missed object would be silent: its fluents are absent, hence read as
  false (not masked) in every interior frame.
- For the paper: either say the object list is taken from the problem, or
  switch the detector on. The write-up recommends the first.

---

## 7. Large corpora: time, cost, and where the run stands

### 7.1 Size of the job

Problems and frames per training size (five folds, union; all frames) [T],
[R].

| Training size | Problems | blocksworld | depot | gripper | hanoi | npuzzle |
|---|---|---|---|---|---|---|
| 10 | 50 | 632 | 855 | 816 | 839 | 761 |
| 50 | 238 | 2,996 | 4,047 | 3,895 | 3,845 | 3,533 |
| 100 | 450 | 5,670 | 7,640 | 7,378 | 7,226 | 6,811 |
| 500 | 1,697 | 21,335 | 28,896 | 28,068 | 27,049 | 25,666 |
| 2,000 | 2,500 | 31,425 | 42,579 | 41,428 | 39,920 | 37,828 |

### 7.2 Time with Qwen3.8-27B thinking on, one 48 GB card

Estimated from the measured frames per hour of section 2.4 [TP].

| Domain | Distinct interior images | GPU-hours, each distinct image once | Interior frames | GPU-hours, every interior frame |
|---|---|---|---|---|
| blocksworld | 865 | 0.4 | 26,425 | 12.7 |
| depot | 342 | 0.5 | 37,579 | 50.1 |
| gripper | 1,856 | 1.1 | 36,428 | 22.0 |
| hanoi | 81 | 0.1 | 34,920 | 45.4 |
| npuzzle | 14,198 | 44.0 | 32,828 | 101.6 |
| Total | 17,342 | 46.1 | 168,180 | 231.8 |

Conclusions:

- With the cache, four domains cost 2.1 GPU-hours together and npuzzle costs
  44. Npuzzle decides the total.
- The npuzzle figure is uncertain by about ±25% (33 to 55 GPU-hours) [TP].
- The estimate assumes large-corpus frames cost what the pre-check frames
  cost (not checked), 32 calls kept in flight, and no preemption [TP].
- The earlier "420 GPU-hours" figure is not supported (section 9, item 3).

Dollar alternatives for the same job: section 2.3 (for gpt-5.2 without
reasoning: about $3,000 for every frame, about $630 to $690 for each distinct
image once, about $600 of it npuzzle [T]).

### 7.3 Where the run stands (2026-12-05 19:10) [LQ]

- Stage 1 is blocksworld, depot, gripper and hanoi. Npuzzle is stage 2:
  prepared, not classified.
- Done: held-out examples checked against every corpus frame and GT state (a
  new 5-ball gripper example, because the 6-ball one is 58 frames of the large
  corpus); five corpora staged (2,500 problems each, no inferred file);
  tooling for a flat-queue cache warm-up and one CPU task per (domain, fold,
  training size); code deployed to the cluster.
- Arms in the run config: PI-SAM, NPI-SAM, ROSAME, ROSAME+MILP. Training sizes
  10, 50, 100, 500, 2,000. **No pixel arm is listed** for the large corpora.
- Not started: classification. The serving job is queued behind the 5,000-epoch
  ROSAME-I reruns, which hold all 7 GPUs the account may use.
- Estimate: 8 to 19 hours after the server starts; results on 2026-12-06
  afternoon if it starts tonight, around midday 2026-12-07 otherwise.
- No result exists yet.

---

## 8. Open points and decisions still needed

Decisions:

| # | Decision | Whose | Status |
|---|---|---|---|
| 1 | Go or no-go for the large run, and up to which training size (tracker D6) | Roni | Open in the tracker; stage 1 has been prepared and its server is queued |
| 2 | Npuzzle on the large corpora: about 44 GPU-hours (33 to 55) for classify-once | Roni / Shaked | Open; it is stage 2 |
| 3 | Pixel arms on the large corpora | Roni / Shaked | Not planned in stage 1. The ROSAME-I 26 data loader holds a whole corpus in RAM and will not scale as is [T] |
| 4 | Pixel-arm budget for the reported rows: 600 s or 5,000 epochs | Roni / Shaked | The tracker closed it at 600 s; the 5,000-epoch rerun reopens it |
| 5 | Depot and gripper pixel rows: report 70% size, or wait for original size | Shaked | Original-size arrays queued |
| 6 | Paper wording on object detection (object list taken from the problem) | Roni | Open |
| 7 | Paid pilot on the large corpora (tracker D3) | Shaked | Open in the tracker; it concerned the paid GPT models, so the Qwen choice probably makes it moot (my reading, not stated in the sources) |

Pending work:

- 5,000-epoch rerun of both pixel arms (estimate 2026-12-06) and the
  original-size depot and gripper rows (estimate 2026-12-06 15:55).
- Large run, stage 1: classification, folds, arms, dashboard.
- Simulated columns beside the image rates (tracker step 1.6): no document
  holds them yet.

Known weaknesses:

- One seed per cell in every pixel row.
- Qwen3.8's hanoi output is not reproducible at temperature 0 across batching
  conditions (flip 1.3 to 2.5% in three reruns) [TP]; one hanoi run is not a
  stable estimate.
- PI-SAM on hanoi: 60%, falling to 20% at the largest training size. Not
  explained in the sources.
- The explanations of the two odd ROSAME-I+MILP results are inferred from
  logs of the earlier runs, not tested.
- Hanoi and npuzzle have few test states even under the new rule (21 to 26 and
  29 to 39 per fold, against 108 to 350 on depot and gripper) [SQ]; the added
  states come from random actions past the goal [TS].
- Depot `problem0` of the large corpus: ground truth of `clear pile` disagrees
  with the same picture elsewhere in four interior frames [R].
- The earlier gpt-5.2 small image experiments were re-scored under the new
  test-state rule into a separate tree, not merged (session note
  `test-states-coverage.md`).

Housekeeping [Q4], [SQ]:

- A Qwen4 server (job 25140290) is left running and holds one of the 7 GPU
  slots until 2026-12-07 10:08.
- The cluster home directory is close to its quota (41 GB of Qwen4 weights can
  be deleted).
- One test fails on the branch
  (`test_the_large_image_config_keeps_the_large_sweep_settings`); not caused
  by this work, not fixed.

---

## 9. Where the sources disagree

1. **Endpoint frames.** The setup says the two endpoint frames are not
   classified [T]. In the small run every frame was sent to the VLM (473
   frames = 473 calls, and endpoint-frame rates are reported) [SQ]. Fold
   preparation writes the endpoint states from ground truth either way.
2. **Classify once.** The setup says each distinct image is classified once
   [T]. The small run made one call per frame [SQ]; the cache was merged the
   same evening [T].
3. **Qwen GPU-hours for the large corpora.** [T] (2026-11): about 420
   GPU-hours with thinking on for all frames. [TP] (measured 2026-12-04): 232
   for every interior frame, 46 for each distinct image once, and it states
   the 420 figure is not supported. This summary uses [TP].
4. **Qwen3.8 thinking on, hanoi and blocksworld rates on the 331 frames.**
   [W]: hanoi 0.6 / 4.3, blocksworld 0.0 / 0.3. [TP] reruns: hanoi mask 0.0 to
   1.79, flip 1.33 to 2.48; blocksworld flip 0.0 to 0.19. Section 2.1 shows
   [W] in the table and the reruns below it. On the 10-problem corpus, after
   the example fix, hanoi is 0.82% on interior frames [SQ].
5. **Is Qwen4's hanoi advantage real?** [Q4] reports Qwen4 better on hanoi
   (0.1 to 0.5% against 1.3 to 4.3%). The Qwen3.8 figures were measured with
   the broken hanoi example turn [SQ]. [Q4] lists hanoi input tokens per call
   as 2,495 for Qwen4 against 2,810 for Qwen3.8 while the other four domains
   differ by about 15 tokens, which suggests the Qwen4 runs used the fixed
   example. This is my inference; neither document says which example turn
   Qwen4 saw.
6. **gpt-5.2 cost of the large corpora** [T], two tables: depot ~$420 against
   ~$470, npuzzle ~$1,500 against ~$1,525, total ~$3,000 against ~$3,065;
   classify-once ~$630 against ~$690. The tracker notes the depot difference
   is rounding of the per-frame cost ($0.0110 against ~$0.010).
7. **GPT-5.6 Sol, classify-once on the large corpora** [T]: ~$980 from the
   measured per-call cost of the 331 frames, ~$1,080 to $1,190 from gpt-5.2
   token volumes at Sol's prices.
8. **Cost of reasoning for gpt-5.2** [T]: the 10-frame probe gives x1.6 /
   x2.8 / x1.2 (blocksworld / gripper / npuzzle); the 331-frame run gives
   x1.2 / x3.0 / x1.2.
9. **Stale statements inside the tracker** [T]: the Bedrock paragraph says
   gpt-5.4 "has not been run" (it was, step 1.7); "Status at a glance" and
   "Next steps" predate the 2026-12-04 setup. [OD]'s short version says the
   Qwen detection numbers are still to be run; its section 3 has them.
10. **Hanoi frame size**: 630x224 [SQ] against 630x225 [LQ].
11. **Epochs in 600 s on blocksworld.** [T] says that in the earlier runs
    ROSAME-I 26 without MILP reached 5,000 epochs on blocksworld (0.11 s per
    epoch); in the new run its maximum is 4,258 and its median 2,477 [SQ].
    Different corpora (10 problems, new folds) and cards; the sources do not
    reconcile the two.
12. **GPU slots.** [SQ] reports 7 pixel tasks running beside another
    session's server, and later that the limit is 7 GPUs per user in all.
13. **Qwen3.8 against gpt-5.2 on depot.** [W] says thinking-on Qwen3.8 is "at
    or below gpt-5.2's flip rate on every domain"; its own table has depot at
    0.021 for Qwen against 0.018 for gpt-5.2.

---

## Source documents

- `docs/image-experiments-action-items.md`: tracker, decisions, prices, GPT pre-checks, answers to the two questions.
- `docs/image-experiments-week1-plan.md`, section 5.3: gpt-5.2 and Qwen3.8 on the 331 frames under three example protocols.
- `docs/image-experiments-small-qwen.md`: the 10-problem small corpora with Qwen3.8-27B thinking on; rates, six arms, 5,000-epoch rerun plan.
- `docs/image-experiments-large-qwen.md`: the large-corpora run, stage 1 (preparation and plan only so far).
- `docs/image-repetition-stats.md`: image repetition in the large corpora.
- `docs/object-detection-quality.md`: what the classifier is given; detector quality.
- `docs/qwen-throughput.md`: Qwen3.8 throughput and time estimates.
- `docs/qwen4-precheck.md`: Qwen4-35B-A3B against Qwen3.8-27B.
- `docs/image-experiments-gripper-carry-analysis.md`: the gripper `carry` analysis.
- `docs/test-states-coverage.md`: the test-state rule and its effect.
- Session notes outside the repo (`object-detection-quality.md`, `qwen4-precheck.md`, `test-states-coverage.md`): used only for the re-score status in section 8.
