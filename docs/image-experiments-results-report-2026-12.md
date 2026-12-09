# Image experiments: results report, December 2026

Qwen3.8-27B (thinking on) as the VLM, init + final ground truth. Small corpora
(10 problems per domain) and the finished part of the large corpora (2,500
problems per domain).

## How to read this report

- **Every number in a results table (sections 3 to 7) is computed from the
  `fold_result.json` rows** by `benchmark/image_results_report.py`. Nothing in
  those tables is copied from another document. Snapshot of the result files:
  2026-12-09 17:33.
- Text that is not in the result files (setup, classification rates, timings
  of the classification, failures, queue state) is taken from the working
  documents and tagged with its source:

| Tag | Document |
|---|---|
| [T] | `docs/image-experiments-action-items.md` |
| [SQ] | `docs/image-experiments-small-qwen.md` |
| [SIM] | `docs/image-experiments-small-qwen-simulated.md` |
| [LQ] | `docs/image-experiments-large-qwen.md` |
| [LP] | `docs/image-experiments-large-qwen-pixel.md` |
| [R] | `docs/image-repetition-stats.md` |
| [OD] | `docs/object-detection-quality.md` |
| [TP] | `docs/qwen-throughput.md` |
| [Q4] | `docs/qwen4-precheck.md` |

- **Values.** All metrics are ratios between 0 and 1, mean over cells. A cell
  is one (fold, training size). "Solved" and "false plans" are shares of the
  cell's test problems; precision and recall compare the learned model with
  the reference domain; "app." and "eff." are the predictive applicability and
  effect metrics on the fold's test states.
- **Undefined predictive values.** A row whose predictive values are undefined
  because its fold has no test states is left out of the mean; any other
  undefined predictive value counts as 0. The column "Pred. undefined" gives
  both counts for every group.
- **Partly finished groups are not averaged.** A group that lacks cells shows
  its count ("4 of 5 (partial)") and the range of the solved share, no mean.
- **Arms.** PI-SAM, NPI-SAM (PI-SAM with the MILP repair loop), ROSAME and
  ROSAME+MILP learn from the VLM's trajectory. ROSAME-I 26 and ROSAME-I
  26+MILP learn from the images.

---

## 1. Setup in force

Fixed on 2026-12-04 [T].

| Item | Value |
|---|---|
| VLM | Qwen3.8-27B, thinking on, temperature 0 |
| Image size | Original size, for the VLM and for the pixel arms |
| Ground truth | Initial and final state of every training trajectory; rates are reported on interior frames |
| One-shot example | One fixed held-out example per corpus, not a frame or state of the corpus |
| Repeated images | Each distinct image is classified once and the answer reused |
| Small corpora | 10 problems per domain, 5 folds (8 training / 2 test problems), training sizes 3 to 8: 30 cells per domain [SQ] |
| Large corpora | 2,500 problems per domain, 5 folds (2,000 training / 500 test problems), training sizes 10, 50, 100, 500, 2,000: 25 cells per domain [LQ] |
| Arms on the VLM trajectory | PI-SAM, NPI-SAM, ROSAME, ROSAME+MILP (init and final fixed in the MILP) |
| Arms on the images | ROSAME-I 26, ROSAME-I 26+MILP. No ROSAME-I 24, no CDPS |
| Budgets | Small: 600 s per cell. Large: 3,600 s per arm [LQ]. ROSAME-I 26 also run for 5,000 epochs with no time limit [SQ], [LP] |
| Test states | Rule `min_distinct` (a short walk continues past the goal) [SQ], [LQ] |

Conclusions:

- All five domains run under one VLM, one ground-truth setup and one example
  rule.
- The 5,000-epoch ROSAME-I rows and the 70%-size depot and gripper rows are
  additions to the setup, shown as separate versions and never mixed with the
  600 s original-size rows.

---

## 2. Classification quality of the VLM

Not in `fold_result.json`; copied from [SQ] (small) and [LQ] (large).
Interior frames, against the corpus ground truth.

### Small corpora (10 problems per domain) [SQ]

| Domain | Frames = VLM calls | Distinct images (all frames) | Interior frames | Atoms | Mask | Flip | Worst predicate (flip; false positives / false negatives) |
|---|---|---|---|---|---|---|---|
| blocksworld | 67 | 34 | 47 | 1,591 | 0.00% | 0.13% | `on` 0.22% (0 / 2) |
| depot | 99 | 62 | 79 | 4,108 | 0.00% | 2.78% | `clear` 8.48% (64 / 3) |
| gripper | 130 | 71 | 110 | 3,080 | 0.00% | 0.00% | none |
| hanoi | 94 | 24 | 74 | 4,662 | 0.00% | 0.82% | `clear-disc` 2.36% (4 / 3) |
| npuzzle | 83 | 32 | 63 | 10,206 | 0.00% | 0.15% | `neighbor` 0.29% (13 / 2) |

### Large corpora (2,500 problems per domain) [LQ]

| Domain | Interior frames | Distinct interior images = VLM calls used | Atoms | Mask | Flip | Worst predicate (flip; false positives / false negatives) |
|---|---|---|---|---|---|---|
| blocksworld | 26,425 | 865 (plus 2,577 discarded calls of a first pass) | 1,083,425 | 0.014% | 0.48% | `on` 0.78% (23 / 5,143) |
| depot | 37,579 | 342 | 1,954,108 | 0 | 3.30% | `clear` 15.46% (14,906 / 43,193) |
| gripper | 36,428 | 1,856 | 1,019,984 | 0 | 0.024% | `free` 0.077% (28 / 28) |
| hanoi | 34,920 | 81 | 2,199,960 | 0 | 0.91% | `smaller-disc` 1.79% (4,998 / 4,998) |
| npuzzle | 32,828 | 14,198 | 5,318,136 | 0.006% | 0.005% | `neighbor` 0.007% (22 / 155) |

Conclusions:

- The VLM masks almost nothing; its errors are flips. Gripper and npuzzle are
  nearly exact, depot is the noisy domain in both corpora (2.78% and 3.30%).
- Depot's `clear` is worse on the large corpus (15.46% against 8.48%) and the
  errors changed side: 43,193 of 127,554 true `clear` facts are read false
  [LQ].
- On the large corpora each distinct image was sent once: 17,342 calls for
  168,180 interior frames. On the small corpora every frame was sent (473
  calls), endpoint frames included; the cache was not yet in use [SQ].
- With one answer per image an error repeats in every frame that shows the
  image: hanoi's 20,000 flipped atoms come from 81 answers [LQ].

---

## 3. Small corpora: all arms

Experiment `TO=600__image-small10__vlm=qwen3.8-27b__reason=on__fs=shared__setup=init_final`.

### 3.1 Solved / false plans, mean over 30 cells

| Arm | blocksworld | depot | gripper | hanoi | npuzzle |
|---|---|---|---|---|---|
| PI-SAM | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 0.60 / 0.40 | 1.00 / 0.00 |
| NPI-SAM | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| ROSAME | 0.80 / 0.00 | 0.00 / 1.00 | 1.00 / 0.00 | 0.90 / 0.00 | 1.00 / 0.00 |
| ROSAME+MILP | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 0.97 / 0.00 | 1.00 / 0.00 |
| ROSAME-I 26, 600 s, original size | 0.28 / 0.60 | 0.00 / 0.00 | 0.00 / 0.00 | 0.53 / 0.18 | 0.48 / 0.08 |
| ROSAME-I 26, 5,000 epochs, original size | 0.28 / 0.60 | 0.00 / 0.00 | 0.00 / 0.03 | 0.67 / 0.18 | 0.95 / 0.05 |
| ROSAME-I 26, 600 s, 70% size | not run | 0.00 / 0.00 | 0.00 / 0.00 | not run | not run |
| ROSAME-I 26, 5,000 epochs, 70% size | not run | 0.00 / 0.00 | 0.00 / 0.00 | not run | not run |
| ROSAME-I 26+MILP, 600 s, original size | 0.72 / 0.22 | 0.00 / 0.73 | 0.00 / 1.00 | 0.45 / 0.07 | 0.00 / 0.00 |
| ROSAME-I 26+MILP, 5,000 epochs, original size | 0.78 / 0.22 | 0.00 / 1.00 | 0.00 / 1.00 | 0.92 / 0.05 | 1.00 / 0.00 |
| ROSAME-I 26+MILP, 600 s, 70% size | not run | 0.00 / 0.80 | 0.00 / 1.00 | not run | not run |
| ROSAME-I 26+MILP, 5,000 epochs, 70% size | not run | 0.00 / 0.97 | 0.00 / 1.00 | not run | not run |

"not run": that version was not run for the domain. "partial": the group lacks
cells and is not averaged.

Conclusions:

- NPI-SAM is the only arm that solves every test problem in all five domains
  with no false plan.
- PI-SAM fails on hanoi only (0.60 solved, 0.40 false plans). ROSAME solves
  nothing on depot and every plan it yields there is false; the tracker's
  explanation is that the action `stack` never occurs in the small depot
  corpus, so ROSAME emits an untrained schema for it [T].
- The image arms solve nothing on depot and gripper in any version. On
  blocksworld, hanoi and npuzzle they depend strongly on the budget (section
  4).

### 3.2 All metrics

| Domain | Arm | Version | Cells | Solved | False plans | Precision | Recall | App. precision | App. recall | Eff. precision | Eff. recall | Pred. undefined | Predictive scores |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| blocksworld | PI-SAM |  | 30 | 1.00 | 0.00 | 0.94 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | re-scored |
| blocksworld | NPI-SAM |  | 30 | 1.00 | 0.00 | 0.94 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | re-scored |
| blocksworld | ROSAME |  | 30 | 0.80 | 0.00 | 0.98 | 1.00 | 1.00 | 0.95 | 1.00 | 1.00 | 0 | re-scored |
| blocksworld | ROSAME+MILP |  | 30 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | re-scored |
| blocksworld | ROSAME-I 26 | original size, 600 s | 30 | 0.28 | 0.60 | 0.76 | 0.53 | 0.58 | 1.00 | 0.95 | 0.28 | 0 | re-scored |
| blocksworld | ROSAME-I 26 | original size, 5,000 epochs, no limit | 30 | 0.28 | 0.60 | 0.76 | 0.54 | 0.58 | 1.00 | 0.95 | 0.29 | 0 | re-scored |
| blocksworld | ROSAME-I 26+MILP | original size, 600 s | 30 | 0.72 | 0.22 | 0.93 | 0.84 | 0.89 | 1.00 | 1.00 | 0.74 | 0 | re-scored |
| blocksworld | ROSAME-I 26+MILP | original size, 5,000 epochs, no limit | 30 | 0.78 | 0.22 | 0.94 | 0.86 | 0.89 | 1.00 | 1.00 | 0.78 | 0 | re-scored |
| depot | PI-SAM |  | 30 | 1.00 | 0.00 | 0.89 | 0.84 | 1.00 | 0.92 | 0.94 | 1.00 | 0 | re-scored |
| depot | NPI-SAM |  | 30 | 1.00 | 0.00 | 0.92 | 0.83 | 1.00 | 0.92 | 1.00 | 0.94 | 0 | re-scored |
| depot | ROSAME |  | 30 | 0.00 | 1.00 | 0.85 | 0.90 | 0.84 | 1.00 | 0.87 | 0.93 | 0 | re-scored |
| depot | ROSAME+MILP |  | 30 | 1.00 | 0.00 | 0.79 | 0.84 | 1.00 | 1.00 | 0.93 | 1.00 | 0 | re-scored |
| depot | ROSAME-I 26 | 70% size, 600 s | 30 | 0.00 | 0.00 | 0.56 | 0.62 | 0.97 | 0.98 | 0.37 | 0.70 | 0 | re-scored |
| depot | ROSAME-I 26 | 70% size, 5,000 epochs, no limit | 30 | 0.00 | 0.00 | 0.57 | 0.63 | 1.00 | 1.00 | 0.35 | 0.72 | 0 | re-scored |
| depot | ROSAME-I 26 | original size, 600 s | 30 | 0.00 | 0.00 | 0.56 | 0.60 | 0.95 | 0.94 | 0.38 | 0.67 | 0 | re-scored |
| depot | ROSAME-I 26 | original size, 5,000 epochs, no limit | 30 | 0.00 | 0.00 | 0.57 | 0.63 | 0.99 | 0.99 | 0.36 | 0.72 | 0 | re-scored |
| depot | ROSAME-I 26+MILP | 70% size, 600 s | 30 | 0.00 | 0.80 | 0.74 | 0.58 | 0.83 | 1.00 | 0.99 | 0.43 | 0 | re-scored |
| depot | ROSAME-I 26+MILP | 70% size, 5,000 epochs, no limit | 30 | 0.00 | 0.97 | 0.75 | 0.64 | 0.92 | 1.00 | 0.98 | 0.56 | 0 | re-scored |
| depot | ROSAME-I 26+MILP | original size, 600 s | 30 | 0.00 | 0.73 | 0.73 | 0.58 | 0.84 | 1.00 | 0.99 | 0.43 | 0 | re-scored |
| depot | ROSAME-I 26+MILP | original size, 5,000 epochs, no limit | 30 | 0.00 | 1.00 | 0.75 | 0.63 | 0.90 | 0.99 | 0.98 | 0.55 | 0 | re-scored |
| gripper | PI-SAM |  | 30 | 1.00 | 0.00 | 0.92 | 1.00 | 1.00 | 0.83 | 1.00 | 1.00 | 0 | re-scored |
| gripper | NPI-SAM |  | 30 | 1.00 | 0.00 | 0.92 | 1.00 | 1.00 | 0.83 | 1.00 | 1.00 | 0 | re-scored |
| gripper | ROSAME |  | 30 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | re-scored |
| gripper | ROSAME+MILP |  | 30 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | re-scored |
| gripper | ROSAME-I 26 | 70% size, 600 s | 30 | 0.00 | 0.00 | 0.78 | 0.54 | 0.55 | 0.89 | 1.00 | 0.38 | 0 | re-scored |
| gripper | ROSAME-I 26 | 70% size, 5,000 epochs, no limit | 30 | 0.00 | 0.00 | 0.78 | 0.58 | 0.69 | 0.97 | 1.00 | 0.45 | 0 | re-scored |
| gripper | ROSAME-I 26 | original size, 600 s | 30 | 0.00 | 0.00 | 0.78 | 0.52 | 0.50 | 0.86 | 1.00 | 0.34 | 0 | re-scored |
| gripper | ROSAME-I 26 | original size, 5,000 epochs, no limit | 30 | 0.00 | 0.03 | 0.78 | 0.53 | 0.59 | 0.92 | 1.00 | 0.38 | 0 | run's own scoring |
| gripper | ROSAME-I 26+MILP | 70% size, 600 s | 30 | 0.00 | 1.00 | 1.00 | 0.70 | 0.59 | 1.00 | 1.00 | 0.83 | 0 | re-scored |
| gripper | ROSAME-I 26+MILP | 70% size, 5,000 epochs, no limit | 30 | 0.00 | 1.00 | 1.00 | 0.70 | 0.59 | 1.00 | 1.00 | 0.83 | 0 | re-scored |
| gripper | ROSAME-I 26+MILP | original size, 600 s | 30 | 0.00 | 1.00 | 1.00 | 0.68 | 0.57 | 1.00 | 1.00 | 0.79 | 0 | re-scored |
| gripper | ROSAME-I 26+MILP | original size, 5,000 epochs, no limit | 30 | 0.00 | 1.00 | 1.00 | 0.70 | 0.59 | 1.00 | 1.00 | 0.83 | 0 | run's own scoring |
| hanoi | PI-SAM |  | 30 | 0.60 | 0.40 | 0.70 | 0.95 | 0.77 | 1.00 | 0.93 | 1.00 | 0 | re-scored |
| hanoi | NPI-SAM |  | 30 | 1.00 | 0.00 | 0.73 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | re-scored |
| hanoi | ROSAME |  | 30 | 0.90 | 0.00 | 0.83 | 1.00 | 1.00 | 0.99 | 1.00 | 1.00 | 0 | re-scored |
| hanoi | ROSAME+MILP |  | 30 | 0.97 | 0.00 | 0.84 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | re-scored |
| hanoi | ROSAME-I 26 | original size, 600 s | 30 | 0.53 | 0.18 | 0.78 | 0.78 | 0.68 | 0.99 | 1.00 | 0.72 | 0 | re-scored |
| hanoi | ROSAME-I 26 | original size, 5,000 epochs, no limit | 30 | 0.67 | 0.18 | 0.81 | 0.87 | 0.77 | 1.00 | 1.00 | 0.84 | 0 | re-scored |
| hanoi | ROSAME-I 26+MILP | original size, 600 s | 30 | 0.45 | 0.07 | 0.79 | 0.79 | 0.74 | 0.99 | 1.00 | 0.76 | 0 | re-scored |
| hanoi | ROSAME-I 26+MILP | original size, 5,000 epochs, no limit | 30 | 0.92 | 0.05 | 0.84 | 0.98 | 0.95 | 1.00 | 1.00 | 0.97 | 0 | re-scored |
| npuzzle | PI-SAM |  | 30 | 1.00 | 0.00 | 0.78 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | re-scored |
| npuzzle | NPI-SAM |  | 30 | 1.00 | 0.00 | 0.78 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | re-scored |
| npuzzle | ROSAME |  | 30 | 1.00 | 0.00 | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | re-scored |
| npuzzle | ROSAME+MILP |  | 30 | 1.00 | 0.00 | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | re-scored |
| npuzzle | ROSAME-I 26 | original size, 600 s | 30 | 0.48 | 0.08 | 0.70 | 0.46 | 0.17 | 1.00 | 1.00 | 0.36 | 0 | re-scored |
| npuzzle | ROSAME-I 26 | original size, 5,000 epochs, no limit | 30 | 0.95 | 0.05 | 0.85 | 0.84 | 0.68 | 1.00 | 1.00 | 0.82 | 0 | re-scored |
| npuzzle | ROSAME-I 26+MILP | original size, 600 s | 30 | 0.00 | 0.00 | 0.95 | 0.29 | 0.04 | 1.00 | 1.00 | 0.00 | 0 | re-scored |
| npuzzle | ROSAME-I 26+MILP | original size, 5,000 epochs, no limit | 30 | 1.00 | 0.00 | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | re-scored |

"Predictive scores": "re-scored" means the four predictive values come from
the re-scoring under the `min_distinct` test states; "run's own scoring" means
they are the values the run itself wrote (on the cluster the small folds were
frozen under the old rule `plan_only` [SQ]; depot's and gripper's test states
are the same under both rules [SQ]).

Conclusions:

- Solving and model precision are different things: NPI-SAM solves everything
  with precision 0.73 (hanoi) to 0.94. Why precision stays below 1 was not
  looked into [LQ].
- Gripper's PI-SAM and NPI-SAM models have applicability recall 0.83 while
  solving every problem.

---

## 4. Small corpora, ROSAME-I 26: budget and image size

### 4.1 Versions

| Domain | Arm | Version | Cells | Solved | False plans | Precision | Recall | Epochs: min / median / max | Stop reasons | Degenerate models | Minutes per run, all runs: min / median / max | Minutes per run, fold-0 runs alone on a card (runs) | Rows read from |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| blocksworld | ROSAME-I 26 | original size, 600 s | 30 | 0.28 | 0.60 | 0.76 | 0.53 | 1,599 / 2,477 / 4,258 | timeout x30 | 0 | 10 / 10 / 10 | no hardware record | main tree |
| blocksworld | ROSAME-I 26 | original size, 5,000 epochs, no limit | 30 | 0.28 | 0.60 | 0.76 | 0.54 | 5,000 / 5,000 / 5,000 | epochs_exhausted x30 | 0 | 12 / 26 / 46 | 12 / 23 / 30 (6) | main tree |
| blocksworld | ROSAME-I 26+MILP | original size, 600 s | 30 | 0.72 | 0.22 | 0.93 | 0.84 | 1,058 / 1,338 / 1,954 | timeout x30 | 0 | 10 / 10 / 10 | no hardware record | main tree |
| blocksworld | ROSAME-I 26+MILP | original size, 5,000 epochs, no limit | 30 | 0.78 | 0.22 | 0.94 | 0.86 | 5,000 / 5,000 / 5,000 | epochs_exhausted x30 | 0 | 26 / 48 / 63 | 26 / 39 / 47 (6) | main tree |
| depot | ROSAME-I 26 | 70% size, 600 s | 30 | 0.00 | 0.00 | 0.56 | 0.62 | 1,191 / 1,562 / 2,338 | timeout x30 | 0 | 10 / 10 / 10 | no hardware record | main tree |
| depot | ROSAME-I 26 | 70% size, 5,000 epochs, no limit | 30 | 0.00 | 0.00 | 0.57 | 0.63 | 5,000 / 5,000 / 5,000 | epochs_exhausted x30 | 0 | 24 / 43 / 56 | 24 / 31 / 43 (6) | main tree |
| depot | ROSAME-I 26 | original size, 600 s | 30 | 0.00 | 0.00 | 0.56 | 0.60 | 886 / 1,307 / 2,393 | timeout x30 | 0 | 10 / 10 / 10 | no hardware record | main tree |
| depot | ROSAME-I 26 | original size, 5,000 epochs, no limit | 30 | 0.00 | 0.00 | 0.57 | 0.63 | 5,000 / 5,000 / 5,000 | epochs_exhausted x30 | 0 | 21 / 38 / 56 | 23 / 34 / 47 (6) | main tree |
| depot | ROSAME-I 26+MILP | 70% size, 600 s | 30 | 0.00 | 0.80 | 0.74 | 0.58 | 634 / 728 / 888 | timeout x30 | 0 | 10 / 10 / 10 | no hardware record | main tree |
| depot | ROSAME-I 26+MILP | 70% size, 5,000 epochs, no limit | 30 | 0.00 | 0.97 | 0.75 | 0.64 | 5,000 / 5,000 / 5,000 | epochs_exhausted x30 | 0 | 60 / 82 / 112 | 60 / 78 / 112 (6) | main tree |
| depot | ROSAME-I 26+MILP | original size, 600 s | 30 | 0.00 | 0.73 | 0.73 | 0.58 | 538 / 678 / 950 | timeout x30 | 0 | 10 / 10 / 10 | no hardware record | main tree |
| depot | ROSAME-I 26+MILP | original size, 5,000 epochs, no limit | 30 | 0.00 | 1.00 | 0.75 | 0.63 | 5,000 / 5,000 / 5,000 | epochs_exhausted x30 | 0 | 54 / 80 / 102 | 54 / 75 / 95 (6) | main tree |
| gripper | ROSAME-I 26 | 70% size, 600 s | 30 | 0.00 | 0.00 | 0.78 | 0.54 | 928 / 1,588 / 2,887 | timeout x30 | 1 | 10 / 10 / 10 | no hardware record | main tree |
| gripper | ROSAME-I 26 | 70% size, 5,000 epochs, no limit | 30 | 0.00 | 0.00 | 0.78 | 0.58 | 5,000 / 5,000 / 5,000 | epochs_exhausted x30 | 1 | 17 / 31 / 53 | 17 / 27 / 40 (6) | main tree |
| gripper | ROSAME-I 26 | original size, 600 s | 30 | 0.00 | 0.00 | 0.78 | 0.52 | 830 / 1,366 / 2,535 | timeout x30 | 1 | 10 / 10 / 10 | no hardware record | main tree |
| gripper | ROSAME-I 26 | original size, 5,000 epochs, no limit | 30 | 0.00 | 0.03 | 0.78 | 0.53 | 5,000 / 5,000 / 5,000 | epochs_exhausted x30 | 5 | 20 / 38 / 60 | 24 / 36 / 51 (6) | main tree |
| gripper | ROSAME-I 26+MILP | 70% size, 600 s | 30 | 0.00 | 1.00 | 1.00 | 0.70 | 622 / 846 / 1,191 | timeout x30 | 0 | 10 / 10 / 10 | no hardware record | main tree |
| gripper | ROSAME-I 26+MILP | 70% size, 5,000 epochs, no limit | 30 | 0.00 | 1.00 | 1.00 | 0.70 | 5,000 / 5,000 / 5,000 | epochs_exhausted x30 | 0 | 42 / 67 / 110 | 42 / 58 / 84 (6) | main tree |
| gripper | ROSAME-I 26+MILP | original size, 600 s | 30 | 0.00 | 1.00 | 1.00 | 0.68 | 583 / 812 / 1,192 | timeout x30 | 0 | 10 / 10 / 10 | no hardware record | main tree |
| gripper | ROSAME-I 26+MILP | original size, 5,000 epochs, no limit | 30 | 0.00 | 1.00 | 1.00 | 0.70 | 5,000 / 5,000 / 5,000 | epochs_exhausted x30 | 0 | 47 / 65 / 100 | 47 / 59 / 79 (6) | main tree |
| hanoi | ROSAME-I 26 | original size, 600 s | 30 | 0.53 | 0.18 | 0.78 | 0.78 | 1,571 / 1,834 / 2,138 | timeout x30 | 2 | 10 / 10 / 10 | no hardware record | main tree |
| hanoi | ROSAME-I 26 | original size, 5,000 epochs, no limit | 30 | 0.67 | 0.18 | 0.81 | 0.87 | 5,000 / 5,000 / 5,000 | epochs_exhausted x30 | 0 | 24 / 30 / 32 | 24 / 27 / 30 (6) | main tree |
| hanoi | ROSAME-I 26+MILP | original size, 600 s | 30 | 0.45 | 0.07 | 0.79 | 0.79 | 596 / 640 / 680 | timeout x30 | 0 | 10 / 10 / 10 | no hardware record | main tree |
| hanoi | ROSAME-I 26+MILP | original size, 5,000 epochs, no limit | 30 | 0.92 | 0.05 | 0.84 | 0.98 | 5,000 / 5,000 / 5,000 | epochs_exhausted x30 | 0 | 77 / 83 / 88 | 79 / 83 / 86 (6) | main tree |
| npuzzle | ROSAME-I 26 | original size, 600 s | 30 | 0.48 | 0.08 | 0.70 | 0.46 | 515 / 532 / 545 | timeout x30 | 11 | 10 / 10 / 10 | no hardware record | main tree |
| npuzzle | ROSAME-I 26 | original size, 5,000 epochs, no limit | 30 | 0.95 | 0.05 | 0.85 | 0.84 | 5,000 / 5,000 / 5,000 | epochs_exhausted x30 | 0 | 90 / 95 / 98 | 90 / 93 / 95 (6) | main tree |
| npuzzle | ROSAME-I 26+MILP | original size, 600 s | 30 | 0.00 | 0.00 | 0.95 | 0.29 | 235 / 248 / 257 | timeout x30 | 0 | 10 / 10 / 10 | no hardware record | main tree |
| npuzzle | ROSAME-I 26+MILP | original size, 5,000 epochs, no limit | 30 | 1.00 | 0.00 | 0.88 | 1.00 | 5,000 / 5,000 / 5,000 | epochs_exhausted x30 | 0 | 216 / 230 / 244 | 224 / 227 / 232 (6) | main tree |

- "600 s": the run is stopped by the clock; the minutes column is therefore 10
  by construction.
- "Minutes per run, fold-0 runs alone on a card": the fold-0 runs were the
  unshared timing sample; other folds shared cards (several runs per card
  under MPS) or ran on mixed card types, so their minutes are not timings
  [SQ]. Cards: 48 GB RTX 6000 Ada for blocksworld, depot and gripper at 70%,
  RTX 4090 for hanoi and npuzzle, 96 GB cards for depot and gripper at
  original size [SQ].
- "Rows read from": the original-size 5,000-epoch rows of depot and gripper
  were merged into the main tree by another session while this report was
  computed; at the snapshot all 30 cells of both arms are in the main tree.

### 4.2 Solved share by number of training trajectories (mean over 5 folds)

| Domain | Arm | Version | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| blocksworld | ROSAME-I 26 | original size, 600 s | 0.10 | 0.20 | 0.40 | 0.60 | 0.30 | 0.10 |
| blocksworld | ROSAME-I 26 | original size, 5,000 epochs, no limit | 0.00 | 0.30 | 0.40 | 0.60 | 0.30 | 0.10 |
| blocksworld | ROSAME-I 26+MILP | original size, 600 s | 0.80 | 0.80 | 0.60 | 0.80 | 0.60 | 0.70 |
| blocksworld | ROSAME-I 26+MILP | original size, 5,000 epochs, no limit | 0.80 | 0.80 | 0.70 | 0.80 | 0.80 | 0.80 |
| depot | ROSAME-I 26 | 70% size, 600 s | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| depot | ROSAME-I 26 | 70% size, 5,000 epochs, no limit | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| depot | ROSAME-I 26 | original size, 600 s | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| depot | ROSAME-I 26 | original size, 5,000 epochs, no limit | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| depot | ROSAME-I 26+MILP | 70% size, 600 s | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| depot | ROSAME-I 26+MILP | 70% size, 5,000 epochs, no limit | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| depot | ROSAME-I 26+MILP | original size, 600 s | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| depot | ROSAME-I 26+MILP | original size, 5,000 epochs, no limit | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| gripper | ROSAME-I 26 | 70% size, 600 s | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| gripper | ROSAME-I 26 | 70% size, 5,000 epochs, no limit | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| gripper | ROSAME-I 26 | original size, 600 s | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| gripper | ROSAME-I 26 | original size, 5,000 epochs, no limit | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| gripper | ROSAME-I 26+MILP | 70% size, 600 s | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| gripper | ROSAME-I 26+MILP | 70% size, 5,000 epochs, no limit | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| gripper | ROSAME-I 26+MILP | original size, 600 s | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| gripper | ROSAME-I 26+MILP | original size, 5,000 epochs, no limit | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| hanoi | ROSAME-I 26 | original size, 600 s | 0.40 | 0.50 | 0.40 | 0.40 | 0.50 | 1.00 |
| hanoi | ROSAME-I 26 | original size, 5,000 epochs, no limit | 0.50 | 0.50 | 0.50 | 0.70 | 0.80 | 1.00 |
| hanoi | ROSAME-I 26+MILP | original size, 600 s | 0.50 | 0.40 | 0.50 | 0.40 | 0.40 | 0.50 |
| hanoi | ROSAME-I 26+MILP | original size, 5,000 epochs, no limit | 0.70 | 0.80 | 1.00 | 1.00 | 1.00 | 1.00 |
| npuzzle | ROSAME-I 26 | original size, 600 s | 0.50 | 0.50 | 0.40 | 0.40 | 0.50 | 0.60 |
| npuzzle | ROSAME-I 26 | original size, 5,000 epochs, no limit | 1.00 | 0.90 | 0.90 | 0.90 | 1.00 | 1.00 |
| npuzzle | ROSAME-I 26+MILP | original size, 600 s | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| npuzzle | ROSAME-I 26+MILP | original size, 5,000 epochs, no limit | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Conclusions:

- **600 s is not enough for npuzzle and hanoi.** Npuzzle reaches 235 to 545
  epochs in 600 s; at 5,000 epochs it goes from 0.48 to 0.95 without MILP and
  from 0.00 to 1.00 with MILP. Hanoi goes from 0.53 to 0.67 and from 0.45 to
  0.92, so the MILP arm looked harmful at 600 s and helps at 5,000 epochs.
- **Depot and gripper stay at 0 solved** at 600 s and at 5,000 epochs, at 70%
  and at original size. Their failure is not an artefact of the clock or of
  the reduced image size. With MILP most test problems get a false plan
  (0.73 to 1.00).
- **70% and original size agree**: no problem solved in either, precision
  within 0.01 and recall within 0.05 (the largest gap: gripper ROSAME-I 26
  recall at 5,000 epochs, 0.58 against 0.53).
- Blocksworld without MILP does not move (0.28 in both); with MILP 0.72 to
  0.78.
- One 5,000-epoch run alone on a card takes 12 to 47 minutes (blocksworld), up
  to 112 (depot), and about 93 and 227 minutes for npuzzle without and with
  MILP.

---

## 5. Small corpora against simulated noise

Same problems, folds, training sizes, test states and four arms; the interior
states are corrupted by random flips instead of by the VLM, with three noise
seeds per level (gripper's matched level is noise-free and ran once) [SIM].
"sim matched" targets the VLM's interior flip rate of the domain.

| Domain | Data | Cells | Flip rate, all training states | PI-SAM: solved / false plans | NPI-SAM: solved / false plans | ROSAME: solved / false plans | ROSAME+MILP: solved / false plans |
|---|---|---|---|---|---|---|---|
| blocksworld | VLM | 30 | 0.07 % | 1.00 / 0.00 | 1.00 / 0.00 | 0.80 / 0.00 | 1.00 / 0.00 |
| blocksworld | sim matched | 90 | 0.05 % | 0.97 / 0.03 | 1.00 / 0.00 | 0.80 / 0.00 | 1.00 / 0.00 |
| blocksworld | sim 5 % | 90 | 2.71 % | 0.38 / 0.62 | 1.00 / 0.00 | 0.68 / 0.11 | 1.00 / 0.00 |
| blocksworld | sim 10 % | 90 | 6.49 % | 0.18 / 0.82 | 1.00 / 0.00 | 0.51 / 0.19 | 0.98 / 0.01 |
| blocksworld | sim 20 % | 90 | 12.96 % | 0.13 / 0.87 | 0.96 / 0.04 | 0.34 / 0.30 | 0.68 / 0.18 |
| depot | VLM | 30 | 2.32 % | 1.00 / 0.00 | 1.00 / 0.00 | 0.00 / 1.00 | 1.00 / 0.00 |
| depot | sim matched | 90 | 2.00 % | 0.02 / 0.73 | 1.00 / 0.00 | 0.00 / 1.00 | 0.78 / 0.21 |
| depot | sim 5 % | 90 | 4.14 % | 0.00 / 0.84 | 1.00 / 0.00 | 0.00 / 1.00 | 0.10 / 0.90 |
| depot | sim 10 % | 90 | 6.88 % | 0.00 / 0.94 | 0.96 / 0.04 | 0.00 / 1.00 | 0.04 / 0.72 |
| depot | sim 20 % | 90 | 13.80 % | 0.00 / 0.99 | 0.78 / 0.22 | 0.00 / 1.00 | 0.00 / 0.57 |
| gripper | VLM | 30 | 0.00 % | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| gripper | sim matched | 30 | 0.00 % | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| gripper | sim 5 % | 90 | 2.76 % | 0.10 / 0.90 | 1.00 / 0.00 | 0.82 / 0.17 | 0.99 / 0.01 |
| gripper | sim 10 % | 90 | 8.29 % | 0.00 / 1.00 | 1.00 / 0.00 | 0.37 / 0.53 | 0.41 / 0.59 |
| gripper | sim 20 % | 90 | 16.58 % | 0.00 / 1.00 | 1.00 / 0.00 | 0.01 / 0.78 | 0.03 / 0.97 |
| hanoi | VLM | 30 | 0.69 % | 0.60 / 0.40 | 1.00 / 0.00 | 0.90 / 0.00 | 0.97 / 0.00 |
| hanoi | sim matched | 90 | 0.54 % | 0.53 / 0.19 | 1.00 / 0.00 | 0.87 / 0.02 | 0.99 / 0.01 |
| hanoi | sim 5 % | 90 | 3.41 % | 0.27 / 0.53 | 1.00 / 0.00 | 0.59 / 0.16 | 0.84 / 0.16 |
| hanoi | sim 10 % | 90 | 6.81 % | 0.21 / 0.76 | 0.99 / 0.01 | 0.43 / 0.19 | 0.60 / 0.39 |
| hanoi | sim 20 % | 90 | 14.75 % | 0.20 / 0.77 | 0.91 / 0.09 | 0.24 / 0.32 | 0.40 / 0.53 |
| npuzzle | VLM | 30 | 0.10 % | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| npuzzle | sim matched | 90 | 0.09 % | 0.86 / 0.14 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| npuzzle | sim 5 % | 90 | 3.28 % | 0.22 / 0.78 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| npuzzle | sim 10 % | 90 | 6.56 % | 0.09 / 0.91 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| npuzzle | sim 20 % | 90 | 13.10 % | 0.00 / 1.00 | 1.00 / 0.00 | 0.92 / 0.08 | 1.00 / 0.00 |

- "Flip rate, all training states" is computed here from the cells'
  `fold_info.json`: flipped atoms over all atoms of the training observations,
  the two ground-truth endpoint states included, pooled over cells. It is
  therefore lower than the interior-frame rate of [SIM] (VLM 0.10 / 2.90 /
  0.00 / 0.87 / 0.13%, matched 0.07 / 2.50 / 0.00 / 0.69 / 0.11%).
- Rows of these experiments whose predictive values are undefined:

| Domain | Level | Arm | Seed | Cell | Reason |
|---|---|---|---|---|---|
| hanoi | sim 20 % | ROSAME | nseed=242 | fold0_numtrajs3_gtrate0 | no_applicable_operator |

Conclusions:

- **At the same amount of noise, the VLM's errors are not harder than random
  flips for any arm.** They are much easier for PI-SAM on depot (1.00 against
  0.02) and npuzzle (1.00 against 0.86), and for ROSAME+MILP on depot (1.00
  against 0.78). The one cell where the VLM data is worse is hanoi PI-SAM's
  false plans (0.40 against 0.19).
- **NPI-SAM is the robust arm**: at least 0.96 solved up to 10% in every
  domain and 0.78 (depot) to 1.00 at 20%. PI-SAM is at or below 0.38 at 5%.
- The VLM's depot errors are structured: 58% of the flips are on `clear` and
  80% persist into the next frame, against 19% and 2% for random flips [SIM].

---

## 6. Large corpora: the four arms on the VLM trajectory

Experiment `large-corpora__image__vlm=qwen3.8-27b__reason=on__fs=shared__setup=init_final`.
Each cell is scored on its fold's 500 test problems; budget 3,600 s per arm.

### 6.1 Solved / false plans per training size, mean over 5 folds

| Domain | Arm | 10 | 50 | 100 | 500 | 2,000 |
|---|---|---|---|---|---|---|
| blocksworld | PI-SAM | 0.28 / 0.72 | 0.28 / 0.72 | 0.28 / 0.72 | 0.28 / 0.72 | 0.28 / 0.72 |
| blocksworld | NPI-SAM | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| blocksworld | ROSAME | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| blocksworld | ROSAME+MILP | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| depot | PI-SAM | 0.56 / 0.44 | 0.44 / 0.56 | 0.40 / 0.60 | 0.39 / 0.61 | 0.39 / 0.61 |
| depot | NPI-SAM | 0.99 / 0.00 | 0.77 / 0.00 | 0.88 / 0.00 | 0.95 / 0.00 | 0.85 / 0.00 |
| depot | ROSAME | 0.46 / 0.00 | 0.46 / 0.00 | 0.46 / 0.00 | 0.46 / 0.00 | 0.46 / 0.00 |
| depot | ROSAME+MILP | 0.44 / 0.00 | 0.41 / 0.00 | 0.43 / 0.00 | 0.41 / 0.00 | 0.46 / 0.00 |
| gripper | PI-SAM | 0.68 / 0.32 | 0.25 / 0.75 | 0.26 / 0.74 | 0.10 / 0.90 | 0.10 / 0.90 |
| gripper | NPI-SAM | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| gripper | ROSAME | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| gripper | ROSAME+MILP | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| hanoi | PI-SAM | 0.08 / 0.34 | 0.02 / 0.67 | 0.02 / 0.69 | 0.02 / 0.69 | 0.02 / 0.69 |
| hanoi | NPI-SAM | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| hanoi | ROSAME | 0.74 / 0.26 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| hanoi | ROSAME+MILP | 0.83 / 0.17 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| npuzzle | PI-SAM | 1.00 / 0.00 | 0.82 / 0.18 | 0.82 / 0.18 | 0.34 / 0.66 | 0.01 / 0.99 |
| npuzzle | NPI-SAM | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| npuzzle | ROSAME | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| npuzzle | ROSAME+MILP | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |

### 6.2 Cells in which a learner ran to the 3,600 s budget

A row counts when its learner's stop reason is the time budget or its learning
time is 3,600 s or more.

| Domain | Arm | Size | Folds at the budget | Their learning time (s) |
|---|---|---|---|---|
| depot | NPI-SAM | 2,000 | 4 of 5 | 3,602 to 3,612 |
| hanoi | NPI-SAM | 2,000 | 5 of 5 | 3,612 to 3,620 |
| npuzzle | NPI-SAM | 2,000 | 5 of 5 | 3,603 to 3,617 |

Conclusions:

- **NPI-SAM**: no false plan in any cell; 1.00 solved in blocksworld, gripper,
  hanoi and npuzzle at every size. Depot is its weak domain (0.77 to 0.99).
- **PI-SAM gets worse with more trajectories**: it takes the VLM's trajectory
  at face value [LQ]. Npuzzle, with a flip rate of 0.005%,
  falls from 1.00 at size 10 to 0.01 at size 2,000.
- **ROSAME and ROSAME+MILP** solve everything in blocksworld, gripper and
  npuzzle, and hanoi from size 50. On depot both stay at 0.41 to 0.46 at every
  size with no false plan, and the MILP does not help.
- Only NPI-SAM reaches the budget, and only at size 2,000 (depot, hanoi,
  npuzzle). Its result there is what 3,600 s allowed.

### 6.3 All metrics per domain

#### blocksworld

| Size | Arm | Folds | Solved | False plans | Precision | Recall | App. precision | App. recall | Eff. precision | Eff. recall | Pred. undefined | Learning time (s): mean / max | Folds that reached 3,600 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | PI-SAM | 5 | 0.28 | 0.72 | 0.94 | 0.97 | 0.78 | 1.00 | 1.00 | 1.00 | 0 | 0 / 0 | 0 |
| 10 | NPI-SAM | 5 | 1.00 | 0.00 | 0.94 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 34 / 36 | 0 |
| 10 | ROSAME | 5 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 6 / 7 | 0 |
| 10 | ROSAME+MILP | 5 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 44 / 47 | 0 |
| 50 | PI-SAM | 5 | 0.28 | 0.72 | 0.94 | 0.97 | 0.78 | 1.00 | 1.00 | 1.00 | 0 | 1 / 1 | 0 |
| 50 | NPI-SAM | 5 | 1.00 | 0.00 | 0.94 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 85 / 88 | 0 |
| 50 | ROSAME | 5 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 16 / 17 | 0 |
| 50 | ROSAME+MILP | 5 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 69 / 71 | 0 |
| 100 | PI-SAM | 5 | 0.28 | 0.72 | 0.94 | 0.97 | 0.78 | 1.00 | 1.00 | 1.00 | 0 | 2 / 2 | 0 |
| 100 | NPI-SAM | 5 | 1.00 | 0.00 | 0.94 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 119 / 120 | 0 |
| 100 | ROSAME | 5 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 32 / 33 | 0 |
| 100 | ROSAME+MILP | 5 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 101 / 102 | 0 |
| 500 | PI-SAM | 5 | 0.28 | 0.72 | 0.94 | 0.97 | 0.78 | 1.00 | 1.00 | 1.00 | 0 | 10 / 10 | 0 |
| 500 | NPI-SAM | 5 | 1.00 | 0.00 | 0.94 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 317 / 324 | 0 |
| 500 | ROSAME | 5 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 161 / 163 | 0 |
| 500 | ROSAME+MILP | 5 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 351 / 355 | 0 |
| 2,000 | PI-SAM | 5 | 0.28 | 0.72 | 0.94 | 0.97 | 0.78 | 1.00 | 1.00 | 1.00 | 0 | 43 / 54 | 0 |
| 2,000 | NPI-SAM | 5 | 1.00 | 0.00 | 0.94 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 1,215 / 1,545 | 0 |
| 2,000 | ROSAME | 5 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 778 / 1,332 | 0 |
| 2,000 | ROSAME+MILP | 5 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 1,572 / 2,701 | 0 |

#### depot

| Size | Arm | Folds | Solved | False plans | Precision | Recall | App. precision | App. recall | Eff. precision | Eff. recall | Pred. undefined | Learning time (s): mean / max | Folds that reached 3,600 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | PI-SAM | 5 | 0.56 | 0.44 | 0.84 | 0.95 | 0.91 | 0.93 | 0.95 | 1.00 | 0 | 1 / 1 | 0 |
| 10 | NPI-SAM | 5 | 0.99 | 0.00 | 0.85 | 0.95 | 1.00 | 0.93 | 0.96 | 1.00 | 0 | 99 / 130 | 0 |
| 10 | ROSAME | 5 | 0.46 | 0.00 | 0.90 | 0.97 | 1.00 | 1.00 | 0.94 | 1.00 | 0 | 10 / 11 | 0 |
| 10 | ROSAME+MILP | 5 | 0.44 | 0.00 | 0.90 | 0.96 | 1.00 | 1.00 | 0.95 | 1.00 | 0 | 127 / 162 | 0 |
| 50 | PI-SAM | 5 | 0.44 | 0.56 | 0.84 | 0.95 | 0.84 | 0.93 | 0.95 | 1.00 | 0 | 3 / 4 | 0 |
| 50 | NPI-SAM | 5 | 0.77 | 0.00 | 0.86 | 0.96 | 1.00 | 0.92 | 0.97 | 1.00 | 0 | 274 / 457 | 0 |
| 50 | ROSAME | 5 | 0.46 | 0.00 | 0.90 | 0.97 | 1.00 | 1.00 | 0.94 | 1.00 | 0 | 27 / 30 | 0 |
| 50 | ROSAME+MILP | 5 | 0.41 | 0.00 | 0.90 | 0.96 | 1.00 | 1.00 | 0.94 | 1.00 | 0 | 147 / 174 | 0 |
| 100 | PI-SAM | 5 | 0.40 | 0.60 | 0.84 | 0.94 | 0.80 | 0.93 | 0.95 | 1.00 | 0 | 6 / 6 | 0 |
| 100 | NPI-SAM | 5 | 0.88 | 0.00 | 0.88 | 0.95 | 1.00 | 0.93 | 1.00 | 1.00 | 0 | 318 / 341 | 0 |
| 100 | ROSAME | 5 | 0.46 | 0.00 | 0.90 | 0.97 | 1.00 | 1.00 | 0.94 | 1.00 | 0 | 53 / 56 | 0 |
| 100 | ROSAME+MILP | 5 | 0.43 | 0.00 | 0.90 | 0.97 | 1.00 | 1.00 | 0.94 | 1.00 | 0 | 188 / 201 | 0 |
| 500 | PI-SAM | 5 | 0.39 | 0.61 | 0.84 | 0.94 | 0.78 | 0.93 | 0.95 | 1.00 | 0 | 30 / 31 | 0 |
| 500 | NPI-SAM | 5 | 0.95 | 0.00 | 0.87 | 0.96 | 1.00 | 0.93 | 0.97 | 1.00 | 0 | 1,513 / 2,400 | 0 |
| 500 | ROSAME | 5 | 0.46 | 0.00 | 0.90 | 0.97 | 1.00 | 1.00 | 0.94 | 1.00 | 0 | 311 / 384 | 0 |
| 500 | ROSAME+MILP | 5 | 0.41 | 0.00 | 0.90 | 0.96 | 1.00 | 1.00 | 0.94 | 1.00 | 0 | 727 / 911 | 0 |
| 2,000 | PI-SAM | 5 | 0.39 | 0.61 | 0.84 | 0.94 | 0.78 | 0.93 | 0.95 | 1.00 | 0 | 121 / 146 | 0 |
| 2,000 | NPI-SAM | 5 | 0.85 | 0.00 | 0.87 | 0.96 | 1.00 | 0.93 | 0.98 | 1.00 | 0 | 3,541 / 3,612 | 4 |
| 2,000 | ROSAME | 5 | 0.46 | 0.00 | 0.90 | 0.97 | 1.00 | 1.00 | 0.94 | 1.00 | 0 | 1,197 / 1,489 | 0 |
| 2,000 | ROSAME+MILP | 5 | 0.46 | 0.00 | 0.90 | 0.97 | 1.00 | 1.00 | 0.94 | 1.00 | 0 | 2,702 / 3,294 | 0 |

#### gripper

| Size | Arm | Folds | Solved | False plans | Precision | Recall | App. precision | App. recall | Eff. precision | Eff. recall | Pred. undefined | Learning time (s): mean / max | Folds that reached 3,600 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | PI-SAM | 5 | 0.68 | 0.32 | 0.92 | 0.97 | 0.91 | 0.83 | 1.00 | 1.00 | 0 | 0 / 0 | 0 |
| 10 | NPI-SAM | 5 | 1.00 | 0.00 | 0.92 | 1.00 | 1.00 | 0.83 | 1.00 | 1.00 | 0 | 17 / 52 | 0 |
| 10 | ROSAME | 5 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 7 / 9 | 0 |
| 10 | ROSAME+MILP | 5 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 53 / 64 | 0 |
| 50 | PI-SAM | 5 | 0.25 | 0.75 | 0.92 | 0.93 | 0.72 | 0.83 | 1.00 | 1.00 | 0 | 1 / 1 | 0 |
| 50 | NPI-SAM | 5 | 1.00 | 0.00 | 0.92 | 1.00 | 1.00 | 0.83 | 1.00 | 1.00 | 0 | 77 / 120 | 0 |
| 50 | ROSAME | 5 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 22 / 24 | 0 |
| 50 | ROSAME+MILP | 5 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 84 / 98 | 0 |
| 100 | PI-SAM | 5 | 0.26 | 0.74 | 0.92 | 0.92 | 0.69 | 0.83 | 1.00 | 1.00 | 0 | 2 / 3 | 0 |
| 100 | NPI-SAM | 5 | 1.00 | 0.00 | 0.92 | 1.00 | 1.00 | 0.83 | 1.00 | 1.00 | 0 | 121 / 168 | 0 |
| 100 | ROSAME | 5 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 48 / 54 | 0 |
| 100 | ROSAME+MILP | 5 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 154 / 225 | 0 |
| 500 | PI-SAM | 5 | 0.10 | 0.90 | 0.92 | 0.88 | 0.52 | 0.83 | 1.00 | 1.00 | 0 | 12 / 13 | 0 |
| 500 | NPI-SAM | 5 | 1.00 | 0.00 | 0.92 | 1.00 | 1.00 | 0.83 | 1.00 | 1.00 | 0 | 419 / 497 | 0 |
| 500 | ROSAME | 5 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 229 / 244 | 0 |
| 500 | ROSAME+MILP | 5 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 527 / 656 | 0 |
| 2,000 | PI-SAM | 5 | 0.10 | 0.90 | 0.92 | 0.88 | 0.52 | 0.83 | 1.00 | 1.00 | 0 | 56 / 59 | 0 |
| 2,000 | NPI-SAM | 5 | 1.00 | 0.00 | 0.92 | 1.00 | 1.00 | 0.83 | 1.00 | 1.00 | 0 | 1,668 / 1,771 | 0 |
| 2,000 | ROSAME | 5 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 1,062 / 1,165 | 0 |
| 2,000 | ROSAME+MILP | 5 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 2,248 / 2,555 | 0 |

#### hanoi

| Size | Arm | Folds | Solved | False plans | Precision | Recall | App. precision | App. recall | Eff. precision | Eff. recall | Pred. undefined | Learning time (s): mean / max | Folds that reached 3,600 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | PI-SAM | 5 | 0.08 | 0.34 | 0.58 | 0.87 | 0.38 | 1.00 | 0.78 | 1.00 | 0 | 1 / 1 | 0 |
| 10 | NPI-SAM | 5 | 1.00 | 0.00 | 0.73 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 100 / 131 | 0 |
| 10 | ROSAME | 5 | 0.74 | 0.26 | 0.83 | 0.99 | 0.93 | 1.00 | 1.00 | 1.00 | 0 | 10 / 12 | 0 |
| 10 | ROSAME+MILP | 5 | 0.83 | 0.17 | 0.84 | 0.99 | 0.93 | 1.00 | 1.00 | 1.00 | 0 | 135 / 163 | 0 |
| 50 | PI-SAM | 5 | 0.02 | 0.67 | 0.50 | 0.79 | 0.18 | 1.00 | 0.69 | 1.00 | 0 | 3 / 4 | 0 |
| 50 | NPI-SAM | 5 | 1.00 | 0.00 | 0.73 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 260 / 327 | 0 |
| 50 | ROSAME | 5 | 1.00 | 0.00 | 0.84 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 27 / 32 | 0 |
| 50 | ROSAME+MILP | 5 | 1.00 | 0.00 | 0.84 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 148 / 159 | 0 |
| 100 | PI-SAM | 5 | 0.02 | 0.69 | 0.49 | 0.78 | 0.13 | 1.00 | 0.69 | 1.00 | 0 | 6 / 8 | 0 |
| 100 | NPI-SAM | 5 | 1.00 | 0.00 | 0.73 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 396 / 520 | 0 |
| 100 | ROSAME | 5 | 1.00 | 0.00 | 0.84 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 54 / 73 | 0 |
| 100 | ROSAME+MILP | 5 | 1.00 | 0.00 | 0.84 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 203 / 259 | 0 |
| 500 | PI-SAM | 5 | 0.02 | 0.69 | 0.49 | 0.78 | 0.13 | 1.00 | 0.69 | 1.00 | 0 | 31 / 34 | 0 |
| 500 | NPI-SAM | 5 | 1.00 | 0.00 | 0.73 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 1,145 / 1,235 | 0 |
| 500 | ROSAME | 5 | 1.00 | 0.00 | 0.84 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 255 / 298 | 0 |
| 500 | ROSAME+MILP | 5 | 1.00 | 0.00 | 0.84 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 638 / 737 | 0 |
| 2,000 | PI-SAM | 5 | 0.02 | 0.69 | 0.49 | 0.78 | 0.13 | 1.00 | 0.69 | 1.00 | 0 | 114 / 123 | 0 |
| 2,000 | NPI-SAM | 5 | 1.00 | 0.00 | 0.73 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 3,617 / 3,620 | 5 |
| 2,000 | ROSAME | 5 | 1.00 | 0.00 | 0.84 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 1,010 / 1,279 | 0 |
| 2,000 | ROSAME+MILP | 5 | 1.00 | 0.00 | 0.84 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 2,213 / 2,746 | 0 |

#### npuzzle

| Size | Arm | Folds | Solved | False plans | Precision | Recall | App. precision | App. recall | Eff. precision | Eff. recall | Pred. undefined | Learning time (s): mean / max | Folds that reached 3,600 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | PI-SAM | 5 | 1.00 | 0.00 | 0.78 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 1 / 1 | 0 |
| 10 | NPI-SAM | 5 | 1.00 | 0.00 | 0.78 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 73 / 175 | 0 |
| 10 | ROSAME | 5 | 1.00 | 0.00 | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 8 / 8 | 0 |
| 10 | ROSAME+MILP | 5 | 1.00 | 0.00 | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 213 / 231 | 0 |
| 50 | PI-SAM | 5 | 0.82 | 0.18 | 0.77 | 0.97 | 0.82 | 1.00 | 1.00 | 1.00 | 0 | 5 / 6 | 0 |
| 50 | NPI-SAM | 5 | 1.00 | 0.00 | 0.78 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 388 / 410 | 0 |
| 50 | ROSAME | 5 | 1.00 | 0.00 | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 23 / 25 | 0 |
| 50 | ROSAME+MILP | 5 | 1.00 | 0.00 | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 235 / 248 | 0 |
| 100 | PI-SAM | 5 | 0.82 | 0.18 | 0.77 | 0.97 | 0.82 | 1.00 | 1.00 | 1.00 | 0 | 10 / 10 | 0 |
| 100 | NPI-SAM | 5 | 1.00 | 0.00 | 0.78 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 534 / 550 | 0 |
| 100 | ROSAME | 5 | 1.00 | 0.00 | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 47 / 48 | 0 |
| 100 | ROSAME+MILP | 5 | 1.00 | 0.00 | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 280 / 291 | 0 |
| 500 | PI-SAM | 5 | 0.34 | 0.66 | 0.69 | 0.83 | 0.31 | 1.00 | 1.00 | 1.00 | 0 | 51 / 54 | 0 |
| 500 | NPI-SAM | 5 | 1.00 | 0.00 | 0.78 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 1,375 / 1,498 | 0 |
| 500 | ROSAME | 5 | 1.00 | 0.00 | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 242 / 249 | 0 |
| 500 | ROSAME+MILP | 5 | 1.00 | 0.00 | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 701 / 808 | 0 |
| 2,000 | PI-SAM | 5 | 0.01 | 0.99 | 0.62 | 0.71 | 0.04 | 1.00 | 1.00 | 1.00 | 0 | 206 / 212 | 0 |
| 2,000 | NPI-SAM | 5 | 1.00 | 0.00 | 0.78 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 3,610 / 3,617 | 5 |
| 2,000 | ROSAME | 5 | 1.00 | 0.00 | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 1,026 / 1,095 | 0 |
| 2,000 | ROSAME+MILP | 5 | 1.00 | 0.00 | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 2,277 / 2,439 | 0 |

---

## 7. Large corpora, ROSAME-I 26: what exists

Planned: both arms, training sizes 10, 50 and 100, 5 folds, original image
size, 5,000 epochs with no time limit, one seed; each run also yields the
model it would have emitted at 3,600 s, scored as its own row ("3,600 s
snapshot") [LP]. A complete group is 5 folds.

| Domain | Size | Arm | Version | Folds | Solved | False plans | Precision | Recall | App. precision | App. recall | Eff. precision | Eff. recall | Epochs: min / median / max | Hours per run: min / median / max | Degenerate models | Rows read from |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| depot | 10 | ROSAME-I 26 | original size, 5,000 epochs, no limit, batch 2 | 5 | 0.87 | 0.03 | 0.91 | 0.91 | 0.97 | 0.97 | 1.00 | 0.94 | 5,000 / 5,000 / 5,000 | 3.1 / 3.2 / 3.3 | 0 | main tree |
| depot | 10 | ROSAME-I 26 | original size, 3,600 s snapshot, batch 2 | 5 | 0.43 | 0.03 | 0.84 | 0.72 | 0.81 | 0.94 | 1.00 | 0.69 | 1,542 / 1,553 / 1,602 | 1.0 / 1.0 / 1.0 | 0 | main tree |
| depot | 10 | ROSAME-I 26+MILP | original size, 5,000 epochs, no limit, batch 2 | 5 | 0.86 | 0.08 | 0.92 | 0.92 | 0.96 | 1.00 | 1.00 | 0.99 | 5,000 / 5,000 / 5,000 | 4.8 / 4.8 / 5.0 | 0 | main tree |
| depot | 10 | ROSAME-I 26+MILP | original size, 3,600 s snapshot, batch 2 | 4 of 5 (partial) | not averaged; range 0.30 to 1.00 | – | – | – | – | – | – | – | 1,020 / 1,054 / 1,064 | 1.0 / 1.0 / 1.0 | 0 | main tree |
| gripper | 10 | ROSAME-I 26 | original size, 5,000 epochs, no limit, batch 2 | 3 of 5 (partial) | not averaged; range 0.00 to 1.00 | – | – | – | – | – | – | – | 5,000 / 5,000 / 5,000 | 2.5 / 2.5 / 2.5 | 0 | main tree |
| gripper | 10 | ROSAME-I 26 | original size, 3,600 s snapshot, batch 2 | 3 of 5 (partial) | not averaged; range 0.00 to 0.01 | – | – | – | – | – | – | – | 1,903 / 2,019 / 2,032 | 1.0 / 1.0 / 1.0 | 0 | main tree |

Every (domain, size, arm) group not in the table has no row yet: all of
blocksworld, hanoi and npuzzle, gripper with MILP, and sizes 50 and 100 of
every domain.

Conclusions:

- Depot, size 10, is the only complete result: 0.87 solved without MILP and
  0.86 with MILP at 5,000 epochs. A run takes 3.1 to 3.3 hours without MILP
  and 4.8 to 5.0 with it.
- The 3,600 s snapshot of the same runs (about 1,550 epochs without MILP) is
  at 0.43: on depot one hour is a third of the schedule and half the result.
- This is the opposite of the small depot corpus, where ROSAME-I 26 solves
  nothing in any version. The two differ in corpus, number of training
  trajectories (10 against 3 to 8), test problems and batch size; which of
  these explains it was not examined.
- Gripper has 3 of 5 folds without MILP; no mean is given.

---

## 8. Caveats, and what is still running or not run

Caveats:

- **One seed** for every ROSAME-I row, and one seed per cell for the four arms
  on the VLM trajectory [SQ], [LQ]. The simulated columns have three noise
  seeds [SIM].
- **Batch size.** The authors' batch is 128 traces. On the large corpora the
  batch is sized to fit a 24 GB card: 2 traces for depot and gripper, 8 for
  blocksworld, 7 for hanoi, 10 for npuzzle; the batch is in the row label
  [LP]. On the small corpora the rows record batch 128 with 3 to 8 training
  traces, so a fold is one batch.
- **Depot and gripper at 70% size.** The 70% rows (560x420) were a stopgap
  while the 96 GB cards were queued [SQ]. The original-size 600 s rows are the
  ones that follow the setup; both sizes are shown in section 4 and agree.
- **Degenerate models** (empty effects), scored as they are: see the
  "Degenerate models" column of section 4.1 (at 600 s: npuzzle 11, hanoi 2,
  gripper 1 at each size; at 5,000 epochs: gripper 1 at 70% and 5 at original
  size).
- **600 s rows are budget-limited**: every one stopped on the clock (section
  4.1).
- **Test states of the small corpora.** The folds were frozen under the old
  rule and re-scored under `min_distinct` [SQ]. While this report was
  computed, another session was re-merging the 5,000-epoch rows, so those rows
  may carry the run's own scoring; the "Predictive scores" column of section
  3.2 says which. Solved, false plans, precision, recall, epochs and times are
  not affected by the scoring rule.
- **The VLM is not reproducible** at temperature 0 across batching conditions
  [TP], [LQ]; within one cache every occurrence of an image gets the same
  answer.
- **Object list.** The classifier is given the problem's declared objects; no
  object-detection call is made [OD].
- **Simulated flips** of one fold reuse the draws of the previous fold shifted
  by one state; the three seeds do not overlap [SIM].
- Large blocksworld was first classified under four prompt orders; those 2,577
  calls were discarded and the corpus classified again [LQ].

Still running or not run:

| Item | State | Source |
|---|---|---|
| Large corpora, ROSAME-I 26, size 10 | running; estimate for all size-10 rows: 2026-12-10 08:00 | [LP] |
| Large corpora, ROSAME-I 26, size 50 | queued; estimate 2026-12-15 12:00 | [LP] |
| Large corpora, ROSAME-I 26, size 100 | queued; estimate 2026-12-25 | [LP] |
| Large corpora, ROSAME-I 26, sizes 500 and 2,000 | not planned | [LP] |
| Small corpora, depot and gripper, original size, 5,000 epochs | done, 30 of 30 cells per arm in the main tree; the re-score of their predictive values was still in progress at the snapshot (gripper carries the run's own scoring; its test states are the same under both rules [SQ]) | this report, sections 3.2 and 4.1 |
| Pixel arms on simulated data | not run | [SIM] |
| CDPS, ROSAME-I 24 | not run, by the setup | [T] |

The account's GPU limit is now 4 cards at a time (it was 7 on 2026-12-05),
which is what the estimates above assume [LP]. Runs save a checkpoint every
1,800 s, so a preempted run resumes [LP].

---

## 9. Where a computed number differs from a source document

Compared: every solved, false-plans, precision and recall figure and the
predictive figures of [SQ]'s result tables (600 s rows, original-size rows,
"600 s against 5,000 epochs", minutes per run), [SIM]'s summary table and
[LQ]'s five per-domain tables.

| # | Source | Source says | Computed here | Note |
|---|---|---|---|---|
| 1 | [SQ], table "600 s against 5,000 epochs", hanoi, ROSAME-I 26, 5,000 epochs | app. precision 0.76, eff. recall 0.83, under `min_distinct` | 0.77 and 0.84 | The source's two values equal the run's own scoring under the old rule, not the re-scored ones |
| 2 | [SQ], same table, npuzzle, ROSAME-I 26, 5,000 epochs | app. precision 0.61, eff. recall 0.77, under `min_distinct` | 0.68 and 0.82 | Same cause: 0.61 and 0.77 are the old-rule scores over the 24 cells of the four folds that had test states |
| 3 | Main result tree at the snapshot | | | On 2026-12-09 the 5,000-epoch rows of the small experiment were merged again from their out roots, which put the runs' own (old-rule) predictive scores back into the main tree (for example blocksworld ROSAME-I 26 app. precision 0.56 instead of 0.58; npuzzle fold 1 undefined again). This report takes the re-scored values of the same runs from `benchmark/running_results_small10_teststates_min_distinct`; the main tree needs its re-score merge repeated |
| 4 | [SIM], interior flip rate per column | VLM 0.10 / 2.90 / 0.00 / 0.87 / 0.13% | 0.07 / 2.32 / 0.00 / 0.69 / 0.10% | Not a disagreement: section 5 computes the rate over all training states, ground-truth endpoints included |
| 5 | [LP], planned hours per depot run at size 10 | 3.5 without MILP, 4.8 with | 3.1 to 3.3, 4.8 to 5.0 | Plan against measurement |

No other difference: the remaining figures compared are equal to two decimals.

New in this report, not yet in any source document: the original-size
5,000-epoch rows of depot and gripper on the small corpora (section 4), and
the ROSAME-I 26 rows on the large corpora (section 7).

---

## Reproduce

```bash
python -m benchmark.image_results_report --out tables.md
```

It reads `benchmark/running_results/<domain>/<experiment>/testing/fold*_numtrajs*/fold_result.json`
for the small experiment, its `TO=600__sim-small10__...` counterparts and the
large experiment, plus rows not yet merged from the out roots matching
`running_results_small10_pixel26_ep5000native_*` and
`running_results_large_pixel26_*`, and writes every table above. For a small
row that carries its run's own predictive scores it takes the re-scored
values of the same run from `benchmark/running_results_small10_teststates_min_distinct`
(same cell, label and learning time). The result trees were being updated by
other sessions at the snapshot, so a later run can show more rows.

## Appendix: rows found

| Corpus | Domain | Row label | Rows | Rows per training size | Rows read from |
|---|---|---|---|---|---|
| small | blocksworld | `PISAM` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | blocksworld | `PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | blocksworld | `ROSAME-I_26__res=native__ep=5000__mode=fixed` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | blocksworld | `ROSAME-I_26__res=native__ep=5000__mode=fixed__budget=none` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | blocksworld | `ROSAME-I_MILP_26__res=native__ep=5000__mode=fixed` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | blocksworld | `ROSAME-I_MILP_26__res=native__ep=5000__mode=fixed__budget=none` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | blocksworld | `ROSAME_24` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | blocksworld | `ROSAME_MILP_24` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | depot | `PISAM` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | depot | `PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | depot | `ROSAME-I_26__res=420__ep=5000__mode=fixed` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | depot | `ROSAME-I_26__res=420__ep=5000__mode=fixed__budget=none` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | depot | `ROSAME-I_26__res=native__ep=5000__mode=fixed` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | depot | `ROSAME-I_26__res=native__ep=5000__mode=fixed__budget=none` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | depot | `ROSAME-I_MILP_26__res=420__ep=5000__mode=fixed` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | depot | `ROSAME-I_MILP_26__res=420__ep=5000__mode=fixed__budget=none` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | depot | `ROSAME-I_MILP_26__res=native__ep=5000__mode=fixed` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | depot | `ROSAME-I_MILP_26__res=native__ep=5000__mode=fixed__budget=none` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | depot | `ROSAME_24` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | depot | `ROSAME_MILP_24` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | gripper | `PISAM` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | gripper | `PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | gripper | `ROSAME-I_26__res=420__ep=5000__mode=fixed` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | gripper | `ROSAME-I_26__res=420__ep=5000__mode=fixed__budget=none` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | gripper | `ROSAME-I_26__res=native__ep=5000__mode=fixed` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | gripper | `ROSAME-I_26__res=native__ep=5000__mode=fixed__budget=none` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | gripper | `ROSAME-I_MILP_26__res=420__ep=5000__mode=fixed` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | gripper | `ROSAME-I_MILP_26__res=420__ep=5000__mode=fixed__budget=none` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | gripper | `ROSAME-I_MILP_26__res=native__ep=5000__mode=fixed` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | gripper | `ROSAME-I_MILP_26__res=native__ep=5000__mode=fixed__budget=none` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | gripper | `ROSAME_24` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | gripper | `ROSAME_MILP_24` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | hanoi | `PISAM` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | hanoi | `PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | hanoi | `ROSAME-I_26__res=native__ep=5000__mode=fixed` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | hanoi | `ROSAME-I_26__res=native__ep=5000__mode=fixed__budget=none` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | hanoi | `ROSAME-I_MILP_26__res=native__ep=5000__mode=fixed` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | hanoi | `ROSAME-I_MILP_26__res=native__ep=5000__mode=fixed__budget=none` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | hanoi | `ROSAME_24` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | hanoi | `ROSAME_MILP_24` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | npuzzle | `PISAM` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | npuzzle | `PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | npuzzle | `ROSAME-I_26__res=native__ep=5000__mode=fixed` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | npuzzle | `ROSAME-I_26__res=native__ep=5000__mode=fixed__budget=none` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | npuzzle | `ROSAME-I_MILP_26__res=native__ep=5000__mode=fixed` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | npuzzle | `ROSAME-I_MILP_26__res=native__ep=5000__mode=fixed__budget=none` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | npuzzle | `ROSAME_24` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| small | npuzzle | `ROSAME_MILP_24` | 30 | 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5 | main tree |
| large | blocksworld | `PISAM` | 25 | 10: 5, 50: 5, 100: 5, 500: 5, 2000: 5 | main tree |
| large | blocksworld | `PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add__m=4` | 25 | 10: 5, 50: 5, 100: 5, 500: 5, 2000: 5 | main tree |
| large | blocksworld | `ROSAME_24` | 25 | 10: 5, 50: 5, 100: 5, 500: 5, 2000: 5 | main tree |
| large | blocksworld | `ROSAME_MILP_24` | 25 | 10: 5, 50: 5, 100: 5, 500: 5, 2000: 5 | main tree |
| large | depot | `PISAM` | 25 | 10: 5, 50: 5, 100: 5, 500: 5, 2000: 5 | main tree |
| large | depot | `PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add__m=4` | 25 | 10: 5, 50: 5, 100: 5, 500: 5, 2000: 5 | main tree |
| large | depot | `ROSAME-I_26__res=native__ep=5000__mode=fixed__bs=2__budget=none` | 5 | 10: 5 | main tree |
| large | depot | `ROSAME-I_26__res=native__ep=5000__mode=fixed__bs=2__to=3600` | 5 | 10: 5 | main tree |
| large | depot | `ROSAME-I_MILP_26__res=native__ep=5000__mode=fixed__bs=2__budget=none` | 5 | 10: 5 | main tree |
| large | depot | `ROSAME-I_MILP_26__res=native__ep=5000__mode=fixed__bs=2__to=3600` | 4 | 10: 4 | main tree |
| large | depot | `ROSAME_24` | 25 | 10: 5, 50: 5, 100: 5, 500: 5, 2000: 5 | main tree |
| large | depot | `ROSAME_MILP_24` | 25 | 10: 5, 50: 5, 100: 5, 500: 5, 2000: 5 | main tree |
| large | gripper | `PISAM` | 25 | 10: 5, 50: 5, 100: 5, 500: 5, 2000: 5 | main tree |
| large | gripper | `PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add__m=4` | 25 | 10: 5, 50: 5, 100: 5, 500: 5, 2000: 5 | main tree |
| large | gripper | `ROSAME-I_26__res=native__ep=5000__mode=fixed__bs=2__budget=none` | 3 | 10: 3 | main tree |
| large | gripper | `ROSAME-I_26__res=native__ep=5000__mode=fixed__bs=2__to=3600` | 3 | 10: 3 | main tree |
| large | gripper | `ROSAME_24` | 25 | 10: 5, 50: 5, 100: 5, 500: 5, 2000: 5 | main tree |
| large | gripper | `ROSAME_MILP_24` | 25 | 10: 5, 50: 5, 100: 5, 500: 5, 2000: 5 | main tree |
| large | hanoi | `PISAM` | 25 | 10: 5, 50: 5, 100: 5, 500: 5, 2000: 5 | main tree |
| large | hanoi | `PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add__m=4` | 25 | 10: 5, 50: 5, 100: 5, 500: 5, 2000: 5 | main tree |
| large | hanoi | `ROSAME_24` | 25 | 10: 5, 50: 5, 100: 5, 500: 5, 2000: 5 | main tree |
| large | hanoi | `ROSAME_MILP_24` | 25 | 10: 5, 50: 5, 100: 5, 500: 5, 2000: 5 | main tree |
| large | npuzzle | `PISAM` | 25 | 10: 5, 50: 5, 100: 5, 500: 5, 2000: 5 | main tree |
| large | npuzzle | `PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add__m=4` | 25 | 10: 5, 50: 5, 100: 5, 500: 5, 2000: 5 | main tree |
| large | npuzzle | `ROSAME_24` | 25 | 10: 5, 50: 5, 100: 5, 500: 5, 2000: 5 | main tree |
| large | npuzzle | `ROSAME_MILP_24` | 25 | 10: 5, 50: 5, 100: 5, 500: 5, 2000: 5 | main tree |
