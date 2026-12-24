# ROSAME-I 26 on the large image corpora (Qwen3.8-27B thinking on, init+final)

Started 2026-12-08. Task: both ICAPS-26 pixel arms (`rosame_i_26`,
`rosame_i_milp_26`) on the five large corpora, training sizes 10, 50 and 100,
5 folds, original image size, 5,000 epochs with no time limit, one seed; each
run also yields the model it would have emitted at 3,600 s. This file is the
step log, the plan and later the report.

## Inputs (another session's, read only)

- Cluster folder `~/projects/VIP-large-img`; corpora
  `benchmark/data/<domain>/large2500__vlm=qwen3.8-27b__reason=on__fs=shared__setup=init_final`
  (2,500 problems each).
- Frozen folds `benchmark/running_results_image_src/<domain>/large-corpora__image__vlm=qwen3.8-27b__reason=on__fs=shared__setup=init_final/`:
  5 disjoint folds of 2,000 training / 500 test problems, `init_final`,
  `test_states_rule: min_distinct`, cells for sizes 10, 50, 100, 500, 2,000.
  On 2026-12-08 01:15 blocksworld, depot, gripper and hanoi had all 25 cells;
  npuzzle had folds 0 and 1 (its freeze job was running).
- Nothing is written there. Own cluster folder: `~/projects/VIP-large-pixel`.

| Domain | Frame size | Frames per trajectory in a size-100 cell (min / median / max) |
|---|---|---|
| blocksworld | 480x480 | 11 / 13 / 14 |
| depot | 800x600 | 15 / 17 / 19 |
| gripper | 800x600 | 12 / 17 / 21 |
| hanoi | 630x225 | 10 / 16 / 21 |
| npuzzle | 187x187 | 11 / 15 / 19 |

## What changed in the code (commit 6758e8a4b)

1. **Host memory.** `rosame26_data.normalisation_stats` stacked every frame of
   the corpus in RAM (2,500 problems at 800x600 is about 240 GB as float32).
   The statistic is now accumulated one frame at a time (`streaming_stats`,
   float64 sums; equal to the stacked statistic to 1e-5 in the test). It is
   computed once per corpus in a CPU job (`benchmark/rosame26_norm_cache.py`,
   `scripts/cluster_image/norm_cache.sbatch`) and cached outside the corpus
   folder (`--norm-cache-dir`). The loader already held only the cell's
   training traces; nothing else reads the whole corpus.
2. **Batching.** `Rosame26Trainer` already trains in mini-batches when the
   fold is larger than the batch (seeded `DataLoader` shuffle over traces).
   Verified by new tests on a fold larger than its batch: every trace once per
   epoch; batch order and losses reproducible from the seed; the epoch record
   is the mean over the epoch's batches; on a solving epoch every batch is
   offered to the MILP and one solve runs per epoch; the per-epoch hook (stop
   rule, best-checkpoint tracking, snapshot) fires once per epoch, not per
   batch; `lengths[indices]` was already tested. Not changed: the epoch record
   weighs batches equally (upstream's rule), so a short last batch counts as
   much as a full one. A batch size other than 128 is in the row label
   (`__bs=<n>`); every row records `batch_size`, `effective_batch_size` and
   `steps_per_epoch`.
3. **Time-limited row from the same run.** `--snapshot-seconds 3600`: at the
   first epoch boundary after 3,600 s the runner emits the model a run stopped
   by that clock would have emitted, and goes on to 5,000 epochs
   (`TimeLimitSnapshot` over the existing `SnapshotWriter`). The rule is the
   one the 600 s rows used (`--budget-mode fixed`: the model at the stopping
   epoch, not a best-loss checkpoint, with the same degenerate-model check);
   `converge` mode refuses the option. A test shows a run that renders its
   model mid-way ends with the same loss history and the same schema weights
   as one that does not. The snapshot is scored as its own row, labelled
   `...__to=3600` in place of `__budget=none`, with the epochs reached at that
   moment in `ran_epochs`. A run that ends before 3,600 s gets a `__to=3600`
   row that repeats its scores and says so (`reached_limit: false`,
   `same_model_as`).
4. **No idle card during evaluation.** Scoring a row on 500 test problems
   takes minutes and needs no GPU (the VLM arms' logs: 4 to 6 minutes for the
   planning step alone in gripper). `backfill_baseline.py --defer-evaluation`
   learns, saves the models and leaves the rows in the cell's
   `pending_rows.json`; `--evaluate-pending` scores them later in a CPU job.

## Size-10 measurements (submitted 2026-12-08 01:40)

Commit `4ea802e54` at `bgu:projects/VIP-large-pixel` (code only).

- Corpus statistic, one CPU job per domain (`norm_cache.sbatch`, 2 CPUs, 8 GB):
  jobs 25202735 (blocksworld), 25202736 (hanoi), 25202737 (npuzzle), 25202738
  (depot), 25202739 (gripper); cache under `benchmark/norm_cache/` of the own
  folder.
- Probes on the fold-0, size-10 cell of each domain, each a single-run GPU
  task that starts when its domain's statistic exists (`pixel_cell.sbatch`,
  `--defer-evaluation`, row tag `probe`, 12 GB host memory, 4 CPUs): ROSAME-I
  26 for 100 epochs at two batch sizes, and ROSAME-I 26+MILP for 150 epochs
  (100 solving) at the smaller one.

| Domain | Batch (card) for 100 epochs without MILP | With MILP, 150 epochs |
|---|---|---|
| blocksworld | 10 (48 GB Ada) 25202740; 5 (RTX 4090) 25202741 | 5 (RTX 4090) 25202742 |
| hanoi | 10 (48 GB Ada) 25202743; 5 (RTX 4090) 25202744 | 5 (RTX 4090) 25202745 |
| npuzzle | 10 (RTX 4090) 25202746 | 10 (RTX 4090) 25202747 |
| depot | 4 (48 GB Ada) 25202748; 2 (RTX 4090) 25202749 | 2 (RTX 4090) 25202750 |
| gripper | 4 (48 GB Ada) 25202751; 2 (RTX 4090) 25202752 | 2 (RTX 4090) 25202753 |

The batch sizes are first guesses from the small corpora's peaks (MiB per
trajectory x longest trajectory, scaled by pixel count); the probes replace
them with measurements. Plan and ETA follow the results.

## Size-10 measurements: results (2026-12-08 01:54)

All 5 statistic jobs and all 14 probes ended COMPLETED, exit code 0, no error
in any log. Statistic jobs: 2.5 min (npuzzle) to 21 min (gripper) for 31,425
to 42,579 frames. In every probe cell the longest trajectory equals the
longest of the size-50 and size-100 cells (14 frames in blocksworld, 21 in
hanoi and gripper, 19 in depot and npuzzle), and a batch is padded to the
fold's longest trajectory, so the GPU peaks below hold for every size.

| Domain | Batch | Card | Peak GPU memory | Seconds per epoch, 10 traces, no MILP | Extra seconds per solving epoch (of which solver) | Host memory peak |
|---|---|---|---|---|---|---|
| blocksworld | 10 | 48 GB Ada | 24.1 GB | 0.53 | | 2.3 GB |
| blocksworld | 5 | RTX 4090 | 13.4 GB | 0.65 | 0.54 (0.39) | 2.1 GB |
| hanoi | 10 | 48 GB Ada | 26.8 GB | 0.67 | | 2.3 GB |
| hanoi | 5 | RTX 4090 | 13.9 GB | 0.94 | 1.17 (0.87) | 2.1 GB |
| npuzzle | 10 | RTX 4090 | 6.6 GB | 1.26 | 2.96 (2.09) | 1.9 GB |
| depot | 4 | 48 GB Ada | 32.0 GB | 1.77 | | 3.8 GB |
| depot | 2 | RTX 4090 | 16.1 GB | 2.49 | 0.98 (0.85) | 3.6 GB |
| gripper | 4 | 48 GB Ada | 32.2 GB | 1.79 | | 3.2 GB |
| gripper | 2 | RTX 4090 | 17.8 GB | 1.87 | 0.47 (0.37) | 2.9 GB |

Seconds per epoch are `training_seconds` over the epochs run and include
loading the 10 traces and building the network (a few seconds in 50 to 250),
so they are slightly high. The MILP arm's GPU peak equals the DL arm's.
Evaluation time on 500 test problems: being measured in a CPU job (25203083).

## Plan (written 2026-12-08 02:10, not submitted)

**Batch per domain.** The 48 GB Ada cards had two-day queues this week and
the RTX 4090s were idle by the dozen, so every batch is sized to fit a 24 GB
card and the jobs accept `rtx_4090|rtx_6000`:

| Domain | Batch (traces) | Expected GPU peak | Steps per epoch at 10 / 50 / 100 | Why |
|---|---|---|---|---|
| blocksworld | 8 | about 20 GB (2.15 GB per trace + 2.6) | 2 / 7 / 13 | largest that leaves 4 GB on a 24.5 GB card |
| hanoi | 7 | about 19 GB (2.6 GB per trace + 1.0) | 2 / 8 / 15 | same; 8 would reach 21.6 GB |
| depot | 2 | 16.1 GB (measured) | 5 / 25 / 50 | 3 would need 24 GB; batch 5 fits 48 GB (40 GB) and is 29% faster per epoch, but those cards are the scarce ones |
| gripper | 2 | 17.8 GB (measured) | 5 / 25 / 50 | 3 would need 25 GB; batch 4 on 48 GB is only 4% faster per epoch |
| npuzzle | 10 | 6.6 GB (measured) | 1 / 5 / 10 | three runs share one RTX 4090 under MPS (measured on the small corpus: 3.4x to 3.9x the throughput at 4 runs); a batch of 32 would fill the card with one run at 13% GPU utilisation |

The authors' batch is 128 traces; every batch here is smaller, and the batch
is in the row label (`__bs=<n>`).

**Jobs.** One run per task (`pixel_cell.sbatch`; npuzzle in packs of three
through `pixel_pack.sbatch` under MPS), `--epochs 5000 --budget-mode fixed
--learn-timeout 1000000 --snapshot-seconds 3600 --batch-size <b>
--norm-cache-dir benchmark/norm_cache --defer-evaluation --row-tag
budget=none`, 24 GB host memory at most (12 GB for sizes 10 and 50; a
size-100 fold of depot or gripper holds about 11 GB of frames), default CPUs.
A GPU task ends when training ends; one CPU job per run then scores its two
rows (`--evaluate-pending`). Out roots, one per domain and arm:
`benchmark/running_results_large_pixel26_<domain>_<arm>`. Rows:
`ROSAME-I_26__res=native__ep=5000__mode=fixed__bs=<b>__budget=none` and
`...__bs=<b>__to=3600`, and the same for `ROSAME-I_MILP_26`.

**Queue order.** Sizes ascending inside every array, so all size-10 and
size-50 rows of all domains exist before the size-100 runs dominate; depot
and gripper at `nice` 0, blocksworld and hanoi 5, npuzzle 10 (packed, it
needs few slots), so no domain is starved. Npuzzle is added when its freeze
has all five folds (4 of 5 at 02:10).

**Cost**, from the measured seconds per trace and epoch (they scale with the
number of traces) and the measured MILP extra per solving epoch:

| Domain | Hours per run without MILP at 10 / 50 / 100 | With MILP | Card-hours, 30 runs |
|---|---|---|---|
| blocksworld | 0.9 / 4.5 / 9.0 | 1.6 / 5.3 / 9.8 | 156 |
| hanoi | 1.3 / 6.5 / 13.1 | 2.9 / 8.1 / 14.7 | 233 |
| depot | 3.5 / 17.3 / 34.6 | 4.8 / 18.6 / 35.9 | 574 |
| gripper | 2.6 / 13.0 / 26.0 | 3.2 / 13.6 / 26.6 | 425 |
| npuzzle | 1.8 / 8.8 / 17.5 | 5.8 / 12.8 / 21.6 | 341 unshared, about 115 packed by three |
| Total | | | about 1,500 |

Size 100 is 62% of the cost, size 50 31%, size 10 6%.

**ETA.** About 1,500 card-hours on 7 slots is 9 days if every slot is ours
around the clock: about 2026-12-17, later for whatever the other sessions'
jobs and the low-priority small-corpora runs take. All size-10 rows: about one
day after start; all size-50 rows: about three and a half days.

**Risks and what would cut the cost.**
- A run has no mid-run checkpoint: a preemption loses the whole run (up to 36
  hours for depot at size 100). On RTX 4090 nodes one preemption was seen in
  the last three days (a 3-minute-old pack); on the 48 GB and 96 GB nodes ten.
  If long runs get preempted, checkpoint and resume in the trainer is the fix
  and is not built.
- The 3,600 s snapshot comes before 5,000 epochs in every run except
  blocksworld at size 10 without MILP (about 54 minutes), whose two rows will
  be identical and marked so.
- Dropping size 100 leaves about 570 card-hours (3.5 days); three folds
  instead of five leaves about 900 (5.5 days); depot at batch 5 on 48 GB cards
  would save about 160 card-hours if those cards were available.

Evaluation time measured (job 25203083, CPU, 4 cores): 11 min 48 s to score
one gripper row on its fold's 500 test problems.

## Submitted (2026-12-09 00:10)

User approval relayed 2026-12-09. Re-checked first: all five large corpora
have their 25 frozen cells and 5 test-state files (npuzzle included); the
queue held only the low-priority original-size small-corpora runs (4 running
on 96 GB cards, 26 pending); every GPU task asks for at most 24 GB host memory
and 4 CPUs (packs: the default 6) and ends when its training ends; scoring
runs in CPU tasks chained to the GPU tasks by `--dependency=aftercorr`, so
nothing on a card waits for the laptop.

Commit `eeddff192` (scripts) over `4ea802e54` at `bgu:projects/VIP-large-pixel`.
Out roots `benchmark/running_results_large_pixel26_<domain>_<arm>`. Arguments:
`--epochs 5000 --budget-mode fixed --learn-timeout 1000000 --snapshot-seconds 3600 --batch-size <b> --norm-cache-dir benchmark/norm_cache --defer-evaluation --row-tag budget=none`.
One array of 5 single-run tasks per (size, domain, arm)
(`pixel_cell.sbatch` over `image_large_qwen_pixel_cell_manifest.csv`), npuzzle
in 4 packs of up to 3 runs per size (`pixel_pack.sbatch` under MPS over
`image_large_qwen_npuzzle_pixel_pack_manifest.csv`); cards
`rtx_4090|rtx_6000`, not `cs-4090-09`. Each GPU array has a CPU scoring array
(`pixel_eval.sbatch`, 4 CPUs, 8 GB). `nice` = 20 x size rank + 0 (depot,
gripper) / 5 (blocksworld, hanoi) / 10 (npuzzle), so every size-10 run comes
before any size-50 run.

| Size | Limit, host memory | depot | gripper | blocksworld | hanoi | npuzzle packs |
|---|---|---|---|---|---|---|
| 10 | 12 h, 12 GB | 25236395 / 25236397 | 25236399 / 25236401 | 25236403 / 25236405 | 25236407 / 25236409 | 25236411 |
| 50 | 36 h, 12 GB | 25236413 / 25236415 | 25236417 / 25236419 | 25236421 / 25236423 | 25236425 / 25236427 | 25236429 |
| 100 | 3.5 d, 24 GB | 25236431 / 25236433 | 25236435 / 25236437 | 25236439 / 25236441 | 25236443 / 25236445 | 25236447 |

Each cell is "ROSAME-I 26 / +MILP"; the scoring array of a GPU array is the
next job id (25236550 for the last npuzzle array). Npuzzle pack limits: 1 d,
2.5 d, 5 d; 24 GB.

**The per-user GPU limit is now 4, not 7.** The `gpu-part` QoS read
`gres/gpu=7` on 2026-12-05 and reads `gres/gpu=4` on 2026-12-09. The four
original-size small-corpora tasks running at submission held all four slots,
so no large-corpora task started at once. Those small runs (26 pending, about
22 card-hours) were moved from `nice` 1000 to 15: after every size-10 run,
before any size-50 run, so neither side starves the other.

**ETA at 4 slots**, one run per card as submitted (card-hours: size 10 about
117, size 50 about 471, size 100 about 914):

| Size | Card-hours | Complete by about |
|---|---|---|
| 10 | 117 | 2026-12-10 08:00 |
| 50 | 471 (after 22 for the small-corpora runs) | 2026-12-15 12:00 |
| 100 | 914 | 2026-12-25 |

With the limit on slots rather than cards, sharing a large card is what
shortens this: four depot or gripper runs fit one 96 GB card (16 to 18 GB
each) and two fit a 48 GB card, and depot measured 2.5x the throughput at
four runs under MPS on the small corpus. Not done: it changes the packing
level and puts the runs on the scarce large cards, so it is put to the
coordinator first.

## Checkpoint and resume (commit 4bebc1a71, 2026-12-09)

`Rosame26Trainer` saves its state at an epoch boundary, at most every
`checkpoint_seconds` (`backfill_baseline.py --checkpoint-seconds`, 1,800 s in
these runs), to `<cell>/baseline_models/<arm>/seed_<seed>/checkpoint.pt`
(written to a temporary file and renamed), and continues from that file when
it exists at the start of training. Saved: the network and the schema heads,
the optimiser, the torch (CPU and CUDA), numpy and python RNG states, the
batch-order generator of the loader, the loss history and epoch count (the
MILP schedule and the pseudo-label decay are functions of the epoch), the
MILP repairer's pseudo-labels and solve record, and the runner's state: the
time already used and the 3,600 s snapshot if already taken. On resume the
runner moves its clock back by the time already used, so `training_seconds`,
the row's `learning_time_seconds` and the snapshot's moment cover the whole
run; the row records `elapsed_before_resume_seconds` and
`resumed_from_epoch`. A checkpoint written under other parameters is refused.
The file is deleted when the run ends. Refused in `converge` mode and with
more than one seed.

Tests (`src/milp/test_rosame26_training.py`): a run killed after its fourth
epoch and resumed from the checkpoint of its third ends with the same loss
history, network weights and schema heads as an uninterrupted run, on a fold
larger than its batch, without a repairer and with one that carries state;
the caller's state travels with the checkpoint; a checkpoint of other
parameters raises; nothing is written before the interval. A restored
snapshot is not taken again. These run on CPU: on a GPU a resumed run
continues from identical state, but cuDNN does not promise bit-identical
arithmetic across processes.

Not tested: the real `Rosame26MipRepairer`'s state round trip (its two new
methods hand over the label store and the solve record; the trainer test uses
a stand-in repairer). Two tests of `src/milp/test_rosame26_repairer.py` and
the 13 of `test_gate3_milp_parity.py` fail on this laptop with "no saved
trajectory for problem3": they read a local corpus whose prepared files are
not there; not caused by this change, not fixed.

## Resubmitted with checkpointing (2026-12-09 00:25)

No task of the first submission had started (the four slots were held by the
small-corpora runs), so all 54 of its pending arrays were cancelled and the
same plan resubmitted from a second folder, `bgu:projects/VIP-large-pixel-ck`
(commit `4bebc1a71`, script `submit_large.sh` there), with
`--checkpoint-seconds 1800` added; the statistic cache is read from the first
folder. Out roots: `projects/VIP-large-pixel-ck/benchmark/running_results_large_pixel26_<domain>_<arm>`.
A preempted task is requeued by the scheduler and resumes from its
checkpoint. A slip on the way: the first resubmission command cancelled the
arrays and then failed to find its script (written to another login node's
`/tmp`); the script was recreated in the project folder and run two minutes
later. The job ids of the table above are void; these replace them:

| Size | depot | gripper | blocksworld | hanoi | npuzzle packs |
|---|---|---|---|---|---|
| 10 | 25237071 / 25237073 | 25237075 / 25237078 | 25237080 / 25237082 | 25237106 / 25237108 | 25237110 |
| 50 | 25237112 / 25237114 | 25237116 / 25237118 | 25237120 / 25237122 | 25237124 / 25237126 | 25237128 |
| 100 | 25237130 / 25237132 | 25237134 / 25237136 | 25237138 / 25237140 | 25237142 / 25237144 | 25237146 |

Each cell is "ROSAME-I 26 / +MILP" training arrays; scoring arrays: the next
job id, except gripper size 10 (25237077, 25237079), blocksworld size 10
(25237081, 25237104). Limits, memory, cards and `nice` as in the first
submission. ETA unchanged (size 10 about 2026-12-10 08:00, size 50 about
2026-12-15, size 100 about 2026-12-25 at four slots).

Local repository slip, repaired: a `git stash` / `git stash pop` pair run by
mistake found nothing to stash and applied an old unrelated stash
(`stash@{0}`, "WIP: shared-metrics report") onto `.gitignore` and
`benchmark/evaluation/experiment_report.py` with conflicts. Both files were
restored from HEAD; the working tree had no tracked change before or after,
and the stash entry is still there.

## State on 2026-12-09 17:35 and first rows

Finished and scored: depot size 10, both arms, 5 of 5 folds (training arrays
25237071 and 25237073, scoring 25237072 and 25237074); gripper size 10
without MILP, 3 of 5 folds (25237075, scoring 25237077). Every finished
training and scoring task ended COMPLETED with exit code 0; no log holds a
traceback or an out-of-memory error; no checkpoint file is left behind. No
GPU task of ours has run since about 17:15: every pending training array
waits with reason Priority and the scheduler gives one start estimate for all
of them, 2026-12-10 19:00. Many GPU nodes are flagged for maintenance
(`mixed-`), three RTX 4090 nodes are drained or draining and two nodes are
down. Nothing was cancelled or resubmitted.

Pull and merge, repeatable (a later run adds the rows that exist by then):

```bash
scripts/cluster_image/pull_large_pixel.sh
python -m benchmark.merge_result_roots --config benchmark/image_result_sources_large_qwen_pixel.yaml
```

The pull copies rows, models and hardware records into
`benchmark/running_results_large_pixel26_<domain>_<arm>/`; the merge puts the
two rows of every finished run into
`benchmark/running_results/<domain>/large-corpora__image__vlm=qwen3.8-27b__reason=on__fs=shared__setup=init_final/`
beside the VLM arms. The rows were scored on the cluster on the frozen
`min_distinct` test states.

First rows, size 10 (10 training trajectories, 500 test problems per fold),
means over the cells that exist; the VLM arms of the same cells beside them:

| Domain | Row | Cells | Solved | False plans | Precision / recall | Epochs | Hours of training |
|---|---|---|---|---|---|---|---|
| depot | ROSAME-I 26, batch 2, 5,000 epochs | 5 of 5 | 87% | 3% | 0.91 / 0.91 | 5000 | 3.1 to 3.3 |
| depot | ROSAME-I 26, batch 2, at 3,600 s | 5 of 5 | 43% | 3% | 0.84 / 0.72 | 1542 to 1602 | 1.0 |
| depot | ROSAME-I 26+MILP, batch 2, 5,000 epochs | 5 of 5 | 86% | 8% | 0.92 / 0.92 | 5000 | 4.8 to 5.0 |
| depot | ROSAME-I 26+MILP, batch 2, at 3,600 s | 5 of 5 | 86% | 8% | 0.92 / 0.92 | 1020 to 1065 | 1.0 |
| depot | PI-SAM / NPI-SAM / ROSAME / ROSAME+MILP | 5 | 56% / 99% / 46% / 44% | | | | |
| gripper | ROSAME-I 26, batch 2, 5,000 epochs | 3 of 5 | 39% | 13% | 1.00 / 0.78 | 5000 | 2.5 |
| gripper | ROSAME-I 26, batch 2, at 3,600 s | 3 of 5 | 0% | 6% | 1.00 / 0.58 | 1903 to 2032 | 1.0 |
| gripper | PI-SAM / NPI-SAM / ROSAME / ROSAME+MILP | 5 | 68% / 100% / 100% / 100% | | | | |

Gripper's pixel rows are partial (3 of 5 folds) and gripper with MILP has no
row yet; the other three domains have none. The measured hours match the plan
(depot 3.5 and 4.8 planned, gripper 2.6).

## First real interruption of two runs (2026-12-11 11:59)

The coordinator requeued two running tasks with `scontrol requeue`, with the
user's approval, to free two GPU slots for another session's servers:
`L50-gripper-dl` 25237116_61 (gripper, fold 0, size 50, ROSAME-I 26; 5 h 58 min
in, on `ise-4090-08`) and `L50-depot-milp` 25237114_58 (depot, fold 4, size
50, ROSAME-I 26+MILP; 6 h 43 min in, on `ise-4090-13`). Both went back to
pending (`QOSMaxGRESPerUser`).

State of their checkpoints, read while they were pending (CPU job
`inspect_ckpt.py` in the cluster folder):

| Run | Checkpoint saved | Epoch | Time used | 3,600 s snapshot | MILP solves recorded | Last loss |
|---|---|---|---|---|---|---|
| gripper fold 0, size 50, ROSAME-I 26 | 11:34 | 2,096 | 19,945 s | taken at epoch 368 (3,601 s) | none (DL arm) | 5.2248 |
| depot fold 4, size 50, ROSAME-I 26+MILP | 11:49 | 1,811 | 23,564 s | taken at epoch 280 (3,607 s) | 1,761 (= 1,811 - 50 warm-up) | 9.6440 |

A checkpoint file is 1.7 GB. Work lost by the requeue: the 25 and 10 minutes
since the last save. The trainer prints nothing when it resumes, so the
resume is verified from the next checkpoint (epoch above the one saved, time
used continuing from the saved value, MILP solve count continuing, snapshot
file not rewritten) and from the finished row (`resumed_from_epoch`,
`elapsed_before_resume_seconds`, 5,000 epochs, the fold's siblings). Outcome:
to be added below when the two tasks restart.

## Switch to the ICAPS-26 image size and batch (decided 2026-12-12)

**Decision (user, 2026-12-12).** The large-corpora image arms are rerun on
images prepared exactly as the ICAPS-26 code prepares them, with the authors'
batch of 128, at all five training sizes (10, 50, 100, 500, 2,000). The
original-size runs are not cancelled: the queued size-100 arrays are moved to
the bottom of the account's queue (`nice=100000`, 2026-12-12 16:20) and run
whenever a slot is free; the running and remaining size-10 and size-50 runs
finish as planned.

**What "as ICAPS-26 does" means.** Neither paper states an image size. The
ICAPS-24 code (`train.py`) resizes the PDDLGym renders with `Resize(64)`
(shorter edge 64, aspect kept). The ICAPS-26 code loads a prepared
`traces.npy` that is not public, scales it to [0, 1], and its blocksworld
augmentation is written for (T, C, 64, 64) tensors; its evaluation resizes
PDDLGym data with `TraceResize` = `Resize((64, 64), BILINEAR)` per frame. The
ICAPS-26 paper uses the ICAPS-24 dataset. We therefore apply `TraceResize`'s
operation to every frame of every domain: `--resize icaps26`
(`AuthorResize.ICAPS26`, commit `a6c5e76ee`). On the cluster's torchvision
0.24.1 our frames equal `TraceResize`'s output exactly (maximum difference 0
on 6 frames of each domain's large corpus). Rows:
`ROSAME-I_26__res=icaps26-64x64__ep=5000__mode=fixed__bs=128__...`, the same
for `ROSAME-I_MILP_26`.

**Runs.** 250: 5 domains x 5 sizes x 5 folds x 2 arms, manifest
`scripts/cluster_image/image_large_qwen_icaps26_pixel_cell_manifest.csv`
(commit `705549bec`), cluster folder `~/projects/VIP-large-px64` (pinned to
that commit), out roots `benchmark/running_results_large_px64_<domain>_<arm>`
(to be used). Steps per epoch at batch 128: 1 for sizes 10 to 100, 4 at 500,
16 at 2,000.

**Measurement first (submitted 2026-12-12 16:5x).** Normalisation statistics
at 64x64: CPU jobs `n64-<domain>` 25492598 / 601 / 604 / 607 / 610, cache in
`../VIP-large-pixel/benchmark/norm_cache`. Then `rate_probe.sbatch` (new):
each copy trains a fixed number of epochs with a 1-second time-limit
snapshot, so the snapshot's time is loading plus one epoch and the rest gives
the training rate; it reports epochs per second per copy and in total, peak
GPU memory, mean GPU use and peak host memory per copy, with 1, 2 or 4 copies
on one RTX 4090 under MPS. Per domain: size 2,000 without MILP (60 epochs,
1 and 2 copies) and size 100 with MILP (150 epochs, 1 and 4 copies). Jobs
`r64-<domain>-2000dl` / `r64-<domain>-100milp`: blocksworld 25492599 / 600,
depot 602 / 603, gripper 605 / 606, hanoi 608 / 609, npuzzle 612 / 613. They
are first in the account's queue after the Gemma 4-E4B server (`scontrol
top`). The plan (packing, card, time limits, order) and the ETA follow from
these numbers.

### Probe results (2026-12-12 to 12-14)

The first ten probes (25492599-613) trained but lost their rows: the runner
wrote `AuthorResize` into the row and `json.dump` failed. Fixed in
`641d0db09` (`AuthorResize` is a `str` enum, recorded as `"icaps26"`), probes
resubmitted as 25500242-251. All on RTX 4090, under MPS. Rates exclude
loading (snapshot method above).

| Domain | Size 2,000, no MILP: s per step (16 steps/epoch) | 2 copies: throughput vs 1 | Peak GPU, batch 128 | Loading, size 2,000 | Size 100 with MILP: s per solving epoch beyond the DL step | Peak GPU, size 100 | Host memory per run |
|---|---|---|---|---|---|---|---|
| blocksworld | 0.19 | 1.63x | 6.0 GB | 150 s | 0.62 | 4.9 GB | 3.7 / 2.0 GB |
| depot | 0.36 | 1.73x | 8.7 GB | 430 s | 1.20 | 6.9 GB | 4.6 / 2.1 GB |
| gripper | 0.24 | 1.51x | 9.1 GB | 420 s | 0.64 | 7.3 GB | 4.9 / 2.1 GB |
| hanoi | 0.37 | 1.63x | 9.7 GB | 145 s | 1.25 | 7.7 GB | 4.7 / 2.1 GB |
| npuzzle | 1.28 | out of memory | 14.5 GB | 76 s | 3.35 | 10.9 GB | 4.4 / 2.2 GB |

Four copies of a size-100 MILP run fit one 24 GB card only in blocksworld
(5.6 epochs/s in total against 1.76 alone, 3.2x). Elsewhere two of the four
ran out of GPU memory; the runner printed `no seed produced a model` and
exited 0, so `pixel_pack.sbatch` now fails a job whose run printed that.
Sanity check against the paper's Table 1 (t/ep with MILP, 1,800 traces of 3
to 9 steps): blocksworld 1.5 to 2.5 s, gripper 2.9 s, 8-puzzle 14.5 s; ours
without MILP, 2,000 traces of up to 14 to 21 frames: 3.0, 3.9 and 20.4 s.

### Plan and submission (2026-12-14 22:20)

Hours per run alone (5,000 epochs; DL arm / MILP arm), from the rates above;
a size-500 run has the batch-128 peak of size 2,000:

| Domain | 10 | 50 | 100 | 500 | 2,000 |
|---|---|---|---|---|---|
| blocksworld | 0.1 / 0.9 | 0.1 / 1.0 | 0.2 / 1.1 | 1.1 / 1.9 | 4.2 / 5.1 |
| depot | 0.2 / 1.8 | 0.3 / 1.9 | 0.4 / 2.1 | 2.0 / 3.7 | 8.1 / 9.8 |
| gripper | 0.1 / 1.0 | 0.2 / 1.0 | 0.3 / 1.1 | 1.4 / 2.2 | 5.5 / 6.4 |
| hanoi | 0.2 / 1.9 | 0.3 / 2.0 | 0.4 / 2.1 | 2.1 / 3.8 | 8.3 / 10.0 |
| npuzzle | 0.5 / 5.1 | 0.9 / 5.5 | 1.4 / 6.0 | 7.1 / 11.7 | 28.4 / 33.0 |

979 GPU-hours run alone; packed, about 700 card-hours (npuzzle 423 of
them). Packs (`image_large_qwen_icaps26_pixel_pack_manifest.csv`, 148 packs,
commit `f4869eac4`): runs of one domain, size and arm, 3 per card in
blocksworld, 2 in depot, gripper and hanoi and in npuzzle up to size 100,
npuzzle 500 and 2,000 alone. Arrays `P64-<size>-<domain>` 25554896-985
(even ids; time limit about 1.5x the pack's expected time, 3 h to 50 h),
each followed by a CPU scoring array `S64-<size>-<domain>` (`aftercorr`).
Arguments: `--epochs 5000 --budget-mode fixed --learn-timeout 1000000
--snapshot-seconds 3600 --batch-size 128 --checkpoint-seconds 1800
--defer-evaluation --row-tag budget=none`, out roots
`benchmark/running_results_large_px64_<domain>_<arm>`. All 64x64 arrays are
above the original-size runs in the account's queue (nice 0, `scontrol
top`, sizes ascending).

**ETA.** The five GPU slots are held by original-size depot size-100 runs
(about 35 h each, 14 to 25 h in on 2026-12-14 22:00), freeing over the next
10 to 21 hours. From then: sizes 10 to 100 about 120 card-hours (about a day
on five cards), all 250 runs about 6 days, so around 21-22 December if the
account keeps five GPUs.

## Outcome of the first interruption: the resume failed (found 2026-12-14 22:13)

Both requeued tasks restarted on 2026-12-12 at 20:50 and ended within a
minute with exit code 0 and no model. A third task had gone the same way:
`L50-depot-dl` 25237112_34 (depot, fold 1, size 50, ROSAME-I 26). Log of each:

    [ROSAME-I 26] seed 8800 failed: RNG state must be a torch.ByteTensor
    [ROSAME-I 26] no seed produced a model

Cause: the trainer loaded the checkpoint with every tensor mapped to the
run's device, so on a GPU the saved CUDA generator states reached
`torch.cuda.set_rng_state_all` as CUDA tensors. The CPU tests could not see
this. The runner took the error for a failed seed, left a row with no model
for the scoring job (which wrote it, all metrics empty) and exited 0, so
SLURM showed COMPLETED. The three checkpoints were not deleted and are
intact (epochs and times in the table above; depot fold 1 not read yet).
This went unnoticed for two days: the size-50 counts in the doc and the
dashboard included these three empty rows as cells.

Fix (commit `5f3cdf670`): tensors return to the device they were saved from,
the generator states are handed over as CPU tensors, and a checkpoint that
cannot be loaded back raises `CheckpointRestoreError` through the runner (the
job fails, the checkpoint stays, no row is written). New tests: a broken
checkpoint raises and is kept; an interrupted run resumes on a GPU (skipped
without CUDA).

Applied on the cluster on 2026-12-14 at 22:15 to both folders that have
queued jobs, by replacing `src/milp/rosame26_training.py` and
`benchmark/baselines/rosame26_runner.py` (old copies kept as
`*.before_resume_fix`); running tasks keep the code they loaded and would
pick up the fix only if requeued. A slip here: the runner copied into
`VIP-large-pixel-ck` was the current one, which imports a name that folder's
older commit does not have, so for about three minutes (22:15 to 22:18) a
task starting there would have failed at import. No task started in that
window. The folder's own runner was restored with only the two-line fix, and
both folders were checked to import.

Then, at 22:20: the three empty rows were removed from their cells'
`fold_result.json` (copies kept as `fold_result.json.null_row_backup`) and the
three runs resubmitted, to resume from their checkpoints: `L50-resume-fix`
25556043 (manifest rows 34, 58, 61), scoring 25556044. A GPU run of the
resume tests is queued as 25556045. Both are first among the account's own
pending jobs. The five running size-100 depot runs (14 to 26 hours in) have
valid checkpoints; if one is requeued it now resumes with the fixed code.
Outcome of the reruns and of the GPU test: to be added below.

2026-12-14 22:21, after the coordinator's answers: the GPU test (25556045)
and the three reruns (25556043) stay first among the account's own pending
jobs. Commits `5f3cdf670` and `bd97931e7` pushed. `~/projects/VIP-large-px64`
holds exactly `5f3cdf670` apart from docs (its three changed files have the
commit's checksums, and nothing else differs in code between `f4869eac4` and
`5f3cdf670`), so its `PINNED_COMMIT` now names `5f3cdf670` and the three
`*.before_resume_fix` copies there were deleted. `VIP-large-pixel-ck` stays
at `4bebc1a71` plus the fix in the trainer and the two-line change in the
runner, with its `*.before_resume_fix` copies kept. Both jobs were still
pending: all five GPU slots are held by the original-size size-100 depot
runs.

**Queue order changed (user, 2026-12-15 00:00).** All 64x64 arrays first,
ahead of the Gemma 4-12B check and session E's resume test and reruns: nice 0
for sizes 10-100, 4 for 500, 6 for 2,000; Gemma 25558240 nice 8; resume test
25556045 and reruns 25556043 nice 10; original-size size-100 arrays nice
100000. The five running original-size depot size-100 runs keep their cards
until they finish.

**Owed when 64x64 sizes 10-100 finish (user, 2026-12-15).** A cell-by-cell
comparison with the original-size runs (same domain, size, arm, fold): share
of test problems solved, both arms side by side. Trigger: the first cell,
blocksworld size 10 without MILP, solved 1.00 at 64x64 against 0.35 at
original size. For the write-up: at 64x64 the text labels of depot and gripper
(ball numbers, crate and depot names) are unreadable; figure
`docs/figures/icaps26_resize_side_by_side.png` (not committed).

**2026-12-16.** Two nodes failed at 08:59 (`NODE_FAIL`): `P64-100-depot` task
37 (1 h 10 min in) and `P64-50-npuzzle` task 121 (its run had finished) were
requeued by SLURM. The scheduler started two original-size `L100-depot-milp`
tasks (47, 50) at 16:27 and 17:35 ahead of pending 64x64 packs. At the user's
request (21:00) the eight original-size size-100 arrays
(25237132-146, even ids) are on hold (`scontrol hold`); the two running tasks
continue. **Release them (`scontrol release`) when the 64x64 runs finish.**

**2026-12-17.** The two packs requeued after the node failure
(`P64-100-depot` 37, `P64-50-npuzzle` 121) had sunk below the size-500 and
2,000 arrays; moved to the top (`scontrol top`). Finding: at 64x64 the
ROSAME-I+MILP 26 arm on gripper learns `pick` and `drop` without their
`(at-robby ?r)` precondition in every fold at sizes 10, 50 and 100 (solving
0.15-0.18, identical by fold across sizes); the arm without MILP keeps it in
every fold, and so does the original-size MILP arm at size 50 (1.00).

**2026-12-17 10:00.** The two requeued packs finished: 64x64 sizes 10, 50 and
100 are complete. `P64-100-depot` 37 (depot fold 4, ROSAME-I+MILP 26) resumed
from its checkpoint at epoch 3,713 (`elapsed_before_resume_seconds` 6,096),
ran to 5,000 epochs and solved 1.00: the first real resume after commit
5f3cdf670. `P64-50-npuzzle` 121 found its row already present and stopped.

## Outcome of the resume fix (checked 2026-12-24 08:26)

The GPU slots stayed with the size-100 depot runs and the 64x64 packs until
2026-12-22, so the reruns and the test started late.

**The three reruns (`L50-resume-fix` 25556043) resumed from their checkpoints.**

| Run | Resumed from epoch | Time used before the resume | Outcome |
|---|---|---|---|
| depot, fold 4, size 50, ROSAME-I 26+MILP (row 58) | 1,811 (the epoch saved on 2026-12-11) | 23,564 s (the saved value) | COMPLETED after 11 h 41 min more; 5,000 epochs; 18.2 h of training in total (siblings 15.9 to 18.3 h); 4,950 MILP solves (1,761 saved + 3,189); final loss 9.6549 (siblings 9.6505 to 9.6743); solved 100% (siblings 100%, 99.8%, 100%, 100%) |
| depot, fold 1, size 50, ROSAME-I 26 (row 34) | 155 | 1,825 s | COMPLETED after 16 h 05 min more; 5,000 epochs; 16.6 h in total (siblings 14.1 to 16.0 h); final loss 8.9491 (siblings 8.92 to 9.48); solved 99.8% (siblings 100%, 100%, 100%, 32%) |
| gripper, fold 0, size 50, ROSAME-I 26 (row 61) | 2,096 | 19,945 s | running since 2026-12-24 07:46; its checkpoint of 08:17 is at epoch 2,301 with 21,750 s used |

The 3,600 s snapshot was not taken again where it already existed: the depot
MILP run's `__to=3600` row holds the snapshot of epoch 280 taken on
2026-12-11, and the gripper checkpoint still carries its snapshot of epoch
368. The depot fold-1 run had been interrupted before 3,600 s; its snapshot
was taken after the resume at epoch 311, where its siblings have 309 to 347,
so the carried-over time counted. No empty row was written: both finished
cells hold their two scored rows. `resumed_from_epoch` and
`elapsed_before_resume_seconds` are in the rows.

**The GPU test (25556045) reported 1 failed, 7 passed; the failure is the
test's, not the resume's.** `test_an_interrupted_run_resumes_on_a_gpu`
passed its resume checks (`resumed_from_epoch == 3`, six epochs) and then
failed where it compared the first epochs of two separate GPU runs for exact
equality: 24.6917 against 24.6920. Two GPU runs from the same seed are not
bit-identical. The test now compares every epoch with a relative tolerance
of 1e-3. It has not been rerun on a GPU since.

Still open: the gripper rerun and its scoring task (25556044_61).

2026-12-24 21:13: the gripper rerun (row 61) ended COMPLETED at 15:08 after
7 h 22 min more, and its scoring task at 15:34. Resumed from epoch 2,096
with 19,945 s carried over; 5,000 epochs; 12.9 h of training in total
(siblings 12.3 to 12.4 h); solved 100%, precision and recall 1.00 like its
four siblings; final loss 5.2189 against 5.1758 to 5.1807 for the siblings
(0.8% higher). Its `__to=3600` row is the snapshot of epoch 368 taken on
2026-12-11, not a new one (siblings reached 403 to 406 epochs in 3,600 s on
other nodes). All three interrupted runs have now resumed and finished; the
original-size size-50 cells of depot and gripper each hold their two scored
rows.
