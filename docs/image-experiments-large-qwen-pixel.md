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
