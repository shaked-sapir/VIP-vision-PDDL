# Small image experiment: 10 problems per domain, Qwen3.8-27B thinking on, init+final

Started 2026-12-04. Setup: "Setup fixed on 2026-12-04" in
`docs/image-experiments-action-items.md`. This file is the step log and the
report of the run.

- Corpora: `benchmark/data/<domain>/small10__vlm=qwen3.8-27b__reason=on__fs=shared__setup=init_final`
- Experiment: `TO=600__image-small10__vlm=qwen3.8-27b__reason=on__fs=shared__setup=init_final`
- Run config: `benchmark/run_config_small_image_qwen.yaml`
- Manifests: `scripts/cluster_image/image_small10_qwen_{symbolic,pixel}_manifest.csv`

## Phase 1: corpora (done 2026-12-04, laptop)

### One-shot examples

`benchmark/build_shared_example.py` builds an example folder from a problem
file: it walks one step from the initial state, renders that state with the
domain's registered renderer, and writes `example.pddl`,
`example_trajectory.json` and `state_00.png`. It refuses a state that occurs
in any GT trajectory of the corpus it is given.

| Domain | Example before | Problem found | Example now |
|---|---|---|---|
| depot | frame 0 of shipped `problem9` | `problem9` was missing from the corpus (9 problems) | new problem, same objects: truck at d2, p1 on p3 on pile1, p2 on pile2 |
| gripper | frame 0 of shipped `problem9` | same | new problem, same objects: robot in rooma, balls 1, 2, 3, 6 in rooma, balls 4, 5 in roomb |
| blocksworld | four blocks on the table | that state is 6 frames of the corpus (problems 1, 2, 3, 4, 5, 9; 5 of them interior frames) | d on b, a and c on the table |
| npuzzle | the initial state of the old walk | that state is 3 frames of the corpus (problem0 frame 0, problem6 frames 1 and 3) | tiles 8..1 row by row, blank at p_3_3 |
| hanoi | 3-disc initial state | none: the corpus has 4 discs, no shared state or frame | unchanged |

The task asked only to verify the blocksworld, hanoi and npuzzle examples.
The check failed for blocksworld and npuzzle (the example image was
pixel-identical to corpus frames), so both were replaced.

Renderer style: `VisualizerRenderer` reproduces the shipped depot and gripper
frames pixel for pixel (render gate of 2026-11-08), and the PDDLGym renderers
reproduce the blocksworld and npuzzle corpus frames pixel for pixel (checked
again on this corpus: blocksworld problems 1, 7, 9, 10 and npuzzle problem 3,
zero differing pixels). The new examples are therefore in the corpus's own
visual style; no trade-off was needed.

Every new example is an initial-style state (no object held), as the examples
it replaces were.

### Bug fixed: the hanoi example turn

`LLMHanoiFluentClassifier` stores its example facts with a score
(`clear-disc(d1:disc): 2`). `_scored_examples` compared those strings with the
bare predicates of the universe, so the example turn sent to the VLM scored
every predicate of the universe 0, the true ones included, and then listed
the true facts again as `<predicate>: 2: 2`. Every earlier hanoi run under
the shared-example protocol saw that example. `_scored_examples` now reads a
stored fact that carries a score as its predicate
(`src/fluent_classification/llm_fluent_classifier.py`, test in
`test_scored_examples.py`). Hanoi rates of this run are not comparable with
the earlier pre-check for that reason.

### Staged corpora

`benchmark/stage_image_corpus.py` from the 10-problem sources: depot and
gripper from the pre-`fs=shared` corpora
(`multi_problem_04-07-2026T*__model=gpt-5.2__steps=100`), the other three from
their `__fs=shared` corpora. No inferred file was copied. `corpus_variant.json`
in each: `qwen3.8-27b`, reasoning `on`, example protocol `shared`.

| Domain | Problems | Frames | Frames per problem | Distinct images | GT for every problem | Example state in corpus | Example frame in corpus |
|---|---|---|---|---|---|---|---|
| blocksworld | 10 | 67 | 2 to 13 | 34 | yes | no | no |
| depot | 10 | 99 | 9 to 13 | 62 | yes | no | no |
| gripper | 10 | 130 | 10 to 18 | 71 | yes | no | no |
| hanoi | 10 | 94 | 8 to 11 | 24 | yes | no | no |
| npuzzle | 10 | 83 | 7 to 11 | 32 | yes | no | no |

Blocksworld `problem1` has 2 frames, so it has no interior frame.

## Phase 2: classification (cluster)

- Commit `9fb0cc681` deployed with `deploy_image_experiments.sh` to
  `bgu:projects/VIP-small10` (17:24 to 17:45; the archive extraction on the
  shared file system took about 15 minutes). `config.yaml` taken from
  `projects/VIP-qwen-tp`. The deploy script leaves out the frames of
  unclassified problems, so the five corpora were then copied whole with
  `rsync`. Verified on the cluster: 10 problems and 67 / 94 / 83 / 99 / 130
  frames (blocksworld / hanoi / npuzzle / depot / gripper).
- The running thinking-on server (job 25129757, another session's) was in
  use by `vip-throughput` (job 25129790), whose remaining levels take hours.
  No request was sent to it. An own server was submitted instead with the
  same launch settings: job 25130167 (`vip-vlm-small10`), `Qwen/Qwen3.8-27B-FP8`
  served as `qwen3.8-27b-think`, `--reasoning-parser qwen3`, port 8002,
  `rtx_6000`, partition `gpu`.
- Classification array 25130191 (`classify_corpus.sbatch`, one CPU task per
  domain, vendor `vllm_think`, 12 frames of a problem in flight) submitted at
  17:46; each task waits for the server.
- The own server started at 17:39 on `cs-6000-03` (queued 22 minutes) and
  answered at about 17:50. The five tasks ended between 17:55 and 18:27
  (blocksworld 25 min, gripper 32, depot 38, hanoi 46, npuzzle 57, waiting
  for the server included). 50 of 50 problems classified, no failed row, no
  unparsed reply. The server job was cancelled at 18:28.

### Rates on interior frames (done 2026-12-04)

`python -m benchmark.image_interior_rates --domain <d> --data-dir <corpus>`
compares each problem's inferred `.trajectory` + `.masking_info` (the VLM's
raw output, before fold preparation) with `gt_trajectories/`. Interior frames
are frames 1..T-1. The full per-predicate report is
`<corpus>/interior_rates.json`.

| Domain | Interior frames | Atoms | Mask | Flip | Worst predicate (flip rate; false positives / false negatives) | Endpoint frames: mask / flip |
|---|---|---|---|---|---|---|
| blocksworld | 47 | 1591 | 0.00% | 0.13% | `on` (0.22%; 0 / 2) | 0.00% / 0.31% |
| depot | 79 | 4108 | 0.00% | 2.78% | `clear` (8.48%; 64 / 3) | 0.00% / 0.10% |
| gripper | 110 | 3080 | 0.00% | 0.00% | none (no flips) | 0.00% / 0.00% |
| hanoi | 74 | 4662 | 0.00% | 0.82% | `clear-disc` (2.36%; 4 / 3) | 0.00% / 0.63% |
| npuzzle | 63 | 10206 | 0.00% | 0.15% | `neighbor` (0.29%; 13 / 2) | 0.00% / 0.00% |

- Nothing is masked in any domain: the model never answered "uncertain".
- Gripper: 92 of 92 true `carry` facts on interior frames read correctly
  (no true `carry` fact exists on an endpoint frame), and no `carry` false
  positive among 1320 `carry` atoms.
- Depot, the other predicates with flips: `in-truck` 8.44% (0 / 20: 20 of 90
  true facts read false), `on` 3.66% (26 / 0), `at` 0.21% (1 / 0).
- Hanoi, every predicate: `clear-disc` 2.36%, `on-disc` 0.93%, `on-peg`
  0.90%, `smaller-peg` 0.68%, `smaller-disc` 0.51%. The earlier pre-check
  (other frames, broken example turn) measured 4.3% on all frames.
- Npuzzle: only the static `neighbor` has flips.

Usage (`<corpus>/inference_usage.jsonl`; one call per frame, no retries, no
prompt-cache hits reported by the server):

| Domain | Frames = calls | Prompt tokens | Completion tokens | Seconds per call | Sum of per-problem wall time |
|---|---|---|---|---|---|
| blocksworld | 67 | 92,027 | 56,279 | 65 | 12.5 min |
| depot | 99 | 249,777 | 193,740 | 113 | 25.9 min |
| gripper | 130 | 271,830 | 149,871 | 76 | 20.1 min |
| hanoi | 94 | 260,568 | 232,866 | 131 | 34.1 min |
| npuzzle | 83 | 305,523 | 359,974 | 203 | 44.3 min |

Seconds per call are with the five domains sharing one card, up to 60 calls
in flight against 32 server sequences; they are not a throughput measurement.
All 473 frames took about 37 minutes of one RTX 6000 Ada.

## Phase 3: arms (cluster)

### Folds

`freeze_folds.sbatch benchmark/run_config_small_image_qwen.yaml <domain>`
(`--test-states`), one job per domain, each started when that domain's
classification had ended: jobs 25130641 (blocksworld and gripper, 18.5 min),
25130788 (depot, 11 min), 25130882 (hanoi, 4 min), 25130908 (npuzzle, 1 min).
Each domain: 5 Monte Carlo folds (8 training / 2 test problems), training
sizes 3 to 8, 30 cells, `gt_setup: init_final` (prepared files list states 0
and T in `.gt_indices`). Frozen tree on the cluster:
`projects/VIP-small10/benchmark/running_results_image_src/`.

Test states per fold (predictive metrics are scored on them):

| Domain | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|---|
| blocksworld | 19 | 25 | 19 | 33 | 20 |
| depot | 108 | 136 | 138 | 115 | 137 |
| gripper | 350 | 284 | 199 | 148 | 216 |
| hanoi | 3 | 10 | 15 | 15 | 13 |
| npuzzle | 6 | 0 | 4 | 6 | 5 |

Npuzzle fold 1 has no test state, so the predictive metrics of its 6 cells
are undefined for every arm (`pred_undefined_reason: no_simulator`). Hanoi
and npuzzle have few test states in every fold. The generator was not
changed here.

### Symbolic arms (done 2026-12-04)

`symbolic_fold.sbatch`, one array of 5 fold tasks per domain: jobs 25130878
(blocksworld), 25130879 (gripper), 25130909 (depot), 25130921 (hanoi),
25130930 (npuzzle). 25 of 25 tasks completed with exit code 0, 6 cells each,
2 to 7 minutes per task. Rows: `PISAM`, `PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add`,
`ROSAME_24`, `ROSAME_MILP_24` (records `gt_setup: init_final`, `goal_mode: gt`),
120 rows per domain, all scored with predictive metrics on the cluster.
Pulled to `benchmark/running_results/<domain>/<experiment>/`.

### Pixel arms

`pixel_fold.sbatch` with `VIP_PX_BASELINES="rosame_i_26 rosame_i_milp_26"`,
`VIP_PX_ARGS="--epochs 5000 --budget-mode fixed --learn-timeout 600 --resize native"`,
one array of 5 fold tasks per domain, each with its own out root
`benchmark/running_results_small10_pixel26_<domain>`:

| Domain | Job | GPU constraint |
|---|---|---|
| blocksworld | 25130880 | `rtx_6000` (48 GB) |
| hanoi | 25130922 | `rtx_6000` |
| npuzzle | 25130931 | `rtx_6000` |
| depot | 25130910 | `rtx_pro_6000` (96 GB), `--mem 48G` |
| gripper | 25130881 | `rtx_pro_6000`, `--mem 48G` |

GPU choice from the peaks logged by the earlier native-size runs of the 26
arms: blocksworld 21 GB, hanoi 14 GB, depot 34 to 54 GB, gripper 52 to 65 GB.

First pixel task started at about 18:55 (blocksworld fold 0, `ise-6000-04`);
the other 24 tasks wait on queue priority. First cell checked:
`ROSAME-I_26__res=native__ep=5000__mode=fixed`, 4,104 epochs, stopped by the
600 s clock, predictive metrics present.

19:17: the queue estimated the pending pixel arrays to start between 20:00
today (blocksworld) and 2026-12-06 16:00 (depot, gripper), while RTX 4090
nodes were idle. Native frames are 630x224 in hanoi and 187x187 in npuzzle
(hanoi peaked at 14 GB on the earlier runs), so the pending hanoi and npuzzle
arrays were changed to `rtx_4090|rtx_6000`, excluding `cs-4090-09`
(`scontrol update`). The five hanoi tasks started at once on RTX 4090 nodes.
Epoch counts within 600 s depend on the card, so the card of every task is
listed in the results. The per-user GPU limit (`QOSMaxGRESPerUser`) now holds
the rest.

### Coordinator requests of 2026-12-04 evening, and what was done

1. **Wider GPU choice.** Hanoi and npuzzle were already moved to
   `rtx_4090|rtx_6000` (above). Npuzzle has no earlier native-size peak on
   record; its frames are 187x187, a fifth of hanoi's pixels per corpus, and
   its first task runs on a 24 GB card (peak reported in the results).
   Blocksworld stays on 48 GB cards: its earlier peaks were 19.8 to 21.4 GB of
   the 24.5 GB a 4090 has, which is not safe headroom. The account has one
   association (`sternron`, QoS `normal`, partition chosen by the scheduler);
   no other partition or QoS is available to it. Since 19:23 the account is at
   its per-user GPU limit (`QOSMaxGRESPerUser`): 7 pixel tasks run beside the
   other session's server, so the queue priority is no longer what holds the
   blocksworld and npuzzle tasks.
2. **Two arms of a task on one card: not done.** Blocksworld fold 0, the five
   hanoi folds and npuzzle fold 0 were already running unshared, so sharing
   the remaining folds would put shared and unshared rows inside one domain's
   30 cells, with different epoch counts for the same 600 s. It would also not
   shorten the experiment: depot and gripper do not fit twice on a 96 GB card
   (gripper peaks at 52 to 65 GB alone) and they are what the experiment
   waits for.
3. **Depot and gripper, 96 GB cards.** At 19:37: 9 nodes, 4 of them down
   (`ise-6000p-02/03/04/06`); the 5 that are up (34 cards) are fully
   allocated; 18 pending jobs of other users ask for the same cards; the
   scheduler's start estimate for both arrays is 2026-12-06 15:55. A 48 GB
   card does not fit gripper (52 to 65 GB) and fits depot only in some folds
   (34 to 54 GB). `--mem` is host RAM and does not change this. The memory is
   the frames of the training traces at native size passing through the
   encoder; a smaller batch would change the optimisation and so the result,
   so nothing was changed.

**Test states.** The folds were frozen under the old rule (`plan_only`), by a
deployed commit that predates the `test_states_rule` option. They were not
refrozen. `benchmark/run_config_small_image_qwen.yaml` now sets
`test_states_rule: min_distinct` for any later freeze. After the pixel arms
end, every row is re-scored under `min_distinct` with
`benchmark/rescore_predictive_metrics.py`, and both are reported. Trial on the
symbolic npuzzle rows: 120 of 120 rows scored under `min_distinct` (96 of 120
under `plan_only`).

Not mine, found on the way: `benchmark/test_image_run_configs.py::test_the_large_image_config_keeps_the_large_sweep_settings`
fails on the current branch (`test_states_rule` is `min_distinct` in the large
image config and `plan_only` in `run_config_large.yaml`).

### Depot and gripper at 70% image size (user decision, relayed 2026-12-04 22:10)

While the original-size depot and gripper arrays (25130910, 25130881) stay
queued for the 96 GB cards, unchanged, the same two arms run at 70% size on
48 GB cards: `--resize 420` (shorter edge to 420, aspect kept: 800x600 becomes
560x420), everything else as the original-size runs (same frozen folds,
`--epochs 5000 --budget-mode fixed --learn-timeout 600`, one seed).

| Domain | Job | Out root | Card |
|---|---|---|---|
| depot | 25133492 | `benchmark/running_results_small10_pixel26_res420_depot` | `rtx_6000`, `--mem 48G` |
| gripper | 25133493 | `benchmark/running_results_small10_pixel26_res420_gripper` | `rtx_6000`, `--mem 48G` |

Submitted at 22:12, depot first. Queue at that time: hanoi done (5 tasks,
2 h 01 min each on RTX 4090, peak 14.0 to 15.0 GB), npuzzle fold 0 done (peak
4.0 GB) and folds 1 to 4 running since 21:10, blocksworld fold 0 done (peak
19.7 GB), folds 1 to 3 running, fold 4 waiting for a slot. The account runs 7
pixel tasks at a time. Plan: the four npuzzle slots free at about 23:10 and
take four depot tasks; blocksworld slots free between 22:50 and 23:30 and take
blocksworld fold 4, the last depot task and the first gripper tasks; the rest
of gripper follows as depot ends. A task is 2 h. Estimated end of the 70%
arrays: about 03:30 on 2026-12-05 if the queue gives the slots when they free.
The first task's log is checked for the tensor shape and the memory peak; if
gripper does not fit in 48 GB the fallback is 60%, not a smaller batch.

00:53 on 2026-12-05, first check of the 70% runs: the queue released the
slots later than planned (depot tasks started 00:33 to 00:40, gripper fold 0
at 00:40; gripper folds 1 to 4 wait on the per-user GPU limit). Encoder
feature map 14x18 in all six tasks, which is a 420x560 input (stride 32). Row
label `ROSAME-I_26__res=420__ep=5000__mode=fixed`, `resize: 420` recorded.
First cells (3 training trajectories): depot 2,021 to 2,338 epochs, gripper
2,734, all stopped by the clock; memory so far 6.9 to 8.7 GB (depot) and
10.0 GB (gripper). Revised estimate for the end of the 70% arrays: about
05:00.

### Pixel arms: outcome (2026-12-05 09:31)

Every task of the five finished arrays ended COMPLETED with exit code 0, and
every out root holds 30 cells with both arms' rows (300 rows).

| Domain | Size | Job | Card | Peak GPU memory per task | Task wall time |
|---|---|---|---|---|---|
| blocksworld | original (480x480) | 25130880 | RTX 6000 Ada, 48 GB | 19.7 to 21.4 GB | 2 h 01 min |
| hanoi | original (630x224) | 25130922 | RTX 4090, 24 GB | 14.0 to 15.0 GB | 2 h 01 min |
| npuzzle | original (187x187) | 25130931 | RTX 4090, 24 GB | 4.0 to 5.0 GB | 2 h 01 min |
| depot | 70% (560x420) | 25133492 | RTX 6000 Ada, 48 GB | 20.0 to 25.1 GB | 2 h 01 to 2 h 03 min |
| gripper | 70% (560x420) | 25133493 | RTX 6000 Ada, 48 GB | 23.4 to 43.4 GB | 2 h 01 min |
| depot | original (800x600) | 25130910 | 96 GB card | pending | |
| gripper | original (800x600) | 25130881 | 96 GB card | pending | |

Gripper at 70% fits in 48 GB (highest peak 43.4 GB, fold 4), so the 60%
fallback was not needed. A peak is the task's maximum, sampled every 15 s.

Preemptions (the scheduler requeued each task under the same id; a requeued
task skips its finished cells and starts the interrupted cell again from
scratch, so no row comes from an interrupted run):

| Task | Preempted after | Then |
|---|---|---|
| depot 70% fold 4 (25133492_19) | 1 h 57 min on `ise-6000-09`, 02:37 | finished on `ise-6000-07` |
| gripper 70% fold 0 (25133493_20) | 1 h 57 min on `ise-6000-03`, 02:37 | finished on `ise-6000-07` |
| gripper 70% fold 1 (25133493_21) | 3 min, 02:37 | ran whole on `cs-6000-04` |
| gripper 70% fold 2 (25133493_22) | 1 min, 02:37 | ran whole on `ise-6000-01` |
| gripper 70% fold 3 (25133493_23) | 1 h 22 min on `ise-6000-08`, 04:15 | finished on `ise-6000-05` |

The 70% arrays ended at about 06:35, later than the 03:30 planned and the
05:00 revised estimate, because of the late start and the preemptions.

### Merge and scoring

- `python -m benchmark.merge_result_roots --config benchmark/image_result_sources_small10_qwen.yaml`:
  300 pixel rows merged into `benchmark/running_results/<domain>/<experiment>/`
  (the two original-size depot and gripper roots are listed in the config and
  do not exist yet). Labels: `ROSAME-I_26__res=native__ep=5000__mode=fixed`,
  `ROSAME-I_MILP_26__res=native__ep=5000__mode=fixed` (blocksworld, hanoi,
  npuzzle) and `ROSAME-I_26__res=420__ep=5000__mode=fixed`,
  `ROSAME-I_MILP_26__res=420__ep=5000__mode=fixed` (depot, gripper).
- Every row came from the cluster scored under the old test-state rule
  (`plan_only`): 180 rows per domain, of which the 36 rows of npuzzle fold 1
  have no predictive value (no test state).
- `python -m benchmark.rescore_predictive_metrics --experiment-dir <experiment> --data-dir <corpus> --test-states-rule min_distinct --out-root benchmark/running_results_small10_teststates_min_distinct`
  per domain: 180 of 180 rows scored in every domain, no undefined row, no
  missing model. Test states per fold under `min_distinct`: blocksworld 24 to
  61, depot 108 to 138, gripper 148 to 350, hanoi 21 to 26, npuzzle 29 to 39
  (depot and gripper are unchanged).
- The re-scored rows were then merged into the main tree
  (`benchmark/image_result_sources_small10_qwen_min_distinct.yaml`, 900 rows),
  and each fold's `predictive_power_test_states/` was replaced by the
  `min_distinct` one, the old folder kept beside it as
  `predictive_power_test_states__plan_only`. The main tree and the dashboard
  therefore show `min_distinct`; the `plan_only` values are in the tables
  below, in the pixel out roots and on the cluster. Only the predictive fields
  differ between the two scorings.

## Phase 4: results

Per domain: share of test problems solved (mean over the 30 cells, and over
the 5 cells of training size 8), precision and recall of the learned model
against the reference domain (`precision_overall`, `recall_overall`, mean
over cells), the epochs each ROSAME-I 26 run completed, and the predictive
metrics under both test-state rules. One seed per cell. Every ROSAME-I 26 run
was stopped by the 600 s clock; none reached 5,000 epochs. Cards are in the
table above. "Degenerate" is the runner's empty-effects flag.

#### blocksworld

| Arm | Cells | Solved | Solved at the largest size | Precision | Recall | Rows with predictive metrics |
|---|---|---|---|---|---|---|
| `PISAM` | 30 | 100% | 100% | 0.94 | 1.00 | 30 |
| `PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add` | 30 | 100% | 100% | 0.94 | 1.00 | 30 |
| `ROSAME-I_26__res=native__ep=5000__mode=fixed` | 30 | 28% | 10% | 0.76 | 0.53 | 30 |
| `ROSAME-I_MILP_26__res=native__ep=5000__mode=fixed` | 30 | 72% | 70% | 0.93 | 0.84 | 30 |
| `ROSAME_24` | 30 | 80% | 80% | 0.98 | 1.00 | 30 |
| `ROSAME_MILP_24` | 30 | 100% | 100% | 1.00 | 1.00 | 30 |

| Arm | Runs | Epochs completed: min | median | max | Stop reasons | Degenerate models |
|---|---|---|---|---|---|---|
| `ROSAME-I_26__res=native__ep=5000__mode=fixed` | 30 | 1599 | 2477 | 4258 | timeout x30 | 0 |
| `ROSAME-I_MILP_26__res=native__ep=5000__mode=fixed` | 30 | 1058 | 1338 | 1954 | timeout x30 | 0 |

Predictive metrics, `plan_only` test states (as scored on the cluster):

| Arm | Rows defined | Applicability precision | Applicability recall | Effects precision | Effects recall |
|---|---|---|---|---|---|
| `PISAM` | 30 of 30 | 1.00 | 1.00 | 1.00 | 1.00 |
| `PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add` | 30 of 30 | 1.00 | 1.00 | 1.00 | 1.00 |
| `ROSAME-I_26__res=native__ep=5000__mode=fixed` | 30 of 30 | 0.56 | 1.00 | 0.95 | 0.28 |
| `ROSAME-I_MILP_26__res=native__ep=5000__mode=fixed` | 30 of 30 | 0.88 | 1.00 | 1.00 | 0.74 |
| `ROSAME_24` | 30 of 30 | 1.00 | 0.95 | 1.00 | 1.00 |
| `ROSAME_MILP_24` | 30 of 30 | 1.00 | 1.00 | 1.00 | 1.00 |

Predictive metrics, `min_distinct` test states (re-scored):

| Arm | Rows defined | Applicability precision | Applicability recall | Effects precision | Effects recall |
|---|---|---|---|---|---|
| `PISAM` | 30 of 30 | 1.00 | 1.00 | 1.00 | 1.00 |
| `PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add` | 30 of 30 | 1.00 | 1.00 | 1.00 | 1.00 |
| `ROSAME-I_26__res=native__ep=5000__mode=fixed` | 30 of 30 | 0.58 | 1.00 | 0.95 | 0.28 |
| `ROSAME-I_MILP_26__res=native__ep=5000__mode=fixed` | 30 of 30 | 0.89 | 1.00 | 1.00 | 0.74 |
| `ROSAME_24` | 30 of 30 | 1.00 | 0.95 | 1.00 | 1.00 |
| `ROSAME_MILP_24` | 30 of 30 | 1.00 | 1.00 | 1.00 | 1.00 |

#### depot

| Arm | Cells | Solved | Solved at the largest size | Precision | Recall | Rows with predictive metrics |
|---|---|---|---|---|---|---|
| `PISAM` | 30 | 100% | 100% | 0.89 | 0.84 | 30 |
| `PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add` | 30 | 100% | 100% | 0.92 | 0.83 | 30 |
| `ROSAME-I_26__res=420__ep=5000__mode=fixed` | 30 | 0% | 0% | 0.56 | 0.62 | 30 |
| `ROSAME-I_MILP_26__res=420__ep=5000__mode=fixed` | 30 | 0% | 0% | 0.74 | 0.58 | 30 |
| `ROSAME_24` | 30 | 0% | 0% | 0.85 | 0.90 | 30 |
| `ROSAME_MILP_24` | 30 | 100% | 100% | 0.79 | 0.84 | 30 |

| Arm | Runs | Epochs completed: min | median | max | Stop reasons | Degenerate models |
|---|---|---|---|---|---|---|
| `ROSAME-I_26__res=420__ep=5000__mode=fixed` | 30 | 1191 | 1562 | 2338 | timeout x30 | 0 |
| `ROSAME-I_MILP_26__res=420__ep=5000__mode=fixed` | 30 | 634 | 728 | 888 | timeout x30 | 0 |

Predictive metrics, `plan_only` test states (as scored on the cluster):

| Arm | Rows defined | Applicability precision | Applicability recall | Effects precision | Effects recall |
|---|---|---|---|---|---|
| `PISAM` | 30 of 30 | 1.00 | 0.92 | 0.94 | 1.00 |
| `PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add` | 30 of 30 | 1.00 | 0.92 | 1.00 | 0.94 |
| `ROSAME-I_26__res=420__ep=5000__mode=fixed` | 30 of 30 | 0.97 | 0.98 | 0.37 | 0.70 |
| `ROSAME-I_MILP_26__res=420__ep=5000__mode=fixed` | 30 of 30 | 0.83 | 1.00 | 0.99 | 0.43 |
| `ROSAME_24` | 30 of 30 | 0.84 | 1.00 | 0.87 | 0.93 |
| `ROSAME_MILP_24` | 30 of 30 | 1.00 | 1.00 | 0.93 | 1.00 |

Predictive metrics, `min_distinct` test states (re-scored):

| Arm | Rows defined | Applicability precision | Applicability recall | Effects precision | Effects recall |
|---|---|---|---|---|---|
| `PISAM` | 30 of 30 | 1.00 | 0.92 | 0.94 | 1.00 |
| `PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add` | 30 of 30 | 1.00 | 0.92 | 1.00 | 0.94 |
| `ROSAME-I_26__res=420__ep=5000__mode=fixed` | 30 of 30 | 0.97 | 0.98 | 0.37 | 0.70 |
| `ROSAME-I_MILP_26__res=420__ep=5000__mode=fixed` | 30 of 30 | 0.83 | 1.00 | 0.99 | 0.43 |
| `ROSAME_24` | 30 of 30 | 0.84 | 1.00 | 0.87 | 0.93 |
| `ROSAME_MILP_24` | 30 of 30 | 1.00 | 1.00 | 0.93 | 1.00 |

#### gripper

| Arm | Cells | Solved | Solved at the largest size | Precision | Recall | Rows with predictive metrics |
|---|---|---|---|---|---|---|
| `PISAM` | 30 | 100% | 100% | 0.92 | 1.00 | 30 |
| `PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add` | 30 | 100% | 100% | 0.92 | 1.00 | 30 |
| `ROSAME-I_26__res=420__ep=5000__mode=fixed` | 30 | 0% | 0% | 0.78 | 0.54 | 30 |
| `ROSAME-I_MILP_26__res=420__ep=5000__mode=fixed` | 30 | 0% | 0% | 1.00 | 0.70 | 30 |
| `ROSAME_24` | 30 | 100% | 100% | 1.00 | 1.00 | 30 |
| `ROSAME_MILP_24` | 30 | 100% | 100% | 1.00 | 1.00 | 30 |

| Arm | Runs | Epochs completed: min | median | max | Stop reasons | Degenerate models |
|---|---|---|---|---|---|---|
| `ROSAME-I_26__res=420__ep=5000__mode=fixed` | 30 | 928 | 1588 | 2887 | timeout x30 | 1 |
| `ROSAME-I_MILP_26__res=420__ep=5000__mode=fixed` | 30 | 622 | 846 | 1191 | timeout x30 | 0 |

Predictive metrics, `plan_only` test states (as scored on the cluster):

| Arm | Rows defined | Applicability precision | Applicability recall | Effects precision | Effects recall |
|---|---|---|---|---|---|
| `PISAM` | 30 of 30 | 1.00 | 0.83 | 1.00 | 1.00 |
| `PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add` | 30 of 30 | 1.00 | 0.83 | 1.00 | 1.00 |
| `ROSAME-I_26__res=420__ep=5000__mode=fixed` | 30 of 30 | 0.55 | 0.89 | 1.00 | 0.38 |
| `ROSAME-I_MILP_26__res=420__ep=5000__mode=fixed` | 30 of 30 | 0.59 | 1.00 | 1.00 | 0.83 |
| `ROSAME_24` | 30 of 30 | 1.00 | 1.00 | 1.00 | 1.00 |
| `ROSAME_MILP_24` | 30 of 30 | 1.00 | 1.00 | 1.00 | 1.00 |

Predictive metrics, `min_distinct` test states (re-scored):

| Arm | Rows defined | Applicability precision | Applicability recall | Effects precision | Effects recall |
|---|---|---|---|---|---|
| `PISAM` | 30 of 30 | 1.00 | 0.83 | 1.00 | 1.00 |
| `PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add` | 30 of 30 | 1.00 | 0.83 | 1.00 | 1.00 |
| `ROSAME-I_26__res=420__ep=5000__mode=fixed` | 30 of 30 | 0.55 | 0.89 | 1.00 | 0.38 |
| `ROSAME-I_MILP_26__res=420__ep=5000__mode=fixed` | 30 of 30 | 0.59 | 1.00 | 1.00 | 0.83 |
| `ROSAME_24` | 30 of 30 | 1.00 | 1.00 | 1.00 | 1.00 |
| `ROSAME_MILP_24` | 30 of 30 | 1.00 | 1.00 | 1.00 | 1.00 |

#### hanoi

| Arm | Cells | Solved | Solved at the largest size | Precision | Recall | Rows with predictive metrics |
|---|---|---|---|---|---|---|
| `PISAM` | 30 | 60% | 20% | 0.70 | 0.95 | 30 |
| `PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add` | 30 | 100% | 100% | 0.73 | 1.00 | 30 |
| `ROSAME-I_26__res=native__ep=5000__mode=fixed` | 30 | 53% | 100% | 0.78 | 0.78 | 30 |
| `ROSAME-I_MILP_26__res=native__ep=5000__mode=fixed` | 30 | 45% | 50% | 0.79 | 0.79 | 30 |
| `ROSAME_24` | 30 | 90% | 100% | 0.83 | 1.00 | 30 |
| `ROSAME_MILP_24` | 30 | 97% | 100% | 0.84 | 1.00 | 30 |

| Arm | Runs | Epochs completed: min | median | max | Stop reasons | Degenerate models |
|---|---|---|---|---|---|---|
| `ROSAME-I_26__res=native__ep=5000__mode=fixed` | 30 | 1571 | 1834 | 2138 | timeout x30 | 2 |
| `ROSAME-I_MILP_26__res=native__ep=5000__mode=fixed` | 30 | 596 | 640 | 680 | timeout x30 | 0 |

Predictive metrics, `plan_only` test states (as scored on the cluster):

| Arm | Rows defined | Applicability precision | Applicability recall | Effects precision | Effects recall |
|---|---|---|---|---|---|
| `PISAM` | 30 of 30 | 0.80 | 1.00 | 0.94 | 1.00 |
| `PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add` | 30 of 30 | 1.00 | 1.00 | 1.00 | 1.00 |
| `ROSAME-I_26__res=native__ep=5000__mode=fixed` | 30 of 30 | 0.65 | 0.99 | 1.00 | 0.70 |
| `ROSAME-I_MILP_26__res=native__ep=5000__mode=fixed` | 30 of 30 | 0.75 | 0.99 | 1.00 | 0.78 |
| `ROSAME_24` | 30 of 30 | 1.00 | 0.99 | 1.00 | 1.00 |
| `ROSAME_MILP_24` | 30 of 30 | 1.00 | 1.00 | 1.00 | 1.00 |

Predictive metrics, `min_distinct` test states (re-scored):

| Arm | Rows defined | Applicability precision | Applicability recall | Effects precision | Effects recall |
|---|---|---|---|---|---|
| `PISAM` | 30 of 30 | 0.77 | 1.00 | 0.93 | 1.00 |
| `PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add` | 30 of 30 | 1.00 | 1.00 | 1.00 | 1.00 |
| `ROSAME-I_26__res=native__ep=5000__mode=fixed` | 30 of 30 | 0.68 | 0.99 | 1.00 | 0.72 |
| `ROSAME-I_MILP_26__res=native__ep=5000__mode=fixed` | 30 of 30 | 0.74 | 0.99 | 1.00 | 0.76 |
| `ROSAME_24` | 30 of 30 | 1.00 | 0.99 | 1.00 | 1.00 |
| `ROSAME_MILP_24` | 30 of 30 | 1.00 | 1.00 | 1.00 | 1.00 |

#### npuzzle

| Arm | Cells | Solved | Solved at the largest size | Precision | Recall | Rows with predictive metrics |
|---|---|---|---|---|---|---|
| `PISAM` | 30 | 100% | 100% | 0.78 | 1.00 | 30 |
| `PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add` | 30 | 100% | 100% | 0.78 | 1.00 | 30 |
| `ROSAME-I_26__res=native__ep=5000__mode=fixed` | 30 | 48% | 60% | 0.70 | 0.46 | 30 |
| `ROSAME-I_MILP_26__res=native__ep=5000__mode=fixed` | 30 | 0% | 0% | 0.95 | 0.29 | 30 |
| `ROSAME_24` | 30 | 100% | 100% | 0.88 | 1.00 | 30 |
| `ROSAME_MILP_24` | 30 | 100% | 100% | 0.88 | 1.00 | 30 |

| Arm | Runs | Epochs completed: min | median | max | Stop reasons | Degenerate models |
|---|---|---|---|---|---|---|
| `ROSAME-I_26__res=native__ep=5000__mode=fixed` | 30 | 515 | 532 | 545 | timeout x30 | 11 |
| `ROSAME-I_MILP_26__res=native__ep=5000__mode=fixed` | 30 | 235 | 248 | 257 | timeout x30 | 0 |

Predictive metrics, `plan_only` test states (as scored on the cluster):

| Arm | Rows defined | Applicability precision | Applicability recall | Effects precision | Effects recall |
|---|---|---|---|---|---|
| `PISAM` | 24 of 30 | 1.00 | 1.00 | 1.00 | 1.00 |
| `PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add` | 24 of 30 | 1.00 | 1.00 | 1.00 | 1.00 |
| `ROSAME-I_26__res=native__ep=5000__mode=fixed` | 24 of 30 | 0.12 | 1.00 | 1.00 | 0.26 |
| `ROSAME-I_MILP_26__res=native__ep=5000__mode=fixed` | 24 of 30 | 0.04 | 1.00 | 1.00 | 0.00 |
| `ROSAME_24` | 24 of 30 | 1.00 | 1.00 | 1.00 | 1.00 |
| `ROSAME_MILP_24` | 24 of 30 | 1.00 | 1.00 | 1.00 | 1.00 |

Predictive metrics, `min_distinct` test states (re-scored):

| Arm | Rows defined | Applicability precision | Applicability recall | Effects precision | Effects recall |
|---|---|---|---|---|---|
| `PISAM` | 30 of 30 | 1.00 | 1.00 | 1.00 | 1.00 |
| `PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add` | 30 of 30 | 1.00 | 1.00 | 1.00 | 1.00 |
| `ROSAME-I_26__res=native__ep=5000__mode=fixed` | 30 of 30 | 0.17 | 1.00 | 1.00 | 0.36 |
| `ROSAME-I_MILP_26__res=native__ep=5000__mode=fixed` | 30 of 30 | 0.04 | 1.00 | 1.00 | 0.00 |
| `ROSAME_24` | 30 of 30 | 1.00 | 1.00 | 1.00 | 1.00 |
| `ROSAME_MILP_24` | 30 of 30 | 1.00 | 1.00 | 1.00 | 1.00 |


Mean epochs completed by training size (3 / 4 / 5 / 6 / 7 / 8 trajectories):

| Domain (size, card) | ROSAME-I 26 | ROSAME-I 26+MILP |
|---|---|---|
| blocksworld (original, 48 GB Ada) | 3783 / 3089 / 2749 / 2184 / 1967 / 1819 | 1618 / 1498 / 1468 / 1291 / 1184 / 1148 |
| depot (70%, 48 GB Ada) | 2215 / 1948 / 1761 / 1478 / 1380 / 1213 | 843 / 800 / 771 / 714 / 695 / 649 |
| gripper (70%, 48 GB Ada) | 2697 / 2225 / 1759 / 1487 / 1330 / 1102 | 1034 / 969 / 870 / 810 / 786 / 695 |
| hanoi (original, RTX 4090) | 2094 / 1984 / 1883 / 1780 / 1686 / 1617 | 661 / 656 / 655 / 637 / 622 / 615 |
| npuzzle (original, RTX 4090) | 532 / 530 / 530 / 533 / 532 / 531 | 244 / 246 / 251 / 248 / 249 / 251 |

### Dashboard

`python -m benchmark.image_dashboard --image-only --embed --regen-plots --refresh-stats`
(2026-12-05). Standalone page:
`/Users/shakedsapir/Documents/BGU/thesis/VIP-vision-PDDL/benchmark/running_results/results_dashboard_image_standalone.html`.
The small image section lists the family `TO=600__image-small10` only
(`FAMILIES` in `benchmark/image_dashboard.py`), so the variant
"qwen3.8-27b · reasoning on · init+final GT" is the one generated entry; the
config's "original run" entry is still shown after it. Legend names of
resized pixel rows carry the size ("res 420").

### Failures

- No SLURM task failed. Five pixel tasks were preempted and requeued (table
  above).
- Two background waiters on the laptop died when the VPN dropped overnight
  (no effect on the cluster jobs).
- 14 ROSAME-I 26 models are flagged degenerate (empty effects): npuzzle 11,
  hanoi 2, gripper 70% 1. They are scored as they are.
- The blocksworld and npuzzle held-out examples were frames of their own
  corpora; both replaced (phase 1).
- The hanoi example turn was wrong in every earlier shared-example run; fixed
  (phase 1).
- Folds were frozen under the old test-state rule; rows re-scored, not
  refrozen.
- `benchmark/test_image_run_configs.py::test_the_large_image_config_keeps_the_large_sweep_settings`
  fails on the branch; not caused by this work, not fixed.

### Not run, pending

- Depot and gripper at original size, both ROSAME-I 26 arms: arrays 25130910
  and 25130881 are queued for the 96 GB cards (scheduler estimate 2026-12-06
  15:55). When they end: pull the two out roots, rerun the merge config, then
  re-score under `min_distinct` (the cluster scores them under `plan_only`)
  and add the rows here beside the 70% rows.
- No ROSAME-I 24 arm and no CDPS, by the setup.
- One seed per cell.
- Qwen object detection was not run: the classifier is given the problem's
  declared objects.

## 5,000-epoch rerun of the ROSAME-I 26 arms, no time limit (user request, 2026-12-05)

Purpose: check that the pixel arms' failures (depot and gripper at 0% solved,
npuzzle with MILP at 0%) are not an artefact of the 600 s clock, and measure
how long 5,000 epochs take.

### What runs

Both arms (`rosame_i_26`, `rosame_i_milp_26`) on the same frozen folds and
inputs as the 600 s rows, at the same image size (original for blocksworld,
hanoi, npuzzle; `--resize 420` for depot and gripper), one seed:
`--epochs 5000 --budget-mode fixed --learn-timeout 1000000 --row-tag budget=none`.

- `--ignore-budget` is an alias of `--budget-mode fixed`: it skips the
  pre-flight that lowers the epoch count, but the training loop still stops
  at `--learn-timeout`. "No time limit" is therefore a learn timeout no run
  can reach (1,000,000 s). A MILP solve keeps its 60 s cap (the cap is the
  smaller of 60 s and the remaining budget, which is now never binding).
- The runner's label does not carry the timeout, so these rows would be named
  like the 600 s rows. New `backfill_baseline.py --row-tag TAG` appends
  `__TAG` to every row label of a run (test in `test_backfill_out_root.py`).
  Labels: `ROSAME-I_26__res=<native|420>__ep=5000__mode=fixed__budget=none`
  and the same for `ROSAME-I_MILP_26`.
- One run per task and per GPU: `scripts/cluster_image/pixel_cell.sbatch`
  over `image_small10_qwen_ep5000_pixel_cell_manifest.csv` (300 rows: domain,
  arm, cell). A task whose row exists does nothing, so a preempted task loses
  at most its own run. Out roots, one per domain and arm (two arms never
  write one output cell):
  `benchmark/running_results_small10_pixel26_ep5000_<domain>_<arm>`. Each
  task writes `hardware/<cell>.json` there (node, card, peak GPU memory, wall
  seconds).
- Card type per domain as for the 600 s rows: `rtx_6000` (48 GB Ada) for
  blocksworld, depot, gripper; `rtx_4090` for hanoi and npuzzle
  (`cs-4090-09` excluded).
- Deployed to a new folder, `bgu:projects/VIP-small10-ep5000`, because
  `projects/VIP-small10` still has the queued original-size arrays. The new
  folder reads the frozen folds, corpora and normalisation caches of
  `projects/VIP-small10` and writes nothing there.

### Plan and ETA (written before submitting, 10:40)

Expected minutes per run, from the 600 s rows' epoch rates (5000 / epochs x
10 min), by training size 3 to 8:

| Domain | ROSAME-I 26 | ROSAME-I 26+MILP | Runs | GPU-hours |
|---|---|---|---|---|
| depot 70% | 23 to 41 (mean 32) | 59 to 77 (mean 68) | 60 | 50 |
| gripper 70% | 19 to 45 (mean 31) | 48 to 72 (mean 59) | 60 | 45 |
| blocksworld | 13 to 28 (mean 21) | 31 to 44 (mean 37) | 60 | 29 |
| hanoi | 24 to 31 (mean 27) | 76 to 81 (mean 78) | 60 | 53 |
| npuzzle | 94 (flat) | 202 (flat) | 60 | 148 |
| Total | | | 300 | about 325 |

Queue: ten arrays of 30 single-run tasks. Order by `--nice`: depot and
gripper 0, blocksworld and hanoi 10, npuzzle 20, so a freed GPU slot goes to
depot or gripper whenever a 48 GB card can be had, otherwise to the next
group. Hanoi and npuzzle use the RTX 4090 pool, which had about 30 idle cards
at 10:30, so slots that cannot get a 48 GB card are not left empty. Time
limits: 4 h (no MILP) and 6 h (MILP) for depot, gripper, blocksworld and
hanoi; 6 h and 12 h for npuzzle. The account ran 7 pixel tasks beside one
server yesterday, so 7 to 8 slots are assumed; another session's Qwen4 server
holds one for a few hours.

ETA: depot and gripper (95 GPU-hours on 48 GB cards) about 02:00 to 06:00 on
2026-12-06 if 48 GB cards come as slots free (yesterday they came 0.5 to 4 h
late and five tasks were preempted); everything about 325 / 7.5 = 43 h of
slot time, so 2026-12-07 between about 08:00 and 14:00.

### Submitted (2026-12-05 11:08)

Commit `65edc20e5` at `bgu:projects/VIP-small10-ep5000` (code only; a dry run
of one cell on the login node printed the expected label and inputs).

| Array | Job | Manifest rows | Time limit | Nice | Card constraint |
|---|---|---|---|---|---|
| depot, ROSAME-I 26 | 25141151 | 180-209 | 4 h | 0 | `rtx_6000`, `--mem 48G` |
| gripper, ROSAME-I 26 | 25141152 | 240-269 | 4 h | 0 | `rtx_6000`, `--mem 48G` |
| depot, +MILP | 25141153 | 210-239 | 6 h | 0 | `rtx_6000`, `--mem 48G` |
| gripper, +MILP | 25141154 | 270-299 | 6 h | 0 | `rtx_6000`, `--mem 48G` |
| blocksworld, ROSAME-I 26 | 25141155 | 0-29 | 4 h | 10 | `rtx_6000` |
| blocksworld, +MILP | 25141156 | 30-59 | 6 h | 10 | `rtx_6000` |
| hanoi, ROSAME-I 26 | 25141157 | 60-89 | 4 h | 10 | `rtx_4090`, not `cs-4090-09` |
| hanoi, +MILP | 25141158 | 90-119 | 6 h | 10 | `rtx_4090`, not `cs-4090-09` |
| npuzzle, ROSAME-I 26 | 25141159 | 120-149 | 6 h | 20 | `rtx_4090`, not `cs-4090-09` |
| npuzzle, +MILP | 25141160 | 150-179 | 12 h | 20 | `rtx_4090`, not `cs-4090-09` |

At 11:09 six tasks ran (two depot on 48 GB Ada cards, four hanoi on RTX 4090)
and the per-user GPU limit held the rest: six slots beside the other
session's Qwen4 server, one fewer than assumed. The `rtx_6000` constraint
also matches the single-card `cpu256` nodes; the card there is the same
RTX 6000 Ada 48 GB. The node of every run is recorded.

### Revised plan (user refinement, 2026-12-05 11:15): unshared timing sample, packed rest

With no time limit, sharing a card changes how long a run takes, not what it
learns. So:

1. **Timing sample, unshared.** Fold 0 of every domain, 6 training sizes, both
   arms (12 runs per domain, 60 in all), one run per card with nothing else on
   it: the first six tasks of each of the ten arrays submitted at 11:08
   (`pixel_cell.sbatch`). These are the only source of the "time for 5,000
   epochs" figures. Their `hardware/<cell>.json` has no `shared_processes`
   field (one process).
2. **Folds 1 to 4, packed.** The pending fold 1 to 4 tasks of the ten arrays
   were cancelled at 11:11 (none had started) and resubmitted as packs:
   several runs train at once on one card, each as its own process into its
   own output cell (`pixel_pack.sbatch` over
   `image_small10_qwen_ep5000_<domain>_pixel_pack_manifest.csv`, written by
   `make_pixel_pack_manifest.py`). Each run's `hardware/<cell>.json` records
   `shared_processes` (the pack size), `mps`, the node and the card. Packed
   runs' seconds are not timings.

First rows checked at 11:42 (fold 0, depot sizes 3 and 4, hanoi sizes 3 to 6):
5,000 epochs each, `stop_reason: epochs_exhausted`, 1,434 to 1,658 s.

**Per-user limit.** The `gpu` partition's QoS (`gpu-part`) allows 7 GPUs per
user, of any type.

**Throughput probe** (`pack_probe.sbatch`: N copies of ROSAME-I 26 on one
cell, 180 s each, total epochs per second; jobs 25141227 to 25141231 and, under
MPS, 25141710 and 25141711):

| Domain (card, cell) | 1 run | 2 runs | 4 runs | 2 runs, MPS | 4 runs, MPS | 6 runs, MPS |
|---|---|---|---|---|---|---|
| depot 70% (48 GB Ada, 3 trajectories) | 3.71 | 3.63 | 4.18 | 6.36 | 9.23 | |
| gripper 70% (48 GB Ada, 3 trajectories) | 4.53 | 4.47 | 4.72 | | | |
| blocksworld (48 GB Ada, 3 trajectories) | 6.31 | 5.97 | 6.66 | | | |
| hanoi (RTX 4090, 3 trajectories) | 3.48 | 3.91 | 4.70 | | | |
| npuzzle (RTX 4090, 8 trajectories) | 0.87 | 1.04 | 1.22 | 1.73 | 3.41 | 3.65 |

GPU utilisation of a single run is 13% (npuzzle) to 63% (gripper), but
without help two processes on one card take turns and the total barely moves
(0.95x to 1.4x at 4 runs). Under an NVIDIA MPS daemon started by the job they
overlap: npuzzle 3.9x at 4 runs and 4.2x at 6, depot 1.7x at 2 and 2.5x at 4.
Every pack therefore runs under MPS. MPS was measured for npuzzle and depot
only; the other three domains are packed on the same basis, since adding
processes did not lower the total in any probe.

**Pack sizes.** A run's memory is estimated as MiB per (trajectory x longest
trajectory) from the highest peak the 600 s runs logged per domain
(blocksworld 206, hanoi 171, npuzzle 57, depot 241, gripper 302); packs are
filled first-fit under 46 GB (depot, gripper, blocksworld: 48 GB Ada cards) or
21.5 GB (hanoi, npuzzle: RTX 4090 or 48 GB Ada), with a cap on processes:

| Domain | Cap | Packs | Runs | Card constraint | Job |
|---|---|---|---|---|---|
| depot 70% | 3 | 12 of 2, 8 of 3 | 48 | `rtx_6000` | 25143346 |
| gripper 70% | 3 | 19 of 2, 10 of 1 | 48 | `rtx_6000` | 25143347 |
| blocksworld | 3 | 13 of 3, 4 of 2, 1 of 1 | 48 | `rtx_6000` | 25143348 |
| hanoi | 4 | 24 of 2 | 48 | `rtx_4090\|rtx_6000` | 25143349 |
| npuzzle | 6 | 5 of 6, 2 of 5, 2 of 4 | 48 | `rtx_4090\|rtx_6000`, 12 CPUs | 25143350 |

Memory, not throughput, limits the packs of depot, gripper, blocksworld and
hanoi. Queue order as before (`--nice` 0 depot and gripper, 10 blocksworld and
hanoi, 20 npuzzle, for packs and timing tasks alike); packs have a 24 h limit;
a requeued pack skips the runs whose rows exist.

**New ETA** (written 12:05): timing sample about 60 GPU-hours left; packs about
110 (npuzzle 118 unshared hours / 4, hanoi 42 / 1.9, depot 40 / 2, gripper
36 / 1.4, blocksworld 23 / 1.6). About 170 GPU-hours on 7 slots: everything
by about 14:00 to 20:00 on 2026-12-06; depot and gripper by about 04:00 to
08:00 on 2026-12-06, if 48 GB cards are granted as slots free.

### Cluster limits for GPU jobs (IT's email, applied 2026-12-06 12:50)

Rules: at most 24 GB host memory per GPU, and the default CPUs per GPU (6 on
the `gpu` partition). Our pixel jobs asked for 48 GB and up to 12 CPUs.

Measured host memory (`sacct` MaxRSS of the batch step) and cores used
(TotalCPU / Elapsed), completed tasks:

| Jobs | Tasks | Host memory peak | Cores used |
|---|---|---|---|
| 600 s fold tasks, original size (blocksworld, hanoi, npuzzle) | 15 | 1.8 to 3.0 GB | 1.0 to 1.15 |
| 600 s fold tasks, 70% (depot, gripper) | 10 | 2.1 to 3.3 GB | 1.0 to 1.3 |
| 5,000-epoch single runs (depot, gripper, hanoi, npuzzle; both arms) | 48 | 1.5 to 2.7 GB | 0.7 to 1.2 |
| depot packs (2 or 3 runs) | 20 | 3.5 to 5.8 GB | 1.6 to 2.5 |
| hanoi packs (2 runs) | 24 | 3.1 to 4.6 GB | 1.4 to 2.1 |
| gripper packs (2 runs) | 3 | 2.1 GB | 1.0 to 1.1 |
| npuzzle packs (4 to 6 runs) | 8 | 7.2 to 10.7 GB | 2.8 to 4.6 |
| original-size depot fold 0, running (26 min in) | 1 | 3.5 GB so far | |
| original-size gripper fold 4, running (1 h 30 in) | 1 | 3.6 GB so far | |

The arm (with or without MILP) makes no visible difference. Nothing needs
more than 24 GB or more than 6 cores; a run uses about one core, so 6 cores
carry the packs of up to 3 (gripper, blocksworld) and carried the packs of 6
(npuzzle used at most 4.6). No packing level was changed.

Pending jobs changed in place with `scontrol update` (running tasks untouched):

| Job | Change |
|---|---|
| `pk-blocksworld` 25143348 (tasks 0-17) | 48 GB to 24 GB, 8 CPUs to 6 |
| `pk-gripper` 25143347 (tasks 3-28) | 48 GB to 24 GB, 8 CPUs to 6 |
| `vip-px-depot` 25130910 (tasks 16-19) | 48 GB to 24 GB |
| `vip-px-gripper` 25130881 (tasks 20, 22, 23) | 48 GB to 24 GB |

Not changed: `e5k-blocks` 25141155 and `e5k-blocks-milp` 25141156 already
ask for 24 GB and 4 CPUs. Running: `pk-npuzzle` 25143350_8 (48 GB, 12 CPUs;
peak 10.5 GB so far) and the two original-size tasks (48 GB, 4 CPUs).
Templates: `pixel_pack.sbatch` and `pack_probe.sbatch` now ask for 24 GB and
no CPU count; `pixel_fold.sbatch` and `pixel_cell.sbatch` 12 GB and 4 CPUs;
the README's `--mem 48G` is gone. `serve_vlm.sbatch` (48 GB) and
`serve_qwen4.sbatch` (60 GB) are other sessions' files and were not touched.

### 5,000-epoch rerun: state on 2026-12-06 12:45

| Domain | ROSAME-I 26 | ROSAME-I 26+MILP | State |
|---|---|---|---|
| depot 70% | 30 of 30 | 30 of 30 | done |
| hanoi | 30 of 30 | 30 of 30 | done |
| npuzzle | 30 of 30 | 27 of 30 | last pack running |
| gripper 70% | 8 of 30 | 7 of 30 | fold 0 and 3 packs done; 26 packs pending |
| blocksworld | 0 of 30 | 0 of 30 | 12 timing tasks and 18 packs pending |

No task or run has failed. Every finished row has 5,000 epochs and
`epochs_exhausted`. The pending gripper and blocksworld jobs wait for 48 GB
Ada cards (reason Priority; 219 pending jobs on the cluster ask for that
card; the scheduler's estimate for ours is 2026-12-08 12:20). The account
holds 4 of its 7 GPU slots.

Interim means over the finished cells (from the cluster copies; not yet
merged or re-scored), beside the 600 s rows:

| Domain, arm | Solved, 600 s | Solved, 5,000 epochs | False plans, 5,000 epochs | Precision / recall, 5,000 epochs | Fold 0 minutes per run (min / median / max) |
|---|---|---|---|---|---|
| depot 70%, ROSAME-I 26 | 0% | 0% (30 cells) | 0% | 0.57 / 0.63 | 24 / 31 / 43 |
| depot 70%, +MILP | 0% | 0% (30) | 97% | 0.75 / 0.64 | 60 / 78 / 112 |
| gripper 70%, ROSAME-I 26 | 0% | 0% (8) | 0% | 0.78 / 0.56 | 17 / 27 / 40 |
| gripper 70%, +MILP | 0% | 0% (7) | 100% | 1.00 / 0.70 | 42 / 58 / 84 |
| hanoi, ROSAME-I 26 | 53% | 67% (30) | 18% | 0.81 / 0.87 | 24 / 27 / 30 |
| hanoi, +MILP | 45% | 92% (30) | 5% | 0.84 / 0.98 | 79 / 83 / 86 |
| npuzzle, ROSAME-I 26 | 48% | 95% (30) | 5% | 0.85 / 0.84 | 90 / 93 / 95 |
| npuzzle, +MILP | 0% | 100% (27) | 0% | 0.88 / 1.00 | 224 / 227 / 232 |

So far: depot's 0% is not an artefact of the 600 s clock (60 of 60 cells
still at 0%); gripper points the same way on 15 of 60 cells; npuzzle with
MILP was an artefact of the clock (0% to 100%), and npuzzle without MILP and
both hanoi arms also improve.

### Gripper and blocksworld packs moved to any card that fits (2026-12-06 12:46)

Packed runs are accuracy-only, so only the fold-0 timing tasks must stay on
the 48 GB Ada card. Measured GPU peaks of single runs:

| Gripper 70%, fold 0 (both arms identical) | 3 traj. | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|
| Peak GPU memory (GB) | 10.0 | 13.1 | 16.5 | 17.8 | 20.6 | 23.4 |

Folds 2 and 3 at 8 trajectories (longest trajectory 18 frames): 28.6 GB. The
peak is about 190 to 223 MiB per (trajectory x longest trajectory). Blocksworld
at original size: 6.9 GB at 3 trajectories (probe); the 600 s fold tasks
peaked at 19.7 to 21.4 GB over all sizes.

The old packs paired a large run with a small one for 48 GB, so none fitted a
24 GB card. The pending tasks of `pk-gripper` 25143347 (3-28) and
`pk-blocksworld` 25143348 (0-17) were cancelled (none had started; the three
finished gripper packs keep their rows) and the runs repacked with the
measured 222 (gripper) and 210 (blocksworld) MiB per slot: a pack that fits
21 GB may run on `rtx_4090|rtx_6000` (not `cs-4090-09`), the rest wait for
48 GB cards. This changes the packing level: most of these runs are now alone
on their card.

| Array | Job | Packs | Cards |
|---|---|---|---|
| gripper, fits 24 GB | 25166973 | 22 of 1, 4 of 2 (two 3-trajectory runs) | `rtx_4090\|rtx_6000` |
| gripper, 48 GB only (7 and 8 trajectories, and 6 in fold 4) | 25166974, 25167065 | 15 packs, 18 runs | `rtx_6000` |
| blocksworld, fits 24 GB | 25166975 | 20 of 1, 10 of 2 | `rtx_4090\|rtx_6000` |
| blocksworld, 48 GB only (8 trajectories) | 25166976 | 4 of 2 | `rtx_6000` |

All ask for 24 GB host memory and the default 6 CPUs; `nice` 16 (gripper) and
18 (blocksworld) as the coordinator had set. The index of the last 48 GB
gripper pack was missed at first and submitted two minutes later (25167065).
A run whose row exists is skipped. Two gripper packs started at once on RTX
4090 cards.

ETA (12:50): the runs that fit 24 GB (30 gripper, 40 blocksworld) need about
42 GPU-hours; with the 3 to 4 slots the account has free that is about 02:00
to 05:00 on 2026-12-07. Still tied to 48 GB Ada cards: 18 gripper runs, 8
blocksworld runs and the 12 blocksworld timing runs (scheduler estimate
2026-12-08 about 12:00).

### Depot and gripper at original size, 600 s (added 2026-12-06 17:00)

Arrays 25130910 (depot) and 25130881 (gripper) ran on the 96 GB cards
(NVIDIA RTX PRO 6000 Blackwell, `ise-6000p-*`) between 10:17 and 16:46 on
2026-12-06. All ten fold tasks ended COMPLETED, exit code 0, 30 cells per
domain with both arms' rows. Four tasks were preempted and requeued, and
restarted their interrupted cell from scratch: gripper folds 0, 2 and 3
(after 1 h 33, 1 h 28 and 1 h 07) and depot fold 3 (after 7 min). Peak GPU
memory per fold task: depot 50.4 to 55.8 GB, gripper 50.4 to 80.3 GB (fold 4).
One gripper model is flagged degenerate (ROSAME-I 26, fold 4, 4 trajectories).

Pulled, merged with `benchmark/image_result_sources_small10_qwen.yaml`, and
re-scored under `min_distinct` like the other rows (240 of 240 rows scored in
each of the two domains; their test states are the same under both rules).
That merge also rewrote the other pixel rows with their cluster scores; the
`min_distinct` rows were merged again afterwards, so the main tree is on
`min_distinct` throughout.

Both sizes side by side, 600 s rows, mean over 30 cells:

| Domain, arm | Size | Card | Solved | Precision / recall | Epochs min / median / max | Applicability P / R | Effects P / R |
|---|---|---|---|---|---|---|---|
| depot, ROSAME-I 26 | original 800x600 | 96 GB | 0% | 0.56 / 0.60 | 886 / 1307 / 2393 | 0.95 / 0.94 | 0.38 / 0.67 |
| depot, ROSAME-I 26 | 70% | 48 GB Ada | 0% | 0.56 / 0.62 | 1191 / 1562 / 2338 | 0.97 / 0.98 | 0.37 / 0.70 |
| depot, +MILP | original | 96 GB | 0% | 0.73 / 0.58 | 538 / 678 / 950 | 0.84 / 1.00 | 0.99 / 0.43 |
| depot, +MILP | 70% | 48 GB Ada | 0% | 0.74 / 0.58 | 634 / 728 / 888 | 0.83 / 1.00 | 0.99 / 0.43 |
| gripper, ROSAME-I 26 | original | 96 GB | 0% | 0.78 / 0.52 | 830 / 1366 / 2535 | 0.50 / 0.86 | 1.00 / 0.34 |
| gripper, ROSAME-I 26 | 70% | 48 GB Ada | 0% | 0.78 / 0.54 | 928 / 1588 / 2887 | 0.55 / 0.89 | 1.00 / 0.38 |
| gripper, +MILP | original | 96 GB | 0% | 1.00 / 0.68 | 583 / 812 / 1192 | 0.57 / 1.00 | 1.00 / 0.79 |
| gripper, +MILP | 70% | 48 GB Ada | 0% | 1.00 / 0.70 | 622 / 846 / 1191 | 0.59 / 1.00 | 1.00 / 0.83 |

Every run was stopped by the 600 s clock. The original-size rows are the ones
that count for the 600 s experiment; the 70% rows stay beside them under
their own label and are the base of the 5,000-epoch rerun. The two sizes
agree: no test problem solved in either, and near-equal precision and recall.

### 5,000-epoch rerun: final result (2026-12-08)

All 300 runs exist, each with 5,000 epochs and `stop_reason: epochs_exhausted`
(checked on every row). Every SLURM task ended COMPLETED with exit code 0 and
no pack reported a failed run; no log holds a traceback or an out-of-memory
error. Two more packs were preempted and requeued (gripper: 25143347_3 after
1 h 13 min on 2026-12-06, 25166973_23 after 3 min); a requeued pack skips the
runs whose rows exist and restarts the others. Correction to the entry of
12:46 on 2026-12-06: of the old gripper packs cancelled then, task 3 had
already run once and been preempted; it was pending again when cancelled. The
CANCELLED records of `pk-gripper` and `pk-blocksworld` are that repacking.
Three laptop-side waiters died with the VPN on 2026-12-07; the cluster jobs
were not affected.

Rows pulled from the ten out roots, merged beside the 600 s rows
(`benchmark/image_result_sources_small10_qwen_ep5000.yaml`, 300 rows, labels
`ROSAME-I_26__res=<native|420>__ep=5000__mode=fixed__budget=none` and the same
for `ROSAME-I_MILP_26`), and every row of the experiment re-scored under
`min_distinct` again (240 rows in blocksworld, hanoi and npuzzle, 300 in depot
and gripper; all scored). Tables below:
`python -m benchmark.image_budget_comparison --experiment <experiment> --hardware-prefix benchmark/running_results_small10_pixel26_ep5000`.

**600 s against 5,000 epochs** (mean over the 30 cells of each arm; same
folds, inputs, image size and seed; predictive metrics under `min_distinct`;
depot and gripper at 70% size in both versions):

| Domain | Arm | Version | Cells | Solved | False plans | Precision / recall | Applicability P / R | Effects P / R | Epochs min / median / max |
|---|---|---|---|---|---|---|---|---|---|
| blocksworld | ROSAME-I 26 | 600 s | 30 | 28% | 60% | 0.76 / 0.53 | 0.58 / 1.00 | 0.95 / 0.28 | 1599 / 2477 / 4258 |
| blocksworld | ROSAME-I 26 | 5,000 epochs | 30 | 28% | 60% | 0.76 / 0.54 | 0.58 / 1.00 | 0.95 / 0.29 | 5000 / 5000 / 5000 |
| blocksworld | ROSAME-I 26+MILP | 600 s | 30 | 72% | 22% | 0.93 / 0.84 | 0.89 / 1.00 | 1.00 / 0.74 | 1058 / 1338 / 1954 |
| blocksworld | ROSAME-I 26+MILP | 5,000 epochs | 30 | 78% | 22% | 0.94 / 0.86 | 0.89 / 1.00 | 1.00 / 0.78 | 5000 / 5000 / 5000 |
| depot | ROSAME-I 26 | 600 s | 30 | 0% | 0% | 0.56 / 0.62 | 0.97 / 0.98 | 0.37 / 0.70 | 1191 / 1562 / 2338 |
| depot | ROSAME-I 26 | 5,000 epochs | 30 | 0% | 0% | 0.57 / 0.63 | 1.00 / 1.00 | 0.35 / 0.72 | 5000 / 5000 / 5000 |
| depot | ROSAME-I 26+MILP | 600 s | 30 | 0% | 80% | 0.74 / 0.58 | 0.83 / 1.00 | 0.99 / 0.43 | 634 / 728 / 888 |
| depot | ROSAME-I 26+MILP | 5,000 epochs | 30 | 0% | 97% | 0.75 / 0.64 | 0.92 / 1.00 | 0.98 / 0.56 | 5000 / 5000 / 5000 |
| gripper | ROSAME-I 26 | 600 s | 30 | 0% | 0% | 0.78 / 0.54 | 0.55 / 0.89 | 1.00 / 0.38 | 928 / 1588 / 2887 |
| gripper | ROSAME-I 26 | 5,000 epochs | 30 | 0% | 0% | 0.78 / 0.58 | 0.69 / 0.97 | 1.00 / 0.45 | 5000 / 5000 / 5000 |
| gripper | ROSAME-I 26+MILP | 600 s | 30 | 0% | 100% | 1.00 / 0.70 | 0.59 / 1.00 | 1.00 / 0.83 | 622 / 846 / 1191 |
| gripper | ROSAME-I 26+MILP | 5,000 epochs | 30 | 0% | 100% | 1.00 / 0.70 | 0.59 / 1.00 | 1.00 / 0.83 | 5000 / 5000 / 5000 |
| hanoi | ROSAME-I 26 | 600 s | 30 | 53% | 18% | 0.78 / 0.78 | 0.68 / 0.99 | 1.00 / 0.72 | 1571 / 1834 / 2138 |
| hanoi | ROSAME-I 26 | 5,000 epochs | 30 | 67% | 18% | 0.81 / 0.87 | 0.76 / 1.00 | 1.00 / 0.83 | 5000 / 5000 / 5000 |
| hanoi | ROSAME-I 26+MILP | 600 s | 30 | 45% | 7% | 0.79 / 0.79 | 0.74 / 0.99 | 1.00 / 0.76 | 596 / 640 / 680 |
| hanoi | ROSAME-I 26+MILP | 5,000 epochs | 30 | 92% | 5% | 0.84 / 0.98 | 0.95 / 1.00 | 1.00 / 0.97 | 5000 / 5000 / 5000 |
| npuzzle | ROSAME-I 26 | 600 s | 30 | 48% | 8% | 0.70 / 0.46 | 0.17 / 1.00 | 1.00 / 0.36 | 515 / 532 / 545 |
| npuzzle | ROSAME-I 26 | 5,000 epochs | 30 | 95% | 5% | 0.85 / 0.84 | 0.61 / 1.00 | 1.00 / 0.77 | 5000 / 5000 / 5000 |
| npuzzle | ROSAME-I 26+MILP | 600 s | 30 | 0% | 0% | 0.95 / 0.29 | 0.04 / 1.00 | 1.00 / 0.00 | 235 / 248 / 257 |
| npuzzle | ROSAME-I 26+MILP | 5,000 epochs | 30 | 100% | 0% | 0.88 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 5000 / 5000 / 5000 |

**Does the conclusion change?**

- **Depot: no.** 0 of 30 cells solve a test problem in either arm at 5,000
  epochs, as at 600 s. With MILP the models now produce a plan that fails on
  97% of the test problems (80% at 600 s). Precision and recall barely move.
  The failure is not an artefact of the 600 s clock.
- **Gripper: no.** 0 of 30 cells in either arm. With MILP every test problem
  gets a false plan in both versions and the scores are identical to two
  decimals; without MILP recall rises from 0.54 to 0.58 and nothing is solved.
- **Npuzzle with MILP: yes.** 0% solved at 600 s (235 to 257 epochs) becomes
  100% at 5,000 epochs, with recall 1.00 and all four predictive metrics at
  1.00. The 600 s result was an artefact of the clock.
- **Npuzzle without MILP: yes, it improves.** 48% to 95% solved.
- **Hanoi: it improves.** Without MILP 53% to 67%; with MILP 45% to 92%, so
  the order of the two arms flips: at 600 s MILP looked harmful, at 5,000
  epochs it helps.
- **Blocksworld: no.** Without MILP 28% in both versions; with MILP 72% to
  78%.

**Time of one 5,000-epoch run.** Unshared runs only: fold 0, one run on one
card with nothing else on it, 6 training sizes per arm. Minutes are the
runner's `training_seconds` (learning only, evaluation excluded). A MILP run
makes one solve per epoch after 50 warm-up epochs.

| Domain | Arm | Card | Unshared runs | Minutes per run: min / median / max | Peak GPU memory (GB) | MILP solves per run: min / median / max | Solve seconds per run: min / median / max |
|---|---|---|---|---|---|---|---|
| blocksworld | ROSAME-I 26 | RTX 6000 Ada Generation | 6 | 12 / 23 / 30 | 5.5 to 17.5 | none | none |
| blocksworld | ROSAME-I 26+MILP | RTX 6000 Ada Generation | 6 | 26 / 39 / 47 | 5.5 to 17.5 | 4950 / 4950 / 4950 | 476 / 583 / 824 |
| depot | ROSAME-I 26 | RTX 6000 Ada Generation | 6 | 24 / 31 / 43 | 6.8 to 19.5 | none | none |
| depot | ROSAME-I 26+MILP | RTX 6000 Ada Generation | 6 | 60 / 78 / 112 | 6.8 to 19.5 | 4950 / 4950 / 4950 | 1496 / 1702 / 2708 |
| gripper | ROSAME-I 26 | RTX 6000 Ada Generation | 6 | 17 / 27 / 40 | 9.8 to 22.9 | none | none |
| gripper | ROSAME-I 26+MILP | RTX 6000 Ada Generation | 6 | 42 / 58 / 84 | 9.8 to 22.9 | 4950 / 4950 / 4950 | 928 / 991 / 1808 |
| hanoi | ROSAME-I 26 | GeForce RTX 4090 | 6 | 24 / 27 / 30 | 4.5 to 9.3 | none | none |
| hanoi | ROSAME-I 26+MILP | GeForce RTX 4090 | 6 | 79 / 83 / 86 | 4.5 to 9.3 | 4950 / 4950 / 4950 | 2222 / 2279 / 2323 |
| npuzzle | ROSAME-I 26 | GeForce RTX 4090 | 6 | 90 / 93 / 95 | 1.8 to 3.3 | none | none |
| npuzzle | ROSAME-I 26+MILP | GeForce RTX 4090 | 6 | 224 / 227 / 232 | 1.8 to 3.3 | 4950 / 4950 / 4950 | 5543 / 5700 / 5784 |

Minutes per run by number of training trajectories (the same 6 unshared runs
per arm, one per size, so each entry is a single run):

| Domain | Arm | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| blocksworld | ROSAME-I 26 | 12 | 18 | 16 | 29 | 28 | 30 |
| blocksworld | ROSAME-I 26+MILP | 26 | 37 | 27 | 40 | 42 | 47 |
| depot | ROSAME-I 26 | 25 | 24 | 26 | 39 | 36 | 43 |
| depot | ROSAME-I 26+MILP | 60 | 78 | 65 | 78 | 112 | 87 |
| gripper | ROSAME-I 26 | 17 | 23 | 25 | 30 | 36 | 40 |
| gripper | ROSAME-I 26+MILP | 42 | 72 | 50 | 54 | 84 | 62 |
| hanoi | ROSAME-I 26 | 24 | 25 | 27 | 28 | 30 | 30 |
| hanoi | ROSAME-I 26+MILP | 79 | 80 | 83 | 84 | 84 | 86 |
| npuzzle | ROSAME-I 26 | 93 | 90 | 91 | 94 | 92 | 95 |
| npuzzle | ROSAME-I 26+MILP | 225 | 232 | 224 | 228 | 231 | 226 |

**Which rows shared a card.** Recorded per row in
`<out root>/hardware/<cell>.json` (`shared_processes`, `mps`, node, card).
Shared runs' seconds are not timings; their accuracy is comparable with the
unshared runs'. The fold 1 to 4 runs of a domain ran on whatever card fitted,
so those rows mix two card types in blocksworld and gripper.

| Domain | Arm | Alone on the card | Shared (processes on the card: runs) | Cards |
|---|---|---|---|---|
| blocksworld | ROSAME-I 26 | 16 | 2: 14 | GeForce RTX 4090 x19, RTX 6000 Ada Generation x11 |
| blocksworld | ROSAME-I 26+MILP | 16 | 2: 14 | GeForce RTX 4090 x19, RTX 6000 Ada Generation x11 |
| depot | ROSAME-I 26 | 6 | 2: 12, 3: 12 | RTX 6000 Ada Generation x30 |
| depot | ROSAME-I 26+MILP | 6 | 2: 12, 3: 12 | RTX 6000 Ada Generation x30 |
| gripper | ROSAME-I 26 | 23 | 2: 7 | RTX 6000 Ada Generation x16, GeForce RTX 4090 x14 |
| gripper | ROSAME-I 26+MILP | 23 | 2: 7 | RTX 6000 Ada Generation x16, GeForce RTX 4090 x14 |
| hanoi | ROSAME-I 26 | 6 | 2: 24 | GeForce RTX 4090 x30 |
| hanoi | ROSAME-I 26+MILP | 6 | 2: 24 | GeForce RTX 4090 x30 |
| npuzzle | ROSAME-I 26 | 6 | 4: 4, 5: 5, 6: 15 | GeForce RTX 4090 x30 |
| npuzzle | ROSAME-I 26+MILP | 6 | 4: 4, 5: 5, 6: 15 | GeForce RTX 4090 x30 |

Caveats: one seed per cell; the 5,000-epoch rows were scored on the cluster
under the old test-state rule and re-scored here; depot and gripper are at 70%
size in this comparison (their original-size 600 s rows are in the section
above and agree with the 70% ones); only the 600 s rows are bounded by the
experiment's `TO=600`.

### Depot and gripper at original size, 5,000 epochs, no time limit (submitted 2026-12-08)

User request: the two ROSAME-I 26 arms on depot and gripper at 800x600 with
5,000 epochs and no time limit, same folds, 60 runs, as a third version beside
the 600 s rows (both sizes) and the 5,000-epoch rows at 70%.

`pixel_cell.sbatch` over `image_small10_qwen_ep5000_native_pixel_cell_manifest.csv`
(rows 180 to 299), one run per task and per card, on the 96 GB cards
(`rtx_pro_6000`), `--nice=1000` so they take a slot only when nothing else of
ours can, 8 h limit, 12 GB host memory and 4 CPUs (the original-size 600 s
fold tasks peaked at 2.9 to 4.4 GB of host memory). Out roots
`benchmark/running_results_small10_pixel26_ep5000native_<domain>_<arm>`,
labels `ROSAME-I_26__res=native__ep=5000__mode=fixed__budget=none` and the
same for `ROSAME-I_MILP_26`. Every run is unshared; fold 0 is the timing
sample as before. A task ends when its run ends.

| Array | Job |
|---|---|
| depot, ROSAME-I 26 | 25202549 |
| depot, +MILP | 25202550 |
| gripper, ROSAME-I 26 | 25202551 |
| gripper, +MILP | 25202552 |

Expected cost from the 600 s rows' epoch rates at original size: about 53
GPU-hours. Not yet in the report tables.

### Depot and gripper at original size, 5,000 epochs: result (2026-12-09)

Arrays 25202549 to 25202552 ran between 2026-12-08 01:20 and 2026-12-09
(96 GB cards, one run per card). All 120 tasks ended COMPLETED with exit code
0; 13 were preempted on the way (7 gripper, 6 gripper+MILP) and requeued, and
a requeued task starts its run again from scratch. All 120 rows have 5,000
epochs and `stop_reason: epochs_exhausted`; no log holds a traceback or an
out-of-memory error. Rows merged beside the others
(`benchmark/image_result_sources_small10_qwen_ep5000.yaml`, labels
`ROSAME-I_26__res=native__ep=5000__mode=fixed__budget=none` and the same for
`ROSAME-I_MILP_26`) and the whole experiment re-scored under `min_distinct`
(depot and gripper now hold 360 rows each, all scored).

The four versions of each arm (600 s and 5,000 epochs, at 70% and at original
size), mean over 30 cells each:

| Domain | Arm | Version | Cells | Solved | False plans | Precision / recall | Applicability P / R | Effects P / R | Epochs min / median / max |
|---|---|---|---|---|---|---|---|---|---|
| depot | ROSAME-I 26, resized to 420 | 600 s | 30 | 0% | 0% | 0.56 / 0.62 | 0.97 / 0.98 | 0.37 / 0.70 | 1191 / 1562 / 2338 |
| depot | ROSAME-I 26, resized to 420 | 5,000 epochs | 30 | 0% | 0% | 0.57 / 0.63 | 1.00 / 1.00 | 0.35 / 0.72 | 5000 / 5000 / 5000 |
| depot | ROSAME-I 26, original size | 600 s | 30 | 0% | 0% | 0.56 / 0.60 | 0.95 / 0.94 | 0.38 / 0.67 | 886 / 1307 / 2393 |
| depot | ROSAME-I 26, original size | 5,000 epochs | 30 | 0% | 0% | 0.57 / 0.63 | 0.99 / 0.99 | 0.36 / 0.72 | 5000 / 5000 / 5000 |
| depot | ROSAME-I 26+MILP, resized to 420 | 600 s | 30 | 0% | 80% | 0.74 / 0.58 | 0.83 / 1.00 | 0.99 / 0.43 | 634 / 728 / 888 |
| depot | ROSAME-I 26+MILP, resized to 420 | 5,000 epochs | 30 | 0% | 97% | 0.75 / 0.64 | 0.92 / 1.00 | 0.98 / 0.56 | 5000 / 5000 / 5000 |
| depot | ROSAME-I 26+MILP, original size | 600 s | 30 | 0% | 73% | 0.73 / 0.58 | 0.84 / 1.00 | 0.99 / 0.43 | 538 / 678 / 950 |
| depot | ROSAME-I 26+MILP, original size | 5,000 epochs | 30 | 0% | 100% | 0.75 / 0.63 | 0.90 / 0.99 | 0.98 / 0.55 | 5000 / 5000 / 5000 |
| gripper | ROSAME-I 26, resized to 420 | 600 s | 30 | 0% | 0% | 0.78 / 0.54 | 0.55 / 0.89 | 1.00 / 0.38 | 928 / 1588 / 2887 |
| gripper | ROSAME-I 26, resized to 420 | 5,000 epochs | 30 | 0% | 0% | 0.78 / 0.58 | 0.69 / 0.97 | 1.00 / 0.45 | 5000 / 5000 / 5000 |
| gripper | ROSAME-I 26, original size | 600 s | 30 | 0% | 0% | 0.78 / 0.52 | 0.50 / 0.86 | 1.00 / 0.34 | 830 / 1366 / 2535 |
| gripper | ROSAME-I 26, original size | 5,000 epochs | 30 | 0% | 3% | 0.78 / 0.53 | 0.59 / 0.92 | 1.00 / 0.38 | 5000 / 5000 / 5000 |
| gripper | ROSAME-I 26+MILP, resized to 420 | 600 s | 30 | 0% | 100% | 1.00 / 0.70 | 0.59 / 1.00 | 1.00 / 0.83 | 622 / 846 / 1191 |
| gripper | ROSAME-I 26+MILP, resized to 420 | 5,000 epochs | 30 | 0% | 100% | 1.00 / 0.70 | 0.59 / 1.00 | 1.00 / 0.83 | 5000 / 5000 / 5000 |
| gripper | ROSAME-I 26+MILP, original size | 600 s | 30 | 0% | 100% | 1.00 / 0.68 | 0.57 / 1.00 | 1.00 / 0.79 | 583 / 812 / 1192 |
| gripper | ROSAME-I 26+MILP, original size | 5,000 epochs | 30 | 0% | 100% | 1.00 / 0.70 | 0.59 / 1.00 | 1.00 / 0.83 | 5000 / 5000 / 5000 |

No version of either arm solves a test problem in depot or gripper: not at
70% nor at original size, not in 600 s nor in 5,000 epochs. Precision and
recall are the same to two decimals across sizes at 5,000 epochs in depot,
and within 0.05 in gripper.

Time of one 5,000-epoch run, unshared fold-0 runs (the original-size runs
were all unshared; fold 0 is shown for both sizes):

| Domain | Arm | Card | Unshared runs | Minutes per run: min / median / max | Peak GPU memory (GB) | MILP solves per run: min / median / max | Solve seconds per run: min / median / max |
|---|---|---|---|---|---|---|---|
| depot | ROSAME-I 26, resized to 420 | RTX 6000 Ada Generation | 6 | 24 / 31 / 43 | 6.8 to 19.5 | none | none |
| depot | ROSAME-I 26, original size | RTX PRO 6000 Blackwell Max-Q Workstation Edition | 6 | 23 / 34 / 47 | 11.9 to 35.7 | none | none |
| depot | ROSAME-I 26+MILP, resized to 420 | RTX 6000 Ada Generation | 6 | 60 / 78 / 112 | 6.8 to 19.5 | 4950 / 4950 / 4950 | 1496 / 1702 / 2708 |
| depot | ROSAME-I 26+MILP, original size | RTX PRO 6000 Blackwell Max-Q Workstation Edition | 6 | 54 / 75 / 95 | 11.9 to 35.7 | 4950 / 4950 / 4950 | 1337 / 1523 / 1606 |
| gripper | ROSAME-I 26, resized to 420 | RTX 6000 Ada Generation | 6 | 17 / 27 / 40 | 9.8 to 22.9 | none | none |
| gripper | ROSAME-I 26, original size | RTX PRO 6000 Blackwell Max-Q Workstation Edition | 6 | 24 / 36 / 51 | 16.6 to 41.9 | none | none |
| gripper | ROSAME-I 26+MILP, resized to 420 | RTX 6000 Ada Generation | 6 | 42 / 58 / 84 | 9.8 to 22.9 | 4950 / 4950 / 4950 | 928 / 991 / 1808 |
| gripper | ROSAME-I 26+MILP, original size | RTX PRO 6000 Blackwell Max-Q Workstation Edition | 6 | 47 / 59 / 79 | 16.6 to 41.9 | 4950 / 4950 / 4950 | 815 / 928 / 1001 |

By number of training trajectories:

| Domain | Arm | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| depot | ROSAME-I 26, resized to 420 | 25 | 24 | 26 | 39 | 36 | 43 |
| depot | ROSAME-I 26, original size | 31 | 23 | 27 | 38 | 42 | 47 |
| depot | ROSAME-I 26+MILP, resized to 420 | 60 | 78 | 65 | 78 | 112 | 87 |
| depot | ROSAME-I 26+MILP, original size | 54 | 66 | 71 | 84 | 78 | 95 |
| gripper | ROSAME-I 26, resized to 420 | 17 | 23 | 25 | 30 | 36 | 40 |
| gripper | ROSAME-I 26, original size | 24 | 31 | 36 | 37 | 46 | 51 |
| gripper | ROSAME-I 26+MILP, resized to 420 | 42 | 72 | 50 | 54 | 84 | 62 |
| gripper | ROSAME-I 26+MILP, original size | 47 | 54 | 60 | 58 | 69 | 79 |

Card sharing:

| Domain | Arm | Alone on the card | Shared (processes on the card: runs) | Cards |
|---|---|---|---|---|
| depot | ROSAME-I 26, resized to 420 | 6 | 2: 12, 3: 12 | RTX 6000 Ada Generation x30 |
| depot | ROSAME-I 26, original size | 30 | none | RTX PRO 6000 Blackwell Max-Q Workstation Edition x30 |
| depot | ROSAME-I 26+MILP, resized to 420 | 6 | 2: 12, 3: 12 | RTX 6000 Ada Generation x30 |
| depot | ROSAME-I 26+MILP, original size | 30 | none | RTX PRO 6000 Blackwell Max-Q Workstation Edition x30 |
| gripper | ROSAME-I 26, resized to 420 | 23 | 2: 7 | RTX 6000 Ada Generation x16, GeForce RTX 4090 x14 |
| gripper | ROSAME-I 26, original size | 30 | none | RTX PRO 6000 Blackwell Max-Q Workstation Edition x30 |
| gripper | ROSAME-I 26+MILP, resized to 420 | 23 | 2: 7 | RTX 6000 Ada Generation x16, GeForce RTX 4090 x14 |
| gripper | ROSAME-I 26+MILP, original size | 30 | none | RTX PRO 6000 Blackwell Max-Q Workstation Edition x30 |

### Dashboard, 2026-12-09

Both pages rebuilt after the merges above
(`python -m benchmark.image_dashboard --image-only --embed --regen-plots` and
`python -m benchmark.image_dashboard --embed`):

- `/Users/shakedsapir/Documents/BGU/thesis/VIP-vision-PDDL/benchmark/running_results/results_dashboard_image_standalone.html`
- `/Users/shakedsapir/Documents/BGU/thesis/VIP-vision-PDDL/benchmark/running_results/results_dashboard_standalone.html`

Checked in the pages' embedded data, small data size, Qwen init+final
variant: 12 series; the four VLM arms and the four original-size pixel series
(two arms, 600 s and 5,000 epochs) hold 5 folds at each of the 6 training
sizes in all five domains; the four 70% series (`res 420`) hold the same in
depot and gripper and nothing elsewhere, as run. Legend names carry the size
and "no time limit" for the 5,000-epoch rows; a 600 s row has no such tag.
