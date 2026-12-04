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
