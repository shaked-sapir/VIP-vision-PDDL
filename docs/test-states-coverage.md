# Predictive test states per test problem

Written 2026-12-04. Follows open point 2 of
`docs/image-experiments-gripper-carry-analysis.md`.

## What happened

The predictive metrics of a fold are computed on its test states (S_test,
`benchmark/evaluation/test_states_generator.py`): for each test problem the
generator walks a plan with 20% random actions, stops at the goal, and collects
the visited states. Until this change it applied one rule to a walk shorter
than 5 states (`traj_len_min`): drop it and retry, and abandon the problem once
two consecutive dropped walks repeat the previous one's length.

Reproduced on three problems of the small image corpora (per-walk state counts,
in order, until the problem was abandoned):

| problem | walks | states kept |
|---|---|---|
| npuzzle fold 1, `problem4` | 4, 2, 2, 4, 2, 2, 2 | 0 |
| npuzzle fold 1, `problem0` | 3, 3, 3 | 0 |
| blocksworld fold 0, `problem1` | 2, 4, 2, 2, 4, 2, 4, 2, 2, 2 | 0 |
| hanoi fold 0, `problem1` | 0, 0, 0 | 0 |
| hanoi fold 0, `problem0` | 5, 3, 3, 3 | 3 |

- The plans are one to three actions long, so a walk has two to four states,
  and every one of them is dropped. Both test problems of npuzzle fold 1 are of
  this kind, which is why that fold has no test state at all.
- Hanoi `problem1` starts in a state that already satisfies its goal. The plan
  is empty, the walk has no transition, and not even the initial state is kept.
- A problem is also abandoned after it has contributed: hanoi `problem0` gets
  one 5-state walk (3 distinct states) and is then dropped on three short ones,
  with 49 of its 50 walks unused.

In `predictive_metrics.py` a fold without test states builds no simulator, so
every arm was recorded `pred_undefined_reason: no_simulator`, the same reason
as a learned domain that does not parse, and the dashboard scores an undefined
row 0.

## What changed

- **Generator rule** (`TestStatesRule`, `shared.test_states_rule` in a run
  config, `--test-states-rule` on `experiment_runner`):
  - `plan_only`: the previous behaviour, unchanged, and the code default. A
    config or launcher that names no rule gets it.
  - `min_distinct`: a walk that reaches its goal (or finds no plan) continues
    with random state-changing actions until it has visited `traj_len_min` = 5
    distinct states, capped at `traj_len_max`. Every walk is kept. A walk that
    is long enough is not extended. A problem is abandoned only after three
    consecutive walks in which the planner found no plan; the states those
    walks visited are kept.
- **Record**: `test_states.json` keeps AMLGym's literal format. Beside it
  `test_states_info.json` holds the rule, the seed, the walk parameters and,
  per problem, states, walks attempted and walks kept. A `test_states.json`
  without that file predates the rules and is `plan_only`.
- **Existing files are never regenerated, and rules are never mixed.** A fold
  whose `test_states.json` was generated under another rule than the requested
  one raises. The rule is recorded in `run_params.json` (a file without it
  reads as `plan_only`), so resuming an experiment under another rule aborts.
- **Configs that change behaviour**: `run_config.yaml`,
  `run_config_small_image.yaml`, `run_config_small_image_n9.yaml` and
  `run_config_large_image.yaml` name `min_distinct`, so a new experiment
  launched from them gets the new rule (resuming an existing experiment from
  them aborts on the mismatch). `run_config_large.yaml`,
  `run_config_large_pilot.yaml` and `run_config_small_grid.yaml` name
  `plan_only`, which is also what they got before. Every other config names no
  rule and is unchanged. The key is forwarded by `benchmark_runner` (the
  `scripts/cluster_large/` and `scripts/cluster_image/` launchers) and by
  `scripts/cluster/make_manifest.py`.
- **Reason**: a fold in which no test problem has a state is now
  `pred_undefined_reason: no_test_states`. `no_simulator` is left for the case
  where states exist and no simulator could be built.
- **Dashboard**: `no_test_states_folds: zero | exclude` in
  `dashboard_config.yaml`. The builder's default when the key is absent is
  `zero`; the checked-in configs set `exclude` (decided 2026-12-04). Under either
  value a predictive learning curve that holds such folds is captioned with
  their count. `exclude` is decided per row: only a row that is itself
  undefined for want of test states is left out. Rows written before the new reason are recognised by
  `no_simulator` beside an empty `test_states.json`.

## States per test problem, before and after

The five small image corpora (`TO=600__image-small__fs=shared`), 5 folds, 2
test problems per fold, 50 walks per problem, seed `42 + fold`. Each cell is
the two test problems' counts of distinct states. Generated on 2026-12-04 into
a scratch folder from the corpora's problem files and each fold's
`domain_reference.pddl`; nothing in the result trees was touched.

Before (`plan_only`; regenerated, and equal to the stored files in all 25
folds):

| domain | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|---|
| blocksworld | 0 + 19 | 25 + 0 | 19 + 0 | 6 + 27 | 0 + 20 |
| hanoi | 3 + 0 | 3 + 7 | 0 + 15 | 15 + 0 | 13 + 0 |
| npuzzle | 6 + 0 | 0 + 0 | 0 + 4 | 6 + 0 | 0 + 5 |
| depot | 47 + 61 | 75 + 61 | 49 + 73 | 57 + 58 | 79 + 58 |
| gripper | 186 + 164 | 99 + 185 | 123 + 75 | 76 + 72 | 73 + 143 |

After (`min_distinct`):

| domain | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|---|
| blocksworld | 35 + 12 | 25 + 36 | 19 + 8 | 9 + 32 | 9 + 15 |
| hanoi | 9 + 13 | 12 + 9 | 8 + 16 | 15 + 11 | 13 + 10 |
| npuzzle | 17 + 14 | 22 + 15 | 14 + 17 | 15 + 24 | 14 + 15 |
| depot | 47 + 61 | 75 + 61 | 49 + 73 | 57 + 58 | 79 + 58 |
| gripper | 186 + 164 | 99 + 185 | 123 + 75 | 76 + 72 | 73 + 143 |

- Every test problem now has states: the smallest count is 8 (it was 0 for 14
  of the 30 problem slots of blocksworld, hanoi and npuzzle).
- Depot and gripper are identical under both rules, state for state in count:
  none of their walks is short, so nothing is extended and the random stream
  is the same.
- A problem that already had states can move in either direction (blocksworld
  fold 0 `problem10`: 19 to 12). Its own walks are not extended; the random
  stream it receives differs because the problem before it consumed a
  different amount, and under `plan_only` its dropped walks were retried.
- Generation time over the five folds: blocksworld 122 s to 167 s, hanoi 94 s
  to 210 s, npuzzle 19 s to 184 s, depot and gripper unchanged (about 280 s).

## What this does not do

- The stored result trees are not changed. The re-score below is a separate
  tree.
- The states past the goal come from random actions, not from a plan with 20%
  noise. The states added on the three short-plan domains are of
  that kind; their share of each fold was not measured.
- A problem whose initial state has no applicable state-changing action still
  yields nothing.

## The small image experiments re-scored on the new states

Done 2026-12-04 with `benchmark/rescore_predictive_metrics.py`: for each fold
the test states are generated under `min_distinct` (the fold's own seed) and
every row's four predictive fields are recomputed from the model on disk.
Nothing is learned again and no other field of a row changes.

- **Scope**: the 20 gpt-5.2 experiments `TO=600__image-small__fs=shared` with
  and without `__reason=medium` and `__setup=init_final`, five domains: 6,360
  rows in 560 cells. The two gripper Qwen experiments were left out (they were
  being written at the time).
- **Where**: `benchmark/running_results_teststates_min_distinct/<domain>/<experiment>/`
  in the main checkout, laid out like an experiment (`testing/<cell>/fold_result.json`,
  `fold_info.json`, `domain_reference.pddl`, each fold's
  `predictive_power_test_states/`, `evaluation_results/*.json`, and a
  `rescore_info.json`). `benchmark/running_results/` was only read. The folder
  is not ignored by git and holds no models.
- **Models**: every row found its model. In the five `__reason=medium`
  experiments 1,160 rows were merged in without one (the `__reasoning=off` rows
  and the non-native pixel rows); each took the model of the same run in the
  base experiment (equal `learning_time_seconds`).

Checks:

- No field other than the five predictive ones differs in any of the 6,360
  rows.
- Depot and gripper have the same test states under both rules, and their
  re-scored values equal the stored ones to floating-point rounding (largest
  difference 2.2e-16). This is the check that the re-score reproduces the
  original scoring.
- No row is left without test states. Npuzzle fold 1's rows (72 in the base
  experiment) are now scored or `no_applicable_operator`.

Rows by outcome, base experiment (the other variants follow the same pattern):

| domain | stored | re-scored |
|---|---|---|
| blocksworld | 356 scored, 4 `no_applicable_operator` | the same |
| hanoi | 360 scored | the same |
| npuzzle | 223 scored, 65 `no_applicable_operator`, 72 without test states | 272 scored, 88 `no_applicable_operator` |
| depot | 247 scored, 3 `no_applicable_operator` | the same |
| gripper | 250 scored | the same |

Largest change of an arm's mean over its cells, any of the four predictive
metrics, over the four variants. The stored mean leaves the folds without
test states out and counts an undefined row as 0, as the dashboard does under
`exclude`:

| domain | largest change | arms that move by more than 0.05 |
|---|---|---|
| blocksworld | 0.020 | none |
| hanoi | 0.043 | none |
| npuzzle | 0.131 | `ROSAME-I_26__res=native` (+0.12 applicability precision, +0.13 effects recall), `ROSAME-I_26` (+0.06, +0.08), `ROSAME-I_24__res=native` (−0.10 effects precision) |
| depot | 0.000 | none |
| gripper | 0.000 | none |

The npuzzle arm names above are shortened; the labels end in
`__ep=5000__mode=fixed` for the two ICAPS-26 arms.

Not done: the re-scored tree is not merged into `benchmark/running_results/`
and the dashboard does not read it. `merge_result_roots.py` replaces rows by
label but does not carry a fold's test states, so pointing the dashboard's
image `experiment_dir` at the new tree, or copying it over the stored one, is a
separate step to decide.

## Dashboard: the two policies on the stored npuzzle cell

`pred_app_precision`, 3 training trajectories, folds 0 to 4:

| arm | `zero` | `exclude` |
|---|---|---|
| ROSAME_24 | 1.0, 0, 1.0, 1.0, 1.0 (mean 0.80) | 1.0, 1.0, 1.0, 1.0 (mean 1.00) |
| PISAM | 0.12, 0, 0.02, 0.14, 0.01 | 0.12, 0.02, 0.14, 0.01 |

Recommendation: `exclude`. The fold's 0 is the same for every arm and measures
the test set, not a model; it lowers each arm's mean by a fifth of its own
level and widens every band. A row that is undefined because of the model
(`no_applicable_operator`, `no_simulator` with states present) stays 0 under
both values. Decided 2026-12-04: the checked-in dashboard configs set
`exclude`. On the next rebuild the npuzzle predictive panels of the small image
experiments change (fold 1 leaves every arm's mean). In the five
`TO=600__image-small__fs=shared` experiments no other fold is without test
states; the other image variants and the simulated cells were not checked.
