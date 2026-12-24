# Small image experiment (Qwen) against simulated noise of the same amount

Written 2026-12-06. Advisor's question: how do the learners behave on a VLM's
structured errors compared with random noise of the same amount?

The image experiment is `docs/image-experiments-small-qwen.md` (experiment
`TO=600__image-small10__vlm=qwen3.8-27b__reason=on__fs=shared__setup=init_final`).
This document adds its simulated counterpart: the same 10 problems per domain,
the same 5 folds, training sizes 3 to 8, test problems, test states
(`test_states_rule: min_distinct`), four symbolic arms, 600 s budget and
init + final GT setup, with the interior states corrupted by random flips
instead of by the VLM.

## Short answer

At the same flip rate, the VLM's errors were not harder than random flips for
any of the four arms; for PI-SAM (depot, npuzzle) and ROSAME+MILP (depot) they
were clearly easier, and NPI-SAM solved every test problem on both. The VLM's
errors are structured (in depot 58 % of the flips are on `clear`, 78 % are
false positives and 80 % persist into the next frame, against 19 %, 74 % and
2 % for random flips), but in these five corpora that structure did not hurt
the learners; the one exception in the tables is hanoi PI-SAM, with more false
plans on the VLM data (0.40 against 0.19).

## Summary: solved / false plans

Mean over cells (5 folds x 6 training sizes, x 3 noise seeds for the simulated
columns). "Interior flip rate" is measured on the observations the arms
learned from, frames 1..T-1, pooled over the cells. The mask rate is 0 % in
every column.

| Domain | Column | Interior flip rate | PI-SAM | NPI-SAM | ROSAME | ROSAME+MILP |
|---|---|---|---|---|---|---|
| blocksworld | VLM | 0.10 % | 1.00 / 0.00 | 1.00 / 0.00 | 0.80 / 0.00 | 1.00 / 0.00 |
| blocksworld | sim matched | 0.07 % | 0.97 / 0.03 | 1.00 / 0.00 | 0.80 / 0.00 | 1.00 / 0.00 |
| blocksworld | sim 5 % | 3.68 % | 0.38 / 0.62 | 1.00 / 0.00 | 0.68 / 0.11 | 1.00 / 0.00 |
| blocksworld | sim 10 % | 8.82 % | 0.18 / 0.82 | 1.00 / 0.00 | 0.51 / 0.19 | 0.98 / 0.01 |
| blocksworld | sim 20 % | 17.61 % | 0.13 / 0.87 | 0.96 / 0.04 | 0.34 / 0.30 | 0.68 / 0.18 |
| depot | VLM | 2.90 % | 1.00 / 0.00 | 1.00 / 0.00 | 0.00 / 1.00 | 1.00 / 0.00 |
| depot | sim matched | 2.50 % | 0.02 / 0.73 | 1.00 / 0.00 | 0.00 / 1.00 | 0.78 / 0.21 |
| depot | sim 5 % | 5.17 % | 0.00 / 0.84 | 1.00 / 0.00 | 0.00 / 1.00 | 0.10 / 0.90 |
| depot | sim 10 % | 8.60 % | 0.00 / 0.94 | 0.96 / 0.04 | 0.00 / 1.00 | 0.04 / 0.72 |
| depot | sim 20 % | 17.24 % | 0.00 / 0.99 | 0.78 / 0.22 | 0.00 / 1.00 | 0.00 / 0.57 |
| gripper | VLM | 0.00 % | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| gripper | sim matched | 0.00 % | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| gripper | sim 5 % | 3.27 % | 0.10 / 0.90 | 1.00 / 0.00 | 0.82 / 0.17 | 0.99 / 0.01 |
| gripper | sim 10 % | 9.81 % | 0.00 / 1.00 | 1.00 / 0.00 | 0.37 / 0.53 | 0.41 / 0.59 |
| gripper | sim 20 % | 19.62 % | 0.00 / 1.00 | 1.00 / 0.00 | 0.01 / 0.78 | 0.03 / 0.97 |
| hanoi | VLM | 0.87 % | 0.60 / 0.40 | 1.00 / 0.00 | 0.90 / 0.00 | 0.97 / 0.00 |
| hanoi | sim matched | 0.69 % | 0.53 / 0.19 | 1.00 / 0.00 | 0.87 / 0.02 | 0.99 / 0.01 |
| hanoi | sim 5 % | 4.32 % | 0.27 / 0.53 | 1.00 / 0.00 | 0.59 / 0.16 | 0.84 / 0.16 |
| hanoi | sim 10 % | 8.62 % | 0.21 / 0.76 | 0.99 / 0.01 | 0.43 / 0.19 | 0.60 / 0.39 |
| hanoi | sim 20 % | 18.66 % | 0.20 / 0.77 | 0.91 / 0.09 | 0.24 / 0.32 | 0.40 / 0.53 |
| npuzzle | VLM | 0.13 % | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| npuzzle | sim matched | 0.11 % | 0.86 / 0.14 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| npuzzle | sim 5 % | 4.26 % | 0.22 / 0.78 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| npuzzle | sim 10 % | 8.51 % | 0.09 / 0.91 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| npuzzle | sim 20 % | 16.99 % | 0.00 / 1.00 | 1.00 / 0.00 | 0.92 / 0.08 | 1.00 / 0.00 |

Gripper's VLM data has no interior flip, so its matched column is noise-free.
Its metrics equal the VLM column in every arm and every metric, which also
checks that the simulated path reproduces the image path on identical data.

## What was run

**Data.** `benchmark/data/<domain>/small10__symbolic`: the symbolic pool of the
10 problems of each image corpus (pddl, GT json, `gt_trajectories/`), staged by
`benchmark/stage_simulated_corpus.py`. Problem folders keep their names, so the
fold split is the image run's. Checked on all 1,740 simulated cells: training
problems and test problems equal the image cell of the same name
(`fold_mismatches` empty in the report); a local smoke cell produced a
byte-identical `test_states.json`.

**Code change (commit `785155fd2`).** The simulated path kept only state 0
clean. It now takes the run's GT setup:

- `SimulatedDataSource(gt_setup=...)`, `prepare_simulated_observations(gt_setup=...)`,
  `create_bounded_noisy_observation(gt_setup=...)`: the endpoint states the
  setup gives are neither masked nor flipped, and they are the GT states in
  the map the MILP arms read and in the prepared tuples. The default is `init`,
  the behaviour before the change. A setup without the initial state is refused.
- `benchmark_runner` passes `shared.gt_setup` to a simulated source as it does
  to an image source; `run_params.json` records `gt_setup` and
  `simulation_seed`.
- `simulation.seeds` in a run config is a noise-seed axis: one cell per seed,
  named `...__nseed=<seed>`; `--only-seed` selects one.
- A simulated fold records its realised corruption in `fold_info.json`, as an
  image fold does.
- Tests: `benchmark/experiment_running_helpers/test_simulated_gt_setup.py`,
  `benchmark/test_benchmark_runner_filters.py` (seed axis),
  `benchmark/evaluation/test_vlm_vs_simulated_report.py`.

**Arms.** As in the image run: `PISAM`, `PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add`,
`ROSAME_24`, `ROSAME_MILP_24` (`gt_setup: init_final`, `goal_mode: gt`). The
`shared` block of the two run configs is the image config's.

**Noise levels.**

| Level | Config | Strategy | Nominal value |
|---|---|---|---|
| matched | `benchmark/run_config_small10_sim_matched.yaml` | `random`: every atom of an interior state flips independently | blocksworld 0.0014, depot 0.031, gripper 0.0, hanoi 0.0082, npuzzle 0.0013 |
| 5 %, 10 %, 20 % | `benchmark/run_config_small10_sim_stress.yaml` | `percentage`: that share of the atoms of every interior state flipped | 0.05, 0.1, 0.2 |

The matched level does not use `percentage`: that strategy flips at least one
atom in every state, which is 0.5 % to 3.3 % of an interior state's atoms in
these corpora even at nominal 0.1 %, above the VLM's rate in four of five
domains.

The target of the matched level is the VLM's flip rate on interior frames
*after fold preparation* (endpoint states from the GT, frame-axiom repair of
state 1 from state 0), because that is what the arms read: blocksworld
0.126 %, depot 2.775 %, gripper 0 %, hanoi 0.729 % (0.815 % before
preparation), npuzzle 0.127 % (0.147 % before). The nominal values were chosen
on the 10 problems of each corpus with 120 independent seeds, so that the
realised rate after the same repair lands on the target (realised: about
0.12 %, 2.77 %, 0.74 %, 0.13 %). In the experiment's cells the realised rate is a
little below the VLM's (table above: 0.07 against 0.10 %, 2.50 against 2.90 %,
0.69 against 0.87 %, 0.11 against 0.13 %), because cells weight the problems
differently from the corpus and three seeds are few draws at these rates. The
VLM column therefore carries slightly more flips than its matched column.

**Seeds.** Three noise seeds per level (42, 142, 242; a fold adds its index).
Gripper's matched level is noise-free, so it ran once.

**Experiments.** `benchmark/running_results/<domain>/TO=600__sim-small10__setup=init_final__nstrat=<random|percentage>__mask=0.0__noise=<p>__nseed=<seed>`,
58 experiments, 1,740 cells, 6,960 rows.

**Jobs.** Pinned copy of commit `785155fd2` in `~/projects/VIP-small10-sim`.
`scripts/cluster_image/simulated_fold.sbatch` with
`scripts/cluster_image/sim_small10_manifest.csv` (290 rows: domain, noise,
seed, fold; six training sizes inside a task), 20 arrays, one per domain and
level: jobs 25150449 to 25150468, submitted 2026-12-05 at about 19:45, last task ended
00:06. 290 of 290 tasks completed with exit code 0, 6 finished cells each.
All on AMD EPYC 7763 nodes (`cpu256`), no GPU. Task wall time 3 to 39 minutes
(blocksworld 3 to 11, gripper 5 to 13, depot 10 to 23, hanoi 6 to 24, npuzzle
9 to 39).

## Per-domain tables

Produced by `python -m benchmark.evaluation.vlm_vs_simulated_report --spec benchmark/evaluation/vlm_vs_simulated_small10.yaml`.
The VLM column is copied from the image experiment's `fold_result.json` rows
(scored under `min_distinct`); its observation figures are measured on the
image corpus's trajectories after fold preparation. Precision and recall are
the syntactic ones of the learned model against the reference domain;
"app." and "eff." are the predictive applicability and effect metrics. A
predictive value undefined for a fold without test states would be left out
(none occurred); any other undefined value counts as 0 (one row: hanoi, 20 %,
ROSAME, `no_applicable_operator`).

In the error-structure tables the counts are pooled over cells, so a problem
that is in several cells is counted once per cell; shares and rates are not
affected by that. "Flip persistence" is, of the atoms flipped in an interior
frame that is followed by another interior frame, the share flipped again in
that next frame.

### Per-domain tables: blocksworld

|  | VLM | sim matched (p=0.0014) | sim 5 % | sim 10 % | sim 20 % |
|---|---|---|---|---|---|
| cells (folds x sizes x seeds) | 30 | 90 | 90 | 90 | 90 |
| interior mask rate | 0.00 % | 0.00 % | 0.00 % | 0.00 % | 0.00 % |
| interior flip rate | 0.10 % | 0.07 % | 3.68 % | 8.82 % | 17.61 % |

| arm | metric | VLM | sim matched (p=0.0014) | sim 5 % | sim 10 % | sim 20 % |
|---|---|---|---|---|---|---|
| PI-SAM | solved | 1.00 | 0.97 | 0.38 | 0.18 | 0.13 |
| PI-SAM | false plans | 0.00 | 0.03 | 0.62 | 0.82 | 0.87 |
| PI-SAM | precision | 0.94 | 0.94 | 0.84 | 0.75 | 0.65 |
| PI-SAM | recall | 1.00 | 1.00 | 0.92 | 0.83 | 0.76 |
| PI-SAM | app. precision | 1.00 | 0.99 | 0.72 | 0.42 | 0.26 |
| PI-SAM | app. recall | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| PI-SAM | eff. precision | 1.00 | 1.00 | 0.87 | 0.81 | 0.76 |
| PI-SAM | eff. recall | 1.00 | 1.00 | 1.00 | 0.94 | 0.84 |
| NPI-SAM (MILP loop) | solved | 1.00 | 1.00 | 1.00 | 1.00 | 0.96 |
| NPI-SAM (MILP loop) | false plans | 0.00 | 0.00 | 0.00 | 0.00 | 0.04 |
| NPI-SAM (MILP loop) | precision | 0.94 | 0.94 | 0.94 | 0.94 | 0.94 |
| NPI-SAM (MILP loop) | recall | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 |
| NPI-SAM (MILP loop) | app. precision | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 |
| NPI-SAM (MILP loop) | app. recall | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| NPI-SAM (MILP loop) | eff. precision | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| NPI-SAM (MILP loop) | eff. recall | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 |
| ROSAME | solved | 0.80 | 0.80 | 0.68 | 0.51 | 0.34 |
| ROSAME | false plans | 0.00 | 0.00 | 0.11 | 0.19 | 0.30 |
| ROSAME | precision | 0.98 | 0.98 | 0.96 | 0.93 | 0.84 |
| ROSAME | recall | 1.00 | 1.00 | 0.98 | 0.94 | 0.84 |
| ROSAME | app. precision | 1.00 | 1.00 | 0.98 | 0.91 | 0.81 |
| ROSAME | app. recall | 0.95 | 0.95 | 0.97 | 0.97 | 0.98 |
| ROSAME | eff. precision | 1.00 | 1.00 | 0.97 | 0.96 | 0.91 |
| ROSAME | eff. recall | 1.00 | 1.00 | 0.97 | 0.93 | 0.83 |
| ROSAME+MILP | solved | 1.00 | 1.00 | 1.00 | 0.98 | 0.68 |
| ROSAME+MILP | false plans | 0.00 | 0.00 | 0.00 | 0.01 | 0.18 |
| ROSAME+MILP | precision | 1.00 | 1.00 | 1.00 | 1.00 | 0.96 |
| ROSAME+MILP | recall | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 |
| ROSAME+MILP | app. precision | 1.00 | 1.00 | 1.00 | 1.00 | 0.97 |
| ROSAME+MILP | app. recall | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 |
| ROSAME+MILP | eff. precision | 1.00 | 1.00 | 1.00 | 1.00 | 0.96 |
| ROSAME+MILP | eff. recall | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 |

| error structure, interior frames | VLM | sim matched (p=0.0014) | sim 5 % | sim 10 % | sim 20 % |
|---|---|---|---|---|---|
| flipped atoms (pooled over cells) | 30 | 62 | 3360 | 8052 | 16080 |
| predicate with most flips | on | on | on | on | on |
| its share of all flips | 100.0 % | 69.4 % | 56.2 % | 58.1 % | 59.2 % |
| its share of all atoms | 58.0 % | 58.0 % | 58.0 % | 58.0 % | 58.0 % |
| its own flip rate | 0.2 % | 0.1 % | 3.6 % | 8.8 % | 18.0 % |
| predicates with a flip | 1 | 3 | 5 | 5 | 5 |
| predicates in the domain | 5 | 5 | 5 | 5 | 5 |
| false positives | 0 | 58 | 2635 | 6197 | 12796 |
| false negatives | 30 | 4 | 725 | 1855 | 3284 |
| flip persistence into next frame | 0.0 % | 0.0 % | 5.2 % | 11.7 % | 19.8 % |

### Per-domain tables: depot

|  | VLM | sim matched (p=0.031) | sim 5 % | sim 10 % | sim 20 % |
|---|---|---|---|---|---|
| cells (folds x sizes x seeds) | 30 | 90 | 90 | 90 | 90 |
| interior mask rate | 0.00 % | 0.00 % | 0.00 % | 0.00 % | 0.00 % |
| interior flip rate | 2.90 % | 2.50 % | 5.17 % | 8.60 % | 17.24 % |

| arm | metric | VLM | sim matched (p=0.031) | sim 5 % | sim 10 % | sim 20 % |
|---|---|---|---|---|---|---|
| PI-SAM | solved | 1.00 | 0.02 | 0.00 | 0.00 | 0.00 |
| PI-SAM | false plans | 0.00 | 0.73 | 0.84 | 0.94 | 0.99 |
| PI-SAM | precision | 0.89 | 0.79 | 0.67 | 0.60 | 0.50 |
| PI-SAM | recall | 0.84 | 0.77 | 0.72 | 0.68 | 0.61 |
| PI-SAM | app. precision | 1.00 | 0.82 | 0.64 | 0.52 | 0.35 |
| PI-SAM | app. recall | 0.92 | 0.92 | 0.92 | 0.92 | 0.92 |
| PI-SAM | eff. precision | 0.94 | 0.84 | 0.67 | 0.61 | 0.48 |
| PI-SAM | eff. recall | 1.00 | 1.00 | 0.99 | 0.98 | 0.89 |
| NPI-SAM (MILP loop) | solved | 1.00 | 1.00 | 1.00 | 0.96 | 0.78 |
| NPI-SAM (MILP loop) | false plans | 0.00 | 0.00 | 0.00 | 0.04 | 0.22 |
| NPI-SAM (MILP loop) | precision | 0.92 | 0.92 | 0.92 | 0.92 | 0.90 |
| NPI-SAM (MILP loop) | recall | 0.83 | 0.82 | 0.82 | 0.82 | 0.81 |
| NPI-SAM (MILP loop) | app. precision | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 |
| NPI-SAM (MILP loop) | app. recall | 0.92 | 0.92 | 0.92 | 0.92 | 0.91 |
| NPI-SAM (MILP loop) | eff. precision | 1.00 | 1.00 | 1.00 | 1.00 | 0.97 |
| NPI-SAM (MILP loop) | eff. recall | 0.94 | 1.00 | 1.00 | 1.00 | 0.99 |
| ROSAME | solved | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| ROSAME | false plans | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ROSAME | precision | 0.85 | 0.82 | 0.78 | 0.74 | 0.63 |
| ROSAME | recall | 0.90 | 0.85 | 0.83 | 0.80 | 0.72 |
| ROSAME | app. precision | 0.84 | 0.81 | 0.76 | 0.70 | 0.56 |
| ROSAME | app. recall | 1.00 | 0.99 | 0.99 | 0.98 | 0.97 |
| ROSAME | eff. precision | 0.87 | 0.88 | 0.82 | 0.78 | 0.65 |
| ROSAME | eff. recall | 0.93 | 0.91 | 0.89 | 0.86 | 0.77 |
| ROSAME+MILP | solved | 1.00 | 0.78 | 0.10 | 0.04 | 0.00 |
| ROSAME+MILP | false plans | 0.00 | 0.21 | 0.90 | 0.72 | 0.57 |
| ROSAME+MILP | precision | 0.79 | 0.80 | 0.78 | 0.74 | 0.66 |
| ROSAME+MILP | recall | 0.84 | 0.80 | 0.78 | 0.76 | 0.72 |
| ROSAME+MILP | app. precision | 1.00 | 0.96 | 0.88 | 0.79 | 0.69 |
| ROSAME+MILP | app. recall | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 |
| ROSAME+MILP | eff. precision | 0.93 | 1.00 | 1.00 | 0.98 | 0.89 |
| ROSAME+MILP | eff. recall | 1.00 | 1.00 | 1.00 | 0.99 | 0.98 |

| error structure, interior frames | VLM | sim matched (p=0.031) | sim 5 % | sim 10 % | sim 20 % |
|---|---|---|---|---|---|
| flipped atoms (pooled over cells) | 1997 | 5155 | 10677 | 17754 | 35573 |
| predicate with most flips | clear | on | clear | clear | clear |
| its share of all flips | 57.6 % | 18.8 % | 21.9 % | 21.5 % | 19.7 % |
| its share of all atoms | 19.2 % | 17.3 % | 19.2 % | 19.2 % | 19.2 % |
| its own flip rate | 8.7 % | 2.7 % | 5.9 % | 9.6 % | 17.7 % |
| predicates with a flip | 4 | 10 | 10 | 10 | 10 |
| predicates in the domain | 10 | 10 | 10 | 10 | 10 |
| false positives | 1556 | 3814 | 7761 | 13254 | 26708 |
| false negatives | 441 | 1341 | 2916 | 4500 | 8865 |
| flip persistence into next frame | 79.7 % | 1.8 % | 5.3 % | 9.7 % | 19.6 % |

### Per-domain tables: gripper

|  | VLM | sim matched (p=0.0) | sim 5 % | sim 10 % | sim 20 % |
|---|---|---|---|---|---|
| cells (folds x sizes x seeds) | 30 | 30 | 90 | 90 | 90 |
| interior mask rate | 0.00 % | 0.00 % | 0.00 % | 0.00 % | 0.00 % |
| interior flip rate | 0.00 % | 0.00 % | 3.27 % | 9.81 % | 19.62 % |

| arm | metric | VLM | sim matched (p=0.0) | sim 5 % | sim 10 % | sim 20 % |
|---|---|---|---|---|---|---|
| PI-SAM | solved | 1.00 | 1.00 | 0.10 | 0.00 | 0.00 |
| PI-SAM | false plans | 0.00 | 0.00 | 0.90 | 1.00 | 1.00 |
| PI-SAM | precision | 0.92 | 0.92 | 0.80 | 0.62 | 0.48 |
| PI-SAM | recall | 1.00 | 1.00 | 0.83 | 0.68 | 0.60 |
| PI-SAM | app. precision | 1.00 | 1.00 | 0.60 | 0.33 | 0.23 |
| PI-SAM | app. recall | 0.83 | 0.83 | 0.83 | 0.83 | 0.83 |
| PI-SAM | eff. precision | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| PI-SAM | eff. recall | 1.00 | 1.00 | 1.00 | 0.92 | 0.68 |
| NPI-SAM (MILP loop) | solved | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| NPI-SAM (MILP loop) | false plans | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| NPI-SAM (MILP loop) | precision | 0.92 | 0.92 | 0.92 | 0.92 | 0.92 |
| NPI-SAM (MILP loop) | recall | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| NPI-SAM (MILP loop) | app. precision | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| NPI-SAM (MILP loop) | app. recall | 0.83 | 0.83 | 0.83 | 0.83 | 0.83 |
| NPI-SAM (MILP loop) | eff. precision | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| NPI-SAM (MILP loop) | eff. recall | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ROSAME | solved | 1.00 | 1.00 | 0.82 | 0.37 | 0.01 |
| ROSAME | false plans | 0.00 | 0.00 | 0.17 | 0.53 | 0.78 |
| ROSAME | precision | 1.00 | 1.00 | 0.99 | 0.95 | 0.89 |
| ROSAME | recall | 1.00 | 1.00 | 0.99 | 0.94 | 0.83 |
| ROSAME | app. precision | 1.00 | 1.00 | 0.97 | 0.88 | 0.73 |
| ROSAME | app. recall | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ROSAME | eff. precision | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ROSAME | eff. recall | 1.00 | 1.00 | 1.00 | 0.99 | 0.90 |
| ROSAME+MILP | solved | 1.00 | 1.00 | 0.99 | 0.41 | 0.03 |
| ROSAME+MILP | false plans | 0.00 | 0.00 | 0.01 | 0.59 | 0.97 |
| ROSAME+MILP | precision | 1.00 | 1.00 | 1.00 | 0.95 | 0.90 |
| ROSAME+MILP | recall | 1.00 | 1.00 | 1.00 | 0.95 | 0.90 |
| ROSAME+MILP | app. precision | 1.00 | 1.00 | 1.00 | 0.88 | 0.74 |
| ROSAME+MILP | app. recall | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ROSAME+MILP | eff. precision | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ROSAME+MILP | eff. recall | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

| error structure, interior frames | VLM | sim matched (p=0.0) | sim 5 % | sim 10 % | sim 20 % |
|---|---|---|---|---|---|
| flipped atoms (pooled over cells) | 0 | 0 | 4946 | 14840 | 29670 |
| predicate with most flips | n/a | n/a | at | at | at |
| its share of all flips | n/a | n/a | 45.5 % | 44.4 % | 43.2 % |
| its share of all atoms | n/a | n/a | 42.9 % | 42.9 % | 42.9 % |
| its own flip rate | n/a | n/a | 3.5 % | 10.2 % | 19.8 % |
| predicates with a flip | 0 | 0 | 4 | 4 | 4 |
| predicates in the domain | 4 | 4 | 4 | 4 | 4 |
| false positives | 0 | 0 | 3306 | 10346 | 20999 |
| false negatives | 0 | 0 | 1640 | 4494 | 8671 |
| flip persistence into next frame | n/a | n/a | 2.2 % | 10.6 % | 22.8 % |

### Per-domain tables: hanoi

|  | VLM | sim matched (p=0.0082) | sim 5 % | sim 10 % | sim 20 % |
|---|---|---|---|---|---|
| cells (folds x sizes x seeds) | 30 | 90 | 90 | 90 | 90 |
| interior mask rate | 0.00 % | 0.00 % | 0.00 % | 0.00 % | 0.00 % |
| interior flip rate | 0.87 % | 0.69 % | 4.32 % | 8.62 % | 18.66 % |

| arm | metric | VLM | sim matched (p=0.0082) | sim 5 % | sim 10 % | sim 20 % |
|---|---|---|---|---|---|---|
| PI-SAM | solved | 0.60 | 0.53 | 0.27 | 0.21 | 0.20 |
| PI-SAM | false plans | 0.40 | 0.19 | 0.53 | 0.76 | 0.77 |
| PI-SAM | precision | 0.70 | 0.67 | 0.51 | 0.39 | 0.28 |
| PI-SAM | recall | 0.95 | 0.97 | 0.84 | 0.71 | 0.57 |
| PI-SAM | app. precision | 0.77 | 0.84 | 0.48 | 0.24 | 0.08 |
| PI-SAM | app. recall | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| PI-SAM | eff. precision | 0.93 | 0.91 | 0.71 | 0.61 | 0.54 |
| PI-SAM | eff. recall | 1.00 | 1.00 | 0.98 | 0.94 | 0.84 |
| NPI-SAM (MILP loop) | solved | 1.00 | 1.00 | 1.00 | 0.99 | 0.91 |
| NPI-SAM (MILP loop) | false plans | 0.00 | 0.00 | 0.00 | 0.01 | 0.09 |
| NPI-SAM (MILP loop) | precision | 0.73 | 0.73 | 0.73 | 0.73 | 0.73 |
| NPI-SAM (MILP loop) | recall | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 |
| NPI-SAM (MILP loop) | app. precision | 1.00 | 1.00 | 1.00 | 0.99 | 0.95 |
| NPI-SAM (MILP loop) | app. recall | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| NPI-SAM (MILP loop) | eff. precision | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| NPI-SAM (MILP loop) | eff. recall | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ROSAME | solved | 0.90 | 0.87 | 0.59 | 0.43 | 0.24 |
| ROSAME | false plans | 0.00 | 0.02 | 0.16 | 0.19 | 0.32 |
| ROSAME | precision | 0.83 | 0.83 | 0.80 | 0.74 | 0.61 |
| ROSAME | recall | 1.00 | 0.99 | 0.97 | 0.93 | 0.81 |
| ROSAME | app. precision | 1.00 | 0.99 | 0.93 | 0.83 | 0.55 |
| ROSAME | app. recall | 0.99 | 0.99 | 0.99 | 0.98 | 0.96 |
| ROSAME | eff. precision | 1.00 | 0.99 | 0.95 | 0.93 | 0.83 |
| ROSAME | eff. recall | 1.00 | 1.00 | 0.99 | 0.97 | 0.89 |
| ROSAME+MILP | solved | 0.97 | 0.99 | 0.84 | 0.60 | 0.40 |
| ROSAME+MILP | false plans | 0.00 | 0.01 | 0.16 | 0.39 | 0.53 |
| ROSAME+MILP | precision | 0.84 | 0.84 | 0.83 | 0.78 | 0.64 |
| ROSAME+MILP | recall | 1.00 | 1.00 | 0.98 | 0.93 | 0.80 |
| ROSAME+MILP | app. precision | 1.00 | 0.99 | 0.92 | 0.78 | 0.48 |
| ROSAME+MILP | app. recall | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 |
| ROSAME+MILP | eff. precision | 1.00 | 1.00 | 1.00 | 0.99 | 0.95 |
| ROSAME+MILP | eff. recall | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 |

| error structure, interior frames | VLM | sim matched (p=0.0082) | sim 5 % | sim 10 % | sim 20 % |
|---|---|---|---|---|---|
| flipped atoms (pooled over cells) | 685 | 1614 | 10157 | 20281 | 43907 |
| predicate with most flips | on-disc | on-disc | smaller-disc | smaller-disc | smaller-disc |
| its share of all flips | 28.6 % | 29.1 % | 26.3 % | 25.6 % | 26.2 % |
| its share of all atoms | 25.4 % | 25.4 % | 25.4 % | 25.4 % | 25.4 % |
| its own flip rate | 1.0 % | 0.8 % | 4.5 % | 8.7 % | 19.3 % |
| predicates with a flip | 5 | 6 | 6 | 6 | 6 |
| predicates in the domain | 6 | 6 | 6 | 6 | 6 |
| false positives | 266 | 1017 | 6687 | 12632 | 26829 |
| false negatives | 419 | 597 | 3470 | 7649 | 17078 |
| flip persistence into next frame | 0.0 % | 0.2 % | 5.3 % | 10.7 % | 20.7 % |

### Per-domain tables: npuzzle

|  | VLM | sim matched (p=0.0013) | sim 5 % | sim 10 % | sim 20 % |
|---|---|---|---|---|---|
| cells (folds x sizes x seeds) | 30 | 90 | 90 | 90 | 90 |
| interior mask rate | 0.00 % | 0.00 % | 0.00 % | 0.00 % | 0.00 % |
| interior flip rate | 0.13 % | 0.11 % | 4.26 % | 8.51 % | 16.99 % |

| arm | metric | VLM | sim matched (p=0.0013) | sim 5 % | sim 10 % | sim 20 % |
|---|---|---|---|---|---|---|
| PI-SAM | solved | 1.00 | 0.86 | 0.22 | 0.09 | 0.00 |
| PI-SAM | false plans | 0.00 | 0.14 | 0.78 | 0.91 | 1.00 |
| PI-SAM | precision | 0.78 | 0.62 | 0.48 | 0.43 | 0.33 |
| PI-SAM | recall | 1.00 | 0.91 | 0.65 | 0.62 | 0.57 |
| PI-SAM | app. precision | 1.00 | 0.63 | 0.07 | 0.02 | 0.00 |
| PI-SAM | app. recall | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| PI-SAM | eff. precision | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| PI-SAM | eff. recall | 1.00 | 1.00 | 0.99 | 0.82 | 0.62 |
| NPI-SAM (MILP loop) | solved | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| NPI-SAM (MILP loop) | false plans | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| NPI-SAM (MILP loop) | precision | 0.78 | 0.78 | 0.78 | 0.78 | 0.78 |
| NPI-SAM (MILP loop) | recall | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| NPI-SAM (MILP loop) | app. precision | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| NPI-SAM (MILP loop) | app. recall | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| NPI-SAM (MILP loop) | eff. precision | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| NPI-SAM (MILP loop) | eff. recall | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ROSAME | solved | 1.00 | 1.00 | 1.00 | 1.00 | 0.92 |
| ROSAME | false plans | 0.00 | 0.00 | 0.00 | 0.00 | 0.08 |
| ROSAME | precision | 0.88 | 0.87 | 0.84 | 0.82 | 0.78 |
| ROSAME | recall | 1.00 | 0.99 | 0.96 | 0.94 | 0.88 |
| ROSAME | app. precision | 1.00 | 1.00 | 0.94 | 0.86 | 0.63 |
| ROSAME | app. recall | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ROSAME | eff. precision | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ROSAME | eff. recall | 1.00 | 1.00 | 1.00 | 1.00 | 0.97 |
| ROSAME+MILP | solved | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ROSAME+MILP | false plans | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| ROSAME+MILP | precision | 0.88 | 0.88 | 0.86 | 0.84 | 0.77 |
| ROSAME+MILP | recall | 1.00 | 1.00 | 0.98 | 0.95 | 0.89 |
| ROSAME+MILP | app. precision | 1.00 | 1.00 | 0.99 | 0.90 | 0.50 |
| ROSAME+MILP | app. recall | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ROSAME+MILP | eff. precision | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ROSAME+MILP | eff. recall | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

| error structure, interior frames | VLM | sim matched (p=0.0013) | sim 5 % | sim 10 % | sim 20 % |
|---|---|---|---|---|---|
| flipped atoms (pooled over cells) | 231 | 612 | 22977 | 45907 | 91676 |
| predicate with most flips | neighbor | neighbor | neighbor | neighbor | neighbor |
| its share of all flips | 100.0 % | 51.5 % | 50.9 % | 51.1 % | 50.2 % |
| its share of all atoms | 50.0 % | 50.0 % | 50.0 % | 50.0 % | 50.0 % |
| its own flip rate | 0.3 % | 0.1 % | 4.3 % | 8.7 % | 17.1 % |
| predicates with a flip | 1 | 3 | 3 | 3 | 3 |
| predicates in the domain | 3 | 3 | 3 | 3 | 3 |
| false positives | 231 | 535 | 18786 | 36594 | 72531 |
| false negatives | 0 | 77 | 4191 | 9313 | 19145 |
| flip persistence into next frame | 0.0 % | 0.0 % | 4.5 % | 9.9 % | 19.9 % |


## Spread over noise seeds

Solved and false-plans ratios per noise seed (30 cells each), matched level and
5 %:

| Domain | Level | Arm | Solved per seed (42 / 142 / 242) | False plans per seed |
|---|---|---|---|---|
| blocksworld | matched | PI-SAM | 1.00 / 0.92 / 1.00 | 0.00 / 0.08 / 0.00 |
| blocksworld | matched | NPI-SAM | 1.00 / 1.00 / 1.00 | 0.00 / 0.00 / 0.00 |
| blocksworld | matched | ROSAME | 0.80 / 0.80 / 0.80 | 0.00 / 0.00 / 0.00 |
| blocksworld | matched | ROSAME+MILP | 1.00 / 1.00 / 1.00 | 0.00 / 0.00 / 0.00 |
| blocksworld | 5 % | PI-SAM | 0.48 / 0.25 / 0.40 | 0.52 / 0.75 / 0.60 |
| blocksworld | 5 % | NPI-SAM | 1.00 / 1.00 / 1.00 | 0.00 / 0.00 / 0.00 |
| blocksworld | 5 % | ROSAME | 0.72 / 0.67 / 0.65 | 0.08 / 0.13 / 0.10 |
| blocksworld | 5 % | ROSAME+MILP | 1.00 / 1.00 / 1.00 | 0.00 / 0.00 / 0.00 |
| depot | matched | PI-SAM | 0.00 / 0.03 / 0.03 | 0.97 / 0.47 / 0.77 |
| depot | matched | NPI-SAM | 1.00 / 1.00 / 1.00 | 0.00 / 0.00 / 0.00 |
| depot | matched | ROSAME | 0.00 / 0.00 / 0.00 | 1.00 / 1.00 / 1.00 |
| depot | matched | ROSAME+MILP | 0.93 / 0.75 / 0.67 | 0.07 / 0.22 / 0.33 |
| depot | 5 % | PI-SAM | 0.00 / 0.00 / 0.00 | 0.83 / 0.80 / 0.90 |
| depot | 5 % | NPI-SAM | 1.00 / 1.00 / 1.00 | 0.00 / 0.00 / 0.00 |
| depot | 5 % | ROSAME | 0.00 / 0.00 / 0.00 | 1.00 / 1.00 / 1.00 |
| depot | 5 % | ROSAME+MILP | 0.20 / 0.07 / 0.03 | 0.80 / 0.93 / 0.97 |
| gripper | 5 % | PI-SAM | 0.07 / 0.20 / 0.03 | 0.93 / 0.80 / 0.97 |
| gripper | 5 % | NPI-SAM | 1.00 / 1.00 / 1.00 | 0.00 / 0.00 / 0.00 |
| gripper | 5 % | ROSAME | 0.80 / 1.00 / 0.67 | 0.20 / 0.00 / 0.30 |
| gripper | 5 % | ROSAME+MILP | 1.00 / 1.00 / 0.97 | 0.00 / 0.00 / 0.03 |
| hanoi | matched | PI-SAM | 0.57 / 0.70 / 0.33 | 0.23 / 0.17 / 0.17 |
| hanoi | matched | NPI-SAM | 1.00 / 1.00 / 1.00 | 0.00 / 0.00 / 0.00 |
| hanoi | matched | ROSAME | 0.90 / 0.93 / 0.78 | 0.02 / 0.00 / 0.03 |
| hanoi | matched | ROSAME+MILP | 1.00 / 1.00 / 0.97 | 0.00 / 0.00 / 0.03 |
| hanoi | 5 % | PI-SAM | 0.32 / 0.25 / 0.25 | 0.42 / 0.52 / 0.65 |
| hanoi | 5 % | NPI-SAM | 1.00 / 1.00 / 1.00 | 0.00 / 0.00 / 0.00 |
| hanoi | 5 % | ROSAME | 0.60 / 0.58 / 0.58 | 0.17 / 0.17 / 0.15 |
| hanoi | 5 % | ROSAME+MILP | 1.00 / 0.87 / 0.65 | 0.00 / 0.13 / 0.35 |
| npuzzle | matched | PI-SAM | 1.00 / 1.00 / 0.57 | 0.00 / 0.00 / 0.43 |
| npuzzle | matched | NPI-SAM | 1.00 / 1.00 / 1.00 | 0.00 / 0.00 / 0.00 |
| npuzzle | matched | ROSAME | 1.00 / 1.00 / 1.00 | 0.00 / 0.00 / 0.00 |
| npuzzle | matched | ROSAME+MILP | 1.00 / 1.00 / 1.00 | 0.00 / 0.00 / 0.00 |
| npuzzle | 5 % | PI-SAM | 0.15 / 0.27 / 0.25 | 0.85 / 0.73 / 0.75 |
| npuzzle | 5 % | NPI-SAM | 1.00 / 1.00 / 1.00 | 0.00 / 0.00 / 0.00 |
| npuzzle | 5 % | ROSAME | 1.00 / 1.00 / 1.00 | 0.00 / 0.00 / 0.00 |
| npuzzle | 5 % | ROSAME+MILP | 1.00 / 1.00 / 1.00 | 0.00 / 0.00 / 0.00 |

## How the errors are distributed

Matched level against the VLM, interior frames (numbers from the tables above
and the report's JSON):

| Domain | Data | Flip rate | Most-flipped predicate: share of flips (share of atoms) | False positives : false negatives | Flip persistence |
|---|---|---|---|---|---|
| blocksworld | VLM | 0.10 % | `on` 100 % (58 %) | 0 : 30 | 0 % |
| blocksworld | random | 0.07 % | `on` 69 % (58 %) | 58 : 4 | 0 % |
| depot | VLM | 2.90 % | `clear` 58 % (19 %) | 1556 : 441 | 79.7 % |
| depot | random | 2.50 % | `on` 19 % (17 %) | 3814 : 1341 | 1.8 % |
| gripper | VLM | 0 % | no flip | 0 : 0 | n/a |
| hanoi | VLM | 0.87 % | `on-disc` 29 % (25 %) | 266 : 419 | 0 % |
| hanoi | random | 0.69 % | `on-disc` 29 % (25 %) | 1017 : 597 | 0.2 % |
| npuzzle | VLM | 0.13 % | `neighbor` 100 % (50 %) | 231 : 0 | 0 % |
| npuzzle | random | 0.11 % | `neighbor` 52 % (50 %) | 535 : 77 | 0 % |

- **Depot** is the domain where the VLM's errors are structured: all flips are
  on 4 of 10 predicates (`clear` 8.7 % of its atoms, `in-truck` 9.4 %, `on`
  3.9 %, `at` 0.08 %), `clear` and `on` errors are almost all false positives,
  `in-truck` errors are all false negatives, and 80 % of the flips are still
  there in the next frame. Random flips at the same rate spread over all 10
  predicates in proportion to their atoms and 2 % persist.
- **Blocksworld and npuzzle**: the VLM's few flips are all on one predicate
  and in one direction (`on` read false; `neighbor` read true), none
  persisting. With so few flips this is one or two mistakes of the corpus
  counted in several cells (2 flipped atoms in the blocksworld corpus, 13 in
  npuzzle).
- **Hanoi**: the VLM's flips are spread over predicates about as random flips
  are; they differ in direction (more false negatives than false positives,
  the reverse of random flips, which mostly hit false atoms) and in that
  `on-disc` and `on-peg` errors come in equal numbers of false positives and
  false negatives (98 : 98 and 88 : 88), which is a disc read at another
  place.
- Random flips are mostly false positives in every domain because most atoms
  of a state are false.

## What the tables support

1. **Same amount, VLM against random.** In no domain and for no arm is the
   solved ratio on the VLM data lower than on random flips of the matched
   level by more than 0.02 (hanoi ROSAME+MILP 0.97 against 0.99). It is higher
   for PI-SAM in depot (1.00 against 0.02), npuzzle (1.00 against 0.86), hanoi
   (0.60 against 0.53) and blocksworld (1.00 against 0.97), and for ROSAME+MILP
   in depot (1.00 against 0.78). The VLM column carries slightly more flips
   than the matched column, so the difference is not explained by the amount.
2. **Where the VLM data is worse.** Hanoi PI-SAM gives more false plans on the
   VLM data (0.40 against 0.19; on the VLM data every unsolved test problem is a
   false plan, on random flips part of them end without a plan). In depot, NPI-SAM's
   predictive effect recall is 0.94 on the VLM data against 1.00, and
   ROSAME+MILP's syntactic precision and effect precision are slightly lower
   (0.79 against 0.80, 0.93 against 1.00), with solved 1.00 in both arms.
3. **Depot.** The VLM's depot errors are the most structured and the most
   frequent of the five corpora (2.9 %), and three of four arms solve every
   test problem on them. Random flips at 2.5 % bring PI-SAM to 0.02 solved and
   ROSAME+MILP to 0.78; at 5 % ROSAME+MILP falls to 0.10. ROSAME solves
   nothing in depot in any column.
4. **Stress levels.** NPI-SAM solves at least 0.96 of the test problems up to
   10 % in every domain and at least 0.78 at 20 % (depot 0.78, hanoi 0.91,
   blocksworld 0.96, gripper and npuzzle 1.00). PI-SAM is at or below 0.38 at
   5 % in every domain. ROSAME and ROSAME+MILP degrade with the level, except
   in npuzzle, where they stay at 0.92 or above.
5. **One draw does not decide the matched cells of NPI-SAM** (1.00 on all
   three seeds in every domain). It does move PI-SAM (npuzzle 1.00 / 1.00 /
   0.57) and ROSAME+MILP in depot (0.93 / 0.75 / 0.67).

Not shown by these tables: why structured errors are easier. The earlier
gripper analysis (`docs/image-experiments-gripper-carry-analysis.md`) found a
VLM whose repeated mistake defeated every learner; in this round's corpora no
such case occurs (gripper has no interior flip at all), so the two findings
are about different error patterns and do not contradict each other.

## Failures and what was not run

- No task and no cell failed: 290 of 290 tasks ended with exit code 0, every
  arm has a row in each of the 1,740 cells.
- The queue delayed the run: the tasks waited on priority (the scheduler first
  estimated 2026-12-07 18:00 for most of them). I lowered my pending tasks
  from 6 to 2 CPUs and from 8 h to 4 h; the runner is single-threaded and
  CP-SAT runs one worker, but the image run's symbolic tasks had 6 CPUs, so
  this is a difference in the allocation. Three tasks (blocksworld matched,
  seed 42, folds 0 to 2) ran with 6 CPUs before the change.
- The first calibration used 40 consecutive seeds and gave wrong rates,
  because the noiser seeds each state with seed + call index, so consecutive
  seeds reuse each other's draws. It was redone with 120 seeds 500 apart. For
  the same reason, in the experiment fold f + 1 of a seed reuses the random
  draws of fold f shifted by one state (on other trajectories); the three
  seeds are 100 apart and do not overlap.
- Matched realised rates are 10 to 30 % (relative) below the VLM's in the
  cells; not re-run with a higher nominal value.
- The matched level uses the `random` strategy and the stress levels use
  `percentage`; the two were not run at each other's levels.
- No mask level other than 0 was run (the VLM masked nothing).
- The pixel arms have no simulated counterpart and were not run.
- Nothing was pushed; the simulated corpora and results are local and in
  `~/projects/VIP-small10-sim` on the cluster.
