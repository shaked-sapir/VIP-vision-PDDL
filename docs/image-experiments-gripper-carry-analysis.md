# Gripper: why a low flip rate still breaks the learners

Written 2026-11-15. Numbers were measured on 2026-11-14 and 2026-11-15 from
the corpora and result files named in section 2.

The question: on gripper, the VLM trajectories without reasoning carry fewer
flipped atoms than the simulated trajectories, yet no symbolic arm solves a
single test problem on them, while NPI-SAM solves every problem on the
simulated ones.

The answer: the VLM's errors are not spread at random. They sit on the true
`carry` facts, and half of them are the same mistake, the ball reported in the
other hand. The overall flip rate hides this.

## 1. The table

Each problem is counted once in all four columns.

| | gpt-5.2, reasoning off | gpt-5.2, reasoning medium | Symbolic (simulated) | Symbolic, heavier noise |
|---|---|---|---|---|
| **Overall mask rate** | 2.3 % | 3.3 % | 3.3 % | 3.3 % |
| **Overall flip rate** | 5.8 % | 0.4 % | 9.4 % | 25.2 % |
| Mask rate on `carry` atoms | 2.5 % | 4.6 % | 2.9 % | 2.9 % |
| Flip rate on `carry` atoms | 7.9 % | 0.4 % | 10.2 % | 25.0 % |
| **True `carry` facts** | 84 | 84 | 92 | 92 |
| read correctly | 5 (6 %) | 53 (63 %) | 75 (82 %) | 64 (70 %) |
| same ball in the other hand | 43 (51 %) | 3 (4 %) | 1 (1 %) | 8 (9 %) |
| read as false | 24 (29 %) | 0 | 11 (12 %) | 15 (16 %) |
| masked | 12 (14 %) | 28 (33 %) | 5 (5 %) | 5 (5 %) |
| **Test problems solved** | | | | |
| PI-SAM | 0.00 | 0.24 | 0.00 | 0.00 |
| NPI-SAM | 0.00 | 1.00 | 1.00 | 1.00 |
| ROSAME | 0.00 | 1.00 | 0.23 | 0.00 |
| ROSAME+MILP | 0.00 | 1.00 | 0.20 | 0.00 |

## 2. How each part was measured

**gpt-5.2 columns.** The image corpora
`benchmark/data/gripper/multi_problem_04-07-2026T14:50:04__model=gpt-5.2__steps=100__fs=shared`
(reasoning off) and `...__fs=shared__reason=medium`: 9 problems, 119 frames,
held-out scored example, init GT setup. Every classified state is compared
with the corpus `gt_trajectories/`.

**Symbolic columns.** The simulated grid cells
`benchmark/running_results/gripper/simulation-final-run__mask=0.01__noise=0.1`
and `...noise=0.3`, largest training size (8). The rates in the table are what
the data carries, not the nominal ones. Noise is drawn separately in every
fold, so each of the 10 problems is taken from the first fold that trains on
it. Pooling all five folds instead (40 trajectories, 366 true `carry` facts)
gives 81 % and 65 % read correctly, against 82 % and 70 % here.

**The four outcomes of a true `carry` fact.** Masked: the atom is masked in
the observation. Read correctly: it is observed true. Same ball in the other
hand: it is observed false and `carry` of the same ball with the other gripper
is observed true. Read as false: everything else.

**Test problems solved.** Mean solving ratio over all cells of the experiment:
25 cells for the image experiments
(`TO=600__image-small__fs=shared` and `...__reason=medium`, 5 folds, training
sizes 3 to 7) and 30 cells for the simulated ones (5 folds, sizes 3 to 8).
Row labels: `PISAM`; NPI-SAM is `PISAM_MILP_LOOP__schema=pre_and_add` on image
data and `PISAM_MILP_LOOP__schema=pre_and_add__solve=60` on simulated data;
`ROSAME_24`; `ROSAME_MILP_24` (init and final fixed in the MILP in all four
columns).

The counting uses `_aligned_states`, `_atom_key` and `gt_trajectory_lookup`
from `benchmark/algorithm_adapters/lamanna/realised_rates.py`. It was run as
an inline script and is not checked in.

## 3. What the table shows

- **Fewer flips, worse outcome.** Without reasoning the VLM data has a lower
  overall flip rate than the simulated cell (5.8 % against 9.4 %) and every
  arm solves nothing on it. NPI-SAM solves everything on the simulated cell,
  and still does at 25.2 % flips.
- **The flip rate on `carry` atoms does not show it either** (7.9 % against
  10.2 %). Most `carry` atoms are false and are read correctly. The errors sit
  on the true ones.
- **In simulation the truth stays in the majority.** 82 % of the true `carry`
  facts are right at 9.4 % flips and 70 % at 25.2 %. Without reasoning the VLM
  gets 6 % right.
- **The VLM repeats one mistake.** Half of the true `carry` facts are reported
  with the ball in the other hand. Random noise produces that pattern 1 % of
  the time at the matched rate. In the frame the "R" gripper is drawn on the
  left.
- **Reasoning turns wrong answers into abstentions.** With reasoning, no true
  `carry` fact is read as false and 3 are swapped; the remaining 28 are
  masked. A learner ignores a masked atom and has to repair a wrong one.
- **The ranking of the arms differs between the two kinds of data.** On the
  reasoning-on VLM data ROSAME and ROSAME+MILP solve everything. On the
  simulated cells they solve about 0.2 at 9.4 % flips and nothing at 25.2 %,
  where NPI-SAM solves everything.

Qwen3.8-27B shows the same pattern on the first five gripper problems (46
true `carry` facts): thinking off, 52 % read correctly and 48 % in the other
hand; thinking on, 100 % read correctly. Its four symbolic arms solve 0.00
with thinking off and 1.00 with thinking on, on all nine problems. The
per-fact breakdown on all nine problems has not been computed.

## 4. Open points

1. **`problem9` is missing from the depot and gripper image corpora.** Under
   the held-out example protocol the one-shot example must come from outside
   the corpus. Blocksworld, hanoi and npuzzle render an extra state for it and
   keep 10 problems. Depot and gripper took `problem9` of their 10 shipped
   problems (`src/domains/<domain>/example/`), so their `__fs=shared` corpora
   hold problems 0 to 8. As a result those two domains train on 3 to 7
   trajectories instead of 3 to 8 and have 25 cells instead of 30, and their
   image corpus differs from the simulated one (84 against 92 true `carry`
   facts above). To solve: render a separate example problem for each of the
   two domains with `VisualizerRenderer`, return `problem9` to the corpus,
   classify it under every VLM variant, and rerun the two domains' image
   experiments.
2. **Npuzzle fold 1 has no predictive test states.** The fold's
   `test_states.json` holds zero states for both of its test problems
   (`problem4`, `problem0`), in all four gpt-5.2 small image experiments. Every
   arm, symbolic and pixel, is therefore undefined on that fold
   (`pred_undefined_reason: no_simulator`, 6 cells per experiment), and the
   dashboard scores an undefined row as 0. The four predictive panels show
   npuzzle with one fold in five at 0 for all arms alike: an arm that is at
   1.0 on the other four folds reads 0.8 with a wide band.

   The same gap exists in a milder form elsewhere. Test states per fold, as
   the two test problems' counts:

   | domain | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |
   |---|---|---|---|---|---|
   | blocksworld | 0 + 19 | 25 + 0 | 19 + 0 | 6 + 27 | 0 + 20 |
   | hanoi | 3 + 0 | 3 + 7 | 0 + 15 | 15 + 0 | 13 + 0 |
   | npuzzle | 6 + 0 | 0 + 0 | 0 + 4 | 6 + 0 | 0 + 5 |
   | depot | 47 + 61 | 75 + 61 | 49 + 73 | 57 + 58 | 79 + 58 |
   | gripper | 186 + 164 | 99 + 185 | 123 + 75 | 76 + 72 | 73 + 143 |

   On blocksworld, hanoi and npuzzle most folds are scored on one test problem
   and on a handful of states (3 to 27), against 100 to 350 on depot and
   gripper.

   Probable cause, read from `benchmark/evaluation/test_states_generator.py`
   and not confirmed by a run: a walk shorter than 5 states is rejected, and a
   problem whose walks stay short is abandoned with no states. The test
   problems of these three corpora have short plans.

   Confirmed and fixed in the code on 2026-12-04
   (`docs/test-states-coverage.md`): the generator's new default rule
   continues a short walk past its goal, every test problem then has at least
   8 states, and a fold without states is recorded `no_test_states`. The
   dashboard configs leave such a fold out of the mean
   (`no_test_states_folds: exclude`, decided 2026-12-04) and caption the curve
   with its count. The existing gpt-5.2 image results are re-scored on
   regenerated states in `benchmark/running_results_teststates_min_distinct/`;
   the stored tree and the dashboard still hold the old scores.
3. **The Qwen per-fact breakdown covers five of the nine gripper problems.**
4. **The counting script is not in the repository.**
