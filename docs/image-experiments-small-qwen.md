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
