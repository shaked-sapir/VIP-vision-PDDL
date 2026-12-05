# Object detection: what the classifier is given, and how good the detector is

Date: 2026-12-04. Script: `benchmark/object_detection_quality.py`.
Stored detector outputs: `benchmark/object_detection_results/`.

## Short version

- In every image run so far, the fluent classifier was given the **true object
  list of the problem**. The "detector" object exists, but it never calls the
  VLM: it returns the objects of the ground-truth trajectory, which are the
  `(:objects ...)` of the problem `.pddl`. This holds for all five domains.
- So object detection has contributed no error to any reported image result,
  and there were no stored detector outputs to evaluate.
- To answer the quality question, the detector was run for real (VLM call on,
  gpt-5.2, frame 0 only, one call per problem). It is exact in blocksworld,
  depot, gripper and npuzzle. In hanoi it misses the fourth disc in 3 of 10
  problems (4 of 10 with the held-out example). It never invents or mistypes
  an object.
- The Qwen3.8-27B numbers are **still to be run** (server not up); the command
  is at the end.

## 1. Which object list does the classifier use?

### The trace

1. `benchmark/data_generator.py:197-207` (`_build_handler`) builds the domain's
   handler; `run_inference` (`:210-234`) calls `handler.run_pipeline` per
   problem folder. Neither passes anything about objects.
2. `src/trajectory_handlers/image_trajectory_handler.py:193-195` calls
   `init_visual_components(frame 0)` once per problem.
3. `src/trajectory_handlers/llm_visual_components_mixin.py:41-47` builds the
   detector and calls `detect(frame 0)`; `:49-55` hands the result to the
   classifier as `type_to_objects=detected_objects`. So formally the
   classifier uses the detector's output.
4. But the detector is built without `inference_mode`
   (`llm_visual_components_mixin.py:41-45`), and the default is `False`
   (`src/object_detection/llm_object_detector.py:28`). With it off,
   `_detect_once` returns the stored example answer and makes no VLM call
   (`llm_object_detector.py:95-96`).
5. That stored answer is the object list of state 0 of the problem's
   ground-truth `_trajectory.json` (`llm_object_detector.py:41-43`, `:112-119`;
   each domain detector fills `fewshot_examples` from it in its `__init__`).
   The JSON's object list is the problem file's `(:objects ...)` block
   (`src/utils/trajectory_json_converter.py:42-55`, `:159-163`).
6. Nothing in `src/`, `benchmark/` or `scripts/` sets `inference_mode=True`.
   The five domain handlers only name the detector and classifier classes
   (`src/trajectory_handlers/llm_{blocks,depot,gripper,hanoi,npuzzle}_trajectory_handler.py`).

Checked directly as well: for one problem of each of the five small corpora,
the pipeline's `detect()` output equals the objects declared in the problem
`.pddl` (after the blocksworld letter-to-colour renaming).

### Per domain

| Domain | Detector class | What the classifier receives today |
|---|---|---|
| blocksworld | `LLMBlocksObjectDetector` | Declared blocks, renamed to colours (`a`→`red`, …, `llm_blocks_object_detector.py:23-33`) |
| depot | `LLMDepotObjectDetector` | Declared depots, trucks, cranes, piles, packages (`llm_depot_object_detector.py:38-39`) |
| gripper | `LLMGripperObjectDetector` | Declared rooms, balls, grippers (`llm_gripper_object_detector.py:46-47`) |
| hanoi | `LLMHanoiObjectDetector` | Declared discs and pegs (`llm_hanoi_object_detector.py:53-63`) |
| npuzzle | `LLMNpuzzleObjectDetector` | Declared positions and tiles (`llm_npuzzle_object_detector.py:38-40`) |

This matches Roni's remark: the object list is known ahead, and the pipeline
already uses it. The only thing that is misleading is the name "detector".

### What would happen downstream if the detector were switched on and erred

The classifier builds its whole predicate universe from the object list
(`_generate_all_possible_predicates`, used at
`src/fluent_classification/llm_fluent_classifier.py:223-225`), puts the list in
its system prompt, and returns exactly that universe (`:194`).

- **Missed object.** No fluent about it is ever asked for or returned. In the
  written trajectory those fluents are simply absent, in every frame, and an
  absent fluent is read as false (closed world). They are not masked. So every
  true fluent of that object (for a missed hanoi disc: `on`, `clear`,
  `smaller`) becomes a silent wrong "false" for the whole trajectory, while the
  actions, which come from the ground truth, still name the object. With
  init+final given as ground truth the two endpoint states are corrected, the
  interior frames are not.
- **Invented object.** The universe and the prompt gain fluents about an object
  that does not exist. The VLM then scores them; any it marks true or
  uncertain enters the trajectory or the `.masking_info` with an object the
  problem file does not declare.
- **Mistyped object.** It is grounded only in the predicates of the wrong
  type, so it acts as a missed object for its real fluents and an invented one
  for the others.
- A wrong list also changes the classifier's system prompt, so it changes the
  prompt-cache prefix for that problem.

## 2. Detector quality (gpt-5.2)

### How it was measured

- The detector class of each domain, unchanged, with `inference_mode=True`.
  One call per problem on frame 0. Vendor block `openai` (gpt-5.2,
  temperature 0, no reasoning).
- Truth: the `(:objects ...)` of the problem `.pddl`, in the detector's naming
  (blocksworld colours).
- Scored over the domain's PDDL types. *Missed*: a declared object not
  detected. *Invented*: a detected object that is not declared. *Mistyped*: a
  declared name detected under another type. Precision = correct / detected,
  recall = correct / declared. A problem is *exact* when none of the three
  occurs.
- Objects of a type the domain does not have are listed apart ("other types")
  and not counted as invented. This only occurs in blocksworld, where the
  prompt itself asks for the gripper and the table; the classifier reads only
  the `block` type.
- Main protocol: **no example** (the target frame alone). The detector's own
  default example is the target frame with its true answer, which would leak.
  The held-out example (`example_dir`) has exactly the target's object list in
  depot, gripper and npuzzle, so it would be uninformative there. It was run
  for hanoi only, where the example has 3 discs and the problems 4.
- Corpora: the five small corpora. Depot and gripper hold 9 problems today
  (problem 9 is the example folder), so 48 problems, not 50.

| Domain | Corpus |
|---|---|
| blocksworld | `benchmark/data/blocksworld/blocks_predefined_problems1-10_final-version__fs=shared` |
| depot | `benchmark/data/depot/multi_problem_04-07-2026T01:32:08__model=gpt-5.2__steps=100__fs=shared` |
| gripper | `benchmark/data/gripper/multi_problem_04-07-2026T14:50:04__model=gpt-5.2__steps=100__fs=shared` |
| hanoi | `benchmark/data/hanoi/hanoi_generated_problem1__final-version_fixed__fs=shared` |
| npuzzle | `benchmark/data/npuzzle/npuzzle_prob0_6-10steps_generate__fs=shared` |

Calls made: 48 without an example and 10 for hanoi with the example, 58 in
total (about 45k prompt tokens and 3k completion tokens).

### Summary (gpt-5.2, no example)

| Domain | Problems | Declared objects | Detected | Correct | Missed | Invented | Mistyped | Precision | Recall | Exact problems |
|---|---|---|---|---|---|---|---|---|---|---|
| blocksworld | 10 | 43 | 43 | 43 | 0 | 0 | 0 | 1.000 | 1.000 | 10/10 |
| depot | 9 | 90 | 90 | 90 | 0 | 0 | 0 | 1.000 | 1.000 | 9/9 |
| gripper | 9 | 90 | 90 | 90 | 0 | 0 | 0 | 1.000 | 1.000 | 9/9 |
| hanoi | 10 | 70 | 67 | 67 | 3 | 0 | 0 | 1.000 | 0.957 | 7/10 |
| npuzzle | 10 | 170 | 170 | 170 | 0 | 0 | 0 | 1.000 | 1.000 | 10/10 |

Hanoi with the held-out 3-disc example: 66 of 70 correct, recall 0.943,
precision 1.000, 6/10 exact (table below).

Limits of these numbers: one frame per problem, and within a domain the
problems have almost the same objects (identical in depot, gripper, hanoi and
npuzzle; 4 or 5 blocks in blocksworld). They say the detector reads these
scenes correctly, not that it generalises to other object counts.

### blocksworld

| Problem | Declared | Detected | Correct | Missed | Invented | Mistyped | Other types | Exact |
|---|---|---|---|---|---|---|---|---|
| problem1 | 4 | 4 | 4 | – | – | – | brown:table, gray:gripper | yes |
| problem2 | 4 | 4 | 4 | – | – | – | brown:table, gray:gripper | yes |
| problem3 | 4 | 4 | 4 | – | – | – | brown:table, gray:gripper | yes |
| problem4 | 4 | 4 | 4 | – | – | – | brown:table, gray:gripper | yes |
| problem5 | 4 | 4 | 4 | – | – | – | brown:table, gray:gripper | yes |
| problem6 | 4 | 4 | 4 | – | – | – | brown:table, gray:gripper | yes |
| problem7 | 5 | 5 | 5 | – | – | – | brown:table, gray:gripper | yes |
| problem8 | 5 | 5 | 5 | – | – | – | brown:table, gray:gripper | yes |
| problem9 | 4 | 4 | 4 | – | – | – | brown:table, gray:gripper | yes |
| problem10 | 5 | 5 | 5 | – | – | – | brown:table, gray:gripper | yes |

### depot

| Problem | Declared | Detected | Correct | Missed | Invented | Mistyped | Other types | Exact |
|---|---|---|---|---|---|---|---|---|
| problem0 | 10 | 10 | 10 | – | – | – | – | yes |
| problem1 | 10 | 10 | 10 | – | – | – | – | yes |
| problem2 | 10 | 10 | 10 | – | – | – | – | yes |
| problem3 | 10 | 10 | 10 | – | – | – | – | yes |
| problem4 | 10 | 10 | 10 | – | – | – | – | yes |
| problem5 | 10 | 10 | 10 | – | – | – | – | yes |
| problem6 | 10 | 10 | 10 | – | – | – | – | yes |
| problem7 | 10 | 10 | 10 | – | – | – | – | yes |
| problem8 | 10 | 10 | 10 | – | – | – | – | yes |

### gripper

| Problem | Declared | Detected | Correct | Missed | Invented | Mistyped | Other types | Exact |
|---|---|---|---|---|---|---|---|---|
| problem0 | 10 | 10 | 10 | – | – | – | – | yes |
| problem1 | 10 | 10 | 10 | – | – | – | – | yes |
| problem2 | 10 | 10 | 10 | – | – | – | – | yes |
| problem3 | 10 | 10 | 10 | – | – | – | – | yes |
| problem4 | 10 | 10 | 10 | – | – | – | – | yes |
| problem5 | 10 | 10 | 10 | – | – | – | – | yes |
| problem6 | 10 | 10 | 10 | – | – | – | – | yes |
| problem7 | 10 | 10 | 10 | – | – | – | – | yes |
| problem8 | 10 | 10 | 10 | – | – | – | – | yes |

### hanoi

No example:

| Problem | Declared | Detected | Correct | Missed | Invented | Mistyped | Other types | Exact |
|---|---|---|---|---|---|---|---|---|
| problem0 | 7 | 7 | 7 | – | – | – | – | yes |
| problem1 | 7 | 6 | 6 | d4:disc | – | – | – | no |
| problem2 | 7 | 7 | 7 | – | – | – | – | yes |
| problem3 | 7 | 7 | 7 | – | – | – | – | yes |
| problem4 | 7 | 7 | 7 | – | – | – | – | yes |
| problem5 | 7 | 7 | 7 | – | – | – | – | yes |
| problem6 | 7 | 6 | 6 | d4:disc | – | – | – | no |
| problem7 | 7 | 7 | 7 | – | – | – | – | yes |
| problem8 | 7 | 7 | 7 | – | – | – | – | yes |
| problem9 | 7 | 6 | 6 | d4:disc | – | – | – | no |

With the held-out example (`src/domains/hanoi/example`, 3 discs):

| Problem | Declared | Detected | Correct | Missed | Invented | Mistyped | Other types | Exact |
|---|---|---|---|---|---|---|---|---|
| problem0 | 7 | 7 | 7 | – | – | – | – | yes |
| problem1 | 7 | 6 | 6 | d4:disc | – | – | – | no |
| problem2 | 7 | 7 | 7 | – | – | – | – | yes |
| problem3 | 7 | 7 | 7 | – | – | – | – | yes |
| problem4 | 7 | 6 | 6 | d4:disc | – | – | – | no |
| problem5 | 7 | 7 | 7 | – | – | – | – | yes |
| problem6 | 7 | 6 | 6 | d4:disc | – | – | – | no |
| problem7 | 7 | 7 | 7 | – | – | – | – | yes |
| problem8 | 7 | 7 | 7 | – | – | – | – | yes |
| problem9 | 7 | 6 | 6 | d4:disc | – | – | – | no |

The hanoi error is a miscount, not a naming problem: the reply lists `d1`,
`d2`, `d3` and three pegs for a frame that shows four discs (for example
problem1, frame 0: three discs stacked on the left peg and one on the right
peg). The detector names discs by size rank, so a count of three yields
`d1..d3` and the largest name is the one that goes missing. All discs have the
same colour, which is what makes the count hard.

### npuzzle

| Problem | Declared | Detected | Correct | Missed | Invented | Mistyped | Other types | Exact |
|---|---|---|---|---|---|---|---|---|
| problem0 | 17 | 17 | 17 | – | – | – | – | yes |
| problem1 | 17 | 17 | 17 | – | – | – | – | yes |
| problem2 | 17 | 17 | 17 | – | – | – | – | yes |
| problem3 | 17 | 17 | 17 | – | – | – | – | yes |
| problem4 | 17 | 17 | 17 | – | – | – | – | yes |
| problem5 | 17 | 17 | 17 | – | – | – | – | yes |
| problem6 | 17 | 17 | 17 | – | – | – | – | yes |
| problem7 | 17 | 17 | 17 | – | – | – | – | yes |
| problem8 | 17 | 17 | 17 | – | – | – | – | yes |
| problem9 | 17 | 17 | 17 | – | – | – | – | yes |

## 3. Qwen3.8-27B, thinking on (run 2026-12-04)

Run on the five new 10-problem corpora
(`benchmark/data/<domain>/small10__vlm=qwen3.8-27b__reason=on__fs=shared__setup=init_final`),
50 problems, one call each, no example, against the thinking-on server of job
25129757 (`Qwen/Qwen3.8-27B-FP8`, `reasoning_effort: medium`, temperature 0).
Stored outputs: `benchmark/object_detection_results/vllm_think__example=none/`.

| Domain | Problems | Declared objects | Detected | Correct | Missed | Invented | Mistyped | Precision | Recall | Exact problems |
|---|---|---|---|---|---|---|---|---|---|---|
| blocksworld | 10 | 43 | 43 | 43 | 0 | 0 | 0 | 1.000 | 1.000 | 10/10 |
| depot | 10 | 100 | 100 | 100 | 0 | 0 | 0 | 1.000 | 1.000 | 10/10 |
| gripper | 10 | 100 | 100 | 100 | 0 | 0 | 0 | 1.000 | 1.000 | 10/10 |
| hanoi | 10 | 70 | 70 | 70 | 0 | 0 | 0 | 1.000 | 1.000 | 10/10 |
| npuzzle | 10 | 170 | 170 | 170 | 0 | 0 | 0 | 1.000 | 1.000 | 10/10 |

- Every problem is exact in every domain, including the three hanoi problems
  where gpt-5.2 counted three discs instead of four.
- As with gpt-5.2, the blocksworld replies also list the table and the gripper
  (`brown:table`, `grey:gripper` or `gray:gripper`), which are not domain types
  and are not counted.
- Cost: 50 calls, 36k prompt tokens, 18k completion tokens (reasoning
  included), 622 s of request time with one call in flight: 7 to 8 s per call
  in blocksworld and depot, 10 s in gripper, 17 to 20 s in npuzzle and hanoi.
- The run was made from the laptop through an SSH tunnel to the serving node
  (`ssh -N -L 18001:ise-6000-01:8001 bgu`, `VIP_LLM_BASE_URL=http://localhost:18001/v1`),
  with the two commands below and the `small10` corpora in place of the
  gpt-5.2 ones.

The commands, as written before the server was up (vendor block `vllm_think`;
`VIP_LLM_BASE_URL` names the serving node):

```bash
python -m benchmark.object_detection_quality detect --vendor vllm_think --example none \
  --corpus "blocksworld=benchmark/data/blocksworld/blocks_predefined_problems1-10_final-version__fs=shared" \
  --corpus "depot=benchmark/data/depot/multi_problem_04-07-2026T01:32:08__model=gpt-5.2__steps=100__fs=shared" \
  --corpus "gripper=benchmark/data/gripper/multi_problem_04-07-2026T14:50:04__model=gpt-5.2__steps=100__fs=shared" \
  --corpus "hanoi=benchmark/data/hanoi/hanoi_generated_problem1__final-version_fixed__fs=shared" \
  --corpus "npuzzle=benchmark/data/npuzzle/npuzzle_prob0_6-10steps_generate__fs=shared"
```

```bash
python -m benchmark.object_detection_quality report --vendor vllm_think --example none
```

A rerun skips problems already stored. The frames are the same under every
corpus copy of a domain, so the gpt-5.2-classified corpora above are fine as
the source of frames and problem files.

## 4. What this means for the experiments

- Nothing has to change in the pipeline for the fixed setup: the classifier
  already gets the true objects, which is consistent with giving the initial
  state as ground truth.
- If the paper describes an object-detection step, it should say that the
  object list is taken from the problem, or the detector should be switched on
  and its (hanoi) misses accepted. With the list known from the initial state,
  the first option is the simpler and more honest description.
- The object-detection VLM call the cost estimates may assume per problem does
  not happen today.
