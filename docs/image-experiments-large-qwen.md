# Large image experiment, stage 1: Qwen3.8-27B thinking on, init+final

Started 2026-12-05. Setup: "Setup fixed on 2026-12-04" in
`docs/image-experiments-action-items.md`. This file is the step log and the
report of the run. Stage 1 is blocksworld, depot, gripper and hanoi; npuzzle is
stage 2 (prepared here, not classified).

- Corpora: `benchmark/data/<domain>/large2500__vlm=qwen3.8-27b__reason=on__fs=shared__setup=init_final`
- Experiment: `large-corpora__image__vlm=qwen3.8-27b__reason=on__fs=shared__setup=init_final`
- Run config: `benchmark/run_config_large_image_qwen.yaml`
- Manifests: `scripts/cluster_image/image_large_qwen_symbolic_cell_manifest.csv`
  (100 rows: domain, fold, training size), `image_large_qwen_symbolic_manifest.csv`
- Cluster folder: `bgu:projects/VIP-large-img` (new; nothing is read from or
  written to another session's folder)

## Part 1: preparation (2026-12-05, laptop)

### One-shot examples

Every frame of a corpus was hashed (SHA-256 of the PNG) and the example image
looked up among them; the example's GT state was also looked up among the
corpus's GT states (`benchmark/build_shared_example.corpus_states`).

| Domain | Corpus objects | Frames | Distinct images | Example | Example objects | Example image among corpus frames | Example state among corpus GT states |
|---|---|---|---|---|---|---|---|
| blocksworld | 5 blocks a..e | 31,425 | 865 | `src/domains/blocks/example` (unchanged) | 4 blocks a..d: d on b, a and c on the table | 0 frames | no |
| depot | 2 depots, 2 cranes, 2 piles, 3 packages, 1 truck | 42,579 | 342 (347 states) | `src/domains/depot/example` (unchanged) | same objects: truck at d2, p1 on p3 on pile1, p2 on pile2 | 0 frames | no |
| gripper | 6 balls, 2 rooms, 2 grippers | 41,428 | 1,856 | `src/domains/gripper/example_large_corpus` (new) | 5 balls: robot in rooma, balls 1, 2, 3 in rooma, 4, 5 in roomb, both grippers free | 0 frames | no |
| hanoi | 4 discs, 3 pegs | 39,920 | 81 | `src/domains/hanoi/example` (unchanged) | 3 discs, initial state | 0 frames | no |
| npuzzle | 8 tiles, 9 positions | 37,828 | 15,038 | `src/domains/n_puzzle/example` (unchanged) | same objects: tiles 8..1 row by row, blank at p_3_3 | 0 frames | no |

- Gripper: the small-corpora example (6 balls) is 58 frames of the large
  corpus. The corpus holds every state of 6 balls (2 x (2^6 + 12 x 2^5 +
  30 x 2^4) = 1,856), so no 6-ball image is outside it. The new example has 5
  balls; it is rendered by the same `VisualizerRenderer`, 800x600, and is an
  initial-style state (nothing carried), as the example it replaces. It lives
  in its own folder so the small corpora keep their example; on the cluster
  folder of this run `config.yaml` names it as gripper's `example_dir`.
- Blocksworld (865 images) and hanoi (81 images, every 4-disc state) are
  covered by examples of a smaller object set: 4 blocks and 3 discs. The
  example turn scores the corpus's whole predicate universe, so the predicates
  of the object the example lacks (block e, disc d4, ball6) are scored 0 in it.
- Depot's and npuzzle's examples use the corpus's own objects in a state the
  corpus's walk never reaches.
- Image sizes: example and corpus frames are the same size in every domain
  (480x480, 800x600, 800x600, 630x225, 187x187).

### Staged corpora

`python -m benchmark.stage_image_corpus --source <large corpus> --target benchmark/data/<domain>/large2500__vlm=qwen3.8-27b__reason=on__fs=shared__setup=init_final`
for the five domains. Frames, problem files and clean GT only: 2,500 problems
each, 0 inferred files (the 450 inferred problems of the old gpt-5.2 run in
blocksworld and hanoi stay in the source corpora and are not read).
`corpus_variant.json` is written by the classification run itself.

### New tooling (commit `6f0f7130b`)

- `benchmark/warm_classification_cache.py`: sends a corpus's distinct interior
  images to the VLM as one flat queue through the classification cache
  (`--workers` in flight, `--shard i/n` for several client processes). The
  per-problem driver (`infer_image_subset.py`) keeps only one problem's frames
  in flight per worker, and once most frames are cache hits it cannot keep the
  server's 32 sequences busy; after the warm pass it reads every frame from the
  cache. Usage row per run in `<corpus>/cache_warm_usage.jsonl`. Tests:
  `benchmark/test_warm_classification_cache.py`.
- `scripts/cluster_image/classify_cached.sbatch`: one array task is one shard:
  warm, then write that shard's problems' inferred files.
- `benchmark_runner.py --only-num-trajectories`, `make_image_manifests.py
  --split-sizes`, `scripts/cluster_image/symbolic_cell.sbatch`,
  `copy_frozen_test_states.sh`: one CPU task per (domain, fold, training size)
  instead of one per fold, so the five sizes of a fold run side by side.
- `benchmark/run_config_large_image_qwen.yaml`: `run_config_large_image.yaml`
  with `gt_setup: init_final`, sizes 10, 50, 100, 500, 2,000 and
  `pisam_milp.gt_anchoring: all_gt_states`. Rows:
  `PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add__m=4`, `PISAM`,
  `ROSAME_24`, `ROSAME_MILP_24`.

### Cluster

- `git archive 6f0f7130b` to `bgu:projects/VIP-large-img` (`PINNED_COMMIT`),
  `config.yaml` copied from `projects/VIP-small10` with gripper's `example_dir`
  changed. The commit holds the classification cache (PR #9) and
  `test_states_rule: min_distinct` (PR #10): checked before deploying.
- Disk: the cluster has no quota command for the account (`quota` prints
  nothing) and `du` of the whole home did not finish in 9 minutes. The five
  staged corpora are 2.6 GB in 193,180 frames, copied once.

## Plan and ETA (written 2026-12-05 19:10, before any GPU work)

GPU state: the account may run 7 GPUs at a time and the other session's
ROSAME-I reruns hold all 7, with more queued. My serving job (25149570,
`vip-vlm-large`, one 48 GB card, 12 h limit) is queued with priority 40:
behind that session's depot, gripper and ROSAME-I-MILP jobs (50 to 74), level
with its blocksworld jobs, ahead of its npuzzle jobs. All of those ask for the
same 48 GB cards. I do not touch them, so the server starts when the queue
gives it a card: possibly within hours, at the latest when that session's
48 GB work drains (its own estimate: evening of 2026-12-06).

| Step | Needs | Duration once it can start |
|---|---|---|
| Frames to the cluster (5 corpora, 2.6 GB) | nothing | running, about 1 h |
| Cache check: hanoi, 20 problems, two client jobs on two nodes, cold then warm, then kill and resubmit | the server | 1 h |
| Classification of the four corpora: 3,144 distinct images, 4 warm shards per domain, then the per-problem pass from the cache | the server | 2 to 3 h (2.1 GPU-hours at the measured rates) |
| Freeze folds, one CPU job per domain | classification of that domain | 1 to 3 h |
| Arms: 100 CPU tasks (4 domains x 5 folds x 5 sizes), one array per domain, all at once | freeze of that domain | 3 to 10 h (a cell is 4 arms of at most 1 h each plus evaluation on 500 test problems) |
| Pull, merge, dashboard, report | arms | 1 to 2 h |

Concurrency against the server: 16 warm tasks x 8 images = up to 128
requests against 32 server sequences at the start is too many (a queued
request can outlive the 600 s client timeout), so the warm tasks use 4 shards
per domain x 3 images in flight = 48 at the start, falling to gripper's 12 as
the smaller domains end; gripper then gets a second set of warm workers
(`VIP_WARM_WORKERS`) so the server stays full. Claim timeout 1,800 s.

ETA: 8 to 19 h after the server starts. If it starts tonight, results on
2026-12-06 afternoon; if only on the evening of 2026-12-06, results on
2026-12-07 around midday.

## Step log

### 2026-12-05 evening: copy, queue, connection

- 19:13: serving job 25149570 (`vip-vlm-large`) submitted from
  `projects/VIP-large-img`: `Qwen/Qwen3.8-27B-FP8` served as
  `qwen3.8-27b-think`, `--reasoning-parser qwen3`, port 8003, constraint
  `rtx_6000|rtx_pro_6000`, 12 h limit. Pending.
- 19:37: hanoi on the cluster. Five cache-check corpora built there from its
  first 20 problems (`benchmark/data/hanoi/cachecheck_{A..E}`; B, C and D
  share A's `classification_cache` through a symlink, E has its own): 20
  problems, 55 distinct interior images.
- About 20:00: the coordinator, with the user's approval, raised the nice
  value of the other session's pending 48 GB arrays; 25149570 became the
  account's highest-priority pending job (reason `QOSMaxGRESPerUser`: it waits
  for one of the account's 7 GPU slots).
- **Failure:** the laptop's VPN dropped at about 22:02 and came back at 23:20.
  The `tar` copy of gripper was cut off and npuzzle's never started
  (blocksworld 19:56 and depot 21:08 had finished). A retrying `rsync` resumed
  gripper by itself when the VPN returned (done 23:34).
- **Failure (mine):** the same retry loop then failed 40 times on npuzzle
  until 00:55, because `rsync` does not create the missing parent folder
  `benchmark/data/npuzzle` on the cluster. Restarted with the folder created
  first.
- 00:55 on 2026-12-06: blocksworld, depot, gripper and hanoi verified on the
  cluster against the laptop, files and bytes equal: 41,425 files /
  156,481,839 bytes, 52,579 / 790,806,835, 51,428 / 887,279,648, 49,920 /
  319,882,325.
- Disk use of the home directory (detached `du`): `projects` 66 GB (62 GB of
  it the old `VIP-vision-PDDL` checkout), `.conda` 65 GB, `.cache` 44 GB;
  this run's folder 0.8 GB before gripper and npuzzle. The quota limit is not
  readable from the account.
- 01:26 on 2026-12-06: npuzzle verified on the cluster (47,828 files,
  692,469,900 bytes, equal to the laptop).
- 01:30: my serving job's constraint widened to `rtx_6000|rtx_pro_6000|l40s`
  (the L40S nodes hold 48 GB cards too). The job waited on the account's
  7-GPU limit: freed slots went to the other session's npuzzle packs on 24 GB
  cards whenever no 48 GB card was free.
- 03:34: the serving job started on `ise-6000-09` (queued 8 h 21 min),
  answering at about 03:38.

## Part 2: cache check with the real VLM (2026-12-06 03:49 to 04:15)

Hanoi, the first 20 problems of the corpus (305 frames, 265 interior, 55
distinct interior images), `benchmark/infer_image_subset.py` with
`--classification-cache on --skip-gt-frames init_final`, 4 problems x 4 frames
in flight per process, through `classify_cached.sbatch`. Each run is two
copies of the 20 problems whose `classification_cache/` is one folder (a
symlink), so two processes write their own inferred files and share the
cache. Audit: `python -m benchmark.classification_cache_check --corpus ...`.

| Run | Process, node | VLM calls | Cache hits | Cache misses | Wall time |
|---|---|---|---|---|---|
| Cold, concurrent (requests started together at 03:49:05) | A, `ise-cpu128-09` | 37 | 228 | 37 | 14 min 19 s |
| | B, `ise-cpu128-08` | 18 | 247 | 18 | 14 min 01 s |
| Warm, concurrent | C, `ise-cpu-intl-04` | 0 | 265 | 0 | 1 min 42 s |
| | D, `ise-cpu128-01` | 0 | 265 | 0 | 1 min 27 s |
| Kill and resubmit (own cache), warm pass with 16 in flight | E1, `ise-cpu-intl-04`, cancelled after 2 min | 10 stored, 16 in flight | | | |
| | E2, `ise-cpu128-01`, claim timeout 120 s | 45 | 10 + 265 | 45 | 7 min 40 s |

What was checked:

- **One VLM call per distinct image.** Cold: 37 + 18 = 55 calls for 55
  distinct images, 55 cache entries, and the server log shows 55 completed
  chat requests for the run. In both processes hits + misses = 265, the
  interior frames. A process that asked for an image the other was computing
  waited for it (log lines "waiting 30 s for ..., claimed by pid ... on
  ise-cpu128-08") and then read the entry.
- **Identical trajectories.** The `.trajectory` files of A, B, C and D are
  byte-equal for all 20 problems. The `.masking_info` files of A and B held
  the same masked predicates per state in a different order (see the fix
  below); after the fix C and D are byte-equal.
- **Hits and misses in the usage log.** Every row of
  `inference_usage.jsonl` carries `classification_cache_hits`,
  `classification_cache_misses` and `calls` (requests sent); a warm row reads
  `calls: 0`.
- **No stale claim files** after any completed run (the job prints the
  count; the audit lists the files).
- **Killed client.** E1 was cancelled with `scancel` while 16 requests were in
  flight: 10 entries stored, 16 `.claim` files left. E2, on another node,
  waited for each abandoned claim until it was 120 s old, took over all 16
  ("took over the claim on ... left by pid 1105585 on ise-cpu-intl-04"),
  classified the 45 missing images and read the 10 stored ones. End state: 55
  entries, 0 claim files. A waiter on another host cannot see that the
  holder's process is dead, so the takeover delay after a kill is the claim
  timeout (1,800 s in the bulk run, 120 s here).
- The flock-based lock and the hard-link claim worked across nodes on the
  cluster's shared file system; no "stored by another requester" line
  appeared, i.e. no image was computed twice.

Found and fixed:

- **Failure:** the first cold attempt (jobs 25160719, 25160720) failed after
  9 minutes without sending a request: `classify_cached.sbatch` took the
  problem list from the listing command's stdout, where an import prints a
  stray line `done`. The job now keeps only names that are pool folders
  (commit `5aaed88cb`).
- `.masking_info` lines were written in set-iteration order, which differs
  from process to process; two processes wrote the same content in different
  orders. `src/utils/masking.save_masking_info` now writes each state's
  predicates sorted (test in `src/utils/test_masking.py`, commit `fa7987044`;
  copied into the cluster folder before runs C, D and E).
- Not a cache defect, but visible here: E's trajectories differ from A's in
  all 20 problems. E has its own cache, so its 55 images were classified
  again, and the model's answers at temperature 0 are not reproducible from
  run to run (as `docs/qwen-throughput.md` found). Within one cache every
  trajectory that contains an image gets the same answer.

## Part 3: classification of the four corpora

### First pass (2026-12-06 04:15 to 07:58)

`classify_cached.sbatch`, one array per domain against server 25149570, every
task a warm pass over its share of the distinct interior images followed by
the per-problem pass for its share of the problems; claim timeout 1,800 s.

| Domain | Job | Shards x images in flight | Distinct interior images | VLM calls | Per-problem pass: hits / calls | Cache entries | Claim files left | Wall time (first start to last end) |
|---|---|---|---|---|---|---|---|---|
| gripper | 25161210 | 4 x 6 | 1,856 | 1,856 | all hits / 0 (intact rows) | 1,856 | 0 | 2 h 10 min |
| depot | 25161212 | 2 x 3 | 342 | 342 | 37,579 / 0 | 342 | 0 | 2 h 05 min |
| hanoi | 25161213 | 1 x 3 | 81 | 81 | 34,920 / 0 | 81 | 0 | 1 h 27 min |
| blocksworld | 25161211 | 2 x 4 | 865 | 2,577 (defect, below) | 24,713 / 1,712 | 2,577 in 4 fingerprints | 0 | 3 h 43 min |

The server log counts 4,966 completed chat requests since it started:
110 (cache check) + 1,856 + 342 + 81 + 2,577. No task failed, no image failed
in a warm pass, no unparsed reply, no claim taken over.

The four domains shared one card with 41 requests in flight against 32 server
sequences, so the wall times are not throughput figures; the 2,279 calls of
gripper, depot and hanoi took 2 h 10 min beside blocksworld's.

### Failures of the first pass

- **Blocksworld was classified under four prompts.** The blocks system prompt
  lists the block colours; the list came from a Python set, whose order
  differs from process to process. Each of the four client processes (two
  warm, two per-problem) therefore had its own cache fingerprint: the warm
  passes' 865 answers were never read, the two per-problem passes classified
  856 images each on their own (1,712 calls), and an image could get different
  answers in problems of different shards. That breaks "each distinct image
  is classified once". Fix: the prompt lists the blocks sorted
  (`llm_blocks_fluent_classifier.py`, test `test_blocks_prompt_order.py`,
  commit `0d81bf0c3`). The first classification is kept untouched on the
  cluster as `benchmark/data/blocksworld/superseded_unsorted_prompt__large2500...`
  and is not used; a clean copy of the corpus (41,425 files, 156,481,839
  bytes, equal to the laptop) is classified again. Every earlier blocksworld
  run had the same per-process prompt order; with one process per corpus it
  had no effect on a cache, only on which colour order that run's prompt had.
  The other three domains have one fingerprint each.
- **Gripper's usage log lost rows.** Four processes appended to one
  `inference_usage.jsonl` over the shared file system: 2,483 rows are intact,
  6 lines are garbled, 17 rows are lost. All 2,500 problems hold their
  inferred files and the cache holds 1,856 entries, so only the per-problem
  log rows are missing. `append_usage` now takes the log's advisory lock
  (test in `test_infer_image_subset.py`, same commit).
- The laptop's VPN was down again until 08:29 (start not recorded; the
  arrays ended at 07:58 and the waiter reported it only at 08:30). No effect
  on the cluster.

### Rates on interior frames (depot, gripper, hanoi)

`python -m benchmark.image_interior_rates --domain <d> --data-dir <corpus>`
(jobs 25163175, 25163177, 25163179). Nothing is masked in any domain.

| Domain | Interior frames | Atoms | Flip | Small corpus flip | Worst predicate (flip; false positives / false negatives) | Small corpus worst |
|---|---|---|---|---|---|---|
| depot | 37,579 | 1,954,108 | 3.30% | 2.78% | `clear` 15.46% (14,906 / 43,193) | `clear` 8.48% (64 / 3) |
| gripper | 36,428 | 1,019,984 | 0.024% | 0.00% | `free` 0.077% (28 / 28) | none |
| hanoi | 34,920 | 2,199,960 | 0.91% | 0.82% | `smaller-disc` 1.79% (4,998 / 4,998) | `clear-disc` 2.36% (4 / 3) |

- Depot: `clear` is nearly twice the small-corpus rate and the errors changed
  side: 43,193 of 127,554 true `clear` facts are read false (34%), where the
  small corpus had almost only false positives. Other predicates: `in-truck`
  2.30% (0 / 2,597), `on` 0.95% (3,106 / 92), `at` 0.23% (514 / 0); the six
  remaining predicates have no flip.
- Gripper: `carry` 0.038% (84 / 84), `at` 0.005% (0 / 22), `at-robby` none.
  46,427 of 46,511 true `carry` facts are read correctly.
- Hanoi: `smaller-peg` 1.03% (0 / 4,296), `on-disc` 0.59%, `clear-disc`
  0.52%, `on-peg` 0.40%, `clear-peg` none. The two static predicates carry
  14,292 of the 20,000 flipped atoms.
- With one answer per image an error repeats in every frame that shows the
  image: hanoi's 20,000 flipped atoms come from 81 answers.

### Second pass and stage 2 (started 2026-12-06 08:40)

- Blocksworld again, job 25163208 (2 shards x 5 in flight).
- Npuzzle (stage 2, approved by the user through the coordinator once stage 1
  checked out), job 25163173 (4 shards x 8 in flight), same server.
- Successor server 25163174 (`vip-vlm-large2`, 48 h limit), queued with
  `--dependency=afterany:25149570`, so the run never holds two GPUs.
- Freeze jobs from pinned commit `0d81bf0c3`: depot 25163176, gripper
  25163178, hanoi 25163180.

### Blocksworld, second pass (2026-12-06 08:43 to 11:24)

Job 25163208, 2 shards x 5 images in flight, beside npuzzle's 32 on the same
card. 865 calls for 865 distinct images, one fingerprint
(`776bf6197d72...`), 0 failed images, 0 claim files; the per-problem pass read
all 26,425 interior frames from the cache (0 calls, 2,500 usage rows).

| Domain | Interior frames | Atoms | Mask | Flip | Small corpus flip | Worst predicate (flip; false positives / false negatives) | Small corpus worst |
|---|---|---|---|---|---|---|---|
| blocksworld | 26,425 | 1,083,425 | 0.014% (157 atoms, all `on`) | 0.48% | 0.13% | `on` 0.78% (23 / 5,143) | `on` 0.22% (0 / 2) |

`on` is the only predicate with errors: 5,143 of 58,554 true `on` facts are
read false (8.8%). `clear`, `ontable`, `holding` and `handempty` have none.
The rate is 3.7 times the small corpus's (4 blocks there, 5 here), on the
same predicate and the same side.

Also, at the coordinator's request:

- Npuzzle's cache checked while running (09:50): one fingerprint folder
  (`d3d81ea9e462...`), 469 entries and 32 claims in flight, and the server's
  completed requests since the first pass (823) equal 469 npuzzle + 354
  blocksworld entries.
- The unordered list came from `LLMObjectDetector.detect`, which built
  `type_to_objects` from a set. It now iterates the detected objects sorted
  (commit `a9a2f2ff0`), and `test_fingerprint_hash_seed.py` builds every
  domain's detector and classifier under two `PYTHONHASHSEED` values and
  compares fingerprints and prompts (it fails on the code before the two
  fixes). The fingerprints of the five large corpora are the same before and
  after that change, under hash seeds 1, 7 and 123, and equal the cluster's
  cache folders. The cluster folder stays on `0d81bf0c3`.

## Part 4: folds and arms

### Folds

`freeze_folds.sbatch benchmark/run_config_large_image_qwen.yaml <domain>`
(`--test-states`), pinned commit `0d81bf0c3`. `run_params.json` of each
frozen experiment records `gt_setup: init_final`, `test_states_rule:
min_distinct`, `cv_scheme: kfold`, 5 folds; 25 cells per domain. Every one of
the 500 test problems of every fold has test states.

| Domain | Freeze job | Duration | Test states per fold |
|---|---|---|---|
| gripper | 25163178 | 56 min | 4,117 to 4,218 |
| hanoi | 25163180 | 1 h 16 min | 3,357 to 3,472 |
| depot | 25163176 | 1 h 25 min | 3,192 to 3,342 |
| blocksworld | 25164913 | (running since 11:27) | |

### Arms

`symbolic_cell.sbatch` over `image_large_qwen_symbolic_cell_manifest.csv`,
one task per (fold, training size), 6 CPUs, 24 GB (48 GB for size 2,000);
each fold's test states copied into the live experiment once beforehand
(`copy_frozen_test_states.sh`).

| Domain | Rows | Jobs (sizes 10 to 500 / size 2,000) | Submitted |
|---|---|---|---|
| gripper | 50-74 | 25163535 / 25163536 | 09:37 |
| depot | 25-49 | 25164914 / 25164916 | 11:29 |
| hanoi | 75-99 | 25164918 / 25164919 | 11:29 |
| blocksworld | 0-24 | (after its freeze) | |

**Failure (mine):** depot's and hanoi's freezes ended at 10:03 and 09:54, but
the laptop loop that was to submit their arm arrays never fired (a shell
word-splitting mistake made it watch the whole queue instead of the freeze
job). Found at 11:27 and submitted by hand: about 1.5 h lost for those two
domains. The loop was stopped before it could submit anything.

Blocksworld's freeze (25164913) took 1 h 13 min, test states per fold 3,050
to 3,153; its arm arrays 25166528 / 25166529 were submitted at 12:41.

Memory (IT's request, relayed 12:30): measured peaks are 1.0 to 1.6 GB per
arm task (cgroup peak, size 2,000 included), 1.7 to 2.1 GB per freeze job and
0.8 to 2.3 GB per classify task. Pending arm tasks were lowered in place to
8 GB (sizes 10 to 500) and 12 GB (size 2,000); `symbolic_cell.sbatch` now
asks for 8 GB and `classify_cached.sbatch` for 4 GB. The serving job's host
memory peaks at 36.7 GB while the model loads (about 10 GB afterwards), so
its 48 GB request was not lowered.

## Stage 2: npuzzle classification (started 2026-12-06 08:38)

- Example: `src/domains/n_puzzle/example`, 0 of the corpus's 37,828 frames,
  state not among its 15,038 GT states (Part 1).
- Clients: `classify_cached.sbatch`, 4 shards x 8 images in flight = 32,
  cache on, endpoint frames skipped. 14,198 distinct interior images.
- Server 25149570 reached its 12 h limit at 15:34 with 3,363 images cached
  (about 480 per hour while it shared the card with blocksworld until 11:24).
  Successor 25163174 (`vip-vlm-large2`, 48 h limit, until 2026-12-08 15:50)
  started at 15:51 on `ise-6000p-02`; the GPU slot was empty for 17 minutes.
- The first client array (25163173) kept waiting on the dead server; I
  cancelled it (my own job) and resubmitted the same four shards against the
  new server as 25172136 at 15:53. Stored images are read from the cache; the
  32 claims the cancelled clients left are taken over by the new ones.
