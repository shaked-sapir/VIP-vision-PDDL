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

### Arms: outcome

All 100 tasks ended COMPLETED with exit code 0; every domain has 25 cells
with the four rows (400 rows), and every row has its four predictive metrics
(no `pred_undefined_reason`). Rows: `PISAM`,
`PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add__m=4`, `ROSAME_24`,
`ROSAME_MILP_24`. Pulled to `benchmark/running_results/<domain>/<experiment>/`
on 2026-12-08; all rows come from the one run, so there was nothing to merge
from other roots.

| Domain | Task wall time: shortest to longest | First start | Last end | Highest memory peak of a task |
|---|---|---|---|---|
| gripper | 32 min to 2 h 21 min | 12-06 09:36 | 12-06 11:57 | 1.6 GB |
| depot | 1 h 04 min to 3 h 35 min | 12-06 11:30 | 12-06 16:18 | 2.4 GB |
| hanoi | 1 h 08 min to 5 h 53 min | 12-06 12:06 | 12-06 20:09 | 3.5 GB |
| blocksworld | 33 min to 2 h 41 min | 12-06 14:16 (submitted 12:41, queued) | 12-06 16:57 | 1.8 GB |

## Part 5: results (stage 1)

Mean over the 5 folds of each (domain, training size). "Solved" and "False
plans" are shares of the fold's 500 test problems (planning timeout 60 s);
precision and recall are `precision_overall` / `recall_overall` of the learned
model against the reference domain; the four predictive metrics are scored on
the fold's `min_distinct` test states; learning time is the arm's own
(budget 3,600 s). NPI-SAM is `PISAM_MILP_LOOP` with init and final fixed,
schema `pre_and_add`, subsets of 4, one solve capped at 60 s. One seed.

#### blocksworld

25 of 25 cells.

| Size | Arm | Folds | Solved | False plans | Precision | Recall | App. precision | App. recall | Eff. precision | Eff. recall | Pred. undefined | Learning time (s): mean / max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | PI-SAM | 5 | 28% | 72% | 0.94 | 0.97 | 0.78 | 1.00 | 1.00 | 1.00 | 0 | 0 / 0 |
| 10 | NPI-SAM | 5 | 100% | 0% | 0.94 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 34 / 36 |
| 10 | ROSAME | 5 | 100% | 0% | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 6 / 7 |
| 10 | ROSAME+MILP | 5 | 100% | 0% | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 44 / 47 |
| 50 | PI-SAM | 5 | 28% | 72% | 0.94 | 0.97 | 0.78 | 1.00 | 1.00 | 1.00 | 0 | 1 / 1 |
| 50 | NPI-SAM | 5 | 100% | 0% | 0.94 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 85 / 88 |
| 50 | ROSAME | 5 | 100% | 0% | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 16 / 17 |
| 50 | ROSAME+MILP | 5 | 100% | 0% | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 69 / 71 |
| 100 | PI-SAM | 5 | 28% | 72% | 0.94 | 0.97 | 0.78 | 1.00 | 1.00 | 1.00 | 0 | 2 / 2 |
| 100 | NPI-SAM | 5 | 100% | 0% | 0.94 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 119 / 120 |
| 100 | ROSAME | 5 | 100% | 0% | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 32 / 33 |
| 100 | ROSAME+MILP | 5 | 100% | 0% | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 101 / 102 |
| 500 | PI-SAM | 5 | 28% | 72% | 0.94 | 0.97 | 0.78 | 1.00 | 1.00 | 1.00 | 0 | 10 / 10 |
| 500 | NPI-SAM | 5 | 100% | 0% | 0.94 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 317 / 324 |
| 500 | ROSAME | 5 | 100% | 0% | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 161 / 163 |
| 500 | ROSAME+MILP | 5 | 100% | 0% | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 351 / 355 |
| 2000 | PI-SAM | 5 | 28% | 72% | 0.94 | 0.97 | 0.78 | 1.00 | 1.00 | 1.00 | 0 | 43 / 54 |
| 2000 | NPI-SAM | 5 | 100% | 0% | 0.94 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 1215 / 1545 |
| 2000 | ROSAME | 5 | 100% | 0% | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 778 / 1332 |
| 2000 | ROSAME+MILP | 5 | 100% | 0% | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 1572 / 2701 |

#### depot

25 of 25 cells.

| Size | Arm | Folds | Solved | False plans | Precision | Recall | App. precision | App. recall | Eff. precision | Eff. recall | Pred. undefined | Learning time (s): mean / max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | PI-SAM | 5 | 56% | 44% | 0.84 | 0.95 | 0.91 | 0.93 | 0.95 | 1.00 | 0 | 1 / 1 |
| 10 | NPI-SAM | 5 | 99% | 0% | 0.85 | 0.95 | 1.00 | 0.93 | 0.96 | 1.00 | 0 | 99 / 130 |
| 10 | ROSAME | 5 | 46% | 0% | 0.90 | 0.97 | 1.00 | 1.00 | 0.94 | 1.00 | 0 | 10 / 11 |
| 10 | ROSAME+MILP | 5 | 44% | 0% | 0.90 | 0.96 | 1.00 | 1.00 | 0.95 | 1.00 | 0 | 127 / 162 |
| 50 | PI-SAM | 5 | 44% | 56% | 0.84 | 0.95 | 0.84 | 0.93 | 0.95 | 1.00 | 0 | 3 / 4 |
| 50 | NPI-SAM | 5 | 77% | 0% | 0.86 | 0.96 | 1.00 | 0.92 | 0.97 | 1.00 | 0 | 274 / 457 |
| 50 | ROSAME | 5 | 46% | 0% | 0.90 | 0.97 | 1.00 | 1.00 | 0.94 | 1.00 | 0 | 27 / 30 |
| 50 | ROSAME+MILP | 5 | 41% | 0% | 0.90 | 0.96 | 1.00 | 1.00 | 0.94 | 1.00 | 0 | 147 / 174 |
| 100 | PI-SAM | 5 | 40% | 60% | 0.84 | 0.94 | 0.80 | 0.93 | 0.95 | 1.00 | 0 | 6 / 6 |
| 100 | NPI-SAM | 5 | 88% | 0% | 0.88 | 0.95 | 1.00 | 0.93 | 1.00 | 1.00 | 0 | 318 / 341 |
| 100 | ROSAME | 5 | 46% | 0% | 0.90 | 0.97 | 1.00 | 1.00 | 0.94 | 1.00 | 0 | 53 / 56 |
| 100 | ROSAME+MILP | 5 | 43% | 0% | 0.90 | 0.97 | 1.00 | 1.00 | 0.94 | 1.00 | 0 | 188 / 201 |
| 500 | PI-SAM | 5 | 39% | 61% | 0.84 | 0.94 | 0.78 | 0.93 | 0.95 | 1.00 | 0 | 30 / 31 |
| 500 | NPI-SAM | 5 | 95% | 0% | 0.87 | 0.96 | 1.00 | 0.93 | 0.97 | 1.00 | 0 | 1513 / 2400 |
| 500 | ROSAME | 5 | 46% | 0% | 0.90 | 0.97 | 1.00 | 1.00 | 0.94 | 1.00 | 0 | 311 / 384 |
| 500 | ROSAME+MILP | 5 | 41% | 0% | 0.90 | 0.96 | 1.00 | 1.00 | 0.94 | 1.00 | 0 | 727 / 911 |
| 2000 | PI-SAM | 5 | 39% | 61% | 0.84 | 0.94 | 0.78 | 0.93 | 0.95 | 1.00 | 0 | 121 / 146 |
| 2000 | NPI-SAM | 5 | 85% | 0% | 0.87 | 0.96 | 1.00 | 0.93 | 0.98 | 1.00 | 0 | 3541 / 3612 |
| 2000 | ROSAME | 5 | 46% | 0% | 0.90 | 0.97 | 1.00 | 1.00 | 0.94 | 1.00 | 0 | 1197 / 1489 |
| 2000 | ROSAME+MILP | 5 | 46% | 0% | 0.90 | 0.97 | 1.00 | 1.00 | 0.94 | 1.00 | 0 | 2702 / 3294 |

#### gripper

25 of 25 cells.

| Size | Arm | Folds | Solved | False plans | Precision | Recall | App. precision | App. recall | Eff. precision | Eff. recall | Pred. undefined | Learning time (s): mean / max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | PI-SAM | 5 | 68% | 32% | 0.92 | 0.97 | 0.91 | 0.83 | 1.00 | 1.00 | 0 | 0 / 0 |
| 10 | NPI-SAM | 5 | 100% | 0% | 0.92 | 1.00 | 1.00 | 0.83 | 1.00 | 1.00 | 0 | 17 / 52 |
| 10 | ROSAME | 5 | 100% | 0% | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 7 / 9 |
| 10 | ROSAME+MILP | 5 | 100% | 0% | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 53 / 64 |
| 50 | PI-SAM | 5 | 25% | 75% | 0.92 | 0.93 | 0.72 | 0.83 | 1.00 | 1.00 | 0 | 1 / 1 |
| 50 | NPI-SAM | 5 | 100% | 0% | 0.92 | 1.00 | 1.00 | 0.83 | 1.00 | 1.00 | 0 | 77 / 120 |
| 50 | ROSAME | 5 | 100% | 0% | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 22 / 24 |
| 50 | ROSAME+MILP | 5 | 100% | 0% | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 84 / 98 |
| 100 | PI-SAM | 5 | 26% | 74% | 0.92 | 0.92 | 0.69 | 0.83 | 1.00 | 1.00 | 0 | 2 / 3 |
| 100 | NPI-SAM | 5 | 100% | 0% | 0.92 | 1.00 | 1.00 | 0.83 | 1.00 | 1.00 | 0 | 121 / 168 |
| 100 | ROSAME | 5 | 100% | 0% | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 48 / 54 |
| 100 | ROSAME+MILP | 5 | 100% | 0% | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 154 / 225 |
| 500 | PI-SAM | 5 | 10% | 90% | 0.92 | 0.88 | 0.52 | 0.83 | 1.00 | 1.00 | 0 | 12 / 13 |
| 500 | NPI-SAM | 5 | 100% | 0% | 0.92 | 1.00 | 1.00 | 0.83 | 1.00 | 1.00 | 0 | 419 / 497 |
| 500 | ROSAME | 5 | 100% | 0% | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 229 / 244 |
| 500 | ROSAME+MILP | 5 | 100% | 0% | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 527 / 656 |
| 2000 | PI-SAM | 5 | 10% | 90% | 0.92 | 0.88 | 0.52 | 0.83 | 1.00 | 1.00 | 0 | 56 / 59 |
| 2000 | NPI-SAM | 5 | 100% | 0% | 0.92 | 1.00 | 1.00 | 0.83 | 1.00 | 1.00 | 0 | 1668 / 1771 |
| 2000 | ROSAME | 5 | 100% | 0% | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 1062 / 1165 |
| 2000 | ROSAME+MILP | 5 | 100% | 0% | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 2248 / 2555 |

#### hanoi

25 of 25 cells.

| Size | Arm | Folds | Solved | False plans | Precision | Recall | App. precision | App. recall | Eff. precision | Eff. recall | Pred. undefined | Learning time (s): mean / max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | PI-SAM | 5 | 8% | 34% | 0.58 | 0.87 | 0.38 | 1.00 | 0.78 | 1.00 | 0 | 1 / 1 |
| 10 | NPI-SAM | 5 | 100% | 0% | 0.73 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 100 / 131 |
| 10 | ROSAME | 5 | 74% | 26% | 0.83 | 0.99 | 0.93 | 1.00 | 1.00 | 1.00 | 0 | 10 / 12 |
| 10 | ROSAME+MILP | 5 | 83% | 17% | 0.84 | 0.99 | 0.93 | 1.00 | 1.00 | 1.00 | 0 | 135 / 163 |
| 50 | PI-SAM | 5 | 2% | 67% | 0.50 | 0.79 | 0.18 | 1.00 | 0.69 | 1.00 | 0 | 3 / 4 |
| 50 | NPI-SAM | 5 | 100% | 0% | 0.73 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 260 / 327 |
| 50 | ROSAME | 5 | 100% | 0% | 0.84 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 27 / 32 |
| 50 | ROSAME+MILP | 5 | 100% | 0% | 0.84 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 148 / 159 |
| 100 | PI-SAM | 5 | 2% | 69% | 0.49 | 0.78 | 0.13 | 1.00 | 0.69 | 1.00 | 0 | 6 / 8 |
| 100 | NPI-SAM | 5 | 100% | 0% | 0.73 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 396 / 520 |
| 100 | ROSAME | 5 | 100% | 0% | 0.84 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 54 / 73 |
| 100 | ROSAME+MILP | 5 | 100% | 0% | 0.84 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 203 / 259 |
| 500 | PI-SAM | 5 | 2% | 69% | 0.49 | 0.78 | 0.13 | 1.00 | 0.69 | 1.00 | 0 | 31 / 34 |
| 500 | NPI-SAM | 5 | 100% | 0% | 0.73 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 1145 / 1235 |
| 500 | ROSAME | 5 | 100% | 0% | 0.84 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 255 / 298 |
| 500 | ROSAME+MILP | 5 | 100% | 0% | 0.84 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 638 / 737 |
| 2000 | PI-SAM | 5 | 2% | 69% | 0.49 | 0.78 | 0.13 | 1.00 | 0.69 | 1.00 | 0 | 114 / 123 |
| 2000 | NPI-SAM | 5 | 100% | 0% | 0.73 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 3617 / 3620 |
| 2000 | ROSAME | 5 | 100% | 0% | 0.84 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 1010 / 1279 |
| 2000 | ROSAME+MILP | 5 | 100% | 0% | 0.84 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 2213 / 2746 |


What the tables show:

- **PI-SAM** takes the VLM's trajectory at face value and its models produce
  false plans in every domain: 72% of blocksworld's test problems at every
  size, 32% to 90% in gripper, 44% to 61% in depot, 34% to 69% in hanoi
  (where only 2% to 8% are solved). More trajectories do not help it: its
  solved share falls or stays flat with the training size.
- **NPI-SAM** has no false plan in any cell and solves 100% in blocksworld,
  gripper and hanoi at every size. Depot is its weak domain: 99% at size 10,
  then 77%, 88%, 95%, 85%; every unsolved problem is reported unsolvable
  under its model (no false plan, no planner timeout). At size 2,000 it uses its whole 3,600 s
  budget in depot and hanoi (mean 3,541 s and 3,617 s).
- **ROSAME** and **ROSAME+MILP** solve 100% in blocksworld and gripper at
  every size and in hanoi from size 50 (74% and 83% at size 10, the rest
  false plans). In depot both stay at 41% to 46% at every size, with no
  false plan; as on the small corpora, depot is where ROSAME fails, and the
  MILP does not change it here.
- Depot is the domain with the highest flip rate (3.3%, `clear` 15.5%).
- In depot the unsolved problems of ROSAME and ROSAME+MILP are also all
  reported unsolvable (54% to 59%). In hanoi PI-SAM's unsolved problems are
  false plans (34% to 69%) and planner timeouts (21% to 31%).
- Syntactic precision is below 1 in cells that solve 100% (NPI-SAM 0.92 to
  0.94 in blocksworld and gripper and 0.73 in hanoi; ROSAME 0.84 in hanoi).
  Gripper's NPI-SAM and PI-SAM models have applicability recall 0.83: they
  refuse some applicable actions on the test states. Why was not looked into.

### Dashboard

`FAMILIES["large"]` in `benchmark/image_dashboard.py` now names the family
`large-corpora__image`, so the large image section lists this experiment
(variant "qwen3.8-27b · reasoning on · init+final GT") and no longer the
`large-corpora__image-mini__N=100` pilot.
`python -m benchmark.image_dashboard --image-only --embed --regen-plots --refresh-stats`.

## Stage 2: npuzzle, classification audit (2026-12-08)

| Domain | Jobs | Distinct interior images | VLM calls | Per-problem pass: hits / calls | Fingerprints | Cache entries | Claim files left | Client wall time |
|---|---|---|---|---|---|---|---|---|
| npuzzle | 25163173 (cancelled at the server switch), 25172136 | 14,198 | 14,198 (3,363 + 10,835) | 32,828 / 0 | 1 | 14,198 | 0 | 6 h 56 min on server 1 (shared until 11:24), 13 h 10 min on server 2 |

- The second array's warm passes read 3,363 stored images and classified
  10,835; the new server's log counts 10,835 completed requests. 0 failed
  images, 2,500 usage rows, none damaged.
- 32 claims left by the cancelled clients were taken over (8 per shard,
  after the 1,800 s timeout); no image was computed twice.
- Rate on the second server (`ise-6000p-02`, a 96 GB RTX PRO 6000) alone:
  10,835 images in 13 h 10 min = 823 images per hour, 2.5 times the 323 per
  hour `docs/qwen-throughput.md` measured on a 48 GB RTX 6000 Ada with a
  73-frame batch. Npuzzle took about 20 GPU-hours, not 44.

Rates on interior frames (`image_interior_rates`, job 25202395):

| Domain | Interior frames | Atoms | Mask | Flip | Small corpus flip | Worst predicate (flip; false positives / false negatives) | Small corpus worst |
|---|---|---|---|---|---|---|---|
| npuzzle | 32,828 | 5,318,136 | 0.006% (315 atoms) | 0.005% (282 atoms) | 0.15% | `neighbor` 0.007% (22 / 155) | `neighbor` 0.29% (13 / 2) |

`at` 0.004% (6 / 97), `empty` 0.0007% (2 / 0). The flip rate is 28 times
lower than on the small corpus.

Folds and arms: npuzzle was added to `benchmark/run_config_large_image_qwen.yaml`
and the manifests (rows 100 to 124; the first 100 rows are unchanged); see
"Stage 2: npuzzle arms and results" below.

## Stage 2: npuzzle arms and results (2026-12-08)

Freeze 25202398: 1 h 22 min, `init_final`, `min_distinct`, 25 cells, test
states per fold 3,813 to 4,077 (500 of 500 test problems with states). Arm
arrays 25203346 / 25203347 submitted 02:13, first task started 03:36, last
ended 07:01; 25 of 25 tasks COMPLETED, task wall time 1 h 10 min to 3 h 24
min, highest memory peak 5.0 GB (request 8 GB, 12 GB at size 2,000). 100
rows, every row with its predictive metrics. The code on the cluster is
commit `0d81bf0c3` plus the config and manifests of commit `ed19d583a`, which
adds npuzzle; no code file changed between the two.

#### npuzzle

25 of 25 cells.

| Size | Arm | Folds | Solved | False plans | Precision | Recall | App. precision | App. recall | Eff. precision | Eff. recall | Pred. undefined | Learning time (s): mean / max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | PI-SAM | 5 | 100% | 0% | 0.78 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 1 / 1 |
| 10 | NPI-SAM | 5 | 100% | 0% | 0.78 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 73 / 175 |
| 10 | ROSAME | 5 | 100% | 0% | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 8 / 8 |
| 10 | ROSAME+MILP | 5 | 100% | 0% | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 213 / 231 |
| 50 | PI-SAM | 5 | 82% | 18% | 0.77 | 0.97 | 0.82 | 1.00 | 1.00 | 1.00 | 0 | 5 / 6 |
| 50 | NPI-SAM | 5 | 100% | 0% | 0.78 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 388 / 410 |
| 50 | ROSAME | 5 | 100% | 0% | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 23 / 25 |
| 50 | ROSAME+MILP | 5 | 100% | 0% | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 235 / 248 |
| 100 | PI-SAM | 5 | 82% | 18% | 0.77 | 0.97 | 0.82 | 1.00 | 1.00 | 1.00 | 0 | 10 / 10 |
| 100 | NPI-SAM | 5 | 100% | 0% | 0.78 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 534 / 550 |
| 100 | ROSAME | 5 | 100% | 0% | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 47 / 48 |
| 100 | ROSAME+MILP | 5 | 100% | 0% | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 280 / 291 |
| 500 | PI-SAM | 5 | 34% | 66% | 0.69 | 0.83 | 0.31 | 1.00 | 1.00 | 1.00 | 0 | 51 / 54 |
| 500 | NPI-SAM | 5 | 100% | 0% | 0.78 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 1375 / 1498 |
| 500 | ROSAME | 5 | 100% | 0% | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 242 / 249 |
| 500 | ROSAME+MILP | 5 | 100% | 0% | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 701 / 808 |
| 2000 | PI-SAM | 5 | 1% | 99% | 0.62 | 0.71 | 0.04 | 1.00 | 1.00 | 1.00 | 0 | 206 / 212 |
| 2000 | NPI-SAM | 5 | 100% | 0% | 0.78 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 3610 / 3617 |
| 2000 | ROSAME | 5 | 100% | 0% | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 1026 / 1095 |
| 2000 | ROSAME+MILP | 5 | 100% | 0% | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 2277 / 2439 |

- With a flip rate of 0.005%, PI-SAM still degrades as trajectories are
  added: 100% solved at size 10, 82% at 50 and 100, 34% at 500, 1% at 2,000,
  the rest false plans; its applicability precision falls to 0.04. A handful
  of wrong atoms in 2,000 trajectories is enough.
- NPI-SAM, ROSAME and ROSAME+MILP solve 100% at every size with no false
  plan and every predictive metric at 1.00. NPI-SAM uses its whole budget at
  size 2,000 (3,610 s).

The dashboard was rebuilt with npuzzle (five domains in the large image
variant).

## Classification summary

| Domain | Distinct interior images = VLM calls used | Cache hits in the per-problem pass | Interior frames | Mask | Flip | Small corpus flip | Worst predicate |
|---|---|---|---|---|---|---|---|
| blocksworld | 865 (plus 2,577 discarded calls of the first pass) | 26,425 | 26,425 | 0.014% | 0.48% | 0.13% | `on` 0.78% |
| depot | 342 | 37,579 | 37,579 | 0 | 3.30% | 2.78% | `clear` 15.46% |
| gripper | 1,856 | 36,428 (2,483 intact log rows of 2,500) | 36,428 | 0 | 0.024% | 0.00% | `free` 0.077% |
| hanoi | 81 | 34,920 | 34,920 | 0 | 0.91% | 0.82% | `smaller-disc` 1.79% |
| npuzzle | 14,198 | 32,828 | 32,828 | 0.006% | 0.005% | 0.15% | `neighbor` 0.007% |

GPU time: server 1 ran 12 h (cache check, the four corpora, blocksworld
again, 3,363 npuzzle images); server 2 ran 16 h 56 min, of which 13 h 10 min
classified npuzzle and 3 h 45 min were idle.

## Failures (all, in order)

1. VPN drop 2026-12-05 22:02 to 23:20: gripper's copy cut off, resumed by a
   retry loop.
2. My retry loop failed 40 times on npuzzle (missing remote parent folder);
   restarted.
3. Cache check, first attempt: both client jobs failed after 9 minutes on a
   stray `done` line in the problem list (`classify_cached.sbatch`); fixed.
4. `.masking_info` lines were written in per-process order; now sorted.
5. Blocksworld was classified under four prompts (block colours in
   per-process set order): 2,577 calls discarded, corpus re-classified with
   865; prompt and detector fixed, with tests.
6. Gripper's usage log lost 17 rows and has 6 garbled lines (four processes
   appending without a lock); appends are now locked. The inferred files are
   complete.
7. A cleanup command (`find -delete` on blocksworld's first inferred files)
   was refused by the session's permission system; the first classification
   was renamed aside instead and nothing was deleted. It is still on the
   cluster (`superseded_unsorted_prompt__...`, 0.2 GB).
8. While building blocksworld's clean copy I excluded the GT `.trajectory`
   files by mistake; restored from the set-aside copy and verified (41,425
   files, bytes equal).
9. Depot's and hanoi's arm arrays started about 1.5 h late: my laptop
   launcher loop never fired (shell word-splitting). Launched by hand.
10. VPN down again in the morning of 2026-12-06 (until 08:29) and from the
    evening of 2026-12-06 until 2026-12-08 00:48; cluster jobs were not
    affected, but this session saw nothing in between.
11. Server 1 hit its 12 h limit at 15:34 on 2026-12-06 as planned; the GPU
    slot was empty for 17 minutes and the first npuzzle client array hung on
    the dead endpoint until I cancelled and resubmitted it.
12. **Server 2 (25163174) was cancelled by root** (`sacct`: "CANCELLED by 0")
    on 2026-12-07 at 08:46:35 with SIGTERM. No reason is recorded in `sacct`
    and the log shows an orderly shutdown on the signal, not a preemption and
    not an out-of-memory kill. It had served its last request at about 05:01,
    so it had been idle for 3 h 45 min, holding a 96 GB card with a 48 GB
    host-memory request. I did not release it myself because the laptop was
    offline (item 10). Nothing was lost: the classification had finished.
13. Depot's `clear` is read with a 15.5% flip rate, nearly twice the small
    corpus's, mostly true facts read false. Not fixed; reported.
14. The cluster's home quota could not be read; disk use is in the step log.

## Still running or open

- Nothing is running. No job of this run is left in the queue.
- The serving template still asks for 48 GB of host memory (peak 36.7 GB at
  model load); IT's rule is 24 GB per GPU. Untested at 24 GB.
- The set-aside first blocksworld classification on the cluster can be
  removed (needs an explicit go-ahead; it is a deletion).
- One seed per cell; no ROSAME-I arm and no CDPS on the large corpora, by the
  setup.
