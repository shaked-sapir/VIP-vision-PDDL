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
