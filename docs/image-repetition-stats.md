# Image repetition in the large corpora

Measured 2026-12-04 with `benchmark/image_repetition_stats.py` on the five large
corpora (2,500 trajectories each):
`benchmark/data/blocksworld/large_corpus_L500_n2500` and
`benchmark/data/{depot,gripper,hanoi,npuzzle}/large_corpus_n2500`.

Question (Roni): each distinct image is classified once and its fluents are
reused in every trajectory that contains it. How often does that happen?

## Headline

| Domain | Frames | Distinct images | Calls saved | Interior frames | Interior distinct | Interior calls saved | Median repeats of an interior image |
|---|---|---|---|---|---|---|---|
| blocksworld | 31,425 | 865 | 97.2% | 26,425 | 865 | 96.7% | 29 |
| depot | 42,579 | 342 | 99.2% | 37,579 | 342 | 99.1% | 111 |
| gripper | 41,428 | 1,856 | 95.5% | 36,428 | 1,856 | 94.9% | 18 |
| hanoi | 39,920 | 81 | 99.8% | 34,920 | 81 | 99.8% | 446 |
| npuzzle | 37,828 | 15,038 | 60.2% | 32,828 | 14,198 | 56.8% | 2 |
| Total | 193,180 | 18,182 | 90.6% | 168,180 | 17,342 | 89.7% | |

- In blocksworld, depot, gripper and hanoi every image repeats (no image is
  seen once) and a cache removes 95-99.8% of the VLM calls.
- Npuzzle is the exception: 43% of its interior images occur once, the median
  image occurs twice, and a cache removes 57% of the calls. Npuzzle holds 82%
  of all the distinct images.
- Without npuzzle: 135,352 interior frames, 3,144 distinct images, 97.7% of
  the calls saved.
- The saving grows with the training size. At 100 training problems per fold
  it is 84% in blocksworld, 95% in depot, 74% in gripper, 99% in hanoi and
  45% in npuzzle (interior frames).

## Definitions

- **Image identity**: SHA-256 of the PNG file. Two frames are the same image
  when their files hold the same bytes.
- **Occurrences** of an image: the number of frames in the corpus that are
  that image. **Trajectories** of an image: the number of distinct
  trajectories that contain it (an image can repeat inside one trajectory).
- **Interior frames**: all frames except frame 0 and the last frame of each
  trajectory. Those two are ground truth and are not classified, so the
  interior rows are the ones that count VLM calls.
- **Calls saved**: 1 - distinct images / frames.
- **Scope** column: `all` = every frame, `interior` = interior frames only.

## Reconciliation with the earlier counts

The earlier counts (tracker step 4.3; the script that made them is lost) were
193,180 frames and 18,182 distinct images: blocksworld 31,425 / 865, depot
42,579 / 342, gripper 41,428 / 1,856, hanoi 39,920 / 81, npuzzle
37,828 / 15,038. This measurement reproduces every one of the ten numbers
exactly. The frames per training size also equal the tracker's table (step
4.1) in every cell. No image occurs in two domains (18,182 distinct images
pooled over the five corpora, the same as the sum).

The earlier counts were over all frames. The number that matters for the VLM
budget is the interior one: 168,180 frames (25,000 endpoint frames fewer) and
17,342 distinct images. Only npuzzle changes: 840 of its images occur only as
an endpoint frame and never need classifying.

## Totals

| Domain | Scope | Frames | Distinct images | Seen once | Share seen once | Calls saved |
|---|---|---|---|---|---|---|
| blocksworld | all | 31,425 | 865 | 0 | 0.0% | 97.2% |
| blocksworld | interior | 26,425 | 865 | 0 | 0.0% | 96.7% |
| depot | all | 42,579 | 342 | 0 | 0.0% | 99.2% |
| depot | interior | 37,579 | 342 | 0 | 0.0% | 99.1% |
| gripper | all | 41,428 | 1,856 | 0 | 0.0% | 95.5% |
| gripper | interior | 36,428 | 1,856 | 0 | 0.0% | 94.9% |
| hanoi | all | 39,920 | 81 | 0 | 0.0% | 99.8% |
| hanoi | interior | 34,920 | 81 | 0 | 0.0% | 99.8% |
| npuzzle | all | 37,828 | 15,038 | 5,924 | 39.4% | 60.2% |
| npuzzle | interior | 32,828 | 14,198 | 6,126 | 43.1% | 56.8% |

Npuzzle has more images seen once among interior frames (6,126) than among all
frames (5,924): some images occur twice, once as an endpoint.

## Occurrences per distinct image

| Domain | Scope | Min | Median | Mean | p90 | p99 | Max |
|---|---|---|---|---|---|---|---|
| blocksworld | all | 2 | 34 | 36.3 | 64 | 89 | 106 |
| blocksworld | interior | 2 | 29 | 30.5 | 54 | 74.4 | 90 |
| depot | all | 40 | 127 | 124.5 | 169 | 215.1 | 225 |
| depot | interior | 36 | 111 | 109.9 | 150.9 | 190.1 | 207 |
| gripper | all | 3 | 20 | 22.3 | 36 | 61 | 86 |
| gripper | interior | 2 | 18 | 19.6 | 32 | 54.5 | 73 |
| hanoi | all | 229 | 512 | 492.8 | 583 | 616.4 | 622 |
| hanoi | interior | 188 | 446 | 431.1 | 512 | 544.2 | 545 |
| npuzzle | all | 1 | 2 | 2.5 | 5 | 10 | 19 |
| npuzzle | interior | 1 | 2 | 2.3 | 5 | 9 | 16 |

| Domain | Scope | 1 | 2 | 3-4 | 5-8 | 9-16 | 17-32 | 33-64 | 65-128 | 129-256 | 257-512 | 513-1024 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| blocksworld | all | 0 | 5 | 14 | 31 | 105 | 243 | 384 | 83 | 0 | 0 | 0 |
| blocksworld | interior | 0 | 8 | 15 | 44 | 128 | 316 | 318 | 36 | 0 | 0 | 0 |
| depot | all | 0 | 0 | 0 | 0 | 0 | 0 | 21 | 155 | 166 | 0 | 0 |
| depot | interior | 0 | 0 | 0 | 0 | 0 | 0 | 30 | 231 | 81 | 0 | 0 |
| gripper | all | 0 | 0 | 5 | 61 | 548 | 971 | 257 | 14 | 0 | 0 | 0 |
| gripper | interior | 0 | 1 | 9 | 103 | 703 | 862 | 173 | 5 | 0 | 0 | 0 |
| hanoi | all | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 39 | 39 |
| hanoi | interior | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 70 | 8 |
| npuzzle | all | 5,924 | 3,738 | 3,427 | 1,676 | 268 | 5 | 0 | 0 | 0 | 0 | 0 |
| npuzzle | interior | 6,126 | 3,554 | 3,057 | 1,289 | 172 | 0 | 0 | 0 | 0 | 0 | 0 |

Each cell is a number of distinct images; the columns are ranges of
occurrences.

![blocksworld](images/image_repetition_blocksworld.png)

![depot](images/image_repetition_depot.png)

![gripper](images/image_repetition_gripper.png)

![hanoi](images/image_repetition_hanoi.png)

![npuzzle](images/image_repetition_npuzzle.png)

## Trajectories per distinct image

| Domain | Scope | Min | Median | Mean | p90 | p99 | Max |
|---|---|---|---|---|---|---|---|
| blocksworld | all | 1 | 19 | 20.8 | 38 | 61 | 76 |
| blocksworld | interior | 1 | 16 | 18.2 | 34 | 54 | 65 |
| depot | all | 23 | 82 | 79.6 | 107 | 136.9 | 144 |
| depot | interior | 20 | 74 | 72.0 | 97 | 125 | 136 |
| gripper | all | 2 | 14 | 15.7 | 24 | 40 | 60 |
| gripper | interior | 2 | 13 | 14.0 | 22 | 37 | 53 |
| hanoi | all | 130 | 291 | 273.8 | 322 | 348 | 356 |
| hanoi | interior | 108 | 263 | 246.7 | 292 | 316.2 | 317 |
| npuzzle | all | 1 | 1 | 1.5 | 2 | 4 | 8 |
| npuzzle | interior | 1 | 1 | 1.4 | 2 | 4 | 7 |

| Domain | Scope | 1 | 2 | 3-4 | 5-8 | 9-16 | 17-32 | 33-64 | 65-128 | 129-256 | 257-512 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| blocksworld | all | 6 | 9 | 46 | 104 | 222 | 318 | 154 | 6 | 0 | 0 |
| blocksworld | interior | 9 | 9 | 50 | 128 | 245 | 323 | 100 | 1 | 0 | 0 |
| depot | all | 0 | 0 | 0 | 0 | 0 | 16 | 72 | 248 | 6 | 0 |
| depot | interior | 0 | 0 | 0 | 0 | 0 | 20 | 99 | 221 | 2 | 0 |
| gripper | all | 0 | 1 | 11 | 183 | 987 | 622 | 52 | 0 | 0 | 0 |
| gripper | interior | 0 | 2 | 29 | 272 | 1,060 | 461 | 32 | 0 | 0 | 0 |
| hanoi | all | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 22 | 59 |
| hanoi | interior | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 32 | 46 |
| npuzzle | all | 9,994 | 3,824 | 1,106 | 114 | 0 | 0 | 0 | 0 | 0 | 0 |
| npuzzle | interior | 10,176 | 3,091 | 857 | 74 | 0 | 0 | 0 | 0 | 0 | 0 |

A wrong classification of one image is repeated in every trajectory that holds
it: typically 16 trajectories in blocksworld, 74 in depot, 13 in gripper, 263
in hanoi and 1 in npuzzle (medians, interior frames).

## By training size

The problems of a training size are the union, over the five folds (`kfold`),
of each fold's first N training problems, as `fold_training_subset` in
`benchmark/infer_image_subset.py` selects them. The sizes are nested. One
cache shared by all the folds is assumed.

| Domain | Training size | Problems | Frames | Distinct | Saved | Interior frames | Interior distinct | Interior seen once | Interior saved |
|---|---|---|---|---|---|---|---|---|---|
| blocksworld | 10 | 50 | 632 | 258 | 59.2% | 532 | 238 | 40.8% | 55.3% |
| blocksworld | 50 | 238 | 2,996 | 674 | 77.5% | 2,520 | 639 | 17.7% | 74.6% |
| blocksworld | 100 | 450 | 5,670 | 772 | 86.4% | 4,770 | 748 | 8.4% | 84.3% |
| blocksworld | 500 | 1,697 | 21,335 | 864 | 96.0% | 17,941 | 862 | 0.3% | 95.2% |
| blocksworld | 2,000 | 2,500 | 31,425 | 865 | 97.2% | 26,425 | 865 | 0.0% | 96.7% |
| depot | 10 | 50 | 855 | 255 | 70.2% | 755 | 242 | 28.9% | 67.9% |
| depot | 50 | 238 | 4,047 | 341 | 91.6% | 3,571 | 338 | 1.2% | 90.5% |
| depot | 100 | 450 | 7,640 | 342 | 95.5% | 6,740 | 342 | 0.3% | 94.9% |
| depot | 500 | 1,697 | 28,896 | 342 | 98.8% | 25,502 | 342 | 0.0% | 98.7% |
| depot | 2,000 | 2,500 | 42,579 | 342 | 99.2% | 37,579 | 342 | 0.0% | 99.1% |
| gripper | 10 | 50 | 816 | 507 | 37.9% | 716 | 456 | 64.0% | 36.3% |
| gripper | 50 | 238 | 3,895 | 1,394 | 64.2% | 3,419 | 1,339 | 37.4% | 60.8% |
| gripper | 100 | 450 | 7,378 | 1,722 | 76.7% | 6,478 | 1,683 | 17.5% | 74.0% |
| gripper | 500 | 1,697 | 28,068 | 1,856 | 93.4% | 24,674 | 1,856 | 0.3% | 92.5% |
| gripper | 2,000 | 2,500 | 41,428 | 1,856 | 95.5% | 36,428 | 1,856 | 0.0% | 94.9% |
| hanoi | 10 | 50 | 839 | 78 | 90.7% | 739 | 77 | 5.2% | 89.6% |
| hanoi | 50 | 238 | 3,845 | 81 | 97.9% | 3,369 | 81 | 0.0% | 97.6% |
| hanoi | 100 | 450 | 7,226 | 81 | 98.9% | 6,326 | 81 | 0.0% | 98.7% |
| hanoi | 500 | 1,697 | 27,049 | 81 | 99.7% | 23,655 | 81 | 0.0% | 99.7% |
| hanoi | 2,000 | 2,500 | 39,920 | 81 | 99.8% | 34,920 | 81 | 0.0% | 99.8% |
| npuzzle | 10 | 50 | 761 | 413 | 45.7% | 661 | 375 | 53.3% | 43.3% |
| npuzzle | 50 | 238 | 3,533 | 1,923 | 45.6% | 3,057 | 1,734 | 54.6% | 43.3% |
| npuzzle | 100 | 450 | 6,811 | 3,602 | 47.1% | 5,911 | 3,263 | 53.4% | 44.8% |
| npuzzle | 500 | 1,697 | 25,666 | 11,313 | 55.9% | 22,272 | 10,530 | 46.9% | 52.7% |
| npuzzle | 2,000 | 2,500 | 37,828 | 15,038 | 60.2% | 32,828 | 14,198 | 43.1% | 56.8% |

In depot and hanoi every distinct image of the corpus has already appeared by
100 problems per fold; in blocksworld and gripper by 500. In npuzzle new
images keep arriving: 6.2 new interior images per trajectory up to 500 per
fold, and still 4.6 per added trajectory between 500 and 2,000.

## Do equal hashes mean equal states?

Checked on every frame, not on a sample: each frame's hash against the state
at the same index of `gt_trajectories/<problem>/<problem>.trajectory`.

| Domain | Frames checked | Problems with frame/state count mismatch | Distinct images | Distinct states | Images with >1 state | States with >1 image |
|---|---|---|---|---|---|---|
| blocksworld | 31,425 | 0 | 865 | 865 | 0 | 0 |
| depot | 42,579 | 0 | 342 | 347 | 5 | 0 |
| gripper | 41,428 | 0 | 1,856 | 1,856 | 0 | 0 |
| hanoi | 39,920 | 0 | 81 | 81 | 0 | 0 |
| npuzzle | 37,828 | 0 | 15,038 | 15,038 | 0 | 0 |

- Equal states never render to different bytes, in any domain.
- In blocksworld, gripper, hanoi and npuzzle the mapping is one to one.
- In depot five images each stand for two states. In every case the second
  state is one frame of `problem0` (frames 0 to 4, the start of the source
  walk), and the two states differ only in `(clear pile1)` / `(clear pile2)`:
  these fluents are absent in `problem0`'s first five states and present in
  the 494 other frames that show the same five images. The source problem's
  `:init` (`src/domains/depot/problems/problem0/problem0.pddl`) does not list
  them. Four of the five frames are interior, out of 37,579. The cache is
  unaffected (one image, one classification), but for these four frames the
  ground truth of `clear pile` disagrees with the ground truth of the same
  picture elsewhere. Not fixed here.

## Reproduce

```bash
python -m benchmark.image_repetition_stats --corpus blocksworld=benchmark/data/blocksworld/large_corpus_L500_n2500 --corpus depot=benchmark/data/depot/large_corpus_n2500 --corpus gripper=benchmark/data/gripper/large_corpus_n2500 --corpus hanoi=benchmark/data/hanoi/large_corpus_n2500 --corpus npuzzle=benchmark/data/npuzzle/large_corpus_n2500 --figures-dir docs/images --markdown-out tables.md --json-out stats.json
```

About 40 seconds on the laptop. Percentiles use linear interpolation.
