# Slides for 2026-12-17: PI-SAM under VLM noise, and the large corpora

Draft content for the deck "towards large image experiments" (meeting with
Roni). One section per slide. All numbers: Qwen3.8-27B (thinking on), GT
setup init+final, 5 folds; large corpora = training sizes 10 to 2,000.

---

## Slide A. PI-SAM: one transition is enough to make a fluent an effect

**Question (Roni):** an action seen twice; a fluent appears in the next state
of one transition and not of the other. Is it an effect?

**Answer, from the code** (`src/pi_sam/pi_sam_learning.py:45`,
`sam_learning/core/matching_utils.py:59`):

- **Effects are a union over transitions.** A transition adds lifted literal
  `l` as an effect when its atom is unmasked in both s and s' and changes
  (false -> true for an add, true -> false for a delete). Nothing ever removes
  an effect.
- **"Cannot be an effect" is recorded but not used.** Every unmasked literal of
  s' rules out its negation as an effect of that action, but PI-SAM's final
  model never reads that set.
- **So yes: one transition that shows the change makes it an effect**, however
  many others contradict it.
- **Preconditions are the mirror image** (intersection): one transition whose
  pre-state shows a true precondition as false and unmasked removes it for good.
- **NPI-SAM** uses exactly this contradiction (an effect in one transition, a
  ruled-out effect in another) as a *conflict*, and its MILP repairs the
  observations until none is left.

---

## Slide B. Should PI-SAM get worse with more trajectories? Yes, by design

- PI-SAM's rules are **monotone and one-strike**: more transitions can only
  add effects and remove preconditions, never undo them.
- With noise, each transition has a small chance of a harmful flip; over many
  transitions at least one occurs almost surely. **More data means more
  wrong literals, until they saturate.**

**Wrong literals in PI-SAM's learned model vs. the reference** (mean over 5
folds; spurious effects / lost true preconditions):

| Domain | Size 10 | 50 | 100 | 500 | 2,000 |
|---|---|---|---|---|---|
| blocksworld | 0 / 1 | 0 / 1 | 0 / 1 | 0 / 1 | 0 / 1 |
| depot | 3.6 / 0.8 | 4.0 / 1.4 | 4.0 / 1.8 | 4.0 / 2.0 | 4.0 / 2.0 |
| gripper | 0 / 0.4 | 0 / 1.0 | 0 / 1.2 | 0 / 2.0 | 0 / 2.0 |
| hanoi | 12.6 / 4.2 | 19.8 / 6.6 | 20.0 / 7.0 | 20.0 / 7.0 | 20.0 / 7.0 |
| npuzzle | 0 / 0 | 0 / 0.2 | 0 / 0.2 | 1.2 / 1.2 | 2.0 / 2.0 |

**PI-SAM's share of test problems solved** (large corpora):

| Domain | 10 | 50 | 100 | 500 | 2,000 |
|---|---|---|---|---|---|
| blocksworld | 0.28 | 0.28 | 0.28 | 0.28 | 0.28 |
| depot | 0.56 | 0.44 | 0.40 | 0.39 | 0.39 |
| gripper | 0.68 | 0.25 | 0.26 | 0.10 | 0.10 |
| hanoi | 0.08 | 0.02 | 0.02 | 0.02 | 0.02 |
| npuzzle | 1.00 | 0.82 | 0.82 | 0.34 | 0.01 |

The small corpora (3 to 8 trajectories) show the start of the same curve:
hanoi's spurious effects go 1.2 -> 2.0 and lost preconditions 1.2 -> 3.0 from
3 to 8 trajectories; the other domains have too few transitions to collect a
harmful flip (blocksworld, gripper, npuzzle: no wrong literal).

---

## Slide C. Which VLM errors break PI-SAM, and how many transitions it takes

Size 2,000, fold 0: for each wrong literal in PI-SAM's model, the training
transitions whose observations support it (each one alone is enough), out of
all transitions of that action. On the ground-truth trajectories every count
below is 0: all of it is VLM error.

| Domain | Wrong literal in PI-SAM's model | Transitions that support it |
|---|---|---|
| npuzzle | `neighbor` as effect of `move`; lost `(neighbor ?from ?to)`, `(at ?tile ?from)` | **2 to 4 of 28,257 (0.01%)** |
| gripper | lost `(free ?g)` from `pick`, `(carry ?b ?g)` from `drop` | **11 and 18 of ~11,470 (0.1-0.2%)** |
| hanoi | static `smaller-disc` / `smaller-peg` as effects of all four moves; lost `on-disc`, `on-peg`, `clear-disc` preconditions | 88 to 477 of 3,123-10,851 (1-4%) |
| blocksworld | lost `(on ?x ?y)` from `unstack` | 364 of 7,475 (4.9%) |
| depot | `(clear ?p)` as effect of `load`; `(not (clear ?pl))` of `drop` | **2,150 of 2,879 (75%)**; 3,196 of 5,863 (55%) |
| depot | lost `(in-truck ?p ?t)` from `unload`, `(on ?p ?q)` from `unstack` | 410 of 2,889 (14%); 44 of 3,045 (1.4%) |

- **Random, rare errors** (npuzzle, gripper): a handful of transitions in
  tens of thousands is enough to break PI-SAM. This is why it gets worse with
  more data: the chance of at least one such transition grows with the data.
- **Systematic errors** (depot): the VLM reads `clear` wrongly in most `load`
  and `drop` frames (a package in the crane read as not clear). These are a
  majority, so no arm can outvote them: depot is the one domain where ROSAME
  also fails (0.46 solved at every size).

---|---|---|
| hanoi | `smaller-disc`, `smaller-peg` as effects of all four moves (both signs) | flipped a **static** fact in one frame |
| npuzzle | `neighbor` as effect of `move`; lost `(neighbor ?from ?to)`, `(at ?tile ?from)` | flipped a static fact / the moved tile |
| gripper | lost `(carry ?b ?g)` from `drop`, `(free ?g)` from `pick` | read the hand state wrong in a pre-state |
| blocksworld | lost `(on ?x ?y)` from `unstack` (already at size 10) | |
| depot | `clear` as effect of `drop`, `lift`, `load`; lost `(in-truck ?p ?t)`, `(on ?p ?q)` | `clear` is depot's worst predicate (15.5% flipped) |

Transitions behind each wrong literal: TBD (count running).

---

## Slide D. Why noise hurts PI-SAM and not ROSAME

- **PI-SAM is logical and safe:** every observation is taken at face value; a
  single contradiction is final.
- **ROSAME is statistical:** it fits one model to all transitions by gradient
  descent; a literal that is wrong in a handful of transitions out of
  thousands is outvoted. More data makes it *better* (hanoi: 0.4 wrong effects
  at size 10 -> 0 at 2,000).
- **NPI-SAM** keeps PI-SAM's logic but first repairs the observations that
  conflict, so it gets ROSAME's robustness: solves 1.00 in four domains at
  every size.

**Wrong literals at size 2,000** (spurious effects / lost preconditions):

| Domain | PI-SAM | ROSAME | ROSAME+MILP |
|---|---|---|---|
| blocksworld | 0 / 1 | 0 / 0 | 0 / 0 |
| depot | 4 / 2 | 2 / 0 | 2 / 0 |
| gripper | 0 / 2 | 0 / 0 | 0 / 0 |
| hanoi | 20 / 7 | 0 / 0 | 0 / 0 |
| npuzzle | 2 / 2 | 0 / 0 | 0 / 0 |

Depot is the exception for every arm (ROSAME 0.46 solved at every size).

---

## Slide E. Large corpora, VLM arms: complete (5 domains x 5 sizes x 5 folds x 4 arms)

**Share of test problems solved:**

| Domain | Arm | 10 | 50 | 100 | 500 | 2,000 |
|---|---|---|---|---|---|---|
| blocksworld | PI-SAM | 0.28 | 0.28 | 0.28 | 0.28 | 0.28 |
| | NPI-SAM | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| | ROSAME | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| | ROSAME+MILP | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| depot | PI-SAM | 0.56 | 0.44 | 0.40 | 0.39 | 0.39 |
| | NPI-SAM | 0.99 | 0.77 | 0.88 | 0.95 | 0.85 |
| | ROSAME | 0.46 | 0.46 | 0.46 | 0.46 | 0.46 |
| | ROSAME+MILP | 0.44 | 0.41 | 0.43 | 0.41 | 0.46 |
| gripper | PI-SAM | 0.68 | 0.25 | 0.26 | 0.10 | 0.10 |
| | NPI-SAM | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| | ROSAME | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| | ROSAME+MILP | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| hanoi | PI-SAM | 0.08 | 0.02 | 0.02 | 0.02 | 0.02 |
| | NPI-SAM | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| | ROSAME | 0.74 | 1.00 | 1.00 | 1.00 | 1.00 |
| | ROSAME+MILP | 0.83 | 1.00 | 1.00 | 1.00 | 1.00 |
| npuzzle | PI-SAM | 1.00 | 0.82 | 0.82 | 0.34 | 0.01 |
| | NPI-SAM | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| | ROSAME | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| | ROSAME+MILP | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

---

## Slide F. Large corpora, VLM arms: time to learn (median over 5 folds)

| Domain | Size | PI-SAM | NPI-SAM | ROSAME | ROSAME+MILP |
|---|---|---|---|---|---|
| blocksworld | 10 | 0 s | 34 s | 6 s | 44 s |
| | 100 | 2 s | 2.0 min | 32 s | 1.7 min |
| | 2,000 | 40 s | 18.9 min | 10.7 min | 21.4 min |
| depot | 10 | 1 s | 1.6 min | 10 s | 2.0 min |
| | 100 | 6 s | 5.4 min | 54 s | 3.1 min |
| | 2,000 | 2.0 min | 60 min* | 18.2 min | 44.2 min |
| gripper | 10 | 0 s | 2 s | 6 s | 53 s |
| | 100 | 2 s | 2.3 min | 49 s | 2.3 min |
| | 2,000 | 58 s | 28.4 min | 19.1 min | 39.9 min |
| hanoi | 10 | 1 s | 1.5 min | 10 s | 2.3 min |
| | 100 | 6 s | 5.9 min | 51 s | 3.2 min |
| | 2,000 | 1.9 min | 60 min* | 16.9 min | 37.2 min |
| npuzzle | 10 | 1 s | 6 s | 8 s | 3.6 min |
| | 100 | 10 s | 8.8 min | 47 s | 4.6 min |
| | 2,000 | 3.5 min | 60 min* | 17.2 min | 37.4 min |

\* NPI-SAM is an anytime loop; at 60 minutes it reached the run's time budget
(3,600 s) and returned its best model so far. ROSAME and ROSAME+MILP stop when
the training loss plateaus (large-corpora setting), at most 2,000 epochs.
Sizes 50 and 500 in `docs/image-experiments-large-qwen.md`.

---

## Slide G. Large corpora, image arms (ROSAME-I 26): status

- **Original size, 5,000 epochs:** sizes 10 and 50 done (96 of 100 runs);
  size 100 on hold behind the 64x64 runs.
- **64x64 with batch 128, as in the authors' code** (each frame resized to a
  64x64 square, bilinear, like their `TraceResize`): 250 runs, all five
  sizes. Sizes 10 to 100 done except two packs requeued after a node
  failure; 500 running, 2,000 queued; ETA around 21-22 Dec.
- **Time per run, size 10, 64x64:** 10-22 min without MILP (npuzzle 92 min),
  57-115 min with MILP; all 5,000 epochs. The loss is within 5% of its
  lowest after 500-1,200 epochs.
- **Size 10, solved, original -> 64x64:** blocksworld 0.35 -> 1.00 (every
  fold), depot 0.87 -> 0.72, gripper 0.23 -> 0.40, npuzzle 0.60 -> 0.80
  without MILP; with MILP mostly unchanged. Large fold-to-fold swings
  without MILP.
