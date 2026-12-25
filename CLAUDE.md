# CLAUDE.md — Project Context & Coding Guidelines

## Project Overview

**VIP-vision-PDDL** learns PDDL action models from unsupervised visual traces (video/image sequences of agents performing tasks). The pipeline converts video frames into PDDL trajectories via object detection and fluent classification, then feeds those trajectories into a **PI-SAM** learner with optional **Conflict-Directed Patch Search (CDPS)** to resolve conflicting observations and construct a partial action model.

The system handles **partial observability** (masked/uncertain fluents from noisy classifiers) and **noisy observations** (conflicting trajectories) via PI-SAM masking/noising plus CDPS conflict patching in `src/plan_denoising/`.

---

## Module Map

Every module under `src/` has a clear owner responsibility. Do not cross these boundaries.

| Directory | Responsibility |
|---|---|
| `src/object_detection/` | Detect objects in a single image frame. Input: image. Output: list of `BoundedObject`. |
| `src/fluent_classification/` | Classify PDDL fluents from a single image frame. Input: image. Output: `Dict[str, PredicateTruthValue]`. LLM path uses `ImageLLMBackend` protocol + `ImageLLMBackendFactory`; a vendor block of `config.yaml` names its client `api` (`openai` / `google`) and may set `base_url` + `request_extras`, so an open VLM behind a vLLM server is one more block (`vllm`), not a backend class. The one-shot example is either the problem's own frame 0 (then frame 0 is not classified) or a held-out `example_dir` per domain (`src/domains/<d>/example/`, frame 0 classified like every frame, outputs tagged `__fs=shared`); the example turn is sent as the complete scored list the prompt asks for (`_scored_examples`). `classification_cache.py` — the per-image result cache: `ClassificationCache` (disk store under `<corpus>/classification_cache/<fingerprint>/<image sha256>.json`, atomic writes, a `.claim` file per entry so one requester computes and every other thread or process waits; a claim whose holder died or that outlived its timeout is taken over) and `CachingFluentClassifier` (wraps a classifier, keys on the image's content hash plus the fingerprint of `LLMFluentClassifier.cache_identity()` — classifier class, model, request extras, temperature, prompts, result regex, example image hash and scored answer, object universe; a result that is `UNCERTAIN` on every predicate is returned and not stored; `cache_usage()` counts hits and misses). `LLMFluentClassifier.unobserved()` is the all-`UNCERTAIN` dict of a frame that is not classified. `answer_normalization.py` — a vendor block's `answer_format: strict \| tolerant` (default `strict`): `tolerant` repairs an answer's spelling (spaces inside arguments, literal `\n`, quotes and asterisks) before the regex reads it, adds no fact, and enters `cache_identity()` only when set. `testing_fakes.py` holds the test-only backend and classifier. |
| `src/trajectory_handlers/` | Image→trajectory **inference** per domain: `ImageTrajectoryHandler` (classify frames → `.trajectory` + `.masking_info`) ← `ExternalImageTrajectoryHandler` (reads a problem folder's `state_*.png` + GT) ← `LLMExternalImageTrajectoryHandler` (+ `LLMVisualComponentsMixin`) ← one class per domain. `frame_classification.py` (`FrameClassifier` protocol: sequential or concurrent per-frame VLM calls, results always in frame order). `LLMVisualComponentsMixin(classification_cache_dir=...)` wraps the classifier in `CachingFluentClassifier`; `ImageTrajectoryHandler(unclassified_gt_setup=...)` leaves the endpoint frames a `GtSetup` gives unclassified and writes their states fully masked. Both are off by default. No handler walks or renders anything; frames come from `src/trace_generation/`. |
| `src/trace_generation/` | Source-agnostic corpus generation (no LLM). `sources.py` (`TraceSource`: walk a problem or replay a `.trajectory`; `up_bridge.py` / `pddl_bridge.py` spell both into `eval_schema.py`) → `cutter.py` (pure windows) → `emitter.py` (problemN folders in the symbolic pool, plus `write_image_problem` for the image pool when rendering; the pools are named in `src/utils/corpus_layout.py`). `corpus.py` composes the three (`emit_corpus` writes windows cut from many sources as one corpus). `sokoban_puzzles.py` samples random Sokoban puzzles as PDDL problems (`pos_X_Y` cells, walls are cells that are never `clear`). Rendering is a strategy on the source: `frame_renderer.py` (`FrameRenderer` protocol, `RenderedSource` decorator that fills `frame_before`/`frame_after`, one render per distinct state), `pddlgym_renderer.py` (blocksworld/hanoi/npuzzle via `pddlgym.rendering.*`, fed from eval-schema states through a per-domain `GymSchema`), `visualizer_renderer.py` (depot/gripper via `../planning-visualizer`: Python `RendererFactory` layout in-process, frames drawn by its Node canvas worker `backend/api/render_states.ts`), `renderer_registry.py` (`build_renderer(domain)`). Driven by `benchmark/data_generator.py` (`--render`) and `benchmark/render_corpus.py` (the image pool of an existing corpus); `benchmark/render_gate.py` is the pixel-diff feasibility gate. |
| `src/pi_sam/` | PI-SAM itself (`pi_sam_learning.py`): observations in, action model out. It takes what it is given at face value — deciding which observations to believe is not its job. |
| `src/observation_degradation/` | Deliberate corruption of otherwise-clean observations, applied *before* any learner sees them. `masking/` — masking strategies (random, percentage, uncertain); `noising/` — noising strategies (random, percentage) for flipping unmasked predicate polarity; `predicate_masking.py` / `predicate_noising.py` — the `PredicateMasker` / `PredicateNoiser` drivers. Nothing here imports a learner, and no learner imports it. |
| `src/plan_denoising/` | Conflict-Directed Patch Search (CDPS): `conflict_search.py`, `conflict_search_config.py` (`CDPSConfig`), `frontier.py` (search mode / node / conflict-group / fluent-branch strategies). GT-aware via `gt_states_by_obs` (init state always GT). `typings.py` holds the shared repair vocabulary — `Conflict`, `ModelLevelPatch`, `FluentLevelPatch`, `NodeExpansionEvent`; import these from here, not from whichever module happens to re-export them. `noisy_learner_mixin.py` is the learner-side half of the protocol (report conflicts, accept patches) and is abstract over the SAM family; `noisy_pisam_learning.py` binds it to PI-SAM, and `conflict_search_pisam.py` (`ConflictDrivenPatchSearchPISAM`) binds the search to that learner. Those bindings live here, not in `src/pi_sam/`, so the dependency stays one-way. They are two files, not one: `conflict_search.py` names no concrete learner, and `milp_denoiser/` builds a `NoisyPisamLearner` directly, so it must be able to import the learner without importing the search it replaces. Also `evaluator.py` — `observations_reconstruction_score`, a **ground-truth-free** model score (effect mismatches + inapplicability events, rollout and one-step, against the frozen original observations). Use it for online selection; **never** `benchmark/experiment_running_helpers/evaluation.py:evaluate_model`, which needs GT and is for offline reporting only. And `patch_accounting.py` — the one rule for counting *realized* fluent edits (odd parity over normalized keys, because patches are toggles); every consumer comparing repair magnitudes must use it. |
| `src/plan_denoising/milp_denoiser/` | The CDPS repair problem handed to CP-SAT instead of to search: `config.py` (`PisamMilpConfig`), `trajectory_extraction.py` (solved MILP → re-masked T′), `single_round.py` (the `pisam_milp_single_round` driver), `loop.py` (the `pisam_milp_loop` driver), `model_prior.py` (a learned `LearnerDomain` → the encoder's reference channel). Everything here presumes the caller is CDPS; the encoder it drives does not. |
| `src/milp/` | The CP-SAT encoder and its vocabulary, shared by two unrelated learners (`pisam_milp_*` and the `rosame_milp_24*` / `rosame_i_milp_24` / `rosame_i_milp_26` baselines) — hence `src/`, not under either one. `encoder.py` (`CPSATObservedActions`), `encoding_config.py` (`MilpEncodingConfig`, presets `upstream()`/`tag()`/`cdps_dialect()`), `converter.py` (pddl_plus → `planning_structs`, `GtAnchoring`, `RepeatedArgsInstance`, `problem_object_types` — the declared-type overlay that stops trajectory-inferred object types from making an observed action ungroundable; `observation_to_trace` **raises**, `try_observation_to_trace` returns `None` and is only for the loop's optional warm-start hints; `cv_predictions_to_trace` builds a vendored trace from ROSAME-I CV logits), `grounding.py` (`TypedInstance` — the vendored Instance grounded from per-type object pools, same lists in the same order, `actors` computed on demand; `converter.InstancePool` shares one Instance between traces with the same typed objects), `domain_assets.py` (regenerates Convertor/DL vocabularies from `src/domains/*.pddl`; `python -m src.milp.domain_assets`), `head_alignment.py` (CP proposition/action index ↔ ICAPS-26 DL head index — the two ground the same domain in different argument orders, so the ICAPS-26 arms must map through `rosame_argument_permutation`; aligning by predicate name alone breaks on depot, gripper, hanoi and npuzzle. The ICAPS-24 arms are unaffected; `proposition_index_by_name` / `action_index_by_name` are the string-keyed form the ICAPS-26 adapter consumes), `schema_row_alignment.py` (ICAPS-26 schema-head `forward()` row ↔ CP `predicate_arguments` row; the two enumerate the same bindings in different orders, so a positional zip silently mislabels — `schema_row_keys` is the bijection `Rosame26MipRepairer` consumes), `trace_tensors.py` (ragged image traces → the vendored ICAPS-26 network's `img_traces` / `state_traces` / `action_traces` plus a per-trace `lengths` array. Owns the §4.1 frame arithmetic — `interior_frame_count`, both endpoints dropped so `T = N-1`, a 2-image trace rejected — which `test_vendor_net_contract.py`'s gate 1 imports rather than restates. Interior `state_traces` rows are zero filler, so the network's `state_acc` is not an accuracy), `rosame26_model.py` (`Rosame26Goal` = `ObservedActionMixin` + `LengthMaskedLossMixin` over the vendored `ROSAMEGoal`. The first replaces the softmax `a` with the observed one-hot without touching `forward`; the second reads a per-trace `lengths` so a right-padded batch is scored on its true steps — `live_action_steps` (`t <= L`), `live_prefix_steps` (`t < L`), `total_action_steps` as the normaliser. `lengths=None` is the vendored loss exactly, and `test_vendor_net_contract.py`'s gate 2a pins that. Dropping a mixin is how you get unsupervised actions back), `loss_convergence.py` (the training-loss plateau rule every ROSAME arm stops on: `window_best` / `relative_improvements` / `has_converged`, the `LossConvergenceRule` dataclass a `rosame_convergence:` config block parses into, and the stop-reason constants; reads training loss only, never test data), `rosame26_budget.py` (the plan §1.2 pre-flight — projects a schedule's cost from the *measured* solve and DL-epoch costs rather than `mip_time_limit`, multiplied by `n_seeds`, and refuses to start when it does not fit the cell timeout, naming the epoch count that would. The configured epoch count is a ceiling this lowers, not a derived constant), `rosame26_emitter.py` (a trained `Domain_Model` → PDDL in the *reference domain's* argument order — `extract_pddl` writes the sorted signature and AMLGym scores positionally, so four of five domains would score ~0; also fixes two defects that make the vendored output unparseable, bare variables in the bodies and `()` for an empty block. `check_not_degenerate` is gate 4, the empty-effects guard), `rosame26_repairer.py` (`Rosame26MipRepairer` — the injected `MipRepairer` over `CPSATObservedActions`, not the vendored Convertor, whose solvers take `max_t` from the first trace of a ragged fold), `rosame26_training.py` (`Rosame26Trainer` — the harness, overriding `train`/`_run_training` only. Owns the pinned run parameters, cuda-else-cpu device selection, seeded batching, and the MILP-as-injected-`MipRepairer` protocol; `pre_mip_epoch >= epoch` is the DL-only arm. No augmentation transforms, no `evaluate` — it would reach `model_permutation`), `vendor/` (upstream ROSAME+MILP: `planning_structs`, `constraint_opt`, `dl/`, `convertor/` — see `vendor/UPSTREAM.md`). Importing `src.milp` is what puts `vendor/` on `sys.path`, so it is the precondition for any bare `from planning_structs...` import. |
| `src/domains/` | Domain PDDL files and per-domain problem folders (`problems/problemN/`). One subdir per domain. |
| `src/action_model/` | Parsers between PDDL ↔ gym ↔ SAM formats. |
| `src/llms/` | LLM integration: prompts, constants, ground-truth files, precision/recall evaluation. |
| `src/utils/` | **Shared utilities only.** No domain-specific logic here. |
| `src/typings/` | Shared type aliases and TypedDicts. No logic. |
| `benchmark/` | Experiment runners, data generators, evaluation scripts. Not part of the library. |
| `benchmark/experiment_running_helpers/` | Fold execution glue: `run_fold.py` (spine), `data_source.py` (image vs simulated), `learning_helpers.py` (CDPS + both `pisam_milp_*` denoisers), `trajectory_utils.py` (fold prep / anchored GT), `normalize.py` (hyphen→underscore identifier rewrite for image corpora), `resume.py` (fold I/O + `run_params` checks), `gt_builder.py` (GT export/validation), `collect_results.py` + `result_schema.py` (per-cell JSON → tables), `planning_copy.py` (`solving_metrics` — the one place a learned model reaches the planner. It plans on a copy without no-effect operators: unified-planning writes such an action with no `:effect` field and Fast Downward rejects the whole domain with exit code 31, which AMLGym's `problem_solving` counts in no bucket, so the row read 0 for every outcome. Removing a no-effect operator changes neither solvability nor plan validity. Syntactic and predictive metrics keep reading the untouched model. Also emits `planning_syntax_error_ratio`, `planning_error_ratio`, `planning_dropped_operators`; `evaluation.evaluate_model` and `evaluation/multi_solution_evaluator.py` both go through it). |
| `benchmark/algorithm_adapters/` | ROSAME family glue used by `baselines/`: `po_rosame_runner.py` (symbolic PO ROSAME), `rosame_i_runner.py` (imaged ROSAME-I), `rosame_milp/` (symbolic MILP loop + `milp_loop_i.py` for ROSAME-I+MILP), `anytime_snapshots.py` (`SnapshotWriter` — intermediate ROSAME models for the anytime curves), `best_checkpoint.py` (`BestModelTracker` — the lowest-training-loss snapshot of a network's `action_schemas`, shared by the ICAPS-24 and ICAPS-26 arms; `reset()` restarts it at a MILP arm's first successful solve). Every pooled ROSAME loop takes `stop_check` / `timeout_check` / `tracker` hooks and reports `stop_reason` in one vocabulary (`converged` | `epochs_exhausted` | `timeout` | `agreement_reached` | `no_usable_traces`); `po_rosame_runner.learn_pooled` returns a `TrainingReport`, and `learn_full_with_report` returns the PDDL with it (`learn_full` still returns the string). The MILP loops score only the loss series after their first successful solve, where the pseudo-label term joins the loss. The encoder itself lives in `src/milp/`. CDPS calls `ConflictDrivenPatchSearchPISAM` directly from `learning_helpers.py`. `lamanna/` is the glue shared by the OffLAM and NOLAM arms (both pip packages by Lamanna et al., parsing one trace grammar): `traces.py` (`write_partial_trace` — a masked `Observation` → explicit positive/negative literals, masked atoms omitted, one state per line), `subprocess_learn.py` (`run_learner` — the learner call in a child process with its own cwd and a wall-clock kill; neither package takes a budget, both `exit()` on a parse error and write `tmp/`/`PDDL/` relative to the cwd), `realised_rates.py` (`realised_rates` — the fold's hidden and flipped atom fractions measured against `gt_trajectories/`; the `percentage` strategies round, so the nominal `p` is not what the data carries; `realised_corruption` is the same measurement split by frame — frame 0 apart from frames 1..T — plus flip persistence into the next frame, which is what an image fold records since it has no nominal rate), `domain_dialect.py` (`write_typed_domain` — the copy the learners read: untyped parameters typed `- object`, the flat type list rooted at `object`; their regex parsers take arity from typed parameters, so depot's `(clear ?x)` otherwise becomes `(clear)`), `nolam_log_space.py` (`LogSpaceLearner` — the library's counting, priors, per-hypothesis probabilities and MAP rule with the posterior evaluated from sums of logarithms; the library's own `learn` divides factorials into a float and raises `OverflowError` past a few hundred transitions per operator. `posteriors` is the pure function, tested against the library's formula and its whole-model output), `nolam_glue.py` / `offlam_glue.py` (the in-child functions; the NOLAM one drops operators left with no preconditions and no effects, since an empty `(and)` makes Fast Downward fail with an error the solving metric cannot classify), `probes.py` (test-only targets for the harness). Never go through `amlgym.algorithms.*` adapters: their preprocessing turns a masked atom into an explicit false. |
| `benchmark/baselines/` | Pluggable competitor runners (`BaselineRunner` ABC) registered in `BASELINE_REGISTRY` (`rosame_24`, `rosame_i_24`, `rosame_i_26`, `rosame_i_milp_24`, `rosame_i_milp_26`, `rosame_milp_24`, `rosame_milp_24_tag`, `nolam`, `offlam`, `pisam`). `pisam_runner.py` (`PisamRawRunner`, row `PISAM`) is PI-SAM on all of the fold's frozen observations with nothing repaired: the learner the `pisam_milp_*` arms call, without their MILP. `regime.py` — `DegradationRegime` (a cell's source + nominal mask/noise rates + corpus root) and `gate_baselines`: each runner's `supports(regime)` decides whether it runs in a cell, `for_regime(regime)` binds it; `benchmark_runner` gates per cell, `experiment_runner` records the drops in `run_params.json` (`skipped_baselines`), `backfill_baseline` gates from each cell's recorded `p_mask`/`p_noise`; `baseline_regime_gate: off` disables it. `lamanna_runner_base.py` (`LamannaBaselineRunner` — workspace, trace writing, realised rates, child-process call) ← `nolam_runner.py` (`NOLAMRunner`, mask=0 cells only; `nolam_noise: oracle` hands it the realised flip rate, a float pins `e` and suffixes the row `NOLAM__e=<v>`; `nolam_allow_neg_precs` selects MAP vs MAP_pre+; `nolam_log_space: true` / `backfill_baseline.py --nolam-log-space` runs `LogSpaceLearner` and labels the row `NOLAM__logspace`) and `offlam_runner.py` (`OffLAMRunner`, noise=0 cells only, no knobs, the paper's setting 1 = partial states, full actions). Plan and rationale: `docs/offlam-nolam-baselines-plan.md`. `rosame26_runner.py` is the ICAPS-26 imaged arm, DL-only: the fold adapter below, `Rosame26Trainer` with no `mip_repairer` injected, and `src/milp/rosame26_emitter.py` for emission, guarded by its `check_not_degenerate`. `rosame26_milp_runner.py` (`Rosame26MilpRunner`) is the same 26 arm with the solver on — it overrides `pre_mip_epoch` / `make_repairer` to inject `Rosame26MipRepairer`. `image_fold_inputs.py` is the fold walk every imaged arm shares — `resolve_fold_inputs` turns a fold's prepared trajectories into `ResolvedTrace`s (problem, frames, observed actions, both GT endpoint states), plus the dialect-conforming parsers and `infer_bench_key`. The GT anchors come from `gt_trajectories/`, never from the degraded trajectory's own states. `rosame26_data.py` is the ICAPS-26 fold adapter sitting on top of it — corpus object union → one shared `Grounding` (via `write_grounding_assets` into a scoped root), corpus-level image standardisation cached on `(domain, resize)` beside the data, and `build_fold_batch` → a `FoldBatch` wrapping `src/milp/trace_tensors.py`'s `PaddedTraces` plus the kept/dropped split. Every proposition and action key crosses through its `canonical()` (`src/utils/pddl_naming.py`) on both sides. |
| `benchmark/diagnosis/` | CDPS search-trace tooling: `trace_serialization.py`, `visualize_trace.py`, `retrace_search.py`. |
| `benchmark/simulated_version/` | Simulated-experiment utilities: `run_simulated_experiment.py`, `noise_injection.py` (state 0 is left clean and state 1 is repaired from it), `noise_evaluation.py`, `leading_state_corruption.py` (`stage_noisy_initial_observation` — a frozen observation with states 0 and 1 redrawn from `gt_trajectories/` under the cell's own masking and noise, every later line kept verbatim; `hide_masked_values` writes `.masking_info` entries without their true polarity, which PI-SAM's precondition rule otherwise reads). |

---

## Base Class Contracts

When adding a new detector, classifier, trajectory handler, or trace source, **always extend the base class**. Never duplicate the interface.

### Object Detector
```python
# src/object_detection/base_object_detector.py
class ObjectDetector(ABC):
    @abstractmethod
    def detect(self, image: Union[cv2.typing.MatLike, Path, str], *args, **kwargs): ...
```
- One method. Input is flexible (Mat, Path, str). Return type is domain-defined but conventionally a list of `BoundedObject`.
- Domain-specific detectors live in `src/object_detection/` and are named `{domain}_object_detector.py` or `llm_{domain}_object_detector.py`.
- LLM detectors extend `llm_object_detector.py`.

### Fluent Classifier
```python
# src/fluent_classification/base_fluent_classifier.py
class FluentClassifier(ABC):
    def classify(self, image_path: Path | str) -> Dict[str, PredicateTruthValue]: ...
```
- Returns a dict of predicate string → `PredicateTruthValue` (TRUE / FALSE / UNCERTAIN).
- `UNCERTAIN` is meaningful — it drives masking downstream. Never silently drop it.
- Domain-specific classifiers live in `src/fluent_classification/` and are named `{domain}_fluent_classifier.py` or `llm_{domain}_fluent_classifier.py`.
- `unobserved()` returns the dict of a frame that is not classified (every predicate `UNCERTAIN`); a classifier used with `unclassified_gt_setup` implements it.
- A classifier wrapped by `CachingFluentClassifier` implements `cache_identity()`: everything besides the image that determines `classify`'s answer. A new input to the answer goes into that dict.
- LLM classifiers extend `llm_fluent_classifier.py`; vendor backends implement `ImageLLMBackend` (`openai_image_llm_backend.py`, `gemini_image_llm_backend.py`).

### Image Trajectory Handler (hierarchy)

Trajectory handlers are split into layers. **Do not put PDDLGym or external-source logic in the base class.**

```python
# src/trajectory_handlers/image_trajectory_handler.py
class ImageTrajectoryHandler(ABC):
    @abstractmethod
    def init_visual_components(self, *args, **kwargs) -> None: ...
    @abstractmethod
    def run_pipeline(self, problem_name: str, images_path: Path, **kwargs) -> List[dict]: ...
```
- Base class owns the **inference pipeline only**: classify images → `.trajectory` + `.masking_info`.
- Inherited helpers: `construct_trajectory_from_images`, `image_trajectory_pipeline`, `create_masking_info`, `create_trajectory_and_masks`.
- `__init__(domain_name, frame_classifier=None)` — default `SequentialFrameClassifier`; pass `ConcurrentFrameClassifier` to classify a window's frames together. Either way the result is one predicate dict per frame, in frame order.
- Override `_rename_ground_action` for domain-specific action name transforms (the eval-schema actions in a problem folder usually need none).
- **Entry point for callers is `run_pipeline`**; every handler reads a problem folder (frames + GT), none produces one.

### Frame Classifier
```python
# src/trajectory_handlers/frame_classification.py
class FrameClassifier(Protocol):
    def classify_frames(self, classifier, image_paths: List[Path]) -> List[Dict]: ...
```
- Returns one predicate dict per frame **in frame order**. Completion order must not leak into the trajectory.
- Concrete strategies: `SequentialFrameClassifier` (default) and `ConcurrentFrameClassifier` (all-or-nothing per window; one exhausted frame fails the whole window).
- Do not put this in `FluentClassifier` — that class classifies a single image.

```python
# src/trajectory_handlers/external_trajectory_handler.py
class ExternalImageTrajectoryHandler(ImageTrajectoryHandler):
    # Reads a problem folder: state_*.png + .trajectory/_trajectory.json + .pddl,
    # whether shipped with the domain (depot, gripper) or emitted by
    # src/trace_generation with rendering on (every other domain).
    # run_pipeline: ensure_trajectory_json → extract actions → create_trajectory_and_masks
```

```python
# src/trajectory_handlers/llm_visual_components_mixin.py
class LLMVisualComponentsMixin:
    detector_class: Type[ObjectDetector]
    classifier_class: Type[FluentClassifier]

    def __init__(self, *, pddl_domain_file: Path, vendor: str = "openai",
                 example_dir: Path | None = None, **kwargs): ...
    # Cooperative init — parses domain via DomainParser(partial_parsing=True).
    # example_dir: the held-out one-shot example folder, handed to the classifier.
    # init_visual_components: _pre_init_hook → detect objects → create classifier.
    # Override _pre_init_hook for domain prep (e.g. ensure trajectory JSON).
```

```python
# The one concrete LLM combo (pass-through class; domain files set class attrs + hooks):
# src/trajectory_handlers/llm_external_trajectory_handler.py
class LLMExternalImageTrajectoryHandler(LLMVisualComponentsMixin, ExternalImageTrajectoryHandler): ...
```

**Adding a domain:** subclass `LLMExternalImageTrajectoryHandler` (LLM) or `ExternalImageTrajectoryHandler` (deterministic) in `llm_{domain}_trajectory_handler.py` / `{domain}_image_trajectory_handler.py`. If its frames are rendered rather than shipped, add a `FrameRenderer` to `src/trace_generation/renderer_registry.py`.

### Frame rendering (`src/trace_generation/frame_renderer.py`)
```python
class FrameRenderer(Protocol):
    def render(self, state: TraceState, *, step: int, action: Optional[str]) -> Image.Image: ...
    def frame_key(self, state: TraceState, *, step: int, action: Optional[str]) -> Hashable: ...
    def describe(self) -> Dict[str, Any]: ...

class RenderedSource(TraceSource):   # wraps any TraceSource; steps() carry frame_before/frame_after
```
- `frame_key` is the cache key: equal keys never render twice. A renderer whose image depends on the state alone returns `state_key(state)`.
- `PDDLGymRenderer(render_fn, GymSchema)` primes block colours in sorted name order (the map `LLMBlocksFluentClassifier` hardcodes); `VisualizerRenderer.use_problem(pddl)` takes the visualizer's declared object order. Both are what makes a re-render reproduce stored frames; see `docs/image-experiments-week1-plan.md` A7.

### Masking Strategy
```python
# src/observation_degradation/masking/masking_strategies.py
class MaskingStrategy(ABC):
    @abstractmethod
    def mask(self, predicates: set[GroundedPredicate], *args, **kwargs)
        -> Tuple[set[GroundedPredicate], set[GroundedPredicate]]: ...
```
- Returns `(masked, unmasked)`. Always a tuple — don't change the contract.

### Noising Strategy
```python
# src/observation_degradation/noising/noising_strategies.py
class NoisingStrategy(ABC):
    @abstractmethod
    def noise(self, predicates: Set[GroundedPredicate], *args, **kwargs) -> Set[GroundedPredicate]: ...
```
- Returns the subset of predicates whose polarity should be flipped. Does **not** mutate — caller uses `flip_fluent_in_state` from `utils/pddl_state.py`.
- Pass only unmasked predicates; the strategy has no masking awareness.

### Trace Source
```python
# src/trace_generation/sources.py
class TraceSource(ABC):
    @property
    @abstractmethod
    def domain_name(self) -> str: ...
    @property
    @abstractmethod
    def objects(self) -> Tuple[str, ...]: ...
    @abstractmethod
    def steps(self) -> Iterator[TraceStep]: ...
    @abstractmethod
    def describe(self) -> Dict[str, Any]: ...
```
- Yields a homogeneous `TraceStep` stream. The cutter and emitter never branch on where the trace came from.
- Concrete sources: `ProblemWalkSource` (planner / random / mixed via `unified_planning`) and `TrajectorySource` (replay a `.trajectory` + its problem `.pddl`).
- Symbolic output only. Images stay the existing trajectory-handler pipeline.

---

## Modularity & Code Reuse Rules

These rules are non-negotiable. Before writing any new code:

### 1. Search `src/utils/` first
Every utility function that is not domain-specific belongs in `src/utils/`. Before writing a helper, check:

| File | What it provides |
|---|---|
| `utils/containers.py` | `to_list`, `serialize`, `group_objects_by_key`, `sort_objects_numerically`, `shrink_whitespaces` |
| `utils/pddl_state.py` | `get_state_grounded_predicates`, `get_state_unmasked_predicates`, `get_state_masked_predicates`, `find_predicate_negation`, `state_positive_set`, `compare_states`, `compare_observations`, `observations_equal`, `copy_state`, `copy_observation`, `copy_observation_linked`, `flip_fluent_in_state`, `normalize_predicate_types_in_state`, `ground_observation_completely`, `ground_all_predicates_in_state`, `ground_all_states_in_observation`, `get_all_possible_groundings`, `get_all_possible_groundings_for_domain` |
| `utils/pddl_gym.py` | `set_problem_by_name`, `ground_action`, `parse_gym_to_pddl_literal`, `parse_gym_to_pddl_ground_action`, `multi_replace_predicate`, `translate_pddlgym_state_to_image_predicates`, `extract_objects_from_pddlgym_state`, `translate_problem_pddl_text` |
| `utils/pddl_trajectory.py` | `parse_trajectory_with_declared_types` (parse a `.trajectory` with the problem's declared object types; without a problem the parser infers types from the init state and can mistype an object, and `complete_object_table` then adds objects first mentioned in a later state), `build_trajectory_file`, `export_gt_trajectory`, `observation_to_trajectory_file`, `ensure_trajectory_json`, `extract_actions_from_trajectory_json`, `propagate_frame_axioms_in_trajectory`, `propagate_frame_axioms_in_memory`, `propagate_frame_axioms_selective`, `inject_gt_states_by_percentage` |
| `utils/trajectory_json_converter.py` | `convert_trajectory_to_json` — `.trajectory` + `.pddl` → `_trajectory.json` |
| `utils/masking.py` | `mask_state`, `mask_observation`, `mask_observations`, `save_masking_info`, `load_masking_info`, `load_masked_observation` |
| `utils/visualize.py` | `draw_objects`, `to_int_rgb`, `find_exact_rgb_color_mask`, `load_image`, `encode_image_to_base64` |
| `utils/time.py` | `create_experiment_timestamp` |
| `utils/config.py` | `load_config` with project-relative path resolution |
| `utils/pddl_naming.py` | `canonical`, `spelling_map`, `rewrite_symbols` — hyphen vs underscore PDDL identifier dialects |
| `utils/prompt_cache.py` | `prompt_cache_key` — stable LLM prompt-prefix routing key (`"<task>_<12 hex>"`) |
| `utils/atomic_json.py` | `write_json_atomic`, `read_json_or_none` — crash- and concurrency-safe JSON (temp file per process and thread + rename; truncated files read as absent) |
| `utils/torch_device.py` | `resolve_device`, `device_available` — the one torch device rule for the imaged runners: autodetect cuda-else-cpu (mps only when asked), and a requested device the host lacks raises |
| `utils/file_hash.py` | `file_sha256` — content hash of a file |
| `utils/gt_setup.py` | `GtSetup` (`none` / `init` / `final` / `init_final`) — which endpoint states of a training trajectory are given as ground truth: `state_indices`, `gives_init`, `gives_final`, `name_suffix`, `parse` |
| `utils/corpus_layout.py` | `POOL_SUBPATH`, `IMAGE_POOL_SUBPATH`, `IMAGE_POOL_NORMALIZED_SUBPATH`, `GT_SUBPATH`, `CLASSIFICATION_CACHE_SUBPATH`, `FRAME_GLOB`, `frames_dir`, `pool_problem_dirs`, `problem_files`, `corpus_root` — the three pools of a corpus, where an image folder's frames are, the order fold splits index a pool's problems in, and the corpus a pool folder belongs to |

`utils/pddl.py` is a re-export hub for backward compatibility — prefer importing from the specific module directly.

### 2. Do not duplicate per-domain logic
If two domain implementations share logic, extract it:
- Shared logic between domains → `src/utils/`
- Shared logic within a module family (e.g., all LLM classifiers) → a base class or mixin in that module

### 3. Compose, don't inherit deeply
The codebase uses **mixin composition** deliberately (e.g., `NoisyPisamLearner(NoisyLearnerMixin, PISAMLearner)`). Prefer this over deep inheritance chains. A new variant = a new mixin or a new concrete class combining existing pieces.

### 4. One responsibility per function
- Functions must do one thing. If a function both loads data **and** transforms it, split it.
- Keep functions short enough to read in one screen. If a function exceeds ~40 lines, consider splitting.

### 5. Don't add new module-level state
Avoid global variables and module-level mutable state. Pass config/dependencies explicitly via `__init__` parameters.

---

## Coding Standards

- **Type hints on all function signatures** — including return types.
- **Docstrings on all public methods** — one-line minimum, use Google style for complex ones.
- **Docstrings and comments state *what*, never *why we chose it*** — no design rationale, no rejected alternatives, no "this is deliberate because…", no justification narratives. A comment explains non-obvious behaviour in one line, or it does not exist. Rationale belongs in the commit message or `docs/`, not in `.py` files.
- **No silent `except` blocks** — always log or re-raise. Never `except: pass`.
- **Prefer `Path` over `str` for file paths** — use `pathlib.Path` throughout; convert at I/O boundaries only.
- **Enums over magic strings** — `PredicateTruthValue`, `MaskingType`, `NegativePreconditionPolicy` are the pattern. New categorical values → new `Enum`.
- **Config via `config.yaml`** — no hardcoded paths or magic numbers in source code. Load via `src/utils/config.py`.
- **No global state** — avoid module-level mutable variables.

---

## Adding a New Domain

Checklist when adding support for a new planning domain:

1. `src/domains/{domain}/` — PDDL domain file + `problems/problemN/` folders (each with `{problem}.pddl`; external domains also ship `state_*.png` + GT `.trajectory`)
2. `src/object_detection/{domain}_object_detector.py` or `llm_{domain}_object_detector.py`
3. `src/fluent_classification/{domain}_fluent_classifier.py` or `llm_{domain}_fluent_classifier.py`
4. `src/trajectory_handlers/llm_{domain}_trajectory_handler.py` → `LLMExternalImageTrajectoryHandler`; set `detector_class` / `classifier_class`; override `_rename_ground_action` or `_pre_init_hook` as needed
   - Rendered frames: a `FrameRenderer` in `src/trace_generation/` registered in `renderer_registry.py`
5. `src/llms/domains/{domain}/` — constants, prompts, ground-truth files (if LLM-based)
6. `config.yaml` — add domain entry with problem paths and parameters
7. `benchmark/data/{domain}/` — trajectory data directory
8. Add an entry to `_DOMAIN_REGISTRY` in `benchmark/data_generator.py` and a matching key in `config.yaml`

Do **not** duplicate inference, masking, or trajectory-file logic — inherit from the handler hierarchy. Only implement `init_visual_components` (or LLM class attrs) and domain-specific hooks.

---

## Key Architectural Patterns

- **Template Method** — base classes define the pipeline; subclasses fill in domain-specific steps via hooks.
- **Handler Layering** — `ImageTrajectoryHandler` (inference) ← `ExternalImageTrajectoryHandler` (reads a problem folder) ← domain concrete class. LLM domains add `LLMVisualComponentsMixin` via multiple inheritance. Producing the folder is `src/trace_generation`'s job.
- **Mixin Composition** — noise handling (`NoisyLearnerMixin`) and LLM wiring (`LLMVisualComponentsMixin`) are mixins, not deep subclass chains.
- **Strategy** — masking via `MaskingStrategy`; noising via `NoisingStrategy`; per-window frame classification via `FrameClassifier`; trace generation via `TraceSource`. Algorithm selection via `benchmark/algorithms.py` (`cdps` / `cdps_anchored` / `pisam_milp_single_round` / `pisam_milp_loop` + baseline keys from `benchmark/baselines/`).
- **Trace pipeline** — `TraceSource` → `cutter.cut` → `emitter.emit_window`, composed only in `corpus.generate_corpus`. A new walk/replay backend is a new `TraceSource`; rendering is `RenderedSource` around any of them with a `FrameRenderer`; cutting and emission stay shared.
- **DataSource** — `ImageDataSource` vs `SimulatedDataSource` in `benchmark/experiment_running_helpers/data_source.py` decouple observation preparation from fold execution. Each reads its own pool of the data dir (`src/utils/corpus_layout.py`): an image run `training/image_trajectories/` (pddl, GT json, frames, inferred `.trajectory` + `.masking_info`; normalized to `training/image_trajectories_normalized/`, frames excluded), a simulated run `training/trajectories/` (pddl, plan, GT json) plus `gt_trajectories/`. Neither reads across. `scripts/migrate_image_pool.py` moved the existing corpora to this layout.
- **CDPSConfig** — immutable dataclass in `conflict_search_config.py` bundles search *shape* (`search_mode`, `node_choosing_strategy`, `conflict_group_strategy`, `fluent_branch_mode`, patch costs/weights, `negative_precondition_policy`, `seed`); runtime timeout and `gt_states_by_obs` are passed separately to `ConflictDrivenPatchSearchBase.run`.
- **GT-aware CDPS** — search always respects `gt_states_by_obs` (init state is GT; never fluent-patch GT states; reject GT-refuted model constraints). The anchored variant (`cdps_anchored`) differs in **data prep** (also inject final state as GT via `trajectory_utils` / `inject_gt_states_by_percentage(..., anchor_final=True)`), not search shape.
- **Predictive test states (S_test)** — `benchmark/evaluation/test_states_generator.py` writes one `test_states.json` per fold (AMLGym literal format: `{problem.pddl: [["(p a b)", ...], ...]}`) and, beside it, `test_states_info.json` (rule, seed, walk parameters, per-problem walk and state counts). `TestStatesRule`: `plan_only` (the code default, and the rule of every file without a `test_states_info.json` — `recorded_rule`) drops a walk under `traj_len_min` states and abandons a problem whose dropped walks repeat their length, so a problem with a short plan yields no state; `min_distinct` continues a walk past the goal with random actions until it has visited `traj_len_min` distinct states and keeps every walk (`walk_problem(min_distinct_states=...)`), abandoning a problem only after three consecutive walks in which the planner found no plan (`on_no_plan`). A run gets `min_distinct` only when its config names it: `shared.test_states_rule` (forwarded by `benchmark_runner` and by `scripts/cluster/make_manifest.py`) / `experiment_runner --test-states-rule` / `FoldPlan.test_states_rule`; `run_config.yaml` and the three image run configs name it. The rule is recorded in `run_params.json` (an older file reads as `plan_only`), so a resume under another rule aborts, and an existing `test_states.json` generated under another rule raises instead of being reused. `predictive_metrics.evaluate_predictive_power` records `pred_undefined_reason`: `no_test_states` (no test problem of the fold has a state — a property of the fold, the same for every arm), `no_simulator` (states exist, no simulator could be built), `no_applicable_operator`, `predictive_power_failed`. The dashboard scores an undefined row 0; `no_test_states_folds: zero|exclude` in `dashboard_config.yaml` (absent = `zero`; the checked-in configs set `exclude`) decides whether a fold without test states is a 0 or is left out of the fold values (`build_dashboard.instance_lacks_test_states`, which also recognises rows written before the reason existed: `no_simulator` beside an empty `test_states.json`), and either way the curve is captioned with the number of such folds. Before/after counts for the small image corpora: `docs/test-states-coverage.md`.
- **Result schema** — per-cell results live in `testing/.../fold_result.json`; `collect_results.py` + `result_schema.py` flatten them for reports (no per-experiment CSVs).
- **Resume** — `resume.py` skips completed folds and aborts on `run_params` mismatch when `resume: true` in `run_config.yaml`.
- **Backfill** — `backfill_baseline.py` and `backfill_cdps.py` retrofit algorithm rows into existing cells using frozen `original_observations/` (shared helpers in `backfill_common.py`), without regenerating data.
- **Cluster orchestration** — `scripts/cluster/` expands `run_config.yaml` into SLURM array jobs (`make_manifest.py` → `run_cell.sbatch` / `run_fold.sbatch` + `submit.sh`). `scripts/cluster_large/` is a separate tree for the large-corpora sweep (`benchmark/run_config_large.yaml`); it does not share files with `scripts/cluster/`.
- **Factory** — LLM vendor/model selection via `ImageLLMBackendFactory.create(vendor, model_type)`; config loaded from `config.yaml` (`vendor` is a config block; its `api` field picks the client, `base_url` redirects it).
- **Domain assets** — ROSAME Convertor/DL vocabularies are generated from `src/domains/*.pddl` via `src/milp/domain_assets.py`, never maintained by hand in `vendor/`. Static specs (`planning_structs/specs/`, `vendor/pddl/`) are checked in; per-fold `domain_model.json` / `objects.json` are written at run time.
- **Closed-World Assumption** — when a fluent is absent from a state, it is assumed false. `UNCERTAIN` breaks this assumption and triggers masking.
- **Frame-Axiom Propagation** — unmasked fluents are propagated across states using frame axioms before trajectory files are written (`utils/pddl_trajectory.py`).
- **GT setup of an image run** — `shared.gt_setup` (`src/utils/gt_setup.py`) names the endpoint states that are ground truth, and every arm fixes the same ones. Fold preparation writes exactly those states from `gt_trajectories/` at `gt_rate` 0 and lists them in the `.gt_indices` sidecar; a pool holds one setup (a `.gt_setup` marker beside the prepared files makes another raise), so each setup runs on its own corpus copy (`stage_image_corpus.py --with-inferred`) as its own experiment (`...__setup=<s>`). NPI-SAM: `pisam_milp.gt_anchoring` must fix the setup's states (`experiment_runner.MILP_ANCHORING_BY_SETUP`; `GtAnchoring.GT_STATES_ONLY` fixes exactly the listed states, which is what `final` needs). `rosame_milp_24`, `rosame_i_24`, `rosame_i_milp_24` take `gt_setup` (`benchmark/baselines/setup_option.py`; an unfixed final anchor of a pixel arm is the VLM's labelling of the last frame); the ICAPS-26 arms run under `init_final` only. `backfill_baseline.py` reads the setup from the experiment's `run_params.json` (an image experiment without one is `init`) or `--gt-setup` (`legacy` forwards none). Row labels do not carry the setup; the experiment does.
- **Initial state of a prepared image trajectory** — fold preparation at `gt_rate` 0 writes state 0 from `gt_trajectories/` (`trajectory_utils.pregenerate_all_gt_frame_axiom_files`), whichever example protocol classified the frames; a selected training problem with no prepared trajectory raises (`prepare_fold_trajectories`).

---

## Experiments & Benchmarking

- Entry points:
  - `benchmark/benchmark_runner.py` — config-driven batch runner (`benchmark/run_config.yaml`); delegates each cell to `experiment_runner`
  - `benchmark/experiment_runner.py` — single experiment (one domain, one data source); `--algorithms cdps rosame_24` (default)
  - `benchmark/data_generator.py` — one generation path over `src/trace_generation/` via `_DOMAIN_REGISTRY`: `--gen-mode trace` (cut one trace; `--render` wraps the source in the domain's renderer) / `generate` (random walk + render + inference, a thin alias) / `predefined` (one walk per pre-authored problem, or a copy of the shipped folder for depot/gripper, then inference). `run_inference()` is the external-style VLM step every mode ends with
  - `benchmark/generate_sokoban_corpus.py` — a symbolic Sokoban corpus, one Fast Downward walk per random puzzle, one object universe (`--size/--num-boxes/--num-walls/--num-layouts/--length-min/--length-max/--min-pushes/--num-problems/--workers`)
  - `benchmark/render_corpus.py` — resumable, idempotent rendering of an existing corpus's image pool (`--chunk/--num-chunks` for the SLURM array `scripts/cluster_large/render_corpus.sbatch`; depot/gripper locally via `scripts/cluster_large/render_local.sh`); `benchmark/render_gate.py` + `test_render_gate.py` — the pixel-diff gate against stored frames
  - `benchmark/generate_gt_trajectories.py` — GT backfill/validation CLI (`gt_builder.py`)
  - `benchmark/infer_image_subset.py` — VLM inference over a chosen subset of an existing image pool, in place and resumable (a folder holding its `.masking_info` is skipped): the first N of every fold's training order (`fold_training_subset`, built on `run_fold.cv_split` + `run_fold.select_training_pool`, the rule a cell's training set is drawn by), `--problems-file`, or `--all`. Appends one row per problem to `<corpus>/inference_usage.jsonl` (frames, wall seconds, calls, prompt / cached / completion tokens, request seconds, realised mask and flip rates); `--summary --price-input/--price-cached/--price-output` prices the log. The `image_inference` block of `config.yaml` (`data_generator.InferenceOptions`; `classification_cache: true`, `skip_frames_of_gt_setup: init_final`) or `--classification-cache on|off` / `--skip-gt-frames <setup>` switch the per-image cache and the unclassified endpoint frames on; `run_inference` reads the same block. A row then also holds `classification_cache_hits` / `classification_cache_misses` (`calls` stays the requests sent) and `unclassified_gt_setup`, and its mask and flip rates leave the unclassified states out (`realised_rates(..., uncounted_setup)`)
  - `benchmark/stage_image_corpus.py` — a fresh corpus from an existing one: frames, problem files and the clean GT, no inferred files (`--exclude` leaves problems out), so the same frames can be classified under another example protocol
  - `benchmark/freeze_image_folds.py` — the setup pass of an image run: prepares a domain's pool once and writes every cell's `fold_info.json`, `domain_reference.pddl`, `original_observations/` and (`--test-states`) each fold's S_test under `benchmark/running_results_image_src/<domain>/<experiment>/`. The pixel arms read that tree through `backfill_baseline.py`, and same-domain fold jobs then never prepare the shared pool concurrently. Configs: `benchmark/run_config_small_image.yaml`, `run_config_small_image_n9.yaml` (depot, gripper), `run_config_large_image.yaml` (100 training trajectories on the large corpora)
  - `benchmark/backfill_realised_corruption.py` — write each image cell's realised corruption (`realised_mask_rate`, `realised_flip_rate`, `flip_persistence`, `n_atoms`, the `realised_corruption` block with frame 0 apart from frames 1..T) into its `fold_info.json`, measured from `original_observations/` against the corpus `gt_trajectories/` (`experiment_running_helpers/fold_corruption.py`, which `run_fold` also calls for every new image fold through `ImageDataSource.gt_lookup`); `--from-dashboard-config` takes the cells from the dashboard's image section, `--data-dir` names a corpus that moved. The dashboard's image section reads these rates (`build_dashboard.image_corruption_summary`); it has no nominal `noise_ratio` to derive them from
  - `benchmark/simulated_version/run_simulated_experiment.py` — standalone simulated runs
  - `benchmark/backfill_baseline.py` — retrofit baseline results into existing cells (`original_observations/`, loose or packed → learn → evaluate → merge into `fold_result.json`); supports `--workers N` for parallel cells. `--out-root` writes rows, models and work files to a mirrored tree (`<out-root>/<domain>/<experiment>/testing/<cell>/`) and only reads the source; cluster template `scripts/cluster_large/baseline_out_root_fold.sbatch` (arms in `$VIP_BL_BASELINES`)
  - Symbolic ROSAME training dynamics are config, never a checkout: `shared.batch_size` (0 = one step per trace, 128 = ICAPS-24's DataLoader), `shared.normalize_base_loss` (ROSAME+MILP arms only) and `shared.rosame_seed` in `run_config.yaml`, mirrored by `backfill_baseline.py --batch-size / --normalize-base-loss / --rosame-seed`; each cell's `run_params.json` records them under `baseline_params`, and every symbolic ROSAME row carries them in `algorithm_specific`.
  - ROSAME convergence is config too, and off unless asked for: `shared.rosame_convergence` (`window` / `min_improvement` / `patience` / `min_epochs` → `LossConvergenceRule`), `shared.epochs` (a ceiling once the rule is on), `shared.agreement_stop` (blank = agreement is recorded, never a stop rule) and `shared.train_per_trajectory: false` (the per-trajectory schedule has no single loss curve, so the rule does not apply to it). `run_config_large.yaml` sets all four; runner defaults are the legacy behaviour (rule off, `agreement_stop` 1.0, 100 epochs), so small-data rows stay reproducible and `run_params()` gains keys only when the rule is on. With the rule on an arm emits its best-loss checkpoint, enforces the fold's `timeout_seconds`, and writes its per-epoch loss to `<fold>/rosame_training/<arm>.json`, which `evaluation/cfm/convergence.py` reads in preference to snapshots — so a large sweep needs no `snapshot_interval`. Mirrored by `backfill_baseline.py --rosame-convergence '<json>' / --agreement-stop / --epochs / --no-train-per-trajectory`. The ROSAME+MILP arms also take `--mip-traces` and `--goal-mode gt|none` there: `none` leaves each trace's final state free in the MILP (only the initial state is fixed) and labels the row `<arm>__goal=none`. `--milp-gt-anchoring none` frees the initial state as well (`<arm>__gt=none` with both). `--mip-time-limit <s>` sets one solve's cap (always also bounded by the fold's remaining budget); other than the default 60 the row gains `__solve=<s>`. `--staged-root <backfill_nogt_s0 tree>` makes every baseline learn from that tree's no-clean-state observations (`observations_noisy_s0`, loose or packed) instead of the frozen ones and suffixes each row `__s0=noisy`; it requires `--out-root`. Plan and status: `docs/rosame-training-convergence-fix.md`.
  - `benchmark/backfill_baseline.py --resize N|H,W|native|icaps24|icaps26` sets the pixel arms' image size: `N` shorter edge, `H,W` forced, `native` original size, and `icaps24` / `icaps26` (`AuthorResize` in `benchmark/algorithm_adapters/rosame_i_runner.py`) the two papers' own preparation — `ToTensor` then `Resize(64)` (shorter edge, aspect kept) or `Resize((64, 64))` bilinear (`TraceResize` of the ICAPS-26 code) on the `[0, 1]` tensor, antialiased; `test_author_resize.py` compares them with the vendored `TraceResize` on real frames. The row label carries `__res=<tag>` (`icaps24-64`, `icaps26-64x64`), and the ICAPS-26 runners add `__bs=<n>` beside a paper's form even at the default 128.
  - `benchmark/backfill_baseline.py` also carries `--epochs` / `--n-seeds` / `--device` / `--ignore-budget`, forwarded only to the runners whose `__init__` accepts them (the pixel arms default to one seed per budget; `--device` names a torch device and fails at start-up when the host lacks it, via `src/utils/torch_device.py`; the 26 arms enforce the fold's wall clock inside their training loop and record `stop_reason`, `empty_schema_fraction` and `degenerate` per row); `--epochs 5000 --ignore-budget` is gate 7's budget-control cell, run outside the timeout.
- `benchmark/backfill_cdps.py` — retrofit `cdps_anchored` / `pisam_milp_single_round` / `pisam_milp_loop` into existing cells via the same frozen-observation path (`backfill_common.py`); MILP knobs from `--milp-config`
  - `benchmark/backfill_nogt_s0.py` — the unanchored `pisam_milp_*` arms (`gt_anchoring` forced to `none`) on existing simulated cells whose observations are staged with no clean state (`leading_state_corruption.py`). Reads the source experiment, writes only under `--out-root` (default `benchmark/running_results_nogt_s0/`, mirroring `<domain>/<experiment>/testing/<cell>/`), rows labelled `...__gt=none__s0=noisy...`; `--prepare-only` stages without learning. Cluster template: `scripts/cluster_large/nogt_s0_fold.sbatch` (one task per `fold_manifest.csv` row; `pack_nogt_instances` in `pack_fold.sh` packs its output)
  - `benchmark/backfill_anchored_solve_cap.py` — the anchored `pisam_milp_loop` arm (`gt_anchoring` forced to `init_only`) with one MILP solve capped at `--solve-time-limit` seconds, on existing cells' frozen observations, unchanged. Reads the source experiment, writes only under `--out-root` (default `benchmark/running_results_anchored_solve60/`, mirroring `<domain>/<experiment>/testing/<cell>/`), rows labelled `...__solve=<n>`. Cluster template: `scripts/cluster_large/anchored_cap_fold.sbatch` (one task per manifest row; a row whose fold is `all` runs every fold, as `anchored_small_cell_manifest.csv` does for the small corpora)
  - `benchmark/repair_solving_metrics.py` — re-score only the solving fields of records whose four planning outcomes are all zero (written before `planning_copy.py`), from the models on disk: `fold_result.json` rows and every `all_solutions_metrics.json` entry. `--dry-run` counts; never run it while a backfill writes the same cells
  - `benchmark/repair_predictive_metrics.py` — score only the predictive fields of `fold_result.json` rows that were never scored (every `pred_*` value empty and no `pred_undefined_reason`, which is what a row evaluated without its fold's test states holds), from the models on disk against the cell's own test states. `--models-from <experiment>` takes a model a cell lacks from the same-named cell of another experiment, only when that row is the same run (equal `learning_time_seconds`); `--data-dir` names the local corpus when `run_params.json` records the cluster's path. `--dry-run` counts; never run it while a backfill writes the same cells
  - `benchmark/rescore_predictive_metrics.py` — score existing experiments' models on test states generated under another `TestStatesRule`: per fold it generates S_test afresh (`--test-states-rule`, default `min_distinct`, the fold's own seed) and recomputes the predictive fields of every `fold_result.json` row from the model under its cell; no other field changes. Reads the source experiment and writes only a mirrored tree under `--out-root` (`<domain>/<experiment>/testing/…` with each cell's `fold_info.json`, `domain_reference.pddl`, new `fold_result.json`, the fold's `predictive_power_test_states/`, and a `rescore_info.json` per experiment). A row whose model is not on disk is left unscored (no value, no reason). `--data-dir` as for the repair tools
  - `benchmark/merge_result_roots.py` — merge the rows a config selects from mirrored result roots (`benchmark/running_results_<suffix>/`, the `--out-root` trees pulled from the cluster) into the main tree, replacing a row with the same label and copying the label-named artifacts (`learned_domain_<label>.pddl`, `baseline_models/<label>/`, `rosame_training/<arm>.json` stored as `<label>.json`, a `pisam_milp_*` work dir's top-level JSON logs); writes `merge_provenance.json` per cell; refuses a cell whose `fold_info.json` differs. Config `benchmark/paper_result_sources.yaml`: `sources` in merge order (rechecks last, so they replace) and `paper_arms`, the label per (arm, MILP, GT, corpus) the paper reads. `--dry-run` counts
  - `benchmark/migrate_arm_names.py` — rewrite superseded algorithm labels in a result tree (`cdps_milp` → `pisam_milp`, `ROSAME` → `ROSAME_24`) and purge retired arms
  - `scripts/cluster/` — SLURM cluster launch: `make_manifest.py` + `submit.sh` + cell/fold sbatch scripts
  - `scripts/cluster_large/` — large-corpora SLURM launch off `benchmark/run_config_large.yaml` (separate from `scripts/cluster/`)
  - `scripts/cluster_image/` — the image experiments on the cluster: `deploy_image_experiments.sh` (pinned commit + the corpora the manifests name), `freeze_folds.sbatch`, `symbolic_fold.sbatch` (one task per domain and fold through `benchmark_runner --only-fold`), `pixel_fold.sbatch` (the pixel arms on GPU), `make_image_manifests.py`; launch order in its README
- Algorithms: `benchmark/algorithms.py` — `cdps` (init GT), `cdps_anchored` (init+final GT via data prep), `pisam_milp_single_round` (one CP-SAT solve + PI-SAM), `pisam_milp_loop` (repeated subset solves, keep best V), plus baseline keys from `benchmark/baselines/BASELINE_REGISTRY` (`rosame_24`, `rosame_i_24`, `rosame_i_26`, `rosame_i_milp_24`, `rosame_i_milp_26`, `rosame_milp_24`, `rosame_milp_24_tag`, `nolam`, `offlam`). `resolve_algorithms` → `(run_cdps, run_cdps_anchored, run_pisam_milp, run_pisam_milp_loop, baseline_runners)`. Legacy run configs may use `baselines: [rosame_24]` (implies CDPS too). MILP encoding rule-sets are bundled in `src/milp/encoding_config.py` (`MilpEncodingConfig`, presets `upstream()`/`tag()`/`cdps_dialect()`); a new MILP variant = a new preset + a thin runner/driver + one registry entry.
- MILP denoisers (`pisam_milp_single_round` / `pisam_milp_loop`): configured by the `pisam_milp:` block of `run_config.yaml` → `PisamMilpConfig` (validated even when the arm is off). `schema_nonempty: none|pre_and_add|add` switches the encoder's per-schema non-empty constraint on for these arms (the dialect's other two families stay off); a non-default value labels the row `__schema=<rule>`. `benchmark/milp_configs/npisam_schema_nonempty_{large,small}.yaml` are the two sweeps' blocks with it on, for `backfill_anchored_solve_cap.py` / `backfill_nogt_s0.py --milp-config`. The selected algorithm key pins `variant`, so one block can serve both arms. Single-round: `learning_helpers.learn_pisam_milp_single_round()` → `milp_denoiser/single_round.run_single_round()`. Loop: `learn_pisam_milp_loop()` → `milp_denoiser/loop.run_loop()` (sampled subsets, GT-free V selection, `StopRules`). Both dispatched by `run_fold.run_cdps_phase(...)` so they share CDPS's evaluation path. Row labels are arm-suffixed (`pisam_milp_algorithm_name`); artifacts land under `<fold>/pisam_milp_single_round/` or `<fold>/pisam_milp_loop/` in CDPS's shape plus `milp_repair_log.json` / `milp_masked_completion.json` (the loop also writes `milp_loop_rounds.json` / `milp_loop_round_models/`). `repair_cost` was documented as a lower bound on any CDPS conflict-free model's cost — **that check is vacuous and has been retired** (design §7.1a): CDPS may also add model constraints, which the MILP cannot, so its models are not MILP-feasible and the bound does not follow. When comparing repair magnitudes across arms read `net_cost` / `net_fluent_patch_count` (`plan_denoising/patch_accounting.py`), never `cost` — the latter double-charges self-cancelling patch pairs.
- Learning path: `learning_helpers.learn_cdps()` → `CDPSConfig` + `ConflictDrivenPatchSearchPISAM.run(..., gt_states_by_obs=..., timeout_seconds=...)` on masked observations (no `NOISY_PISAM` adapter; SAM-only paths removed). MILP arms: `learn_pisam_milp_single_round()` / `learn_pisam_milp_loop()`. Optional `--events-tracing` / `events_tracing` writes `search_trace.json` per fold via `benchmark/diagnosis/trace_serialization.py`.
- Data lives under `benchmark/data/{domain}/`; experiment outputs under `benchmark/running_results/{domain}/{experiment_name}/`; finished batch manifests under `benchmark/finished_run_configs/<run_name>/`
- Evaluation: `benchmark/evaluation/experiment_report.py` (`fully-detailed-report.xlsx`), `benchmark/evaluation/cfm/cfm_quality_analysis.py`, `cfm_quality_table.py`, `cfm_domain_aggregate.py`, `build_dashboard.py`, `combine_dashboard_reports.py` (reads `dashboard_config.yaml`), `export_dashboard_shared_metrics.py` (cross-domain shared-metrics xlsx from the config's nested `small`/`large` blocks; `--modes simulation|image|simulation-large`), `predictive_metrics.py` + `upenv_compat.py` + `applicable_actions.py` (predictive-power eval; `PreconditionMatcher` finds a state's applicable actions from its facts, and `CompatibleUPEnv` asks the simulator about every ground action only for a problem the matcher does not support), `fold_filter.py`, `trajectory_fluent_confusion.py`, `compare_original_observations.py`, `correlation_analysis.py`, `milp_arm_audit.py` (MILP arm A/B + the design §7.1 bound; source of the numbers in design doc §7.1a/§7.1b), `anytime/` (post-hoc anytime performance profiles: `checkpoints.py` reader → `score.py` GT-free scorer → `curves.py` → `run_anytime.py` CLI)
- Dashboard: the build/refresh/open procedure, `dashboard_config.yaml` semantics and the post-backfill staleness rules live in the `results-dashboard` skill (`.claude/skills/results-dashboard/SKILL.md`)
- Configuration: `config.yaml` at project root; batch runs via `benchmark/run_config.yaml` (`shared` search/resume/algorithm knobs; `simulation` mask/noise grid; `domains` list); large-corpora sweep via `benchmark/run_config_large.yaml`
- Activate environment: `source venv11/bin/activate`

**Supported domains (config keys):** `blocksworld`, `hanoi`, `npuzzle` (rendered by `PDDLGymRenderer`); `depot`, `gripper` (shipped frames, or rendered by `VisualizerRenderer`); `hiking`, `maze` (inference handlers only, no renderer registered). Deterministic blocksworld inference uses `BlocksContourFluentClassifier` + `ColorObjectDetector` via `blocks_image_trajectory_handler.py`.

---

## Git Workflow — Feature Branches

When asked to implement a feature in a new branch:

1. **Default: create a new branch directly** using `git checkout -b <branch-name>` in the working directory and implement the feature there.
2. Only use `git worktree add` if the user **explicitly** asks for a worktree.
3. When done, inform the user of the branch name so they can review or merge.

---

## What Not To Do

- Do not import from `benchmark/` into `src/` — benchmark depends on src, not the reverse.
- Do not add LLM prompt strings outside of `src/llms/domains/{domain}/`.
- Do not write trajectory files manually — use `utils/pddl_trajectory.py`.
- Do not skip the base class when adding a new detector/classifier — the trajectory handler expects the interface.
- Do not hand-edit `src/milp/vendor/planning_structs/specs/` or `vendor/pddl/` — regenerate with `python -m src.milp.domain_assets`.
