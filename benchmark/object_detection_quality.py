"""Object detection quality: the LLM detector's objects against the problem's declared objects.

Runs a domain's ``LLMObjectDetector`` alone, with the VLM call switched on
(``inference_mode=True``), on frame 0 of every problem of an image pool, and
scores the detected objects against the ``(:objects ...)`` of the problem's
``.pddl``. One VLM call per problem. Outputs are stored per domain and a rerun
skips the problems already stored.

    # detect (one call per problem) and store
    python -m benchmark.object_detection_quality detect \
        --corpus blocksworld=benchmark/data/blocksworld/<corpus> \
        --vendor openai --example none

    # tables from the stored outputs, as markdown
    python -m benchmark.object_detection_quality report --vendor openai --example none

``--example none`` sends the target frame alone; ``--example shared`` puts the
domain's held-out ``example_dir`` frame and its object list before it.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from pddl_plus_parser.lisp_parsers import DomainParser, ProblemParser
from pddl_plus_parser.models import Domain

from benchmark.data_generator import _DOMAIN_REGISTRY, _example_dir
from src.fluent_classification.image_llm_backend_factory import ImageLLMBackendFactory
from src.fluent_classification.image_llm_backend_protocol import ImageLLMBackend
from src.object_detection.llm_object_detector import LLMObjectDetector
from src.utils.atomic_json import read_json_or_none, write_json_atomic
from src.utils.config import load_config
from src.utils.corpus_layout import FRAME_GLOB, IMAGE_POOL_SUBPATH, pool_problem_dirs

DEFAULT_RESULTS_ROOT = Path("benchmark") / "object_detection_results"
ROOT_TYPE = "object"

TypedObject = Tuple[str, str]


class ExampleProtocol(str, Enum):
    """What precedes the target frame in the detection request."""

    NONE = "none"
    SHARED = "shared"


class RecordingBackend:
    """An ``ImageLLMBackend`` that keeps the text of its last reply."""

    def __init__(self, backend: ImageLLMBackend) -> None:
        self._backend = backend
        self.temperature = backend.temperature
        self.last_text: str = ""

    def generate_text(self, **kwargs) -> str:
        """Forward the request and remember the reply."""
        self.last_text = self._backend.generate_text(**kwargs)
        return self.last_text

    def usage(self) -> Dict[str, float]:
        """The wrapped backend's usage counters, or an empty dict if it keeps none."""
        usage = getattr(self._backend, "usage", None)
        return dict(usage()) if callable(usage) else {}


@dataclass(frozen=True)
class ProblemScore:
    """One problem's detected objects against its declared objects."""

    correct: List[str]
    missed: List[str]
    invented: List[str]
    mistyped: List[str]
    other_types: List[str]
    n_truth: int
    n_detected: int

    @property
    def exact(self) -> bool:
        """Whether the detected typed objects equal the declared ones."""
        return not (self.missed or self.invented or self.mistyped)


@dataclass
class DomainTotals:
    """Object counts summed over a domain's problems."""

    problems: int = 0
    exact: int = 0
    truth: int = 0
    detected: int = 0
    correct: int = 0
    missed: int = 0
    invented: int = 0
    mistyped: int = 0
    other_types: int = 0
    failed: List[str] = field(default_factory=list)

    @property
    def precision(self) -> Optional[float]:
        """Correct objects over detected objects; ``None`` when nothing was detected."""
        return self.correct / self.detected if self.detected else None

    @property
    def recall(self) -> Optional[float]:
        """Correct objects over declared objects; ``None`` when nothing is declared."""
        return self.correct / self.truth if self.truth else None


# ── Truth and scoring (pure) ─────────────────────────────────────────────

def domain_types(domain: Domain) -> FrozenSet[str]:
    """The domain's declared type names, without the root ``object``."""
    return frozenset(name for name in domain.types if name != ROOT_TYPE)


def declared_objects(problem_file: Path, domain: Domain,
                     image_name_by_pddl_name: Dict[str, str]) -> Set[TypedObject]:
    """The problem's ``(:objects ...)`` as ``(name, type)`` pairs in the detector's naming.

    Args:
        problem_file: The problem ``.pddl``.
        domain: The parsed domain the problem belongs to.
        image_name_by_pddl_name: PDDL object name → the name the detector is
            asked to output (blocksworld colours); a name absent from it is kept.
    """
    problem = ProblemParser(problem_file, domain).parse_problem()
    return {
        (image_name_by_pddl_name.get(name, name), pddl_object.type.name)
        for name, pddl_object in problem.objects.items()
    }


def flatten_detection(type_to_objects: Dict[str, List[str]]) -> Set[TypedObject]:
    """A detector's ``type → names`` output as ``(name, type)`` pairs."""
    return {(name, type_) for type_, names in type_to_objects.items() for name in names}


def score_problem(detected: Set[TypedObject], truth: Set[TypedObject],
                  types: FrozenSet[str]) -> ProblemScore:
    """Compare detected and declared objects over the domain's types.

    A detected object whose type is not a domain type is listed under
    ``other_types`` and counted nowhere else. ``mistyped`` is a declared name
    detected under another domain type; ``missed`` a declared name not detected
    at all; ``invented`` a detected name that is not declared.
    """
    in_vocabulary = {pair for pair in detected if pair[1] in types}
    other = detected - in_vocabulary
    truth_names = {name for name, _ in truth}
    correct = in_vocabulary & truth
    correct_names = {name for name, _ in correct}
    wrong = in_vocabulary - truth
    mistyped = {pair for pair in wrong if pair[0] in truth_names - correct_names}
    invented = {pair for pair in wrong if pair[0] not in truth_names}
    detected_names = {name for name, _ in in_vocabulary}
    missed = {pair for pair in truth if pair[0] not in detected_names}
    return ProblemScore(
        correct=_spell(correct), missed=_spell(missed), invented=_spell(invented),
        mistyped=_spell(mistyped), other_types=_spell(other),
        n_truth=len(truth), n_detected=len(in_vocabulary),
    )


def _spell(pairs: Set[TypedObject]) -> List[str]:
    """``(name, type)`` pairs as sorted ``name:type`` strings."""
    return sorted(f"{name}:{type_}" for name, type_ in pairs)


def _unspell(strings: Sequence[str]) -> Set[TypedObject]:
    """``name:type`` strings back to ``(name, type)`` pairs."""
    return {tuple(s.split(":", 1)) for s in strings}  # type: ignore[misc]


def total_domain(records: Sequence[dict]) -> DomainTotals:
    """Sum a domain's stored problem records into its totals."""
    totals = DomainTotals()
    for record in records:
        if record.get("error"):
            totals.failed.append(record["problem"])
            continue
        score = record["score"]
        totals.problems += 1
        totals.exact += int(not (score["missed"] or score["invented"] or score["mistyped"]))
        totals.truth += score["n_truth"]
        totals.detected += score["n_detected"]
        totals.correct += len(score["correct"])
        totals.missed += len(score["missed"])
        totals.invented += len(score["invented"])
        totals.mistyped += len(score["mistyped"])
        totals.other_types += len(score["other_types"])
    return totals


# ── Detection ────────────────────────────────────────────────────────────

def _natural_key(path: Path) -> List[object]:
    """Sort key ordering problem2 before problem10."""
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path.name)]


def first_frame(problem_dir: Path) -> Path:
    """Frame 0 of an image problem folder."""
    frames = sorted(problem_dir.glob(FRAME_GLOB), key=_natural_key)
    if not frames:
        raise FileNotFoundError(f"No {FRAME_GLOB} in {problem_dir}")
    return frames[0]


def shared_example(detector_class: type, backend: ImageLLMBackend,
                   example_dir: Path) -> List[Tuple[Path, List[str]]]:
    """The held-out example turn: the example folder's frame 0 and its true objects."""
    frame = first_frame(example_dir)
    reference = detector_class(llm_backend=backend, init_state_image_path=frame)
    return [(frame, sorted(reference.fewshot_examples[0][1]))]


def detect_problem(detector_class: type, backend: RecordingBackend, problem_dir: Path,
                   examples: List[Tuple[Path, List[str]]], domain: Domain) -> dict:
    """Run the detector on a problem's frame 0 and score it against the problem file."""
    frame = first_frame(problem_dir)
    detector: LLMObjectDetector = detector_class(
        llm_backend=backend, init_state_image_path=frame, inference_mode=True)
    type_to_objects = detector.detect(str(frame), examples=examples)
    image_name_by_pddl_name = {
        pddl: image for image, pddl in detector.imaged_obj_to_gym_obj_name.items()}
    truth = declared_objects(
        problem_dir / f"{problem_dir.name}.pddl", domain, image_name_by_pddl_name)
    detected = flatten_detection(type_to_objects)
    return {
        "problem": problem_dir.name,
        "frame": frame.name,
        "raw_response": backend.last_text,
        "detected": _spell(detected),
        "truth": _spell(truth),
        "score": asdict(score_problem(detected, truth, domain_types(domain))),
    }


def results_file(results_root: Path, vendor: str, example: ExampleProtocol,
                 domain: str) -> Path:
    """Where a domain's stored detector outputs live for one vendor and protocol."""
    return results_root / f"{vendor}__example={example.value}" / f"{domain}.json"


def run_domain(domain: str, corpus: Path, vendor: str, example: ExampleProtocol,
               results_root: Path) -> Path:
    """Detect and score every problem of a corpus's image pool; resumable.

    Returns:
        The domain's results file.
    """
    registry = _DOMAIN_REGISTRY[domain]
    domain_config = load_config()["domains"][registry["config_key"]]
    pddl_domain = DomainParser(
        Path(domain_config["domain_file"]), partial_parsing=True).parse_domain()
    detector_class = registry["handler_class"].detector_class
    backend = RecordingBackend(
        ImageLLMBackendFactory.create(vendor=vendor, model_type="object_detection"))

    examples: List[Tuple[Path, List[str]]] = []
    if example is ExampleProtocol.SHARED:
        example_dir = _example_dir(domain_config)
        if example_dir is None:
            raise ValueError(f"Domain {domain!r} has no example_dir in config.yaml")
        examples = shared_example(detector_class, backend, example_dir)

    out_file = results_file(results_root, vendor, example, domain)
    stored = read_json_or_none(out_file) or {
        "domain": domain, "corpus": str(corpus), "vendor": vendor,
        "example": example.value, "problems": [],
    }
    done = {record["problem"] for record in stored["problems"] if not record.get("error")}
    stored["problems"] = [r for r in stored["problems"] if r["problem"] in done]

    problem_dirs = sorted(pool_problem_dirs(corpus / IMAGE_POOL_SUBPATH), key=_natural_key)
    for problem_dir in problem_dirs:
        if problem_dir.name in done:
            continue
        try:
            record = detect_problem(detector_class, backend, problem_dir, examples, pddl_domain)
        except Exception as error:  # one failed problem must not lose the others
            print(f"  ✗ {domain}/{problem_dir.name}: {error!r}")
            record = {"problem": problem_dir.name, "error": repr(error)}
        stored["problems"].append(record)
        stored["usage"] = _merged_usage(stored.get("usage", {}), backend)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(out_file, stored)
        print(f"  {domain}/{problem_dir.name}: {record.get('score', record.get('error'))}")
    return out_file


def _merged_usage(previous: Dict[str, float], backend: RecordingBackend) -> Dict[str, float]:
    """Usage of this process's calls, kept beside the usage of earlier runs."""
    return {"earlier_runs": previous.get("earlier_runs", previous.get("this_run", {})),
            "this_run": backend.usage()}


# ── Report ───────────────────────────────────────────────────────────────

def _ratio(value: Optional[float]) -> str:
    """A ratio to three decimals, or a dash when undefined."""
    return "–" if value is None else f"{value:.3f}"


def _cell(items: Sequence[str]) -> str:
    """A list of objects as one table cell."""
    return ", ".join(items) if items else "–"


def domain_table(stored: dict) -> str:
    """A domain's per-problem markdown table."""
    lines = [
        "| Problem | Declared | Detected | Correct | Missed | Invented | Mistyped | Other types | Exact |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for record in sorted(stored["problems"], key=lambda r: _natural_key(Path(r["problem"]))):
        if record.get("error"):
            lines.append(f"| {record['problem']} | call failed: {record['error']} |||||||| ")
            continue
        s = record["score"]
        exact = not (s["missed"] or s["invented"] or s["mistyped"])
        lines.append(
            f"| {record['problem']} | {s['n_truth']} | {s['n_detected']} | {len(s['correct'])} "
            f"| {_cell(s['missed'])} | {_cell(s['invented'])} | {_cell(s['mistyped'])} "
            f"| {_cell(s['other_types'])} | {'yes' if exact else 'no'} |")
    return "\n".join(lines)


def summary_table(stored_by_domain: Dict[str, dict]) -> str:
    """The one-row-per-domain markdown summary."""
    lines = [
        "| Domain | Problems | Declared objects | Detected | Correct | Missed | Invented "
        "| Mistyped | Precision | Recall | Exact problems |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for domain, stored in stored_by_domain.items():
        t = total_domain(stored["problems"])
        lines.append(
            f"| {domain} | {t.problems} | {t.truth} | {t.detected} | {t.correct} | {t.missed} "
            f"| {t.invented} | {t.mistyped} | {_ratio(t.precision)} | {_ratio(t.recall)} "
            f"| {t.exact}/{t.problems} |")
    return "\n".join(lines)


def build_report(results_root: Path, vendor: str, example: ExampleProtocol,
                 domains: Sequence[str]) -> str:
    """Markdown for every domain that has stored outputs: summary, then one table each."""
    stored_by_domain: Dict[str, dict] = {}
    for domain in domains:
        stored = read_json_or_none(results_file(results_root, vendor, example, domain))
        if stored is not None:
            stored_by_domain[domain] = stored
    if not stored_by_domain:
        return f"No stored outputs for vendor={vendor} example={example.value} under {results_root}."
    parts = [f"### Summary (vendor `{vendor}`, example `{example.value}`)", "",
             summary_table(stored_by_domain)]
    for domain, stored in stored_by_domain.items():
        parts += ["", f"### {domain}", "", domain_table(stored)]
    return "\n".join(parts)


# ── CLI ──────────────────────────────────────────────────────────────────

def _parse_corpus(value: str) -> Tuple[str, Path]:
    """A ``domain=path`` argument."""
    domain, separator, path = value.partition("=")
    if not separator or domain not in _DOMAIN_REGISTRY:
        raise argparse.ArgumentTypeError(
            f"expected <domain>=<corpus path> with a domain of {sorted(_DOMAIN_REGISTRY)}, got {value!r}")
    corpus = Path(path)
    if not (corpus / IMAGE_POOL_SUBPATH).is_dir():
        raise argparse.ArgumentTypeError(f"{corpus} has no {IMAGE_POOL_SUBPATH}")
    return domain, corpus


def build_parser() -> argparse.ArgumentParser:
    """The command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("detect", "report"):
        sub = commands.add_parser(name)
        sub.add_argument("--vendor", default="openai",
                         help="A vendor block of config.yaml (openai, vllm_think, ...).")
        sub.add_argument("--example", type=ExampleProtocol, default=ExampleProtocol.NONE,
                         choices=list(ExampleProtocol),
                         help="none: target frame alone; shared: the domain's example_dir first.")
        sub.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
        if name == "detect":
            sub.add_argument("--corpus", type=_parse_corpus, action="append", required=True,
                             metavar="DOMAIN=PATH", help="A corpus to run on; repeatable.")
        else:
            sub.add_argument("--domains", nargs="+", default=sorted(_DOMAIN_REGISTRY))
            sub.add_argument("--out", type=Path, help="Write the markdown here as well.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Run the detector over the named corpora, or print the report of stored outputs."""
    args = build_parser().parse_args(argv)
    if args.command == "detect":
        for domain, corpus in args.corpus:
            print(f"== {domain}: {corpus}")
            run_domain(domain, corpus, args.vendor, args.example, args.results_root)
        return
    report = build_report(args.results_root, args.vendor, args.example, args.domains)
    print(report)
    if args.out:
        args.out.write_text(report + "\n")


if __name__ == "__main__":
    main()
