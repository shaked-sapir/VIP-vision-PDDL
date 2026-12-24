import json
import re
from abc import abstractmethod, ABC
from pathlib import Path
from typing import Any, Callable, Dict

from src.fluent_classification.answer_normalization import AnswerFormat, normalize_answer
from src.fluent_classification.base_fluent_classifier import FluentClassifier, PredicateTruthValue
from src.fluent_classification.image_llm_backend_protocol import ImageLLMBackend
from src.utils.file_hash import file_sha256
from src.utils.prompt_cache import prompt_cache_key
from src.utils.pddl import multi_replace_predicate, translate_pddlgym_state_to_image_predicates


#: The score a stored example fact may already end with.
_STORED_SCORE = re.compile(r"\s*:\s*[0-2]$")

class LLMFluentClassifier(FluentClassifier, ABC):
    system_prompt: str
    result_regex: str
    llm_result_parse_func: Callable

    def __init__(
            self,
            llm_backend: ImageLLMBackend,
            type_to_objects: dict[str, list[str]],
            init_state_image_path: Path,
            temperature: float = None,
            example_dir: Path | None = None,
    ):
        """
        Args:
            example_dir: A folder holding one frame and its ``*_trajectory.json``,
                used as the one-shot example instead of the problem's own frame 0.
                ``None`` keeps the problem's frame 0 as the example.
        """
        self.backend = llm_backend
        self.type_to_objects = type_to_objects
        self.temperature = temperature if temperature is not None else llm_backend.temperature

        # Mapping from objects detected by LLM to their gym instances for predicate back-translation. define in subclass
        self.imaged_obj_to_gym_obj_name = {}
        self.uncertainty_label = 1

        # initiate LLM related attributes
        self.system_prompt = self._get_system_prompt()
        self.result_regex = self._get_result_regex()
        self.llm_result_parse_func = self._parse_llm_predicate_relevance

        # The example's facts come from the trajectory JSON beside its frame:
        # the problem's own frame 0, or the external example folder.
        self.example_dir = Path(example_dir) if example_dir else None
        source_dir = self.example_dir or Path(init_state_image_path).parent
        trajectory_files = list(source_dir.glob("*_trajectory.json"))
        if not trajectory_files:
            raise FileNotFoundError(f"no *_trajectory.json beside the example in {source_dir}")
        self.gt_json_trajectory_path: Path = trajectory_files[0]
        self.example_image_path: Path = self._example_image(Path(init_state_image_path))
        self.gt_json_trajectory = json.loads(self.gt_json_trajectory_path.read_text())
        self.fewshot_examples = []

        self.user_instruction = self._get_user_instruction()

    def _example_image(self, init_state_image_path: Path) -> Path:
        """The frame shown as the example: the external folder's one frame, else frame 0."""
        if self.example_dir is None:
            return init_state_image_path
        frames = sorted(self.example_dir.glob("*.png"))
        if len(frames) != 1:
            raise FileNotFoundError(
                f"an example folder holds exactly one .png frame; {self.example_dir} has {len(frames)}"
            )
        return frames[0]

    @abstractmethod
    def _get_system_prompt(self) -> str:
        """Returns the system prompt for fluent classification, depending on domain."""
        raise NotImplementedError

    @classmethod
    def _get_user_instruction(cls) -> str:
        """Returns the user instruction for fluent classification, depending on domain."""
        return ("Extract facts on this image, based on the example image with its extracted facts, "
                "One predicate per line.")

    @staticmethod
    def _get_result_regex() -> str:
        """Returns the regex pattern to extract predicates from LLM response."""
        # Pattern to match predicate with confidence score
        # Examples: "on(red,blue) 0.9", "ontable(green) 0.8", "clear(cyan) 0.7"
        return r'([a-zA-Z_]+\([a-zA-Z0-9_:,]*\))\s*:\s*([0-9]*\.?[0-9]+)'  # relevance is int 0,1,2; '*' allows nullary preds like handempty()

    @staticmethod
    def _parse_llm_predicate_relevance(predicate_fact: tuple[str, int]) -> tuple[str, int]:
        return predicate_fact[0].replace(" ", ""), int(predicate_fact[1])

    def create_examples_for_few_shot(
            self,
            image_paths: list[Path | str],
            gt_trajectory_indices: list[int],
            gt_trajectory_path: Path
    ) -> list[tuple[Path | str, list[str]]]:
        """
        Creates few-shot examples from the ground-truth trajectory.
        :param image_paths: images to use as examples
        :param gt_trajectory_indices: the corresponding indices in the gt trajectory for each image
        :param gt_trajectory_path: path to the ground-truth trajectory file
        :return: paired list of (image_path, list of predicates) for each example
        """
        # Load steps
        steps = json.loads(Path(gt_trajectory_path).read_text())

        # Build step → literals map
        step_literals = {
            s["step"]: s["current_state"]["literals"]
            for s in steps
        }

        # Build examples compactly
        return [
            (
                img_path,
                self.extract_predicates_from_gt_state(
                    step_literals[idx + 1]
                )
            )
            for img_path, idx in zip(image_paths, gt_trajectory_indices)
        ]

    def extract_facts_once(
            self,
            image_path: Path | str,
            examples: list[tuple[Path | str, list[str]]],
            max_retries: int = 3
    ) -> set[tuple[str, int]]:

        facts = []
        for attempt in range(max_retries):
            text = self.backend.generate_text(
                system_prompt=self.system_prompt,
                user_instruction=self.user_instruction,
                image_path=image_path,
                temperature=self.temperature,
                examples=self._scored_examples(examples),
                cache_key=prompt_cache_key(
                    "fluent_classification", self.system_prompt
                ),
            )

            if self._answer_format() is AnswerFormat.TOLERANT:
                text = normalize_answer(text)
            facts = re.findall(self.result_regex, text)

            if facts:
                # Successfully extracted facts
                break
            else:
                if attempt < max_retries - 1:
                    print(f"  ⚠️  Warning: LLM did not return facts in expected format (attempt {attempt + 1}/{max_retries}), retrying...")
                else:
                    excerpt = " ".join(text.split())[:200]
                    print(f"  ⚠️  Warning: LLM did not return facts in expected format after {max_retries} attempts for image {str(image_path).split('/')[-1]}; last reply: {excerpt!r}")

        return {self.llm_result_parse_func(f) for f in facts}

    def _answer_format(self) -> AnswerFormat:
        """The backend's answer format; ``STRICT`` for a backend that names none."""
        return AnswerFormat(getattr(self.backend, "answer_format", None) or AnswerFormat.STRICT)

    def _scored_examples(
            self, examples: list[tuple[Path | str, list[str]]]
    ) -> list[tuple[Path | str, list[str]]]:
        """Each example's facts as the complete scored list the system prompt asks for.

        An example is stored as the true facts of its frame; the model is asked
        for ``<predicate>: <score>`` over every grounded predicate, so the turn it
        sees scores the true facts 2 and every other predicate of the universe 0.
        A fact outside the universe is kept, scored 2. A stored fact that
        already carries a score (``<predicate>: 2``) is read as its predicate.
        """
        universe = sorted(self._generate_all_possible_predicates())
        rendered = []
        for image, facts in examples:
            true_facts = {_STORED_SCORE.sub("", fact) for fact in facts}
            lines = [f"{p}: {2 if p in true_facts else 0}" for p in universe]
            lines += [f"{p}: 2" for p in sorted(true_facts.difference(universe))]
            rendered.append((image, lines))
        return rendered

    def simulate_relevance_judgement(self, image_path: Path | str,
                                     examples: list[tuple[Path | str, list[str]]]) -> Dict[str, int]:
        predicates = self.extract_facts_once(image_path, examples)
        return {p: rel for p, rel in predicates}

    def extract_predicates_from_gt_state(self, state_index: int = 0) -> list[str]:
        state = self.gt_json_trajectory[state_index]["current_state"]
        fluents = state["literals"]
        return translate_pddlgym_state_to_image_predicates(fluents, self.imaged_obj_to_gym_obj_name)

    @staticmethod
    def fill_missing_predicates_with_uncertainty(relevance_dict: dict[str, int], all_possible_preds: set[str],
                                                 uncertainty_label: int = 1) -> dict[str, int]:
        """
        Fills in any missing predicates with a default relevance score of 1 (uncertain).
        """
        return {pred: relevance_dict.get(pred, uncertainty_label) for pred in all_possible_preds}

    @abstractmethod
    def _generate_all_possible_predicates(self) -> set[str]:
        """
        Abstract method to generate all possible predicates for a specific domain.
        Must be implemented by subclasses with domain-specific logic.
        It uses the self.grounded_objects to generate predicates.

        Returns:
            Set of all possible predicate strings for the domain
        """
        raise NotImplementedError

    @staticmethod
    def _alter_predicate_from_llm_to_problem(predicate: str) -> str:
        return predicate  # by default, no alteration

    def classify(self, image_path: Path | str,
                 examples: list[tuple[Path | str, list[str]]] = None) -> Dict[str, PredicateTruthValue]:
        examples = examples if examples is not None else self.fewshot_examples
        predicates_with_rel_judgement = (
            {
                self._alter_predicate_from_llm_to_problem(pred): rel
                for pred, rel
                in self.simulate_relevance_judgement(image_path, examples).items()
            }
        )

        return self._truth_values(predicates_with_rel_judgement)

    def unobserved(self) -> Dict[str, PredicateTruthValue]:
        """Every predicate of the universe as ``UNCERTAIN``: the state of a frame not classified."""
        return self._truth_values({})

    def cache_identity(self) -> Dict[str, Any]:
        """Everything besides the image that determines what ``classify`` returns."""
        identity = {
            "classifier": f"{type(self).__module__}.{type(self).__qualname__}",
            "model": getattr(self.backend, "model", None),
            "request_extras": getattr(self.backend, "request_extras", None) or {},
            "temperature": self.temperature,
            "system_prompt": self.system_prompt,
            "user_instruction": self.user_instruction,
            "result_regex": self.result_regex,
            "examples": [
                {"image_sha256": file_sha256(image), "answer": answer}
                for image, answer in self._scored_examples(self.fewshot_examples)
            ],
            "type_to_objects": {
                object_type: sorted(names) for object_type, names in (self.type_to_objects or {}).items()
            },
            "universe": sorted(self._generate_all_possible_predicates()),
            "object_names": dict(self.imaged_obj_to_gym_obj_name),
            "uncertainty_label": self.uncertainty_label,
        }
        message_format = getattr(getattr(self.backend, "example_message_format", None), "value", "parts")
        if message_format != "parts":
            identity["example_message_format"] = message_format
        if self._answer_format() is not AnswerFormat.STRICT:
            identity["answer_format"] = self._answer_format().value
        return identity

    def _truth_values(self, predicates_with_rel_judgement: Dict[str, int]) -> Dict[str, PredicateTruthValue]:
        """Relevance scores over the whole universe as truth values, in problem object names."""
        all_possible_predicates = self._generate_all_possible_predicates()
        predicates_with_rel_judgement_with_unk = self.fill_missing_predicates_with_uncertainty(
            predicates_with_rel_judgement, all_possible_predicates, self.uncertainty_label)

        for p in predicates_with_rel_judgement_with_unk:
            if p not in all_possible_predicates:
                pass
                # print(f"⚠️ Warning: Predicate {p} not in all possible predicates.")

        # turn all predicates into their gym object names
        predicates_with_rel_judgement_with_unk = {
            **{ # predicates with arguments
                multi_replace_predicate(p, self.imaged_obj_to_gym_obj_name): rel
                for p, rel in predicates_with_rel_judgement_with_unk.items()
                for obj in self.imaged_obj_to_gym_obj_name.keys() if obj in p
            },
            **{ # argless predicates
                p: rel
                for p, rel in predicates_with_rel_judgement_with_unk.items()
                if all(obj not in p for obj in self.imaged_obj_to_gym_obj_name.keys())
            }
        }

        # Convert relevance scores to PredicateTruthValue
        result = {}
        for predicate, relevance_score in predicates_with_rel_judgement_with_unk.items():
            if relevance_score == 2:
                result[predicate] = PredicateTruthValue.TRUE
            elif relevance_score == 0:
                result[predicate] = PredicateTruthValue.FALSE
            else:
                result[predicate] = PredicateTruthValue.UNCERTAIN
                
        return result
