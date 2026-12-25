"""The applicable ground actions of a state, found by matching preconditions against its facts.

:class:`PreconditionMatcher` gives the actions ``UPSequentialSimulator._is_applicable``
accepts, for problems whose preconditions are conjunctions of (negated) atoms and
(in)equalities and whose effects are unconditional and boolean. Any other problem
raises :class:`UnsupportedProblem` when the matcher is built.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from typing import Any, DefaultDict, Dict, Iterable, Iterator, List, Mapping, Set, Tuple

Fact = Tuple[str, ...]
Facts = Mapping[str, Set[Fact]]
Binding = Dict[str, str]


class UnsupportedProblem(ValueError):
    """The problem has a condition or an effect the matcher does not handle."""


@dataclass(frozen=True)
class _Term:
    """An argument of a condition: a parameter of the action or a fixed object."""

    name: str
    is_parameter: bool

    @classmethod
    def of(cls, expression: Any) -> "_Term":
        if expression.is_parameter_exp():
            return cls(expression.parameter().name, True)
        if expression.is_object_exp():
            return cls(expression.object().name, False)
        raise UnsupportedProblem(f"argument {expression} is neither a parameter nor an object")

    def value(self, binding: Binding) -> str:
        """The object this term stands for under ``binding``."""
        return binding[self.name] if self.is_parameter else self.name


@dataclass(frozen=True)
class _Atom:
    """A lifted atom of a condition."""

    predicate: str
    terms: Tuple[_Term, ...]

    @classmethod
    def of(cls, expression: Any) -> "_Atom":
        return cls(expression.fluent().name, tuple(_Term.of(arg) for arg in expression.args))

    def holds(self, facts: Facts, binding: Binding) -> bool:
        """Whether the atom, fully bound, is a fact."""
        return tuple(term.value(binding) for term in self.terms) in facts.get(self.predicate, ())

    def unbound(self, bound: Iterable[str]) -> Set[str]:
        """The parameters of the atom that are not in ``bound``."""
        return {term.name for term in self.terms if term.is_parameter} - set(bound)


class _Operator:
    """One action schema: its typed parameters and its precondition, split by kind."""

    def __init__(self, problem: Any, action: Any) -> None:
        if getattr(action, "simulated_effect", None) is not None or action.conditional_effects:
            raise UnsupportedProblem(f"{action.name} has a conditional or simulated effect")
        if any(not effect.fluent.type.is_bool_type() for effect in action.effects):
            raise UnsupportedProblem(f"{action.name} has a non-boolean effect")
        self.name = action.name
        self.parameters = [parameter.name for parameter in action.parameters]
        self.pools = {
            parameter.name: [obj.name for obj in problem.objects(parameter.type)]
            for parameter in action.parameters
        }
        self._allowed = {name: set(pool) for name, pool in self.pools.items()}
        self.positive: List[_Atom] = []
        self.negative: List[_Atom] = []
        self.equalities: List[Tuple[_Term, _Term, bool]] = []
        self.never = False
        for condition in action.preconditions:
            self._add(condition)

    def _add(self, condition: Any) -> None:
        """File one precondition under positive, negative or equality."""
        if condition.is_and():
            for part in condition.args:
                self._add(part)
        elif condition.is_bool_constant():
            self.never = self.never or not condition.bool_constant_value()
        elif condition.is_fluent_exp():
            self.positive.append(_Atom.of(condition))
        elif condition.is_equals():
            self.equalities.append((*map(_Term.of, condition.args), True))
        elif condition.is_not() and condition.arg(0).is_fluent_exp():
            self.negative.append(_Atom.of(condition.arg(0)))
        elif condition.is_not() and condition.arg(0).is_equals():
            self.equalities.append((*map(_Term.of, condition.arg(0).args), False))
        else:
            raise UnsupportedProblem(f"precondition {condition} of {self.name}")

    def bindings(self, facts: Facts) -> Iterator[Binding]:
        """Every assignment of the parameters under which the precondition holds."""
        if self.never:
            return
        for partial in self._match_positive(facts):
            free = [name for name in self.parameters if name not in partial]
            for values in product(*(self.pools[name] for name in free)):
                binding = {**partial, **dict(zip(free, values))}
                if (all((a.value(binding) == b.value(binding)) == equal for a, b, equal in self.equalities)
                        and not any(atom.holds(facts, binding) for atom in self.negative)):
                    yield binding

    def _match_positive(self, facts: Facts) -> List[Binding]:
        """The partial assignments that make every positive atom a fact."""
        partials: List[Binding] = [{}]
        bound: Set[str] = set()
        remaining = list(self.positive)
        while remaining and partials:
            atom = min(remaining, key=lambda a: (len(a.unbound(bound)), len(facts.get(a.predicate, ()))))
            remaining.remove(atom)
            if atom.unbound(bound):
                partials = [extended for partial in partials for extended in self._extend(atom, facts, partial)]
                bound |= atom.unbound(())
            else:
                partials = [partial for partial in partials if atom.holds(facts, partial)]
        return partials

    def _extend(self, atom: _Atom, facts: Facts, partial: Binding) -> Iterator[Binding]:
        """``partial`` extended by each fact the atom matches."""
        for fact in facts.get(atom.predicate, ()):
            extended = dict(partial)
            for term, obj in zip(atom.terms, fact):
                if not term.is_parameter:
                    if term.name != obj:
                        break
                elif obj not in self._allowed[term.name] or extended.setdefault(term.name, obj) != obj:
                    break
            else:
                yield extended

    def label(self, binding: Binding) -> str:
        """The ground action as ``(name obj ...)``."""
        return f"({' '.join([self.name, *(binding[name] for name in self.parameters)])})"


class PreconditionMatcher:
    """Finds the applicable actions of the states of one ``unified_planning`` problem."""

    def __init__(self, problem: Any) -> None:
        """Split every precondition of ``problem``.

        Raises:
            UnsupportedProblem: on a condition or effect outside the supported form.
        """
        if getattr(problem, "trajectory_constraints", None):
            raise UnsupportedProblem("the problem has trajectory constraints")
        self._operators = [_Operator(problem, action) for action in problem.actions]
        static = {fluent.name for fluent in problem.get_static_fluents()}
        initial: DefaultDict[str, Set[Fact]] = defaultdict(set)
        for expression, value in problem.initial_values.items():
            if value.is_true():
                initial[expression.fluent().name].add(tuple(str(arg) for arg in expression.args))
        #: The simulator reads a predicate no action changes from the initial state.
        self._static_facts = {name: initial[name] for name in static}

    def applicable_actions(self, positive_literals: Iterable[str]) -> DefaultDict[str, Set[str]]:
        """Action name -> labels of its applicable groundings, in a state given by its true atoms."""
        facts: DefaultDict[str, Set[Fact]] = defaultdict(set)
        for literal in positive_literals:
            name, *arguments = literal[1:-1].split()
            facts[name].add(tuple(arguments))
        facts.update(self._static_facts)

        applicable: DefaultDict[str, Set[str]] = defaultdict(set)
        for operator in self._operators:
            labels = {operator.label(binding) for binding in operator.bindings(facts)}
            if labels:
                applicable[operator.name] = labels
        return applicable
