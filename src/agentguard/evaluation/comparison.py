"""Comparison of an evaluation with a baseline."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from decimal import Decimal
from enum import StrEnum
from fractions import Fraction
from typing import Annotated, Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, PlainSerializer, computed_field

from agentguard.evaluation.results import (
    EvaluatedCase,
    Evaluation,
    EvaluationInfo,
    EvaluatorInfo,
    ScoreOrigin,
)
from agentguard.observability.pricing import format_amount, sum_amounts
from agentguard.testing import CaseStatus, Figures

Number = (
    int
    | float
    | Annotated[Decimal, PlainSerializer(format_amount, str, when_used="json-unless-none")]
)
NonNegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]
_ScoreKey = tuple[str, str]
_Pairs = Sequence[tuple[Any, Any]]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class Verdict(StrEnum):
    """Result of a comparison.

    ``NO_SIGNIFICANT_CHANGE`` means within the tolerance, which is not a
    statistical statement. ``CHANGED`` is a difference of which neither
    direction is better. ``INCOMPARABLE`` means that the facts do not tell.
    """

    IMPROVEMENT = "improvement"
    REGRESSION = "regression"
    NO_SIGNIFICANT_CHANGE = "no_significant_change"
    CHANGED = "changed"
    INCOMPARABLE = "incomparable"


class Direction(StrEnum):
    """Which values of a metric are better."""

    HIGHER = "higher"
    LOWER = "lower"
    NEUTRAL = "neutral"


class Tolerance(_Frozen):
    """The largest deviation that does not count.

    It is ``absolute`` or the share ``relative`` of the baseline, whichever is larger.
    """

    model_config = ConfigDict(extra="forbid")

    absolute: NonNegative = 0.0
    relative: NonNegative = 0.0

    def is_exceeded(self, baseline: Number, delta: Number) -> bool:
        """Tell whether a deviation is larger. Amounts are compared exactly."""
        if isinstance(delta, (Decimal, int)):
            relative = Fraction(str(self.relative)) * abs(Fraction(baseline))
            return abs(Fraction(delta)) > max(Fraction(str(self.absolute)), relative)
        allowed = max(self.absolute, self.relative * abs(float(baseline)))
        # Means of equal values can differ in their last digits.
        return abs(delta) > allowed and not math.isclose(
            abs(delta), allowed, rel_tol=1e-9, abs_tol=1e-9
        )


class Tolerances(_Frozen):
    """The tolerance of each metric.

    By default nothing is tolerated for the pass rate, tool failures, and the
    number of tool calls. Deterministic scores may differ by 0.01 and scores of
    models, which vary, by 0.05. The mean duration may differ by 20 % or 0.1
    seconds, and tokens and cost by 10 %.

    ``scores`` replaces the tolerance for an evaluator, or for one of its
    criteria with the key ``evaluator/criterion``.
    """

    model_config = ConfigDict(extra="forbid")

    pass_rate: Tolerance = Tolerance()
    score: Tolerance = Tolerance(absolute=0.01)
    model_score: Tolerance = Tolerance(absolute=0.05)
    duration_seconds: Tolerance = Tolerance(absolute=0.1, relative=0.2)
    total_tokens: Tolerance = Tolerance(relative=0.1)
    estimated_cost: Tolerance = Tolerance(relative=0.1)
    tool_failure_rate: Tolerance = Tolerance()
    tool_calls: Tolerance = Tolerance()
    scores: dict[str, Tolerance] = Field(default_factory=dict)

    def for_score(self, evaluator: str, criterion: str, origin: ScoreOrigin) -> Tolerance:
        default = self.model_score if origin is ScoreOrigin.MODEL else self.score
        by_evaluator = self.scores.get(evaluator, default)
        return self.scores.get(f"{evaluator}/{criterion}", by_evaluator)


class ComparisonIssueCode(StrEnum):
    """Why two evaluations are not, or not entirely, comparable."""

    DATASET_DIFFERS = "dataset_differs"
    INCOMPLETE_EVALUATION = "incomplete_evaluation"
    EVALUATOR_DIFFERS = "evaluator_differs"
    EVALUATOR_ONLY_IN_BASELINE = "evaluator_only_in_baseline"
    EVALUATOR_ONLY_IN_CURRENT = "evaluator_only_in_current"
    PRICING_DIFFERS = "pricing_differs"


class ComparisonIssue(_Frozen):
    """A difference in what the evaluations measured. ``evaluator`` is set if it is about one."""

    code: ComparisonIssueCode
    message: str
    evaluator: str | None = None


class MetricComparison(_Frozen):
    """One metric of both evaluations over the ``compared`` cases, which know it on both sides.

    ``missing_current`` counts the cases with a value only in the baseline, and
    ``missing_baseline`` those with a value only in the current evaluation. If
    values of the baseline are missing now, the rest can show a regression or a
    change, but neither an improvement nor its absence, because the worst cases
    may be the missing ones. The verdict is then ``incomparable``.

    ``is_conclusive`` is false if the baseline has a value that was not compared.
    ``relative_change`` is ``None`` for a baseline of zero. ``reason`` explains
    an incomparable metric. ``evaluator``, ``criterion``, and ``origin`` exist
    for scores, whose ``name`` is ``evaluator/criterion``.
    """

    name: str
    evaluator: str | None = None
    criterion: str | None = None
    origin: ScoreOrigin | None = None
    direction: Direction
    tolerance: Tolerance
    verdict: Verdict
    baseline: Number | None = None
    current: Number | None = None
    delta: Number | None = None
    relative_change: float | None = None
    compared: int = 0
    missing_baseline: int = 0
    missing_current: int = 0
    is_conclusive: bool
    reason: str | None = None


class CaseComparison(_Frozen):
    """A case with another status or other tool calls, or without a counterpart.

    ``compared`` is false for a case that is missing or defined differently on
    one side. A status is ``None`` if the case is missing. It takes only the evaluators
    into account that are equal in both evaluations. The tool calls are ``None``
    if they are not completely known, and are then not compared.
    """

    case_id: str
    verdict: Verdict
    reason: str
    compared: bool = True
    baseline_status: CaseStatus | None = None
    current_status: CaseStatus | None = None
    baseline_run_id: UUID | None = None
    current_run_id: UUID | None = None
    tools_changed: bool = False
    baseline_tools: tuple[str | None, ...] | None = None
    current_tools: tuple[str | None, ...] | None = None


class Comparison(_Frozen):
    """Differences between a baseline and the current evaluation.

    ``compared_cases`` is the number of identical cases in both. ``cases`` lists
    only those with a difference, sorted by ID.
    """

    baseline: EvaluationInfo
    current: EvaluationInfo
    compared_cases: int
    issues: tuple[ComparisonIssue, ...] = ()
    metrics: tuple[MetricComparison, ...] = ()
    cases: tuple[CaseComparison, ...] = ()

    @computed_field  # type: ignore[prop-decorator]
    @property
    def has_regressions(self) -> bool:
        """Tell whether a metric or a single case is worse, whatever else improved."""
        return any(item.verdict is Verdict.REGRESSION for item in (*self.metrics, *self.cases))

    @computed_field  # type: ignore[prop-decorator]
    @property
    def is_conclusive(self) -> bool:
        """Tell whether everything the baseline knows about the compared cases was compared.

        Both evaluations must be complete and have a case in common that passed
        or failed in both, and no case may have changed to a status that does
        not tell whether it is worse. Otherwise the absence of regressions does not mean that there
        are none.
        """
        return (
            any(metric.name == "pass_rate" and metric.compared for metric in self.metrics)
            and all(metric.is_conclusive for metric in self.metrics)
            and not any(
                case.compared
                and case.verdict is Verdict.INCOMPARABLE
                and case.current_status is not CaseStatus.PASSED
                for case in self.cases
            )
            and all(
                issue.code is not ComparisonIssueCode.INCOMPLETE_EVALUATION for issue in self.issues
            )
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def verdict(self) -> Verdict:
        """Return the regression if there is one, and anything else only if it is conclusive."""
        if self.has_regressions:
            return Verdict.REGRESSION
        if not self.is_conclusive:
            return Verdict.INCOMPARABLE
        verdicts = {item.verdict for item in (*self.metrics, *self.cases)}
        for verdict in (Verdict.IMPROVEMENT, Verdict.CHANGED):
            if verdict in verdicts:
                return verdict
        return Verdict.NO_SIGNIFICANT_CHANGE


def compare_evaluations(
    baseline: Evaluation,
    baseline_cases: Iterable[EvaluatedCase],
    current: Evaluation,
    current_cases: Iterable[EvaluatedCase],
    *,
    tolerances: Tolerances | None = None,
    common_cases_only: bool = False,
) -> Comparison:
    """Compare two evaluations by the cases with the same ID and definition.

    Evaluations of different datasets are not compared, unless
    ``common_cases_only`` limits the comparison to the cases they share. All
    cases of both evaluations must be given, in any order.

    Raises:
        ValueError: If a case ID occurs twice in one evaluation.
    """
    tolerances = tolerances or Tolerances()
    before, after = _by_id(baseline_cases), _by_id(current_cases)
    same_dataset = baseline.info.dataset.fingerprint == current.info.dataset.fingerprint
    evaluators, evaluator_issues = _compare_evaluators(baseline.info, current.info)
    issues = [
        *_compare_scope(baseline, len(before), current, len(after), same_dataset),
        *evaluator_issues,
        *_compare_pricing(baseline.info, current.info),
    ]
    refused = not same_dataset and not common_cases_only
    shared = [
        case_id
        for case_id in sorted(before.keys() & after.keys())
        if not refused and _is_same(before[case_id], after[case_id])
    ]
    old = {case_id: _comparable(case, evaluators) for case_id, case in before.items()}
    new = {case_id: _comparable(case, evaluators) for case_id, case in after.items()}
    return Comparison(
        baseline=baseline.info,
        current=current.info,
        compared_cases=len(shared),
        issues=tuple(issues),
        metrics=(
            *_figure_metrics(
                [(old[case_id], new[case_id]) for case_id in shared],
                baseline.info,
                current.info,
                tolerances,
            ),
            *_score_metrics(
                [(before[case_id], after[case_id]) for case_id in shared],
                (*before.values(), *after.values()),
                evaluators,
                tolerances,
            ),
        ),
        cases=() if refused else tuple(_compare_cases(old, new, set(shared))),
    )


def _by_id(cases: Iterable[EvaluatedCase]) -> dict[str, EvaluatedCase]:
    """Index the cases without the parts that are not compared, which can be large."""
    result: dict[str, EvaluatedCase] = {}
    for case in cases:
        case_id = case.result.case_id
        if case_id in result:
            raise ValueError(f"the case {case_id!r} occurs twice in one evaluation")
        result[case_id] = EvaluatedCase(
            result=case.result.model_copy(update={"checks": ()}),
            scores=tuple(
                score.model_copy(update={"message": "", "details": {}, "model_call": None})
                for score in case.scores
            ),
        )
    return result


def _is_same(old: EvaluatedCase, new: EvaluatedCase) -> bool:
    return old.result.case_fingerprint == new.result.case_fingerprint


def _comparable(case: EvaluatedCase, evaluators: set[str]) -> EvaluatedCase:
    """Return the case as if only the equal evaluators had been used."""
    scores = tuple(score for score in case.scores if score.evaluator in evaluators)
    return case.model_copy(update={"scores": scores})


def _compare_scope(
    baseline: Evaluation, old_cases: int, current: Evaluation, new_cases: int, same_dataset: bool
) -> Iterable[ComparisonIssue]:
    if not same_dataset:
        yield ComparisonIssue(
            code=ComparisonIssueCode.DATASET_DIFFERS,
            message="the evaluations used different datasets",
        )
    for side, evaluation, cases in (
        ("baseline", baseline, old_cases),
        ("current", current, new_cases),
    ):
        if not evaluation.is_complete or cases != evaluation.info.dataset.cases:
            yield ComparisonIssue(
                code=ComparisonIssueCode.INCOMPLETE_EVALUATION,
                message=(
                    f"the {side} evaluation is incomplete: there are results of "
                    f"{cases} of {evaluation.info.dataset.cases} cases"
                ),
            )


def _compare_evaluators(
    baseline: EvaluationInfo, current: EvaluationInfo
) -> tuple[set[str], list[ComparisonIssue]]:
    """Return the names of the evaluators that are equal, and an issue for every other."""
    before, after = _configurations(baseline.evaluators), _configurations(current.evaluators)
    equal, issues = set(), []
    for name in sorted(before.keys() | after.keys()):
        if before.get(name) == after.get(name):
            equal.add(name)
            continue
        if name not in after:
            code = ComparisonIssueCode.EVALUATOR_ONLY_IN_BASELINE
            message = f"the evaluator {name!r} was used only in the baseline"
        elif name not in before:
            code = ComparisonIssueCode.EVALUATOR_ONLY_IN_CURRENT
            message = f"the evaluator {name!r} was not used in the baseline"
        else:
            code = ComparisonIssueCode.EVALUATOR_DIFFERS
            message = f"the evaluator {name!r} has another version or configuration"
        issues.append(ComparisonIssue(code=code, message=message, evaluator=name))
    return equal, issues


def _configurations(evaluators: Iterable[EvaluatorInfo]) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for evaluator in evaluators:
        result.setdefault(evaluator.name, []).append(evaluator.fingerprint)
    return {name: sorted(fingerprints) for name, fingerprints in result.items()}


def _compare_pricing(baseline: EvaluationInfo, current: EvaluationInfo) -> list[ComparisonIssue]:
    if _pricing(baseline) == _pricing(current):
        return []
    return [
        ComparisonIssue(
            code=ComparisonIssueCode.PRICING_DIFFERS,
            message="the costs were estimated with different prices",
        )
    ]


def _pricing(info: EvaluationInfo) -> tuple[str | None, str | None]:
    return info.pricing_fingerprint, info.pricing.currency if info.pricing else None


def _figure_metrics(
    pairs: Sequence[tuple[EvaluatedCase, EvaluatedCase]],
    baseline: EvaluationInfo,
    current: EvaluationInfo,
    tolerances: Tolerances,
) -> Iterable[MetricComparison]:
    def values(read: Callable[[EvaluatedCase], Any]) -> _Pairs:
        return [(read(old), read(new)) for old, new in pairs]

    def figures(read: Callable[[Figures], Any]) -> _Pairs:
        return values(lambda case: read(case.result.figures))

    yield _compare(
        "pass_rate", values(_passed), _mean, Direction.HIGHER, tolerance=tolerances.pass_rate
    )
    yield _compare(
        "duration_seconds",
        figures(lambda item: item.duration_seconds),
        _mean,
        Direction.LOWER,
        tolerance=tolerances.duration_seconds,
    )
    yield _compare(
        "total_tokens",
        figures(lambda item: item.total_tokens),
        sum,
        Direction.LOWER,
        tolerance=tolerances.total_tokens,
    )
    costs = figures(lambda item: item.estimated_cost)
    blocked = None
    if _pricing(baseline) != _pricing(current):
        blocked = "the costs were estimated with different prices"
    elif baseline.pricing_fingerprint is None:
        blocked = "the prices are not known"
    elif len({case.result.figures.currency for pair in pairs for case in pair} - {None}) > 1:
        blocked = "the costs are in different currencies"
    yield _compare(
        "estimated_cost",
        costs,
        sum_amounts,
        Direction.LOWER,
        tolerance=tolerances.estimated_cost,
        blocked=blocked,
    )
    yield _compare(
        "tool_failure_rate",
        figures(_tool_failures),
        _failure_rate,
        Direction.LOWER,
        tolerance=tolerances.tool_failure_rate,
        undefined="there was no tool call",
    )
    yield _compare(
        "tool_calls",
        figures(lambda item: None if item.tool_calls is None else len(item.tool_calls)),
        sum,
        Direction.NEUTRAL,
        tolerance=tolerances.tool_calls,
    )


def _score_metrics(
    pairs: Sequence[tuple[EvaluatedCase, EvaluatedCase]],
    all_cases: Iterable[EvaluatedCase],
    evaluators: set[str],
    tolerances: Tolerances,
) -> Iterable[MetricComparison]:
    origins: dict[_ScoreKey, ScoreOrigin] = {}
    for case in all_cases:
        for score in case.scores:
            key = (score.evaluator, score.criterion)
            if origins.get(key) is not ScoreOrigin.MODEL:
                origins[key] = score.origin
    values = [(_scores(old), _scores(new)) for old, new in pairs]
    for (evaluator, criterion), origin in sorted(origins.items()):
        key = (evaluator, criterion)
        yield _compare(
            f"{evaluator}/{criterion}",
            [(old.get(key), new.get(key)) for old, new in values],
            _mean,
            Direction.HIGHER,
            tolerance=tolerances.for_score(evaluator, criterion, origin),
            blocked=None if evaluator in evaluators else "the evaluator is not the same",
            evaluator=evaluator,
            criterion=criterion,
            origin=origin,
        )


def _scores(case: EvaluatedCase) -> Mapping[_ScoreKey, float | None]:
    return {(score.evaluator, score.criterion): score.value for score in case.scores}


def _passed(case: EvaluatedCase) -> int | None:
    """Return 1 or 0, or ``None`` for a case that was not decided."""
    return {CaseStatus.PASSED: 1, CaseStatus.FAILED: 0}.get(case.status)


def _mean(values: Sequence[float]) -> float | None:
    try:
        return math.fsum(values) / len(values)
    except OverflowError:
        return None


def _relative(delta: Number, baseline: Number) -> float | None:
    try:
        return float(Fraction(delta) / Fraction(baseline)) if baseline else None
    except OverflowError:
        return None


def _tool_failures(figures: Figures) -> tuple[int, int] | None:
    if figures.tool_calls is None or figures.failed_tool_calls is None:
        return None
    return figures.failed_tool_calls, len(figures.tool_calls)


def _failure_rate(values: Sequence[tuple[int, int]]) -> float | None:
    calls = sum(total for _, total in values)
    return sum(failed for failed, _ in values) / calls if calls else None


def _compare(
    name: str,
    pairs: _Pairs,
    aggregate: Callable[[Any], Any],
    direction: Direction,
    *,
    tolerance: Tolerance,
    blocked: str | None = None,
    undefined: str | None = None,
    **labels: Any,
) -> MetricComparison:
    """Compare one metric, given its value for each pair of cases.

    ``blocked`` tells why existing values must not be compared, and
    ``undefined`` why ``aggregate`` can return ``None``.
    """
    known = [(old, new) for old, new in pairs if old is not None and new is not None]
    lost = sum(old is not None and new is None for old, new in pairs)
    gained = sum(old is None and new is not None for old, new in pairs)

    def result(verdict: Verdict, **fields: Any) -> MetricComparison:
        return MetricComparison(
            name=name,
            direction=direction,
            tolerance=tolerance,
            verdict=verdict,
            missing_baseline=gained,
            missing_current=lost,
            **labels,
            **fields,
        )

    def incomparable(reason: str, is_conclusive: bool, **fields: Any) -> MetricComparison:
        return result(Verdict.INCOMPARABLE, reason=reason, is_conclusive=is_conclusive, **fields)

    if not pairs:
        return incomparable("no case was compared", False)
    if not known and not lost and not gained:
        return incomparable("neither evaluation has a value", True)
    if blocked is not None:
        return incomparable(blocked, not known and not lost)
    if not known:
        return incomparable("no case has a value in both evaluations", not lost)

    old = aggregate([old for old, _ in known])
    new = aggregate([new for _, new in known])
    if old is None or new is None:
        return incomparable(
            undefined or "the metric is not defined",
            old is new and not lost,
            baseline=old,
            current=new,
            compared=len(known),
        )
    # Subtracting amounts directly would round them to the decimal context.
    delta = sum_amounts([new, old.copy_negate()]) if isinstance(old, Decimal) else new - old
    fields = {
        "baseline": old,
        "current": new,
        "delta": delta,
        "relative_change": _relative(delta, old),
        "compared": len(known),
    }
    verdict = Verdict.NO_SIGNIFICANT_CHANGE
    if tolerance.is_exceeded(old, delta):
        if direction is Direction.NEUTRAL:
            verdict = Verdict.CHANGED
        elif (delta > 0) == (direction is Direction.HIGHER):
            verdict = Verdict.IMPROVEMENT
        else:
            verdict = Verdict.REGRESSION
    if lost and verdict in (Verdict.IMPROVEMENT, Verdict.NO_SIGNIFICANT_CHANGE):
        reason = f"{lost} of {lost + len(known)} values of the baseline are missing now"
        return incomparable(reason, False, **fields)
    return result(verdict, is_conclusive=not lost, **fields)


def _compare_cases(
    before: Mapping[str, EvaluatedCase], after: Mapping[str, EvaluatedCase], shared: set[str]
) -> Iterable[CaseComparison]:
    for case_id in sorted(before.keys() | after.keys()):
        old, new = before.get(case_id), after.get(case_id)
        if old is not None and new is not None and case_id in shared:
            difference = _compare_case(old, new)
            if difference is not None:
                yield difference
            continue
        if old is None:
            reason = "the case is not in the baseline"
        elif new is None:
            reason = "the case is only in the baseline"
        else:
            reason = "the definition of the case was changed"
        yield _case(case_id, old, new, Verdict.INCOMPARABLE, reason, compared=False)


def _compare_case(old: EvaluatedCase, new: EvaluatedCase) -> CaseComparison | None:
    before, after = old.result.figures.tool_calls, new.result.figures.tool_calls
    tools_changed = before is not None and after is not None and before != after
    if old.status is new.status:
        if not tools_changed:
            return None
        verdict, reason = Verdict.CHANGED, "the tool calls differ"
    else:
        verdict = _status_verdict(old.status, new.status)
        reason = f"the status changed from {old.status} to {new.status}"
    return _case(old.result.case_id, old, new, verdict, reason, tools_changed=tools_changed)


def _status_verdict(old: CaseStatus, new: CaseStatus) -> Verdict:
    if (old, new) == (CaseStatus.FAILED, CaseStatus.PASSED):
        return Verdict.IMPROVEMENT
    # The baseline proves that the same case can be executed and checked. An
    # agent which now fails before it records a run has the status "error".
    if old is CaseStatus.PASSED and new in (CaseStatus.FAILED, CaseStatus.ERROR):
        return Verdict.REGRESSION
    return Verdict.INCOMPARABLE


def _case(
    case_id: str,
    old: EvaluatedCase | None,
    new: EvaluatedCase | None,
    verdict: Verdict,
    reason: str,
    *,
    compared: bool = True,
    tools_changed: bool = False,
) -> CaseComparison:
    return CaseComparison(
        case_id=case_id,
        verdict=verdict,
        reason=reason,
        compared=compared,
        baseline_status=old and old.status,
        current_status=new and new.status,
        baseline_run_id=old and old.result.run_id,
        current_run_id=new and new.result.run_id,
        tools_changed=tools_changed,
        baseline_tools=old and old.result.figures.tool_calls,
        current_tools=new and new.result.figures.tool_calls,
    )


__all__ = [
    "CaseComparison",
    "Comparison",
    "ComparisonIssue",
    "ComparisonIssueCode",
    "Direction",
    "MetricComparison",
    "Tolerance",
    "Tolerances",
    "Verdict",
    "compare_evaluations",
]
