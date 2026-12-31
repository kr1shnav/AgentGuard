"""Comparison of evaluations with a baseline."""

import random
from decimal import Decimal, localcontext

import pytest
from pydantic import ValidationError

from agentguard.evaluation.comparison import (
    Comparison,
    ComparisonIssueCode,
    Tolerance,
    Tolerances,
    Verdict,
    compare_evaluations,
)
from agentguard.evaluation.results import (
    DatasetInfo,
    EvaluatedCase,
    Evaluation,
    EvaluationInfo,
    EvaluationSummary,
    EvaluatorInfo,
    Score,
)
from agentguard.observability import PricingInfo
from agentguard.testing import CaseResult, Figures, SuiteSummary

E = EvaluatorInfo(name="e", version="1")
MODEL = EvaluatorInfo(name="judge", version="1", origin="model")


def case(name, status="passed", *scores, fingerprint="f", **figures):
    result = CaseResult(
        case_id=name, case_fingerprint=fingerprint, status=status, figures=Figures(**figures)
    )
    return EvaluatedCase(result=result, scores=scores)


def score(value, evaluator=E, threshold=None):
    return Score(
        evaluator=evaluator.name,
        criterion="c",
        origin=evaluator.origin,
        status="unavailable" if value is None else "scored",
        value=value,
        threshold=threshold,
    )


def evaluation(cases, *, dataset="d", evaluators=(E, MODEL), prices="p", currency="USD", size=None):
    pricing = PricingInfo(currency=currency, source="s") if prices else None
    info = EvaluationInfo(
        name="x",
        dataset=DatasetInfo(name="d", fingerprint=dataset, cases=size or len(cases)),
        evaluators=evaluators,
        pricing=pricing,
        pricing_fingerprint=prices,
    )
    summary = EvaluationSummary(cases=SuiteSummary.of(item.status for item in cases))
    return Evaluation(info=info, summary=summary, finished_at=info.started_at)


def compare(old, new, *, before=None, after=None, **options):
    return compare_evaluations(
        evaluation(old, **(before or {})), old, evaluation(new, **(after or {})), new, **options
    )


def metric(comparison, name):
    return next(item for item in comparison.metrics if item.name == name)


def single(name="duration_seconds", old=None, new=None, **options):
    """Compare one case with a figure on both sides."""
    return metric(compare([case("a", **{name: old})], [case("a", **{name: new})], **options), name)


def codes(comparison):
    return [issue.code for issue in comparison.issues]


def test_equal_evaluations() -> None:
    cases = [
        case("a", "passed", score(0.5), duration_seconds=1.0, total_tokens=5, tool_calls=("t",)),
        case("b", "failed", score(0.7)),
    ]
    comparison = compare(cases, cases)
    assert comparison.verdict is Verdict.NO_SIGNIFICANT_CHANGE
    assert comparison.is_conclusive and not comparison.has_regressions
    assert comparison.compared_cases == 2 and comparison.cases == () == comparison.issues
    rate = metric(comparison, "pass_rate")
    assert (rate.baseline, rate.current, rate.delta, rate.compared) == (0.5, 0.5, 0, 2)
    # What neither side knows is not compared, and does not make the result unclear.
    cost = metric(comparison, "estimated_cost")
    assert cost.verdict is Verdict.INCOMPARABLE and cost.is_conclusive
    assert cost.reason == "neither evaluation has a value"


@pytest.mark.parametrize(
    ("name", "old", "new", "verdict"),
    [
        ("duration_seconds", 1.0, 1.2, "no_significant_change"),
        ("duration_seconds", 1.0, 1.21, "regression"),
        ("duration_seconds", 1.0, 0.7, "improvement"),
        ("duration_seconds", 0.01, 0.11, "no_significant_change"),
        ("total_tokens", 100, 110, "no_significant_change"),
        ("total_tokens", 100, 111, "regression"),
        ("total_tokens", 0, 1, "regression"),
        ("total_tokens", 100, 80, "improvement"),
    ],
)
def test_default_tolerances(name, old, new, verdict) -> None:
    item = single(name, old, new)
    assert item.verdict == verdict
    assert item.relative_change == (pytest.approx((new - old) / old) if old else None)


@pytest.mark.parametrize(
    ("evaluator", "new", "verdict"),
    [
        (E, 0.79, "no_significant_change"),
        (E, 0.78, "regression"),
        (E, 0.82, "improvement"),
        (MODEL, 0.75, "no_significant_change"),
        (MODEL, 0.74, "regression"),
    ],
)
def test_scores_by_origin(evaluator, new, verdict) -> None:
    comparison = compare(
        [case("a", "passed", score(0.8, evaluator))], [case("a", "passed", score(new, evaluator))]
    )
    item = comparison.metrics[-1]
    assert item.verdict == verdict == comparison.verdict
    assert (item.evaluator, item.criterion, item.origin) == (evaluator.name, "c", evaluator.origin)


def test_tolerances_of_scores() -> None:
    old, new = [case("a", "passed", score(0.8))], [case("a", "passed", score(0.7))]
    wide, none = Tolerance(absolute=0.2), Tolerance()
    for scores, verdict in (
        ({"e": wide}, "no_significant_change"),
        ({"e/c": wide, "e": none}, "no_significant_change"),
        ({"e": wide, "e/c": none}, "regression"),
        ({"other": wide}, "regression"),
    ):
        comparison = compare(old, new, tolerances=Tolerances(scores=scores))
        assert metric(comparison, "e/c").verdict == verdict
    for invalid in ({"absolute": -1}, {"relative": float("nan")}, {"absolut": 1}):
        with pytest.raises(ValidationError):
            Tolerance(**invalid)


def test_costs_are_exact() -> None:
    def cost(old, new):
        return single("estimated_cost", Decimal(old), Decimal(new))

    assert cost("0.10", "0.11").verdict is Verdict.NO_SIGNIFICANT_CHANGE
    assert cost("0.10", "0.110000000000000000000000000000001").verdict is Verdict.REGRESSION
    old = [case(str(n), estimated_cost=Decimal("0.1"), currency="USD") for n in range(3)]
    new = [case(str(n), estimated_cost=Decimal("0.05"), currency="USD") for n in range(3)]
    with localcontext(prec=1):
        item = metric(compare(old, new), "estimated_cost")
    assert (item.baseline, item.current, item.delta) == (
        Decimal("0.3"),
        Decimal("0.15"),
        Decimal("-0.15"),
    )
    assert item.verdict is Verdict.IMPROVEMENT
    assert item.model_dump(mode="json")["delta"] == "-0.15"


@pytest.mark.parametrize("after", [{"prices": "q"}, {"currency": "EUR"}, {"prices": None}])
def test_costs_with_other_prices(after) -> None:
    cases = [case("a", estimated_cost=Decimal(1), currency="USD")]
    comparison = compare(cases, cases, after=after)
    item = metric(comparison, "estimated_cost")
    assert item.verdict is Verdict.INCOMPARABLE and "different prices" in item.reason
    assert item.delta is None
    assert codes(comparison) == [ComparisonIssueCode.PRICING_DIFFERS]
    assert comparison.verdict is Verdict.INCOMPARABLE


def test_a_regression_is_not_hidden_by_an_improvement() -> None:
    old = [case("a", "passed"), case("b", "failed"), case("c", total_tokens=100)]
    new = [case("a", "failed"), case("b", "passed"), case("c", total_tokens=10)]
    comparison = compare(old, new)
    assert metric(comparison, "pass_rate").verdict is Verdict.NO_SIGNIFICANT_CHANGE
    assert metric(comparison, "total_tokens").verdict is Verdict.IMPROVEMENT
    assert [(item.case_id, item.verdict) for item in comparison.cases] == [
        ("a", "regression"),
        ("b", "improvement"),
    ]
    assert comparison.has_regressions and comparison.verdict is Verdict.REGRESSION
    # Not even by a tolerance of the pass rate.
    assert compare(old, new, tolerances=Tolerances(pass_rate=Tolerance(absolute=1))).has_regressions


@pytest.mark.parametrize(
    ("old", "new", "verdict", "conclusive"),
    [
        ("passed", "failed", "regression", True),
        ("passed", "error", "regression", False),
        ("passed", "inconclusive", "incomparable", False),
        ("failed", "passed", "improvement", True),
        ("failed", "error", "incomparable", False),
        ("error", "passed", "incomparable", True),
        ("inconclusive", "failed", "incomparable", False),
    ],
)
def test_changed_statuses(old, new, verdict, conclusive) -> None:
    comparison = compare([case("a", old), case("b")], [case("a", new), case("b")])
    (item,) = comparison.cases
    assert item.verdict == verdict
    assert (item.baseline_status, item.current_status) == (old, new)
    assert comparison.has_regressions is (verdict == "regression")
    assert comparison.is_conclusive is conclusive


def test_lost_values() -> None:
    def durations(*values):
        return [case(str(n), duration_seconds=value) for n, value in enumerate(values)]

    # Nine of ten vanished: neither unchanged nor better, but still possibly worse.
    for value, verdict in ((1.0, "incomparable"), (0.1, "incomparable"), (9.0, "regression")):
        comparison = compare(durations(*[1.0] * 10), durations(value, *[None] * 9))
        item = metric(comparison, "duration_seconds")
        assert item.verdict == verdict
        assert (item.compared, item.missing_current, item.missing_baseline) == (1, 9, 0)
        assert (item.baseline, item.current) == (1.0, value)
        assert not item.is_conclusive and not comparison.is_conclusive
    # Values that are only known now do not matter.
    item = metric(compare(durations(1.0, None), durations(1.0, 5.0)), "duration_seconds")
    assert item.verdict is Verdict.NO_SIGNIFICANT_CHANGE and item.missing_baseline == 1
    for old, new, conclusive in ((1.0, None, False), (None, 1.0, True)):
        item = single(old=old, new=new)
        assert item.verdict is Verdict.INCOMPARABLE and item.is_conclusive is conclusive
        assert item.reason == "no case has a value in both evaluations"


def test_lost_score() -> None:
    comparison = compare(
        [case("a", "passed", score(0.5)), case("b", "passed", score(0.5))],
        [case("a", "passed", score(0.5)), case("b", "passed", score(None))],
    )
    item = metric(comparison, "e/c")
    assert item.reason == "1 of 2 values of the baseline are missing now"
    assert comparison.verdict is Verdict.INCOMPARABLE


def test_different_datasets() -> None:
    old = [case("a"), case("b"), case("x")]
    new = [case("a", "failed"), case("b", fingerprint="g"), case("y")]
    refused = compare(old, new, after={"dataset": "other"})
    assert refused.verdict is Verdict.INCOMPARABLE and not refused.is_conclusive
    assert {item.verdict for item in refused.metrics} == {Verdict.INCOMPARABLE}
    assert codes(refused) == [ComparisonIssueCode.DATASET_DIFFERS]
    assert (refused.compared_cases, refused.cases) == (0, ())
    common = compare(old, new, after={"dataset": "other"}, common_cases_only=True)
    assert codes(common) == [ComparisonIssueCode.DATASET_DIFFERS]
    assert common.compared_cases == 1 and common.is_conclusive and common.has_regressions
    assert [(item.case_id, item.verdict, item.compared) for item in common.cases] == [
        ("a", "regression", True),
        ("b", "incomparable", False),
        ("x", "incomparable", False),
        ("y", "incomparable", False),
    ]
    nothing = compare([case("a")], [case("b")], after={"dataset": "o"}, common_cases_only=True)
    assert nothing.verdict is Verdict.INCOMPARABLE


def test_incomplete_evaluation() -> None:
    comparison = compare([case("a"), case("b")], [case("a")], after={"size": 2})
    assert codes(comparison) == [ComparisonIssueCode.INCOMPLETE_EVALUATION]
    assert "1 of 2 cases" in comparison.issues[0].message
    assert comparison.verdict is Verdict.INCOMPARABLE
    assert comparison.cases[0].case_id == "b"
    # A finished evaluation whose cases were not all given.
    cases = [case("a"), case("b")]
    partial = compare_evaluations(evaluation(cases), cases, evaluation(cases), cases[:1])
    assert not partial.is_conclusive


@pytest.mark.parametrize(
    ("before", "after", "code", "conclusive"),
    [
        ((E,), (E.model_copy(update={"version": "2"}),), "evaluator_differs", False),
        ((E,), (E.model_copy(update={"config": {"x": 1}}),), "evaluator_differs", False),
        ((E,), (), "evaluator_only_in_baseline", False),
        ((), (E,), "evaluator_only_in_current", True),
    ],
)
def test_different_evaluators(before, after, code, conclusive) -> None:
    def cases(evaluators, value):
        # The thresholds decide the status of the whole case.
        return [case("a", "passed", *[score(value, threshold=0.5) for _ in evaluators])]

    comparison = compare(
        cases(before, 0.9),
        cases(after, 0.1),
        before={"evaluators": before},
        after={"evaluators": after},
    )
    assert [(issue.code, issue.evaluator) for issue in comparison.issues] == [(code, "e")]
    item = metric(comparison, "e/c")
    assert item.verdict is Verdict.INCOMPARABLE and item.reason == "the evaluator is not the same"
    # The checks alone did not change.
    assert comparison.cases == () and not comparison.has_regressions
    assert comparison.is_conclusive is conclusive


def test_equal_threshold_decides_the_case() -> None:
    comparison = compare(
        [case("a", "passed", score(0.505, threshold=0.5))],
        [case("a", "passed", score(0.499, threshold=0.5))],
    )
    assert metric(comparison, "e/c").verdict is Verdict.NO_SIGNIFICANT_CHANGE
    assert comparison.cases[0].verdict is Verdict.REGRESSION


def test_tools() -> None:
    def tools(*calls, failed=0):
        return [case("a", tool_calls=calls, failed_tool_calls=failed)]

    reordered = compare(tools("x", "y"), tools("y", "x"))
    assert reordered.verdict is Verdict.CHANGED and not reordered.has_regressions
    assert reordered.cases[0].tools_changed and reordered.cases[0].current_tools == ("y", "x")
    assert metric(reordered, "tool_calls").verdict is Verdict.NO_SIGNIFICANT_CHANGE
    assert metric(compare(tools("x"), tools("x", "x")), "tool_calls").verdict is Verdict.CHANGED
    failing = metric(compare(tools("x", "y"), tools("x", "y", failed=1)), "tool_failure_rate")
    assert failing.current == 0.5 and failing.verdict is Verdict.REGRESSION
    for old, new, conclusive in ((tools(), tools(), True), (tools(), tools("x", failed=1), False)):
        item = metric(compare(old, new), "tool_failure_rate")
        assert item.verdict is Verdict.INCOMPARABLE and item.is_conclusive is conclusive
        assert item.reason == "there was no tool call"
    assert compare(tools("x"), [case("a")]).cases == ()


def test_order_of_cases_does_not_matter() -> None:
    generator = random.Random(1)
    old, new = (
        [
            case(
                str(n),
                generator.choice(["passed", "failed", "error"]),
                score(generator.random()),
                duration_seconds=generator.random(),
                estimated_cost=Decimal(generator.randrange(10**9)) / 10**7,
                currency="USD",
            )
            for n in range(50)
        ]
        for _ in range(2)
    )
    before, after = evaluation(old), evaluation(new)
    first = compare_evaluations(before, iter(old), after, iter(new))
    generator.shuffle(old)
    generator.shuffle(new)
    second = compare_evaluations(before, old, after, new)
    assert first == second
    assert first.model_dump_json() == second.model_dump_json()


def test_json_round_trip() -> None:
    old = [case("a", estimated_cost=Decimal("0.10"), currency="USD", total_tokens=3)]
    new = [case("a", "failed", estimated_cost=Decimal("0.3"), currency="USD", total_tokens=4)]
    comparison = compare(old, new)
    data = comparison.model_dump(mode="json")
    assert (data["verdict"], data["has_regressions"]) == ("regression", True)
    assert Comparison.model_validate_json(comparison.model_dump_json()) == comparison


def test_repeated_case_is_refused() -> None:
    with pytest.raises(ValueError, match="'a' occurs twice"):
        compare([case("a"), case("a")], [case("a")])
