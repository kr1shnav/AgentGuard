"""Scores, evaluated cases, and their aggregation."""

from decimal import Decimal
from typing import Literal

import pytest
from evaluation_support import PRICING, execution
from pydantic import ValidationError

from agentguard.evaluation import (
    DatasetInfo,
    EvaluatedCase,
    Evaluation,
    EvaluationInfo,
    Evaluator,
    ModelCall,
    Score,
    ScoreOrigin,
    SummaryBuilder,
)
from agentguard.evaluation.results import describe_pricing
from agentguard.observability import ReportedCost, TokenUsage
from agentguard.testing import AgentTestCase, CaseResult, Figures


def score(value=None, status=None, **fields):
    status = status or ("scored" if value is not None else "unavailable")
    return Score(evaluator="e", criterion="c", status=status, value=value, **fields)


def case(status="passed", *scores, **figures):
    result = CaseResult(
        case_id="a", case_fingerprint="f", status=status, figures=Figures(**figures)
    )
    return EvaluatedCase(result=result, scores=scores)


def summarize(*cases):
    builder = SummaryBuilder()
    for item in cases:
        builder.add(item)
    return builder.build()


@pytest.mark.parametrize(
    "fields",
    [
        {"value": 1.1},
        {"value": -0.1},
        {"value": float("nan")},
        {"value": None, "status": "scored"},
        {"value": 0.5, "status": "error"},
        {"value": 0.5, "threshold": 2},
        {"value": 0.5, "threshold": True},
    ],
)
def test_invalid_scores(fields) -> None:
    with pytest.raises(ValidationError):
        score(**fields)


def test_threshold() -> None:
    assert score(0.5).passed is None
    assert score(0.5, threshold=0.5).passed is True
    assert score(0.4, threshold=0.5).passed is False
    assert score(threshold=0.5).passed is None


@pytest.mark.parametrize(
    ("status", "scores", "expected"),
    [
        ("passed", [], "passed"),
        ("passed", [score(0)], "passed"),
        ("passed", [score(), score(status="error")], "passed"),
        ("passed", [score(0.1, threshold=0.5)], "failed"),
        ("passed", [score(threshold=0.5)], "inconclusive"),
        ("passed", [score(threshold=0.5), score(status="error", threshold=0.5)], "error"),
        ("error", [score(0.1, threshold=0.5)], "failed"),
        ("inconclusive", [score(1, threshold=0.5)], "inconclusive"),
    ],
)
def test_status_of_an_evaluated_case(status, scores, expected) -> None:
    assert case(status, *scores).status == expected


def test_computed_fields_survive_json() -> None:
    original = case("passed", score(0.1, threshold=0.5, details={"text": "secret"}))
    assert EvaluatedCase.model_validate_json(original.model_dump_json()) == original
    assert "secret" not in original.without_content().model_dump_json()


def test_missing_values_are_not_averaged_as_zero() -> None:
    summary = summarize(
        case("passed", score(1.0, threshold=0.5), duration_seconds=1.0, total_tokens=10),
        case("failed", score(0.2, threshold=0.5), duration_seconds=2.0),
        case("passed", score()),
        case("passed", score(status="error")),
        case("inconclusive"),
    )
    (aggregate,) = summary.scores
    assert (aggregate.scored, aggregate.unavailable, aggregate.errors) == (2, 1, 1)
    assert (aggregate.mean, aggregate.minimum, aggregate.maximum) == (0.6, 0.2, 1.0)
    assert (aggregate.passed, aggregate.failed) == (1, 1)
    assert summary.duration_seconds.model_dump() == {"known": 2, "total": 3.0, "mean": 1.5}
    assert summary.total_tokens.model_dump() == {"known": 1, "total": 10, "mean": 10}
    assert summary.estimated_cost.total is None
    assert summary.cases.total == 5


def test_aggregates_of_nothing_are_unknown() -> None:
    summary = summarize(case("passed", score()))
    assert summary.scores[0].mean is None
    assert summary.duration_seconds.total is None
    assert summary.judge.total_tokens is None
    assert summarize().cases.pass_rate is None


def test_costs_are_exact() -> None:
    cases = [case(estimated_cost=Decimal("0.1"), currency="USD") for _ in range(3)]
    assert summarize(*cases).estimated_cost.total == Decimal("0.3")


def test_usage_of_judges_is_separate() -> None:
    call = ModelCall(
        model="j",
        usage=TokenUsage(total_tokens=7),
        reported_cost=ReportedCost(amount=Decimal("0.01"), currency="USD"),
    )
    scores = [score(1.0, origin="model", model_call=call), score(1.0, model_call=ModelCall())]
    summary = summarize(case("passed", *scores))
    assert (summary.judge.calls, summary.judge.calls_with_usage) == (2, 1)
    assert (summary.judge.total_tokens, summary.judge.reported) == (7, {"USD": Decimal("0.01")})
    assert summary.total_tokens.known == 0
    assert [aggregate.origin for aggregate in summary.scores] == ["model", "deterministic"]


class Length(Evaluator):
    type: Literal["length"] = "length"
    maximum: int = 10

    @property
    def criteria(self):
        return ("brevity",)

    def evaluate(self, case, execution):
        value = min(1, self.maximum / len(execution.output.text))
        return [self.scored("brevity", value, "m")]


def test_evaluator_describes_itself() -> None:
    evaluator = Length(threshold=0.5)
    (result,) = evaluator.evaluate(AgentTestCase(id="a"), execution(output="x" * 40))
    assert (result.evaluator, result.value, result.passed) == ("length", 0.25, False)
    assert result.origin is ScoreOrigin.DETERMINISTIC
    info = evaluator.info
    assert info.config == {"type": "length", "threshold": 0.5, "maximum": 10}
    assert info.fingerprint == Length(threshold=0.5).info.fingerprint
    assert info.fingerprint != Length(threshold=0.6).info.fingerprint
    assert Length(name="short").info.name == "short"
    assert evaluator.unavailable("brevity", "m").status == "unavailable"
    assert evaluator.error("brevity", "m").status == "error"


def test_evaluation_is_complete_with_all_cases() -> None:
    info = EvaluationInfo(
        name="e",
        dataset=DatasetInfo(name="d", fingerprint="f", cases=1),
        **describe_pricing(PRICING),
    )
    running = Evaluation(info=info)
    assert not running.is_complete
    assert not running.model_copy(update={"finished_at": info.started_at}).is_complete
    finished = Evaluation(info=info, summary=summarize(case()), finished_at=info.started_at)
    assert finished.is_complete
    assert Evaluation.model_validate_json(finished.model_dump_json()) == finished
    assert info.pricing.currency == "USD"
    assert describe_pricing(None) == {}


def test_order_of_prices_does_not_matter() -> None:
    price = PRICING.prices[0]
    prices = (price, price.model_copy(update={"model": "n"}))
    tables = [PRICING.model_copy(update={"prices": p}) for p in (prices, prices[::-1])]
    first, second = (describe_pricing(table)["pricing_fingerprint"] for table in tables)
    assert first == second != describe_pricing(PRICING)["pricing_fingerprint"]
