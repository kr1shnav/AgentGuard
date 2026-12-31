"""Plain-text views of test results, evaluations, and comparisons."""

from __future__ import annotations

from collections.abc import Iterator
from decimal import Decimal
from typing import Any

from agentguard.evaluation import (
    CaseComparison,
    Comparison,
    EvaluatedCase,
    Evaluation,
    MetricComparison,
    Score,
    ScoreAggregate,
    ScoreOrigin,
    ScoreStatus,
    Verdict,
)
from agentguard.observability.pricing import format_amount
from agentguard.testing import CheckStatus, SuiteSummary


def render_case(case: EvaluatedCase) -> Iterator[str]:
    """Describe a case: its status, every check that did not pass, and its scores."""
    result = case.result
    duration = result.figures.duration_seconds
    yield f"{case.status.upper()} {result.case_id}" + (
        f" ({duration:.3f} s)" if duration is not None else ""
    )
    if result.error:
        yield f"  {result.error}"
    if result.target_error_text and case.status != "passed":
        yield f"  {result.target_error}: {result.target_error_text}"
    for check in result.checks:
        if check.status is CheckStatus.PASSED:
            continue
        yield f"  {check.check} {check.status}: {check.message}"
        if check.expected is not None:
            yield f"    expected: {check.expected!r}"
        if check.actual is not None:
            yield f"    actual: {check.actual!r}"
        for key, value in check.details.items():
            yield f"    {key}: {value!r}"
    for score in case.scores:
        yield f"  {_score(score)}"
    if case.status != "passed" and result.run_id is not None:
        yield f"  run: {result.run_id}"


def render_summary(summary: SuiteSummary) -> str:
    counts = (
        (summary.passed, "passed"),
        (summary.failed, "failed"),
        (summary.error, "with errors"),
        (summary.inconclusive, "inconclusive"),
    )
    parts = ", ".join(f"{number} {label}" for number, label in counts if number)
    return f"{summary.total} {'case' if summary.total == 1 else 'cases'}: {parts or 'none'}"


def render_evaluation(evaluation: Evaluation) -> Iterator[str]:
    """Describe an evaluation with its aggregates; unknown figures are named as such."""
    info, summary = evaluation.info, evaluation.summary
    version = f" version {info.dataset.version}" if info.dataset.version else ""
    yield f"Evaluation {info.id}"
    yield f"Name: {info.name}"
    yield f"Dataset: {info.dataset.name}{version}, {info.dataset.cases} cases"
    yield f"Started: {info.started_at.isoformat()}"
    if not evaluation.is_complete:
        yield "Status: incomplete; it was interrupted or is still running"
        return
    for key, value in info.metadata.items():
        yield f"Metadata {key}: {value!r}"
    yield f"Result: {render_summary(summary.cases)}"
    if summary.scores:
        yield "Scores (0 to 1):"
        for score in summary.scores:
            yield f"  {_aggregate(score)}"
    total = summary.cases.total
    duration, tokens, cost = summary.duration_seconds, summary.total_tokens, summary.estimated_cost
    yield "Mean duration: " + _known(
        None if duration.mean is None else f"{duration.mean:.3f} s", duration.known, total
    )
    yield "Agent tokens: " + _known(
        None if tokens.total is None else f"{tokens.total:.0f}", tokens.known, total
    )
    yield "Estimated agent cost: " + _known(
        None if cost.total is None else f"{format_amount(cost.total)} {cost.currency}",
        cost.known,
        total,
    )
    judge = summary.judge
    if judge.calls:
        used = "unknown" if judge.total_tokens is None else str(judge.total_tokens)
        if judge.calls_with_usage not in (0, judge.calls):
            used += f" (reported by {judge.calls_with_usage} calls)"
        yield f"Judge model calls: {judge.calls}, tokens: {used}"
        for currency, amount in judge.reported.items():
            yield f"Reported judge cost: {format_amount(amount)} {currency}"


def render_comparison(comparison: Comparison) -> Iterator[str]:
    """Describe a comparison: differences in the setup, metrics, and changed cases."""
    for label, info in (("Baseline", comparison.baseline), ("Current", comparison.current)):
        yield f"{label}: {info.name} ({info.id}), {info.started_at.isoformat()}"
    yield f"Compared cases: {comparison.compared_cases}"
    for issue in comparison.issues:
        yield f"Note: {issue.message}"
    if comparison.metrics:
        yield ""
        yield "Metrics:"
        for metric in comparison.metrics:
            yield f"  {_metric(metric)}"
    if comparison.cases:
        yield ""
        yield "Cases:"
        for case in comparison.cases:
            yield f"  {_case_change(case)}"
    yield ""
    yield f"Result: {_words(comparison.verdict)}"
    if not comparison.is_conclusive:
        yield "Not everything could be compared, so further regressions are possible."


def _score(score: Score) -> str:
    name = f"{score.evaluator}/{score.criterion}"
    origin = ", model-generated" if score.origin is ScoreOrigin.MODEL else ""
    if score.status is not ScoreStatus.SCORED or score.value is None:
        return f"{name}{origin} {score.status}: {score.message}"
    limit = ""
    if score.threshold is not None:
        limit = f" ({'reaches' if score.passed else 'below'} {_number(score.threshold)})"
    return f"{name}{origin}: {_number(score.value)}{limit}"


def _aggregate(score: ScoreAggregate) -> str:
    name = f"{score.evaluator}/{score.criterion}"
    if score.origin is ScoreOrigin.MODEL:
        name += ", model-generated"
    parts = []
    if score.mean is None:
        parts.append("no score")
    else:
        parts.append(f"mean {_number(score.mean)}")
        parts.append(f"lowest {_number(score.minimum)}")
        parts.append(f"{score.scored} scored")
    for number, label in (
        (score.failed, "below the threshold"),
        (score.unavailable, "unavailable"),
        (score.errors, "errors"),
    ):
        if number:
            parts.append(f"{number} {label}")
    return f"{name}: {', '.join(parts)}"


def _known(text: str | None, known: int, total: int) -> str:
    if text is None:
        return "unknown"
    return text if known == total else f"{text} (known for {known} of {total} cases)"


def _metric(metric: MetricComparison) -> str:
    name = metric.name
    if metric.origin is ScoreOrigin.MODEL:
        name += ", model-generated"
    text = f"{name}: "
    if metric.baseline is not None and metric.current is not None:
        text += f"{_number(metric.baseline)} -> {_number(metric.current)}, "
        if metric.relative_change:
            text += f"{metric.relative_change:+.1%}, "
    text += _words(metric.verdict)
    return f"{text}: {metric.reason}" if metric.reason else text


def _case_change(case: CaseComparison) -> str:
    text = f"{case.case_id}: {_words(case.verdict)}: {case.reason}"
    if case.tools_changed:
        text += f"; tools {_tools(case.baseline_tools)} -> {_tools(case.current_tools)}"
    return text


def _tools(names: tuple[str | None, ...] | None) -> str:
    return f"[{', '.join(name or 'unknown' for name in names or ())}]"


def _words(verdict: Verdict) -> str:
    text = verdict.replace("_", " ")
    return text.upper() if verdict is Verdict.REGRESSION else text


def _number(value: Any) -> str:
    if isinstance(value, Decimal):
        return format_amount(value)
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)
