"""Plain-text views of traces, metrics, and failures."""

from __future__ import annotations

from collections.abc import Iterator
from uuid import UUID

from agentguard.observability import (
    Duration,
    ErrorInfo,
    EstimatedCost,
    Failure,
    FailureReport,
    OperationMetrics,
    RunMetrics,
    RunTrace,
    Span,
    SpanStatus,
    TokenTotals,
)
from agentguard.observability.pricing import format_amount

_MAX_INDENT = 20


def render_trace(
    trace: RunTrace,
    metrics: RunMetrics,
    report: FailureReport,
    *,
    limit: int | None = None,
    max_depth: int | None = None,
    failures_only: bool = False,
) -> Iterator[str]:
    """Describe a run: its spans as a tree, figures, failures, and issues.

    ``limit`` applies to each of the three lists. ``max_depth`` 1 shows the roots
    only. ``failures_only`` shows failed and unfinished spans and those around them.
    """
    run = trace.run
    yield f"Run {run.id}"
    yield f"Agent: {run.agent_name}"
    yield f"Framework: {trace.framework or 'unknown'}"
    yield f"Status: {run.status}"
    yield f"Started: {run.started_at.isoformat() if run.started_at else 'unknown'}"
    yield f"Duration: {_duration(trace.run_duration)}"
    yield f"Model tokens: {_tokens(metrics.tokens)}"
    yield ""
    yield f"Spans ({len(trace.spans)}), events ({trace.event_count}):"
    wanted = _around_failures(trace, report) if failures_only else None
    rows = [
        (depth, span)
        for depth, span in trace.walk()
        if (max_depth is None or depth < max_depth) and (wanted is None or span.id in wanted)
    ]
    for depth, span in rows[:limit]:
        yield "  " * (min(depth, _MAX_INDENT) + 1) + _span(span)
    if hidden := len(trace.spans) - len(rows[:limit]):
        yield f"  ({hidden} of {len(trace.spans)} spans not shown)"
    if report.error or report.failures or report.incomplete:
        yield ""
        yield "Failures:"
        if report.error:
            yield f"  Run: {_error(report.error)}"
        failures = report.failures
        if limit is not None and len(failures) > limit:
            failures = tuple(sorted(failures, key=lambda failure: failure.recovered))
        for failure in failures[:limit]:
            yield f"  {' > '.join(failure.path)}: {_error(failure.error)}{_notes(failure)}"
        yield from _hidden(len(failures), limit, "failures")
        for span_id in report.incomplete[:limit]:
            span = trace.get(span_id)
            yield f"  {_label(span) if span else span_id}: no end was recorded"
        yield from _hidden(len(report.incomplete), limit, "spans without an end")
    if trace.issues:
        yield ""
        yield "Inconsistencies in the recorded events:"
        for issue in trace.issues[:limit]:
            where = f" at sequence {issue.sequence}" if issue.sequence is not None else ""
            yield f"  {issue.code}{where}{f' ({issue.detail})' if issue.detail else ''}"
        yield from _hidden(len(trace.issues), limit, "inconsistencies")


def _around_failures(trace: RunTrace, report: FailureReport) -> set[UUID]:
    wanted: set[UUID] = set()
    for span_id in (*(failure.span_id for failure in report.failures), *report.incomplete):
        span = trace.get(span_id)
        while span is not None and span.id not in wanted:
            wanted.add(span.id)
            span = trace.parent(span)
    return wanted


def _hidden(count: int, limit: int | None, what: str) -> Iterator[str]:
    if limit is not None and count > limit:
        yield f"  ({count - limit} of {count} {what} not shown)"


def render_metrics(metrics: RunMetrics) -> Iterator[str]:
    """Describe the metrics of a run; unknown figures are named as such."""
    yield f"Run {metrics.run_id}"
    yield f"Status: {metrics.status}"
    yield f"Duration: {_duration(metrics.run_duration)}"
    yield f"Trace duration: {_duration(metrics.trace_duration)}"
    yield f"Model tokens: {_tokens(metrics.tokens)}"
    yield f"Estimated cost: {_estimate(metrics.cost.estimated)}"
    if metrics.cost.pricing:
        pricing = metrics.cost.pricing
        date = f", {pricing.updated.isoformat()}" if pricing.updated else ""
        yield f"  Prices: {pricing.source}{date}"
    for assumption in metrics.cost.estimated.assumptions:
        yield f"  Assumption: {assumption}"
    reported = [
        f"{format_amount(amount)} {currency}" for currency, amount in metrics.cost.reported.items()
    ]
    yield f"Reported cost: {', '.join(reported) or 'unavailable'}"
    yield ""
    yield f"Model calls: {_operation(metrics.llm) if metrics.llm.calls else 'none recorded'}"
    for model in metrics.models:
        name = model.name or "unknown model"
        name = f"{model.provider}/{name}" if model.provider else name
        yield f"  {name}: {_operation(model)}"
        yield f"    Tokens: {_tokens(model.tokens)}"
        if metrics.cost.pricing:
            yield f"    Estimated cost: {_estimate(model.estimated_cost)}"
    yield "Tools:" if metrics.tools else "Tools: none"
    for tool in metrics.tools:
        yield f"  {tool.name or 'unknown tool'}: {_operation(tool)}"


def _label(span: Span) -> str:
    kind = span.kind.value
    if span.step_kind and span.step_kind != kind:
        kind = f"{kind} ({span.step_kind})"
    return f"{kind} {span.name}" if span.name else kind


def _span(span: Span) -> str:
    details = []
    if span.duration:
        details.append(format_seconds(span.duration.seconds))
    if span.status is not SpanStatus.COMPLETED:
        details.append(span.status.value)
    if span.cached:
        details.append("cached")
    if span.model and span.model.name and span.model.name != span.name:
        details.append(f"model {span.model.name}")
    if span.usage and span.usage.total_tokens is not None:
        details.append(f"{span.usage.total_tokens} tokens")
    return _label(span) + (f" [{', '.join(details)}]" if details else "")


def _error(error: ErrorInfo | None) -> str:
    if error is None:
        return "unknown error"
    text = error.type or "unknown error"
    if error.category:
        text += f" [{error.category}]"
    return f"{text}: {error.message}" if error.message else text


def _notes(failure: Failure) -> str:
    notes = []
    if failure.recovered:
        notes.append("recovered")
    elif failure.origin:
        notes.append("origin")
    return f" ({', '.join(notes)})" if notes else ""


def format_seconds(seconds: float) -> str:
    """Return a time in a unit that suits it."""
    return f"{seconds:.3f} s" if seconds >= 1 else f"{seconds * 1000:.1f} ms"


def _duration(duration: Duration | None) -> str:
    if duration is None:
        return "unknown"
    return f"{format_seconds(duration.seconds)} ({duration.source})"


def _tokens(tokens: TokenTotals) -> str:
    if not tokens.calls:
        return "no billable model calls recorded"
    counts = [
        f"{count} {name}"
        for name, count in (
            ("input", tokens.input_tokens),
            ("output", tokens.output_tokens),
            ("total", tokens.total_tokens),
            ("cached input", tokens.cached_input_tokens),
            ("cache write", tokens.cache_write_tokens),
            ("reasoning", tokens.reasoning_tokens),
        )
        if count is not None
    ]
    if not counts:
        return "unknown"
    text = ", ".join(counts)
    if not tokens.complete:
        text += f" (incomplete: {tokens.calls_with_usage} of {tokens.calls} calls reported usage)"
    return text


def _estimate(cost: EstimatedCost) -> str:
    reasons = ", ".join(f"{reason} x{count}" for reason, count in cost.unavailable.items())
    if cost.currency is None:
        return "unavailable (no pricing given)"
    if cost.amount is None:
        return f"unavailable ({reasons or 'no model calls recorded'})"
    text = f"{format_amount(cost.amount)} {cost.currency}"
    if not cost.complete:
        text += f" (incomplete: {cost.estimated_calls} of {cost.billable_calls} calls; {reasons})"
    return text


def _operation(metrics: OperationMetrics) -> str:
    parts = [f"{metrics.calls} calls" if metrics.calls != 1 else "1 call"]
    for name in ("failed", "interrupted", "incomplete", "cached"):
        if count := getattr(metrics, name):
            parts.append(f"{count} {name}")
    for name, stats in (
        ("duration", metrics.duration),
        ("time to first token", metrics.time_to_first_token),
    ):
        if stats:
            mean = "unknown" if stats.mean_seconds is None else format_seconds(stats.mean_seconds)
            parts.append(f"{name} mean {mean}, max {format_seconds(stats.max_seconds)}")
    return ", ".join(parts)


__all__ = ["format_seconds", "render_metrics", "render_trace"]
