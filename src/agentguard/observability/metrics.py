"""Timing, token, and cost figures of a run, computed from its trace."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from decimal import Decimal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from agentguard.core.enums import RunStatus
from agentguard.observability.pricing import (
    Amount,
    CostAssumption,
    CostEstimate,
    CostUnavailable,
    PricingTable,
    ReportedCost,
    estimate_cost,
    sum_amounts,
)
from agentguard.observability.trace import (
    Duration,
    DurationSource,
    RunTrace,
    Span,
    SpanKind,
    SpanStatus,
)


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class TimeStats(_Frozen):
    """Distribution of known times. The mean is ``None`` if it is not representable."""

    min_seconds: float
    mean_seconds: float | None
    max_seconds: float


class OperationMetrics(_Frozen):
    """Figures of a group of spans, including nested and cached calls.

    ``cumulative_duration_seconds`` adds up the known durations. Calls can
    overlap or contain each other, so it is not elapsed time.
    """

    calls: int = 0
    failed: int = 0
    interrupted: int = 0
    incomplete: int = 0
    cached: int = 0
    calls_with_duration: int = 0
    calls_with_measured_duration: int = 0
    cumulative_duration_seconds: float | None = None
    duration: TimeStats | None = None
    calls_with_time_to_first_token: int = 0
    time_to_first_token: TimeStats | None = None


class TokenTotals(_Frozen):
    """Sums of the reported token counts; ``None`` if no call reported the count.

    Every model call is counted once. ``calls`` therefore omits answers from a
    cache, calls inside a call which has usage itself, and calls without usage
    which are represented by the calls inside them. ``complete`` means that all
    ``calls`` reported input and output; the other counts can still be partial.
    """

    calls: int = 0
    calls_with_usage: int = 0
    complete: bool = True
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    cached_input_tokens: int | None = None
    cache_write_tokens: int | None = None
    reasoning_tokens: int | None = None


class EstimatedCost(_Frozen):
    """Sum of the estimates for the calls which are counted in ``TokenTotals``.

    ``amount`` covers ``estimated_calls`` only and is ``None`` if there is no
    estimate; ``unavailable`` counts the other calls by reason. ``complete``
    means that pricing was given and every billable call has an estimate. Without
    any recorded model call the cost is unknown rather than zero, because not
    every integration can observe model calls.
    """

    amount: Amount | None = None
    currency: str | None = None
    billable_calls: int = 0
    estimated_calls: int = 0
    complete: bool = False
    unavailable: dict[CostUnavailable, int] = Field(default_factory=dict)
    assumptions: tuple[CostAssumption, ...] = ()


class PricingInfo(_Frozen):
    """Origin of the prices used for an estimate."""

    currency: str
    source: str
    updated: date | None = None


class RunCost(_Frozen):
    """Estimated and provider-reported cost. They are alternatives, not parts of a sum.

    ``reported`` has one total per currency. A cost reported inside a span with
    a reported cost, or for an answer from a cache, is not included.
    """

    estimated: EstimatedCost = Field(default_factory=EstimatedCost)
    pricing: PricingInfo | None = None
    reported: dict[str, Amount] = Field(default_factory=dict)
    reported_spans: int = 0


class ModelMetrics(OperationMetrics):
    """Figures of one model. An unreported name or provider is ``None``."""

    provider: str | None = None
    name: str | None = None
    tokens: TokenTotals = Field(default_factory=TokenTotals)
    estimated_cost: EstimatedCost = Field(default_factory=EstimatedCost)


class ToolMetrics(OperationMetrics):
    """Figures of one tool. An unreported name is ``None``."""

    name: str | None = None


class RunMetrics(_Frozen):
    """Figures of one run. Models and tools are in the order of their first call."""

    run_id: UUID
    status: RunStatus
    run_duration: Duration | None = None
    trace_duration: Duration | None = None
    spans: dict[SpanKind, dict[SpanStatus, int]] = Field(default_factory=dict)
    llm: OperationMetrics = Field(default_factory=OperationMetrics)
    tokens: TokenTotals = Field(default_factory=TokenTotals)
    models: tuple[ModelMetrics, ...] = ()
    tools: tuple[ToolMetrics, ...] = ()
    cost: RunCost = Field(default_factory=RunCost)


def compute_metrics(trace: RunTrace, pricing: PricingTable | None = None) -> RunMetrics:
    """Compute the metrics of a run in time linear in its spans.

    Costs are only estimated with ``pricing``.
    """
    spans: dict[SpanKind, dict[SpanStatus, int]] = {}
    models: dict[tuple[str | None, str | None], list[Span]] = {}
    tools: dict[str | None, list[Span]] = {}
    for span in trace.spans:
        statuses = spans.setdefault(span.kind, {})
        statuses[span.status] = statuses.get(span.status, 0) + 1
        if span.kind is SpanKind.LLM:
            models.setdefault(_model_key(span), []).append(span)
        elif span.kind is SpanKind.TOOL:
            tools.setdefault(span.name, []).append(span)

    counted = _counted_calls(trace)
    billable = [span for span in trace.spans if span.id in counted]
    estimates = {span.id: estimate_cost(span.usage, span.model, pricing) for span in billable}
    return RunMetrics(
        run_id=trace.run.id,
        status=trace.run.status,
        run_duration=trace.run_duration,
        trace_duration=trace.trace_duration,
        spans=spans,
        llm=OperationMetrics(**_operation([s for s in trace.spans if s.kind is SpanKind.LLM])),
        tokens=_tokens(billable),
        models=tuple(
            _model_metrics(key, calls, estimates, pricing) for key, calls in models.items()
        ),
        tools=tuple(ToolMetrics(name=name, **_operation(calls)) for name, calls in tools.items()),
        cost=_run_cost(trace, list(estimates.values()), pricing),
    )


def _model_metrics(
    key: tuple[str | None, str | None],
    calls: Sequence[Span],
    estimates: Mapping[UUID, CostEstimate],
    pricing: PricingTable | None,
) -> ModelMetrics:
    billable = [span for span in calls if span.id in estimates]
    return ModelMetrics(
        provider=key[0],
        name=key[1],
        tokens=_tokens(billable),
        estimated_cost=_estimate(
            [estimates[span.id] for span in billable], pricing, has_calls=True
        ),
        **_operation(calls),
    )


def _model_key(span: Span) -> tuple[str | None, str | None]:
    return (span.model.provider, span.model.name) if span.model else (None, None)


def _counted_calls(trace: RunTrace) -> set[UUID]:
    """Return the model calls whose usage counts, as described in ``TokenTotals``."""
    ordered = [span for _, span in trace.walk()]
    containing: set[UUID] = set()  # Spans with a model call somewhere below.
    for span in reversed(ordered):
        parent = trace.parent(span)
        if parent and (span.kind is SpanKind.LLM or span.id in containing):
            containing.add(parent.id)
    counted: set[UUID] = set()
    covered: set[UUID] = set()  # Spans whose usage, or that of an ancestor, includes all below.
    for span in ordered:
        parent = trace.parent(span)
        if parent and parent.id in covered:
            covered.add(span.id)
        elif span.kind is SpanKind.LLM and not span.cached:
            if span.usage is not None:
                covered.add(span.id)
                counted.add(span.id)
            elif span.id not in containing:
                counted.add(span.id)
    return counted


def _run_cost(
    trace: RunTrace, estimates: Sequence[CostEstimate], pricing: PricingTable | None
) -> RunCost:
    info = None
    if pricing is not None:
        info = PricingInfo(
            currency=pricing.currency, source=pricing.source, updated=pricing.updated
        )
    costs = _reported_costs(trace)
    by_currency: dict[str, list[Decimal]] = {}
    for cost in costs:
        by_currency.setdefault(cost.currency, []).append(cost.amount)
    return RunCost(
        estimated=_estimate(
            estimates, pricing, has_calls=any(s.kind is SpanKind.LLM for s in trace.spans)
        ),
        pricing=info,
        reported={currency: sum_amounts(values) for currency, values in by_currency.items()},
        reported_spans=len(costs),
    )


def _reported_costs(trace: RunTrace) -> list[ReportedCost]:
    """Return the outermost reported costs of executed operations."""
    costs = []
    covered: set[UUID] = set()
    for _, span in trace.walk():
        parent = trace.parent(span)
        cost = span.reported_cost
        if parent and parent.id in covered:
            covered.add(span.id)
        elif cost is not None and not span.cached:
            covered.add(span.id)
            costs.append(cost)
    return costs


def _estimate(
    estimates: Sequence[CostEstimate], pricing: PricingTable | None, *, has_calls: bool
) -> EstimatedCost:
    amounts = [estimate.amount for estimate in estimates if estimate.amount is not None]
    known = pricing is not None and has_calls and (bool(amounts) or not estimates)
    return EstimatedCost(
        amount=sum_amounts(amounts) if known else None,
        currency=pricing.currency if pricing else None,
        billable_calls=len(estimates),
        estimated_calls=len(amounts),
        complete=known and len(amounts) == len(estimates),
        unavailable=Counter(e.unavailable for e in estimates if e.unavailable is not None),
        assumptions=tuple(sorted({item for e in estimates for item in e.assumptions})),
    )


def _operation(spans: Sequence[Span]) -> dict[str, object]:
    """Return the fields of ``OperationMetrics``."""
    durations = [span.duration for span in spans if span.duration is not None]
    seconds = [duration.seconds for duration in durations]
    first_tokens = [
        span.time_to_first_token_seconds
        for span in spans
        if span.time_to_first_token_seconds is not None
    ]
    return {
        "calls": len(spans),
        "failed": sum(span.status is SpanStatus.FAILED for span in spans),
        "interrupted": sum(span.status is SpanStatus.INTERRUPTED for span in spans),
        "incomplete": sum(span.status is SpanStatus.INCOMPLETE for span in spans),
        "cached": sum(span.cached for span in spans),
        "calls_with_duration": len(durations),
        "calls_with_measured_duration": sum(
            duration.source is DurationSource.MEASURED for duration in durations
        ),
        "cumulative_duration_seconds": _sum_seconds(seconds),
        "duration": _time_stats(seconds),
        "calls_with_time_to_first_token": len(first_tokens),
        "time_to_first_token": _time_stats(first_tokens),
    }


def _time_stats(seconds: Sequence[float]) -> TimeStats | None:
    if not seconds:
        return None
    total = _sum_seconds(seconds)
    return TimeStats(
        min_seconds=min(seconds),
        mean_seconds=None if total is None else total / len(seconds),
        max_seconds=max(seconds),
    )


def _sum_seconds(seconds: Sequence[float]) -> float | None:
    try:
        return math.fsum(seconds) if seconds else None
    except OverflowError:
        return None


def _tokens(calls: Sequence[Span]) -> TokenTotals:
    usages = [span.usage for span in calls if span.usage is not None]
    return TokenTotals(
        calls=len(calls),
        calls_with_usage=len(usages),
        complete=len(usages) == len(calls)
        and all(u.input_tokens is not None and u.output_tokens is not None for u in usages),
        input_tokens=_sum_known(usage.input_tokens for usage in usages),
        output_tokens=_sum_known(usage.output_tokens for usage in usages),
        total_tokens=_sum_known(usage.total_tokens for usage in usages),
        cached_input_tokens=_sum_known(usage.cached_input_tokens for usage in usages),
        cache_write_tokens=_sum_known(usage.cache_write_tokens for usage in usages),
        reasoning_tokens=_sum_known(usage.reasoning_tokens for usage in usages),
    )


def _sum_known(counts: Iterable[int | None]) -> int | None:
    known = [count for count in counts if count is not None]
    return sum(known) if known else None


__all__ = [
    "EstimatedCost",
    "ModelMetrics",
    "OperationMetrics",
    "PricingInfo",
    "RunCost",
    "RunMetrics",
    "TimeStats",
    "TokenTotals",
    "ToolMetrics",
    "compute_metrics",
]
