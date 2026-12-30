import time
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import pytest

from agentguard.core.enums import RunStatus
from agentguard.core.models import AgentRun
from agentguard.observability.metrics import RunMetrics, TokenTotals, compute_metrics
from agentguard.observability.trace import (
    Duration,
    DurationSource,
    ModelInfo,
    RunTrace,
    Span,
    SpanKind,
    SpanStatus,
)
from agentguard.observability.usage import TokenUsage

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def span(kind=SpanKind.LLM, seconds=None, ttft=None, model=None, tokens=None, **fields) -> Span:
    """Build a span; ``tokens`` is (input, output) and ``model`` (provider, name)."""
    if tokens is not None:
        fields["usage"] = TokenUsage.from_payload(
            {"input_tokens": tokens[0], "output_tokens": tokens[1]}
        )
    if model is not None:
        fields["model"] = ModelInfo(provider=model[0], name=model[1])
    if seconds is not None:
        fields.setdefault("duration", Duration(seconds=seconds, source=DurationSource.MEASURED))
    values = {
        "id": uuid4(),
        "status": SpanStatus.COMPLETED,
        "first_sequence": 1,
        "last_sequence": 1,
        "event_count": 1,
        **fields,
    }
    return Span(kind=kind, time_to_first_token_seconds=ttft, **values)


def trace(*spans: Span, **run) -> RunTrace:
    values = {"agent_name": "a", "status": RunStatus.COMPLETED, "started_at": T0, **run}
    return RunTrace(run=AgentRun(**values), spans=spans)


def test_empty_run_has_no_invented_values() -> None:
    empty = trace(status=RunStatus.RUNNING)
    metrics = compute_metrics(empty)
    assert (metrics.run_id, metrics.status) == (empty.run.id, RunStatus.RUNNING)
    assert metrics.run_duration is None and metrics.trace_duration is None
    assert (metrics.spans, metrics.models, metrics.tools) == ({}, (), ())
    assert metrics.llm.calls == 0
    assert metrics.llm.duration is None and metrics.llm.cumulative_duration_seconds is None
    assert metrics.tokens == TokenTotals()
    assert metrics.tokens.input_tokens is None


def test_run_and_trace_durations_are_separate() -> None:
    recorded = trace(finished_at=T0 + timedelta(seconds=9)).model_copy(
        update={"started_at": T0, "ended_at": T0 + timedelta(seconds=7)}
    )
    metrics = compute_metrics(recorded)
    assert metrics.run_duration.seconds == 9
    assert metrics.trace_duration.seconds == 7


def test_span_counts_by_kind_and_status() -> None:
    metrics = compute_metrics(
        trace(
            span(SpanKind.TOOL),
            span(SpanKind.TOOL, status=SpanStatus.FAILED),
            span(SpanKind.TOOL, status=SpanStatus.FAILED),
            span(SpanKind.STEP, status=SpanStatus.INTERRUPTED),
        )
    )
    assert metrics.spans == {
        SpanKind.TOOL: {SpanStatus.COMPLETED: 1, SpanStatus.FAILED: 2},
        SpanKind.STEP: {SpanStatus.INTERRUPTED: 1},
    }


def test_overlapping_calls_have_cumulative_time() -> None:
    derived = Duration(seconds=3, source=DurationSource.DERIVED)
    (tool,) = compute_metrics(
        trace(
            span(SpanKind.TOOL, seconds=2, name="t", started_at=T0),
            span(SpanKind.TOOL, duration=derived, name="t", started_at=T0),
            span(SpanKind.TOOL, name="t", status=SpanStatus.INCOMPLETE),
            span(SpanKind.TOOL, name="t", seconds=1, status=SpanStatus.FAILED),
        )
    ).tools
    assert (tool.name, tool.calls, tool.failed, tool.incomplete) == ("t", 4, 1, 1)
    assert (tool.calls_with_duration, tool.calls_with_measured_duration) == (3, 2)
    assert tool.cumulative_duration_seconds == 6
    assert tool.duration.model_dump() == {"min_seconds": 1, "mean_seconds": 2, "max_seconds": 3}


def test_zero_duration_is_known() -> None:
    llm = compute_metrics(trace(span(seconds=0, ttft=0.0), span())).llm
    assert (llm.calls_with_duration, llm.cumulative_duration_seconds) == (1, 0)
    assert llm.calls_with_time_to_first_token == 1
    assert llm.time_to_first_token.mean_seconds == 0


def test_time_to_first_token() -> None:
    llm = compute_metrics(trace(span(ttft=0.5), span(ttft=1.5), span())).llm
    assert (llm.calls, llm.calls_with_time_to_first_token) == (3, 2)
    assert llm.time_to_first_token.model_dump() == {
        "min_seconds": 0.5,
        "mean_seconds": 1.0,
        "max_seconds": 1.5,
    }


def test_unrepresentable_sum_of_durations_is_unknown() -> None:
    llm = compute_metrics(trace(span(seconds=1.7e308), span(seconds=1.7e308))).llm
    assert llm.cumulative_duration_seconds is None
    assert llm.duration.mean_seconds is None and llm.duration.max_seconds == 1.7e308


def test_groups_by_provider_and_model_in_order_of_first_call() -> None:
    metrics = compute_metrics(
        trace(
            span(model=("p2", "m"), tokens=(1, 1)),
            span(model=("p1", "m"), tokens=(2, 2)),
            span(tokens=(4, 4)),
            span(model=("p1", None), tokens=(8, 8)),
            span(model=("p2", "m"), tokens=(16, 16)),
            span(SpanKind.TOOL),
            span(SpanKind.TOOL, name="t"),
        )
    )
    assert [(m.provider, m.name, m.calls, m.tokens.input_tokens) for m in metrics.models] == [
        ("p2", "m", 2, 17),
        ("p1", "m", 1, 2),
        (None, None, 1, 4),
        ("p1", None, 1, 8),
    ]
    assert metrics.tokens.input_tokens == 31
    assert [tool.name for tool in metrics.tools] == [None, "t"]


def test_partial_usage_is_marked_and_zero_is_not_unknown() -> None:
    zero = TokenUsage(input_tokens=0, output_tokens=0, total_tokens=0, cached_input_tokens=0)
    tokens = compute_metrics(trace(span(usage=zero))).tokens
    assert (tokens.input_tokens, tokens.cached_input_tokens) == (0, 0)
    assert tokens.reasoning_tokens is None and tokens.complete

    tokens = compute_metrics(trace(span(usage=zero), span(status=SpanStatus.FAILED))).tokens
    assert (tokens.calls, tokens.calls_with_usage, tokens.complete) == (2, 1, False)

    only_total = TokenUsage(total_tokens=5)
    tokens = compute_metrics(trace(span(usage=only_total), span(tokens=(1, 2)))).tokens
    assert (tokens.input_tokens, tokens.output_tokens, tokens.total_tokens) == (1, 2, 8)
    assert (tokens.calls_with_usage, tokens.complete) == (2, False)


def test_cached_answers_are_operations_without_tokens() -> None:
    metrics = compute_metrics(trace(span(tokens=(5, 5)), span(tokens=(5, 5), cached=True)))
    assert (metrics.llm.calls, metrics.llm.cached) == (2, 1)
    assert (metrics.tokens.calls, metrics.tokens.input_tokens) == (1, 5)
    assert metrics.tokens.complete


def test_usage_of_nested_calls_is_counted_once() -> None:
    outer = span(tokens=(10, 1), model=("p", "outer"))
    step = span(SpanKind.STEP, parent_id=outer.id)
    inner = span(tokens=(9, 1), parent_id=step.id, model=("p", "inner"))
    innermost = span(parent_id=inner.id)
    # The order of the spans does not matter.
    metrics = compute_metrics(trace(innermost, inner, step, outer))
    assert metrics.llm.calls == 3
    assert (metrics.tokens.calls, metrics.tokens.input_tokens) == (1, 10)
    assert metrics.tokens.complete
    by_name = {model.name: model for model in metrics.models}
    assert by_name["inner"].calls == 1 and by_name["inner"].tokens.calls == 0
    assert by_name["inner"].tokens.input_tokens is None


def test_outer_call_without_usage_is_represented_by_inner_calls() -> None:
    outer = span()
    step = span(SpanKind.STEP, parent_id=outer.id)
    calls = [span(tokens=(3, 1), parent_id=step.id) for _ in range(2)]
    tokens = compute_metrics(trace(outer, step, *calls)).tokens
    assert (tokens.calls, tokens.input_tokens, tokens.complete) == (2, 6, True)

    tokens = compute_metrics(trace(outer, step, calls[0], span(parent_id=step.id))).tokens
    assert (tokens.calls, tokens.calls_with_usage, tokens.complete) == (2, 1, False)


def test_cached_outer_call_does_not_hide_an_executed_one() -> None:
    outer = span(tokens=(10, 1), cached=True)
    tokens = compute_metrics(trace(outer, span(tokens=(3, 1), parent_id=outer.id))).tokens
    assert (tokens.calls, tokens.input_tokens) == (1, 3)


def test_unusable_parents_do_not_hide_calls() -> None:
    first, second = uuid4(), uuid4()
    tokens = compute_metrics(
        trace(
            span(tokens=(1, 1), parent_id=uuid4()),
            span(SpanKind.STEP, id=first, parent_id=second),
            span(tokens=(2, 1), id=second, parent_id=first),
        )
    ).tokens
    assert (tokens.calls, tokens.input_tokens) == (2, 3)


def test_large_counts_are_exact_and_survive_json() -> None:
    metrics = compute_metrics(trace(span(tokens=(2**80, 1)), span(tokens=(1, 0))))
    assert metrics.tokens.input_tokens == 2**80 + 1
    assert RunMetrics.model_validate_json(metrics.model_dump_json()) == metrics


@pytest.mark.parametrize("nested", [False, True])
def test_time_is_linear_in_spans(nested) -> None:
    spans: list[Span] = []
    parent: UUID | None = None
    for number in range(50_000):
        kind = SpanKind.LLM if number % 2 else SpanKind.STEP
        spans.append(span(kind, seconds=1, parent_id=parent, model=("p", f"m{number % 7}")))
        parent = spans[-1].id if nested else None
    recorded = trace(*spans)
    started = time.perf_counter()
    metrics = compute_metrics(recorded)
    # Generous: quadratic behaviour would take minutes.
    assert time.perf_counter() - started < 10
    assert metrics.llm.calls == 25_000
    assert metrics.tokens.calls == (1 if nested else 25_000)
