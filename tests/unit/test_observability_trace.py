import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from uuid import UUID, uuid4

import pytest

from agentguard.core.enums import RunStatus
from agentguard.core.models import AgentRun, TraceEvent
from agentguard.observability import (
    DurationSource,
    IssueCode,
    RunTrace,
    SpanKind,
    SpanStatus,
    TokenUsage,
    TraceBuilder,
    build_trace,
    compute_metrics,
)

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


class Recording:
    """Build the events of one run, one second apart."""

    def __init__(self, status: RunStatus = RunStatus.COMPLETED, **metadata) -> None:
        self.run = AgentRun(
            agent_name="a",
            status=status,
            started_at=T0,
            finished_at=T0 + timedelta(seconds=60),
            metadata={"framework": "custom", **metadata},
        )
        self.events: list[TraceEvent] = []

    def add(self, event_type, step_id=None, *, at=None, sequence=None, **payload) -> TraceEvent:
        number = len(self.events) + 1
        event = TraceEvent(
            run_id=self.run.id,
            step_id=step_id,
            sequence=number if sequence is None else sequence,
            event_type=event_type,
            timestamp=T0 + timedelta(seconds=number if at is None else at),
            payload=payload,
        )
        self.events.append(event)
        return event

    def step(self, kind, step_id=None, parent=None, end="completed", **payload) -> UUID:
        step_id = step_id or uuid4()
        parent_id = None if parent is None else str(parent)
        self.add(f"{kind}_started", step_id, parent_step_id=parent_id, **payload)
        self.add(f"{kind}_{end}", step_id, parent_step_id=parent_id, **payload)
        return step_id

    def trace(self) -> RunTrace:
        return build_trace(self.run, self.events)


def codes(trace: RunTrace) -> list[IssueCode]:
    return [issue.code for issue in trace.issues]


def test_spans_of_a_complete_run() -> None:
    recording = Recording()
    agent, llm = uuid4(), uuid4()
    recording.add("run_started")
    recording.add("step_started", agent, step_kind="agent", name="Helper", input="secret")
    recording.add(
        "llm_started", llm, parent_step_id=str(agent), step_kind="llm", model={"provider": "p"}
    )
    recording.add(
        "llm_completed",
        llm,
        parent_step_id=str(agent),
        name="gpt",
        model={"name": "gpt"},
        usage={"input_tokens": 3, "output_tokens": 2},
        source={"framework": "x", "execution_id": "e"},
        output="secret",
    )
    recording.add("step_completed", agent, step_kind="agent", name="Helper")
    recording.add("run_completed")
    trace = recording.trace()

    assert trace.issues == ()
    assert trace.event_count == 6
    assert trace.framework == "custom"
    assert [(depth, span.kind) for depth, span in trace.walk()] == [
        (0, SpanKind.AGENT),
        (1, SpanKind.LLM),
    ]
    parent, call = trace.spans
    assert trace.parent(call) == parent and trace.parent(parent) is None
    assert trace.children() == (parent,) and trace.children(parent) == (call,)
    assert (call.model.name, call.model.provider, call.name) == ("gpt", "p", "gpt")
    assert call.usage == TokenUsage(input_tokens=3, output_tokens=2, total_tokens=5)
    assert (call.first_sequence, call.last_sequence, call.event_count) == (3, 4, 2)
    assert call.duration.seconds == 1 and call.duration.source is DurationSource.DERIVED
    assert (call.framework, parent.framework) == ("x", "custom")
    assert parent.duration.seconds == 3
    assert trace.trace_duration.seconds == 5
    assert "secret" not in trace.model_dump_json()
    assert RunTrace.model_validate_json(trace.model_dump_json()) == recording.trace()


@pytest.mark.parametrize(
    ("event", "step_kind", "kind"),
    [
        ("tool", None, SpanKind.TOOL),
        ("llm", "chat_model", SpanKind.LLM),
        ("step", "handoff", SpanKind.HANDOFF),
        ("step", "guardrail", SpanKind.GUARDRAIL),
        ("step", "retriever", SpanKind.RETRIEVER),
        ("step", "chain", SpanKind.STEP),
        ("step", "tool", SpanKind.STEP),
        ("step", None, SpanKind.STEP),
    ],
)
def test_kinds_keep_the_term_of_the_framework(event, step_kind, kind) -> None:
    recording = Recording()
    recording.step(event, step_kind=step_kind)
    (span,) = recording.trace().spans
    assert (span.kind, span.step_kind) == (kind, step_kind)


def test_failures_and_control_flow() -> None:
    recording = Recording()
    error = {"type": "ValueError", "message": "bad", "category": "timeout"}
    recording.step("tool", end="failed", error=error, handled=True)
    recording.step("step", end="failed", error={"type": "Interrupt"}, control_flow=True)
    failed, interrupted = recording.trace().spans
    assert failed.status is SpanStatus.FAILED and failed.handled
    assert failed.error.model_dump() == error
    assert interrupted.status is SpanStatus.INTERRUPTED


def test_end_without_step_id_is_a_span_of_its_own() -> None:
    recording = Recording()
    recording.add("run_started")
    first = recording.add("step_completed", name="node", step_kind="node")
    recording.add("step_completed", name="node", step_kind="node")
    recording.add("agent_message", message="hi")
    recording.add("run_completed")
    trace = recording.trace()
    assert trace.issues == ()
    assert [span.name for span in trace.spans] == ["node", "node"]
    assert trace.spans[0].id == first.id
    assert trace.spans[0].started_at is None and trace.spans[0].duration is None


def test_annotations_do_not_change_a_span() -> None:
    recording = Recording()
    recording.add("run_started")
    step = recording.step("step", name="chain")
    recording.add("custom", step, name="progress", step_kind="agent")
    recording.add("custom", uuid4(), name="unknown step")
    recording.add("run_completed")
    trace = recording.trace()
    (span,) = trace.spans
    assert trace.issues == ()
    assert (span.name, span.kind, span.status) == ("chain", SpanKind.STEP, SpanStatus.COMPLETED)
    assert (span.event_count, span.last_sequence) == (3, 4)
    assert span.duration.seconds == 1


def test_measured_values_take_precedence_over_timestamps() -> None:
    recording = Recording(timing={"duration_seconds": 1.5})
    timing = {"duration_seconds": 0.25, "time_to_first_token_seconds": 0.1}
    recording.add("llm_started", step := uuid4())
    recording.add("llm_completed", step, timing=timing)
    trace = recording.trace()
    assert trace.spans[0].duration.model_dump() == {"seconds": 0.25, "source": "measured"}
    assert trace.spans[0].time_to_first_token_seconds == 0.1
    assert trace.run_duration.model_dump() == {"seconds": 1.5, "source": "measured"}
    recording.run.metadata.clear()
    assert recording.trace().run_duration.model_dump() == {"seconds": 60, "source": "derived"}


def test_missing_ends_and_starts() -> None:
    recording = Recording(RunStatus.FAILED)
    recording.add("run_started")
    recording.add("step_started", uuid4())
    recording.add("tool_completed", uuid4())
    recording.add("step_completed", uuid4(), step_kind="handoff")
    recording.add("run_failed", error={"type": "E"})
    trace = recording.trace()
    assert codes(trace) == [IssueCode.MISSING_END, IssueCode.MISSING_START]
    assert trace.error.type == "E"
    recording.run = recording.run.model_copy(update={"status": RunStatus.RUNNING})
    assert codes(recording.trace()) == [IssueCode.MISSING_START]


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (RunStatus.COMPLETED, [IssueCode.MISSING_RUN_START, IssueCode.MISSING_RUN_END]),
        (RunStatus.CANCELLED, [IssueCode.MISSING_RUN_START]),
        (RunStatus.TIMED_OUT, [IssueCode.MISSING_RUN_START]),
        (RunStatus.PENDING, []),
    ],
)
def test_run_without_events(status, expected) -> None:
    trace = Recording(status).trace()
    assert codes(trace) == expected
    assert trace.trace_duration is None and list(trace.walk()) == []


def test_duplicates_count_once() -> None:
    recording = Recording()
    step = uuid4()
    recording.add("run_started")
    recording.add("tool_started", step, name="first")
    recording.add("tool_started", step, name="second")
    recording.add("tool_completed", step, usage={"input_tokens": 1})
    recording.add("tool_failed", step, usage={"input_tokens": 9})
    recording.add("run_completed")
    recording.add("custom")
    trace = recording.trace()
    assert codes(trace) == [
        IssueCode.DUPLICATE_START,
        IssueCode.DUPLICATE_END,
        IssueCode.EVENT_AFTER_RUN_END,
    ]
    (span,) = trace.spans
    assert (span.name, span.status) == ("first", SpanStatus.COMPLETED)
    assert span.usage.input_tokens == 1
    assert span.started_at == T0 + timedelta(seconds=2)


def test_sequence_problems() -> None:
    recording = Recording()
    recording.add("run_started", sequence=2)
    recording.add("custom", sequence=2)
    recording.add("run_completed", sequence=5)
    trace = recording.trace()
    assert [(issue.code, issue.detail) for issue in trace.issues] == [
        (IssueCode.SEQUENCE_GAP, "1 missing"),
        (IssueCode.DUPLICATE_SEQUENCE, None),
        (IssueCode.SEQUENCE_GAP, "2 missing"),
    ]
    builder = TraceBuilder(recording.run)
    builder.add(recording.events[-1])
    with pytest.raises(ValueError, match="sequence order"):
        builder.add(recording.events[0])
    with pytest.raises(ValueError, match="belongs to run"):
        TraceBuilder(AgentRun(agent_name="other")).add(recording.events[0])


def test_clock_set_back_leaves_the_duration_unknown() -> None:
    recording = Recording()
    step = uuid4()
    recording.add("run_started", at=0)
    recording.add("tool_started", step, at=10)
    recording.add("tool_completed", step, at=5)
    recording.add("run_completed", at=6)
    trace = recording.trace()
    assert codes(trace) == [IssueCode.NEGATIVE_DURATION]
    assert trace.spans[0].duration is None
    assert trace.trace_duration.seconds == 10


def test_unusable_parents_make_roots_and_are_reported() -> None:
    recording = Recording()
    recording.add("run_started")
    first, second, third, lonely = (uuid4() for _ in range(4))
    recording.step("step", first, parent=third)
    recording.step("step", second, parent=first)
    recording.step("step", third, parent=second)
    recording.step("tool", lonely, parent=(missing := uuid4()))
    recording.step("tool", parent="not-an-id")
    recording.step("tool", own := uuid4(), parent=own)
    recording.add("run_completed")
    trace = recording.trace()
    assert sorted(codes(trace)) == [
        IssueCode.MISSING_PARENT,
        IssueCode.PARENT_CYCLE,
        IssueCode.PARENT_CYCLE,
    ]
    assert trace.get(lonely).parent_id == missing
    assert [span.id for span in trace.children()][:2] == [first, lonely]
    assert [span.id for span in trace.ancestors(trace.get(third))] == [second, first]
    assert len(list(trace.walk())) == len(trace.spans) == 6


def test_parent_recorded_after_its_child_is_found() -> None:
    recording = Recording()
    parent = uuid4()
    child = recording.step("tool", parent=parent)
    recording.step("step", parent)
    trace = recording.trace()
    assert trace.parent(trace.get(child)).id == parent


def test_unexpected_payloads_are_ignored() -> None:
    recording = Recording(timing=[1])
    recording.step(
        "llm",
        name=5,
        step_kind=[],
        model="gpt",
        usage={"input_tokens": True, "output_tokens": -1, "input_token_details": 3},
        error="text",
        timing={"duration_seconds": float("nan"), "time_to_first_token_seconds": -1},
        source=None,
        handled="yes",
    )
    (span,) = recording.trace().spans
    assert (span.name, span.model, span.usage, span.error) == (None, None, None, None)
    assert span.handled is False
    assert span.duration.source is DurationSource.DERIVED
    assert span.time_to_first_token_seconds is None


def test_reported_cost_is_read_from_the_end_of_a_call() -> None:
    recording = Recording()
    recording.step("llm", cost={"amount": 0.1, "currency": "EUR"})
    recording.step("llm", cost={"amount": "0.1", "currency": "euro"})
    trace = recording.trace()
    assert [str(s.reported_cost and s.reported_cost.amount) for s in trace.spans] == ["0.1", "None"]
    cost = compute_metrics(trace).cost
    assert cost.reported == {"EUR": Decimal("0.1")}
    assert cost.estimated.amount is None and cost.pricing is None
    assert RunTrace.model_validate_json(trace.model_dump_json()) == trace


def test_deep_traces_do_not_recurse() -> None:
    recording = Recording()
    parent = None
    for _ in range(5000):
        step = uuid4()
        recording.add("step_started", step, parent_step_id=str(parent) if parent else None)
        parent = step
    trace = recording.trace()
    assert max(depth for depth, _ in trace.walk()) == 4999


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (None, None),
        ({}, None),
        ({"total_tokens": 0}, {"total_tokens": 0}),
        ({"input_tokens": 1}, {"input_tokens": 1}),
        (
            {
                "input_tokens": 10,
                "output_tokens": 5,
                "input_token_details": {"cache_read": 4, "cache_creation": 1},
                "output_token_details": {"reasoning": 2},
            },
            {
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
                "cached_input_tokens": 4,
                "cache_write_tokens": 1,
                "reasoning_tokens": 2,
            },
        ),
        (
            {
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 16,
                "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
            {
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 16,
                "cached_input_tokens": 0,
                "cache_write_tokens": 0,
                "reasoning_tokens": 0,
            },
        ),
    ],
)
def test_token_usage_keeps_unknown_apart_from_zero(usage, expected) -> None:
    result = TokenUsage.from_payload(usage)
    assert (result and result.model_dump(exclude_none=True)) == expected


def test_package_is_independent_of_frameworks_and_integrations() -> None:
    script = """
import sys
import agentguard.observability
loaded = {name.split(".")[0] for name in sys.modules}
assert not loaded & {"langchain_core", "langgraph", "agents", "openai"}, loaded
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_many_parent_cycles_are_resolved_in_linear_time() -> None:
    recording = Recording()
    for _ in range(10_000):
        first, second = uuid4(), uuid4()
        recording.add("tool_started", first, parent_step_id=str(second))
        recording.add("tool_started", second, parent_step_id=str(first))
    started = time.perf_counter()
    trace = recording.trace()
    # Searching all spans for each cycle took well over 10 s.
    assert time.perf_counter() - started < 6
    assert codes(trace).count(IssueCode.PARENT_CYCLE) == 10_000
    assert [span.id for span in trace.children()] == [span.id for span in trace.spans[::2]]
