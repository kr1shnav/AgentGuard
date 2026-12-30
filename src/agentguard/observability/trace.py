"""Spans of a run, derived from its stored events.

Nothing here is persisted: events remain the only record of an execution. This
module depends on the core models only and contains no framework knowledge
beyond the payload conventions in ``docs/observability-architecture.md``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from functools import cached_property
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from agentguard.core.enums import EventType, RunStatus
from agentguard.core.models import AgentRun, TraceEvent
from agentguard.observability.pricing import ReportedCost
from agentguard.observability.usage import TokenUsage


class SpanKind(StrEnum):
    """Kinds of operation which have the same meaning in every framework."""

    AGENT = "agent"
    LLM = "llm"
    TOOL = "tool"
    HANDOFF = "handoff"
    GUARDRAIL = "guardrail"
    RETRIEVER = "retriever"
    STEP = "step"


class SpanStatus(StrEnum):
    """Observed state of a span. ``INCOMPLETE`` means that no end was recorded."""

    INCOMPLETE = "incomplete"
    COMPLETED = "completed"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


class DurationSource(StrEnum):
    """How a duration was obtained."""

    MEASURED = "measured"
    DERIVED = "derived"


class IssueCode(StrEnum):
    """Kinds of inconsistency in a recorded trace."""

    MISSING_START = "missing_start"
    MISSING_END = "missing_end"
    DUPLICATE_START = "duplicate_start"
    DUPLICATE_END = "duplicate_end"
    MISSING_PARENT = "missing_parent"
    PARENT_CYCLE = "parent_cycle"
    SEQUENCE_GAP = "sequence_gap"
    DUPLICATE_SEQUENCE = "duplicate_sequence"
    NEGATIVE_DURATION = "negative_duration"
    MISSING_RUN_START = "missing_run_start"
    MISSING_RUN_END = "missing_run_end"
    EVENT_AFTER_RUN_END = "event_after_run_end"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class Duration(_Frozen):
    """Elapsed time, measured with a monotonic clock or derived from timestamps."""

    seconds: float = Field(ge=0)
    source: DurationSource


class ModelInfo(_Frozen):
    """The model of a call, as reported by the framework."""

    name: str | None = None
    provider: str | None = None


class ErrorInfo(_Frozen):
    """An error as recorded. The message is absent without content capture."""

    type: str | None = None
    message: str | None = None
    category: str | None = None


class TraceIssue(_Frozen):
    """One inconsistency found while building a trace."""

    code: IssueCode
    sequence: int | None = None
    span_id: UUID | None = None
    detail: str | None = None


class Span(_Frozen):
    """One observed operation of a run.

    ``step_kind`` is the framework's own term for ``kind``. Inputs and outputs
    are not part of a span; they remain in the events ``first_sequence`` to
    ``last_sequence`` with this ``step_id``. A span observed only as finished,
    without a step ID, has the ID of its event.
    """

    id: UUID
    parent_id: UUID | None = None
    kind: SpanKind
    step_kind: str | None = None
    name: str | None = None
    agent: str | None = None
    framework: str | None = None
    status: SpanStatus = SpanStatus.INCOMPLETE
    started_at: datetime | None = None
    ended_at: datetime | None = None
    duration: Duration | None = None
    time_to_first_token_seconds: float | None = None
    model: ModelInfo | None = None
    usage: TokenUsage | None = None
    reported_cost: ReportedCost | None = None
    error: ErrorInfo | None = None
    handled: bool = False
    cached: bool = False
    first_sequence: int
    last_sequence: int
    event_count: int
    attributes: dict[str, Any] = Field(default_factory=dict)


class RunTrace(_Frozen):
    """A run with its spans in the order in which they were first observed.

    ``started_at`` and ``ended_at`` are the earliest and latest event times.
    ``error`` is the error of the run itself.
    """

    run: AgentRun
    spans: tuple[Span, ...] = ()
    issues: tuple[TraceIssue, ...] = ()
    event_count: int = 0
    started_at: datetime | None = None
    ended_at: datetime | None = None
    error: ErrorInfo | None = None

    @property
    def framework(self) -> str | None:
        """Return the framework which the run was observed in."""
        return _text(self.run.metadata, "framework")

    @property
    def run_duration(self) -> Duration | None:
        """Return the duration of the run, measured if the adapter did so."""
        measured = _seconds(self.run.metadata.get("timing"), "duration_seconds")
        if measured is not None:
            return Duration(seconds=measured, source=DurationSource.MEASURED)
        return _derived(self.run.started_at, self.run.finished_at)

    @property
    def trace_duration(self) -> Duration | None:
        """Return the time from the earliest to the latest event."""
        return _derived(self.started_at, self.ended_at)

    def get(self, span_id: UUID) -> Span | None:
        """Return a span by ID."""
        return self._by_id.get(span_id)

    def parent(self, span: Span) -> Span | None:
        """Return the parent, or ``None`` for a root or an unusable parent."""
        parent_id = self._parents.get(span.id)
        return None if parent_id is None else self._by_id[parent_id]

    def ancestors(self, span: Span) -> Iterator[Span]:
        """Yield the enclosing spans, innermost first."""
        parent = self.parent(span)
        while parent is not None:
            yield parent
            parent = self.parent(parent)

    def children(self, span: Span | None = None) -> tuple[Span, ...]:
        """Return the direct children of a span, or the roots."""
        return tuple(self._children.get(None if span is None else span.id, ()))

    def walk(self) -> Iterator[tuple[int, Span]]:
        """Yield every span with its depth, parents before their children."""
        stack = [(0, span) for span in reversed(self.children())]
        while stack:
            depth, span = stack.pop()
            yield depth, span
            stack.extend((depth + 1, child) for child in reversed(self.children(span)))

    @cached_property
    def _by_id(self) -> dict[UUID, Span]:
        return {span.id: span for span in self.spans}

    @cached_property
    def _parents(self) -> dict[UUID, UUID | None]:
        parents, _ = _resolve_parents({span.id: span.parent_id for span in self.spans})
        return parents

    @cached_property
    def _children(self) -> dict[UUID | None, list[Span]]:
        children: dict[UUID | None, list[Span]] = {}
        for span in self.spans:
            children.setdefault(self._parents[span.id], []).append(span)
        return children


_STARTS = {EventType.LLM_STARTED, EventType.TOOL_STARTED, EventType.STEP_STARTED}
_ENDS = {
    EventType.LLM_COMPLETED: SpanStatus.COMPLETED,
    EventType.TOOL_COMPLETED: SpanStatus.COMPLETED,
    EventType.STEP_COMPLETED: SpanStatus.COMPLETED,
    EventType.LLM_FAILED: SpanStatus.FAILED,
    EventType.TOOL_FAILED: SpanStatus.FAILED,
    EventType.STEP_FAILED: SpanStatus.FAILED,
}
_RUN_ENDS = {EventType.RUN_COMPLETED, EventType.RUN_FAILED}
_STEP_KINDS = {
    kind.value: kind
    for kind in (SpanKind.AGENT, SpanKind.HANDOFF, SpanKind.GUARDRAIL, SpanKind.RETRIEVER)
}
# Descriptive payload keys which are neither content nor a field of the span.
_ATTRIBUTES = ("source", "tool_call_id", "handoff", "guardrail", "agent_config", "tags")


@dataclass(slots=True)
class _OpenSpan:
    """The fields of a span collected so far."""

    fields: dict[str, Any]
    has_start: bool = False
    attributes: dict[str, Any] = field(default_factory=dict)


class TraceBuilder:
    """Derive a ``RunTrace`` from events added one at a time in sequence order.

    No inputs or outputs are retained, so memory grows with the number of spans.
    """

    def __init__(self, run: AgentRun) -> None:
        self._run = run
        self._spans: dict[UUID, _OpenSpan] = {}
        self._issues: list[TraceIssue] = []
        self._count = 0
        self._sequence = 0
        self._first: datetime | None = None
        self._last: datetime | None = None
        self._has_run_start = False
        self._has_run_end = False
        self._error: ErrorInfo | None = None
        # Spans identified by a step ID rather than by their only event.
        self._stepped: set[UUID] = set()

    def add(self, event: TraceEvent) -> None:
        """Add the next event of the run."""
        if event.run_id != self._run.id:
            raise ValueError(f"event {event.id} belongs to run {event.run_id}")
        if event.sequence < self._sequence:
            raise ValueError("events must be added in sequence order")
        self._check_sequence(event)
        self._count += 1
        self._first = min(self._first or event.timestamp, event.timestamp)
        self._last = max(self._last or event.timestamp, event.timestamp)

        kind = event.event_type
        if self._has_run_end:
            self._issue(IssueCode.EVENT_AFTER_RUN_END, event, detail=kind)
        if kind == EventType.RUN_STARTED:
            self._has_run_start = True
        elif kind in _RUN_ENDS:
            self._has_run_end = True
            self._error = _error(event.payload)
        elif kind in _STARTS:
            self._start(event)
        elif kind in _ENDS:
            self._end(event, _ENDS[EventType(kind)])
        elif event.step_id in self._spans:
            self._count_event(self._spans[event.step_id], event)

    def build(self) -> RunTrace:
        """Return the trace of the events added so far."""
        issues = list(self._issues)
        status = self._run.status
        finished = status not in (RunStatus.PENDING, RunStatus.RUNNING)
        if not self._has_run_start and (self._count or finished):
            issues.append(TraceIssue(code=IssueCode.MISSING_RUN_START))
        if status in (RunStatus.COMPLETED, RunStatus.FAILED) and not self._has_run_end:
            issues.append(TraceIssue(code=IssueCode.MISSING_RUN_END))

        spans = []
        for collected in self._spans.values():
            span = Span(**collected.fields, attributes=collected.attributes)
            spans.append(span)
            observed_once = span.id not in self._stepped or span.kind is SpanKind.HANDOFF
            if not collected.has_start and not observed_once:
                issues.append(_span_issue(IssueCode.MISSING_START, span))
            if span.status is SpanStatus.INCOMPLETE and finished:
                issues.append(_span_issue(IssueCode.MISSING_END, span))
            if span.started_at and span.ended_at and span.ended_at < span.started_at:
                issues.append(_span_issue(IssueCode.NEGATIVE_DURATION, span))
        _, problems = _resolve_parents({span.id: span.parent_id for span in spans})
        issues += [
            _span_issue(problems[span.id], span, detail=str(span.parent_id))
            for span in spans
            if span.id in problems
        ]
        return RunTrace(
            run=self._run,
            spans=tuple(spans),
            issues=tuple(issues),
            event_count=self._count,
            started_at=self._first,
            ended_at=self._last,
            error=self._error,
        )

    def _check_sequence(self, event: TraceEvent) -> None:
        if event.sequence == self._sequence and self._count:
            self._issue(IssueCode.DUPLICATE_SEQUENCE, event)
        elif event.sequence > self._sequence + 1:
            missing = event.sequence - self._sequence - 1
            self._issue(IssueCode.SEQUENCE_GAP, event, detail=f"{missing} missing")
        self._sequence = event.sequence

    def _start(self, event: TraceEvent) -> None:
        span = self._span(event)
        self._count_event(span, event)
        if span.has_start:
            self._issue(IssueCode.DUPLICATE_START, event)
            return
        span.has_start = True
        span.fields["started_at"] = event.timestamp
        if span.fields.get("duration") is None:
            # Concurrent callbacks can record the end first.
            span.fields["duration"] = _derived(event.timestamp, span.fields.get("ended_at"))
        self._describe(span, event)

    def _end(self, event: TraceEvent, status: SpanStatus) -> None:
        span = self._span(event)
        self._count_event(span, event)
        fields, payload = span.fields, event.payload
        if "ended_at" in fields:
            self._issue(IssueCode.DUPLICATE_END, event)
            return
        self._describe(span, event)
        if status is SpanStatus.FAILED and payload.get("control_flow") is True:
            status = SpanStatus.INTERRUPTED
        timing = payload.get("timing")
        measured = _seconds(timing, "duration_seconds")
        fields.update(
            status=status,
            ended_at=event.timestamp,
            duration=(
                _derived(fields.get("started_at"), event.timestamp)
                if measured is None
                else Duration(seconds=measured, source=DurationSource.MEASURED)
            ),
            time_to_first_token_seconds=_seconds(timing, "time_to_first_token_seconds"),
            usage=TokenUsage.from_payload(payload.get("usage")),
            reported_cost=ReportedCost.from_payload(payload.get("cost")),
            error=_error(payload),
            handled=payload.get("handled") is True,
            cached=payload.get("cached") is True,
        )

    def _span(self, event: TraceEvent) -> _OpenSpan:
        span_id = event.step_id or event.id
        if event.step_id is not None:
            self._stepped.add(event.step_id)
        span = self._spans.get(span_id)
        if span is None:
            fields = {
                "id": span_id,
                "kind": _span_kind(event),
                "first_sequence": event.sequence,
                "last_sequence": event.sequence,
                "event_count": 0,
            }
            span = self._spans[span_id] = _OpenSpan(fields)
        return span

    @staticmethod
    def _count_event(span: _OpenSpan, event: TraceEvent) -> None:
        span.fields["last_sequence"] = event.sequence
        span.fields["event_count"] += 1

    def _describe(self, span: _OpenSpan, event: TraceEvent) -> None:
        """Add the description in an event; an end may complete that of the start."""
        payload, fields = event.payload, span.fields
        source = payload.get("source")
        described = {
            "name": _text(payload, "name"),
            "agent": _text(payload, "agent"),
            "step_kind": _text(payload, "step_kind"),
            "parent_id": _uuid(payload.get("parent_step_id")),
            "framework": _text(source, "framework") or _text(self._run.metadata, "framework"),
        }
        fields.update({key: value for key, value in described.items() if value is not None})
        model = payload.get("model")
        known: ModelInfo | None = fields.get("model")
        name = _text(model, "name") or (known.name if known else None)
        provider = _text(model, "provider") or (known.provider if known else None)
        if name or provider:
            fields["model"] = ModelInfo(name=name, provider=provider)
        span.attributes.update({key: payload[key] for key in _ATTRIBUTES if key in payload})

    def _issue(self, code: IssueCode, event: TraceEvent, detail: str | None = None) -> None:
        self._issues.append(
            TraceIssue(code=code, sequence=event.sequence, span_id=event.step_id, detail=detail)
        )


def build_trace(run: AgentRun, events: Iterable[TraceEvent]) -> RunTrace:
    """Derive the trace of ``run`` from its events in sequence order."""
    builder = TraceBuilder(run)
    for event in events:
        builder.add(event)
    return builder.build()


def _span_kind(event: TraceEvent) -> SpanKind:
    if event.event_type.startswith("llm_"):
        return SpanKind.LLM
    if event.event_type.startswith("tool_"):
        return SpanKind.TOOL
    return _STEP_KINDS.get(_text(event.payload, "step_kind") or "", SpanKind.STEP)


def _span_issue(code: IssueCode, span: Span, detail: str | None = None) -> TraceIssue:
    return TraceIssue(code=code, sequence=span.last_sequence, span_id=span.id, detail=detail)


def _resolve_parents(
    declared: Mapping[UUID, UUID | None],
) -> tuple[dict[UUID, UUID | None], dict[UUID, IssueCode]]:
    """Return usable parents, and the spans whose declared parent is unusable.

    One span of a cycle, the first observed, becomes a root.
    """
    parents = dict(declared)
    problems: dict[UUID, IssueCode] = {}
    for span_id, parent_id in declared.items():
        if parent_id is not None and parent_id not in declared:
            parents[span_id] = None
            problems[span_id] = IssueCode.MISSING_PARENT
    order = {span_id: position for position, span_id in enumerate(declared)}
    checked: set[UUID] = set()
    for span_id in declared:
        path: list[UUID] = []
        on_path: set[UUID] = set()
        current: UUID | None = span_id
        while current is not None and current not in checked:
            if current in on_path:
                first = min(path[path.index(current) :], key=order.__getitem__)
                parents[first] = None
                problems[first] = IssueCode.PARENT_CYCLE
                break
            path.append(current)
            on_path.add(current)
            current = parents[current]
        checked.update(path)
    return parents, problems


def _error(payload: Mapping[str, Any]) -> ErrorInfo | None:
    error = payload.get("error")
    if not isinstance(error, Mapping):
        return None
    return ErrorInfo(
        type=_text(error, "type"),
        message=_text(error, "message"),
        category=_text(error, "category"),
    )


def _derived(start: datetime | None, end: datetime | None) -> Duration | None:
    if start is None or end is None or end < start:
        return None
    return Duration(seconds=(end - start).total_seconds(), source=DurationSource.DERIVED)


def _seconds(values: Any, key: str) -> float | None:
    value = values.get(key) if isinstance(values, Mapping) else None
    if type(value) not in (int, float):
        return None
    try:
        seconds = float(value)
    except OverflowError:
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def _text(values: Any, key: str) -> str | None:
    value = values.get(key) if isinstance(values, Mapping) else None
    return value if isinstance(value, str) and value else None


def _uuid(value: Any) -> UUID | None:
    try:
        return UUID(value) if isinstance(value, str) else None
    except ValueError:
        return None


__all__ = [
    "Duration",
    "DurationSource",
    "ErrorInfo",
    "IssueCode",
    "ModelInfo",
    "RunTrace",
    "Span",
    "SpanKind",
    "SpanStatus",
    "TraceBuilder",
    "TraceIssue",
    "build_trace",
]
