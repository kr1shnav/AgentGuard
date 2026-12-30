"""Failure diagnostics derived from a trace."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from agentguard.core.enums import ErrorCategory, RunStatus
from agentguard.observability.trace import ErrorInfo, RunTrace, Span, SpanKind, SpanStatus


class Failure(BaseModel):
    """One failed span and where it is.

    ``path`` names the enclosing spans from the root to the span itself; a span
    without a name is given by its kind. ``recovered`` means that the execution
    continued successfully: the failure was handled, or an enclosing span or the
    run completed. ``origin`` means that no direct child failed without being
    handled, so the failure was not observed at any deeper place. That is a fact
    about the trace, not a statement about the root cause.
    """

    model_config = ConfigDict(frozen=True)

    span_id: UUID
    parent_id: UUID | None
    kind: SpanKind
    name: str | None
    agent: str | None
    framework: str | None
    path: tuple[str, ...]
    error: ErrorInfo | None
    category: ErrorCategory
    handled: bool
    recovered: bool
    origin: bool
    sequence: int
    failed_at: datetime | None


class FailureReport(BaseModel):
    """The failures of one run, parents before their children.

    ``error`` is the error of the run itself. ``incomplete`` lists spans without
    a recorded end in a run which did not complete; if no span is reported as
    failed, they show where the run stopped.
    """

    model_config = ConfigDict(frozen=True)

    run_id: UUID
    status: RunStatus
    error: ErrorInfo | None
    category: ErrorCategory | None
    failures: tuple[Failure, ...]
    incomplete: tuple[UUID, ...]

    @property
    def origins(self) -> tuple[Failure, ...]:
        """Return the deepest failures from which the run did not recover."""
        return tuple(item for item in self.failures if item.origin and not item.recovered)

    @property
    def recovered(self) -> tuple[Failure, ...]:
        """Return the failures after which the execution continued."""
        return tuple(item for item in self.failures if item.recovered)

    def count_by_kind(self) -> dict[SpanKind, int]:
        """Count failed spans by kind."""
        return dict(Counter(item.kind for item in self.failures))

    def count_by_category(self) -> dict[ErrorCategory, int]:
        """Count failed spans by category."""
        return dict(Counter(item.category for item in self.failures))


def diagnose(trace: RunTrace) -> FailureReport:
    """Locate the failures of a run."""
    status = trace.run.status
    failures: list[Failure] = []
    # Spans below which the execution is known to have continued.
    recovered: set[UUID] = set()
    for _, span in trace.walk():
        parent = trace.parent(span)
        if (
            span.handled
            or span.status is SpanStatus.COMPLETED
            or (status is RunStatus.COMPLETED if parent is None else parent.id in recovered)
        ):
            recovered.add(span.id)
        if span.status is SpanStatus.FAILED:
            failures.append(
                Failure(
                    span_id=span.id,
                    parent_id=span.parent_id,
                    kind=span.kind,
                    name=span.name,
                    agent=span.agent,
                    framework=span.framework,
                    path=_path(trace, span),
                    error=span.error,
                    category=_category(span.error),
                    handled=span.handled,
                    recovered=span.id in recovered,
                    origin=not any(
                        child.status is SpanStatus.FAILED and not child.handled
                        for child in trace.children(span)
                    ),
                    sequence=span.last_sequence,
                    failed_at=span.ended_at,
                )
            )
    unfinished = status in (RunStatus.FAILED, RunStatus.CANCELLED, RunStatus.TIMED_OUT)
    return FailureReport(
        run_id=trace.run.id,
        status=status,
        error=trace.error,
        category=_category(trace.error) if status is RunStatus.FAILED else None,
        failures=tuple(failures),
        incomplete=tuple(
            span.id for span in trace.spans if unfinished and span.status is SpanStatus.INCOMPLETE
        ),
    )


def _path(trace: RunTrace, span: Span) -> tuple[str, ...]:
    spans = [span, *trace.ancestors(span)]
    return tuple(item.name or item.kind.value for item in reversed(spans))


def _category(error: ErrorInfo | None) -> ErrorCategory:
    try:
        return ErrorCategory(error.category if error else None)
    except ValueError:
        return ErrorCategory.UNCLASSIFIED
