from uuid import uuid4

import pytest

from agentguard.core.enums import ErrorCategory, RunStatus
from agentguard.observability import SpanKind, diagnose
from tests.unit.test_observability_trace import Recording

ERROR = {"type": "ValueError", "message": "bad"}


def start(recording, kind, parent=None, **payload):
    step = uuid4()
    recording.add(
        f"{kind}_started", step, parent_step_id=str(parent) if parent else None, **payload
    )
    return step


def test_unhandled_failure_is_located_at_its_origin() -> None:
    recording = Recording(RunStatus.FAILED)
    recording.add("run_started")
    agent = start(recording, "step", name="Helper", step_kind="agent")
    tool = recording.step(
        "tool", parent=agent, end="failed", name="search", agent="Helper", error=ERROR
    )
    recording.add("step_failed", agent, error=ERROR)
    recording.add("run_failed", error={**ERROR, "category": "timeout"})
    report = diagnose(recording.trace())

    assert (report.error.message, report.category) == ("bad", ErrorCategory.TIMEOUT)
    outer, inner = report.failures
    assert report.origins == (inner,)
    assert (inner.span_id, inner.parent_id, inner.kind) == (tool, agent, SpanKind.TOOL)
    assert inner.path == ("Helper", "search") and inner.agent == "Helper"
    assert inner.category is ErrorCategory.UNCLASSIFIED
    assert (inner.recovered, outer.recovered, outer.origin) == (False, False, False)
    assert inner.failed_at == recording.events[3].timestamp and inner.sequence == 4
    assert report.count_by_kind() == {SpanKind.AGENT: 1, SpanKind.TOOL: 1}
    assert report.count_by_category() == {ErrorCategory.UNCLASSIFIED: 2}
    assert report.incomplete == ()


@pytest.mark.parametrize("status", [RunStatus.COMPLETED, RunStatus.FAILED])
def test_retried_and_handled_failures_are_recovered(status) -> None:
    recording = Recording(status)
    chain = start(recording, "step", name="retry")
    recording.step("llm", parent=chain, end="failed", error=ERROR)
    recording.step("llm", parent=chain)
    recording.add("step_completed", chain)
    handled = start(recording, "tool", name="ask")
    recording.step("step", parent=handled, end="failed", error=ERROR)
    recording.add("tool_failed", handled, error=ERROR, handled=True)
    recording.step("tool", end="failed", error=ERROR)
    report = diagnose(recording.trace())
    assert [item.recovered for item in report.failures] == [
        True,
        True,
        True,
        status is RunStatus.COMPLETED,
    ]
    assert len(report.origins) == (status is RunStatus.FAILED)
    assert len(report.recovered) == 4 - len(report.origins)


def test_handled_child_does_not_explain_the_failure_of_its_parent() -> None:
    recording = Recording(RunStatus.FAILED)
    agent = start(recording, "step", name="Helper")
    recording.step("tool", parent=agent, end="failed", error=ERROR, handled=True)
    recording.add("step_failed", agent, error=ERROR)
    report = diagnose(recording.trace())
    assert [item.name for item in report.origins] == ["Helper"]


def test_failed_run_without_failed_spans_lists_incomplete_ones() -> None:
    recording = Recording(RunStatus.FAILED)
    recording.add("run_started")
    open_step = start(recording, "tool", name="t")
    recording.add("run_failed", error={"type": "E", "category": "no such category"})
    report = diagnose(recording.trace())
    assert report.failures == () and report.incomplete == (open_step,)
    assert report.error.type == "E" and report.category is ErrorCategory.UNCLASSIFIED


def test_interruptions_and_cancellation_are_not_failures() -> None:
    recording = Recording(RunStatus.CANCELLED)
    recording.step("step", end="failed", error={"type": "GraphInterrupt"}, control_flow=True)
    report = diagnose(recording.trace())
    assert (report.failures, report.error, report.category) == ((), None, None)
    recording = Recording(RunStatus.RUNNING)
    start(recording, "tool")
    assert diagnose(recording.trace()).incomplete == ()


def test_unnamed_spans_and_missing_errors_are_described() -> None:
    recording = Recording(RunStatus.FAILED)
    recording.step("llm", end="failed")
    (failure,) = diagnose(recording.trace()).failures
    assert (failure.path, failure.error) == (("llm",), None)
