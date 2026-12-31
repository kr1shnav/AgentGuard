"""Executions of any shape for tests of assertions and evaluators."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from uuid import UUID, uuid4

from agentguard.core.enums import EventType, RunStatus
from agentguard.core.models import AgentRun, TraceEvent
from agentguard.observability import ModelPrice, PricingTable
from agentguard.testing import Execution, build_execution

START = datetime(2026, 1, 1, tzinfo=timezone.utc)
PRICING = PricingTable(
    currency="USD",
    source="test",
    prices=(ModelPrice(model="m", input_per_million=Decimal(1), output_per_million=Decimal(2)),),
)


def tool(name="add", arguments=None, output=None, error=None, **payload):
    return {"tool": name, "input": arguments, "output": output, "error": error, **payload}


def llm(inputs=10, outputs=5, model="m", **payload):
    usage = None if inputs is None else {"input_tokens": inputs, "output_tokens": outputs}
    return {"llm": model, "usage": usage, **payload}


def record(
    *calls,
    output="done",
    status=RunStatus.COMPLETED,
    seconds=2.0,
    observed=True,
    agent=None,
    step="main",
    gap=False,
    metadata=None,
    run_id: UUID | None = None,
    error=None,
) -> tuple[AgentRun, list[TraceEvent]]:
    """Return a run with one root step (an agent, if named) that made the calls.

    With ``observed=False`` only the end of the step was recorded, as for LangGraph.
    An ``output`` of ``...`` was not recorded.
    """
    ended = status not in (RunStatus.PENDING, RunStatus.RUNNING)
    run = AgentRun(
        id=run_id or uuid4(),
        agent_name="bot",
        status=status,
        started_at=None if seconds is None else START,
        finished_at=START + timedelta(seconds=seconds) if ended and seconds is not None else None,
        metadata=metadata or {},
    )
    root, events = uuid4(), []

    def add(kind, step_id=None, **payload):
        number = len(events) + 1
        events.append(
            TraceEvent(
                run_id=run.id,
                step_id=step_id,
                sequence=number + (1 if gap and number > 1 else 0),
                event_type=kind,
                timestamp=START + timedelta(milliseconds=number),
                payload={key: value for key, value in payload.items() if value is not None},
            )
        )

    add(EventType.RUN_STARTED)
    name, kind = (agent, "agent") if agent else (step, "chain")
    if observed:
        add(EventType.STEP_STARTED, root, name=name, step_kind=kind)
    for call in calls:
        call = dict(call)
        step_id, failure = uuid4(), call.pop("error", None)
        if "tool" in call:
            start, done, failed = (
                EventType.TOOL_STARTED,
                EventType.TOOL_COMPLETED,
                EventType.TOOL_FAILED,
            )
            fields = {"name": call.pop("tool"), "parent_step_id": str(root)}
        else:
            start, done, failed = EventType.LLM_STARTED, EventType.LLM_COMPLETED, None
            fields = {"model": {"name": call.pop("llm")}, "parent_step_id": str(root)}
        add(start, step_id, **fields, input=call.pop("input", None))
        if failure:
            add(failed, step_id, **fields, error={"type": failure}, **call)
        else:
            add(done, step_id, **fields, **call)
    if status is RunStatus.COMPLETED:
        payload = {} if output is ... else {"output": output}
        add(EventType.STEP_COMPLETED, root if observed else None, name=name, step_kind=kind)
        events[-1].payload.update(payload)
        add(EventType.RUN_COMPLETED)
    elif status is RunStatus.FAILED:
        add(EventType.RUN_FAILED, error={"type": error or "ValueError"})
    return run, events


def execution(*calls, pricing=PRICING, **options) -> Execution:
    return build_execution(*record(*calls, **options), pricing)
