"""Record your own agent loop with AgentGuard.

``record_run`` surrounds one execution. Inside, ``model`` and ``tools`` wrap the
functions that the loop calls, so every event is stored when it happens. You can
copy this file and adapt it; the integrations for frameworks do the same for you.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
from time import perf_counter
from typing import Any
from uuid import UUID, uuid4

from agentguard.core import AgentRun, ErrorCategory, EventType, TraceEvent, start_run
from agentguard.storage import StorageBackend
from agentguard.tracing import TraceRecorder, TracingService


@contextmanager
def record_run(
    storage: StorageBackend,
    agent_name: str,
    run_id: UUID,
    question: str,
    metadata: dict[str, Any] | None = None,
) -> Iterator[Recording]:
    """Record a run with one agent step. An exception makes it a failed run and is raised."""
    service = TracingService(storage, TraceRecorder())
    run = start_run(AgentRun(id=run_id, agent_name=agent_name, metadata=metadata or {}))
    service.start_run(run)
    recording = Recording(service, run_id)
    started = perf_counter()

    def timed() -> AgentRun:
        timing = {"duration_seconds": perf_counter() - started}
        return run.model_copy(update={"metadata": {**run.metadata, "timing": timing}})

    recording.event(EventType.RUN_STARTED, input=question)
    try:
        with recording.step(agent_name, question):
            yield recording
    except BaseException as error:
        service.fail_run(timed())
        recording.event(EventType.RUN_FAILED, error=describe(error))
        raise
    service.complete_run(timed())
    recording.event(EventType.RUN_COMPLETED, output=recording.output)


class Recording:
    """Records the events of one run. Set ``output`` to the result of the agent."""

    def __init__(self, service: TracingService, run_id: UUID) -> None:
        self.output: Any = None
        self._service = service
        self._run_id = run_id
        self._agent: dict[str, str] = {}

    def event(self, event_type: str, step_id: UUID | None = None, **payload: Any) -> None:
        self._service.record_event(
            TraceEvent(
                run_id=self._run_id,
                step_id=step_id,
                sequence=0,  # Replaced by the recorder.
                event_type=event_type,
                timestamp=datetime.now(timezone.utc),
                payload=payload,
            )
        )

    @contextmanager
    def step(self, name: str, question: str) -> Iterator[None]:
        """Record the agent itself, the parent of all model and tool calls."""
        with self._span("step", name=name, step_kind="agent", input=question) as (step_id, end):
            self._agent = {"parent_step_id": str(step_id), "agent": name}
            yield
            end["output"] = self.output

    def model(
        self, call: Callable[[list[dict[str, Any]]], Any], *, provider: str, name: str
    ) -> Callable[[list[dict[str, Any]]], Any]:
        """Wrap a function that sends messages to a model."""
        model = {"provider": provider, "name": name}

        def ask_model(messages: list[dict[str, Any]]) -> Any:
            with self._span("llm", **self._agent, model=model, input=messages) as (_, end):
                reply = call(messages)
                end |= {"output": reply.text, "usage": reply.usage}
            return reply

        return ask_model

    def tools(
        self, tools: Mapping[str, Callable[..., Any]], handled: tuple[type[Exception], ...] = ()
    ) -> Callable[[str, dict[str, Any]], Any]:
        """Return a function that calls a tool. The loop catches ``handled`` errors."""

        def call_tool(name: str, arguments: dict[str, Any]) -> Any:
            fields = {**self._agent, "name": name, "input": arguments}
            with self._span("tool", handled, **fields) as (_, end):
                end["output"] = tools[name](**arguments)
            return end["output"]

        return call_tool

    @contextmanager
    def _span(
        self, kind: str, handled: tuple[type[Exception], ...] = (), **fields: Any
    ) -> Iterator[tuple[UUID, dict[str, Any]]]:
        """Record the start and the end of an operation with its measured duration."""
        step_id, end = uuid4(), {}
        self.event(f"{kind}_started", step_id, **fields)
        started = perf_counter()
        try:
            yield step_id, end
        except BaseException as error:
            end = {"error": describe(error), "timing": _since(started)}
            if isinstance(error, handled):
                end["handled"] = True
            self.event(f"{kind}_failed", step_id, **end)
            raise
        self.event(f"{kind}_completed", step_id, timing=_since(started), **end)


def describe(error: BaseException) -> dict[str, str]:
    """Return an error as AgentGuard stores it. Give your own exceptions a category here."""
    description = {"type": type(error).__name__, "message": str(error)}
    if isinstance(error, TimeoutError):
        description["category"] = ErrorCategory.TIMEOUT.value
    return description


def _since(started: float) -> dict[str, float]:
    return {"duration_seconds": perf_counter() - started}
