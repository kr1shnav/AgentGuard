"""Adapter for the OpenAI Agents SDK, importable without the SDK installed."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Mapping
from dataclasses import fields
from typing import TYPE_CHECKING, Any
from uuid import UUID

from agentguard.core.models import TraceEvent
from agentguard.integrations.exceptions import AdapterError
from agentguard.integrations.observation import ObservationSettings, RunObservation
from agentguard.integrations.openai_agents.compat import (
    check_optional_dependency,
    installed_version,
)
from agentguard.integrations.openai_agents.events import AgentsEvent, Phase, StepKind
from agentguard.integrations.openai_agents.exceptions import OpenAIAgentsObservationError
from agentguard.integrations.openai_agents.normalizer import (
    FRAMEWORK,
    derive_step_id,
    normalize_agents_event,
)
from agentguard.integrations.persistence import (
    AnyTracingService,
    Steps,
    adrive,
    check_service,
    drive,
)
from agentguard.integrations.protocols import AdapterCapability
from agentguard.integrations.serialization import to_json

if TYPE_CHECKING:
    from agentguard.integrations.openai_agents.capture import RunCapture

_LOGGER = logging.getLogger(__name__)


class OpenAIAgentsAdapter:
    """Observe runs of caller-provided agents through public SDK interfaces."""

    framework_name = FRAMEWORK
    supported_capabilities = frozenset(
        {
            AdapterCapability.RUN_LIFECYCLE,
            AdapterCapability.STEP_EVENTS,
            AdapterCapability.LLM_EVENTS,
            AdapterCapability.TOOL_EVENTS,
            AdapterCapability.NESTED_AGENT_EXECUTION,
        }
    )

    def __init__(self, tracing_service: AnyTracingService) -> None:
        check_service(tracing_service)
        self._service = tracing_service
        self._options: dict[str, Any] = {}
        self._closed = False

    @property
    def framework_version(self) -> str:
        """Return the installed ``openai-agents`` version, or ``"unavailable"``."""
        return installed_version() or "unavailable"

    def start(self, *, config: Mapping[str, Any] | None = None) -> None:
        """Configure the adapter for the observations created after this call.

        Supported keys are ``agent_name`` (by default the name of the observed
        agent), ``capture_io``, and ``on_observation_error`` (``"raise"`` or
        ``"warn"``).
        """
        options = dict(config or {})
        unknown = options.keys() - {field.name for field in fields(ObservationSettings)}
        if unknown:
            raise AdapterError(
                f"unsupported OpenAI Agents adapter options: {sorted(map(str, unknown))}"
            )
        ObservationSettings(**{"agent_name": FRAMEWORK, **options})
        self._options = options
        self._closed = False

    def observe(self, execution: Any, *, run_id: UUID | None = None) -> OpenAIAgentsObservation:
        """Return a single-use observation of one run starting at agent ``execution``."""
        if self._closed:
            raise AdapterError("OpenAIAgentsAdapter is closed")
        if not isinstance(run_id, UUID):
            raise AdapterError("run_id must be a UUID; the adapter will not fabricate one")
        check_optional_dependency()
        from agents import Agent

        if not isinstance(execution, Agent):
            raise AdapterError("execution must be an agents.Agent")
        name = to_json(execution.name) if execution.name.strip() else FRAMEWORK
        settings = ObservationSettings(**{"agent_name": name, **self._options})
        return OpenAIAgentsObservation(self._service, execution, run_id, settings)

    def normalize(self, source_event: Any, *, run_id: UUID) -> TraceEvent:
        """Normalize one ``AgentsEvent`` without recording it."""
        return normalize_agents_event(
            source_event, run_id=run_id, capture_io=self._options.get("capture_io", True)
        )

    def close(self) -> None:
        """Prevent new observations; existing ones are unaffected."""
        self._closed = True

    @staticmethod
    def check_optional_dependency() -> None:
        """Validate that a supported SDK version is installed."""
        check_optional_dependency()


class OpenAIAgentsObservation(RunObservation):
    """Execute one ``Runner`` call and record it as one AgentGuard run.

    The methods accept the keyword arguments of their ``Runner`` counterparts.
    Observation failures never interrupt the execution. They are available in
    ``failures`` and are raised after a successful execution unless
    ``on_observation_error`` is ``"warn"``.
    """

    _framework = FRAMEWORK
    _error_type = OpenAIAgentsObservationError

    def __init__(
        self, service: AnyTracingService, agent: Any, run_id: UUID, settings: ObservationSettings
    ) -> None:
        super().__init__(service, run_id, settings, installed_version())
        self._agent = agent
        self._capture: RunCapture | None = None
        # Name and kind of the steps whose end has not been accepted.
        self._open_steps: dict[str, tuple[str | None, StepKind]] = {}

    async def run(self, input: Any, **kwargs: Any) -> Any:
        """Await ``Runner.run`` and return its result."""
        from agents import Runner

        capture = await self._astart(self._start(kwargs))
        try:
            with capture.attached():
                result = await Runner.run(self._agent, input, **kwargs)
        except BaseException as error:
            await adrive(self._finish_error(error))
            raise
        await adrive(self._finish_success(result, **_interruption(result)))
        return result

    def run_sync(self, input: Any, **kwargs: Any) -> Any:
        """Call ``Runner.run_sync`` and return its result."""
        from agents import Runner

        capture = drive(self._start(kwargs))
        try:
            with capture.attached():
                result = Runner.run_sync(self._agent, input, **kwargs)
        except BaseException as error:
            drive(self._finish_error(error))
            raise
        drive(self._finish_success(result, **_interruption(result)))
        return result

    def run_streamed(self, input: Any, **kwargs: Any) -> ObservedStream:
        """Call ``Runner.run_streamed`` and return its observed stream.

        The run is recorded as ended once ``ObservedStream.stream_events()`` has
        been iterated. Call ``close()`` if it is never iterated.
        """
        from agents import Runner

        capture = drive(self._start(kwargs))
        try:
            with capture.attached():
                result = Runner.run_streamed(self._agent, input, **kwargs)
        except BaseException as error:
            drive(self._finish_error(error))
            raise
        return ObservedStream(self, result)

    def _start(self, kwargs: dict[str, Any]) -> Steps[RunCapture]:
        """Begin the run and add the observing hooks to the ``Runner`` arguments."""
        from agentguard.integrations.openai_agents.capture import RunCapture

        with self._lock:
            self._check_usable()
        capture = RunCapture(self._on_event, self._on_failure)
        kwargs["hooks"] = capture.hooks(kwargs.get("hooks"))
        self._reserve()
        self._capture = capture
        yield from self._begin()
        return capture

    def _on_event(self, event: AgentsEvent) -> None:
        # Conversion runs user code, which must not wait on our lock.
        normalized = self.active and normalize_agents_event(
            event, run_id=self._run_id, capture_io=self._settings.capture_io
        )
        with self._lock:
            if self._active and normalized:
                if event.phase is Phase.STARTED:
                    self._open_steps[event.source_id] = (event.name, event.kind)
                else:
                    self._open_steps.pop(event.source_id, None)
                self._writer.record_event(normalized)
                return
            self._late_event_count += 1
        _LOGGER.warning(
            "OpenAI Agents %s %s in run %s arrived after the run ended and was not recorded",
            event.kind,
            event.phase,
            self._run_id,
        )

    def _finish_stream(self, result: Any) -> Steps[None]:
        """End a run whose stream ended without an exception."""
        payload = _interruption(result)
        assert self._capture is not None
        # An agent ends before its output guardrails, during which it can be stopped.
        task = result.run_loop_task
        answered = self._capture.final_output_seen and not (task and task.cancelled())
        if payload or result.final_output is not None or answered:
            yield from self._finish_success(result, **payload)
        else:
            # Only a stopped stream ends without an exception or an answer.
            yield from self._finish_error(asyncio.CancelledError())

    def _finish_abandoned(self, result: Any) -> None:
        """End the run when the execution behind an abandoned stream ends."""
        from agents import InputGuardrailTripwireTriggered

        task = result.run_loop_task

        def ended(task: asyncio.Task[Any]) -> None:
            error = asyncio.CancelledError() if task.cancelled() else task.exception()
            if error is None:
                # A trip after the answer is raised only to the consumer.
                for verdict in result.input_guardrail_results:
                    if verdict.output.tripwire_triggered:
                        error = InputGuardrailTripwireTriggered(verdict)
            if error is not None:
                drive(self._finish_error(error))
                return
            try:
                drive(self._finish_stream(result))
            except OpenAIAgentsObservationError:
                pass  # No caller is left; the failures were logged and kept.

        if task is None:
            drive(self._finish_error(asyncio.CancelledError()))
        elif task.done():
            ended(task)
        else:
            task.add_done_callback(ended)

    def _before_finish(self) -> None:
        capture = self._capture
        assert capture is not None
        if capture.processor_lost():
            self._anomaly_count += 1
            _LOGGER.warning(
                "the trace processors were replaced during run %s; its trace is incomplete",
                self._run_id,
            )
        capture.detach()

    def _incomplete_steps(self) -> list[dict[str, Any]]:
        steps = [
            {
                "step_id": str(derive_step_id(self._run_id, source_id)),
                "name": to_json(name),
                "step_kind": kind.value,
            }
            for source_id, (name, kind) in self._open_steps.items()
        ]
        self._open_steps.clear()
        return steps


class ObservedStream:
    """A streamed run. ``result`` is the SDK's own ``RunResultStreaming``.

    Consume the events through this object rather than through ``result``, which
    does not report the outcome of the run to the observation.
    """

    def __init__(self, observation: OpenAIAgentsObservation, result: Any) -> None:
        self._observation = observation
        self.result = result

    async def stream_events(self) -> AsyncIterator[Any]:
        """Yield the events of ``result.stream_events()``.

        If the iteration is abandoned, the execution continues and is recorded
        until it ends.
        """
        source = self.result.stream_events()
        try:
            try:
                async for event in source:
                    yield event
            finally:
                # An event loop which shuts down closes the source itself.
                if not source.ag_running:
                    await source.aclose()
        except GeneratorExit:
            self._observation._finish_abandoned(self.result)
            raise
        except BaseException as error:
            await adrive(self._observation._finish_error(error))
            raise
        await adrive(self._observation._finish_stream(self.result))


def _interruption(result: Any) -> dict[str, Any]:
    """Describe a result which must be resumed to obtain a final output."""
    paused = result.interruptions or getattr(result, "checkpoint_reason", None)
    return {"interrupted": True} if paused else {}


__all__ = ["ObservedStream", "OpenAIAgentsAdapter", "OpenAIAgentsObservation"]
