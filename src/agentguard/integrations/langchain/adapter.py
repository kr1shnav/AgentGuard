"""LangChain adapter using public callbacks and ``Runnable`` methods."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Iterator, Mapping
from dataclasses import dataclass, fields, replace
from typing import Any
from uuid import UUID

from agentguard.core.models import TraceEvent
from agentguard.integrations.capabilities import AdapterCapability
from agentguard.integrations.exceptions import AdapterError
from agentguard.integrations.langchain.compat import check_optional_dependency, installed_version
from agentguard.integrations.langchain.events import Component, LangChainCallbackEvent
from agentguard.integrations.langchain.exceptions import LangChainObservationError
from agentguard.integrations.langchain.normalizer import (
    FRAMEWORK,
    derive_step_id,
    normalize_callback_event,
)
from agentguard.integrations.observation import ObservationSettings, RunObservation
from agentguard.integrations.persistence import (
    AnyTracingService,
    Steps,
    adrive,
    check_service,
    drive,
)
from agentguard.integrations.serialization import to_json

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True, kw_only=True)
class _Settings(ObservationSettings):
    """Validated adapter configuration."""

    agent_name: str = FRAMEWORK
    runnable_config: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        # Slotted dataclasses are recreated, which breaks zero-argument super().
        ObservationSettings.__post_init__(self)
        if self.runnable_config is not None and not isinstance(self.runnable_config, Mapping):
            raise AdapterError("runnable_config must be a mapping")


@dataclass(frozen=True, slots=True)
class _OpenStep:
    """What a later callback needs from the start of its operation."""

    name: str | None
    component: Component | None
    parent_run_id: UUID | None


class LangChainAdapter:
    """Observe caller-provided LangChain runnables through public callbacks."""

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
        self._settings = _Settings()
        self._closed = False

    @property
    def framework_version(self) -> str:
        """Return the installed ``langchain-core`` version, or ``"unavailable"``."""
        return installed_version() or "unavailable"

    def start(self, *, config: Mapping[str, Any] | None = None) -> None:
        """Configure the adapter for the observations created after this call.

        Supported keys are ``agent_name``, ``runnable_config``, ``capture_io``,
        and ``on_observation_error`` (``"raise"`` or ``"warn"``).
        """
        values = dict(config or {})
        unknown = values.keys() - {field.name for field in fields(_Settings)}
        if unknown:
            raise AdapterError(
                f"unsupported LangChain adapter options: {sorted(map(str, unknown))}"
            )
        self._settings = _Settings(**values)
        self._closed = False

    def observe(self, execution: Any, *, run_id: UUID | None = None) -> LangChainObservation:
        """Return a single-use observation of one runnable execution."""
        if self._closed:
            raise AdapterError("LangChainAdapter is closed")
        if not isinstance(run_id, UUID):
            raise AdapterError("run_id must be a UUID; the adapter will not fabricate one")
        if not callable(getattr(execution, "invoke", None)):
            raise AdapterError("execution must be a LangChain Runnable")
        check_optional_dependency()
        return LangChainObservation(self._service, execution, run_id, self._settings)

    def normalize(self, source_event: Any, *, run_id: UUID) -> TraceEvent:
        """Normalize one ``LangChainCallbackEvent`` without recording it."""
        return normalize_callback_event(
            source_event, run_id=run_id, capture_io=self._settings.capture_io
        )

    def close(self) -> None:
        """Prevent new observations; existing ones are unaffected."""
        self._closed = True

    @staticmethod
    def check_optional_dependency() -> None:
        """Validate that a supported LangChain version is installed."""
        check_optional_dependency()


class LangChainObservation(RunObservation):
    """Execute one runnable and record its callbacks as one AgentGuard run.

    Observation failures never interrupt the runnable. They are available in
    ``failures`` and are raised after a successful execution unless
    ``on_observation_error`` is ``"warn"``.
    """

    _framework = FRAMEWORK
    _error_type = LangChainObservationError
    _settings: _Settings

    def __init__(
        self, service: AnyTracingService, runnable: Any, run_id: UUID, settings: _Settings
    ) -> None:
        super().__init__(service, run_id, settings, installed_version())
        self._runnable = runnable
        self._open_steps: dict[UUID, _OpenStep] = {}
        # Includes ended steps, because a child may outlive its parent.
        self._seen_steps: set[UUID] = set()

    def invoke(self, input: Any, config: Mapping[str, Any] | None = None, **kwargs: Any) -> Any:
        """Call ``runnable.invoke`` and return its result."""
        call_config = drive(self._start(config))
        try:
            result = self._runnable.invoke(input, call_config, **kwargs)
        except BaseException as error:
            drive(self._finish_error(error))
            raise
        drive(self._finish_success(result))
        return result

    async def ainvoke(
        self, input: Any, config: Mapping[str, Any] | None = None, **kwargs: Any
    ) -> Any:
        """Await ``runnable.ainvoke`` and return its result."""
        call_config = await self._astart(self._start(config))
        try:
            result = await self._runnable.ainvoke(input, call_config, **kwargs)
        except BaseException as error:
            await adrive(self._finish_error(error))
            raise
        await adrive(self._finish_success(result))
        return result

    def stream(
        self, input: Any, config: Mapping[str, Any] | None = None, **kwargs: Any
    ) -> Iterator[Any]:
        """Yield from ``runnable.stream``; the run starts on first iteration."""
        call_config = drive(self._start(config))
        try:
            source = self._runnable.stream(input, call_config, **kwargs)
            try:
                for chunk in source:
                    yield chunk
            finally:
                # Closing first lets LangChain report the steps it ends.
                close = getattr(source, "close", None)
                if callable(close):
                    close()
        except BaseException as error:
            drive(self._finish_error(error))
            raise
        drive(self._finish_success())

    async def astream(
        self, input: Any, config: Mapping[str, Any] | None = None, **kwargs: Any
    ) -> AsyncIterator[Any]:
        """Yield from ``runnable.astream``; the run starts on first iteration.

        Close the iterator explicitly, for example with ``contextlib.aclosing``,
        when it may not be exhausted.
        """
        call_config = await self._astart(self._start(config))
        try:
            source = self._runnable.astream(input, call_config, **kwargs)
            try:
                async for chunk in source:
                    yield chunk
            finally:
                aclose = getattr(source, "aclose", None)
                if callable(aclose):
                    await aclose()
        except BaseException as error:
            await adrive(self._finish_error(error))
            raise
        await adrive(self._finish_success())

    def _start(self, config: Mapping[str, Any] | None) -> Steps[dict[str, Any]]:
        """Begin the run and return the config for the runnable."""
        with self._lock:
            self._check_usable()
        call_config = self._call_config(config)
        self._reserve()
        yield from self._begin()
        return call_config

    def _call_config(self, config: Mapping[str, Any] | None) -> dict[str, Any]:
        from langchain_core.callbacks import BaseCallbackManager
        from langchain_core.runnables import ensure_config

        from agentguard.integrations.langchain.handler import AgentGuardCallbackHandler

        handler = AgentGuardCallbackHandler(self._on_event, self._on_failure)
        merged = {**(self._settings.runnable_config or {}), **(config or {})}
        callbacks = merged.get("callbacks")
        if callbacks is None:
            # Passing any callbacks replaces those LangChain would inherit from an
            # enclosing runnable, so they have to be passed on explicitly.
            callbacks = ensure_config().get("callbacks")
        if callbacks is None:
            merged["callbacks"] = [handler]
        elif isinstance(callbacks, (list, tuple)):
            merged["callbacks"] = [*callbacks, handler]
        elif isinstance(callbacks, BaseCallbackManager):
            # The caller's manager may be shared by other executions.
            manager = callbacks.copy()
            manager.add_handler(handler, inherit=True)
            merged["callbacks"] = manager
        else:
            raise AdapterError("callbacks must be a list of handlers or a callback manager")
        return merged

    def _on_event(self, event: LangChainCallbackEvent) -> None:
        with self._lock:
            tracked = self._prepare(event) if self._active else None
            parent_observed = tracked is not None and tracked.parent_run_id in self._seen_steps
        # Conversion runs user code, which must not wait on our lock: it could
        # hold a lock needed by another thread that is inside a callback.
        normalized = tracked and normalize_callback_event(
            tracked,
            run_id=self._run_id,
            capture_io=self._settings.capture_io,
            parent_observed=parent_observed,
        )
        with self._lock:
            if not self._active:
                self._late_event_count += 1
                problem = "arrived after the run ended"
            elif normalized is None or not self._close_step(event):
                self._anomaly_count += 1
                problem = "is inconsistent"
            else:
                self._writer.record_event(normalized)
                return
        _LOGGER.warning(
            "LangChain %s callback in run %s %s and was not recorded",
            event.kind,
            self._run_id,
            problem,
        )

    def _prepare(self, event: LangChainCallbackEvent) -> LangChainCallbackEvent | None:
        """Open a started step and complete later events, or return ``None`` if inconsistent."""
        step = self._open_steps.get(event.run_id)
        if event.kind.is_start:
            if step is not None:
                return None
            self._open_steps[event.run_id] = _OpenStep(
                event.name, event.component, event.parent_run_id
            )
            self._seen_steps.add(event.run_id)
            return event
        if step is None:
            return None if event.kind.is_terminal else event
        parent_run_id = event.parent_run_id
        return replace(
            event,
            name=step.name if event.name is None else event.name,
            component=step.component if event.kind.is_terminal else event.component,
            parent_run_id=step.parent_run_id if parent_run_id is None else parent_run_id,
        )

    def _close_step(self, event: LangChainCallbackEvent) -> bool:
        """Close the step ended by ``event``; return whether it was still open."""
        return not event.kind.is_terminal or (self._open_steps.pop(event.run_id, None) is not None)

    def _incomplete_steps(self) -> list[dict[str, Any]]:
        steps = [
            {
                "step_id": str(derive_step_id(self._run_id, source_id)),
                "name": to_json(step.name),
                "step_kind": to_json(step.component),
            }
            for source_id, step in self._open_steps.items()
        ]
        self._open_steps.clear()
        self._seen_steps.clear()
        return steps


__all__ = ["LangChainAdapter", "LangChainObservation"]
