"""LangChain adapter using public callbacks and ``Runnable`` methods."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from agentguard.core.enums import EventType, RunStatus
from agentguard.core.lifecycle import start_run
from agentguard.core.models import AgentRun, TraceEvent
from agentguard.integrations.capabilities import AdapterCapability
from agentguard.integrations.exceptions import AdapterError
from agentguard.integrations.langchain.compat import check_optional_dependency, installed_version
from agentguard.integrations.langchain.events import Component, LangChainCallbackEvent
from agentguard.integrations.langchain.exceptions import LangChainObservationError
from agentguard.integrations.langchain.normalizer import (
    FRAMEWORK,
    derive_step_id,
    describe_error,
    normalize_callback_event,
)
from agentguard.integrations.langchain.serialization import to_json
from agentguard.storage.exceptions import StorageNotFoundError
from agentguard.tracing.service import TracingService

_LOGGER = logging.getLogger(__name__)
_FAILURE_POLICIES = frozenset({"raise", "warn"})


@dataclass(frozen=True, slots=True)
class _Settings:
    """Validated adapter configuration."""

    agent_name: str = FRAMEWORK
    runnable_config: Mapping[str, Any] | None = None
    capture_io: bool = True
    on_observation_error: str = "raise"

    def __post_init__(self) -> None:
        if not isinstance(self.agent_name, str) or not self.agent_name.strip():
            raise AdapterError("agent_name must be a non-empty string")
        if self.runnable_config is not None and not isinstance(self.runnable_config, Mapping):
            raise AdapterError("runnable_config must be a mapping")
        if not isinstance(self.capture_io, bool):
            raise AdapterError("capture_io must be a bool")
        if self.on_observation_error not in _FAILURE_POLICIES:
            raise AdapterError("on_observation_error must be 'raise' or 'warn'")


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

    def __init__(self, tracing_service: TracingService) -> None:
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
        unknown = values.keys() - _Settings.__dataclass_fields__.keys()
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


class LangChainObservation:
    """Execute one runnable and record its callbacks as one AgentGuard run.

    Observation failures never interrupt the runnable. They are available in
    ``failures`` and are raised after a successful execution unless
    ``on_observation_error`` is ``"warn"``.
    """

    def __init__(
        self, service: TracingService, runnable: Any, run_id: UUID, settings: _Settings
    ) -> None:
        self._service = service
        self._runnable = runnable
        self._run_id = run_id
        self._settings = settings
        self._run: AgentRun | None = None
        self._active = False
        self._closed = False
        self._open_steps: dict[UUID, _OpenStep] = {}
        # Includes ended steps, because a child may outlive its parent.
        self._seen_steps: set[UUID] = set()
        self._failures: list[Exception] = []
        self._anomaly_count = 0
        self._late_event_count = 0
        # Callbacks may arrive from several threads; also orders them against the end.
        self._lock = threading.RLock()

    @property
    def active(self) -> bool:
        """Return whether the execution is being recorded."""
        with self._lock:
            return self._active

    @property
    def failures(self) -> tuple[Exception, ...]:
        """Return the failures to normalize, record, or persist observations."""
        with self._lock:
            return tuple(self._failures)

    @property
    def anomaly_count(self) -> int:
        """Return how many inconsistent callbacks were not recorded."""
        with self._lock:
            return self._anomaly_count

    @property
    def late_event_count(self) -> int:
        """Return how many callbacks arrived after the run had ended."""
        with self._lock:
            return self._late_event_count

    def invoke(self, input: Any, config: Mapping[str, Any] | None = None, **kwargs: Any) -> Any:
        """Call ``runnable.invoke`` and return its result."""
        call_config = self._begin(config)
        try:
            result = self._runnable.invoke(input, call_config, **kwargs)
        except BaseException as error:
            self._finish_error(error)
            raise
        self._finish_success(result)
        return result

    async def ainvoke(
        self, input: Any, config: Mapping[str, Any] | None = None, **kwargs: Any
    ) -> Any:
        """Await ``runnable.ainvoke`` and return its result."""
        call_config = self._begin(config)
        try:
            result = await self._runnable.ainvoke(input, call_config, **kwargs)
        except BaseException as error:
            self._finish_error(error)
            raise
        self._finish_success(result)
        return result

    def stream(
        self, input: Any, config: Mapping[str, Any] | None = None, **kwargs: Any
    ) -> Iterator[Any]:
        """Yield from ``runnable.stream``; the run starts on first iteration."""
        call_config = self._begin(config)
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
            self._finish_error(error)
            raise
        self._finish_success()

    async def astream(
        self, input: Any, config: Mapping[str, Any] | None = None, **kwargs: Any
    ) -> AsyncIterator[Any]:
        """Yield from ``runnable.astream``; the run starts on first iteration.

        Close the iterator explicitly, for example with ``contextlib.aclosing``,
        when it may not be exhausted.
        """
        call_config = self._begin(config)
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
            self._finish_error(error)
            raise
        self._finish_success()

    def close(self) -> None:
        """Stop observing. An active run is cancelled; its execution continues."""
        with self._lock:
            self._closed = True
            if self._active:
                self._finish(RunStatus.CANCELLED)
                self._raise_failures()

    def _begin(self, config: Mapping[str, Any] | None) -> dict[str, Any]:
        """Persist the started run and return the config for the runnable."""
        with self._lock:
            if self._closed:
                raise AdapterError("observation is closed")
            if self._run is not None:
                raise AdapterError("an observation handle cannot be reused")
            call_config = self._call_config(config)
            run = start_run(
                AgentRun(
                    id=self._run_id,
                    agent_name=self._settings.agent_name,
                    metadata={
                        "framework": FRAMEWORK,
                        "framework_version": installed_version(),
                    },
                )
            )
            self._reject_stored_run()
            self._run = run
            self._service.start_run(run)
            try:
                self._record_lifecycle(EventType.RUN_STARTED)
            except BaseException as error:
                try:
                    self._run = self._service.fail_run(run)
                except Exception as cleanup_error:
                    raise error from cleanup_error
                raise
            self._active = True
        return call_config

    def _reject_stored_run(self) -> None:
        """Refuse a run ID in use, whose stored run would be overwritten."""
        try:
            self._service.get_run(self._run_id)
        except StorageNotFoundError:
            return
        raise AdapterError(f"run {self._run_id} is already stored; use a new run_id")

    def _call_config(self, config: Mapping[str, Any] | None) -> dict[str, Any]:
        from langchain_core.callbacks import BaseCallbackManager
        from langchain_core.runnables.config import ensure_config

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
                self._service.record_event(normalized)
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

    def _on_failure(self, error: Exception) -> None:
        with self._lock:
            self._failures.append(error)
        # Only the type is logged: storage errors can contain captured content.
        _LOGGER.warning("failed to observe run %s: %s", self._run_id, type(error).__name__)

    def _finish_success(self, result: Any = None) -> None:
        with self._lock:
            if not self._active:
                return
            self._finish(RunStatus.COMPLETED)
        self._raise_failures(result)

    def _finish_error(self, error: BaseException) -> None:
        description = describe_error(error, self._settings.capture_io, [])
        with self._lock:
            if self._active:
                cancelled = isinstance(error, (asyncio.CancelledError, GeneratorExit))
                self._finish(RunStatus.CANCELLED if cancelled else RunStatus.FAILED, description)
            count = len(self._failures)
        if count:
            with suppress(Exception):
                error.add_note(f"AgentGuard: {count} observation failure(s) in run {self._run_id}")

    def _finish(self, status: RunStatus, error: dict[str, Any] | None = None) -> None:
        """End the active run, collecting rather than raising persistence failures."""
        assert self._run is not None
        self._active = False
        run = self._run.model_copy(
            update={"metadata": {**self._run.metadata, "observation": self._summary()}}
        )
        self._open_steps.clear()
        self._seen_steps.clear()
        # The writes are independent: losing one must not cost the other.
        try:
            if status is RunStatus.COMPLETED:
                self._run = self._service.complete_run(run)
            elif status is RunStatus.FAILED:
                self._run = self._service.fail_run(run)
            else:
                self._run = self._service.cancel_run(run)
        except Exception as failure:
            self._on_failure(failure)
        try:
            if status is RunStatus.COMPLETED:
                self._record_lifecycle(EventType.RUN_COMPLETED)
            elif status is RunStatus.FAILED:
                self._record_lifecycle(EventType.RUN_FAILED, error=error)
        except Exception as failure:
            self._on_failure(failure)

    def _summary(self) -> dict[str, Any]:
        return {
            "failure_count": len(self._failures),
            "anomaly_count": self._anomaly_count,
            "incomplete_steps": [
                {
                    "step_id": str(derive_step_id(self._run_id, source_id)),
                    "name": to_json(step.name),
                    "step_kind": to_json(step.component),
                }
                for source_id, step in self._open_steps.items()
            ],
        }

    def _raise_failures(self, result: Any = None) -> None:
        failures = self.failures
        if failures and self._settings.on_observation_error == "raise":
            raise LangChainObservationError(failures, result) from failures[0]

    def _record_lifecycle(self, event_type: EventType, **payload: Any) -> None:
        self._service.record_event(
            TraceEvent(
                run_id=self._run_id,
                sequence=0,
                event_type=event_type,
                timestamp=datetime.now(timezone.utc),
                payload={"framework": FRAMEWORK, **payload},
            )
        )


__all__ = ["LangChainAdapter", "LangChainObservation"]
