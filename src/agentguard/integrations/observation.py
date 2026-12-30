"""Run lifecycle shared by adapters which execute the observed call themselves."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from agentguard.core.enums import EventType, RunStatus
from agentguard.core.lifecycle import start_run
from agentguard.core.models import AgentRun, TraceEvent
from agentguard.integrations.exceptions import AdapterError, ObservationError
from agentguard.integrations.serialization import describe_error
from agentguard.storage.exceptions import StorageNotFoundError
from agentguard.tracing.service import TracingService

_LOGGER = logging.getLogger(__name__)
_FAILURE_POLICIES = frozenset({"raise", "warn"})


@dataclass(frozen=True, slots=True, kw_only=True)
class ObservationSettings:
    """Validated options common to all adapters using ``RunObservation``."""

    agent_name: str
    capture_io: bool = True
    on_observation_error: str = "raise"

    def __post_init__(self) -> None:
        if not isinstance(self.agent_name, str) or not self.agent_name.strip():
            raise AdapterError("agent_name must be a non-empty string")
        if not isinstance(self.capture_io, bool):
            raise AdapterError("capture_io must be a bool")
        if self.on_observation_error not in _FAILURE_POLICIES:
            raise AdapterError("on_observation_error must be 'raise' or 'warn'")


class RunObservation:
    """Record one execution as one AgentGuard run.

    Observation failures never interrupt the execution. They are available in
    ``failures`` and are raised after a successful execution unless
    ``on_observation_error`` is ``"warn"``.
    """

    _framework: str
    _error_type: type[ObservationError] = ObservationError

    def __init__(
        self,
        service: TracingService,
        run_id: UUID,
        settings: ObservationSettings,
        framework_version: str | None,
    ) -> None:
        self._service = service
        self._run_id = run_id
        self._settings = settings
        self._framework_version = framework_version
        self._run: AgentRun | None = None
        self._started = 0.0
        self._active = False
        self._closed = False
        self._failures: list[Exception] = []
        self._anomaly_count = 0
        self._late_event_count = 0
        # Signals may arrive from several threads; also orders them against the end.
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
        """Return how many inconsistent framework signals were not recorded."""
        with self._lock:
            return self._anomaly_count

    @property
    def late_event_count(self) -> int:
        """Return how many framework signals arrived after the run had ended."""
        with self._lock:
            return self._late_event_count

    def close(self) -> None:
        """Stop observing. An active run is cancelled; its execution continues."""
        with self._lock:
            self._closed = True
            if self._active:
                self._finish(RunStatus.CANCELLED)
                self._raise_failures()

    def _incomplete_steps(self) -> list[dict[str, Any]]:
        """Describe the steps without an end; called once, when the run ends."""
        raise NotImplementedError

    def _check_usable(self) -> None:
        if self._closed:
            raise AdapterError("observation is closed")
        if self._run is not None:
            raise AdapterError("an observation handle cannot be reused")

    def _begin(self) -> None:
        """Persist the started run, or raise before anything is executed."""
        with self._lock:
            self._check_usable()
            run = start_run(
                AgentRun(
                    id=self._run_id,
                    agent_name=self._settings.agent_name,
                    metadata={
                        "framework": self._framework,
                        "framework_version": self._framework_version,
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
            self._started = time.perf_counter()
            self._active = True

    def _reject_stored_run(self) -> None:
        """Refuse a run ID in use, whose stored run would be overwritten."""
        try:
            self._service.get_run(self._run_id)
        except StorageNotFoundError:
            return
        raise AdapterError(f"run {self._run_id} is already stored; use a new run_id")

    def _on_failure(self, error: Exception) -> None:
        with self._lock:
            self._failures.append(error)
        # Only the type is logged: storage errors can contain captured content.
        _LOGGER.warning("failed to observe run %s: %s", self._run_id, type(error).__name__)

    def _finish_success(self, result: Any = None, **payload: Any) -> None:
        with self._lock:
            if not self._active:
                return
            self._finish(RunStatus.COMPLETED, **payload)
        self._raise_failures(result)

    def _finish_error(self, error: BaseException) -> None:
        # Runs user code, which must not wait on our lock.
        description = describe_error(error, self._settings.capture_io)
        with self._lock:
            if self._active:
                if isinstance(error, (asyncio.CancelledError, GeneratorExit)):
                    self._finish(RunStatus.CANCELLED)
                else:
                    self._finish(RunStatus.FAILED, error=description)
            count = len(self._failures)
        if count:
            with suppress(Exception):
                error.add_note(f"AgentGuard: {count} observation failure(s) in run {self._run_id}")

    def _finish(self, status: RunStatus, **payload: Any) -> None:
        """End the active run, collecting rather than raising persistence failures."""
        assert self._run is not None
        timing = {"duration_seconds": time.perf_counter() - self._started}
        self._active = False
        summary = {
            "failure_count": len(self._failures),
            "anomaly_count": self._anomaly_count,
            "incomplete_steps": self._incomplete_steps(),
        }
        run = self._run.model_copy(
            update={"metadata": {**self._run.metadata, "timing": timing, "observation": summary}}
        )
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
                self._record_lifecycle(EventType.RUN_COMPLETED, **payload)
            elif status is RunStatus.FAILED:
                self._record_lifecycle(EventType.RUN_FAILED, **payload)
        except Exception as failure:
            self._on_failure(failure)

    def _raise_failures(self, result: Any = None) -> None:
        failures = self.failures
        if failures and self._settings.on_observation_error == "raise":
            raise self._error_type(failures, result) from failures[0]

    def _record_lifecycle(self, event_type: EventType, **payload: Any) -> None:
        self._service.record_event(
            TraceEvent(
                run_id=self._run_id,
                sequence=0,
                event_type=event_type,
                timestamp=datetime.now(timezone.utc),
                payload={"framework": self._framework, **payload},
            )
        )
