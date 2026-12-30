"""Run lifecycle shared by adapters which execute the observed call themselves."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, TypeVar
from uuid import UUID

from agentguard.core.enums import EventType, RunStatus
from agentguard.core.lifecycle import cancel_run, complete_run, fail_run, start_run
from agentguard.core.models import AgentRun, TraceEvent
from agentguard.integrations.exceptions import AdapterError, ObservationError
from agentguard.integrations.persistence import (
    AnyTracingService,
    Completion,
    Steps,
    adrive,
    create_run_writer,
    drive,
)
from agentguard.integrations.serialization import describe_error
from agentguard.storage.exceptions import StorageNotFoundError

T = TypeVar("T")
_LOGGER = logging.getLogger(__name__)
_FAILURE_POLICIES = frozenset({"raise", "warn"})
_ENDINGS = {
    RunStatus.COMPLETED: complete_run,
    RunStatus.FAILED: fail_run,
    RunStatus.CANCELLED: cancel_run,
}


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

    Methods returning ``Steps`` are run with ``drive`` or ``adrive``. They hold
    no lock where they wait.
    """

    _framework: str
    _error_type: type[ObservationError] = ObservationError

    def __init__(
        self,
        service: AnyTracingService,
        run_id: UUID,
        settings: ObservationSettings,
        framework_version: str | None,
    ) -> None:
        self._writer = create_run_writer(service, run_id)
        self._run_id = run_id
        self._settings = settings
        self._framework_version = framework_version
        self._run: AgentRun | None = None
        self._started = 0.0
        self._starting = False
        self._active = False
        self._closed = False
        self._completion: Completion | None = None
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
    def recorded_run(self) -> AgentRun | None:
        """Return the run as it was last written, or ``None`` before the start.

        This includes a final state which the storage refused. After a storage failure,
        pass it to ``AsyncTracingService.recover_run``.
        """
        return self._run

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
        drive(self._close())

    async def aclose(self) -> None:
        """Close like ``close`` without blocking the event loop."""
        await adrive(self._close())

    def _close(self) -> Steps[None]:
        with self._lock:
            self._closed = True
        if (yield from self._finish(RunStatus.CANCELLED)):
            self._raise_failures()

    def _incomplete_steps(self) -> list[dict[str, Any]]:
        """Describe the steps without an end; called once, when the run ends."""
        raise NotImplementedError

    def _check_usable(self) -> None:
        if self._closed:
            raise AdapterError("observation is closed")
        if self._starting or self._run is not None:
            raise AdapterError("an observation handle cannot be reused")

    def _before_finish(self) -> None:
        """Release what observes the execution; called once, holding the lock."""

    def _reserve(self) -> None:
        """Claim the handle for one execution; ``_begin`` has to follow."""
        with self._lock:
            self._check_usable()
            self._starting = True

    def _begin(self) -> Steps[None]:
        """Persist the started run, or raise before anything is executed."""
        try:
            yield from self._reject_stored_run()
            self._run = run = start_run(
                AgentRun(
                    id=self._run_id,
                    agent_name=self._settings.agent_name,
                    metadata={
                        "framework": self._framework,
                        "framework_version": self._framework_version,
                    },
                )
            )
            self._writer.start_run(run)
            try:
                yield from self._require_stored()
            except (KeyboardInterrupt, SystemExit):
                # The run can be stored, but nothing will be executed.
                with suppress(Exception):
                    self._run = self._writer.fail_run(run)
                raise
            try:
                self._record_lifecycle(EventType.RUN_STARTED)
                yield from self._require_stored()
            except BaseException as error:
                try:
                    self._run = self._writer.fail_run(run)
                    yield from self._require_stored()
                except Exception as cleanup_error:
                    raise error from cleanup_error
                raise
            with self._lock:
                self._started = time.perf_counter()
                self._active = True
                closed = self._closed
        finally:
            self._starting = False
        if closed:
            yield from self._finish(RunStatus.CANCELLED)

    async def _astart(self, steps: Steps[T]) -> T:
        """Await the start, and end the run if it is cancelled meanwhile."""
        try:
            return await adrive(steps)
        except asyncio.CancelledError as error:
            drive(self._finish_error(error))
            raise

    def _require_stored(self) -> Steps[None]:
        failures = yield from self._writer.settle()
        if failures:
            raise failures[0]

    def _reject_stored_run(self) -> Steps[None]:
        """Refuse a run ID in use, whose stored run would be overwritten."""
        try:
            yield from self._writer.get_run()
        except StorageNotFoundError:
            return
        raise AdapterError(f"run {self._run_id} is already stored; use a new run_id")

    def _on_failure(self, error: Exception) -> None:
        with self._lock:
            self._failures.append(error)
        # Only the type is logged: storage errors can contain captured content.
        _LOGGER.warning("failed to observe run %s: %s", self._run_id, type(error).__name__)

    def _finish_success(self, result: Any = None, **payload: Any) -> Steps[None]:
        if (yield from self._finish(RunStatus.COMPLETED, **payload)):
            self._raise_failures(result)

    def _finish_error(self, error: BaseException) -> Steps[None]:
        if isinstance(error, (asyncio.CancelledError, GeneratorExit)):
            yield from self._finish(RunStatus.CANCELLED)
        else:
            # Runs user code, which must not wait on our lock.
            description = describe_error(error, self._settings.capture_io)
            yield from self._finish(RunStatus.FAILED, error=description)
        count = len(self.failures)
        if count:
            with suppress(Exception):
                error.add_note(f"AgentGuard: {count} observation failure(s) in run {self._run_id}")

    def _finish(self, status: RunStatus, **payload: Any) -> Steps[bool]:
        """End the active run, collecting rather than raising persistence failures.

        Returns whether this call ended it. If another one does, wait for that.
        """
        with self._lock:
            ending = self._active
            if ending:
                self._active = False
                self._completion = Completion()
                timing = {"duration_seconds": time.perf_counter() - self._started}
                self._before_finish()
                incomplete_steps = self._incomplete_steps()
            completion = self._completion
        if not ending:
            if completion is not None:
                yield from completion.wait()
            return False
        assert completion is not None
        interruption: BaseException | None = None
        try:
            # The failures of all events have to be known for the summary.
            try:
                yield from self._collect_failures()
            except (KeyboardInterrupt, SystemExit) as error:
                # Only the wait is given up; the final state is still submitted.
                interruption = error
            assert self._run is not None
            with self._lock:
                summary = {
                    "failure_count": len(self._failures),
                    "anomaly_count": self._anomaly_count,
                    "incomplete_steps": incomplete_steps,
                }
            metadata = {**self._run.metadata, "timing": timing, "observation": summary}
            run = self._run = self._run.model_copy(update={"metadata": metadata})
            # The writes are independent: losing one must not cost the other.
            try:
                if status is RunStatus.COMPLETED:
                    self._run = self._writer.complete_run(run)
                elif status is RunStatus.FAILED:
                    self._run = self._writer.fail_run(run)
                else:
                    self._run = self._writer.cancel_run(run)
            except Exception as failure:
                # Recovery must not store an ended run as running.
                self._run = _ENDINGS[status](run)
                self._on_failure(failure)
            try:
                if status is RunStatus.COMPLETED:
                    self._record_lifecycle(EventType.RUN_COMPLETED, **payload)
                elif status is RunStatus.FAILED:
                    self._record_lifecycle(EventType.RUN_FAILED, **payload)
            except Exception as failure:
                self._on_failure(failure)
            if interruption is not None:
                raise interruption
            yield from self._collect_failures()
        finally:
            completion.finish()
        return True

    def _collect_failures(self) -> Steps[None]:
        for failure in (yield from self._writer.settle()):
            self._on_failure(failure)

    def _raise_failures(self, result: Any = None) -> None:
        failures = self.failures
        if failures and self._settings.on_observation_error == "raise":
            raise self._error_type(failures, result) from failures[0]

    def _record_lifecycle(self, event_type: EventType, **payload: Any) -> None:
        self._writer.record_event(
            TraceEvent(
                run_id=self._run_id,
                sequence=0,
                event_type=event_type,
                timestamp=datetime.now(timezone.utc),
                payload={"framework": self._framework, **payload},
            )
        )
