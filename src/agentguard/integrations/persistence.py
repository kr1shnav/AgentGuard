"""One way for adapters to use synchronous and asynchronous tracing services.

An adapter describes a sequence of writes as a generator, which yields where the
writes have to be finished. Its synchronous methods block there, and its
asynchronous ones await. With a ``TracingService`` nothing has to be waited for,
because each write is finished when it returns.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
from collections.abc import Callable, Coroutine, Generator
from dataclasses import dataclass
from typing import Any, TypeAlias, TypeVar
from uuid import UUID

from agentguard.core.lifecycle import cancel_run, complete_run, fail_run
from agentguard.core.models import AgentRun, TraceEvent
from agentguard.integrations.exceptions import AdapterError
from agentguard.tracing.async_service import AsyncTracingService
from agentguard.tracing.service import TracingService

T = TypeVar("T")
AnyTracingService: TypeAlias = TracingService | AsyncTracingService


@dataclass(frozen=True, slots=True)
class Wait:
    """A point at which the caller has to wait, in either way."""

    block: Callable[[], Any]
    wait: Callable[[], Coroutine[Any, Any, Any]]


Steps: TypeAlias = Generator[Wait, Any, T]


class Completion:
    """The end of a run, for which other callers can wait."""

    def __init__(self) -> None:
        self._thread = threading.get_ident()
        self._done: concurrent.futures.Future[None] = concurrent.futures.Future()

    def finish(self) -> None:
        self._done.set_result(None)

    def wait(self) -> Steps[None]:
        if not self._done.done():
            yield Wait(self._block, self._await)

    def _block(self) -> None:
        # The other caller may be a coroutine in the event loop of this thread.
        if self._thread != threading.get_ident():
            self._done.result()

    async def _await(self) -> None:
        # Shielded, because cancelling the wrapper would cancel the future.
        await asyncio.shield(asyncio.wrap_future(self._done))


class RunWriter:
    """Write one run with a ``TracingService``. Failures are raised at once."""

    def __init__(self, service: Any, run_id: UUID) -> None:
        self._service = service
        self._run_id = run_id

    def start_run(self, run: AgentRun) -> None:
        self._service.start_run(run)

    def record_event(self, event: TraceEvent) -> TraceEvent:
        return self._service.record_event(event)

    def complete_run(self, run: AgentRun) -> AgentRun:
        return self._service.complete_run(run)

    def fail_run(self, run: AgentRun) -> AgentRun:
        return self._service.fail_run(run)

    def cancel_run(self, run: AgentRun) -> AgentRun:
        return self._service.cancel_run(run)

    def get_run(self) -> Steps[AgentRun]:
        """Return the stored run."""
        return self._service.get_run(self._run_id)
        yield  # Makes this a generator.

    def settle(self) -> Steps[list[Exception]]:
        """Finish the writes made so far and return their failures."""
        return []
        yield


class SubmittingRunWriter(RunWriter):
    """Submit the writes of one run. Failures are returned by ``settle``."""

    def start_run(self, run: AgentRun) -> None:
        self._service.submit_run(run)

    def record_event(self, event: TraceEvent) -> TraceEvent:
        return self._service.submit_event(event)

    def complete_run(self, run: AgentRun) -> AgentRun:
        return self._submit(complete_run(run))

    def fail_run(self, run: AgentRun) -> AgentRun:
        return self._submit(fail_run(run))

    def cancel_run(self, run: AgentRun) -> AgentRun:
        return self._submit(cancel_run(run))

    def _submit(self, run: AgentRun) -> AgentRun:
        self._service.submit_run(run)
        return run

    def get_run(self) -> Steps[AgentRun]:
        def read() -> Coroutine[Any, Any, AgentRun]:
            return self._service.get_run(self._run_id)

        return (yield Wait(lambda: _run_blocking(read), read))

    def settle(self) -> Steps[list[Exception]]:
        return (
            yield Wait(
                lambda: self._service.settle_blocking(self._run_id),
                lambda: self._service.settle(self._run_id),
            )
        )


def create_run_writer(service: AnyTracingService, run_id: UUID) -> RunWriter:
    """Return the writer for the kind of ``service``."""
    if isinstance(service, AsyncTracingService):
        return SubmittingRunWriter(service, run_id)
    return RunWriter(service, run_id)


def check_service(service: AnyTracingService) -> None:
    """Refuse an asynchronous service whose storage cannot be used by callbacks."""
    if isinstance(service, AsyncTracingService) and not service.supports_submission:
        raise AdapterError(
            "adapters need a storage which implements WriteBehindStorage, "
            "because frameworks call them synchronously"
        )


def drive(steps: Steps[T]) -> T:
    """Run ``steps``, blocking the calling thread at each wait."""
    return _drive(steps, lambda: next(steps))


async def adrive(steps: Steps[T]) -> T:
    """Run ``steps``, awaiting each wait.

    A cancellation is raised after the last step, so that a run is not left
    without its final state. The remaining waits then block. An error of the
    remaining steps becomes the cause of the cancellation and does not replace it.
    """

    def advance(function: Callable[[], Wait]) -> tuple[Wait | None, Any]:
        try:
            return function(), None
        except StopIteration as stop:
            return None, stop.value

    wait, result = advance(lambda: next(steps))
    while wait is not None:
        try:
            value = await wait.wait()
        except asyncio.CancelledError as cancellation:
            pending = wait
            try:
                _drive(steps, lambda: _resume(steps, pending))
            except Exception as error:
                raise cancellation from error
            raise
        except Exception as error:
            failure = error
            wait, result = advance(lambda: steps.throw(failure))
        else:
            wait, result = advance(lambda: steps.send(value))
    return result


def _drive(steps: Steps[T], advance: Callable[[], Wait]) -> T:
    while True:
        try:
            wait = advance()
        except StopIteration as stop:
            return stop.value
        advance = _resumption(steps, wait)


def _resumption(steps: Steps[Any], wait: Wait) -> Callable[[], Wait]:
    return lambda: _resume(steps, wait)


def _resume(steps: Steps[Any], wait: Wait) -> Wait:
    try:
        value = wait.block()
    except BaseException as error:
        # Also a KeyboardInterrupt, so that the steps can end the run.
        return steps.throw(error)
    return steps.send(value)


def _run_blocking(read: Callable[[], Coroutine[Any, Any, T]]) -> T:
    """Run a coroutine to its end, also in a thread that runs an event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(read())
    with concurrent.futures.ThreadPoolExecutor(1) as executor:
        return executor.submit(lambda: asyncio.run(read())).result()
