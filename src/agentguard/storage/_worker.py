"""The thread that executes the operations of an asynchronous storage backend."""

from __future__ import annotations

import atexit
import logging
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from functools import partial
from queue import Empty, SimpleQueue
from typing import Any

from agentguard.storage.exceptions import (
    StorageClosedError,
    StorageError,
    StorageQueueFullError,
    TransientStorageError,
)
from agentguard.storage.retry import RetryPolicy
from agentguard.storage.sqlite import SQLiteStorageBackend, _Write

_logger = logging.getLogger(__name__)

# Time in seconds for completing writes when the interpreter exits.
_EXIT_TIMEOUT = 10.0


@dataclass(frozen=True, slots=True)
class StorageStats:
    """Counters of an asynchronous backend since it was created.

    ``pending``, ``written``, and ``failed`` count accepted runs and events.
    Withdrawn writes are in none of them. ``transactions`` counts committed
    write transactions, and ``retries`` repeated attempts of any operation.
    """

    pending: int
    written: int
    failed: int
    retries: int
    transactions: int


@dataclass(slots=True, eq=False)
class Job:
    """One operation: rows to write, any other action, or nothing but its position."""

    write: _Write | None = None
    action: Callable[[SQLiteStorageBackend], Any] | None = None
    # What failed, for the log. None for operations that change nothing.
    failure: str | None = None
    future: Future[Any] = field(default_factory=Future)

    @property
    def records(self) -> int:
        return len(self.write.runs) + len(self.write.events) if self.write else 0

    @property
    def changes(self) -> int:
        """Number of changes that are lost if the job is not executed."""
        return max(self.records, 1) if self.failure else 0


class StorageWorker:
    """Execute jobs in order in one thread, and adjacent writes in one transaction.

    The thread refers to this object but not to the backend, so an unclosed
    backend can be collected. It starts with the first job.
    """

    def __init__(
        self,
        open_storage: Callable[[], SQLiteStorageBackend],
        *,
        capacity: int,
        batch_size: int,
        block: bool,
        retry: RetryPolicy,
    ) -> None:
        self._open_storage = open_storage
        self._capacity = capacity
        self._batch_size = batch_size
        self._block = block
        self._retry = retry
        # Completed when the thread has ended. It is running, so that a waiting
        # caller which is cancelled does not cancel it for the others.
        self.finished: Future[None] = Future()
        self.finished.set_running_or_notify_cancel()

        # The condition protects the state below, and is notified when space
        # becomes available. The thread waits for the queue instead, because
        # only SimpleQueue.put is safe in a finalizer.
        self._changed = threading.Condition()
        self._wake: SimpleQueue[None] = SimpleQueue()
        self._expired = threading.Event()
        # What an expired timeout cost: lost changes, and those of unknown outcome.
        self.loss: tuple[int, int] | None = None
        self._thread: threading.Thread | None = None
        self._pid: int | None = None
        self._jobs: deque[Job] = deque()
        self._running: Sequence[Job] = ()
        self._abandoned = False
        self._closed = False
        self._broken: str | None = None
        self._pending = self._written = self._failed = 0
        self._retries = self._transactions = 0

        # Used by the thread only.
        self._storage: SQLiteStorageBackend | None = None
        self._group: Sequence[Job] = ()

    # Called from any thread

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def stats(self) -> StorageStats:
        self.check_process()
        with self._changed:
            return StorageStats(
                pending=self._pending,
                written=self._written,
                failed=self._failed,
                retries=self._retries,
                transactions=self._transactions,
            )

    def check_process(self) -> None:
        """Raise in a forked child, where the thread does not exist."""
        if self._pid is not None and self._pid != os.getpid():
            raise StorageError("the storage was opened in another process and cannot be used here")

    def check_can_wait(self) -> None:
        """Raise in the thread, which would wait for itself."""
        if threading.current_thread() is self._thread:
            raise StorageError("a callback of the storage cannot wait for the storage")

    def submit(self, job: Job, *, limited: bool = False) -> Future[Any]:
        """Add a job. A limited one needs space in the queue."""
        self.check_process()
        if not limited:
            self.check_can_wait()
        in_worker = threading.current_thread() is self._thread
        with self._changed:
            self._check_usable()
            while limited and self._pending >= self._capacity:
                if in_worker or not (self._block or (job.write and job.write.runs)):
                    raise StorageQueueFullError(f"{self._pending} writes are waiting")
                self._changed.wait()
                self._check_usable()
            if self._thread is None:
                self._start()
            job.future.add_done_callback(partial(self._withdrawn, job.records))
            self._pending += job.records
            self._jobs.append(job)
            self._wake.put(None)
        return job.future

    def flush(self) -> Future[Any] | None:
        """Return a future of the completion of all jobs, or None if there was none."""
        self.check_process()
        with self._changed:
            self._check_usable()
            if self._thread is None:
                return None
        return self.submit(Job())

    def request_close(self) -> None:
        """Refuse new jobs, and end the thread after the waiting ones."""
        self.check_process()
        with self._changed:
            self._closed = True
            self._changed.notify_all()
            if self._thread is None and not self.finished.done():
                self.finished.set_result(None)
        self._wake.put(None)

    def abandon(self) -> None:
        """End the thread after the waiting jobs. Safe during garbage collection."""
        self._abandoned = True
        self._wake.put(None)

    def expire(self) -> tuple[int, int]:
        """Fail the waiting jobs, and stop repeating the one that is running.

        Return the numbers of changes that are lost and whose outcome is unknown.
        """
        with self._changed:
            self._expired.set()
            jobs = self._take_all()
            unknown = sum(job.changes for job in self._running)
            lost = sum(job.changes for job in jobs)
            if self.loss is None and lost + unknown:
                self.loss = lost, unknown
            self._account(jobs, failed=sum(job.records for job in jobs))
        for job in jobs:
            self._resolve(job, StorageClosedError("the storage was closed before the operation"))
        return lost, unknown

    def _check_usable(self) -> None:
        if self._broken is not None:
            raise StorageError(self._broken)
        if self._closed:
            raise StorageClosedError("the storage is closed")

    def _start(self) -> None:
        thread = threading.Thread(target=self._run, name="agentguard-storage", daemon=True)
        _live.add(self)
        try:
            thread.start()
        except RuntimeError as exc:
            _live.discard(self)
            raise StorageError("failed to start the storage thread") from exc
        self._thread = thread
        self._pid = os.getpid()

    def _withdrawn(self, records: int, future: Future[Any]) -> None:
        if future.cancelled():
            with self._changed:
                self._pending -= records
                self._changed.notify_all()

    def _take_all(self) -> list[Job]:
        """Remove the waiting jobs, except cancelled ones. Needs the condition."""
        jobs = [job for job in self._jobs if job.future.set_running_or_notify_cancel()]
        self._jobs.clear()
        return jobs

    def _account(self, jobs: Sequence[Job], *, written: int = 0, failed: int = 0) -> None:
        """Remove completed jobs from the counters. Needs the condition."""
        self._pending -= sum(job.records for job in jobs)
        self._written += written
        self._failed += failed
        self._changed.notify_all()

    @staticmethod
    def _resolve(job: Job, error: Exception | None, result: Any = None) -> None:
        if error is not None and job.failure:
            cause = f" ({type(error.__cause__).__name__})" if error.__cause__ else ""
            _logger.warning("%s: %s%s", job.failure, type(error).__name__, cause)
        try:
            if error is not None:
                job.future.set_exception(error)
            else:
                job.future.set_result(result)
        except BaseException:
            # Future itself handles only an Exception of a callback.
            _logger.exception("a callback of a storage operation failed")

    # Called in the thread

    def _run(self) -> None:
        try:
            while self._step():
                pass
        except BaseException as exc:
            self._break(exc)
        try:
            if self._storage is not None:
                self._storage.close()
        except BaseException:
            _logger.exception("failed to close the database")
        finally:
            self._storage = None
            _live.discard(self)
            self.finished.set_result(None)

    def _step(self) -> bool:
        """Execute the next group, or return False if there will be none."""
        self._group = self._next_group()
        if not self._group:
            return False
        first = self._group[0]
        result = None
        errors: Sequence[Exception | None] = [None]
        if first.write is not None:
            errors = self._write([job.write for job in self._group if job.write])
        elif first.action is not None:
            try:
                result = self._attempt(partial(self._act, first.action))
            except Exception as exc:
                errors = [exc]
        self._settle(self._group, errors, result)
        # Results must not stay referenced while the thread waits.
        self._group = ()
        return True

    def _next_group(self) -> list[Job]:
        """Wait for a job, and return it with the writes that directly follow."""
        while True:
            # A wake-up announces a change made before it, so those which are
            # removed here belong to changes that are seen below.
            try:
                while True:
                    self._wake.get_nowait()
            except Empty:
                pass
            with self._changed:
                group: list[Job] = []
                size = 0
                while self._jobs:
                    job = self._jobs[0]
                    if group and (
                        job.write is None
                        or group[0].write is None
                        or size + job.records > self._batch_size
                    ):
                        break
                    self._jobs.popleft()
                    if job.future.set_running_or_notify_cancel():
                        group.append(job)
                        size += job.records
                if group:
                    self._running = group
                    return group
                if self._closed or self._abandoned:
                    self._closed = True
                    return []
            self._wake.get()

    def _opened(self) -> SQLiteStorageBackend:
        if self._storage is None:
            self._storage = self._open_storage()
        return self._storage

    def _act(self, action: Callable[[SQLiteStorageBackend], Any]) -> Any:
        return action(self._opened())

    def _attempt(self, action: Callable[[], Any]) -> Any:
        """Call the action again after transient failures, as the policy allows."""
        for delay in self._retry.delays():
            try:
                return action()
            except TransientStorageError:
                if self._expired.wait(delay):
                    raise
            with self._changed:
                self._retries += 1
        return action()

    def _write(self, writes: Sequence[_Write]) -> list[Exception | None]:
        """Store a group, and return the error of each write."""
        errors: list[Exception | None] = []

        def attempt() -> None:
            nonlocal errors
            errors = []
            errors = self._opened()._write_group(writes)
            if isinstance(errors[0], TransientStorageError):
                raise errors[0]

        try:
            self._attempt(attempt)
        except Exception as exc:
            # Without errors of the writes, the database could not be opened.
            return errors or [_copy(exc) for _ in writes]
        return errors

    def _settle(self, jobs: Sequence[Job], errors: Sequence[Exception | None], result: Any) -> None:
        """Count completed jobs, and then report to those who wait for them."""
        failed = sum(job.records for job, error in zip(jobs, errors, strict=True) if error)
        with self._changed:
            self._running = ()
            self._transactions += any(
                job.failure and not error for job, error in zip(jobs, errors, strict=True)
            )
            written = sum(job.records for job in jobs) - failed
            self._account(jobs, written=written, failed=failed)
        for job, error in zip(jobs, errors, strict=True):
            self._resolve(job, error, result)

    def _break(self, cause: BaseException) -> None:
        """Fail everything after an error that the thread cannot survive."""
        message = f"the storage thread failed: {type(cause).__name__}"
        _logger.error(message, exc_info=cause)
        with self._changed:
            self._broken = message
            unsettled = [*self._running, *self._take_all()]
            jobs = {id(job): job for job in (*self._group, *unsettled)}
            self._running = ()
            self._account(unsettled, failed=sum(job.records for job in unsettled))
        for job in jobs.values():
            if not job.future.done():
                self._resolve(job, StorageError(message))


def _copy(error: Exception) -> Exception:
    """Return an equal error, since each caller adds its own traceback."""
    if not isinstance(error, StorageError):
        return error
    copy = type(error)(*error.args)
    copy.__cause__ = error.__cause__
    return copy


# Workers whose thread has not ended.
_live: set[StorageWorker] = set()


@atexit.register
def _complete_at_exit() -> None:
    """Complete the writes of backends that were not closed, for a limited time."""
    deadline = time.monotonic() + _EXIT_TIMEOUT
    workers = [worker for worker in tuple(_live) if worker._pid == os.getpid()]
    for worker in workers:
        worker.request_close()
    lost = 0
    for worker in workers:
        try:
            worker.finished.result(max(0.0, deadline - time.monotonic()))
        except TimeoutError:
            lost += sum(worker.expire())
    if lost:
        _logger.error("%d writes were lost at exit, because a storage was not closed", lost)
