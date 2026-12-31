"""Execution of test cases, and checks of runs that were recorded before."""

from __future__ import annotations

import asyncio
import copy
import inspect
from collections import deque
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Coroutine,
    Iterable,
    Iterator,
    Mapping,
)
from dataclasses import dataclass
from typing import Any, NamedTuple, TypeVar
from uuid import UUID, uuid4

from agentguard.core.enums import RunStatus
from agentguard.observability import PricingTable
from agentguard.storage.async_protocol import AsyncStorageBackend
from agentguard.storage.exceptions import StorageError, StorageNotFoundError
from agentguard.storage.protocol import StorageBackend
from agentguard.testing.assertion import CustomAssertion, run_check
from agentguard.testing.cases import AgentTestCase, AgentTestSuite
from agentguard.testing.execution import Execution, aload_execution, load_execution
from agentguard.testing.results import CaseResult, CaseStatus, SuiteResult, combine, excerpt

Target = Callable[[AgentTestCase, UUID], Any]
AsyncTarget = Callable[[AgentTestCase, UUID], Awaitable[Any]]
_Result = TypeVar("_Result")


@dataclass(frozen=True)
class AgentOutput:
    """Returned by a target to give the output that is checked.

    It replaces the recorded output, and must be convertible to JSON.
    """

    value: Any


class Executed(NamedTuple):
    """A checked case. ``execution`` is ``None`` if there is no recorded run."""

    case: AgentTestCase
    result: CaseResult
    execution: Execution | None


class _Outcome(NamedTuple):
    """What a target returned, or the type and message of the exception that it raised."""

    returned: Any = None
    error: str | None = None
    text: str | None = None


def check_execution(
    case: AgentTestCase, execution: Execution, *, target_error: str | None = None
) -> CaseResult:
    """Check an execution against all expectations of a case.

    ``target_error`` is the type of the exception that the target raised. If the
    run is completed nevertheless, something failed which the run does not show.
    The case is then an ``error``, unless a check failed.
    """
    checks = tuple(run_check(assertion, execution) for assertion in case.checks())
    status, error = combine(checks), None
    if target_error and execution.run.status is RunStatus.COMPLETED:
        error = f"the target raised {target_error}, but the run is completed"
        if status is not CaseStatus.FAILED:
            status = CaseStatus.ERROR
    return _result(
        case, status, execution=execution, checks=checks, error=error, target_error=target_error
    )


class CaseRunner:
    """Run an agent for test cases, or check recorded runs, one case at a time.

    A target is called with a copy of the case and a new run ID, which it must
    pass to its adapter. An exception that it raises is part of the result. Only
    a ``StorageError`` is raised again, because later cases would fail as well.
    """

    def __init__(self, storage: StorageBackend, *, pricing: PricingTable | None = None) -> None:
        if _is_async(storage):
            raise TypeError("an asynchronous storage backend needs AsyncCaseRunner")
        self._storage = storage
        self._pricing = pricing

    def iter_target(self, cases: Iterable[AgentTestCase], target: Target) -> Iterator[Executed]:
        """Execute and check the cases. Each one starts when its result is requested.

        Raises:
            StorageError: If a run cannot be recorded or read.
            TypeError: If the target is asynchronous.
        """
        for case in cases:
            run_id = uuid4()
            outcome = _call(target, case, run_id)
            yield _conclude(case, run_id, self._load(run_id), outcome)

    def iter_recorded(
        self, cases: Iterable[AgentTestCase], runs: Mapping[str, UUID]
    ) -> Iterator[Executed]:
        """Check recorded runs, given by case ID. A case without a run is an ``error``.

        Raises:
            StorageError: If a run cannot be read.
        """
        for case in cases:
            run_id = runs.get(case.id)
            execution = None if run_id is None else self._load(run_id)
            yield _conclude(case, run_id, execution)

    def run(self, suite: AgentTestSuite, target: Target) -> SuiteResult:
        """Execute and check all cases of a suite. See ``iter_target``."""
        results = tuple(executed.result for executed in self.iter_target(suite, target))
        return SuiteResult(suite=suite.name, cases=results)

    def check_recorded(self, suite: AgentTestSuite, runs: Mapping[str, UUID]) -> SuiteResult:
        """Check recorded runs against a suite. See ``iter_recorded``.

        Raises:
            ValueError: If ``runs`` has a case ID which is not in the suite.
        """
        _check_case_ids(suite, runs)
        results = tuple(executed.result for executed in self.iter_recorded(suite, runs))
        return SuiteResult(suite=suite.name, cases=results)

    def _load(self, run_id: UUID) -> Execution | None:
        return _load(self._storage, run_id, self._pricing)


class AsyncCaseRunner:
    """Asynchronous counterpart of ``CaseRunner``, for up to ``concurrency`` cases at once.

    ``timeout`` limits each call of a target in seconds. The target is cancelled,
    and its ``target_error`` is ``TimeoutError``. A target that suppresses the
    cancellation is waited for.

    Checks run in worker threads, so that they do not block the event loop. With
    ``concurrency``, custom assertion functions can therefore run in parallel.
    """

    def __init__(
        self,
        storage: AsyncStorageBackend | StorageBackend,
        *,
        pricing: PricingTable | None = None,
        concurrency: int = 1,
        timeout: float | None = None,
    ) -> None:
        if concurrency < 1:
            raise ValueError("concurrency must be positive")
        if timeout is not None and not timeout > 0:
            raise ValueError("timeout must be positive")
        self._storage = storage
        self._pricing = pricing
        self._concurrency = concurrency
        self._timeout = timeout

    def iter_target(
        self, cases: Iterable[AgentTestCase], target: AsyncTarget
    ) -> AsyncGenerator[Executed, None]:
        """Execute and check the cases, and yield them in their order.

        At most ``concurrency`` cases are read ahead of the results. A consumer
        that stops early should call ``aclose``, for example with
        ``contextlib.aclosing``. This cancels the cases that are still running.

        Raises:
            StorageError: If a run cannot be recorded or read.
            TypeError: If the target is not asynchronous.
        """
        return in_order(cases, lambda case: self.execute(case, target), self._concurrency)

    def iter_recorded(
        self, cases: Iterable[AgentTestCase], runs: Mapping[str, UUID]
    ) -> AsyncGenerator[Executed, None]:
        """Check recorded runs, given by case ID. A case without a run is an ``error``.

        Raises:
            StorageError: If a run cannot be read.
        """
        return in_order(cases, lambda case: self.check(case, runs.get(case.id)), self._concurrency)

    async def run(self, suite: AgentTestSuite, target: AsyncTarget) -> SuiteResult:
        """Execute and check all cases of a suite. See ``iter_target``."""
        results = [executed.result async for executed in self.iter_target(suite, target)]
        return SuiteResult(suite=suite.name, cases=tuple(results))

    async def check_recorded(self, suite: AgentTestSuite, runs: Mapping[str, UUID]) -> SuiteResult:
        """Check recorded runs against a suite. See ``iter_recorded``.

        Raises:
            ValueError: If ``runs`` has a case ID which is not in the suite.
        """
        _check_case_ids(suite, runs)
        results = [executed.result async for executed in self.iter_recorded(suite, runs)]
        return SuiteResult(suite=suite.name, cases=tuple(results))

    async def execute(self, case: AgentTestCase, target: AsyncTarget) -> Executed:
        """Execute and check one case."""
        run_id = uuid4()
        outcome = await _acall(target, case, run_id, self._timeout)
        return await self._check(case, run_id, outcome)

    async def check(self, case: AgentTestCase, run_id: UUID | None) -> Executed:
        """Check one recorded run."""
        return await self._check(case, run_id)

    async def _check(
        self, case: AgentTestCase, run_id: UUID | None, outcome: _Outcome | None = None
    ) -> Executed:
        execution = None if run_id is None else await self._load(run_id)
        return await asyncio.to_thread(_conclude, case, run_id, execution, outcome)

    async def _load(self, run_id: UUID) -> Execution | None:
        if not _is_async(self._storage):
            return await asyncio.to_thread(_load, self._storage, run_id, self._pricing)
        # The adapter may have submitted writes without waiting for them.
        await self._storage.flush()
        try:
            return await aload_execution(self._storage, run_id, self._pricing)
        except StorageNotFoundError:
            return None


async def in_order(
    cases: Iterable[AgentTestCase],
    work: Callable[[AgentTestCase], Coroutine[Any, Any, _Result]],
    concurrency: int,
) -> AsyncGenerator[_Result, None]:
    """Yield the results of the work in the order of the cases, some of them ahead."""
    source = iter(cases)
    tasks: deque[asyncio.Task[_Result]] = deque()
    try:
        while True:
            while len(tasks) < concurrency:
                try:
                    case = next(source)
                except StopIteration:
                    break
                tasks.append(asyncio.create_task(work(case)))
            if not tasks:
                return
            # Awaiting the task itself would lose a cancellation that it suppresses.
            await asyncio.wait([tasks[0]])
            yield tasks.popleft().result()
    finally:
        await _cancel(tasks)


def _call(target: Target, case: AgentTestCase, run_id: UUID) -> _Outcome:
    given = copy_case(case)
    try:
        returned = target(given, run_id)
    except (Exception, SystemExit, asyncio.CancelledError) as error:
        return _failure(error)
    if inspect.isawaitable(returned):
        if inspect.iscoroutine(returned):
            returned.close()
        raise TypeError("an asynchronous target needs AsyncCaseRunner")
    return _Outcome(returned)


async def _acall(
    target: AsyncTarget, case: AgentTestCase, run_id: UUID, timeout: float | None
) -> _Outcome:
    given = copy_case(case)
    scope = asyncio.timeout(timeout)
    try:
        async with scope:
            returned = target(given, run_id)
            is_async = inspect.isawaitable(returned)
            if is_async:
                returned = await returned
    except asyncio.CancelledError as error:
        task = asyncio.current_task()
        if task is not None and task.cancelling():
            raise
        # Nobody cancelled this case, so something inside of the agent was cancelled.
        outcome = _failure(error)
    except (Exception, SystemExit) as error:
        outcome = _failure(error)
    else:
        if not is_async:
            raise TypeError("a synchronous target needs CaseRunner")
        outcome = _Outcome(returned)
    # The target may have turned the cancellation into a result or another exception.
    return _Outcome(error=TimeoutError.__name__) if scope.expired() else outcome


def _failure(error: BaseException) -> _Outcome:
    if isinstance(error, StorageError) and not isinstance(error, StorageNotFoundError):
        raise error
    try:
        text = excerpt(str(error)) or None
    except Exception:  # The class of the exception can be anything.
        text = None
    return _Outcome(error=type(error).__name__, text=text)


def copy_case(case: AgentTestCase) -> AgentTestCase:
    """Copy a case deeply, except for functions, which may be objects with any state."""
    functions = [each.function for each in case.assertions if isinstance(each, CustomAssertion)]
    return copy.deepcopy(case, {id(function): function for function in functions})


def _load(storage: StorageBackend, run_id: UUID, pricing: PricingTable | None) -> Execution | None:
    try:
        return load_execution(storage, run_id, pricing)
    except StorageNotFoundError:
        return None


def _conclude(
    case: AgentTestCase,
    run_id: UUID | None,
    execution: Execution | None,
    outcome: _Outcome | None = None,
) -> Executed:
    """Check a case. ``outcome`` is ``None`` for a run that was recorded before."""
    executed = _check(case, run_id, execution, outcome)
    if outcome is None or outcome.text is None:
        return executed
    result = executed.result.model_copy(update={"target_error_text": outcome.text})
    return executed._replace(result=result)


def _check(
    case: AgentTestCase,
    run_id: UUID | None,
    execution: Execution | None,
    outcome: _Outcome | None,
) -> Executed:
    target_error = outcome.error if outcome else None
    if execution is None:
        if run_id is None:
            problem = "no run was given for the case"
        elif outcome is None:
            problem = "the run is not stored"
        elif target_error:
            problem = f"the target raised {target_error}, and no run was recorded"
        else:
            problem = "no run was recorded; the target must pass run_id to its adapter"
        result = _result(
            case, CaseStatus.ERROR, run_id=run_id, error=problem, target_error=target_error
        )
        return Executed(case, result, None)
    if outcome and isinstance(outcome.returned, AgentOutput):
        try:
            execution = execution.with_output(outcome.returned.value)
        except Exception as error:  # Serializers of the user can raise anything.
            problem = f"the AgentOutput is not convertible to JSON ({type(error).__name__})"
            result = _result(case, CaseStatus.ERROR, execution=execution, error=problem)
            return Executed(case, result, execution)
    return Executed(case, check_execution(case, execution, target_error=target_error), execution)


def _result(
    case: AgentTestCase, status: CaseStatus, *, execution: Execution | None = None, **fields: Any
) -> CaseResult:
    if execution is not None:
        fields |= {
            "run_id": execution.run.id,
            "run_status": execution.run.status,
            "figures": execution.figures(),
        }
    return CaseResult(
        case_id=case.id,
        case_fingerprint=case.fingerprint,
        name=case.name,
        tags=case.tags,
        status=status,
        **fields,
    )


def _check_case_ids(suite: AgentTestSuite, runs: Mapping[str, UUID]) -> None:
    unknown = set(runs) - {case.id for case in suite.cases}
    if unknown:
        raise ValueError(f"unknown case IDs: {', '.join(sorted(unknown))}")


def _is_async(storage: object) -> bool:
    # An isinstance check compares names only, which are the same for both kinds.
    return inspect.iscoroutinefunction(getattr(storage, "get_run", None))


async def _cancel(tasks: Iterable[asyncio.Task[Any]]) -> None:
    """Cancel tasks and wait for their end, even if the waiting is cancelled."""
    cancelled = None
    for task in tasks:
        task.cancel()
    while pending := [task for task in tasks if not task.done()]:
        try:
            await asyncio.wait(pending)
        except asyncio.CancelledError as error:
            cancelled = error
    for task in tasks:
        if not task.cancelled():
            task.exception()  # Otherwise asyncio logs it as never retrieved.
    if cancelled is not None:
        raise cancelled


__all__ = [
    "AgentOutput",
    "AsyncCaseRunner",
    "AsyncTarget",
    "CaseRunner",
    "Executed",
    "Target",
    "check_execution",
]
