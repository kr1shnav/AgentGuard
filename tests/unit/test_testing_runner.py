"""Execution of cases with synchronous and asynchronous targets, and recorded runs."""

import asyncio
import json
import threading
from contextlib import aclosing
from uuid import uuid4

import pytest
from evaluation_support import PRICING, execution, llm, record

from agentguard.core import RunStatus
from agentguard.storage import (
    AsyncSQLiteStorageBackend,
    SQLiteStorageBackend,
    StorageError,
    StorageNotFoundError,
)
from agentguard.testing import (
    AgentTestCase,
    AgentTestSuite,
    CaseStatus,
    CheckResult,
    CheckStatus,
    HasMetadata,
    custom,
)
from agentguard.testing.runner import (
    AgentOutput,
    AsyncCaseRunner,
    CaseRunner,
    check_execution,
)

PASSED, FAILED, ERROR, INCONCLUSIVE = (
    CaseStatus.PASSED,
    CaseStatus.FAILED,
    CaseStatus.ERROR,
    CaseStatus.INCONCLUSIVE,
)


def make_case(case_id="a", **fields):
    return AgentTestCase(id=case_id, **fields)


def make_suite(*cases, **fields):
    return AgentTestSuite(name="suite", cases=cases or (make_case(),), **fields)


def store(storage, run_id=None, *calls, **options):
    run, events = record(*calls, run_id=run_id, **options)
    storage.save_run(run)
    for event in events:
        storage.save_event(event)
    return run.id


@pytest.fixture
def storage():
    backend = SQLiteStorageBackend()
    yield backend
    backend.close()


@pytest.fixture(params=["sync", "async", "async runner, sync storage"])
def execute(request, storage, tmp_path):
    """Run a suite with a target ``(case, run_id, store)`` in each kind of runner."""

    def run(suite, target, **options):
        if request.param == "sync":
            return CaseRunner(storage, **options).run(
                suite,
                lambda case, run_id: target(case, run_id, lambda *a, **k: store(storage, *a, **k)),
            )

        async def main(backend):
            async def wrapped(case, run_id):
                runs = []
                try:
                    return target(case, run_id, lambda *a, **k: runs.append((a, k)))
                finally:
                    for (stored_id, *calls), fields in runs:
                        if backend is storage:
                            store(storage, stored_id, *calls, **fields)
                        else:
                            run, events = record(*calls, run_id=stored_id, **fields)
                            # Not awaited, as adapters do in synchronous callbacks.
                            backend.submit_run(run)
                            for event in events:
                                backend.submit_event(event)

            return await AsyncCaseRunner(backend, **options).run(suite, wrapped)

        async def with_storage():
            if request.param != "async":
                return await main(storage)
            async with AsyncSQLiteStorageBackend(tmp_path / "runs.sqlite") as backend:
                return await main(backend)

        return asyncio.run(with_storage())

    return run


def only(result):
    (case,) = result.cases
    return case


def test_cases_are_executed_with_defaults_and_fresh_run_ids(execute) -> None:
    seen = []

    def target(case, run_id, store):
        seen.append((case.id, case.config, run_id))
        store(run_id, llm(10, 5))

    suite = make_suite(make_case("a"), make_case("b", config={"x": 2}), config={"x": 1})
    result = execute(suite, target, pricing=PRICING)
    assert result.suite == "suite" and result.passed
    assert [(name, config) for name, config, _ in seen] == [("a", {"x": 1}), ("b", {"x": 2})]
    assert [case.run_id for case in result.cases] == [run_id for *_, run_id in seen]
    assert len({run_id for *_, run_id in seen}) == 2
    assert result.cases[0].run_status is RunStatus.COMPLETED
    assert result.cases[0].figures.estimated_cost is not None


def test_target_cannot_change_the_definition(execute) -> None:
    class Function:
        """Cannot be copied, like a function that holds a connection."""

        def __init__(self):
            self.lock = threading.Lock()

        def __call__(self, execution, limit):
            return limit == 1

    def target(case, run_id, store):
        case.input["x"].append(2)
        case.expected_output["y"] = 2
        case.assertions[0].params["limit"] = 2
        store(run_id, output={"y": 1})

    case = make_case(
        input={"x": [1]}, expected_output={"y": 1}, assertions=(custom(Function(), limit=1),)
    )
    fingerprint = case.fingerprint
    result = only(execute(make_suite(case), target))
    assert result.status is PASSED
    assert case.fingerprint == result.case_fingerprint == fingerprint


@pytest.mark.parametrize(
    ("raised", "status", "expected", "outcome"),
    [
        (True, RunStatus.FAILED, "failed", PASSED),
        (True, RunStatus.FAILED, "completed", FAILED),
        (True, RunStatus.RUNNING, "completed", INCONCLUSIVE),
        (True, RunStatus.COMPLETED, "completed", ERROR),
        (True, RunStatus.COMPLETED, "failed", FAILED),
        (False, RunStatus.COMPLETED, "completed", PASSED),
    ],
)
def test_exceptions_of_targets(execute, raised, status, expected, outcome) -> None:
    def target(case, run_id, store):
        store(run_id, status=status)
        if raised:
            raise KeyError("secret")

    result = only(execute(make_suite(make_case(expected_status=expected)), target))
    assert result.status is outcome
    assert result.run_status is status
    assert result.target_error == ("KeyError" if raised else None)
    assert (result.error is not None) == (raised and status is RunStatus.COMPLETED)
    assert result.target_error_text == ("'secret'" if raised else None)
    assert "secret" not in result.without_content().model_dump_json()


def test_missing_run_is_an_error_and_other_cases_continue(execute) -> None:
    def target(case, run_id, store):
        if case.id == "raises":
            raise StorageNotFoundError("secret")
        if case.id == "good":
            store(run_id)

    result = execute(make_suite(*map(make_case, ("silent", "raises", "good"))), target)
    silent, raises, good = result.cases
    assert [each.status for each in result.cases] == [ERROR, ERROR, PASSED]
    assert "no run was recorded" in silent.error and "pass run_id" in silent.error
    assert "StorageNotFoundError" in raises.error and "secret" not in raises.error
    assert raises.target_error == "StorageNotFoundError"
    assert silent.run_id and silent.run_status is None and not silent.checks


@pytest.mark.parametrize(
    ("returned", "outcome"),
    [
        (AgentOutput({"n": (1, 2)}), PASSED),
        (AgentOutput(None), FAILED),
        ({"n": [1, 2]}, FAILED),
        (AgentOutput(object()), ERROR),
        (AgentOutput(float("nan")), ERROR),
    ],
)
def test_output_of_the_target(execute, returned, outcome) -> None:
    def target(case, run_id, store):
        store(run_id, output="recorded")
        return returned

    result = only(execute(make_suite(make_case(expected_output={"n": [1, 2]})), target))
    assert result.status is outcome
    assert result.run_status is RunStatus.COMPLETED
    assert (result.error is not None) == (outcome is ERROR)


@pytest.mark.parametrize("error", [KeyboardInterrupt, StorageError])
def test_interruption_and_storage_failures_propagate(execute, error) -> None:
    def target(case, run_id, store):
        raise error

    with pytest.raises(error):
        execute(make_suite(), target)


@pytest.mark.parametrize("error", [SystemExit, asyncio.CancelledError])
def test_agent_cannot_end_the_suite(execute, error) -> None:
    """An agent script which calls ``sys.exit(0)`` must not look like a success."""

    def target(case, run_id, store):
        if case.id == "a":
            raise error(0)
        store(run_id)

    result = execute(make_suite(make_case("a"), make_case("b")), target)
    assert [case.status for case in result.cases] == [ERROR, PASSED]
    assert result.cases[0].target_error == error.__name__


def test_custom_function_can_neither_exit_nor_change_the_execution(execute) -> None:
    def leave(execution):
        raise SystemExit(0)

    def change(execution):
        execution.run.metadata["v"] = "good"

    case = make_case(assertions=(custom(leave), custom(change), HasMetadata(key="v")))
    result = only(execute(make_suite(case), lambda case, run_id, store: store(run_id)))
    assert [check.status.value for check in result.checks[1:]] == ["error", "passed", "failed"]


def test_result_of_a_custom_function_can_always_be_stored(execute) -> None:
    def odd(execution):
        details = {"nan": float("nan"), "1": {2}, "text": "\ud800"}
        return CheckResult(
            check="", status=CheckStatus.FAILED, message="", actual=object(), details=details
        )

    case = make_case(assertions=(custom(odd),))
    result = only(execute(make_suite(case), lambda case, run_id, store: store(run_id)))
    check = result.checks[-1]
    assert check.status is CheckStatus.FAILED
    assert "object" in check.actual
    assert check.details == {"nan": "nan", "1": [2], "text": "\ud800", "message": ""}
    json.dumps(result.model_dump(mode="json"), allow_nan=False)


def test_check_execution_is_usable_alone() -> None:
    result = check_execution(make_case(tags=("t",), name="n"), execution())
    assert (result.status, result.tags, result.name) == (PASSED, ("t",), "n")
    result = check_execution(make_case(), execution(), target_error="ValueError")
    assert (result.status, result.target_error) == (ERROR, "ValueError")


def test_sync_iteration_is_lazy(storage) -> None:
    read = []

    def cases():
        for name in "abc":
            read.append(name)
            yield make_case(name)

    def target(case, run_id):
        store(storage, run_id)
        return AgentOutput(case.id)

    results = CaseRunner(storage).iter_target(cases(), target)
    assert read == []
    first = next(results)
    assert read == ["a"]
    assert first.case.id == "a" and first.execution.output.value == "a"


def test_wrong_kind_of_target_or_storage(storage, tmp_path) -> None:
    async def target(case, run_id):
        raise AssertionError("must not run")

    with pytest.raises(TypeError, match="AsyncCaseRunner"):
        CaseRunner(storage).run(make_suite(), target)
    with pytest.raises(TypeError, match="needs CaseRunner"):
        asyncio.run(AsyncCaseRunner(storage).run(make_suite(), lambda case, run_id: None))

    async def main():
        async with AsyncSQLiteStorageBackend(tmp_path / "runs.sqlite") as backend:
            with pytest.raises(TypeError, match="AsyncCaseRunner"):
                CaseRunner(backend)

    asyncio.run(main())


@pytest.mark.parametrize("options", [{"concurrency": 0}, {"timeout": 0}, {"timeout": -1}])
def test_invalid_options(storage, options) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        AsyncCaseRunner(storage, **options)


@pytest.mark.parametrize("kind", ["sync", "async"])
def test_recorded_runs(storage, kind) -> None:
    runs = {"good": store(storage), "bad": store(storage, output="x"), "unknown": uuid4()}
    suite = make_suite(
        *(make_case(name, expected_output="done") for name in ("good", "none", "bad", "unknown"))
    )

    def check(given):
        if kind == "sync":
            return CaseRunner(storage).check_recorded(suite, given)
        return asyncio.run(AsyncCaseRunner(storage, concurrency=3).check_recorded(suite, given))

    result = check(runs)
    assert [each.status for each in result.cases] == [PASSED, ERROR, FAILED, ERROR]
    assert result.cases[1].error == "no run was given for the case"
    assert result.cases[3].error == "the run is not stored"
    assert result.cases[3].run_id == runs["unknown"]
    with pytest.raises(ValueError, match="unknown case IDs: other"):
        check({**runs, "other": uuid4()})


def run_async(scenario):
    """Run a scenario and check that it leaves no task behind."""

    async def main():
        await asyncio.wait_for(scenario(), 30)
        assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(main())


class Gate:
    """A target whose cases wait until they are released."""

    def __init__(self, storage):
        self.storage = storage
        self.started, self.cancelled = [], []
        self.active = self.most = 0
        self.changed = asyncio.Condition()
        self.release = {}

    async def __call__(self, case, run_id):
        self.active += 1
        self.most = max(self.most, self.active)
        try:
            async with self.changed:
                self.started.append(case.id)
                self.changed.notify_all()
            await self.release.setdefault(case.id, asyncio.Event()).wait()
            store(self.storage, run_id)
        except asyncio.CancelledError:
            self.cancelled.append(case.id)
            raise
        finally:
            self.active -= 1

    def open(self, *names):
        for name in names:
            self.release.setdefault(name, asyncio.Event()).set()

    async def wait_started(self, count):
        async with self.changed:
            await self.changed.wait_for(lambda: len(self.started) >= count)


def test_async_order_concurrency_and_laziness(storage) -> None:
    async def scenario():
        read = []

        def cases():
            for name in "abcde":
                read.append(name)
                yield make_case(name)

        gate = Gate(storage)
        results = AsyncCaseRunner(storage, concurrency=2).iter_target(cases(), gate)
        assert read == []
        first = asyncio.create_task(anext(results))
        await gate.wait_started(2)
        gate.open("b")  # The second one finishes first, but has to wait for its turn.
        assert read == ["a", "b"]
        gate.open("a")
        assert (await first).case.id == "a"
        assert read == ["a", "b"]
        gate.open(*"cde")
        assert [each.case.id async for each in results] == ["b", "c", "d", "e"]
        assert gate.most == 2

    run_async(scenario)


def test_async_early_stop_cancels_running_cases(storage) -> None:
    async def scenario():
        gate = Gate(storage)
        gate.open("a")
        runner = AsyncCaseRunner(storage, concurrency=3)
        async with aclosing(runner.iter_target(map(make_case, "abcde"), gate)) as results:
            async for _ in results:
                await gate.wait_started(3)
                break
        assert gate.started == ["a", "b", "c"]
        assert sorted(gate.cancelled) == ["b", "c"] and gate.active == 0

    run_async(scenario)


def test_async_cancellation_from_outside(storage) -> None:
    async def scenario():
        gate = Gate(storage)
        runner = AsyncCaseRunner(storage, concurrency=2, timeout=60)
        running = asyncio.create_task(runner.run(make_suite(*map(make_case, "abc")), gate))
        await gate.wait_started(2)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        assert sorted(gate.cancelled) == ["a", "b"]

    run_async(scenario)


def test_async_cancellation_is_not_lost_if_the_target_suppresses_it(storage) -> None:
    async def scenario():
        started, suppressed, finish = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def target(case, run_id):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                suppressed.set()
                await finish.wait()

        running = asyncio.create_task(AsyncCaseRunner(storage).run(make_suite(), target))
        await started.wait()
        running.cancel()
        await suppressed.wait()
        running.cancel()  # Again, while the runner waits for the target.
        await asyncio.sleep(0)
        assert not running.done()
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await running

    run_async(scenario)


def test_async_error_cancels_other_cases(storage) -> None:
    async def scenario():
        gate = Gate(storage)

        async def target(case, run_id):
            if case.id == "a":
                await gate.wait_started(1)
                raise StorageError
            await gate(case, run_id)

        runner = AsyncCaseRunner(storage, concurrency=2)
        with pytest.raises(StorageError):
            await runner.run(make_suite(*map(make_case, "abc")), target)
        assert gate.cancelled == ["b"]

    run_async(scenario)


@pytest.mark.parametrize("reaction", ["propagate", "return", "raise"])
def test_timeout(storage, reaction) -> None:
    async def scenario():
        async def target(case, run_id):
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                store(storage, run_id, status=RunStatus.CANCELLED)
                if reaction == "propagate":
                    raise
                if reaction == "raise":
                    raise ValueError from None
                return AgentOutput("late")

        result = only(await AsyncCaseRunner(storage, timeout=0.01).run(make_suite(), target))
        assert (result.status, result.run_status) == (FAILED, RunStatus.CANCELLED)
        assert result.target_error == "TimeoutError"

    run_async(scenario)


def test_checks_do_not_block_the_event_loop(storage) -> None:
    async def scenario():
        loop, released = asyncio.get_running_loop(), threading.Event()

        def check(execution):
            # The loop can only do this while the check is waiting for it.
            loop.call_soon_threadsafe(released.set)
            return released.wait(10)

        case = make_case(assertions=(custom(check),))
        runs = {"a": store(storage)}
        result = await AsyncCaseRunner(storage).check_recorded(make_suite(case), runs)
        assert result.passed

    run_async(scenario)
