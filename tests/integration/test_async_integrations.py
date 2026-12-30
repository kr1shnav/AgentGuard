"""All framework adapters writing through an ``AsyncTracingService``."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from concurrent.futures import Future
from contextlib import aclosing
from uuid import uuid4

import pytest

from agentguard.core.enums import RunStatus
from agentguard.integrations import AdapterError, ObservationError
from agentguard.integrations.langchain import LangChainAdapter
from agentguard.integrations.langgraph import LangGraphAdapter
from agentguard.integrations.openai_agents import OpenAIAgentsAdapter
from agentguard.storage import (
    AsyncSQLiteStorageBackend,
    RetryPolicy,
    SQLiteStorageBackend,
    StorageError,
    TransientStorageError,
)
from agentguard.tracing import AsyncTracingService, TraceRecorder, TracingService

pytest.importorskip("langgraph")
pytest.importorskip("agents")

from agents import Agent, RunHooks, get_trace_processors, set_trace_processors
from agents.testing import ScriptedModel, assistant_message
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

CALLBACKS = ("langchain", "openai-agents")  # These observe inside callbacks.
FRAMEWORKS = ("langgraph", *CALLBACKS)
WAIT = 20


@pytest.fixture(autouse=True)
def no_sdk_export():
    before = get_trace_processors()
    set_trace_processors([])
    yield
    left = get_trace_processors()
    set_trace_processors(list(before))
    assert left == ()


class State(TypedDict):
    x: int


class Execution:
    """One observed execution whose only step calls ``step``, a coroutine function."""

    def __init__(self, framework, service, step=None, **config) -> None:
        async def nothing() -> None: ...

        step = step or nothing
        self.framework = framework
        self.run_id = uuid4()
        if framework == "openai-agents":

            class Hooks(RunHooks):
                async def on_llm_start(self, *_):
                    await step()

            self.options = {"hooks": Hooks()}
            adapter = OpenAIAgentsAdapter(service)
            model = ScriptedModel([[assistant_message("done")]], emit_traces=True)
            target = Agent(name="Helper", model=model)
        else:

            async def node(state):
                await step()
                return {"x": 1}

            def sync_node(state):
                asyncio.run(step())
                return {"x": 1}

            runnable = RunnableLambda(sync_node, afunc=node)
            if framework == "langchain":
                adapter, target = LangChainAdapter(service), runnable
            else:
                builder = StateGraph(State)
                builder.add_node("node", runnable)
                builder.add_edge(START, "node")
                builder.add_edge("node", END)
                adapter, target = LangGraphAdapter(service), builder.compile()
        adapter.start(config=config)
        self.handle = adapter.observe(target, run_id=self.run_id)

    async def arun(self):
        if self.framework == "langgraph":
            return await self.handle.aconsume({"x": 0})
        if self.framework == "langchain":
            return await self.handle.ainvoke({"x": 0})
        return (await self.handle.run("go", **self.options)).final_output

    def run(self):
        if self.framework == "langgraph":
            return self.handle.consume({"x": 0})
        if self.framework == "langchain":
            return self.handle.invoke({"x": 0})
        return self.handle.run_sync("go", **self.options).final_output


class FaultyStorage(AsyncSQLiteStorageBackend):
    """Fails to store events of some types, or runs with some status."""

    def __init__(self, *args, fail=(), **options) -> None:
        super().__init__(*args, **options)
        self.fail = set(fail)

    def _maybe_fail(self, kind, submit, record):
        if kind not in self.fail:
            return submit(record)
        future: Future[None] = Future()
        threading.Timer(0.01, future.set_exception, [StorageError("secret")]).start()
        return future

    def submit_run(self, run):
        return self._maybe_fail(run.status, super().submit_run, run)

    def submit_event(self, event):
        return self._maybe_fail(event.event_type, super().submit_event, event)


@pytest.fixture
def path(tmp_path):
    return tmp_path / "runs.sqlite"


@pytest.fixture
def execute(path):
    """Run ``scenario(service)`` in an event loop with an open backend."""

    def run(scenario, storage=AsyncSQLiteStorageBackend, **options):
        async def main():
            async with storage(path, **options) as backend:
                service = AsyncTracingService(backend, TraceRecorder())
                result = await asyncio.wait_for(scenario(service), WAIT)
                # Nothing is left unfinished or unreported.
                assert service._writes == {}
                return result

        return asyncio.run(main())

    return run


def stored(path, execution):
    with SQLiteStorageBackend(path) as storage:
        run = storage.get_run(execution.run_id)
        events = storage.get_events(execution.run_id)
    assert [event.sequence for event in events] == list(range(1, len(events) + 1))
    return run, [event.event_type for event in events]


@pytest.fixture
def locked(path):
    """Lock the database until the returned function is called."""
    others = []

    def lock():
        other = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        others.append(other)
        other.execute("BEGIN EXCLUSIVE")
        return lambda: other.execute("ROLLBACK")

    yield lock
    for other in others:
        other.close()


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_result_is_returned_after_the_run_was_stored(execute, path, framework) -> None:
    async def scenario(service):
        execution = Execution(framework, service)
        assert await execution.arun() is not None
        # Read by another connection, before anything is flushed.
        run, events = stored(path, execution)
        assert run.status is RunStatus.COMPLETED
        assert (events[0], events[-1]) == ("run_started", "run_completed")
        assert len(events) >= 3

    execute(scenario)


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_synchronous_methods_accept_the_service(path, framework) -> None:
    storage = AsyncSQLiteStorageBackend(path)
    execution = Execution(framework, AsyncTracingService(storage, TraceRecorder()))
    execution.run()
    assert stored(path, execution)[0].status is RunStatus.COMPLETED
    asyncio.run(storage.close())


@pytest.mark.parametrize("framework", CALLBACKS)
def test_synchronous_and_asynchronous_traces_are_equal(execute, path, framework) -> None:
    async def scenario(service):
        execution = Execution(framework, service)
        await execution.arun()
        return stored(path, execution)

    run, events = execute(scenario)
    with SQLiteStorageBackend(path) as storage:
        execution = Execution(framework, TracingService(storage, TraceRecorder()))
        asyncio.run(execution.arun())
        other = storage.get_run(execution.run_id)
    assert stored(path, execution)[1] == events
    assert other.metadata["observation"] == run.metadata["observation"]


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_event_loop_is_not_blocked_by_a_locked_database(execute, locked, path, framework) -> None:
    async def scenario(service):
        release = asyncio.Event()

        async def step():
            unlocks.append(locked())
            release.set()

        unlocks = []
        execution = Execution(framework, service, step)
        task = asyncio.create_task(execution.arun())
        await release.wait()
        longest, before = 0.0, time.perf_counter()
        for _ in range(30):
            await asyncio.sleep(0.01)
            now = time.perf_counter()
            longest, before = max(longest, now - before), now
        assert not task.done()
        unlocks[0]()
        await task
        assert longest < 0.25
        assert stored(path, execution)[0].status is RunStatus.COMPLETED

    # The database is locked for longer than one attempt waits.
    execute(scenario, busy_timeout=0.3)


@pytest.mark.parametrize("framework", CALLBACKS)
@pytest.mark.parametrize("kind", ["step", "run_completed", RunStatus.COMPLETED])
def test_lost_writes_are_raised_with_the_result(execute, path, framework, kind) -> None:
    async def scenario(service):
        failing = kind
        if kind == "step":
            await Execution(framework, service).arun()
            (events,) = service._recorder._events.values()
            failing = events[1].event_type
        execution = Execution(framework, service)
        service._storage.fail = {failing}
        with pytest.raises(ObservationError) as caught:
            await execution.arun()
        assert caught.value.result is not None
        assert all(type(each) is StorageError for each in execution.handle.failures)
        return execution

    execution = execute(scenario, storage=FaultyStorage)
    count = len(execution.handle.failures)
    assert count >= 1
    with SQLiteStorageBackend(path) as storage:
        run = storage.get_run(execution.run_id)
        events = [event.event_type for event in storage.get_events(execution.run_id)]
    assert (run.status is RunStatus.COMPLETED) is (kind is not RunStatus.COMPLETED)
    assert ("run_completed" in events) is (kind != "run_completed")
    if kind == "step":
        # Failures of events are known before the final state is written.
        assert run.metadata["observation"]["failure_count"] == count


@pytest.mark.parametrize("framework", CALLBACKS)
def test_failures_of_one_run_do_not_reach_another(execute, framework) -> None:
    async def scenario(service):
        good, bad = Execution(framework, service), Execution(framework, service)
        submit = service._storage.submit_event

        def selective(event):
            kind = "bad" if event.run_id == bad.run_id and event.sequence > 1 else "good"
            return service._storage._maybe_fail(kind, submit, event)

        service._storage.fail = {"bad"}
        service._storage.submit_event = selective
        results = await asyncio.gather(good.arun(), bad.arun(), return_exceptions=True)
        assert not isinstance(results[0], Exception)
        assert isinstance(results[1], Exception)
        assert good.handle.failures == ()

    execute(scenario, storage=FaultyStorage)


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize("kind", [RunStatus.RUNNING, "run_started"])
def test_nothing_is_executed_if_the_start_is_not_stored(execute, path, framework, kind) -> None:
    executed = []

    async def step():
        executed.append(1)

    async def scenario(service):
        execution = Execution(framework, service, step)
        with pytest.raises(StorageError):
            await execution.arun()
        return execution

    execution = execute(scenario, storage=FaultyStorage, fail=[kind])
    assert not executed
    if kind == "run_started":
        with SQLiteStorageBackend(path) as storage:
            assert storage.get_run(execution.run_id).status is RunStatus.FAILED


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_execution_error_wins(execute, path, framework) -> None:
    async def step():
        raise ZeroDivisionError

    async def scenario(service):
        execution = Execution(framework, service, step)
        with pytest.raises(ZeroDivisionError):
            await execution.arun()
        return execution

    run, events = stored(path, execute(scenario))
    assert run.status is RunStatus.FAILED
    assert events[-1] == "run_failed"


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_cancelled_execution_is_stored_as_cancelled(execute, path, framework) -> None:
    async def scenario(service):
        entered = asyncio.Event()

        async def step():
            entered.set()
            await asyncio.sleep(WAIT)

        execution = Execution(framework, service, step)
        task = asyncio.create_task(execution.arun())
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return execution

    assert stored(path, execute(scenario))[0].status is RunStatus.CANCELLED


@pytest.mark.parametrize("framework", CALLBACKS)
def test_cancellation_while_the_end_is_written(execute, locked, path, framework) -> None:
    async def scenario(service):
        execution = Execution(framework, service)
        finishing = asyncio.Event()
        finish = execution.handle._finish

        def noticed(*args, **payload):
            unlocks.append(locked())
            finishing.set()
            return finish(*args, **payload)

        unlocks = []
        execution.handle._finish = noticed
        task = asyncio.create_task(execution.arun())
        await finishing.wait()
        await asyncio.sleep(0.02)
        assert not task.done()
        threading.Timer(0.1, unlocks[0]).start()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return execution

    run, events = stored(path, execute(scenario))
    assert run.status is RunStatus.COMPLETED
    assert events[-1] == "run_completed"


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_cancellation_while_the_start_is_written(execute, locked, path, framework) -> None:
    executed = []

    async def step():
        executed.append(1)

    async def scenario(service):
        execution = Execution(framework, service, step)
        unlock = locked()
        task = asyncio.create_task(execution.arun())
        await asyncio.sleep(0.05)
        threading.Timer(0.1, unlock).start()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return execution

    run, _ = stored(path, execute(scenario))
    assert run.status is RunStatus.CANCELLED
    assert not executed


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize("method", ["close", "aclose"])
def test_active_observation_can_be_closed(execute, path, framework, method) -> None:
    async def scenario(service):
        async def step():
            result = getattr(execution.handle, method)()
            if result is not None:
                await result

        execution = Execution(framework, service, step)
        await execution.arun()
        return execution

    assert stored(path, execute(scenario))[0].status is RunStatus.CANCELLED


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_transient_failures_are_repeated(execute, locked, path, framework) -> None:
    async def scenario(service):
        async def step():
            threading.Timer(0.2, locked()).start()

        execution = Execution(framework, service, step)
        await execution.arun()
        assert service._storage.stats.retries > 0
        return execution

    retry = RetryPolicy(max_attempts=20, initial_delay=0.05, multiplier=1)
    options = {"retry": retry, "busy_timeout": 0}
    assert stored(path, execute(scenario, **options))[0].status is RunStatus.COMPLETED


@pytest.mark.parametrize("framework", CALLBACKS)
def test_run_can_be_recovered_after_the_database_was_locked(
    execute, locked, path, framework
) -> None:
    async def scenario(service):
        async def step():
            unlocks.append(locked())

        unlocks = []
        execution = Execution(framework, service, step, on_observation_error="warn")
        await execution.arun()
        unlocks[0]()
        assert execution.handle.failures
        assert all(isinstance(e, TransientStorageError) for e in execution.handle.failures)
        await service.recover_run(execution.handle.recorded_run)
        return execution

    options = {"retry": RetryPolicy(max_attempts=1), "busy_timeout": 0}
    run, events = stored(path, execute(scenario, **options))
    assert run.status is RunStatus.COMPLETED
    assert events[-1] == "run_completed"


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_many_concurrent_runs_stay_separate(execute, path, framework) -> None:
    async def scenario(service):
        executions = [Execution(framework, service) for _ in range(25)]
        await asyncio.gather(*(execution.arun() for execution in executions))
        return executions

    traces = [stored(path, execution) for execution in execute(scenario, capacity=10)]
    assert {run.status for run, _ in traces} == {RunStatus.COMPLETED}
    assert len({tuple(events) for _, events in traces}) == 1


def test_streams_are_stored_when_they_end(execute, path) -> None:
    async def scenario(service):
        chain = Execution("langchain", service)
        assert [chunk async for chunk in chain.handle.astream({"x": 0})]
        left = Execution("langchain", service)
        async with aclosing(left.handle.astream({"x": 0})) as stream:
            async for _ in stream:
                break
        agent = Execution("openai-agents", service)
        stream = agent.handle.run_streamed("go")
        assert [event async for event in stream.stream_events()]
        abandoned = Execution("openai-agents", service)
        stream = abandoned.handle.run_streamed("go")
        async with aclosing(stream.stream_events()) as events:
            async for _ in events:
                break
        while abandoned.handle.active:
            await asyncio.sleep(0.01)
        return [stored(path, each)[0].status for each in (chain, left, agent, abandoned)]

    done = RunStatus.COMPLETED
    assert execute(scenario) == [done, RunStatus.CANCELLED, done, done]


@pytest.mark.parametrize("adapter", [LangGraphAdapter, LangChainAdapter, OpenAIAgentsAdapter])
def test_storage_without_submission_is_refused(adapter) -> None:
    class Remote:
        async def save_event(self, event): ...

    with pytest.raises(AdapterError, match="WriteBehindStorage"):
        adapter(AsyncTracingService(Remote(), TraceRecorder()))


@pytest.mark.parametrize("framework", CALLBACKS)
def test_stored_run_id_is_refused(execute, path, framework) -> None:
    async def scenario(service):
        execution = Execution(framework, service)
        await execution.arun()
        again = Execution(framework, service)
        again.handle._run_id = again.handle._writer._run_id = execution.run_id
        with pytest.raises(AdapterError, match="already stored"):
            await again.arun()
        return execution

    assert stored(path, execute(scenario))[0].status is RunStatus.COMPLETED


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_closing_waits_for_a_run_that_is_ending(execute, locked, path, framework) -> None:
    async def scenario(service):
        execution = Execution(framework, service)
        writer = execution.handle._writer
        complete = writer.complete_run
        ending = asyncio.Event()

        def noticed(run):
            unlocks.append(locked())
            ending.set()
            return complete(run)

        unlocks = []
        writer.complete_run = noticed
        task = asyncio.create_task(execution.arun())
        await ending.wait()
        threading.Timer(0.1, unlocks[0]).start()
        await execution.handle.aclose()
        run, events = stored(path, execution)
        assert run.status is RunStatus.COMPLETED
        assert events[-1] == "run_completed"
        await task

    execute(scenario)
