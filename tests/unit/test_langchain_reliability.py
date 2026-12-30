"""Lifecycle, failure, concurrency, cancellation, and cleanup of LangChain observations."""

from __future__ import annotations

import asyncio
import gc
import logging
import sqlite3
import threading
import weakref
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing
from uuid import uuid4

import pytest

from agentguard.core.enums import EventType, RunStatus
from agentguard.integrations import AdapterError
from agentguard.integrations.langchain import LangChainAdapter, LangChainObservationError
from agentguard.storage import SQLiteStorageBackend
from agentguard.tracing import TraceRecorder, TracingService

pytest.importorskip("langchain_core")

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import (
    Runnable,
    RunnableGenerator,
    RunnableLambda,
    RunnableParallel,
)

# Only bounds a hang; no test depends on time passing.
TIMEOUT = 20

INCREMENT = RunnableLambda(lambda value: value + 1, name="increment")


@pytest.fixture
def database(tmp_path):
    return tmp_path / "traces.sqlite"


@pytest.fixture
def service(database):
    with SQLiteStorageBackend(database) as storage:
        yield TracingService(storage, TraceRecorder())


def observe(service, runnable, **config):
    adapter = LangChainAdapter(service)
    adapter.start(config=config)
    run_id = uuid4()
    return adapter.observe(runnable, run_id=run_id), run_id


def types(service, run_id):
    return [event.event_type for event in service.get_events(run_id)]


def incomplete(service, run_id):
    steps = service.get_run(run_id).metadata["observation"]["incomplete_steps"]
    return [(step["name"], step["step_kind"]) for step in steps]


def assert_contiguous(events):
    assert [event.sequence for event in events] == list(range(1, len(events) + 1))


def run_async(coroutine):
    async def bounded():
        async with asyncio.timeout(TIMEOUT):
            return await coroutine

    return asyncio.run(bounded())


# Lifecycle


@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
def test_process_control_exception_fails_the_run_and_propagates(service, error) -> None:
    def interrupt(_):
        raise error

    handle, run_id = observe(service, RunnableLambda(interrupt))
    with pytest.raises(error):
        handle.invoke(1)

    assert service.get_run(run_id).status is RunStatus.FAILED
    assert types(service, run_id)[-1] == EventType.RUN_FAILED
    assert not handle.active


def test_failure_after_first_chunk_keeps_delivered_chunks(service) -> None:
    def chunks(values):
        yield 1
        raise ValueError("mid-stream")

    handle, run_id = observe(service, RunnableGenerator(chunks))
    received = []
    with pytest.raises(ValueError, match="mid-stream"):
        for chunk in handle.stream(0):
            received.append(chunk)

    assert received == [1]
    assert service.get_run(run_id).status is RunStatus.FAILED
    assert types(service, run_id)[-1] == EventType.RUN_FAILED


@pytest.mark.parametrize("exhaust", [True, False])
def test_exception_while_closing_a_stream_ends_the_run(service, exhaust) -> None:
    class FailsToClose(Runnable):
        def invoke(self, input, config=None, **kwargs):
            return input

        def stream(self, input, config=None, **kwargs):
            try:
                yield input
            finally:
                raise RuntimeError("close failed")

    handle, run_id = observe(service, FailsToClose())
    stream = handle.stream(1)
    assert next(stream) == 1
    with pytest.raises(RuntimeError, match="close failed"):
        if exhaust:
            next(stream)
        else:
            stream.close()

    assert service.get_run(run_id).status is RunStatus.FAILED
    assert not handle.active


def test_runnable_without_requested_method_fails_the_run(service) -> None:
    class InvokeOnly:
        def invoke(self, input, config=None):
            return input

    handle, run_id = observe(service, InvokeOnly())
    with pytest.raises(AttributeError):
        list(handle.stream(1))
    assert service.get_run(run_id).status is RunStatus.FAILED


def test_rejected_reuse_does_not_disturb_the_active_run(service) -> None:
    def work(value):
        with pytest.raises(AdapterError, match="reused"):
            handle.invoke(value)
        return value

    handle, run_id = observe(service, RunnableLambda(work))
    assert handle.invoke(1) == 1
    assert service.get_run(run_id).status is RunStatus.COMPLETED
    assert_contiguous(service.get_events(run_id))


# Failures


def test_lost_event_leaves_a_sequence_gap_and_later_events_are_kept(service, database) -> None:
    """A real, transient SQLite failure in the middle of a run."""

    def execute(statement):
        with sqlite3.connect(database) as connection:
            connection.execute(statement)
        connection.close()

    def break_storage(value):
        execute("ALTER TABLE events RENAME TO hidden")
        return value

    def repair_storage(value):
        execute("ALTER TABLE hidden RENAME TO events")
        return value

    chain = RunnableLambda(break_storage) | RunnableLambda(repair_storage)
    handle, run_id = observe(service, chain)
    with pytest.raises(LangChainObservationError) as error:
        handle.invoke(7)

    assert error.value.result == 7
    assert len(handle.failures) == 2  # The end of the first and start of the second step.
    run = service.get_run(run_id)
    assert run.status is RunStatus.COMPLETED
    assert run.metadata["observation"]["failure_count"] == 2
    assert [event.sequence for event in service.get_events(run_id)] == [1, 2, 3, 6, 7, 8]


def test_storage_lost_until_the_end_does_not_change_the_result(service, database) -> None:
    def drop(value):
        with sqlite3.connect(database) as connection:
            connection.execute("DROP TABLE events")
            connection.execute("DROP TABLE runs")
        connection.close()
        return value

    handle, _ = observe(service, RunnableLambda(drop), on_observation_error="warn")
    assert handle.invoke(1) == 1
    assert len(handle.failures) == 3  # The step end, the run status, and the terminal event.
    assert not handle.active


def test_failure_to_persist_the_failed_status_keeps_the_original_error(
    service, monkeypatch
) -> None:
    def failing(run):
        raise OSError("disk full")

    monkeypatch.setattr(service, "fail_run", failing)
    handle, _ = observe(service, RunnableLambda(lambda value: 1 / value))
    with pytest.raises(ZeroDivisionError) as error:
        handle.invoke(0)
    assert "1 observation failure" in error.value.__notes__[0]
    assert not handle.active


def test_terminal_event_failure_is_surfaced_after_a_stream(service, monkeypatch) -> None:
    record = service.record_event

    def failing(event):
        if event.event_type == EventType.RUN_COMPLETED:
            raise OSError("disk full")
        return record(event)

    monkeypatch.setattr(service, "record_event", failing)
    handle, run_id = observe(service, INCREMENT)
    received = []
    with pytest.raises(LangChainObservationError):
        for chunk in handle.stream(1):
            received.append(chunk)
    assert received == [2]
    assert service.get_run(run_id).status is RunStatus.COMPLETED


def test_observation_failures_do_not_trigger_retries_or_fallbacks(service, monkeypatch) -> None:
    record = service.record_event
    calls = []

    def failing(event):
        if event.event_type == EventType.RUN_STARTED:
            return record(event)
        raise OSError("disk full")

    monkeypatch.setattr(service, "record_event", failing)
    runnable = (
        RunnableLambda(lambda value: calls.append(value) or "primary")
        .with_retry(stop_after_attempt=3, wait_exponential_jitter=False)
        .with_fallbacks([RunnableLambda(lambda value: "fallback")])
    )
    handle, _ = observe(service, runnable, on_observation_error="warn")
    assert handle.invoke(1) == "primary"
    assert calls == [1]


def test_failing_user_handler_does_not_affect_recording(service) -> None:
    class Broken(BaseCallbackHandler):
        def on_chain_start(self, *args, **kwargs):
            raise RuntimeError("user handler")

    handle, run_id = observe(service, INCREMENT)
    assert handle.invoke(1, {"callbacks": [Broken()]}) == 2
    assert len(types(service, run_id)) == 4
    assert handle.failures == ()


def test_unserializable_input_and_metadata_are_persisted_as_markers(service) -> None:
    lock = threading.Lock()
    handle, run_id = observe(service, RunnableLambda(lambda value: value["text"]))
    handle.invoke(
        {"lock": lock, "text": "\ud800" + "x" * 1_000_000},
        {"metadata": {"object": object(), "nan": float("nan")}, "tags": ["\ud800"]},
    )

    started, completed = service.get_events(run_id)[1:3]
    assert started.payload["input"]["lock"] == {"__unserializable__": True, "type": "lock"}
    assert started.payload["metadata"]["object"]["type"] == "object"
    assert started.payload["tags"] == ["\\ud800"]
    assert len(completed.payload["output"]) > 1_000_000
    assert handle.failures == ()


# Concurrency


def test_parallel_branches_running_at_once_keep_contiguous_sequences(service) -> None:
    width = 8
    barrier = threading.Barrier(width, timeout=TIMEOUT)

    def branch(value):
        barrier.wait()
        return INCREMENT.invoke(value)

    parallel = RunnableParallel({str(index): RunnableLambda(branch) for index in range(width)})
    handle, run_id = observe(service, parallel)
    assert handle.invoke(1, {"max_concurrency": width}) == {str(i): 2 for i in range(width)}

    events = service.get_events(run_id)
    assert_contiguous(events)
    assert len(events) == 2 + 2 * (1 + 2 * width)
    positions = {}
    for event in events[1:-1]:
        positions.setdefault(event.step_id, []).append(event)
    for start, end in positions.values():
        assert start.event_type == EventType.STEP_STARTED
        assert end.event_type == EventType.STEP_COMPLETED
        parent = start.payload["parent_step_id"]
        if parent is not None:
            parent_start = next(e for e in events if str(e.step_id) == parent)
            assert parent_start.sequence < start.sequence


@pytest.mark.parametrize("shared", [True, False], ids=["one-service", "service-per-thread"])
def test_simultaneous_observations_in_one_database_are_isolated(database, shared) -> None:
    count = 6
    barrier = threading.Barrier(count, timeout=TIMEOUT)
    storages = [SQLiteStorageBackend(database) for _ in range(1 if shared else count)]
    services = [TracingService(storage, TraceRecorder()) for storage in storages]

    def work(value):
        barrier.wait()
        return value

    def execute(index):
        handle, run_id = observe(services[index % len(services)], RunnableLambda(work) | INCREMENT)
        assert handle.invoke(index) == index + 1
        return run_id

    try:
        with ThreadPoolExecutor(count) as pool:
            run_ids = list(pool.map(execute, range(count)))
        for index, run_id in enumerate(run_ids):
            events = services[0].get_events(run_id)
            assert_contiguous(events)
            assert len(events) == 8
            assert events[1].payload["input"] == index
            assert services[0].get_run(run_id).status is RunStatus.COMPLETED
    finally:
        for storage in storages:
            storage.close()


def test_concurrent_async_observations_do_not_mix(service) -> None:
    async def scenario():
        count = 5
        entered = 0
        all_entered = asyncio.Event()

        async def work(value):
            nonlocal entered
            entered += 1
            if entered == count:
                all_entered.set()
            await all_entered.wait()
            return value

        handles = [observe(service, RunnableLambda(work)) for _ in range(count)]
        results = await asyncio.gather(
            *(handle.ainvoke(index) for index, (handle, _) in enumerate(handles))
        )
        assert results == list(range(count))
        return [run_id for _, run_id in handles]

    for index, run_id in enumerate(run_async(scenario())):
        events = service.get_events(run_id)
        assert len(events) == 4
        assert_contiguous(events)
        assert events[1].payload["input"] == events[2].payload["output"] == index


def test_only_one_of_several_simultaneous_calls_uses_the_handle(service) -> None:
    count = 6
    barrier = threading.Barrier(count, timeout=TIMEOUT)
    handle, run_id = observe(service, INCREMENT)

    def call(_):
        barrier.wait()
        try:
            return handle.invoke(1)
        except AdapterError:
            return None

    with ThreadPoolExecutor(count) as pool:
        results = list(pool.map(call, range(count)))
    assert sorted(results, key=str) == [2] + [None] * (count - 1)
    assert len(types(service, run_id)) == 4


def test_close_from_another_thread_while_the_runnable_works(service) -> None:
    entered, release = threading.Event(), threading.Event()

    def work(value):
        entered.set()
        assert release.wait(TIMEOUT)
        return INCREMENT.invoke(value)

    handle, run_id = observe(service, RunnableLambda(work, name="work"))
    with ThreadPoolExecutor(1) as pool:
        result = pool.submit(handle.invoke, 1)
        assert entered.wait(TIMEOUT)
        try:
            handle.close()
            assert not handle.active
            assert service.get_run(run_id).status is RunStatus.CANCELLED
        finally:
            release.set()
        assert result.result(TIMEOUT) == 2

    assert handle.late_event_count == 3
    assert incomplete(service, run_id) == [("work", "chain")]
    assert types(service, run_id) == [EventType.RUN_STARTED, EventType.STEP_STARTED]


def test_simultaneous_close_and_finish_end_the_run_once(service, monkeypatch) -> None:
    ends = []
    for name in ("complete_run", "cancel_run"):
        original = getattr(service, name)
        monkeypatch.setattr(
            service, name, lambda run, original=original: ends.append(run.id) or original(run)
        )
    with ThreadPoolExecutor(1) as pool:
        for _ in range(20):
            barrier = threading.Barrier(2, timeout=TIMEOUT)
            handle, run_id = observe(service, RunnableLambda(lambda _: barrier.wait() >= 0))
            result = pool.submit(handle.invoke, 1)
            barrier.wait()
            handle.close()
            assert result.result(TIMEOUT) is True
            assert ends.count(run_id) == 1
            events = types(service, run_id)
            completed = service.get_run(run_id).status is RunStatus.COMPLETED
            assert (events[-1] == EventType.RUN_COMPLETED) is completed


def test_callback_waiting_for_the_end_of_the_run_is_late(service, monkeypatch) -> None:
    """A callback from another thread must neither deadlock with nor follow the end."""
    finishing, release, started = threading.Event(), threading.Event(), threading.Event()
    configs = []
    complete = service.complete_run

    def slow_complete(run):
        finishing.set()
        assert release.wait(TIMEOUT)
        return complete(run)

    def late_call():
        started.set()
        return INCREMENT.invoke(1, configs[0])

    monkeypatch.setattr(service, "complete_run", slow_complete)
    runnable = RunnableLambda(lambda value, config: configs.append(config) or value)
    handle, run_id = observe(service, runnable)
    with ThreadPoolExecutor(2) as pool:
        result = pool.submit(handle.invoke, 1)
        assert finishing.wait(TIMEOUT)
        late = pool.submit(late_call)
        assert started.wait(TIMEOUT)
        release.set()
        assert result.result(TIMEOUT) == 1
        assert late.result(TIMEOUT) == 2

    assert handle.late_event_count == 2
    assert types(service, run_id)[-1] == EventType.RUN_COMPLETED


# Cancellation


class BlockingRetriever(BaseRetriever):
    entered: asyncio.Event

    def _get_relevant_documents(self, query, *, run_manager):
        raise NotImplementedError

    async def _aget_relevant_documents(self, query, *, run_manager):
        self.entered.set()
        await asyncio.Event().wait()


def test_cancelled_retriever_is_reported_as_incomplete(service) -> None:
    async def scenario():
        retriever = BlockingRetriever(entered=asyncio.Event())
        handle, run_id = observe(service, RunnableLambda(lambda query: query) | retriever)
        task = asyncio.create_task(handle.ainvoke("query"))
        await retriever.entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not handle.active
        return run_id

    run_id = run_async(scenario())
    assert service.get_run(run_id).status is RunStatus.CANCELLED
    assert incomplete(service, run_id) == [("BlockingRetriever", "retriever")]
    assert not {EventType.RUN_COMPLETED, EventType.RUN_FAILED} & set(types(service, run_id))


def test_timeout_around_the_observation_cancels_the_run(service) -> None:
    async def scenario():
        deadline = asyncio.timeout(None)

        async def work(_):
            deadline.reschedule(0)  # Expires while this step waits.
            await asyncio.Event().wait()

        handle, run_id = observe(service, RunnableLambda(work))
        with pytest.raises(TimeoutError):
            async with deadline:
                await handle.ainvoke(1)
        return run_id

    assert service.get_run(run_async(scenario())).status is RunStatus.CANCELLED


def test_timeout_raised_inside_the_runnable_fails_the_run(service) -> None:
    async def work(_):
        async with asyncio.timeout(0):
            await asyncio.Event().wait()

    handle, run_id = observe(service, RunnableLambda(work))
    with pytest.raises(TimeoutError):
        run_async(handle.ainvoke(1))
    assert service.get_run(run_id).status is RunStatus.FAILED


async def _async_chunks(values):
    async for _ in values:
        for index in range(3):
            yield index


def test_cancelled_async_stream(service) -> None:
    async def scenario():
        received = asyncio.Event()

        async def endless(values):
            yield 1
            await asyncio.Event().wait()

        async def consume():
            async for _ in handle.astream(0):
                received.set()

        handle, run_id = observe(service, RunnableGenerator(endless))
        task = asyncio.create_task(consume())
        await received.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return run_id

    assert service.get_run(run_async(scenario())).status is RunStatus.CANCELLED


def test_explicitly_closed_async_stream(service) -> None:
    async def scenario():
        handle, run_id = observe(service, INCREMENT | RunnableGenerator(_async_chunks))
        async with aclosing(handle.astream(0)) as stream:
            assert await anext(stream) == 0
        assert not handle.active
        return run_id

    run_id = run_async(scenario())
    assert service.get_run(run_id).status is RunStatus.CANCELLED
    assert EventType.RUN_COMPLETED not in types(service, run_id)


def test_abandoned_async_stream_is_cancelled_at_the_latest_with_its_loop(service) -> None:
    async def scenario():
        handle, run_id = observe(service, INCREMENT | RunnableGenerator(_async_chunks))
        async for _ in handle.astream(0):
            break
        return handle, run_id

    handle, run_id = run_async(scenario())  # asyncio.run() closes abandoned generators.
    assert not handle.active
    assert service.get_run(run_id).status is RunStatus.CANCELLED


def test_abandoned_stream_is_cancelled_when_collected(service) -> None:
    def chunks(values):
        yield from range(3)

    handle, run_id = observe(service, RunnableGenerator(chunks))
    stream = handle.stream(0)
    next(stream)
    del stream
    gc.collect()
    assert not handle.active
    assert service.get_run(run_id).status is RunStatus.CANCELLED


def test_thread_outliving_a_cancelled_call_reports_late_events(service) -> None:
    release = threading.Event()

    async def scenario():
        loop = asyncio.get_running_loop()
        entered, done = asyncio.Event(), asyncio.Event()

        def blocking(value, config):
            loop.call_soon_threadsafe(entered.set)
            try:
                assert release.wait(TIMEOUT)
                return INCREMENT.invoke(value, config)
            finally:
                loop.call_soon_threadsafe(done.set)

        handle, run_id = observe(service, RunnableLambda(blocking))
        task = asyncio.create_task(handle.ainvoke(1))
        try:
            await entered.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            before = types(service, run_id)
        finally:
            release.set()
        await done.wait()
        assert handle.late_event_count == 2
        assert types(service, run_id) == before
        return run_id

    assert service.get_run(run_async(scenario())).status is RunStatus.CANCELLED


# Cleanup


def test_finished_observation_does_not_keep_inputs_or_outputs(service) -> None:
    class Value:
        pass

    value, result = Value(), Value()
    references = [weakref.ref(value), weakref.ref(result)]
    results = [result]
    handle, _ = observe(service, RunnableLambda(lambda _: results.pop()))
    del result
    returned = handle.invoke(value)
    del value, returned
    gc.collect()
    assert [reference() for reference in references] == [None, None]
    assert not handle.active


def test_dropped_observation_is_collected(service) -> None:
    handle, _ = observe(service, INCREMENT)
    handle.invoke(1)
    reference = weakref.ref(handle)
    del handle
    gc.collect()
    assert reference() is None


def test_logs_do_not_contain_captured_content(service, monkeypatch, caplog) -> None:
    record = service.record_event

    def failing(event):
        if event.event_type == EventType.STEP_STARTED:
            raise OSError(f"cannot store {event.payload}")
        return record(event)

    monkeypatch.setattr(service, "record_event", failing)
    handle, _ = observe(service, RunnableLambda(str), on_observation_error="warn")
    with caplog.at_level(logging.DEBUG, logger="agentguard"):
        handle.invoke("secret-token")
    assert "OSError" in caplog.text
    assert "secret-token" not in caplog.text


def test_converting_user_data_does_not_hold_the_observation_lock(service) -> None:
    """A lock used by both user data and user code must not cause a deadlock."""
    user_lock = threading.Lock()
    converting = threading.Event()
    holding = threading.Event()

    class GuardedState(Mapping):
        def __getitem__(self, key):
            return 1

        def __iter__(self):
            return iter(["key"])

        def __len__(self):
            return 1

        def items(self):
            converting.set()
            with user_lock:
                return [("key", 1)]

    inner = RunnableLambda(lambda value: value, name="inner")

    def hold_lock_and_call(value, config):
        with user_lock:
            holding.set()
            assert converting.wait(5)
            return inner.invoke(value, config)

    def pass_state(value, config):
        assert holding.wait(5)
        return inner.invoke(GuardedState(), config)

    handle, run_id = observe(
        service,
        RunnableParallel(
            first=RunnableLambda(hold_lock_and_call), second=RunnableLambda(pass_state)
        ),
    )
    thread = threading.Thread(target=handle.invoke, args=(1,), daemon=True)
    thread.start()
    thread.join(10)

    assert not thread.is_alive()
    assert service.get_run(run_id).status is RunStatus.COMPLETED
    assert handle.failures == ()
    assert_contiguous(service.get_events(run_id))


def test_stored_run_id_is_rejected_without_changing_the_run(database) -> None:
    calls = []
    run_id = uuid4()
    for attempt in range(2):
        with SQLiteStorageBackend(database) as storage:
            service = TracingService(storage, TraceRecorder())
            handle = LangChainAdapter(service).observe(RunnableLambda(calls.append), run_id=run_id)
            if attempt == 0:
                handle.invoke(1)
                expected = service.get_run(run_id), service.get_events(run_id)
                continue
            with pytest.raises(AdapterError, match="already stored"):
                handle.invoke(1)
            assert (service.get_run(run_id), service.get_events(run_id)) == expected
    assert calls == [1]


def test_status_and_terminal_event_are_written_independently(service, monkeypatch) -> None:
    def failing(run):
        raise OSError("disk full")

    monkeypatch.setattr(service, "complete_run", failing)
    handle, run_id = observe(service, INCREMENT)
    with pytest.raises(LangChainObservationError):
        handle.invoke(1)

    assert len(handle.failures) == 1
    assert types(service, run_id)[-1] == EventType.RUN_COMPLETED
