import asyncio
import gc
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timezone

import pytest

from agentguard.core import AgentRun, RunStatus, TraceEvent
from agentguard.core.lifecycle import start_run
from agentguard.storage import (
    AsyncSQLiteStorageBackend,
    RetryPolicy,
    SQLiteStorageBackend,
    StorageError,
    StorageNotFoundError,
    StorageQueueFullError,
    TransientStorageError,
)
from agentguard.tracing import (
    AsyncTracingService,
    EventDispatcher,
    TraceRecorder,
    TracingService,
)

QUICK = {"retry": RetryPolicy(max_attempts=1), "busy_timeout": 0}


def new_run(name: str = "a") -> AgentRun:
    return start_run(AgentRun(agent_name=name))


def new_event(run: AgentRun, **payload) -> TraceEvent:
    return TraceEvent(
        run_id=run.id,
        sequence=0,
        event_type="custom",
        timestamp=datetime.now(timezone.utc),
        payload=payload,
    )


@pytest.fixture
def path(tmp_path):
    return tmp_path / "runs.sqlite"


def use(path, scenario, **options):
    """Run ``scenario(service, storage)`` with an open backend."""

    async def main():
        async with AsyncSQLiteStorageBackend(path, **options) as storage:
            return await asyncio.wait_for(
                scenario(AsyncTracingService(storage, TraceRecorder()), storage), 30
            )

    return asyncio.run(main())


@pytest.fixture
def locked(path):
    """A function that locks the database until the returned one is called."""
    with closing(sqlite3.connect(path, isolation_level=None, check_same_thread=False)) as other:

        def lock():
            other.execute("BEGIN EXCLUSIVE")
            return lambda: other.execute("ROLLBACK")

        yield lock


@pytest.mark.parametrize(
    ("end", "status"),
    [
        ("complete_run", RunStatus.COMPLETED),
        ("fail_run", RunStatus.FAILED),
        ("cancel_run", RunStatus.CANCELLED),
        ("timeout_run", RunStatus.TIMED_OUT),
    ],
)
def test_run_and_events_are_stored_when_awaited(path, end, status) -> None:
    async def scenario(service, storage):
        run = new_run()
        await service.start_run(run)
        events = [await service.record_event(new_event(run, n=n)) for n in range(3)]
        assert [event.sequence for event in events] == [1, 2, 3]
        assert await service.get_events(run.id) == tuple(events)
        assert (await service.get_trace(run.id)).events == service.get_live_trace(run.id).events
        ended = await getattr(service, end)(run)
        assert ended.status is status
        assert await service.get_run(run.id) == ended

    use(path, scenario)


def test_concurrent_runs_keep_their_own_sequences(path) -> None:
    async def scenario(service, storage):
        async def execute(name: str) -> AgentRun:
            run = new_run(name)
            await service.start_run(run)
            await asyncio.gather(
                *(service.record_event(new_event(run, by=name)) for _ in range(20))
            )
            return await service.complete_run(run)

        for run in await asyncio.gather(*(execute(f"agent-{n}") for n in range(20))):
            events = await service.get_events(run.id)
            assert [event.sequence for event in events] == list(range(1, 21))
            assert {event.payload["by"] for event in events} == {run.agent_name}
        assert storage.stats.transactions < 200

    use(path, scenario)


def test_failure_is_raised_to_the_caller_only(path) -> None:
    async def scenario(service, storage):
        with pytest.raises(StorageNotFoundError):
            await service.record_event(new_event(new_run()))
        await service.flush()

    use(path, scenario)


def test_submission_from_threads(path) -> None:
    async def scenario(service, storage):
        runs = [new_run(str(n)) for n in range(4)]
        for run in runs:
            service.submit_run(run)

        def submit() -> None:
            for n in range(50):
                for run in runs:
                    service.submit_event(new_event(run, n=n))

        await asyncio.gather(*(asyncio.to_thread(submit) for _ in range(4)))
        await service.flush()
        for run in runs:
            events = await service.get_events(run.id)
            assert [event.sequence for event in events] == list(range(1, 201))
        assert service._writes == {}

    use(path, scenario, capacity=20)


def test_flush_reports_each_failure_once_and_by_run(path) -> None:
    async def scenario(service, storage):
        stored, unknown, other = new_run(), new_run(), new_run()
        service.submit_run(stored)
        for run in (stored, unknown, unknown, other):
            service.submit_event(new_event(run))
        await service.flush(stored.id)
        with pytest.raises(ExceptionGroup) as caught:
            await service.flush(unknown.id)
        assert [type(each) for each in caught.value.exceptions] == [StorageNotFoundError] * 2
        with pytest.raises(ExceptionGroup) as caught:
            await service.flush()
        assert len(caught.value.exceptions) == 1
        await service.flush()

    use(path, scenario)


def test_settle_blocking_notes_failures_before_it_returns(path) -> None:
    async def scenario(service, storage):
        for _ in range(100):
            run = new_run()
            service.submit_event(new_event(run))
            assert len(service.settle_blocking(run.id)) == 1

    use(path, scenario)


def test_cancelled_record_is_still_stored(path, locked) -> None:
    async def scenario(service, storage):
        run = new_run()
        await service.start_run(run)
        unlock = locked()
        task = asyncio.create_task(service.record_event(new_event(run)))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        unlock()
        await service.flush()
        assert len(await service.get_events(run.id)) == 1

    use(path, scenario)


def test_failure_after_cancellation_is_reported_by_flush(path) -> None:
    async def scenario(service, storage):
        run = new_run()
        task = asyncio.create_task(service.record_event(new_event(run)))
        while not service._recorder.has_run(run.id):
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        with pytest.raises(ExceptionGroup) as caught:
            await service.flush(run.id)
        assert caught.group_contains(StorageNotFoundError)

    use(path, scenario)


def test_cancelled_flush_affects_nobody_else(path, locked) -> None:
    async def scenario(service, storage):
        run = new_run()
        await service.start_run(run)
        unlock = locked()
        service.submit_event(new_event(run))
        first, second = (asyncio.create_task(service.flush()) for _ in range(2))
        await asyncio.sleep(0.05)
        first.cancel()
        await asyncio.sleep(0)
        unlock()
        await second
        assert first.cancelled()
        assert len(await service.get_events(run.id)) == 1

    use(path, scenario)


def test_run_can_be_recovered_after_failures(path, locked) -> None:
    async def scenario(service, storage):
        run = new_run()
        await service.start_run(run)
        await service.record_event(new_event(run, n=1))
        unlock = locked()
        with pytest.raises(TransientStorageError):
            await service.record_event(new_event(run, n=2))
        service.submit_event(new_event(run, n=3))
        await storage.flush()
        unlock()
        await service.record_event(new_event(run, n=4))
        ended = run.model_copy(update={"metadata": {"x": 1}})
        result = await service.recover_run(ended)
        assert (result.recovered, result.conflicts) == (2, ())
        assert (await service.get_trace(run.id)).events == service.get_live_trace(run.id).events
        assert await service.get_run(run.id) == ended
        await service.flush()
        assert (await service.recover_run(ended)).recovered == 0

    use(path, scenario, **QUICK)


def test_recovery_stores_a_run_that_was_never_stored(path) -> None:
    async def scenario(service, storage):
        run = new_run()
        with pytest.raises(StorageNotFoundError):
            await service.record_event(new_event(run))
        assert (await service.recover_run(run)).recovered == 1
        assert len(await service.get_events(run.id)) == 1
        without_events = new_run()
        assert (await service.recover_run(without_events)).recovered == 0

    use(path, scenario)


def test_recovery_reports_sequences_used_by_other_events(path) -> None:
    async def scenario(service, storage):
        run = new_run()
        await service.start_run(run)
        await storage.save_event(new_event(run).model_copy(update={"sequence": 1}))
        with pytest.raises(StorageError):
            await service.record_event(new_event(run))
        service._recorder.record(new_event(run))
        result = await service.recover_run(run)
        assert (result.recovered, result.conflicts) == (1, (1,))

    use(path, scenario)


def test_overflow_is_raised_and_recoverable(path, locked) -> None:
    async def scenario(service, storage):
        run = new_run()
        await service.start_run(run)
        unlock = locked()
        service.submit_event(new_event(run))
        with pytest.raises(StorageQueueFullError):
            service.submit_event(new_event(run))
        unlock()
        assert (await service.recover_run(run)).recovered == 1
        assert len(await service.get_events(run.id)) == 2

    use(path, scenario, capacity=1, overflow="raise")


def test_dispatcher_awaits_the_service(path) -> None:
    async def scenario(service, storage):
        run = new_run()
        await service.start_run(run)
        dispatcher = EventDispatcher()
        event = new_event(run)
        service.register_event_handler(dispatcher, event.event_type)
        await dispatcher.dispatch_async(event)
        assert len(await service.get_events(run.id)) == 1
        with pytest.raises(RuntimeError, match="dispatch_async"):
            dispatcher.dispatch(event)

    use(path, scenario)


class Remote:
    """A minimal storage which only has coroutines, as for a database server."""

    def __init__(self) -> None:
        self.saved: list = []

    async def _save(self, record) -> None:
        await asyncio.sleep(0)
        self.saved.append(record)

    save_run = save_event = save_events = _save

    async def _unused(self, *_):
        raise NotImplementedError

    get_run = get_events = get_trace = list_run_ids = delete_run = clear = flush = close = _unused


def test_storage_without_submission_can_be_awaited() -> None:
    async def main() -> None:
        storage = Remote()
        service = AsyncTracingService(storage, TraceRecorder())
        run = new_run()
        await service.start_run(run)
        recorded = await service.record_event(new_event(run))
        assert storage.saved == [run, recorded]
        assert not service.supports_submission
        with pytest.raises(TypeError, match="does not support submitting"):
            service.submit_event(new_event(run))
        with pytest.raises(TypeError):
            service.submit_run(run)
        assert len(service.get_live_trace(run.id).events) == 1

    asyncio.run(main())


def test_no_task_or_exception_is_left_behind(path, caplog) -> None:
    async def scenario(service, storage):
        assert service.supports_submission
        with pytest.raises(StorageNotFoundError):
            await service.record_event(new_event(new_run()))
        await asyncio.sleep(0)
        assert len(asyncio.all_tasks()) <= 2

    use(path, scenario)
    gc.collect()
    assert "never retrieved" not in caplog.text


def test_service_can_be_used_from_several_event_loops(path) -> None:
    async def scenario(service, storage):
        run = new_run()
        await service.start_run(run)

        def other_loop() -> None:
            async def main() -> None:
                service.submit_event(new_event(run))
                await service.record_event(new_event(run))
                await service.flush()

            asyncio.run(main())

        threads = [threading.Thread(target=other_loop) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            await asyncio.to_thread(thread.join)
        assert len(await service.get_events(run.id)) == 8

    use(path, scenario)


def test_services_refuse_the_other_kind_of_storage(path) -> None:
    with pytest.raises(TypeError, match="needs AsyncTracingService"):
        TracingService(AsyncSQLiteStorageBackend(path), TraceRecorder())
    with SQLiteStorageBackend() as storage:
        with pytest.raises(TypeError, match="needs TracingService"):
            AsyncTracingService(storage, TraceRecorder())


def test_event_that_cannot_be_stored_does_not_prevent_recovery(path, locked) -> None:
    async def scenario(service, storage):
        run = new_run()
        await service.start_run(run)
        with pytest.raises(StorageError):
            service.submit_event(new_event(run, broken=object()))
        unlock = locked()
        with pytest.raises(TransientStorageError):
            await service.record_event(new_event(run))
        with pytest.raises(TransientStorageError):
            await service.recover_run(run)
        unlock()
        for recovered in (1, 0):
            result = await service.recover_run(run)
            assert (result.recovered, result.conflicts, result.rejected) == (recovered, (), (1,))
        assert [event.sequence for event in await service.get_events(run.id)] == [2]

    use(path, scenario, **QUICK)
