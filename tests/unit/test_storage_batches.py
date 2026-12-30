from datetime import datetime, timezone

import pytest

from agentguard.core import AgentRun, TraceEvent
from agentguard.storage import SQLiteStorageBackend, StorageError, StorageNotFoundError


def new_event(run: AgentRun, sequence: int, **values) -> TraceEvent:
    return TraceEvent(
        run_id=run.id,
        sequence=sequence,
        event_type="custom",
        timestamp=datetime.now(timezone.utc),
        **values,
    )


@pytest.fixture
def storage(tmp_path):
    with SQLiteStorageBackend(tmp_path / "runs.sqlite") as backend:
        yield backend


@pytest.fixture
def runs(storage) -> list[AgentRun]:
    result = [AgentRun(agent_name="a"), AgentRun(agent_name="b")]
    for run in result:
        storage.save_run(run)
    return result


def test_events_of_several_runs_are_stored_together(storage, runs) -> None:
    events = [new_event(run, n, payload={"n": n}) for n in range(1, 500) for run in runs]
    storage.save_events(iter(events))
    for run in runs:
        assert storage.get_events(run.id) == tuple(e for e in events if e.run_id == run.id)
    storage.save_events([])


def test_batch_is_stored_completely_or_not_at_all(storage, runs) -> None:
    run = runs[0]
    stored = new_event(run, 1)
    storage.save_event(stored)
    unknown = new_event(AgentRun(agent_name="c"), 1)
    broken = new_event(run, 4, payload={"x": object()})
    for bad, error in (
        (stored, StorageError),
        (new_event(run, 1), StorageError),
        (unknown, StorageNotFoundError),
        (broken, StorageError),
    ):
        with pytest.raises(error):
            storage.save_events([new_event(run, 2), bad, new_event(run, 3)])
        assert storage.get_events(run.id) == (stored,)


def test_errors_do_not_quote_payloads(storage, runs) -> None:
    event = new_event(runs[0], 1, payload={"x": "secret"})
    storage.save_events([event])
    with pytest.raises(StorageError) as caught:
        storage.save_events([event])
    assert "secret" not in str(caught.value)
