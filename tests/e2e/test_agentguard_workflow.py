from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from typer.testing import CliRunner

from agentguard.cli import app
from agentguard.config import DATABASE_URL_ENV, StorageConfig
from agentguard.core import AgentRun, EventType, RunStatus
from agentguard.core.exceptions import TraceNotFoundError
from agentguard.core.lifecycle import start_run
from agentguard.core.models import TraceEvent
from agentguard.storage import (
    StorageNotFoundError,
    create_storage_backend,
)
from agentguard.tracing import EventDispatcher, TraceRecorder, TracingService

UTC = timezone.utc
runner = CliRunner()


def event(run_id: UUID, kind: EventType = EventType.CUSTOM) -> TraceEvent:
    return TraceEvent(
        id=uuid4(),
        run_id=run_id,
        sequence=999,
        event_type=kind,
        timestamp=datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC),
        payload={"workflow": "e2e", "run": str(run_id)},
    )


def new_service(database: Path) -> tuple[TracingService, object, TraceRecorder]:
    storage = create_storage_backend(StorageConfig(database))
    recorder = TraceRecorder()
    return TracingService(storage, recorder), storage, recorder


def running_run(service: TracingService, name: str) -> AgentRun:
    pending = AgentRun(agent_name=name)
    run = start_run(pending, timestamp=datetime(2026, 1, 2, tzinfo=UTC))
    service.start_run(run)
    return run


def close_storage(storage: object) -> None:
    storage.close()  # type: ignore[attr-defined]


def test_complete_run_survives_reopen_with_complete_trace(tmp_path: Path) -> None:
    database = tmp_path / "complete.sqlite"
    service, storage, recorder = new_service(database)
    run = running_run(service, "complete-agent")
    first = service.record_event(event(run.id, EventType.RUN_STARTED))
    second = service.record_event(event(run.id, EventType.AGENT_MESSAGE))
    completed = service.complete_run(run, timestamp=datetime(2026, 1, 2, 1, tzinfo=UTC))
    close_storage(storage)

    reopened_service, reopened_storage, reopened_recorder = new_service(database)
    try:
        assert reopened_service.get_run(run.id).status is RunStatus.COMPLETED
        assert reopened_service.get_events(run.id) == (first, second)
        assert reopened_service.get_trace(run.id).events == [first, second]
        assert completed.finished_at == reopened_service.get_run(run.id).finished_at
        assert recorder.get_events(run.id) == (first, second)
        with pytest.raises(TraceNotFoundError):
            reopened_recorder.get_trace(run.id)
    finally:
        close_storage(reopened_storage)


def test_failed_run_preserves_persisted_failure_and_history(tmp_path: Path) -> None:
    service, storage, _ = new_service(tmp_path / "failed.sqlite")
    run = running_run(service, "failed-agent")
    recorded = service.record_event(event(run.id, EventType.RUN_STARTED))

    failed = service.fail_run(run, timestamp=datetime(2026, 1, 2, 1, tzinfo=UTC))

    assert failed.status is RunStatus.FAILED
    assert service.get_run(run.id).status is RunStatus.FAILED
    assert service.get_trace(run.id).events == [recorded]
    close_storage(storage)


def test_multiple_runs_have_independent_histories_and_listing(tmp_path: Path) -> None:
    service, storage, _ = new_service(tmp_path / "multiple.sqlite")
    first = running_run(service, "first-agent")
    second = running_run(service, "second-agent")

    first_events = [service.record_event(event(first.id)) for _ in range(2)]
    second_event = service.record_event(event(second.id))

    assert [item.sequence for item in first_events] == [1, 2]
    assert second_event.sequence == 1
    assert service.get_events(first.id) == tuple(first_events)
    assert service.get_events(second.id) == (second_event,)
    assert set(storage.list_run_ids()) == {first.id, second.id}
    close_storage(storage)


def test_cli_inspects_runs_traces_and_empty_or_unknown_history(tmp_path: Path) -> None:
    database = tmp_path / "cli.sqlite"
    service, storage, _ = new_service(database)
    run = running_run(service, "cli-agent")
    service.record_event(event(run.id, EventType.RUN_STARTED))
    close_storage(storage)

    option = ["--database-url", str(database)]
    listed = runner.invoke(app, [*option, "list-runs"])
    shown = runner.invoke(app, [*option, "show-run", str(run.id)])
    trace = runner.invoke(app, [*option, "show-trace", str(run.id)])
    empty = runner.invoke(app, [*option, "show-trace", str(uuid4())])

    assert listed.exit_code == 0 and str(run.id) in listed.stdout
    assert shown.exit_code == 0 and "cli-agent" in shown.stdout
    assert trace.exit_code == 0 and "run_started" in trace.stdout
    assert empty.exit_code == 2 and "run not found" in empty.stderr

    empty_database = tmp_path / "empty.sqlite"
    empty_result = runner.invoke(app, ["--database-url", str(empty_database), "list-runs"])
    assert empty_result.exit_code == 0
    assert "No persisted runs found." in empty_result.stdout


def test_environment_and_explicit_configuration_are_used_by_factory_and_cli(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    environment_database = tmp_path / "environment.sqlite"
    explicit_database = tmp_path / "explicit.sqlite"
    monkeypatch.setenv(DATABASE_URL_ENV, str(environment_database))

    environment_storage = create_storage_backend()
    environment_run = AgentRun(agent_name="environment-agent")
    environment_storage.save_run(environment_run)
    close_storage(environment_storage)

    environment_result = runner.invoke(app, ["list-runs"])
    assert environment_result.exit_code == 0
    assert str(environment_run.id) in environment_result.stdout

    explicit_storage = create_storage_backend(StorageConfig(explicit_database))
    explicit_run = AgentRun(agent_name="explicit-agent")
    explicit_storage.save_run(explicit_run)
    close_storage(explicit_storage)

    explicit_result = runner.invoke(
        app,
        ["--database-url", str(explicit_database), "list-runs"],
    )
    assert explicit_result.exit_code == 0
    assert str(explicit_run.id) in explicit_result.stdout
    assert str(environment_run.id) not in explicit_result.stdout


def test_dispatcher_integration_persists_each_dispatched_event_once(tmp_path: Path) -> None:
    service, storage, recorder = new_service(tmp_path / "dispatcher.sqlite")
    run = running_run(service, "dispatcher-agent")
    dispatcher = EventDispatcher()
    service.register_event_handler(dispatcher, EventType.CUSTOM)

    incoming = event(run.id)
    dispatcher.dispatch(incoming)
    persisted = service.get_events(run.id)

    assert len(persisted) == 1
    assert persisted[0].id == incoming.id
    assert persisted[0].sequence == 1
    assert persisted == recorder.get_events(run.id)
    close_storage(storage)


def test_separate_database_files_remain_isolated(tmp_path: Path) -> None:
    first_service, first_storage, _ = new_service(tmp_path / "first.sqlite")
    second_service, second_storage, _ = new_service(tmp_path / "second.sqlite")
    first_run = running_run(first_service, "first")
    first_service.record_event(event(first_run.id))

    assert first_service.get_events(first_run.id)
    with pytest.raises(StorageNotFoundError):
        second_service.get_run(first_run.id)
    close_storage(first_storage)
    close_storage(second_storage)
