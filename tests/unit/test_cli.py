from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from typer.testing import CliRunner

from agentguard.cli import app
from agentguard.core import AgentRun, EventType
from agentguard.core.models import TraceEvent
from agentguard.storage import SQLiteStorageBackend

UTC = timezone.utc
runner = CliRunner()


def make_database(path: Path) -> tuple[AgentRun, TraceEvent, TraceEvent]:
    run = AgentRun(agent_name="cli-agent")
    first = TraceEvent(
        id=uuid4(),
        run_id=run.id,
        sequence=1,
        event_type=EventType.RUN_STARTED,
        timestamp=datetime(2026, 1, 2, tzinfo=UTC),
    )
    second = TraceEvent(
        id=uuid4(),
        run_id=run.id,
        sequence=2,
        event_type=EventType.CUSTOM,
        timestamp=datetime(2026, 1, 2, 1, tzinfo=UTC),
        payload={"detail": "done"},
    )
    storage = SQLiteStorageBackend(path)
    storage.save_run(run)
    storage.save_event(first)
    storage.save_event(second)
    storage.close()
    return run, first, second


def test_list_runs_handles_empty_database(tmp_path: Path) -> None:
    result = runner.invoke(app, ["--database-url", str(tmp_path / "empty.sqlite"), "list-runs"])

    assert result.exit_code == 0
    assert "No persisted runs found." in result.stdout


def test_list_runs_displays_persisted_run(tmp_path: Path) -> None:
    run, _, _ = make_database(tmp_path / "runs.sqlite")

    result = runner.invoke(app, ["--database-url", str(tmp_path / "runs.sqlite"), "list-runs"])

    assert result.exit_code == 0
    assert str(run.id) in result.stdout
    assert "cli-agent" in result.stdout


def test_show_run_displays_details(tmp_path: Path) -> None:
    run, _, _ = make_database(tmp_path / "run.sqlite")

    result = runner.invoke(
        app, ["--database-url", str(tmp_path / "run.sqlite"), "show-run", str(run.id)]
    )

    assert result.exit_code == 0
    assert str(run.id) in result.stdout
    assert "cli-agent" in result.stdout


def test_show_run_rejects_unknown_and_invalid_ids(tmp_path: Path) -> None:
    database = tmp_path / "unknown.sqlite"

    unknown = runner.invoke(app, ["--database-url", str(database), "show-run", str(uuid4())])
    invalid = runner.invoke(app, ["--database-url", str(database), "show-run", "not-a-uuid"])

    assert unknown.exit_code == 2
    assert "run not found" in unknown.stderr
    assert invalid.exit_code == 2
    assert "invalid run ID" in invalid.stderr


def test_show_trace_displays_events_in_sequence_order(tmp_path: Path) -> None:
    run, first, second = make_database(tmp_path / "trace.sqlite")

    result = runner.invoke(
        app, ["--database-url", str(tmp_path / "trace.sqlite"), "show-trace", str(run.id)]
    )

    assert result.exit_code == 0
    assert result.stdout.index(str(first.id)) < result.stdout.index(str(second.id))
    assert "run_started" in result.stdout
    assert "custom" in result.stdout


def test_show_trace_handles_empty_trace(tmp_path: Path) -> None:
    database = tmp_path / "empty-trace.sqlite"
    run = AgentRun(agent_name="empty")
    storage = SQLiteStorageBackend(database)
    storage.save_run(run)
    storage.close()

    result = runner.invoke(app, ["--database-url", str(database), "show-trace", str(run.id)])

    assert result.exit_code == 0
    assert "No events recorded" in result.stdout


def test_environment_database_configuration_is_used(monkeypatch, tmp_path: Path) -> None:
    run, _, _ = make_database(tmp_path / "environment.sqlite")
    monkeypatch.setenv("AGENTGUARD_DATABASE_URL", str(tmp_path / "environment.sqlite"))

    result = runner.invoke(app, ["list-runs"])

    assert result.exit_code == 0
    assert str(run.id) in result.stdout


def test_explicit_database_option_overrides_environment(monkeypatch, tmp_path: Path) -> None:
    explicit_run, _, _ = make_database(tmp_path / "explicit.sqlite")
    environment_run, _, _ = make_database(tmp_path / "environment.sqlite")
    monkeypatch.setenv("AGENTGUARD_DATABASE_URL", str(tmp_path / "environment.sqlite"))

    result = runner.invoke(
        app,
        ["--database-url", str(tmp_path / "explicit.sqlite"), "list-runs"],
    )

    assert result.exit_code == 0
    assert str(explicit_run.id) in result.stdout
    assert str(environment_run.id) not in result.stdout


def test_storage_is_closed_after_command(monkeypatch, tmp_path: Path) -> None:
    database = tmp_path / "cleanup.sqlite"
    make_database(database)
    backend = SQLiteStorageBackend(database)
    closed = False
    original_close = backend.close

    def close() -> None:
        nonlocal closed
        closed = True
        original_close()

    backend.close = close  # type: ignore[method-assign]
    monkeypatch.setattr("agentguard.cli.create_storage_backend", lambda config=None: backend)

    result = runner.invoke(app, ["list-runs"])

    assert result.exit_code == 0
    assert closed is True
