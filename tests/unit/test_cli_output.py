"""Output of stored text, and into files, pipes, and consoles of any kind."""

import json
import os
import sqlite3
import subprocess
import sys
from uuid import UUID

import pytest
from typer.testing import CliRunner

from agentguard.cli import app
from agentguard.core.models import TraceEvent
from agentguard.storage import SQLiteStorageBackend
from tests.unit.test_run_queries import START, add_run

NAMES = ("[/oops]", "[red]x[/red]", "\u5ba2\u670d \U0001f916", "a\x1b[31mb", "two\nlines")
MAIN = "from agentguard.cli import main; main()"


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "db.sqlite"
    with SQLiteStorageBackend(path) as storage:
        for name in NAMES:
            add_run(storage, agent_name=name, metadata={"note": name})
    return path


def invoke(database, *arguments):
    return CliRunner().invoke(app, ["--database-url", str(database), *arguments])


def execute(database, *arguments, **options):
    return subprocess.Popen(
        [sys.executable, "-c", MAIN, "--database-url", str(database), *arguments],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **options,
    )


def run_ids(database):
    with SQLiteStorageBackend(database) as storage:
        return {storage.get_run(run_id).agent_name: run_id for run_id in storage.list_run_ids()}


def test_one_line_for_each_run_whatever_its_name(database) -> None:
    lines = invoke(database, "list-runs").stdout.splitlines()
    assert len(lines) == 1 + len(NAMES)
    assert any("| Agent [/oops] | Status pending |" in line for line in lines)
    assert any("| Agent [red]x[/red] |" in line for line in lines)
    assert "\x1b" not in "".join(lines)


def test_show_run_prints_stored_text_literally(database) -> None:
    for name, run_id in run_ids(database).items():
        result = invoke(database, "show-run", str(run_id))
        assert result.exit_code == 0, name
        assert "\x1b" not in result.stdout
        if name.startswith("["):
            assert result.stdout.count(name) == 2


def test_console_that_cannot_show_every_character(database) -> None:
    run_id = str(run_ids(database)[NAMES[2]])
    environment = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    for arguments in (["list-runs"], ["list-runs", "--table"], ["show-run", run_id]):
        process = execute(database, *arguments, env=environment)
        output, errors = process.communicate(timeout=60)
        assert (process.returncode, errors) == (0, b"")
        assert b"?? ?" in output


@pytest.mark.parametrize("command", ["show-trace", "export"])
def test_reader_that_stops_early(database, command) -> None:
    run_id = run_ids(database)[NAMES[0]]
    with SQLiteStorageBackend(database) as storage:
        storage.save_events(
            TraceEvent(run_id=run_id, sequence=number, event_type="custom", timestamp=START)
            for number in range(1, 3001)
        )
    process = execute(database, command, str(run_id))
    process.stdout.readline()
    process.stdout.close()
    errors = process.stderr.read()
    process.stderr.close()
    assert process.wait(timeout=60) == 1
    assert errors == b""


def test_table_keeps_long_names(tmp_path) -> None:
    path = tmp_path / "db.sqlite"
    name = "a-rather-long-agent-name-" * 3
    with SQLiteStorageBackend(path) as storage:
        add_run(storage, agent_name=name)
    environment = {**os.environ, "PYTHONIOENCODING": "ascii"}
    output, errors = execute(path, "list-runs", "--table", env=environment).communicate(timeout=60)
    assert errors == b""
    assert name.encode() in output


def test_unusable_database_is_named(tmp_path) -> None:
    text = tmp_path / ("long name " * 10 + ".txt")
    text.write_text("not a database" * 100)
    (tmp_path / "file").write_text("")
    suite = tmp_path / "suite.json"
    suite.write_text('{"name": "s", "cases": [{"id": "a"}]}')
    writing = ("test", str(suite), "--run", f"a={UUID(int=1)}")
    for path, arguments in (
        (text, ["list-runs"]),
        (tmp_path, ["list-runs"]),
        (tmp_path / "file" / "db.sqlite", writing),
    ):
        result = invoke(path, *arguments)
        assert result.exit_code == 1
        assert str(path) in result.stderr
        assert "Traceback" not in result.stderr


def test_export_into_a_directory(database, tmp_path) -> None:
    run_id = str(run_ids(database)[NAMES[0]])
    for options in ([], ["--force"]):
        result = invoke(database, "export", run_id, "--output", str(tmp_path), *options)
        assert result.exit_code == 2
        assert "is a directory" in result.stderr


@pytest.mark.parametrize(
    ("arguments", "code"),
    [
        (["list-runs"], 0),
        (["list-runs", "--json"], 0),
        (["list-evaluations"], 0),
        (["show-run", str(UUID(int=1))], 2),
        (["inspect-run", str(UUID(int=1))], 2),
        (["show-evaluation", "main"], 2),
        (["compare", "a", "b"], 2),
        (["set-baseline", "a", "b"], 2),
    ],
)
def test_reading_does_not_create_a_database(tmp_path, arguments, code) -> None:
    missing = tmp_path / "typo" / "db.sqlite"
    result = invoke(missing, *arguments)
    assert result.exit_code == code
    assert f"the database {missing} does not exist yet" in result.stderr
    assert "exist yet" not in result.stdout
    assert list(tmp_path.iterdir()) == []


READING = (
    ["list-runs"],
    ["run-stats"],
    ["show-run", "latest"],
    ["list-evaluations"],
    ["show-evaluation", "latest"],
    ["compare", "a", "b"],
    ["set-baseline", "a", "latest"],
)


@pytest.mark.parametrize("arguments", READING)
def test_reading_does_not_change_foreign_and_empty_files(tmp_path, arguments) -> None:
    foreign, empty = tmp_path / "foreign.sqlite", tmp_path / "empty.sqlite"
    connection = sqlite3.connect(foreign)
    connection.execute("CREATE TABLE notes (id)")
    connection.close()
    empty.touch()
    before = foreign.read_bytes()
    result = invoke(foreign, *arguments)
    assert result.exit_code == (2 if arguments[0] == "compare" else 1)
    assert f"{foreign} is a database of another program" in result.stderr
    assert foreign.read_bytes() == before
    assert "Traceback" not in invoke(empty, *arguments).output
    assert empty.read_bytes() == b""


def test_options_of_a_url_are_not_shown(tmp_path) -> None:
    (tmp_path / "text").write_text("no database" * 200)
    url = f"sqlite:///{(tmp_path / 'text').as_posix()}?timeout=1&key=secret"
    result = invoke(url, "list-runs")
    assert result.exit_code == 1
    assert "secret" not in result.stderr


def test_stored_line_breaks_do_not_forge_lines(tmp_path) -> None:
    path = tmp_path / "db.sqlite"
    with SQLiteStorageBackend(path) as storage:
        run_id = add_run(storage, ("tool_completed", {"name": "t\nStatus: forged"}))
    suite = tmp_path / "suite.json"
    suite.write_text('{"name": "s\\nName: forged", "cases": [{"id": "a"}]}')
    runs = tmp_path / "runs.json"
    runs.write_text(json.dumps({"a": str(run_id)}))
    recorded = (str(suite), "--runs", str(runs))
    for arguments in (
        ["inspect-run", "latest"],
        ["metrics", "latest"],
        ["test", *recorded],
        ["evaluate", *recorded],
        ["show-evaluation", "latest"],
        ["list-evaluations"],
        ["compare", "latest", "latest"],
    ):
        result = invoke(path, *arguments)
        assert result.exception is None or isinstance(result.exception, SystemExit)
        assert "forged" in result.stdout + result.stderr or arguments[0] in ("compare", "test"), (
            result.output
        )
        for line in result.stdout.splitlines():
            assert not line.startswith(("Status: forged", "Name: forged"))


def test_show_run_keeps_long_text_on_any_console(tmp_path) -> None:
    path = tmp_path / "db.sqlite"
    with SQLiteStorageBackend(path) as storage:
        run_id = add_run(storage, agent_name="n" * 300)
    environment = {**os.environ, "PYTHONIOENCODING": "ascii", "COLUMNS": "30"}
    output, errors = execute(path, "show-run", "latest", env=environment).communicate(timeout=60)
    assert errors == b""
    assert output.count(b"n" * 100) >= 2
    assert str(run_id).encode() in output


def test_numbers_and_tables_that_do_not_fit(database, tmp_path) -> None:
    assert invoke(database, "show-trace", "latest", "--after", "9" * 20).exit_code == 2
    path = tmp_path / "other.sqlite"
    connection = sqlite3.connect(path)
    columns = "agent_name, status, started_at, finished_at, metadata"
    connection.execute(f"CREATE TABLE runs (id INTEGER, {columns})")
    connection.execute("INSERT INTO runs VALUES (1, 'a', 'completed', NULL, NULL, '{}')")
    connection.commit()
    connection.close()
    for options in ([], ["--json"]):
        result = invoke(path, "list-runs", *options)
        assert result.exit_code == 1
        assert "Error: failed to" in result.stderr


def test_comparison_of_an_evaluation_with_itself_is_noted(database, tmp_path) -> None:
    suite = tmp_path / "suite.json"
    suite.write_text('{"name": "s", "cases": [{"id": "a"}]}')
    run_id = run_ids(database)[NAMES[0]]
    assert invoke(database, "evaluate", str(suite), "--run", f"a={run_id}").exit_code == 0
    assert "the same evaluation" in invoke(database, "compare", "latest", "latest").stderr
