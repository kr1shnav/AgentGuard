"""The command ``agentguard demo``: its files, its records, and what it never touches."""

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agentguard.cli import app
from agentguard.config import DATABASE_URL_ENV, StorageConfig
from agentguard.core import AgentRun, RunStatus
from agentguard.evaluation import compare_evaluations, create_evaluation_store
from agentguard.observability import read_trace
from agentguard.storage import SQLiteStorageBackend, create_storage_backend

OWN = {".agentguard-demo", "demo.sqlite", "trace.json"}

# Runs the command as if only the required packages were installed and no network existed.
ISOLATED = """
import socket, sys

OPTIONAL = {"langchain", "langchain_core", "langgraph", "agents", "openai", "fastapi",
            "starlette", "uvicorn", "httpx", "pytest"}

class Blocker:
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in OPTIONAL:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)

sys.meta_path.insert(0, Blocker())
connect = socket.socket.connect

def refuse(self, address):
    # On Windows, asyncio connects each event loop with itself.
    if isinstance(address, tuple) and address[0] in ("127.0.0.1", "::1"):
        return connect(self, address)
    sys.stderr.write(f"network used: {address}\\n")
    raise OSError("the network is blocked")

socket.socket.connect = socket.socket.connect_ex = refuse
from agentguard.cli import main
main()
"""


def files(directory: Path) -> dict[str, bytes]:
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


def invoke(*arguments: object, code: int = 0):
    result = CliRunner().invoke(app, [str(argument) for argument in arguments])
    assert result.exit_code == code, result.output
    assert "Traceback" not in result.output
    return result


def stored_runs(output: Path) -> list[AgentRun]:
    with create_storage_backend(StorageConfig(output / "demo.sqlite")) as storage:
        runs = [storage.get_run(run_id) for run_id in storage.list_run_ids()]
    return sorted(runs, key=lambda run: run.started_at)


def evaluations(output: Path):
    """Return the stored evaluations, the latest first."""
    with create_evaluation_store(StorageConfig(output / "demo.sqlite")) as store:
        return store.list()


def user_database(path: Path) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    with SQLiteStorageBackend(path) as storage:
        storage.save_run(AgentRun(agent_name="mine"))
    return path.read_bytes()


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    """Run the command once, isolated, in a directory outside the repository."""
    base = tmp_path_factory.mktemp("demo")
    home, work = base / "home", base / "work"
    home.mkdir()
    work.mkdir()
    environment = {
        **os.environ,
        "HOME": str(home),
        "USERPROFILE": str(home),
        "PYTHONIOENCODING": "ascii",  # The strictest console.
        DATABASE_URL_ENV: str(home / "default.sqlite"),
    }
    environment.pop("UV_RUN_RECURSION_DEPTH", None)
    result = subprocess.run(
        [sys.executable, "-c", ISOLATED, "demo"],
        cwd=work,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return base, work / "agentguard-demo", result


@pytest.fixture
def copy(demo, tmp_path):
    """A copy of the finished demo that a test can change."""
    return Path(shutil.copytree(demo[1], tmp_path / "with space \u00e9 \u5ba2"))


def test_writes_only_its_own_files(demo) -> None:
    base, _, result = demo
    # Neither the home directory nor the configured database was used.
    assert set(files(base)) == {f"work/agentguard-demo/{name}" for name in OWN}
    assert result.stderr == ""
    assert result.stdout.isascii()


def test_stores_complete_traces(demo) -> None:
    _, output, result = demo
    runs = stored_runs(output)
    assert [run.status for run in runs[:3]] == [
        RunStatus.COMPLETED,
        RunStatus.COMPLETED,
        RunStatus.FAILED,
    ]
    with create_storage_backend(StorageConfig(output / "demo.sqlite")) as storage:
        for run in runs[:3]:
            assert str(run.id)[:8] in result.stdout
            events = storage.get_events(run.id)
            kinds = [str(event.event_type) for event in events]
            assert [event.sequence for event in events] == list(range(1, len(events) + 1))
            assert kinds[0] == "run_started"
            assert kinds[-1] == f"run_{run.status}"
            assert "tool_started" in kinds


def test_exported_trace_is_the_stored_one(demo) -> None:
    _, output, _ = demo
    with (output / "trace.json").open(encoding="utf-8") as stream:
        exported = read_trace(stream)
    with create_storage_backend(StorageConfig(output / "demo.sqlite")) as storage:
        assert exported.run == storage.get_run(exported.run.id)
        assert len(exported.events) == len(storage.get_events(exported.run.id)) > 0


def test_second_evaluation_is_a_regression(demo) -> None:
    _, output, result = demo
    new, old = evaluations(output)
    assert "regression" in result.stdout.lower()
    arguments = ("compare", old.info.id, new.info.id, "--json")
    comparison = json.loads(
        invoke("--database-url", output / "demo.sqlite", *arguments, code=1).stdout
    )
    assert comparison["verdict"] == "regression"


def test_evaluations_are_the_same_every_time(copy) -> None:
    invoke("demo", "--output", copy)
    with create_evaluation_store(StorageConfig(copy / "demo.sqlite")) as store:
        new, old, _, _ = found = store.list()
        assert store.get_baseline("demo").info.id == old.info.id
    assert [item.summary.cases.passed for item in found] == [1, 3, 1, 3]
    assert [item.info.metadata["agent_version"] for item in found] == ["2", "1", "2", "1"]


def test_suggested_commands_work(demo, monkeypatch) -> None:
    _, output, result = demo
    lines = re.findall(r"^\s*agentguard (--database-url .+)$", result.stdout, re.MULTILINE)
    commands = [shlex.split(line.replace("\\", "/")) for line in lines]
    assert [words[2] for words in commands] == [
        *("list-runs", "inspect-run", "inspect-run", "metrics"),
        *("show-evaluation", "compare"),
    ]
    monkeypatch.chdir(output.parent)  # The paths are relative.
    for words in commands:
        assert invoke(*words, code=int(words[2] == "compare")).stdout


@pytest.mark.parametrize("options", [(), ("--reset",), ("--json",)])
def test_refuses_the_database_of_a_user(tmp_path, options) -> None:
    output = tmp_path / "mine"
    # The name is one that the demo uses, but the demo did not create this file.
    user_database(output / "demo.sqlite")
    before = files(tmp_path)
    result = invoke("demo", "--output", output, *options, code=2)
    assert result.stdout == ""
    assert result.stderr
    assert files(tmp_path) == before


@pytest.mark.parametrize("options", [(), ("--reset",)])
def test_refuses_a_file_as_output(tmp_path, options) -> None:
    before = user_database(tmp_path / "demo.sqlite")
    result = invoke("demo", "--output", tmp_path / "demo.sqlite", *options, code=2)
    assert result.stderr
    assert files(tmp_path) == {"demo.sqlite": before}


def test_refuses_a_foreign_default_directory(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    user_database(tmp_path / "agentguard-demo" / "demo.sqlite")
    before = files(tmp_path)
    assert invoke("demo", code=2).stderr
    assert files(tmp_path) == before


def test_refuses_the_global_database_option(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    before = user_database(tmp_path / "mine.sqlite")
    for options in ((), ("--reset",), ("--output", "other")):
        result = invoke("--database-url", "mine.sqlite", "demo", *options, code=2)
        assert "--database-url" in result.stderr
    assert files(tmp_path) == {"mine.sqlite": before}
    assert [path.name for path in tmp_path.iterdir()] == ["mine.sqlite"]


def test_repeated_run_adds(copy) -> None:
    first = stored_runs(copy)
    (copy / "notes.txt").write_text("mine", encoding="utf-8")
    invoke("demo", "--output", copy)
    both = stored_runs(copy)
    assert len(both) == 2 * len(first) == 18
    assert {run.id for run in first} < {run.id for run in both}
    assert set(files(copy)) == OWN | {"notes.txt"}


def test_reset_starts_again_and_deletes_only_its_own_files(copy) -> None:
    first = stored_runs(copy)
    (copy / "notes.txt").write_text("mine", encoding="utf-8")
    (copy / "demo.sqlite").write_bytes(b"damaged" * 100)
    invoke("demo", "--output", copy, "--reset")
    last = stored_runs(copy)
    assert len(last) == len(first)
    assert not {run.id for run in first} & {run.id for run in last}
    assert len(evaluations(copy)) == 2
    assert set(files(copy)) == OWN | {"notes.txt"}
    assert (copy / "notes.txt").read_text(encoding="utf-8") == "mine"


def test_reset_reports_files_in_use(copy, monkeypatch) -> None:
    before = files(copy)

    def refuse(path, missing_ok=False):
        raise PermissionError(13, "in use", str(path))

    monkeypatch.setattr(Path, "unlink", refuse)
    assert "another program" in invoke("demo", "--output", copy, "--reset", code=1).stderr
    assert files(copy) == before


def test_json_is_one_document_and_the_environment_is_restored(tmp_path, monkeypatch) -> None:
    configured = tmp_path / "configured.sqlite"
    before = user_database(configured)
    monkeypatch.setenv(DATABASE_URL_ENV, str(configured))
    environment = dict(os.environ)
    path, directory = list(sys.path), Path.cwd()

    output = tmp_path / "new" / "demo"  # The parent does not exist either.
    result = invoke("demo", "--output", output, "--json")
    document = json.loads(result.stdout)  # Fails if anything else is printed.
    assert result.stderr == ""
    runs = stored_runs(output)[:3]
    assert [(run["id"], run["status"]) for run in document["runs"]] == [
        (str(run.id), run.status) for run in runs
    ]
    assert document["ok"] is True
    assert document["export"]["run_id"] == str(runs[1].id)
    assert [item["id"] for item in document["evaluations"]] == [
        str(item.info.id) for item in reversed(evaluations(output))
    ]
    assert document["comparison"]["verdict"] == "regression"

    assert configured.read_bytes() == before
    assert dict(os.environ) == environment
    assert (sys.path, Path.cwd()) == (path, directory)


def test_suggestions_fit_uv(copy, monkeypatch) -> None:
    monkeypatch.delenv("UV_RUN_RECURSION_DEPTH", raising=False)
    assert "\n  agentguard --database-url" in invoke("demo", "--output", copy).stdout
    monkeypatch.setenv("UV_RUN_RECURSION_DEPTH", "1")
    assert "\n  uv run agentguard --database-url" in invoke("demo", "--output", copy).stdout


def test_refuses_a_directory_in_place_of_its_files(copy) -> None:
    (copy / "trace.json").unlink()
    (copy / "trace.json").mkdir()
    before = files(copy)
    assert "trace.json" in invoke("demo", "--output", copy, code=2).stderr
    assert files(copy) == before


def test_reports_a_damaged_database_and_a_bad_parent(copy) -> None:
    (copy / "demo.sqlite").write_bytes(b"not a database" * 100)
    assert "demo.sqlite" in invoke("demo", "--output", copy, code=1).stderr
    invoke("demo", "--output", copy / "trace.json" / "below", code=1)


def test_an_unexpected_result_is_an_error(copy, monkeypatch) -> None:
    def same(baseline, baseline_cases, current, current_cases, **options):
        return compare_evaluations(baseline, baseline_cases, baseline, baseline_cases, **options)

    monkeypatch.setattr("agentguard.cli._demo.compare_evaluations", same)
    result = invoke("demo", "--output", copy, "--json", code=1)
    assert json.loads(result.stdout)["ok"] is False
    assert "Unexpected: Evaluation: no_significant_change" in result.stderr


def test_output_that_is_closed_early_is_no_write_error(tmp_path) -> None:
    process = subprocess.Popen(
        [sys.executable, "-u", "-m", "agentguard", "demo", "--output", str(tmp_path / "demo")],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    process.stdout.readline()
    process.stdout.close()
    with process.stderr as stream:
        assert stream.read() == ""
    assert process.wait(timeout=60) == 1
