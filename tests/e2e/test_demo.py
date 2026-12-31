"""The demo in ``examples/demo``, executed like a user does."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from agentguard.config import StorageConfig
from agentguard.core import RunStatus
from agentguard.observability import PricingTable, diagnose, read_trace
from agentguard.storage import create_storage_backend
from agentguard.testing import Execution, load_execution

ROOT = Path(__file__).parents[2]
DEMO = ROOT / "examples" / "demo"
CLI = "from agentguard.cli import main; main()"


def execute(home: Path, cwd: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    """Run Python with an empty home directory, so that every stray file is seen."""
    home.mkdir(exist_ok=True)
    environment = {
        **os.environ,
        "HOME": str(home),
        "USERPROFILE": str(home),
        "PYTHONPATH": str(ROOT / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONIOENCODING": "ascii",  # The strictest console.
    }
    environment.pop("AGENTGUARD_DATABASE_URL", None)
    return subprocess.run(
        [sys.executable, *arguments],
        cwd=cwd,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )


def run_demo(base: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return execute(base / "home", base, str(DEMO / "run_demo.py"), *arguments)


def executions(database: Path) -> list[Execution]:
    pricing = PricingTable.from_file(DEMO / "pricing.json")
    with create_storage_backend(StorageConfig(database)) as storage:
        found = [load_execution(storage, run_id, pricing) for run_id in storage.list_run_ids()]
    return sorted(found, key=lambda item: item.run.started_at)


def files(directory: Path) -> set[str]:
    return {
        path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()
    }


def facts(execution: Execution) -> dict:
    """Return everything that must be the same in every run."""
    figures = execution.figures().model_dump(mode="json", exclude={"duration_seconds"})
    return {
        "status": execution.run.status,
        "output": execution.output and execution.output.text,
        "calls": [(c.name, c.arguments, c.output, c.status) for c in execution.content.tool_calls],
        "spans": [
            (depth, s.kind, s.name, s.status, s.error) for depth, s in execution.trace.walk()
        ],
        "figures": figures,
    }


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    base = tmp_path_factory.mktemp("demo")
    before = files(DEMO)
    result = run_demo(base)
    assert result.returncode == 0, result.stderr
    assert files(DEMO) == before
    return base, result, executions(base / "agentguard-demo" / "demo.sqlite")


def test_writes_only_its_output_directory(demo) -> None:
    base, result, _ = demo
    assert files(base) == {
        "agentguard-demo/.agentguard-demo",
        "agentguard-demo/demo.sqlite",
        "agentguard-demo/trace.json",
    }
    assert result.stderr == ""
    assert result.stdout.isascii()
    assert len(result.stdout.splitlines()) <= 40


def test_suggested_commands_work(demo) -> None:
    base, result, _ = demo
    prefix = "  agentguard --database-url "
    lines = [line for line in result.stdout.splitlines() if line.startswith(prefix)]
    commands = [line.rsplit("demo.sqlite", 1)[1].strip("\"' ").split() for line in lines]
    assert [command[0] for command in commands] == [
        "list-runs",
        *["inspect-run"] * 2,
        *["test"] * 2,
    ]
    database = str(base / "agentguard-demo" / "demo.sqlite")
    output = [
        execute(base / "home", base, "-c", CLI, "--database-url", database, *command).stdout
        for command in commands[:3]
    ]
    assert "Runs 1-3 of 3" in output[0]
    assert "FileNotFoundError" in output[1]
    assert "TimeoutError" in output[2]


def test_records_complete_traces_with_real_figures(demo) -> None:
    _, result, runs = demo
    assert [item.run.status for item in runs] == [
        RunStatus.COMPLETED,
        RunStatus.COMPLETED,
        RunStatus.FAILED,
    ]
    for item in runs:
        assert item.trace.issues == ()
        assert item.is_whole
        (agent,) = item.trace.children()
        children = item.trace.children(agent)
        assert (agent.kind, agent.name) == ("agent", "research-assistant")
        assert len(children) == len(item.trace.spans) - 1
        assert item.trace.run_duration.source == "measured"
        assert all(span.duration.source == "measured" for span in item.trace.spans)
        inside = sum(span.duration.seconds for span in children)
        assert 0 < inside <= agent.duration.seconds <= item.trace.run_duration.seconds
        assert item.metrics.tokens.complete
        assert item.metrics.cost.estimated.complete
        assert f"tokens: {item.metrics.tokens.total_tokens}," in result.stdout
    assert [item.metrics.llm.calls for item in runs] == [3, 4, 1]
    assert "2.4 metres" in runs[0].output.text
    assert "Saturday at 14:00" in runs[1].output.text


def test_tokens_are_the_words_of_the_recorded_messages(demo) -> None:
    base, _, runs = demo
    with create_storage_backend(StorageConfig(base / "agentguard-demo" / "demo.sqlite")) as storage:
        for item in runs:
            events = storage.get_events(item.run.id)
            sent = [e.payload["input"] for e in events if e.event_type == "llm_started"]
            replies = [e.payload["output"] for e in events if e.event_type == "llm_completed"]
            tokens = item.metrics.tokens
            assert tokens.input_tokens == sum(len(m["content"].split()) for i in sent for m in i)
            assert tokens.output_tokens == sum(len(reply.split()) for reply in replies)


def test_failures_are_located(demo) -> None:
    _, _, (success, recovered, failed) = demo
    assert diagnose(success.trace).failures == ()

    (missing,) = diagnose(recovered.trace).failures
    assert missing.path == ("research-assistant", "read_document")
    assert missing.error.type == "FileNotFoundError"
    assert missing.handled and missing.recovered

    report = diagnose(failed.trace)
    assert (report.error.type, report.category) == ("TimeoutError", "timeout")
    (origin,) = report.origins
    assert origin.path == ("research-assistant", "read_weather_station")
    assert origin.category == "timeout"
    assert failed.trace.get(origin.span_id).duration.seconds >= 0.04  # It really waited.
    kinds = [failure.kind for failure in report.failures]
    assert kinds == ["agent", "tool"]


def test_export_is_readable(demo) -> None:
    base, _, runs = demo
    with (base / "agentguard-demo" / "trace.json").open(encoding="utf-8") as source:
        exported = read_trace(source)
    assert exported.run == runs[1].run
    assert exported.has_content
    assert exported.trace().spans == runs[1].trace.spans


def test_is_deterministic_and_replaces_only_its_own_files(demo, tmp_path: Path) -> None:
    _, _, first = demo
    output = tmp_path / "with space"
    for _ in range(2):  # The second run replaces the first one.
        result = run_demo(tmp_path, "--output", str(output))
        assert result.returncode == 0, result.stderr
        runs = executions(output / "demo.sqlite")
        assert [facts(item) for item in runs] == [facts(item) for item in first]

    (output / "notes.txt").write_text("mine", encoding="utf-8")
    before = (output / "demo.sqlite").read_bytes()
    result = run_demo(tmp_path, "--output", str(output))
    assert result.returncode == 2
    assert "other files" in result.stderr
    assert (output / "demo.sqlite").read_bytes() == before


def test_refuses_foreign_directories(tmp_path: Path) -> None:
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    # The name is one that the demo uses, but the demo did not create this file.
    (foreign / "trace.json").write_text("mine", encoding="utf-8")
    for output in (foreign, foreign / "trace.json"):
        result = run_demo(tmp_path, "--output", str(output))
        assert result.returncode == 2
        assert "Traceback" not in result.stderr
    assert files(tmp_path) == {"foreign/trace.json"}
    assert (foreign / "trace.json").read_text(encoding="utf-8") == "mine"


def agentguard(base: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    database = str(base / "suite.sqlite")
    return execute(base / "home", DEMO, "-c", CLI, "--database-url", database, *arguments)


def test_suite_finds_the_regression(tmp_path: Path) -> None:
    before = files(DEMO)
    statuses = {}
    for target, code in (("run", 0), ("run_v2", 1)):
        result = agentguard(
            tmp_path, "test", "suite.json", "--target", f"research_assistant:{target}", "--json"
        )
        assert result.returncode == code, result.stderr
        cases = json.loads(result.stdout)["cases"]
        statuses[target] = {case["case_id"]: case["status"] for case in cases}
    assert set(statuses["run"].values()) == {"passed"}
    assert statuses["run_v2"] == {
        "mirror-width": "failed",
        "guided-tours": "failed",
        "live-wind": "passed",
    }

    result = agentguard(
        tmp_path,
        *("evaluate", "suite.json", "--target", "research_assistant:run"),
        *("--evaluators", "evaluators.json", "--pricing", "pricing.json"),
    )
    assert result.returncode == 0, result.stderr
    assert "phrase_coverage/completeness: mean 1" in result.stdout
    assert "Estimated agent cost: unknown" not in result.stdout
    assert files(DEMO) == before
    assert files(tmp_path) == {"suite.sqlite"}
