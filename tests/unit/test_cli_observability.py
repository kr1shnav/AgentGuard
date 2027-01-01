import io
import json
from uuid import uuid4

import pytest
from typer.testing import CliRunner

from agentguard.cli import app
from agentguard.core import RunStatus
from agentguard.observability import read_trace
from agentguard.storage import SQLiteStorageBackend
from tests.unit.test_observability_trace import Recording

runner = CliRunner()


@pytest.fixture
def recording() -> Recording:
    recording = Recording(RunStatus.FAILED, timing={"duration_seconds": 2.5})
    agent, call = uuid4(), uuid4()
    recording.add("run_started")
    recording.add("step_started", agent, name="Helper", step_kind="agent")
    model = {"provider": "p", "name": "m"}
    recording.add("llm_started", call, parent_step_id=str(agent), model=model, name="m")
    recording.add(
        "llm_completed",
        call,
        parent_step_id=str(agent),
        usage={"input_tokens": 1000, "output_tokens": 10},
        timing={"duration_seconds": 0.25, "time_to_first_token_seconds": 0.1},
    )
    recording.step("llm", parent=agent, model={"name": "other"})
    error = {"type": "TimeoutError", "category": "timeout", "message": "private [/red]\x1b[2J"}
    recording.step("tool", parent=agent, end="failed", name="search", error=error)
    recording.add("run_failed", error=error)
    return recording


@pytest.fixture
def invoke(tmp_path, recording):
    path = tmp_path / "runs.sqlite"
    with SQLiteStorageBackend(path) as storage:
        storage.save_run(recording.run)
        for event in recording.events:
            storage.save_event(event)

    def run(command, *arguments, run_id=recording.run.id):
        return runner.invoke(app, ["--database-url", str(path), command, str(run_id), *arguments])

    return run


@pytest.fixture
def pricing(tmp_path):
    path = tmp_path / "prices.json"
    price = {"model": "m", "input_per_million": 0.1, "output_per_million": 1}
    path.write_text(json.dumps({"currency": "EUR", "source": "mine", "prices": [price]}))
    return str(path)


def test_inspect_run_shows_tree_and_failures(invoke) -> None:
    result = invoke("inspect-run")
    assert result.exit_code == 0, result.output
    lines = result.stdout.replace("?", "\ufffd").splitlines()
    assert "Duration: 2.500 s (measured)" in lines
    assert "Model tokens: 1000 input, 10 output, 1010 total (incomplete: 1 of 2 calls" in (
        result.stdout
    )
    tree = lines.index("Spans (4), events (9):")
    assert lines[tree + 1 : tree + 5] == [
        "  agent Helper [incomplete]",
        "    llm m [250.0 ms, 1010 tokens]",
        "    llm [1.000 s, model other]",
        "    tool search [1.000 s, failed]",
    ]
    message = "TimeoutError [timeout]: private [/red]\ufffd[2J"
    assert f"  Run: {message}" in lines
    assert f"  Helper > search: {message} (origin)" in lines
    assert "  agent Helper: no end was recorded" in lines
    assert "  missing_end at sequence 2" in lines


def test_metrics_as_text(invoke, pricing) -> None:
    text = invoke("metrics").stdout
    assert "Estimated cost: unavailable (no pricing given)" in text
    assert "Reported cost: unavailable" in text
    text = invoke("metrics", "--pricing", pricing).stdout
    assert "Estimated cost: 0.00011 EUR (incomplete: 1 of 2 calls; no_price_for_model x1)" in text
    assert "  Prices: mine\n" in text
    assert "p/m: 1 call, duration mean 250.0 ms, max 250.0 ms, time to first token" in text
    assert "  unknown model: 1 call" not in text and "  other: 1 call" in text
    assert "  search: 1 call, 1 failed, duration mean 1.000 s" in text


def test_metrics_as_json(invoke, pricing) -> None:
    document = json.loads(invoke("metrics", "--json", "--pricing", pricing).stdout)
    assert document["cost"]["estimated"]["amount"] == "0.00011"
    assert document["tokens"]["calls_with_usage"] == 1


def test_export_to_stdout_and_file(invoke, recording, tmp_path) -> None:
    result = invoke("export", "--format", "jsonl")
    exported = read_trace(io.StringIO(result.stdout))
    assert exported.trace() == recording.trace()

    path = tmp_path / "out.json"
    assert invoke("export", "-o", str(path)).exit_code == 0
    with path.open(encoding="utf-8") as stream:
        assert read_trace(stream) == exported
    result = invoke("export", "-o", str(path), "--no-events", "--no-content")
    assert result.exit_code == 2 and "--force" in result.stderr
    assert "private" in path.read_text()
    options = ("-o", str(path), "--no-events", "--no-content", "--force")
    assert invoke("export", *options).exit_code == 0
    assert "private" not in path.read_text() and "events" not in json.loads(path.read_text())
    assert not list(tmp_path.glob(".out*"))


def test_export_never_replaces_its_database(invoke, tmp_path) -> None:
    path = tmp_path / "runs.sqlite"
    before = path.read_bytes()
    result = invoke("export", "-o", str(tmp_path / "." / "runs.sqlite"), "--force")
    assert result.exit_code == 2 and "is the database" in result.stderr
    assert path.read_bytes() == before


def test_failed_export_leaves_no_file(invoke, tmp_path) -> None:
    path = tmp_path / "out.json"
    path.write_text("old")
    result = invoke("export", "-o", str(path), "--force", run_id=uuid4())
    assert result.exit_code == 2 and "run not found" in result.stderr
    assert path.read_text() == "old" and not list(tmp_path.glob(".out*"))
    result = invoke("export", "-o", str(tmp_path / "missing" / "out.json"))
    assert result.exit_code == 1 and "cannot write" in result.stderr


@pytest.mark.parametrize("command", ["inspect-run", "metrics", "export"])
def test_unknown_and_invalid_runs(invoke, command) -> None:
    result = invoke(command, run_id=uuid4())
    assert result.exit_code == 2 and "run not found" in result.stderr
    result = invoke(command, run_id="x")
    assert result.exit_code == 2 and "invalid run ID" in result.stderr


@pytest.mark.parametrize("content", [None, "{}", '{"currency": "[/red]"}'])
def test_unusable_pricing(invoke, tmp_path, content) -> None:
    path = tmp_path / "bad.json"
    if content is not None:
        path.write_text(content)
    for command in ("metrics", "export"):
        result = invoke(command, "--pricing", str(path))
        assert result.exit_code == 2
        assert "pricing file" in " ".join(result.stderr.split())


def test_empty_run(invoke, pricing, tmp_path) -> None:
    recording = Recording(RunStatus.COMPLETED)
    with SQLiteStorageBackend(tmp_path / "runs.sqlite") as storage:
        storage.save_run(recording.run)
    run_id = recording.run.id
    assert "Spans (0), events (0):" in invoke("inspect-run", run_id=run_id).stdout
    text = invoke("metrics", "--pricing", pricing, run_id=run_id).stdout
    assert "Model tokens: no billable model calls recorded" in text
    assert "Estimated cost: unavailable (no model calls recorded)" in text
    assert "Model calls: none recorded" in text
    assert invoke("export", run_id=run_id).exit_code == 0
