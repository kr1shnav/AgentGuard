"""Reading a large trace in parts."""

import io
import json
from uuid import uuid4

import pytest
from typer.testing import CliRunner

from agentguard.cli import app
from agentguard.core.models import TraceEvent
from agentguard.observability import read_trace
from agentguard.storage import SQLiteStorageBackend
from tests.unit.test_run_queries import START, add_run

STEPS = 260


@pytest.fixture(scope="module")
def database(tmp_path_factory):
    """Store a run with one agent and many tool calls, of which numbers 3 and 250 failed."""
    path = tmp_path_factory.mktemp("large") / "db.sqlite"
    agent = uuid4()
    events = [("run_started", {}), ("step_started", {"name": "bot", "step_kind": "agent"})]
    for number in range(STEPS):
        kind = "tool_failed" if number in (3, 250) else "tool_completed"
        error = {"error": {"type": "ValueError"}, "handled": number == 3}
        events.append((kind, {"name": f"t{number}", "parent_step_id": str(agent)} | error))
    events += [("step_completed", {}), ("run_completed", {})]
    with SQLiteStorageBackend(path) as storage:
        run_id = add_run(storage, status="completed", seconds=1)
        storage.save_events(
            TraceEvent(
                run_id=run_id,
                sequence=sequence,
                event_type=kind,
                timestamp=START,
                step_id=agent if kind.startswith("step") else None,
                payload=payload,
            )
            for sequence, (kind, payload) in enumerate(events, 1)
        )
    return path


@pytest.fixture
def invoke(database):
    def call(*arguments, code=0):
        result = CliRunner().invoke(app, ["--database-url", str(database), *arguments])
        assert result.exit_code == code, result.output
        return result

    return call


@pytest.fixture
def terminal(monkeypatch):
    """Let the output of the commands look like a terminal."""
    monkeypatch.setattr("agentguard.cli._common.is_terminal", lambda: True)


def sequences(result):
    return [int(line.split()[1]) for line in result.stdout.splitlines() if "| Type" in line]


def test_programs_get_everything(invoke) -> None:
    assert sequences(invoke("show-trace", "latest")) == list(range(1, STEPS + 5))
    text = invoke("inspect-run", "latest").stdout
    assert "not shown" not in text
    assert f"Spans ({STEPS + 1}), events ({STEPS + 4}):" in text


def test_terminal_gets_a_part_unless_it_asks_for_all(invoke, terminal) -> None:
    result = invoke("show-trace", "latest")
    assert sequences(result) == list(range(1, 101))
    assert "continue with --after 100" in result.stdout
    assert len(sequences(invoke("show-trace", "latest", "--all"))) == STEPS + 4
    text = invoke("inspect-run", "latest").stdout
    assert "(61 of 261 spans not shown)" in text
    # Failures are named even if their spans are not.
    assert "t250" in text
    assert "not shown" not in invoke("inspect-run", "latest", "--all").stdout
    assert len(json.loads(invoke("show-trace", "latest", "--json").stdout)["events"]) == STEPS + 4


def test_pages_of_events_are_complete(invoke) -> None:
    found, after = [], -1
    while True:
        page = invoke("show-trace", "latest", "--limit", "100", "--after", str(after))
        found += sequences(page)
        if "More events follow" not in page.stdout:
            break
        after = found[-1]
    assert found == list(range(1, STEPS + 5))
    assert "No matching events" in invoke("show-trace", "latest", "--after", "9999").stdout


def test_events_of_a_type_as_json(invoke) -> None:
    arguments = ("show-trace", "latest", "--type", "tool_failed", "--json")
    document = json.loads(invoke(*arguments).stdout)
    assert [event["payload"]["name"] for event in document["events"]] == ["t3", "t250"]
    assert not document["has_more"]
    document = json.loads(invoke(*arguments, "--limit", "1").stdout)
    assert (len(document["events"]), document["has_more"]) == (1, True)


def test_selected_spans(invoke) -> None:
    def tree(*options):
        text = invoke("inspect-run", "latest", *options).stdout
        return text.split("):\n", 1)[1].split("\n\n")[0].splitlines()

    assert [line.split()[1] for line in tree("--failures")[:-1]] == ["bot", "t3", "t250"]
    assert tree("--depth", "1") == ["  agent bot [0.0 ms]", "  (260 of 261 spans not shown)"]
    assert len(tree("--max-spans", "5")) == 6
    # The failure from which the run did not recover would come first; here both did.
    text = invoke("inspect-run", "latest", "--max-spans", "1").stdout
    assert "(1 of 2 failures not shown)" in text


def test_inspect_run_as_json_is_an_export(invoke) -> None:
    text = invoke("inspect-run", "latest", "--json").stdout
    assert len(json.loads(text)["spans"]) == STEPS + 1
    assert read_trace(io.StringIO(text)).events is None
    assert json.loads(invoke("export", "latest", "--no-events").stdout) == json.loads(text)


@pytest.mark.parametrize(
    "arguments",
    [
        ("inspect-run", "latest", "--json", "--failures"),
        ("inspect-run", "latest", "--all", "--max-spans", "3"),
        ("show-trace", "latest", "--all", "--limit", "3"),
        ("show-trace", "latest", "--limit", "0"),
    ],
)
def test_contradictory_options(invoke, arguments) -> None:
    invoke(*arguments, code=2)
