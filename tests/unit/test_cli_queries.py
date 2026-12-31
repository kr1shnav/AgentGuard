import json
from datetime import datetime, timedelta, timezone

import pytest
from typer.testing import CliRunner

from agentguard.cli import app
from agentguard.core import AgentRun, EventType, RunStatus, TraceEvent
from agentguard.storage import SQLiteStorageBackend

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
runner = CliRunner()


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "runs.sqlite"
    with SQLiteStorageBackend(path) as storage:
        for number, (name, status) in enumerate(
            [("alpha", "completed"), ("beta", "failed"), ("[red]\x1b[31m", "completed")]
        ):
            run = AgentRun(
                agent_name=name,
                status=RunStatus(status),
                started_at=T0 + timedelta(days=number),
                finished_at=T0 + timedelta(days=number, seconds=10**number),
                metadata={"framework": "f" if number else "g", "n": number, "text": str(number)},
            )
            storage.save_run(run)
            payload = {"name": f"tool-{number}"}
            for sequence, kind in enumerate((EventType.TOOL_STARTED, EventType.TOOL_COMPLETED), 1):
                storage.save_event(
                    TraceEvent(
                        run_id=run.id,
                        sequence=sequence,
                        event_type=kind,
                        timestamp=T0,
                        payload=payload,
                    )
                )
    return path


def invoke(database, *arguments):
    return runner.invoke(app, ["--database-url", str(database), "list-runs", *arguments])


def names(database, *arguments) -> list[str]:
    result = invoke(database, *arguments, "--json")
    assert result.exit_code == 0, result.output
    return [run["agent_name"][:5] for run in json.loads(result.stdout)["runs"]]


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ([], ["[red]", "beta", "alpha"]),
        (["--ascending"], ["alpha", "beta", "[red]"]),
        (["--status", "failed"], ["beta"]),
        (["--status", "failed", "--status", "completed", "--limit", "1"], ["[red]"]),
        (["--framework", "g"], ["alpha"]),
        (["--agent", "alpha"], ["alpha"]),
        (["--agent-contains", "ET"], ["beta"]),
        (["--since", "2026-01-02"], ["[red]", "beta"]),
        (["--until", "2026-01-02T01:00:00+01:00"], ["alpha"]),
        (["--min-duration", "5", "--max-duration", "50"], ["beta"]),
        (["--failures"], ["beta"]),
        (["--no-failures", "--sort", "agent_name", "--ascending"], ["[red]", "alpha"]),
        (["--tool", "tool-1"], ["beta"]),
        (["--model", "m"], []),
        (["--metadata", "n=1"], ["beta"]),
        (["--metadata", 'text="1"', "--metadata", "framework=f"], ["beta"]),
        (["--metadata", "text=1"], []),
        (["--offset", "2"], ["alpha"]),
    ],
)
def test_filters(database, arguments, expected) -> None:
    assert names(database, *arguments) == expected


def test_text_output_shows_the_page_and_no_control_characters(database) -> None:
    result = invoke(database, "--limit", "2")
    assert result.exit_code == 0
    lines = result.stdout.splitlines()
    assert "| Agent [red]\ufffd[31m |" in lines[0].replace("?", "\ufffd")
    assert "| Agent beta | Status failed | Started 2026-01-02T00:00:00+00:00" in lines[1]
    assert lines[2] == "Runs 1-2 of 3"
    assert "No matching runs found." in invoke(database, "--agent", "x").stdout
    assert "No matching runs on this page." in invoke(database, "--offset", "9").stdout


def test_json_output_describes_the_page(database) -> None:
    page = json.loads(invoke(database, "--json", "--limit", "1").stdout)
    assert (page["total"], page["limit"], page["offset"], page["has_more"]) == (3, 1, 0, True)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--since", "yesterday"], "invalid date"),
        (["--metadata", "novalue"], "KEY=VALUE"),
        (["--limit", "0"], "limit"),
        (["--min-duration", "2", "--max-duration", "1"], "min_duration cannot exceed"),
        (["--agent", ""], "agent_name"),
    ],
)
def test_invalid_filters_are_explained(database, arguments, message) -> None:
    result = invoke(database, *arguments)
    assert result.exit_code == 2
    assert message in " ".join(result.stderr.split())


def test_errors_do_not_interpret_markup(database) -> None:
    result = invoke(database, "--since", "[/red]")
    assert result.exit_code == 2 and "[/red]" in result.stderr


def test_table(database) -> None:
    result = invoke(database, "--table", "--limit", "2")
    assert result.exit_code == 0
    assert "\x1b" not in result.stdout
    run_id = json.loads(invoke(database, "--json", "--agent", "beta").stdout)["runs"][0]["id"]
    row = next(line for line in result.stdout.splitlines() if "beta" in line)
    assert run_id[:8] in row and run_id not in row
    assert "2026-01-02" in row and "10.000 s" in row
    assert result.stdout.splitlines()[-1] == "Runs 1-2 of 3"
    assert invoke(database, "--table", "--json").exit_code == 2


def stats(database, *arguments):
    result = runner.invoke(app, ["--database-url", str(database), "run-stats", *arguments])
    assert result.exit_code == 0, result.output
    return result.stdout


def test_run_stats(database, tmp_path) -> None:
    lines = stats(database, "--by", "framework").splitlines()
    assert lines[:4] == [
        "Runs: 3",
        "Status: 2 completed, 1 failed",
        "Success rate: 66.7%",
        "Duration: mean 37.000 s, shortest 1.000 s, longest 100.000 s",
    ]
    assert lines[6:] == [
        "  f: 2 runs, success rate 50.0%, mean duration 55.000 s",
        "  g: 1 run, success rate 100.0%, mean duration 1.000 s",
    ]
    assert "  2026-01-02: 1 run, success rate 0.0%" in stats(database, "--by", "day")
    assert stats(database, "--tool", "tool-1").startswith("Runs: 1\n")
    assert stats(tmp_path / "missing.sqlite") == "Runs: 0\n"


def test_run_stats_as_json(database) -> None:
    with SQLiteStorageBackend(database) as storage:
        storage.save_run(AgentRun(agent_name="new"))
    document = json.loads(stats(database, "--json"))
    assert document["total"] == 4
    assert document["duration"]["known"] == 3
    assert document["days"][-1]["day"] is None
    unknown = next(item for item in document["frameworks"] if item["framework"] is None)
    assert (unknown["success_rate"], unknown["duration"]["mean_seconds"]) == (None, None)
