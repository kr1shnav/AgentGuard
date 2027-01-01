"""Help pages, and that their examples are valid."""

import re
import subprocess
import sys

import pytest
import typer
from typer.testing import CliRunner

from agentguard import __version__
from agentguard.cli import app
from agentguard.cli._evaluation import COMMANDS, EXAMPLES

GROUP = typer.main.get_command(app)
RUNS = ["list-runs", "show-run", "show-trace", "inspect-run", "metrics", "export", "run-stats"]


def run(*arguments, code=0):
    result = CliRunner().invoke(app, list(arguments), env={"COLUMNS": "200", "NO_COLOR": "1"})
    assert result.exit_code == code, result.output
    return result.output


def test_commands_are_grouped() -> None:
    text = run("--help")
    places = [
        text.index(name)
        for name in (" Runs ", "list-runs  ", " Testing and evaluation ", " Setup ", "doctor  ")
    ]
    assert places == sorted(places)
    assert list(GROUP.commands) == [*RUNS, *COMMANDS, "demo", "doctor"]
    assert run("-h") == text


def test_no_command_shows_the_help_and_is_a_usage_error() -> None:
    assert "list-runs" in run(code=2)
    assert "No such command" in run("list-run", code=2)


def test_version() -> None:
    assert run("--version") == f"agentguard {__version__}\n"
    process = subprocess.run(
        [sys.executable, "-m", "agentguard", "--version"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert process.stdout == f"agentguard {__version__}\n"


@pytest.mark.parametrize("name", list(GROUP.commands))
def test_every_command_has_valid_examples(name) -> None:
    text = run(name, "-h")
    assert text == run(name, "--help")
    command = GROUP.commands[name]
    examples = re.findall(r"^agentguard (.+)$", command.epilog, re.MULTILINE)
    assert examples
    for example in examples:
        assert re.search(rf"^\W*agentguard {re.escape(example)}\W*$", text, re.MULTILINE)
        words = example.split()
        assert words[0] == name
        # Parsing checks the names and values of the options without running anything.
        try:
            command.make_context(name, words[1:], parent=typer.Context(GROUP))
        except typer.BadParameter as error:
            assert "does not exist" in error.message


def test_examples_of_evaluation_commands_are_complete() -> None:
    assert set(EXAMPLES) == set(COMMANDS)
