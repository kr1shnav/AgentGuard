"""Run the examples and commands of the observability guides in their order.

All guides use the run which the first example of ``tracing.md`` records.
"""

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import BaseModel

from agentguard.observability import (
    Failure,
    FailureReport,
    ModelMetrics,
    PricingTable,
    RunMetrics,
    Span,
    TokenUsage,
    ToolMetrics,
    TraceIssue,
)
from agentguard.observability.metrics import OperationMetrics, RunCost
from agentguard.storage import RunPage, RunQuery

DOCS = Path(__file__).parents[2] / "docs"
GUIDES = ("tracing.md", "metrics.md", "querying.md", "export.md")
# A block, optionally followed directly by its expected output.
BLOCK = re.compile(r"^```(python|shell|json)\n(.*?)^```$(?:\n+^```text\n(.*?)^```$)?", re.M | re.S)
HEADING = re.compile(r"^#+ (.+)$", re.M)
ENVIRONMENT = {
    **{key: value for key, value in os.environ.items() if not key.startswith("AGENTGUARD_")},
    "AGENTGUARD_DATABASE_URL": "agentguard.sqlite",
    "PYTHONUTF8": "1",
}


def read(guide):
    return (DOCS / guide).read_text(encoding="utf-8")


def blocks(guide):
    text = read(guide)
    for match in BLOCK.finditer(text):
        yield HEADING.findall(text[: match.start()])[-1], *match.groups()


def run(directory, *arguments):
    result = subprocess.run(
        [sys.executable, *arguments],
        cwd=directory,
        env=ENVIRONMENT,
        capture_output=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, f"{arguments}: {result.stderr}"
    return result.stdout


def run_command(directory, line):
    arguments = shlex.split(line, comments=True)[1:]
    return run(directory, "-c", "from agentguard.cli import main; main()", *arguments)


def lines(text):
    return [line.rstrip() for line in text.rstrip().splitlines()]


@pytest.fixture
def directory(tmp_path):
    """A directory with the example run and the example prices."""
    _, language, recording, _ = next(blocks("tracing.md"))
    assert language == "python"
    run(tmp_path, "-c", recording)
    prices = [code for _, kind, code, _ in blocks("metrics.md") if kind == "json"]
    (tmp_path / "prices.json").write_text(prices[0], encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize("guide", GUIDES)
def test_examples_and_commands_print_the_documented_output(guide, directory) -> None:
    examples = list(blocks(guide))
    assert len(examples) == len(re.findall(r"^```(?:python|shell|json)$", read(guide), re.M)) > 0
    if guide == "tracing.md":
        del examples[0]  # Records the run; done by the fixture.
    for section, language, code, expected in examples:
        if language == "json":
            json.loads(code)
        elif language == "python":
            assert expected, f"{section}: the example has no expected output"
            assert lines(run(directory, "-c", code)) == lines(expected), section
        else:
            commands = [line for line in code.splitlines() if line.startswith("agentguard ")]
            outputs = [run_command(directory, line) for line in commands]
            if expected:
                assert len(outputs) == 1, f"{section}: output of several commands"
                assert lines(outputs[0]) == lines(expected), section
    # This fails on Windows if an example left the database open.
    (directory / "agentguard.sqlite").unlink()


def test_example_prices_are_a_valid_table(directory) -> None:
    assert "invented" in PricingTable.from_file(directory / "prices.json").source


def test_readme_commands_run(directory) -> None:
    text = (DOCS.parent / "README.md").read_text(encoding="utf-8")
    commands = re.findall(r"^uv run (agentguard .+)$", text, re.M)
    assert commands
    run_id = re.search(r'RUN_ID = UUID\("(.+?)"\)', read("tracing.md"))[1]
    for command in commands:
        run_command(directory, command.replace("RUN_ID", run_id))


@pytest.mark.parametrize(
    ("guide", "models"),
    [
        ("metrics.md", [RunMetrics, OperationMetrics, ModelMetrics, ToolMetrics, RunCost]),
        ("metrics.md", [TokenUsage]),
        ("querying.md", [RunQuery, RunPage]),
        ("export.md", [Span, TraceIssue, Failure, FailureReport]),
    ],
)
def test_every_field_is_documented(guide, models: list[type[BaseModel]]) -> None:
    text = read(guide)
    names = {
        name for model in models for name in (*model.model_fields, *model.model_computed_fields)
    }
    assert not {name for name in names if f"`{name}`" not in text}


def test_relative_links_and_anchors_exist() -> None:
    problems = []
    for path in (DOCS.parent / "README.md", *DOCS.rglob("*.md")):
        for target in re.findall(r"\]\(([^)\s]+)\)", path.read_text(encoding="utf-8")):
            if "://" in target:
                continue
            name, _, anchor = target.partition("#")
            linked = (path.parent / name).resolve() if name else path
            if not linked.exists() or anchor and anchor not in anchors(linked):
                problems.append(f"{path.name}: {target}")
    assert not problems


def anchors(path):
    text = re.sub(r"^```.*?^```$", "", path.read_text(encoding="utf-8"), flags=re.M | re.S)
    titles = [re.sub(r"\[(.+?)\]\(.+?\)", r"\1", title) for title in HEADING.findall(text)]
    return {re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-") for title in titles}
