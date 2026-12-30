"""Run the examples of the guides on asynchronous persistence and reliability.

Each example is a complete script. Tables of options are compared with the code.
"""

import dataclasses
import importlib.util
import inspect
import re

import pytest
from test_observability_docs import blocks, lines, read, run

from agentguard.storage import AsyncSQLiteStorageBackend, RetryPolicy, StorageStats

GUIDES = ("async-persistence.md", "reliability.md")
FRAMEWORKS = ("agents", "langchain_core", "langgraph")
EXAMPLES = [
    pytest.param(code, expected, id=f"{guide}-{section}".lower().replace(" ", "-"))
    for guide in GUIDES
    for section, _, code, expected in blocks(guide)
]


@pytest.mark.parametrize(("code", "expected"), EXAMPLES)
def test_example_prints_the_documented_output(code, expected, tmp_path) -> None:
    for name in FRAMEWORKS:
        if f"\nfrom {name}" in code and importlib.util.find_spec(name) is None:
            pytest.skip(f"{name} is not installed")
    assert expected, "the example has no expected output"
    assert lines(run(tmp_path, "-c", code)) == lines(expected)
    # This fails on Windows if the example left the database open.
    for path in tmp_path.rglob("*.sqlite"):
        path.unlink()


@pytest.mark.parametrize("guide", GUIDES)
def test_every_block_is_an_example(guide) -> None:
    languages = re.findall(r"^```(\w+)$", read(guide), re.M)
    assert set(languages) == {"python", "text"}
    assert languages.count("python") == len(list(blocks(guide))) > 0


def rows(guide, heading):
    """Return the cells of the rows of the table that starts with ``heading``."""
    pattern = rf"^\| {re.escape(heading)} \|.*\n\|[- |]+\n((?:\|.*\n)+)"
    table = re.search(pattern, read(guide), re.M)[1].splitlines()
    return [[cell.strip().strip("`") for cell in line.split("|")[1:-1]] for line in table]


def defaults(function):
    return {
        name: parameter.default
        for name, parameter in inspect.signature(function).parameters.items()
        if name != "database"
    }


@pytest.mark.parametrize(
    ("guide", "heading", "documented"),
    [
        ("async-persistence.md", "Option", AsyncSQLiteStorageBackend),
        ("reliability.md", "Field of `RetryPolicy`", RetryPolicy),
    ],
)
def test_options_and_defaults_are_those_of_the_code(guide, heading, documented) -> None:
    table = {name: eval(default) for name, default, _ in rows(guide, heading)}
    assert table == defaults(documented)


def test_statistics_are_documented() -> None:
    fields = [field.name for field in dataclasses.fields(StorageStats)]
    assert [name for name, _ in rows("async-persistence.md", "Field")] == fields


def test_documented_time_until_failure_follows_from_the_defaults() -> None:
    policy, timeout = RetryPolicy(), defaults(AsyncSQLiteStorageBackend)["busy_timeout"]
    delays = list(policy.delays())
    waiting = policy.max_attempts * timeout
    text = read("reliability.md")
    formula = " + ".join(f"{delay:.1f}" for delay in delays)
    assert f"{policy.max_attempts} attempts x {timeout} s + delays of {formula} s" in text
    assert f"= {waiting + sum(delays):.1f} s" in text
    assert f"the sum is {2 * waiting + sum(delays):.1f} seconds" in text
