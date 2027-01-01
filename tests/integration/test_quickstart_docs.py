"""Run the commands of the quickstart, and compare the CLI reference with the app."""

import os
import re
import shlex
import shutil
import subprocess
import sys

import pytest
import typer
from test_observability_docs import DOCS, anchors, read

from agentguard.cli import app

ROOT = DOCS.parent
SHELL = re.compile(
    r"^```shell\n(.*?)^```$(?:\n+(?:^The [^\n]+:\n\n)?^```text\n(.*?)^```$)?", re.M | re.S
)
VARIABLES = (
    (re.compile(r"\b[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}\b"), "ID"),
    (re.compile(r"^(\| )[0-9a-f]{8}(?= \|)"), r"\1ID"),
    (re.compile(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d"), "TIME"),
    (re.compile(r"\b\d+(\.\d+)? m?s\b(?! of)"), "DURATION"),
    (re.compile(r" +"), " "),
)
# The installation needs the network, and the tests already run in an installed environment.
NOT_RUN = {"uv sync"}


def comparable(text):
    """Return the lines without borders, IDs, times, and measured durations."""
    result = []
    for line in text.replace("│", "|").splitlines():
        if re.fullmatch(r"[+|\-─┌┐└┘├┤┬┴┼]+", line.strip()):
            continue
        for pattern, name in VARIABLES:
            line = pattern.sub(name, line)
        result.append(line.rstrip())
    return result


def assert_shown(expected, actual, where):
    """Check that the documented lines are in the output; ``...`` stands for any lines."""
    remaining, skip = comparable(actual), False
    for line in comparable(expected):
        if line == "...":
            skip = True
            continue
        assert line in remaining, f"{where}: {line!r} is not in the output:\n{actual}"
        position = remaining.index(line)
        assert skip or position == 0, f"{where}: lines before {line!r} are missing in the guide"
        remaining, skip = remaining[position + 1 :], False
    assert skip or not remaining, f"{where}: lines at the end are missing in the guide: {remaining}"


def execute(directory, home, line, code=None):
    arguments = shlex.split(line, comments=True)
    assert arguments[:2] in (["uv", "run"],), line
    program = {"python": [], "agentguard": ["-m", "agentguard"]}[arguments[2]]
    environment = {
        key: value for key, value in os.environ.items() if not key.startswith("AGENTGUARD_")
    }
    (variable,) = re.findall(r"^export (\w+)=(\S+)$", read("quickstart.md"), re.M)
    result = subprocess.run(
        [sys.executable, *program, *arguments[3:]],
        cwd=directory,
        env={
            **environment,
            variable[0]: variable[1],
            "HOME": str(home),
            "USERPROFILE": str(home),
            "PYTHONPATH": str(ROOT / "src"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUTF8": "1",
        },
        capture_output=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    if code is None:
        found = re.search(r"# exits with (\d)$", line)
        code = int(found[1]) if found else 0
    assert result.returncode == code, f"{line}: {result.stderr}"
    return result.stdout


def test_quickstart_prints_the_documented_output(tmp_path) -> None:
    home, demo = tmp_path / "home", tmp_path / "demo"
    home.mkdir()
    ignored = shutil.ignore_patterns("agentguard-demo", "*.sqlite", "__pycache__")
    shutil.copytree(ROOT / "examples" / "demo", demo, ignore=ignored)
    text = read("quickstart.md")
    examples = SHELL.findall(text)
    assert sum(bool(expected) for _, expected in examples) == text.count("```text\n")
    commands = 0
    for code, expected in examples:
        lines = [line for line in code.splitlines() if line not in NOT_RUN]
        outputs = [execute(demo, home, line) for line in lines]
        commands += len(outputs)
        if "doctor" in code:  # What is installed differs between environments.
            assert "No problems found." in outputs[0]
        elif expected:
            assert_shown(expected, outputs[-1], lines[-1])
    assert commands >= 9
    assert not list(home.iterdir()), "the default database was used"


def test_demo_guide_is_right(tmp_path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    text = read("demo.md")
    ((command, _),) = SHELL.findall(text)
    (expected,) = re.findall(r"^```text\n(.*?)^```$", text, re.M | re.S)
    output = execute(tmp_path, home, f"uv run {command}")
    assert_shown(expected, output, command)
    run_id = re.search(r"failed, .*\n +Run ID: +(\S+)", output)[1]

    rows = re.findall(r"^\| .+ \| `(agentguard .+?)`(.*) \|$", text, re.M)
    assert len(rows) == 8
    for line, rest in rows:
        code = int("exits with 1" in rest)
        assert execute(tmp_path, home, f"uv run {line}".replace("RUN_ID", run_id), code)
    assert not list(home.iterdir()), "the default database was used"


def test_quickstart_has_the_same_settings_for_both_shells() -> None:
    text = read("quickstart.md")
    (posix,) = re.findall(r"^export (\w+)=(\S+)$", text, re.M)
    (powershell,) = re.findall(r'^\$env:(\w+) = "(.+)"$', text, re.M)
    assert posix == powershell


COMMANDS = typer.main.get_command(app).commands


def sections():
    parts = re.split(r"^#{2,3} (.+)$", read("cli.md"), flags=re.M)
    return {title.strip("`"): body for title, body in zip(parts[1::2], parts[2::2], strict=True)}


def names(parameters):
    """Return the names of the options, without arguments and the help."""
    return {
        name
        for item in parameters
        for name in (*item.opts, *item.secondary_opts)
        if name.startswith("-") and name not in ("--help", "-h")
    }


def missing(wanted, text):
    return {name for name in wanted if not re.search(rf"`{re.escape(name)}[` ]", text)}


@pytest.mark.parametrize("name", COMMANDS)
def test_command_and_its_options_are_documented(name) -> None:
    found = sections()
    assert name in found, "the command has no section"
    text = found[name]
    if "[Filters](#filters)" in text:
        text += found["Filters"]
    parameters = COMMANDS[name].params
    assert not missing(names(parameters), text)
    assert re.search(rf"^agentguard {name}\b", text, re.M), "the command has no example"


def test_reference_has_nothing_that_does_not_exist() -> None:
    main = typer.main.get_command(app)
    found = sections()
    assert not missing({*names(main.params), "--help", "-h"}, found["Global options"])
    known = names(main.params) | {"--help"}
    for command in COMMANDS.values():
        known |= names(command.params)
    for guide in ("cli.md", "demo.md", "quickstart.md", "troubleshooting.md"):
        commands = re.findall(r"^.*agentguard .*$|`-[^`]+`", read(guide), re.M)
        used = {name for text in commands for name in re.findall(r"(?<![\w-])--[a-z][\w-]*", text)}
        assert used <= known | {"--extra", "--output"}, guide
    titles = {title for title in re.findall(r"^### `(.+)`$", read("cli.md"), re.M)}
    assert titles == set(COMMANDS)


def test_guides_are_linked() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for guide in ("quickstart.md", "demo.md", "cli.md", "troubleshooting.md"):
        assert f"(docs/{guide})" in readme


@pytest.mark.parametrize("name", ["CONTRIBUTING.md", "docs/demo.md", "examples/demo/README.md"])
def test_links_of_other_documents_exist(name) -> None:
    path = ROOT / name
    for target in re.findall(r"\]\(([^)\s]+)\)", path.read_text(encoding="utf-8")):
        if "://" not in target:
            file, _, anchor = target.partition("#")
            linked = (path.parent / file).resolve() if file else path
            assert linked.exists() and (not anchor or anchor in anchors(linked)), target
