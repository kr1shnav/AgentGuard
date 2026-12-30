"""Run the examples of the OpenAI Agents SDK guide as standalone scripts."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("agents")

GUIDE = Path(__file__).parents[2] / "docs" / "integrations" / "openai-agents.md"
# Deleting an open database fails on Windows, so this also checks that it was closed.
DELETE_DATABASE = '\nimport os\n\nos.remove("agentguard.sqlite")\n'
# A Python block, optionally followed directly by its expected output.
EXAMPLE = re.compile(r"^```python\n(.*?)^```$(?:\n+^```text\n(.*?)^```$)?", re.M | re.S)
HEADING = re.compile(r"^#+ (.+)$", re.M)


def examples():
    text = GUIDE.read_text(encoding="utf-8")
    for match in EXAMPLE.finditer(text):
        section = HEADING.findall(text[: match.start()])[-1]
        yield pytest.param(*match.groups(), id=section.lower().replace(" ", "-"))


EXAMPLES = list(examples())


def test_every_python_block_is_an_example() -> None:
    assert len(EXAMPLES) == GUIDE.read_text(encoding="utf-8").count("```python") > 0


@pytest.mark.parametrize(("code", "expected"), EXAMPLES)
def test_example_prints_the_documented_output(code, expected, tmp_path) -> None:
    assert expected, "the example has no expected output"
    script = tmp_path / "example.py"
    script.write_text(code + DELETE_DATABASE, encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "-X", "utf8", script.name],
        cwd=tmp_path,
        env={key: value for key, value in os.environ.items() if not key.startswith("OPENAI_")},
        capture_output=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    # Without a key, the SDK's exporter would warn that it skips the traces it holds.
    assert "trace export" not in result.stderr
    lines = [line.rstrip() for line in result.stdout.splitlines()]
    assert lines == [line.rstrip() for line in expected.splitlines()]
