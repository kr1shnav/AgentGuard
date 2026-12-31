"""Run the examples and commands of the testing and evaluation guides in their order."""

import json
import os
import re
import shlex
import subprocess
import sys

import pytest
from test_observability_docs import DOCS, ENVIRONMENT, HEADING, lines, read

from agentguard.evaluation import Evaluator, ModelJudge, Score, Tolerances
from agentguard.evaluation.evaluators import EVALUATORS
from agentguard.testing import AgentTestCase, AgentTestSuite
from agentguard.testing.assertions import BUILT_IN

pytest.importorskip("langchain_core")

GUIDES = ("testing.md", "evaluators.md", "datasets.md", "regression-testing.md")
BLOCK = re.compile(
    r"(?:^`([\w.]+)`:\n\n)?^```(python|shell|json|jsonl)\n(.*?)^```$(?:\n+^```text\n(.*?)^```$)?",
    re.M | re.S,
)
UUID = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}")
TIME = re.compile(r"\d{4}-\d\d-\d\dT[\d:.]+\+00:00")


def same(text):
    return [TIME.sub("TIME", UUID.sub("ID", line)) for line in lines(text)]


def execute(directory, *arguments, code=0):
    result = subprocess.run(
        [sys.executable, *arguments],
        cwd=directory,
        env={
            **ENVIRONMENT,
            "AGENTGUARD_DATABASE_URL": "support.sqlite",
            "PYTHONPATH": os.pathsep.join([str(directory), *sys.path]),
        },
        capture_output=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert result.returncode == code, f"{arguments}: {result.stdout}{result.stderr}"
    return result.stdout


def command(directory, line, latest):
    code = re.search(r"# exits with (\d)$", line)
    if "EVALUATION_ID" in line:
        line = line.replace("EVALUATION_ID", latest())
    arguments = shlex.split(line, comments=True)[1:]
    script = "from agentguard.cli import main; main()"
    return execute(directory, "-c", script, *arguments, code=int(code[1]) if code else 0)


def test_examples_and_commands_print_the_documented_output(tmp_path) -> None:
    def latest():
        line = "agentguard --database-url support.sqlite list-evaluations --limit 1 --json"
        return json.loads(command(tmp_path, line, None))[0]["info"]["id"]

    for guide in GUIDES:
        text = read(guide)
        examples = list(BLOCK.finditer(text))
        assert len(examples) == len(re.findall(r"^```(?:python|shell|jsonl?)$", text, re.M)) > 0
        for match in examples:
            name, language, code, expected = match.groups()
            section = f"{guide}: {HEADING.findall(text[: match.start()])[-1]}"
            if name:
                (tmp_path / name).write_text(code, encoding="utf-8")
            elif language == "python":
                assert expected, f"{section}: the example has no expected output"
                assert same(execute(tmp_path, "-c", code)) == same(expected), section
            else:
                assert language == "shell", f"{section}: the file has no name"
                outputs = [command(tmp_path, line, latest) for line in code.splitlines()]
                if expected:
                    assert len(outputs) == 1, f"{section}: output of several commands"
                    assert same(outputs[0]) == same(expected), section
    # This fails on Windows if an example left the database open.
    (tmp_path / "support.sqlite").unlink()


def row(guide, first):
    (found,) = re.findall(rf"^\| `{first}` \|.*$", read(guide), re.M)
    return found


@pytest.mark.parametrize("kind", BUILT_IN)
def test_assertions_are_documented(kind) -> None:
    model, text = BUILT_IN[kind], row("testing.md", kind)
    assert f"`{model.__name__}`" in text or kind == "custom"
    names = set(model.model_fields) - {"type", "function"}
    assert not {name for name in names if f"`{name}`" not in text}


@pytest.mark.parametrize("kind", EVALUATORS)
def test_evaluators_are_documented(kind) -> None:
    model, text = EVALUATORS[kind], row("evaluators.md", kind)
    assert f"`{model.__name__}`" in text
    names = set(model.model_fields) - set(Evaluator.model_fields)
    assert not {name for name in names if f"`{name}`" not in text}


@pytest.mark.parametrize(
    ("guide", "names"),
    [
        ("testing.md", {*AgentTestCase.model_fields, *AgentTestSuite.model_fields}),
        ("evaluators.md", {*ModelJudge.model_fields} - {"type"}),
        ("evaluators.md", {*Score.model_fields, *Score.model_computed_fields}),
        ("regression-testing.md", {*Tolerances.model_fields} - {"scores"}),
    ],
)
def test_every_field_is_documented(guide, names) -> None:
    text = read(guide)
    assert not {name for name in names if f"`{name}`" not in text}


def test_guides_are_linked() -> None:
    readme = (DOCS.parent / "README.md").read_text(encoding="utf-8")
    assert not {guide for guide in GUIDES if f"docs/{guide}" not in readme}
    (example,) = re.findall(r"^```json\n(.*?)^```$", readme, re.M | re.S)
    assert len(AgentTestSuite.from_json(example)) == 1
