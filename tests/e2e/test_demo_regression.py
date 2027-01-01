"""Finding a regression of the demo, with the commands and with ``check_regression.py``."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from agentguard.config import StorageConfig
from agentguard.evaluation import Comparison, create_evaluation_store
from agentguard.storage import create_storage_backend

ROOT = Path(__file__).parents[2]
DEMO = ROOT / "examples" / "demo"
CLI = "from agentguard.cli import main; main()"
WORSE = {"pass_rate", "phrase_coverage/completeness", "tool_selection/tool_selection"}


def execute(base: Path, cwd: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    """Run Python with an empty home directory and a default database that must stay unused."""
    home = base / "home"
    home.mkdir(exist_ok=True)
    environment = {
        **os.environ,
        "HOME": str(home),
        "USERPROFILE": str(home),
        "PYTHONPATH": str(ROOT / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONIOENCODING": "ascii",  # The strictest console.
        "AGENTGUARD_DATABASE_URL": str(home / "default.sqlite"),
    }
    return subprocess.run(
        [sys.executable, *arguments],
        cwd=cwd,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )


def files(directory: Path) -> set[str]:
    return {
        path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()
    }


def verdicts(comparison: dict) -> dict[str, str]:
    # Durations are left out, because they depend on the computer.
    return {
        metric["name"]: metric["verdict"]
        for metric in comparison["metrics"]
        if metric["name"] != "duration_seconds"
    }


def check_is_regression(comparison: dict) -> None:
    assert comparison["verdict"] == "regression"
    assert comparison["is_conclusive"]
    assert comparison["compared_cases"] == 3
    found = verdicts(comparison)
    assert {name for name, verdict in found.items() if verdict == "regression"} == WORSE
    assert found["total_tokens"] == "improvement"
    cases = {case["case_id"]: case["verdict"] for case in comparison["cases"]}
    assert cases == {"guided-tours": "regression", "mirror-width": "regression"}


def test_commands_find_the_regression(tmp_path: Path) -> None:
    before = files(DEMO)

    def agentguard(code: int, *arguments: str) -> str:
        database = str(tmp_path / "suite.sqlite")
        result = execute(tmp_path, DEMO, "-c", CLI, "--database-url", database, *arguments)
        assert result.returncode == code, result.stderr
        # Comparing an evaluation with itself gives a note.
        assert result.stderr == "" or arguments == ("compare", "main", "main")
        return result.stdout

    def evaluate(target: str) -> dict:
        options = ("--evaluators", "evaluators.json", "--pricing", "pricing.json", "--json")
        target = f"research_assistant:{target}"
        return json.loads(agentguard(0, "evaluate", "suite.json", "--target", target, *options))

    old = evaluate("run")
    assert old["info"]["id"] in agentguard(0, "set-baseline", "main", "latest")
    new = evaluate("run_v2")
    assert (old["summary"]["cases"]["passed"], new["summary"]["cases"]["passed"]) == (3, 1)

    comparison = json.loads(agentguard(1, "compare", "main", "latest", "--json"))
    assert comparison["baseline"]["id"] == old["info"]["id"]
    assert comparison["current"]["id"] == new["info"]["id"]
    check_is_regression(comparison)

    assert "Result: no significant change" in agentguard(0, "compare", "main", "main")
    assert files(DEMO) == before
    assert files(tmp_path) == {"suite.sqlite"}


def check_regression(base: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return execute(base, base, str(DEMO / "check_regression.py"), *arguments)


def test_script_finds_the_regression_and_accepts_an_unchanged_version(tmp_path: Path) -> None:
    base = tmp_path / "with space #1"
    base.mkdir()
    before = files(DEMO)
    result = check_regression(base)
    assert result.returncode == 1, result.stderr
    assert result.stderr == ""
    assert "Result: regression" in result.stdout
    assert "Case mirror-width: regression" in result.stdout
    assert files(DEMO) == before
    output = base / "agentguard-regression"
    written = {
        "agentguard-regression/regression.json",
        "agentguard-regression/regression.sqlite",
    }
    assert files(base) == written

    text = (output / "regression.json").read_text(encoding="utf-8")
    comparison = Comparison.model_validate_json(text)
    check_is_regression(json.loads(text))
    config = StorageConfig(output / "regression.sqlite")
    with create_evaluation_store(config) as store:
        assert store.get_baseline("main").info.id == comparison.baseline.id
        assert store.list(limit=1)[0].info.id == comparison.current.id
    with create_storage_backend(config) as storage:
        assert len(storage.list_run_ids()) == 6

    # The second check uses the directory of the first one.
    result = check_regression(base, "--candidate", "run")
    assert result.returncode == 0, result.stdout + result.stderr
    comparison = json.loads((output / "regression.json").read_text(encoding="utf-8"))
    assert set(verdicts(comparison).values()) == {"no_significant_change"}
    assert comparison["cases"] == []
    assert files(base) == written


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("--candidate", "run_v3"), "invalid choice"),
        (("--output", "foreign"), "other files"),
        (("--output", "foreign/regression.json"), "not a directory"),
        (("--output", "broken"), "failed to open the database"),
    ],
)
def test_script_refuses_wrong_usage(tmp_path: Path, arguments, message: str) -> None:
    # The names are those of the script, but it did not create these files.
    contents = {"foreign/regression.json": "mine", "broken/regression.sqlite": "no database" * 9}
    for name, text in contents.items():
        (tmp_path / name).parent.mkdir()
        (tmp_path / name).write_text(text, encoding="utf-8")
    result = check_regression(tmp_path, *arguments)
    assert result.returncode == 2
    assert message in result.stderr
    assert "Traceback" not in result.stderr
    assert files(tmp_path) == set(contents)
    for name, text in contents.items():
        assert (tmp_path / name).read_text(encoding="utf-8") == text
