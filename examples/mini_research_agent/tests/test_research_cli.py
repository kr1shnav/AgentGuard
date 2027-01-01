import re

import pytest
from src.cli import app
from src.config import DATA
from typer.testing import CliRunner

from agentguard.cli import app as agentguard
from agentguard.storage import create_storage_backend

PRICES = str(DATA / "pricing.json")


@pytest.fixture(autouse=True)
def environment(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AGENTGUARD_DATABASE_URL", str(tmp_path / "runs.sqlite"))
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr("src.config.ENV_FILE", tmp_path / ".env")


def run(*arguments: str, stdin: str | None = None, code: int = 0):
    result = CliRunner().invoke(app, arguments, input=stdin)
    assert result.exit_code == code, result.output
    return result


def test_ask_prints_answer_source_run_id_and_tokens(gemini) -> None:
    gemini.call("read_document", document_id="ai-001")
    gemini.say("In 2017 [ai-001].")
    output = run("ask", "When was the Transformer introduced?", "--pricing", PRICES).stdout
    assert output.startswith("In 2017 [ai-001].\n\nSources:\n- [ai-001] The Transformer")
    assert "Tokens: 200 input, 20 output" in output
    assert "Cost:   0.00011" in output and "https://ai.google.dev" in output
    (run_id,) = re.findall(r"^Run ID: (\S+)$", output, re.M)
    inspected = CliRunner().invoke(agentguard, ["inspect-run", run_id])
    assert inspected.exit_code == 0
    assert "read_document" in inspected.stdout


def test_ask_reports_an_api_error_with_the_run_id(gemini) -> None:
    gemini.fail(404, "NOT_FOUND", "no such model")
    result = run("ask", "x", code=1)
    assert "No answer: This model is not available. Check GEMINI_MODEL." in result.stderr
    assert "Tokens: unavailable" in result.stdout
    assert "Cost" not in result.stdout
    assert re.search(r"^Run ID: \S+$", result.stdout, re.M)


@pytest.mark.parametrize(
    "arguments", [("ask", "x"), ("chat",), ("evaluate",), ("check-regression",)]
)
def test_missing_key_stops_before_the_model_is_created(monkeypatch, arguments) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY")
    monkeypatch.setattr("src.agent.create_model", lambda _: pytest.fail("model was created"))
    assert "Error: GOOGLE_API_KEY is not set." in run(*arguments, code=2).stderr


def test_chat_answers_until_exit(gemini) -> None:
    gemini.say("First.")
    gemini.fail(403, "PERMISSION_DENIED", "denied")
    gemini.say("Third.")
    result = run("chat", stdin="one\n\ntwo\nthree\nexit\nnever asked\n")
    assert "First." in result.stdout and "Third." in result.stdout
    assert "Check GOOGLE_API_KEY" in result.stderr
    assert result.stdout.count("Run ID: ") == 3
    with create_storage_backend() as storage:
        assert len(storage.list_run_ids()) == 3


def test_no_content(gemini, tmp_path) -> None:
    gemini.say("private-answer")
    assert "private-answer" in run("ask", "private-question", "--no-content").stdout
    assert b"private-" not in (tmp_path / "runs.sqlite").read_bytes()


def test_check_regression_and_its_suggested_command(gemini) -> None:
    gemini.answer_all_cases()
    for _ in range(5):
        gemini.say("7097663")
    result = run("check-regression", code=1)
    assert "Passed: 5 of 5" in result.stdout and "Passed: 0 of 5" in result.stdout
    assert "Result: regression" in result.stdout
    (command,) = re.findall(r"^Details: agentguard (.+)$", result.stdout, re.M)
    compared = CliRunner().invoke(agentguard, command.split())
    assert compared.exit_code == 1
    assert "Result: REGRESSION" in compared.stdout


def test_check_regression_without_a_difference(gemini) -> None:
    for _ in range(10):
        gemini.say("7097663")
    assert "Result: no_significant_change" in run("check-regression").stdout


def test_evaluate_exits_with_1_if_a_case_fails(gemini) -> None:
    for _ in range(5):
        gemini.say("7097663")
    result = run("evaluate", "--config", "no-retrieval", code=1)
    assert "FAILED       factual-retrieval" in result.stdout
    assert "tool_called failed" in result.stdout
    assert "choose one of" in run("evaluate", "--config", "x", code=2).stderr
