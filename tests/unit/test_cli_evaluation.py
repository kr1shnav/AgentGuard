"""The commands test, evaluate, compare, and those for stored evaluations."""

import json
import sys
from uuid import uuid4

import pytest
from evaluation_support import llm, record
from typer.testing import CliRunner

from agentguard.cli import app
from agentguard.evaluation import SQLiteEvaluationStore
from agentguard.storage import SQLiteStorageBackend

runner = CliRunner()

AGENT = """
from evaluation_support import llm, record
from agentguard.evaluation import JudgeResponse, ModelJudge
from agentguard.storage import create_storage_backend

ANSWERS = {"sum": "4", "capital": "Paris"}


def save(case, run_id, answer):
    storage = create_storage_backend()
    run, events = record(llm(), output=answer, run_id=run_id)
    storage.save_run(run)
    for event in events:
        storage.save_event(event)
    storage.close()


def good(case, run_id):
    print("noise on standard output")
    save(case, run_id, ANSWERS[case.id])


def bad(case, run_id):
    save(case, run_id, "4" if case.id == "sum" else "private \\x1b[2J[/red]")


async def later(case, run_id):
    good(case, run_id)


def crash(case, run_id):
    raise RuntimeError("the reason")


def leave(case, run_id):
    raise SystemExit(0)


async def leave_later(case, run_id):
    raise SystemExit(0)


class Fake:
    name = "fake"
    calls = 0

    def complete(self, request):
        Fake.calls += 1
        return JudgeResponse(text='{"score": 4, "explanation": "ok"}')


judge = ModelJudge(criterion="quality", instructions="Is it good?", model=Fake())
functions = {"is_short": lambda execution: len(execution.output.text) < 9}
number = 3
"""
CASES = [
    {"id": "sum", "input": "2+2", "expected_output": "4", "tags": ["math"]},
    {"id": "capital", "input": "France?", "expected_output": "Paris"},
]


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A folder with an agent module of an unused name, a suite, and a dataset."""
    name = f"agent_{uuid4().hex}"
    (tmp_path / f"{name}.py").write_text(AGENT)
    (tmp_path / "suite.json").write_text(json.dumps({"name": "facts", "cases": CASES}))
    (tmp_path / "facts.jsonl").write_text("\n".join(map(json.dumps, CASES)))
    scorers = [{"type": "exact_match", "threshold": 1}, {"type": "token_overlap"}]
    (tmp_path / "evaluators.json").write_text(json.dumps({"evaluators": scorers}))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AGENTGUARD_DATABASE_URL", raising=False)
    monkeypatch.delenv("AGENTGUARD_DISABLE_MODEL_CALLS", raising=False)
    yield name
    sys.modules.pop(name, None)


@pytest.fixture
def invoke(project, tmp_path):
    def run(*arguments, code=0):
        arguments = [str(item).replace("agent:", f"{project}:") for item in arguments]
        path = list(sys.path)
        result = runner.invoke(app, ["--database-url", str(tmp_path / "db.sqlite"), *arguments])
        assert result.exit_code == code, (result.output, result.exception)
        assert sys.path == path
        return result

    return run


def evaluate(invoke, target="agent:good", *options):
    arguments = ("facts.jsonl", "--target", target, "--evaluators", "evaluators.json")
    return json.loads(invoke("evaluate", *arguments, "--json", *options).stdout)


@pytest.mark.parametrize("target", ["agent:good", "agent:later"])
def test_test_passes(invoke, target) -> None:
    text = invoke("test", "suite.json", "--target", target).stdout
    assert "PASSED sum (2.000 s)" in text
    assert "2 cases: 2 passed" in text


def test_test_reports_failures(invoke) -> None:
    text = invoke("test", "suite.json", "--target", "agent:bad", code=1).stdout
    assert "FAILED capital" in text and "expected: 'Paris'" in text and "run: " in text
    assert "2 cases: 1 passed, 1 failed" in text
    assert "\x1b" not in text
    hidden = invoke("test", "suite.json", "--target", "agent:bad", "--no-content", code=1).stdout
    assert "output_equals failed" in hidden
    assert "Paris" not in hidden and "private" not in hidden


def test_test_json_is_the_only_standard_output(invoke) -> None:
    result = invoke("test", "facts.jsonl", "--target", "agent:good", "--json")
    document = json.loads(result.stdout)
    assert "noise" in result.stderr
    assert document["suite"] == "facts"
    assert document["summary"]["pass_rate"] == 1
    assert [case["status"] for case in document["cases"]] == ["passed", "passed"]
    assert document["cases"][0]["checks"]


def test_crash_without_a_run_is_an_error(invoke) -> None:
    text = invoke("test", "suite.json", "--target", "agent:crash", code=1).stdout
    assert "ERROR sum" in text and "raised RuntimeError" in text
    assert "RuntimeError: the reason" in text
    hidden = invoke("test", "suite.json", "--target", "agent:crash", "--no-content", code=1)
    assert "the reason" not in hidden.stdout
    assert "2 with errors" in text


@pytest.mark.parametrize("target", ["agent:leave", "agent:leave_later"])
def test_agent_that_exits_is_not_a_success(invoke, tmp_path, target) -> None:
    text = invoke("test", "suite.json", "--target", target, code=1).stdout
    assert "2 with errors" in text and "raised SystemExit" in text
    (tmp_path / "script_without_guard.py").write_text("raise SystemExit(0)")
    for command in ("test", "evaluate"):
        result = invoke(command, "suite.json", "--target", "script_without_guard:run", code=2)
        assert "SystemExit" in result.stderr


@pytest.mark.parametrize("url", [":memory:", "sqlite://", "sqlite:///:memory:"])
def test_in_memory_database_is_refused(project, monkeypatch, url) -> None:
    options = ["test", "suite.json", "--target", f"{project}:good"]
    result = runner.invoke(app, ["--database-url", url, *options])
    assert (result.exit_code, "in-memory" in result.stderr) == (2, True)
    monkeypatch.setenv("AGENTGUARD_DATABASE_URL", url)
    assert runner.invoke(app, options).exit_code == 2


def test_metadata_is_not_rewritten(invoke) -> None:
    values = {"version": "1.10", "commit": "12e4567", "x": "NaN", "n": "[1]", "zero": "007"}
    options = [item for pair in values.items() for item in ("--metadata", "=".join(pair))]
    document = evaluate(invoke, "agent:good", *options, "--metadata", "ok=true")
    assert document["info"]["metadata"] == {**values, "ok": True}


def test_unreadable_database_is_not_a_regression(invoke, tmp_path) -> None:
    (tmp_path / "db.sqlite").write_bytes(b"not a database" * 100)
    invoke("compare", "a", "b", code=2)


def test_selection(invoke) -> None:
    text = invoke("test", "suite.json", "--target", "agent:bad", "--tag", "math").stdout
    assert "1 case: 1 passed" in text
    invoke("test", "suite.json", "--target", "agent:bad", "--case", "capital", code=1)
    result = invoke("test", "suite.json", "--target", "agent:bad", "--case", "x", code=2)
    assert "unknown case IDs: x" in result.stderr
    invoke("test", "suite.json", "--target", "agent:bad", "--tag", "x", code=2)


def test_recorded_runs(invoke, tmp_path) -> None:
    with SQLiteStorageBackend(tmp_path / "db.sqlite") as storage:
        ids = []
        for answer in ("4", "Paris"):
            run, events = record(llm(), output=answer)
            storage.save_run(run)
            for event in events:
                storage.save_event(event)
            ids.append(str(run.id))
    invoke("test", "suite.json", "--run", f"sum={ids[0]}", "--run", f"capital={ids[1]}")
    text = invoke("test", "suite.json", "--run", f"sum={ids[0]}", code=1).stdout
    assert "no run was given for the case" in text
    (tmp_path / "runs.json").write_text(json.dumps({"sum": ids[0], "capital": ids[1]}))
    invoke("test", "suite.json", "--runs", "runs.json", "--concurrency", "2")
    invoke("evaluate", "suite.json", "--runs", "runs.json", "--concurrency", "2")
    for wrong in (["--run", "sum"], ["--run", "sum=x"], ["--run", f"x={ids[0]}"]):
        invoke("test", "suite.json", *wrong, code=2)
    twice = ["--runs", "runs.json", "--run", f"sum={ids[0]}"]
    assert "several runs" in invoke("test", "suite.json", *twice, code=2).stderr
    repeated = f'{{"sum": "{ids[0]}", "sum": "{ids[1]}"}}'
    for content in ("[", "[]", '{"sum": 1}', repeated):
        (tmp_path / "runs.json").write_text(content)
        invoke("test", "suite.json", "--runs", "runs.json", code=2)


def test_custom_functions(invoke, tmp_path) -> None:
    check = {"type": "custom", "name": "is_short"}
    suite = {"name": "s", "cases": CASES, "assertions": [check]}
    (tmp_path / "custom.json").write_text(json.dumps(suite))
    options = ("test", "custom.json", "--target", "agent:good")
    invoke(*options, "--functions", "agent:functions")
    assert "is_short" in invoke(*options, code=2).stderr
    invoke(*options, "--functions", "agent:number", code=2)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ([], "give either --target"),
        (["--target", "agent:good", "--run", f"sum={uuid4()}"], "give either --target"),
        (["--target", "agent"], "must be MODULE:NAME"),
        (["--target", "no_such_module:f"], "ModuleNotFoundError"),
        (["--target", "agent:missing"], "has no missing"),
        (["--target", "agent:number"], "not callable"),
        (["--target", "agent:good", "--concurrency", "2"], "asynchronous target"),
        (["--target", "agent:later", "--timeout", "0"], "must be positive"),
        (["--run", f"sum={uuid4()}", "--timeout", "1"], "needs a target"),
    ],
)
def test_usage_errors(invoke, arguments, message) -> None:
    for command in ("test", "evaluate"):
        result = invoke(command, "suite.json", *arguments, code=2)
        assert message in " ".join(result.stderr.split())


def test_invalid_definitions(invoke, tmp_path) -> None:
    (tmp_path / "wrong.json").write_text('{"name": "s", "cases": [{"id": "a", "inptu": 1}]}')
    result = invoke("test", "wrong.json", "--target", "agent:good", code=2)
    assert "inptu" in result.stderr
    assert "cannot read" in invoke("test", "none.json", "--target", "agent:good", code=2).stderr


def test_evaluate_stores_the_result(invoke, tmp_path) -> None:
    document = evaluate(invoke, "agent:bad", "--metadata", "version=7", "--name", "nightly")
    assert document["is_complete"] and document["info"]["metadata"] == {"version": 7}
    assert document["summary"]["cases"]["failed"] == 1
    evaluation_id = document["info"]["id"]
    shown = json.loads(invoke("show-evaluation", evaluation_id, "--json").stdout)
    assert shown == document
    text = invoke("show-evaluation", evaluation_id, "--failures").stdout
    assert "FAILED capital" in text and "PASSED sum" not in text
    assert "exact_match/correctness: mean 0.5, lowest 0, 2 scored, 1 below the threshold" in text
    assert "Estimated agent cost: unknown" in text
    assert f"Evaluation {evaluation_id} | nightly" in invoke("list-evaluations").stdout


def test_evaluate_without_content(invoke, tmp_path) -> None:
    evaluate(invoke, "agent:bad", "--no-content")
    with SQLiteEvaluationStore(tmp_path / "db.sqlite") as store:
        (evaluation,) = store.list()
        text = "".join(case.model_dump_json() for case in store.iter_cases(evaluation.info.id))
    assert "private" not in text and "Paris" not in text


@pytest.mark.parametrize("target", ["agent:good", "agent:later"])
def test_model_judge_needs_permission(invoke, project, target) -> None:
    options = ("evaluate", "facts.jsonl", "--target", target, "--evaluator", "agent:judge")
    text = invoke(*options).stdout
    assert "model-generated unavailable: model calls are not allowed" in text
    assert sys.modules[project].Fake.calls == 0
    text = invoke(*options, "--allow-model-calls").stdout
    assert "judge/quality, model-generated: 0.75" in text
    assert "Judge model calls: 2, tokens: unknown" in text
    assert sys.modules[project].Fake.calls == 2


def test_evaluator_errors(invoke) -> None:
    options = ("evaluate", "facts.jsonl", "--target", "agent:good")
    invoke(*options, "--evaluator", "agent:number", code=2)
    twice = ("--evaluator", "agent:judge", "--evaluator", "agent:judge")
    assert "several evaluators" in invoke(*options, *twice, code=2).stderr
    invoke(*options, "--evaluators", "suite.json", code=2)


def test_baseline_and_comparison(invoke) -> None:
    good = evaluate(invoke)["info"]["id"]
    bad = evaluate(invoke, "agent:bad")["info"]["id"]
    document = json.loads(invoke("set-baseline", "main", good, "--json").stdout)
    assert document == {"baseline": "main", "evaluation_id": good}
    assert invoke("set-baseline", "main", good).stdout == f"Baseline main is evaluation {good}.\n"
    assert "Baseline main" in invoke("list-evaluations").stdout
    listed = json.loads(invoke("list-evaluations", "--json").stdout)
    assert {item["info"]["id"]: item["baselines"] for item in listed} == {good: ["main"], bad: []}

    text = invoke("compare", "main", bad, code=1).stdout
    assert "pass_rate: 1 -> 0.5, -50.0%, REGRESSION" in text
    assert "capital: REGRESSION: the status changed from passed to failed" in text
    assert "Result: REGRESSION" in text
    document = json.loads(invoke("compare", "main", bad, "--json", code=1).stdout)
    assert document["verdict"] == "regression"
    assert "Result: no significant change" in invoke("compare", "main", good).stdout
    assert "Result: improvement" in invoke("compare", bad, "main").stdout


def test_results_are_written_to_files(invoke, tmp_path) -> None:
    good = evaluate(invoke)["info"]["id"]
    bad = evaluate(invoke, "agent:bad")["info"]["id"]
    path = tmp_path / "result.json"
    for command, code in ((("compare", good, bad), 1), (("show-evaluation", bad), 0)):
        expected = invoke(*command, "--json", code=code).stdout
        text = invoke(*command, code=code).stdout
        result = invoke(*command, "-o", path, code=code)
        assert (result.stdout, result.stderr) == (text, f"Wrote {path}.\n")
        assert path.read_bytes() == expected.encode()

        path.write_text("mine")
        assert "--force" in invoke(*command, "-o", path, code=2).stderr
        assert path.read_text() == "mine"
        assert invoke(*command, "-o", path, "--force", "--json", code=code).stdout == expected
        assert path.read_bytes() == expected.encode()
        path.unlink()
        for other in (tmp_path, tmp_path / "missing" / "result.json", tmp_path / "db.sqlite"):
            invoke(*command, "-o", other, "--force", code=2)
    assert evaluate(invoke)["summary"]["cases"]["total"] == 2  # The database is intact.


def test_comparison_of_different_datasets(invoke, tmp_path) -> None:
    first = evaluate(invoke)["info"]["id"]
    (tmp_path / "facts.jsonl").write_text(json.dumps(CASES[0]))
    second = evaluate(invoke)["info"]["id"]
    text = invoke("compare", first, second, code=3).stdout
    assert "Note: the evaluations used different datasets" in text
    assert "Not everything could be compared" in text
    assert "Compared cases: 1" in invoke("compare", first, second, "--common-cases").stdout


def test_tolerances(invoke) -> None:
    good, bad = (evaluate(invoke, f"agent:{name}")["info"]["id"] for name in ("good", "bad"))
    options = ("--tolerance", "pass_rate=60%", "--tolerance", "token_overlap=1", "--json")
    document = json.loads(invoke("compare", good, bad, *options, code=1).stdout)
    verdicts = {metric["name"]: metric["verdict"] for metric in document["metrics"]}
    assert verdicts["pass_rate"] == "no_significant_change"
    assert verdicts["token_overlap/correctness"] == "no_significant_change"
    assert verdicts["exact_match/correctness"] == "regression"
    for wrong in ("pass_rate", "=1", "pass_rate=x", "pass_rate=-1", "pass_rate=nan", "pas_rate=1"):
        invoke("compare", good, bad, "--tolerance", wrong, code=2)


def test_unknown_evaluations(invoke) -> None:
    good = evaluate(invoke)["info"]["id"]
    for name in ("none", str(uuid4())):
        invoke("show-evaluation", name, code=2)
        invoke("compare", good, name, code=2)
        invoke("set-baseline", "main", name, code=2)
    invoke("set-baseline", " ", good, code=2)


def test_empty_list(invoke) -> None:
    assert "No evaluations found." in invoke("list-evaluations").stdout
