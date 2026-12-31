"""Definitions of cases and suites, and the errors for malformed ones."""

import json

import pytest
from evaluation_support import execution, tool
from pydantic import ValidationError

from agentguard.core import AgentGuardError
from agentguard.testing import AgentTestCase, AgentTestSuite, DefinitionError
from agentguard.testing.assertions import MaxTokens, NoFailures, OutputContains

FULL = {
    "schema_version": 1,
    "name": "support",
    "version": "3",
    "description": "Refunds",
    "assertions": [{"type": "no_failures", "allow_recovered": True}],
    "config": {"model": "small", "seed": 1},
    "metadata": {"owner": "qa"},
    "cases": [
        {
            "id": "refund/simple",
            "name": "Simple refund",
            "description": "d",
            "input": {"order": 1},
            "expected_output": "Refunded",
            "output_match": "contains",
            "expected_status": "completed",
            "expected_tools": ["lookup", "refund"],
            "expected_agents": ["Billing"],
            "expected_steps": ["answer"],
            "reference_phrases": ["order 1"],
            "assertions": [
                {"type": "tool_called", "name": "refund", "times": 1, "arguments": {"id": 1}},
                {"type": "max_cost", "amount": "0.10", "currency": "USD"},
            ],
            "config": {"seed": 2},
            "tags": ["smoke"],
            "metadata": {"ticket": 5},
        },
        {"id": "other"},
    ],
}


def problems(definition, **options):
    text = definition if isinstance(definition, (str, bytes)) else json.dumps(definition)
    with pytest.raises(DefinitionError) as caught:
        AgentTestSuite.from_json(text, source="suite.json", **options)
    assert str(caught.value).startswith("suite.json: ")
    return caught.value.problems


def suite_of(**case):
    return {"name": "s", "cases": [{"id": "a", **case}]}


def test_complete_definition_survives_json() -> None:
    suite = AgentTestSuite.from_json(json.dumps(FULL))
    assert AgentTestSuite.from_json(suite.model_dump_json()) == suite
    assert suite.model_dump(mode="json", exclude_unset=True)["cases"][0]["input"] == {"order": 1}
    assert [check.type for check in suite.cases[0].checks()] == [
        "run_status",
        "output_contains",
        "tool_called",
        "tool_called",
        "agent_executed",
        "step_executed",
        "tool_called",
        "max_cost",
    ]


def test_iteration_applies_the_defaults_of_the_suite() -> None:
    suite = AgentTestSuite.from_json(json.dumps(FULL))
    first, second = suite
    assert first.config == {"model": "small", "seed": 2}
    assert second.config == {"model": "small", "seed": 1}
    assert first.assertions[0] == second.assertions[0] == NoFailures(allow_recovered=True)
    assert len(first.assertions) == 3
    assert suite.cases[1].assertions == ()
    assert len(suite) == 2


def test_minimal_case_checks_the_status() -> None:
    (check,) = AgentTestCase(id="a").checks()
    assert check.check(execution()).status == "passed"


def test_expected_null_is_an_expectation() -> None:
    case = AgentTestCase(id="a", expected_output=None)
    assert [check.type for check in case.checks()] == ["run_status", "output_equals"]
    restored = AgentTestCase.model_validate_json(case.model_dump_json())
    assert restored.has_expected_output
    without = AgentTestCase.model_validate_json(AgentTestCase(id="a").model_dump_json())
    assert not without.has_expected_output
    assert case.fingerprint == restored.fingerprint != without.fingerprint


def test_reference_output_is_not_checked() -> None:
    case = AgentTestCase(id="a", expected_output="x", output_match="reference")
    assert [check.type for check in case.checks()] == ["run_status"]


def test_fingerprint_covers_what_influences_results() -> None:
    base = AgentTestCase(id="a", input="x")
    same = base.model_copy(update={"name": "n", "description": "d", "tags": ("t",)})
    assert same.fingerprint == base.fingerprint
    for change in (
        {"input": "y"},
        {"config": {"a": 1}},
        {"metadata": {"a": 1}},
        {"assertions": (MaxTokens(limit=1),)},
        {"reference_phrases": ("p",)},
        {"expected_tools": ("t",)},
    ):
        assert base.model_copy(update=change).fingerprint != base.fingerprint


def test_custom_functions_are_supplied_by_name() -> None:
    def uses(run, name):
        return name in [call.name for call in run.content.tool_calls]

    assertion = {"type": "custom", "name": "uses", "params": {"name": "add"}}
    text = json.dumps(suite_of(assertions=[assertion]))
    (case,) = AgentTestSuite.from_json(text, functions={"uses": uses})
    assert case.assertions[0].check(execution(tool("add"))).status == "passed"
    assert problems(text) == ["cases.0.assertions.0: no assertion function 'uses' was supplied"]


@pytest.mark.parametrize(
    ("definition", "expected"),
    [
        ("{", "not JSON: Expecting property name enclosed in double quotes at line 1, column 2"),
        (b"\xff\xfe", "not UTF-8"),
        ('{"name": "a", "name": "b"}', "not usable JSON: the key 'name' occurs twice in one"),
        ("[]", "definition: Input should be a valid dictionary"),
        ({"cases": [{"id": "a"}]}, "name: Field required"),
        ({"name": "s"}, "cases: Field required"),
        ({"name": "s", "cases": []}, "definition: there must be at least one case"),
        ({"name": "s", "cases": [{"id": "a"}, {"id": "a"}]}, "duplicate case ID 'a'"),
        ({**suite_of(), "schema_version": 2}, "schema_version: Input should be 1"),
        ({**suite_of(), "casess": []}, "casess: Extra inputs are not permitted"),
        (suite_of(expect_output="x"), "cases.0.expect_output: Extra inputs are not permitted"),
        (suite_of(id=""), "cases.0.id: must be 1 to 200 printable characters"),
        (suite_of(id="a\n"), "cases.0.id: must be 1 to 200 printable characters"),
        (suite_of(output_match="contains"), "cases.0: output_match needs an expected_output"),
        (
            suite_of(output_match="contains", expected_output=5),
            "cases.0: output_match 'contains' needs a text",
        ),
        (suite_of(expected_status="running"), "must be a final status"),
        (suite_of(expected_status="ok"), "cases.0.expected_status: Input should be"),
        (suite_of(input=float("nan")), "cases.0.input: must be a JSON value without NaN"),
        (suite_of(assertions=["x"]), "cases.0.assertions.0: must be an object with a type"),
        (suite_of(assertions=[{}]), "cases.0.assertions.0: unknown assertion type None; known are"),
        (suite_of(assertions=[{"type": ["x"]}]), "cases.0.assertions.0: unknown assertion type"),
        (
            suite_of(assertions=[{"type": "max_tokens", "limit": "many"}]),
            "cases.0.assertions.0.limit: Input should be a valid integer",
        ),
        (
            suite_of(assertions=[{"type": "output_matches", "pattern": "("}]),
            "cases.0.assertions.0.pattern: not a regular expression",
        ),
    ],
)
def test_malformed_definitions(definition, expected) -> None:
    assert any(expected in problem for problem in problems(definition))


def test_all_mistakes_are_reported_without_quoting_the_input() -> None:
    definition = {
        "name": "s",
        "cases": [{"id": 5, "tags": "secret"}, {"id": "b", "config": "secret"}],
    }
    found = problems(definition)
    assert [problem.split(":")[0] for problem in found] == [
        "cases.0.id",
        "cases.0.tags",
        "cases.1.config",
    ]
    assert "secret" not in str(found)


def test_deep_nesting_is_a_definition_error() -> None:
    assert problems("[" * 200_000)
    assert problems('{"name": "s", "cases": [{"id": "a", "input": ' + "[" * 5000 + "]" * 5000)


def test_files(tmp_path) -> None:
    path = tmp_path / "suite.json"
    path.write_bytes(b"\xef\xbb\xbf" + json.dumps(suite_of(input="é")).encode())
    assert AgentTestSuite.from_file(path).cases[0].input == "é"
    path.write_text("{}")
    with pytest.raises(AgentGuardError, match="suite.json"):
        AgentTestSuite.from_file(path)
    with pytest.raises(FileNotFoundError):
        AgentTestSuite.from_file(tmp_path / "missing.json")


def test_python_definitions_are_validated_and_immutable() -> None:
    suite = AgentTestSuite(
        name="s", cases=[AgentTestCase(id="a", assertions=[OutputContains(texts="x")])]
    )
    with pytest.raises(ValidationError):
        suite.name = "other"
    with pytest.raises(ValidationError):
        AgentTestCase(id="a", input=object())


def test_select() -> None:
    suite = AgentTestSuite.from_json(json.dumps(FULL))
    assert [case.id for case in suite.select(ids=("other",))] == ["other"]
    assert [case.id for case in suite.select(tags=("smoke", "x"))] == ["refund/simple"]
    assert len(suite.select(ids=("other",), tags=("smoke",))) == 2
    with pytest.raises(ValueError, match="unknown case IDs: nope"):
        suite.select(ids=("nope",))
    with pytest.raises(ValueError, match="no case"):
        suite.select(tags=("nope",))
