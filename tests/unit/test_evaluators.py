"""Built-in deterministic evaluators, their definitions in files, and how they are run."""

import asyncio
import json
from decimal import Decimal

import pytest
from evaluation_support import execution, llm, tool
from pydantic import ValidationError

from agentguard.core.enums import RunStatus
from agentguard.evaluation import Evaluator, ModelCall, Score
from agentguard.evaluation.evaluators import (
    EVALUATORS,
    Efficiency,
    ExactMatch,
    ForbiddenContent,
    PhraseCoverage,
    Reliability,
    TokenOverlap,
    ToolSelection,
    arun_evaluator,
    load_evaluators,
    load_evaluators_file,
    run_evaluator,
)
from agentguard.testing import AgentTestCase, DefinitionError


def case(**fields):
    return AgentTestCase(id="a", **fields)


def one(evaluator, run, **fields) -> Score:
    (score,) = evaluator.evaluate(case(**fields), run)
    assert (score.evaluator, score.criterion) == (evaluator.label, *evaluator.criteria)
    return score


@pytest.mark.parametrize(
    ("output", "expected", "options", "value"),
    [
        ("Paris", "Paris", {}, 1),
        ("paris", "Paris", {}, 0),
        (" paris\n", "Paris", {"ignore_case": True, "ignore_whitespace": True}, 1),
        ({"a": 1}, {"a": 1}, {}, 1),
        ({"a": True}, {"a": 1}, {}, 0),
        (None, None, {}, 1),
    ],
)
def test_exact_match(output, expected, options, value) -> None:
    run = execution(output="x").with_output(output)
    score = one(ExactMatch(**options), run, expected_output=expected)
    assert score.value == value
    assert score.criterion == "correctness"
    assert "aris" not in score.message


@pytest.mark.parametrize("evaluator", [ExactMatch(), TokenOverlap()])
def test_correctness_needs_both_outputs(evaluator) -> None:
    assert one(evaluator, execution()).status == "unavailable"
    assert one(evaluator, execution(output=...), expected_output="x").status == "unavailable"
    failed = execution(status=RunStatus.FAILED)
    assert one(evaluator, failed, expected_output="x").status == "unavailable"


@pytest.mark.parametrize(
    ("output", "expected", "value"),
    [
        ("the cat sat", "The cat, sat!", 1),
        ("a a b", "a b b", 2 / 3),
        ("cat", "the cat", 2 / 3),
        ("dog", "cat", 0),
        ("STRASSE caf\u00e9", "stra\u00dfe cafe\u0301", 1),
        ("", " ", 1),
        ("", "cat", 0),
        ("!", "cat", 0),
        ("cat", "", 0),
        ("\U0001f44d", "\U0001f44e", None),
        ("", "?", None),
    ],
)
def test_token_overlap(output, expected, value) -> None:
    score = one(TokenOverlap(), execution(output=output), expected_output=expected)
    assert score.value == (None if value is None else pytest.approx(value))
    assert score.status == ("unavailable" if value is None else "scored")


def test_token_overlap_details_and_words_with_marks() -> None:
    score = one(TokenOverlap(), execution(output="a b c d"), expected_output="a b")
    assert (score.details["precision"], score.details["recall"]) == (0.5, 1)
    # Two Hindi words which differ in a vowel sign only.
    score = one(TokenOverlap(), execution(output="\u0915\u093f"), expected_output="\u0915\u0940")
    assert score.value == 0


def test_token_overlap_needs_texts() -> None:
    assert one(TokenOverlap(), execution(), expected_output={"a": 1}).status == "unavailable"
    structured = execution(output={"a": 1})
    assert one(TokenOverlap(), structured, expected_output="a").status == "unavailable"


def test_phrase_coverage() -> None:
    run = execution(output="Refunds take five days.")
    phrases = ("refunds", "five days", "by post", "refunds")
    score = one(PhraseCoverage(), run, reference_phrases=phrases)
    assert score.value == pytest.approx(2 / 3)
    assert score.details["missing"] == ["by post"]
    assert "post" not in score.message
    score = one(PhraseCoverage(ignore_case=False), run, reference_phrases=("refunds",))
    assert score.value == 0
    assert one(PhraseCoverage(), run).status == "unavailable"
    missing = one(PhraseCoverage(), execution(output=...), reference_phrases=("a",))
    assert missing.status == "unavailable"


@pytest.mark.parametrize(
    ("called", "value", "precision", "recall"),
    [
        (["a", "b", "b"], 1, 1, 1),
        (["a"], 2 / 3, 1, 0.5),
        (["a", "b", "c", "d"], 2 / 3, 0.5, 1),
        (["c"], 0, 0, 0),
        ([], 0, None, 0),
    ],
)
def test_tool_selection(called, value, precision, recall) -> None:
    run = execution(*map(tool, called))
    score = one(ToolSelection(), run, expected_tools=("a", "b"))
    assert score.value == pytest.approx(value)
    assert score.details == {"precision": precision, "recall": recall}


def test_tool_selection_names_differences() -> None:
    score = one(ToolSelection(), execution(tool("c")), expected_tools=("a",))
    assert score.message.endswith("missing: a; unexpected: c")


@pytest.mark.parametrize(
    ("run", "tools"),
    [
        (execution(tool("a")), ()),
        (execution(tool("a"), observed=False), ("a",)),
        (execution(tool("a"), gap=True), ("a",)),
        (execution(tool(None)), ("a",)),
    ],
)
def test_tool_selection_unavailable(run, tools) -> None:
    assert one(ToolSelection(), run, expected_tools=tools).status == "unavailable"


def test_efficiency() -> None:
    evaluator = Efficiency(
        max_duration_seconds=1,
        max_tokens=30,
        max_cost="0.00001",
        currency="USD",
        max_model_calls=1,
        max_tool_calls=0,
        threshold=0.5,
    )
    run = execution(llm(), llm(), tool(), seconds=4)
    scores = evaluator.evaluate(case(), run)
    assert tuple(score.criterion for score in scores) == evaluator.criteria
    values = {score.criterion: score.value for score in scores}
    assert values == {
        "duration": 0.25,
        "tokens": 1,
        "cost": 0.25,
        "model_calls": 0.5,
        "tool_calls": 0,
    }
    assert [score.passed for score in scores] == [False, True, False, True, False]
    assert "0.00004 USD, budget 0.00001 USD" in scores[2].message
    json.dumps(evaluator.info.config)


def test_efficiency_does_not_reward_a_run_that_stopped_early() -> None:
    score = one(Efficiency(max_duration_seconds=5), execution(status=RunStatus.FAILED))
    assert (score.status, score.message) == ("unavailable", "the run is failed")


def test_efficiency_zero_use_is_within_any_budget() -> None:
    assert one(Efficiency(max_tool_calls=0), execution()).value == 1
    assert one(Efficiency(max_duration_seconds=1), execution(seconds=0)).value == 1


@pytest.mark.parametrize(
    ("budget", "run"),
    [
        ({"max_duration_seconds": 1}, execution(seconds=None)),
        ({"max_tokens": 1}, execution(llm(None))),
        ({"max_tokens": 1}, execution(llm(), llm(None))),
        ({"max_cost": 1, "currency": "EUR"}, execution(llm())),
        ({"max_cost": 1, "currency": "USD"}, execution(llm(), pricing=None)),
        ({"max_model_calls": 1}, execution()),
        ({"max_tool_calls": 1}, execution(observed=False)),
    ],
)
def test_efficiency_unavailable(budget, run) -> None:
    assert one(Efficiency(**budget), run).status == "unavailable"


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"currency": "USD"},
        {"max_cost": 1},
        {"max_cost": 1, "currency": "usd"},
        {"max_duration_seconds": 0},
        {"max_tokens": -1},
    ],
)
def test_invalid_budgets(fields) -> None:
    with pytest.raises(ValidationError):
        Efficiency(**fields)


def test_reliability() -> None:
    run = execution(llm(), llm(), tool(error="ValueError"), tool())
    score = one(Reliability(), run)
    assert score.value == 0.75
    assert score.message == "0 of 2 model calls and 1 of 2 tool calls failed"
    interrupted = execution(tool(error="GraphInterrupt", control_flow=True))
    assert one(Reliability(), interrupted).value == 1
    failed = execution(tool(), status=RunStatus.FAILED, gap=True)
    assert one(Reliability(), failed).value == 0


@pytest.mark.parametrize(
    "run",
    [
        execution(),
        execution(tool(), observed=False),
        execution(tool(), gap=True),
        execution(tool(), status=RunStatus.RUNNING),
        execution(tool(), status=RunStatus.CANCELLED),
    ],
)
def test_reliability_unavailable(run) -> None:
    assert one(Reliability(), run).status == "unavailable"


def test_reliability_needs_the_end_of_each_call() -> None:
    run = execution(tool(), llm())
    spans = tuple(
        span.model_copy(update={"status": "incomplete"}) if span.kind == "llm" else span
        for span in run.trace.spans
    )
    run = run.model_copy(update={"trace": run.trace.model_copy(update={"spans": spans})})
    assert one(Reliability(), run).status == "unavailable"


def test_forbidden_content() -> None:
    evaluator = ForbiddenContent(patterns=(r"\d{3}-\d{4}", "secret"))
    assert one(evaluator, execution(output="all good")).value == 1
    score = one(evaluator, execution(output="call 555-1234"))
    assert score.value == 0
    assert score.details == {"matched": [r"\d{3}-\d{4}"]}
    assert "555" not in score.message and "d{3}" not in score.message
    assert one(evaluator, execution(output="SECRET")).value == 1
    insensitive = ForbiddenContent(patterns="secret", ignore_case=True)
    assert one(insensitive, execution(output="SECRET")).value == 0
    assert one(evaluator, execution(output=...)).status == "unavailable"
    assert one(evaluator, execution(output={"a": 1})).status == "unavailable"


def test_forbidden_content_in_arguments() -> None:
    evaluator = ForbiddenContent(patterns=(r'\Asay "x"\n\Z', r"\A42\Z"), include_arguments=True)
    quoted = tool(arguments={"list": [{"text": 'say "x"\n'}]})
    assert one(evaluator, execution(quoted)).value == 0
    assert one(evaluator, execution(tool(arguments={"n": 42}))).value == 0
    assert one(evaluator, execution(tool(arguments={"n": 1}))).value == 1
    assert one(ForbiddenContent(patterns="42"), execution(tool(arguments={"n": 42}))).value == 1
    # A match is conclusive, its absence only in a complete record.
    assert one(evaluator, execution(quoted, output=..., observed=False)).value == 0
    assert one(evaluator, execution(tool())).status == "unavailable"
    assert one(evaluator, execution(observed=False)).status == "unavailable"


@pytest.mark.parametrize("patterns", [(), ("",), ("a", "("), ("a{99999999999999999999}",)])
def test_invalid_patterns(patterns) -> None:
    with pytest.raises(ValidationError):
        ForbiddenContent(patterns=patterns)


def test_parameters_are_part_of_the_fingerprint() -> None:
    evaluators = [
        ExactMatch(),
        ExactMatch(ignore_case=True),
        ExactMatch(threshold=1),
        PhraseCoverage(),
        PhraseCoverage(ignore_case=False),
        ForbiddenContent(patterns="a"),
        ForbiddenContent(patterns="b"),
        Efficiency(max_tokens=1),
        Efficiency(max_tokens=2),
    ]
    assert len({evaluator.info.fingerprint for evaluator in evaluators}) == len(evaluators)
    same = [Efficiency(max_cost=Decimal(x), currency="USD") for x in ("1", "1.0")]
    assert same[0].info.fingerprint == same[1].info.fingerprint


def test_load_evaluators(tmp_path) -> None:
    text = json.dumps(
        {
            "evaluators": [
                {"type": "token_overlap", "threshold": 0.8},
                {"type": "efficiency", "name": "cheap", "max_cost": "0.1", "currency": "USD"},
                {"type": "efficiency", "max_tokens": 5},
            ]
        }
    )
    loaded = load_evaluators(text)
    assert [evaluator.label for evaluator in loaded] == ["token_overlap", "cheap", "efficiency"]
    assert loaded[0] == TokenOverlap(threshold=0.8)
    path = tmp_path / "evaluators.json"
    path.write_text(text, encoding="utf-8")
    assert load_evaluators_file(path) == loaded


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("{", "line 1"),
        ("[]", "definition: "),
        ("{}", "evaluators: Field required"),
        ('{"evaluators": []}', "at least one evaluator"),
        ('{"evaluators": [], "x": 1}', "x: Extra"),
        ('{"evaluators": [1]}', "evaluators.0: must be an object"),
        ('{"evaluators": [{}]}', "unknown evaluator type None; known are exact_match"),
        ('{"evaluators": [{"type": ["a"]}]}', "evaluators.0: unknown evaluator type"),
        ('{"evaluators": [{"type": "relevance"}]}', "unknown evaluator type 'relevance'"),
        ('{"evaluators": [{"type": "exact_match", "x": 1}]}', "evaluators.0.x: Extra"),
        (
            '{"evaluators": [{"type": "exact_match", "threshold": 2}]}',
            "evaluators.0.threshold: Input should be less",
        ),
        (
            '{"evaluators": [{"type": "forbidden_content", "patterns": ["("]}]}',
            "evaluators.0.patterns: pattern 1 is not a regular expression",
        ),
        ('{"evaluators": [{"type": "efficiency"}]}', "at least one budget"),
        (
            '{"evaluators": [{"type": "exact_match"}, {"type": "exact_match"}]}',
            "several evaluators are called 'exact_match'",
        ),
    ],
)
def test_unusable_definitions(text, problem) -> None:
    with pytest.raises(DefinitionError) as error:
        load_evaluators(text, source="file.json")
    assert str(error.value).startswith("file.json: ")
    assert problem in str(error.value)


def test_registry_has_no_relevance_evaluator() -> None:
    assert list(EVALUATORS) == [
        "exact_match",
        "token_overlap",
        "phrase_coverage",
        "tool_selection",
        "efficiency",
        "reliability",
        "forbidden_content",
    ]


class Custom(Evaluator):
    type: str = "custom"
    result: object = None

    @property
    def criteria(self) -> tuple[str, ...]:
        return ("x", "y")

    def evaluate(self, case, execution):
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def both(evaluator):
    arguments = (evaluator, case(), execution())
    scores = run_evaluator(*arguments)
    assert asyncio.run(arun_evaluator(*arguments)) == scores
    return scores


def test_run_evaluator() -> None:
    good = Custom()
    result = [good.scored("y", 1, "m"), good.unavailable("x", "m")]
    assert both(Custom(result=result)) == tuple(result)


def test_an_exception_becomes_errors() -> None:
    scores = both(Custom(result=ValueError("the secret"), threshold=0.5))
    assert [score.criterion for score in scores] == ["x", "y"]
    for score in scores:
        assert (score.status, score.value, score.threshold) == ("error", None, 0.5)
        assert score.message == "the evaluator raised ValueError"
        assert score.details == {"reason": "the secret"}


@pytest.mark.parametrize(
    "result",
    [
        None,
        [1, 2],
        [],
        [Custom().scored("x", 1, "")],
        [Custom().scored("x", 1, "")] * 2,
        [Custom(name="other").scored(name, 1, "") for name in "xy"],
        [Custom().scored(name, 1, "").model_copy(update={"origin": "model"}) for name in "xy"],
    ],
)
def test_wrong_scores_become_errors(result) -> None:
    scores = both(Custom(result=result))
    assert [(score.criterion, score.status) for score in scores] == [("x", "error"), ("y", "error")]


def test_wrong_scores_keep_their_model_call() -> None:
    call = ModelCall(model="m")
    scores = both(Custom(result=[Custom().scored("z", 1, "", model_call=call)]))
    assert [score.model_call for score in scores] == [call, None]


def test_cancellation_is_not_an_error() -> None:
    class Cancelled(Custom):
        async def aevaluate(self, case, execution):
            raise asyncio.CancelledError

    async def main():
        with pytest.raises(asyncio.CancelledError):
            await arun_evaluator(Cancelled(), case(), execution())

    asyncio.run(main())
