"""The same test definitions and evaluators applied to agents of each framework."""

from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("agents")

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import HumanMessage

from agentguard.evaluation import (
    AsyncEvaluationRunner,
    Efficiency,
    EvaluationRunner,
    ExactMatch,
    LangChainJudgeModel,
    ModelJudge,
    Reliability,
    SQLiteEvaluationStore,
    ToolSelection,
    Verdict,
    compare_evaluations,
)
from agentguard.integrations.langchain import LangChainAdapter
from agentguard.integrations.langgraph import LangGraphAdapter
from agentguard.integrations.openai_agents import OpenAIAgentsAdapter
from agentguard.storage import AsyncSQLiteStorageBackend
from agentguard.testing import AgentOutput, AgentTestCase, AgentTestSuite, CaseRunner
from agentguard.tracing import AsyncTracingService, TraceRecorder
from tests.integration.test_observability_frameworks import (
    COMPLETE,
    FRAMEWORKS,
    SECRET,
    add,
    build_agent,
    build_graph,
    calls,
    echo,
    fail,
    no_sdk_export,
    traces,
)

__all__ = ["no_sdk_export", "traces"]  # Fixtures.

SUM = AgentTestCase(
    id="sum", input="2+3?", expected_output="five", expected_tools=("add",), tags=("math",)
)
SCRIPT = [calls("add", a=2, b=3), "five"]


def suite(*cases, **fields):
    return AgentTestSuite(name="agent", cases=cases or (SUM,), **fields)


def target(traces, framework, script=SCRIPT, tools=(add, echo), **options):
    """Return a target which records a scripted agent under the given run ID."""

    def run(case, run_id):
        build = build_agent if framework == "openai-agents" else build_graph
        fatal = options.get("fatal", False)
        agent = build(script, tools, fatal)
        config = {key: value for key, value in options.items() if key != "fatal"}
        handle = traces.adapter(framework, **config).observe(agent, run_id=run_id)
        if framework == "openai-agents":
            handle.run_sync(case.input or "go")
        else:
            value = {"messages": [HumanMessage(case.input or "go")]}
            (handle.consume if framework == "langgraph" else handle.invoke)(value)

    return run


def checks(result):
    return {check.check: check.status.value for check in result.checks}


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_one_definition_for_every_framework(traces, framework) -> None:
    result = CaseRunner(traces.storage).run(suite(), target(traces, framework))
    assert result.passed, result.cases[0].checks


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_wrong_answer_and_missing_tool(traces, framework) -> None:
    result = CaseRunner(traces.storage).run(suite(), target(traces, framework, ["six"]))
    found = checks(result.cases[0])
    assert result.cases[0].status == "failed"
    assert found["output_equals"] == "failed"
    # LangGraph updates do not report every tool call, so its absence proves nothing.
    assert found["tool_called"] == ("failed" if framework in COMPLETE else "unavailable")


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_failed_run(traces, framework) -> None:
    run = target(traces, framework, [calls("fail", text="x"), "never"], (fail,), fatal=True)
    expected = AgentTestCase(id="expected", expected_status="failed")
    result = CaseRunner(traces.storage).run(suite(expected, SUM), run)
    assert [case.status for case in result.cases] == ["passed", "failed"]
    assert all(case.target_error for case in result.cases)
    assert checks(result.cases[1])["output_equals"] != "passed"


@pytest.mark.parametrize("framework", COMPLETE)
def test_uncaptured_content_is_unavailable_unless_returned(traces, framework) -> None:
    case = AgentTestCase(id="a", expected_output="five")
    record = target(traces, framework, capture_io=False)
    result = CaseRunner(traces.storage).run(suite(case), record)
    assert result.cases[0].status == "inconclusive"

    def returning(case, run_id):
        record(case, run_id)
        return AgentOutput("five")

    assert CaseRunner(traces.storage).run(suite(case), returning).passed
    assert "five" not in "".join(
        event.model_dump_json()
        for run_id in traces.storage.list_run_ids()
        for event in traces.storage.get_events(run_id)
    )


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_scores(traces, framework) -> None:
    evaluators = [
        ExactMatch(),
        ToolSelection(),
        Reliability(),
        Efficiency(max_tokens=26, max_tool_calls=2),
    ]
    runner = EvaluationRunner(traces.storage, evaluators)
    (case,) = runner.run(suite(), target(traces, framework)).cases
    values = {score.criterion: score.value for score in case.scores}
    complete = {
        "correctness": 1,
        "tool_selection": 1,
        "reliability": 1,
        "tokens": 1,
        "tool_calls": 1,
    }
    if framework in COMPLETE:
        # The script used 11 + 5 + 13 + 2 tokens.
        assert values == {**complete, "tokens": pytest.approx(26 / 31)}
    else:
        assert values == {**dict.fromkeys(complete), "correctness": 1}


def test_agents_and_handoffs(traces) -> None:
    def run(case, run_id):
        expert = build_agent(["deep"], name="Expert")
        last = build_agent(
            [calls("ask", input="q"), "done"], [expert.as_tool("ask", "Ask")], name="Last"
        )
        first = build_agent([calls("transfer_to_last")], name="First", handoffs=[last])
        traces.adapter("openai-agents").observe(first, run_id=run_id).run_sync("x")

    case = AgentTestCase(
        id="a",
        expected_output="done",
        expected_agents=("First", "Last", "Expert"),
        expected_tools=("ask",),
    )
    assert CaseRunner(traces.storage).run(suite(case), run).passed


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_regression_is_found(traces, framework, tmp_path) -> None:
    stable = AgentTestCase(id="stable", input="hi")
    with SQLiteEvaluationStore(tmp_path / "traces.sqlite") as store:
        runner = EvaluationRunner(traces.storage, [ExactMatch()], store=store)
        before = runner.run(suite(SUM, stable), target(traces, framework)).evaluation
        store.set_baseline("main", before.info.id)
        after = runner.run(suite(SUM, stable), target(traces, framework, ["six"])).evaluation
        baseline = store.get_baseline("main")
        result = compare_evaluations(
            baseline,
            store.iter_cases(baseline.info.id),
            after,
            store.iter_cases(after.info.id),
        )
    assert result.verdict is Verdict.REGRESSION
    verdicts = {case.case_id: case.verdict for case in result.cases}
    assert verdicts["sum"] is Verdict.REGRESSION
    assert verdicts.get("stable") is not Verdict.REGRESSION
    # A shorter wrong answer uses fewer tokens, which does not hide the regression.
    tokens = next(metric for metric in result.metrics if metric.name == "total_tokens")
    expected = Verdict.IMPROVEMENT if framework in COMPLETE else Verdict.INCOMPARABLE
    assert tokens.verdict is expected


def test_judge_is_not_recorded_in_the_evaluated_run(traces) -> None:
    answer = '{"score": 5, "explanation": "good"}'
    model = LangChainJudgeModel(FakeListChatModel(responses=[answer]), name="fake")
    judge = ModelJudge(criterion="quality", instructions="Is it right?", model=model)
    runner = EvaluationRunner(traces.storage, [judge], allow_model_calls=True)
    (case,) = runner.run(suite(), target(traces, "langchain")).cases
    (score,) = case.scores
    assert (score.value, score.origin) == (1, "model")
    assert traces.storage.list_run_ids() == (case.result.run_id,)
    events = traces.storage.get_events(case.result.run_id)
    assert not any("explanation" in event.model_dump_json() for event in events)


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_concurrent_asynchronous_agents(framework, tmp_path) -> None:
    adapters = {
        "langgraph": LangGraphAdapter,
        "langchain": LangChainAdapter,
        "openai-agents": OpenAIAgentsAdapter,
    }

    async def main():
        async with AsyncSQLiteStorageBackend(tmp_path / "runs.sqlite") as storage:

            async def run(case, run_id):
                build = build_agent if framework == "openai-agents" else build_graph
                adapter = adapters[framework](AsyncTracingService(storage, TraceRecorder()))
                adapter.start()
                script = [calls("echo", text=case.input), f"it is {case.input}"]
                handle = adapter.observe(build(script, [echo]), run_id=run_id)
                if framework == "openai-agents":
                    await handle.run(case.input)
                    return
                value = {"messages": [HumanMessage(case.input)]}
                await (handle.aconsume if framework == "langgraph" else handle.ainvoke)(value)

            cases = [
                AgentTestCase(
                    id=str(number),
                    input=str(number),
                    expected_output=f"it is {number}",
                    expected_tools=("echo",),
                )
                for number in range(8)
            ]
            runner = AsyncEvaluationRunner(storage, [ExactMatch()], concurrency=4, timeout=30)
            return await runner.run(suite(*cases), run)

    result = asyncio.run(main())
    assert [case.result.case_id for case in result.cases] == [str(n) for n in range(8)]
    assert {case.status.value for case in result.cases} == {"passed"}, result.cases
    assert result.evaluation.summary.scores[0].mean == 1


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_results_without_content(traces, framework, tmp_path) -> None:
    case = AgentTestCase(id="a", input=SECRET, expected_output="other", expected_tools=("echo",))
    script = [calls("echo", text=SECRET), SECRET]
    with SQLiteEvaluationStore(tmp_path / "results.sqlite") as store:
        runner = EvaluationRunner(
            traces.storage, [ExactMatch(threshold=1)], store=store, include_content=False
        )
        result = runner.run(suite(case), target(traces, framework, script))
        stored = [item.model_dump_json() for item in store.iter_cases(result.evaluation.info.id)]
    assert result.cases[0].status == "failed"
    assert SECRET not in "".join(stored) + result.evaluation.model_dump_json()


def test_missing_run_id(traces) -> None:
    result = CaseRunner(traces.storage).run(
        suite(), lambda case, run_id: target(traces, "langchain")(case, uuid4())
    )
    assert result.cases[0].status == "error"
    assert "must pass run_id" in result.cases[0].error
