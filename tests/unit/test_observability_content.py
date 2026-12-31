"""Output and tool calls derived from events of different shapes."""

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from agentguard.core.enums import EventType, RunStatus
from agentguard.core.models import AgentRun, TraceEvent
from agentguard.observability import Recorded, SpanStatus, ToolCallSource, read_run

START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def read(*events, status=RunStatus.COMPLETED, end=None, gap=0, metadata=None):
    """Read a run with the given (type, step, payload) events between start and end."""
    run = AgentRun(agent_name="agent", status=status, metadata=metadata or {})
    steps = {}
    records = [(EventType.RUN_STARTED, None, {}), *events]
    if status is RunStatus.COMPLETED:
        records.append((EventType.RUN_COMPLETED, None, end or {}))
    elif status is RunStatus.FAILED:
        records.append((EventType.RUN_FAILED, None, end or {}))
    return read_run(
        run,
        [
            TraceEvent(
                run_id=run.id,
                step_id=None if step is None else steps.setdefault(step, uuid4()),
                sequence=number + (gap if number > 1 else 0),
                event_type=kind,
                timestamp=START + timedelta(seconds=number),
                payload={
                    key: str(steps.setdefault(value, uuid4())) if key == "parent_step_id" else value
                    for key, value in payload.items()
                },
            )
            for number, (kind, step, payload) in enumerate(records, 1)
        ],
    )[1]


def step(name, output, *inner, kind="step", **payload):
    fields = {"name": name, "step_kind": kind, **payload}
    return [
        (EventType.STEP_STARTED, name, fields),
        *inner,
        (EventType.STEP_COMPLETED, name, {**fields, "output": output}),
    ]


def tool(name, step_id, end=EventType.TOOL_COMPLETED, start=None, **result):
    return [
        (EventType.TOOL_STARTED, step_id, {"name": name, **(start or {})}),
        (end, step_id, {"name": name, **result}),
    ]


def node(name, *messages):
    payload = {"name": name, "step_kind": "node", "update": {name: {"messages": list(messages)}}}
    return EventType.STEP_COMPLETED, None, payload


@pytest.mark.parametrize(
    ("value", "text"),
    [
        ("plain", "plain"),
        ("", ""),
        ({"type": "ai", "content": "message"}, "message"),
        ({"role": "assistant", "content": [{"type": "text", "text": "a"}, "b"]}, "ab"),
        ({"messages": [{"type": "human", "content": "q"}, {"type": "ai", "content": "a"}]}, "a"),
        ({"messages": {"type": "ai", "content": "single"}}, "single"),
        ({"generations": [[{"text": "old"}]]}, "old"),
        ({"generations": [[{"type": "ai", "content": "new"}]]}, "new"),
        (
            [{"type": "reasoning"}, {"type": "message", "content": [{"text": "x"}]}],
            "x",
        ),
        ({"messages": [{"type": "human", "content": "only a question"}]}, None),
        ({"messages": []}, None),
        ({"messages": [{"type": "ai", "content": "a"}, {"type": "remove", "content": ""}]}, None),
        ({"type": "article", "content": "other data"}, None),
        ({"messages": "text"}, None),
        ({"title": "t", "content": "structured output, not a message"}, None),
        ({"type": "ai", "content": [{"type": "image"}]}, None),
        ({"type": "ai", "content": None}, None),
        ({"generations": [[{"text": "a"}], [{"text": "b"}]]}, None),
        ({"answer": 5}, None),
        (["a", "b"], None),
        (5, None),
        (None, None),
    ],
)
def test_text(value, text) -> None:
    assert Recorded(value=value).text == text


def test_output_is_that_of_the_last_root_step() -> None:
    inner = step("inner", "nested", parent_step_id="second")
    content = read(*step("first", "a"), *step("second", "b", *inner))
    assert content.output == Recorded(value="b")


def test_output_prefers_agents_and_the_end_of_the_run() -> None:
    steps = [*step("agent", "answer", kind="agent"), *step("cleanup", "done")]
    assert read(*steps).output.value == "answer"
    assert read(*steps, end={"output": None}).output == Recorded(value=None)


def test_missing_output_is_not_replaced_by_an_earlier_one() -> None:
    last = [
        (EventType.STEP_STARTED, "last", {"name": "last"}),
        (EventType.STEP_COMPLETED, "last", {"name": "last"}),
    ]
    assert read(*step("first", "a"), *last).output is None


@pytest.mark.parametrize("status", [s for s in RunStatus if s is not RunStatus.COMPLETED])
def test_only_completed_runs_have_an_output(status) -> None:
    assert read(*step("step", "partial"), status=status).output is None


def test_interrupted_run_has_no_output() -> None:
    assert read(*step("step", "partial"), end={"interrupted": True}).output is None


def test_run_waiting_for_input_has_no_output() -> None:
    draft = node("model", {"type": "ai", "content": "draft"})
    pause = {"update": {"__interrupt__": [{"value": "ok?"}]}}
    assert read(draft).output.text == "draft"
    assert read(draft, (EventType.CUSTOM, None, pause)).output is None
    failed = {"name": "ask", "control_flow": True, "parent_step_id": "graph"}
    for error, waits in (("GraphInterrupt", True), ("ParentCommand", False)):
        ask = [
            (EventType.STEP_STARTED, "ask", {"name": "ask", "parent_step_id": "graph"}),
            (EventType.STEP_FAILED, "ask", {**failed, "error": {"type": error}}),
        ]
        assert (read(*step("graph", "draft", *ask)).output is None) is waits


def test_null_update_is_not_an_output() -> None:
    event = EventType.STEP_COMPLETED, None, {"name": "a", "update": {"a": None}}
    assert read(event).output is None


def test_a_single_model_or_tool_call_can_be_the_run() -> None:
    call = tool("add", "t", output=5)
    assert read(*call).output.value == 5
    assert read(*call, *tool("add", "u", output=6)).output is None


def test_guardrail_is_not_the_output() -> None:
    content = read(*step("agent", "a", kind="agent"), *step("check", "ok", kind="guardrail"))
    assert content.output.value == "a"


def test_tool_calls_from_spans() -> None:
    content = read(
        *step(
            "agent",
            "done",
            *tool("add", "1", start={"input": {"a": 1}, "agent": "A"}, output={"sum": 1}),
            *tool("find", "2", input='{"q": "x"}', output={"type": "tool", "content": "y"}),
            *tool("bad", "3", end=EventType.TOOL_FAILED, input="not json", output="ignored"),
            (EventType.TOOL_STARTED, "4", {}),
        )
    )
    assert [
        (call.name, call.arguments, call.output, call.status, call.source)
        for call in content.tool_calls
    ] == [
        ("add", Recorded(value={"a": 1}), Recorded(value={"sum": 1}), "completed", "span"),
        ("find", Recorded(value={"q": "x"}), Recorded(value="y"), "completed", "span"),
        ("bad", Recorded(value="not json"), None, "failed", "span"),
        (None, None, None, "incomplete", "span"),
    ]
    assert content.tool_calls[0].agent == "A"
    assert not content.tool_calls_complete  # A completed run cannot leave a call open.


def test_tool_calls_from_messages_of_finished_steps() -> None:
    request = {"type": "ai", "content": "", "tool_calls": [{"id": "1", "args": {"a": 1}}, "bad"]}
    result = {"type": "tool", "name": "add", "tool_call_id": "1", "content": "2"}
    failed = {"type": "tool", "tool_call_id": "2", "content": "secret", "status": "error"}
    content = read(node("model", request), node("tools", result, failed), node("again", result))

    first, second = content.tool_calls
    assert (first.name, first.arguments.value, first.output.value) == ("add", {"a": 1}, "2")
    assert (second.name, second.arguments, second.output) == (None, None, None)
    assert second.status is SpanStatus.FAILED
    assert first.source is ToolCallSource.MESSAGE
    assert not content.tool_calls_complete


def result(name, call_id):
    return {"type": "tool", "name": name, "tool_call_id": call_id, "content": ""}


def test_parallel_calls_are_in_the_order_of_their_requests() -> None:
    requests = [{"id": "1", "name": "slow", "args": {}}, {"id": "2", "name": "fast", "args": {}}]
    content = read(
        node("model", {"type": "ai", "content": "", "tool_calls": requests}),
        node("tools", result("fast", "2")),
        node("tools", result("slow", "1")),
        node("tools", result("other", "3")),
    )
    assert [call.name for call in content.tool_calls] == ["slow", "fast", "other"]


def test_tool_calls_of_earlier_turns_are_not_part_of_the_run() -> None:
    history = [{"type": "human"}, result("old", "1"), {"type": "human"}, result("new", "2")]
    assert [call.name for call in read(node("agent", *history)).tool_calls] == ["new"]


def test_messages_of_observed_steps_do_not_repeat_their_tool_spans() -> None:
    message = {"type": "tool", "name": "add", "tool_call_id": "1", "content": "2"}
    call = tool("add", "t", start={"tool_call_id": "1"}, output="2")
    assert len(read(*step("tools", {"messages": [message]}, *call)).tool_calls) == 1
    assert len(read(*call, node("tools", message)).tool_calls) == 1


def test_update_without_the_node_has_no_output() -> None:
    event = EventType.STEP_COMPLETED, None, {"name": "a", "update": {"b": 1}}
    assert read(event).output is None


def test_tool_calls_are_only_complete_if_nothing_could_be_missed() -> None:
    observed = step("agent", "x")
    assert read(*observed).tool_calls_complete
    assert read(*observed, status=RunStatus.FAILED).tool_calls_complete
    assert not read(*observed, status=RunStatus.RUNNING).tool_calls_complete
    assert not read(*observed, gap=1).tool_calls_complete
    assert not read().tool_calls_complete
    assert not read(node("model")).tool_calls_complete
    assert read(node("model")).is_whole
    assert not read(node("model")).steps_complete


def test_tools_executed_by_the_provider_are_noticed() -> None:
    def respond(kind):
        output = [{"type": kind}]
        call = (EventType.LLM_COMPLETED, "llm", {"parent_step_id": "agent", "output": output})
        return read(*step("agent", "x", call))

    assert respond("function_call").tool_calls_complete
    assert not respond("web_search_call").tool_calls_complete
    assert respond("web_search_call").steps_complete


@pytest.mark.parametrize("key", ["anomaly_count", "failure_count", "incomplete_steps"])
def test_reported_observation_problems_make_the_record_incomplete(key) -> None:
    assert not read(*step("agent", "x"), metadata={"observation": {key: 1}}).is_whole
    assert read(*step("agent", "x"), metadata={"observation": {key: 0}}).is_whole


def test_open_steps_of_a_failed_run_are_expected() -> None:
    metadata = {"observation": {"incomplete_steps": [{}]}}
    assert read(*step("a", "x"), metadata=metadata, status=RunStatus.FAILED).is_whole


def test_agents_observed_through_hooks_can_hide_others() -> None:
    source = {"mechanism": "hook"}
    assert not read(*step("agent", "x", kind="agent", source=source)).is_whole
    model = (EventType.LLM_COMPLETED, "llm", {"parent_step_id": "agent", "source": source})
    assert read(*step("agent", "x", model, kind="agent")).is_whole
