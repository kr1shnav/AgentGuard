"""Adversarial tests of observed SDK runs.

Tests named ``test_defect_*`` describe required behaviour which the adapter did
not have when they were written.
"""

import asyncio
import copy
import gc
import threading
import weakref
from collections import Counter
from contextlib import aclosing
from dataclasses import fields
from uuid import uuid4

import pytest

from agentguard.core.enums import EventType, RunStatus
from agentguard.integrations.openai_agents import (
    OpenAIAgentsAdapter,
    OpenAIAgentsObservationError,
)
from agentguard.storage import SQLiteStorageBackend
from agentguard.tracing import TraceRecorder, TracingService

pytest.importorskip("agents")

from agents import (
    Agent,
    GuardrailFunctionOutput,
    InputGuardrail,
    InputGuardrailTripwireTriggered,
    ModelBehaviorError,
    ModelSettings,
    OutputGuardrailTripwireTriggered,
    RunConfig,
    RunHooks,
    Runner,
    custom_span,
    function_tool,
    get_trace_processors,
    output_guardrail,
    set_trace_processors,
    set_tracing_disabled,
    trace,
)
from agents.retry import ModelRetrySettings
from agents.testing import ModelStep, ScriptedModel, assistant_message, function_call
from agents.tracing import get_trace_provider, set_trace_provider
from agents.tracing.provider import DefaultTraceProvider

from agentguard.integrations.openai_agents.capture import _CAPTURES

LIFECYCLE = {
    EventType.RUN_STARTED: None,
    EventType.RUN_COMPLETED: RunStatus.COMPLETED,
    EventType.RUN_FAILED: RunStatus.FAILED,
}
RUN_TYPES = [str(kind) for kind in LIFECYCLE]
STARTS = {str(EventType.STEP_STARTED), str(EventType.LLM_STARTED), str(EventType.TOOL_STARTED)}


@pytest.fixture(autouse=True)
def isolated_tracing():
    """Use a provider without exporters, and check that observations leave nothing behind."""
    before = get_trace_provider()
    set_trace_provider(DefaultTraceProvider())
    yield
    left = get_trace_processors()
    set_trace_provider(before)
    assert left == ()
    assert _CAPTURES.get() == ()


@pytest.fixture
def service():
    with SQLiteStorageBackend() as backend:
        yield TracingService(backend, TraceRecorder())


def say(text="done"):
    return [assistant_message(text)]


def call(name, arguments=None, call_id="c1"):
    return function_call(name, arguments or {}, call_id=call_id)


def make_agent(*steps, name="Helper", **options):
    return Agent(name=name, model=ScriptedModel(steps or (say(),), emit_traces=True), **options)


def calling(tool, *, name="Helper", **options):
    """Return an agent which calls ``tool`` once and then answers."""
    return make_agent([call(tool.name)], say(), name=name, tools=[tool], **options)


def observe(service, agent, **config):
    adapter = OpenAIAgentsAdapter(service)
    adapter.start(config=config)
    run_id = uuid4()
    return adapter.observe(agent, run_id=run_id), run_id


async def consume(stream):
    return [event async for event in stream.stream_events()]


async def settle():
    """Wait for every other task, including the finalizers of abandoned generators."""
    while others := asyncio.all_tasks() - {asyncio.current_task()}:
        await asyncio.wait(others)


def check(service, run_id, status):
    """Return the step events of an ended run after checking the trace invariants."""
    run = service.get_run(run_id)
    events = service.get_events(run_id)
    assert run.status is status
    assert [event.sequence for event in events] == list(range(1, len(events) + 1))
    assert events[0].event_type == EventType.RUN_STARTED
    ends = [event for event in events[1:] if event.event_type in RUN_TYPES]
    if status is RunStatus.CANCELLED:
        assert ends == []
    else:
        assert ends == [events[-1]]
        assert LIFECYCLE[EventType(ends[0].event_type)] is status

    steps = [event for event in events if event.event_type not in RUN_TYPES]
    starts, ended = {}, set()
    for event in steps:
        parent = event.payload["parent_step_id"]
        assert parent is None or parent in starts, f"unknown parent of {event}"
        key = str(event.step_id)
        if event.event_type in STARTS:
            assert key not in starts, f"started twice: {event}"
            starts[key] = event
            continue
        assert key not in ended, f"ended twice: {event}"
        ended.add(key)
        if key not in starts:
            # A hook reports a handoff as a single moment.
            assert event.payload["step_kind"] == "handoff"
            assert event.payload["source"]["mechanism"] == "hook"
            continue
        assert event.payload["step_kind"] == starts[key].payload["step_kind"]
        assert event.payload["parent_step_id"] == starts[key].payload["parent_step_id"]
    incomplete = run.metadata["observation"]["incomplete_steps"]
    open_steps = [key for key in starts if key not in ended]
    assert Counter(step["step_id"] for step in incomplete) == Counter(open_steps)
    return steps


def shape(steps):
    return [(event.event_type, event.payload["name"]) for event in steps]


def incomplete_kinds(service, run_id):
    steps = service.get_run(run_id).metadata["observation"]["incomplete_steps"]
    return [step["step_kind"] for step in steps]


def of(steps, event_type, name=None):
    return [
        event
        for event in steps
        if event.event_type == event_type and name in (None, event.payload["name"])
    ]


def guard(verdict, *, before=None):
    async def check_input(context, agent, items):
        if before is not None:
            await before()
        return GuardrailFunctionOutput(output_info=None, tripwire_triggered=verdict)

    return check_input


@function_tool
def ping() -> str:
    return "pong"


# Concurrency and nesting


@pytest.mark.parametrize("shared_trace", [False, True])
def test_gathered_runs_of_one_agent_are_isolated(service, shared_trace) -> None:
    count = 8
    barrier = asyncio.Barrier(count)

    @function_tool
    async def echo(word: str) -> str:
        await barrier.wait()
        return word

    def respond(model_call):
        # The whole conversation is in the input, so one shared model serves all runs.
        items = model_call.input
        if isinstance(items, str) or len(items) == 1:
            word = items if isinstance(items, str) else items[0]["content"]
            return [call("echo", {"word": word})]
        return say(items[-1]["output"])

    agent = make_agent(*[ModelStep.respond(respond)] * (2 * count), tools=[echo])

    async def main():
        handles = [observe(service, agent) for _ in range(count)]
        runs = (handle.run(f"word-{i}") for i, (handle, _) in enumerate(handles))
        if shared_trace:
            with trace("outer"):
                results = await asyncio.gather(*runs)
        else:
            results = await asyncio.gather(*runs)
        return handles, results

    handles, results = asyncio.run(main())
    traces = set()
    for i, ((_, run_id), result) in enumerate(zip(handles, results, strict=True)):
        assert result.final_output == f"word-{i}"
        steps = check(service, run_id, RunStatus.COMPLETED)
        assert len(steps) == 8
        (tool,) = of(steps, "tool_completed")
        assert tool.payload["output"] == f"word-{i}"
        traces |= {event.payload["source"]["trace_id"] for event in steps}
    assert len(traces) == (1 if shared_trace else count)


def test_simultaneous_threads_are_isolated(service) -> None:
    count = 6
    barrier = threading.Barrier(count, timeout=30)
    outcomes = [None] * count

    def work(i):
        @function_tool
        def meet() -> str:
            barrier.wait()
            return f"thread-{i}"

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            handle, run_id = observe(service, calling(meet, name=f"agent-{i}"))
            outcomes[i] = (handle.run_sync("x"), handle, run_id)
        finally:
            loop.close()

    threads = [threading.Thread(target=work, args=(i,)) for i in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    for i, (_, handle, run_id) in enumerate(outcomes):
        steps = check(service, run_id, RunStatus.COMPLETED)
        assert of(steps, "tool_completed")[0].payload["output"] == f"thread-{i}"
        assert {e.payload["name"] for e in of(steps, "step_started")} == {f"agent-{i}"}
        assert (handle.failures, handle.anomaly_count, handle.late_event_count) == ((), 0, 0)


@pytest.mark.parametrize("inner_fails", [False, True])
def test_observed_run_inside_a_tool_of_an_observed_run(service, inner_fails) -> None:
    step = ModelStep.raise_error(ValueError("inner")) if inner_fails else say("inner")
    inner, inner_id = observe(service, make_agent(step, name="Inner"))

    @function_tool
    async def delegate() -> str:
        return (await inner.run("y")).final_output

    outer, outer_id = observe(service, calling(delegate, name="Outer"))
    assert asyncio.run(outer.run("x")).final_output == "done"

    inner_steps = check(service, inner_id, RunStatus.FAILED if inner_fails else RunStatus.COMPLETED)
    outer_steps = check(service, outer_id, RunStatus.COMPLETED)
    assert {e.payload["name"] for e in of(inner_steps, "step_started")} == {"Inner"}
    # The outer observation still sees the nested run, below the tool.
    (nested,) = of(outer_steps, "step_started", "Inner")
    (tool,) = of(outer_steps, "tool_started")
    assert nested.payload["parent_step_id"] == str(tool.step_id)
    assert bool(of(outer_steps, "tool_failed")) is inner_fails


def test_unobserved_run_next_to_an_observed_run_is_ignored(service) -> None:
    async def main():
        together = asyncio.Barrier(2)

        @function_tool
        async def meet() -> str:
            await together.wait()
            return "met"

        handle, run_id = observe(service, calling(meet, name="Seen"))
        other = Runner.run(calling(meet, name="Unseen"), "x")
        with trace("outer"):
            await asyncio.gather(handle.run("x"), other)
        return run_id

    steps = check(service, asyncio.run(main()), RunStatus.COMPLETED)
    assert {e.payload["name"] for e in of(steps, "step_started")} == {"Seen"}
    assert len(of(steps, "tool_started")) == 1


# Streams


@pytest.mark.parametrize("end", ["answer", "error", "max_turns"])
def test_plainly_abandoned_stream_ends_with_the_execution(service, end) -> None:
    @function_tool(failure_error_function=None)
    def work() -> str:
        if end == "error":
            raise ValueError("broken")
        return "ok"

    handle, run_id = observe(service, calling(work))

    async def abandon(stream):
        async for _ in stream.stream_events():
            break

    async def main():
        await abandon(handle.run_streamed("x", max_turns=1 if end == "max_turns" else 5))
        assert handle.active
        gc.collect()
        await settle()

    asyncio.run(main())
    # MaxTurnsExceeded is reported to the consumer only; see the design document.
    status = {
        "answer": RunStatus.COMPLETED,
        "error": RunStatus.FAILED,
        "max_turns": RunStatus.CANCELLED,
    }[end]
    check(service, run_id, status)
    assert not handle.active


def test_consumer_error_abandons_the_stream(service) -> None:
    handle, run_id = observe(service, calling(ping))

    async def main():
        with pytest.raises(ValueError, match="consumer"):
            async for _ in handle.run_streamed("x").stream_events():
                raise ValueError("consumer")
        gc.collect()
        await settle()

    asyncio.run(main())
    assert len(check(service, run_id, RunStatus.COMPLETED)) == 8


def test_defect_loop_ending_with_an_abandoned_stream_cancels_the_run(service) -> None:
    """D6: the ending loop closes the SDK's iterator, too (fails on SDK 0.28 only)."""

    async def main():
        started = asyncio.Event()

        @function_tool
        async def wait() -> str:
            started.set()
            await asyncio.Event().wait()

        handle, run_id = observe(service, calling(wait))
        events = handle.run_streamed("x").stream_events()
        await anext(events)
        await started.wait()
        return handle, run_id, events

    handle, run_id, _ = asyncio.run(main())
    assert not handle.active
    check(service, run_id, RunStatus.CANCELLED)


@pytest.mark.parametrize("phase", ["model", "tool"])
def test_cancelled_consumer_cancels_the_run(service, phase) -> None:
    async def main():
        started = asyncio.Event()

        async def block(*_):
            started.set()
            await asyncio.Event().wait()

        @function_tool
        async def wait() -> str:
            await block()

        agent = calling(wait) if phase == "tool" else make_agent(ModelStep.respond(block))
        handle, run_id = observe(service, agent)
        consumer = asyncio.create_task(consume(handle.run_streamed("x")))
        await started.wait()
        consumer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await consumer
        assert not handle.active
        await settle()
        return run_id

    run_id = asyncio.run(main())
    check(service, run_id, RunStatus.CANCELLED)
    assert ("tool" if phase == "tool" else "llm") in incomplete_kinds(service, run_id)


def test_close_during_a_stream_leaves_the_stream_working(service) -> None:
    async def main():
        started, release = asyncio.Event(), asyncio.Event()

        @function_tool
        async def wait() -> str:
            started.set()
            await release.wait()
            return "ok"

        handle, run_id = observe(service, calling(wait))
        stream = handle.run_streamed("x")
        consumer = asyncio.create_task(consume(stream))
        await started.wait()
        handle.close()
        stored = service.get_events(run_id)
        release.set()
        assert await consumer
        assert stream.result.final_output == "done"
        assert service.get_events(run_id) == stored
        return handle, run_id

    handle, run_id = asyncio.run(main())
    check(service, run_id, RunStatus.CANCELLED)
    assert incomplete_kinds(service, run_id) == ["agent", "tool"]
    assert handle.late_event_count > 0


def test_stream_cancelled_before_iteration(service) -> None:
    handle, run_id = observe(service, make_agent())

    async def main():
        stream = handle.run_streamed("x")
        stream.result.cancel()
        assert await consume(stream) == []

    asyncio.run(main())
    assert check(service, run_id, RunStatus.CANCELLED) == []


def test_stream_iterated_by_several_tasks(service) -> None:
    handle, run_id = observe(service, calling(ping))

    async def main():
        stream = handle.run_streamed("x")
        async with aclosing(stream.stream_events()) as events:
            count = 0
            while True:
                try:
                    # Each step runs in a task, and so in a context, of its own.
                    await asyncio.create_task(anext(events))
                except StopAsyncIteration:
                    break
                count += 1
        assert count
        assert await consume(stream) == []  # A second iteration changes nothing.

    asyncio.run(main())
    assert len(check(service, run_id, RunStatus.COMPLETED)) == 8


def test_retained_iterator_keeps_the_run_active_until_it_is_closed(service) -> None:
    """The SDK pauses after a turn while an abandoned iterator is still referenced."""
    handle, run_id = observe(service, calling(ping))

    async def main():
        stream = handle.run_streamed("x")
        events = stream.stream_events()
        await anext(events)
        assert handle.active
        await events.aclose()
        await settle()

    asyncio.run(main())
    assert len(check(service, run_id, RunStatus.COMPLETED)) == 8


@pytest.mark.parametrize("trips", [False, True])
def test_defect_stream_stopped_during_the_output_guardrail_has_no_answer(service, trips) -> None:
    """D1: ``on_agent_end`` precedes the guardrail, so it does not prove an answer."""
    streams = []

    @output_guardrail
    async def stopped(*_):
        streams[0].result.cancel()
        await asyncio.sleep(0)
        return GuardrailFunctionOutput(output_info=None, tripwire_triggered=trips)

    handle, run_id = observe(service, make_agent(output_guardrails=[stopped]))

    async def main():
        streams.append(handle.run_streamed("x"))
        await consume(streams[0])
        assert streams[0].result.final_output is None

    asyncio.run(main())
    check(service, run_id, RunStatus.CANCELLED)


def test_defect_guardrail_trip_of_an_abandoned_stream_is_not_a_success(service) -> None:
    """D2: a trip after the answer is on ``input_guardrail_results``, not on the task."""

    async def main():
        async def answered():
            while stream.result.final_output is None:
                await asyncio.sleep(0)

        rail = InputGuardrail(guard(True, before=answered), name="late")
        handle, run_id = observe(service, make_agent(input_guardrails=[rail]))
        stream = handle.run_streamed("x")
        async with aclosing(stream.stream_events()) as events:
            await anext(events)
        await settle()
        (verdict,) = stream.result.input_guardrail_results
        assert verdict.output.tripwire_triggered
        return run_id

    run_id = asyncio.run(main())
    assert service.get_run(run_id).status is RunStatus.FAILED


# Cancelled tools


def test_tool_cleaning_up_after_cancellation_does_not_change_the_trace(service) -> None:
    async def main():
        started, release, cleaned = asyncio.Event(), asyncio.Event(), asyncio.Event()

        @function_tool
        async def stubborn() -> str:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                with custom_span("cleanup"):
                    await release.wait()
                cleaned.set()

        handle, run_id = observe(service, calling(stubborn))
        task = asyncio.create_task(handle.run("x"))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not cleaned.is_set()
        stored = service.get_events(run_id)
        release.set()
        await settle()
        assert cleaned.is_set()
        assert service.get_events(run_id) == stored
        return run_id

    run_id = asyncio.run(main())
    check(service, run_id, RunStatus.CANCELLED)
    assert "tool" in incomplete_kinds(service, run_id)


def test_sync_tool_running_on_after_cancellation_does_not_change_the_trace(service) -> None:
    release, finished = threading.Event(), threading.Event()

    async def main():
        started = asyncio.Event()
        loop = asyncio.get_running_loop()

        @function_tool
        def blocking() -> str:
            loop.call_soon_threadsafe(started.set)
            assert release.wait(30)
            with custom_span("too late"):
                pass
            finished.set()
            return "ignored"

        handle, run_id = observe(service, calling(blocking))
        task = asyncio.create_task(handle.run("x"))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        stored = service.get_events(run_id)
        release.set()
        assert await asyncio.to_thread(finished.wait, 30)
        assert service.get_events(run_id) == stored
        return run_id

    try:
        run_id = asyncio.run(main())
    finally:
        release.set()
    steps = check(service, run_id, RunStatus.CANCELLED)
    assert "too late" not in {event.payload["name"] for event in steps}


def test_sibling_of_a_failing_tool_is_not_left_open(service) -> None:
    async def main():
        started = asyncio.Event()

        @function_tool
        async def waiting() -> str:
            started.set()
            await asyncio.Event().wait()

        @function_tool(failure_error_function=None)
        async def failing() -> str:
            await started.wait()
            raise ValueError("broken")

        agent = make_agent(
            [call("waiting", call_id="a"), call("failing", call_id="b")], tools=[waiting, failing]
        )
        handle, run_id = observe(service, agent)
        with pytest.raises(Exception, match="broken"):
            await handle.run("x")
        return run_id

    steps = check(service, asyncio.run(main()), RunStatus.FAILED)
    failed = of(steps, "tool_failed")
    assert {event.payload["name"] for event in failed} == {"waiting", "failing"}
    assert not any(event.payload.get("handled") for event in failed)


def test_timeout_around_the_observation_cancels_the_run(service) -> None:
    async def main():
        @function_tool
        async def forever() -> str:
            await asyncio.Event().wait()

        handle, run_id = observe(service, calling(forever))
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(handle.run("x"), 0.05)
        await settle()
        return run_id

    check(service, asyncio.run(main()), RunStatus.CANCELLED)


# Retries, guardrails, and handlers


@pytest.mark.parametrize("streamed", [False, True])
def test_retried_model_call_is_one_step(service, streamed) -> None:
    retry = ModelRetrySettings(
        max_retries=2, policy=lambda _: True, backoff={"initial_delay": 0, "jitter": False}
    )
    errors = [ModelStep.raise_error(ConnectionError(str(i))) for i in range(2)]
    agent = make_agent(*errors, say(), model_settings=ModelSettings(retry=retry))
    handle, run_id = observe(service, agent)
    if streamed:

        async def main():
            await consume(handle.run_streamed("x"))

        asyncio.run(main())
    else:
        handle.run_sync("x")
    steps = check(service, run_id, RunStatus.COMPLETED)
    assert Counter(event.event_type for event in steps) == Counter(
        ["step_started", "llm_started", "llm_completed", "step_completed"]
    )
    assert len(agent.model.calls) == 3


@pytest.mark.parametrize("streamed", [False, True])
def test_output_guardrail_trip_after_the_agent_ended_fails_the_run(service, streamed) -> None:
    @output_guardrail
    async def reject(*_):
        return GuardrailFunctionOutput(output_info=None, tripwire_triggered=True)

    ended = []

    class Ended(RunHooks):
        async def on_agent_end(self, context, agent, output):
            ended.append(output)

    handle, run_id = observe(service, make_agent(output_guardrails=[reject]))

    async def main():
        if streamed:
            await consume(handle.run_streamed("x", hooks=Ended()))
        else:
            await handle.run("x", hooks=Ended())

    with pytest.raises(OutputGuardrailTripwireTriggered):
        asyncio.run(main())
    assert ended == ["done"]
    steps = check(service, run_id, RunStatus.FAILED)
    assert len(of(steps, "step_failed", "Helper")) == 1


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("cause", ["guardrail", "unknown_tool"])
def test_defect_agent_stopped_by_the_sdk_has_not_completed(service, streamed, cause) -> None:
    """D4: some errors are left only on the unrecorded turn span."""
    rail = InputGuardrail(guard(True), name="blocking", run_in_parallel=False)
    if cause == "guardrail":
        agent, error = make_agent(input_guardrails=[rail]), InputGuardrailTripwireTriggered
    else:
        agent, error = make_agent([call("missing")]), ModelBehaviorError
    handle, run_id = observe(service, agent)

    async def main():
        if streamed:
            await consume(handle.run_streamed("x"))
        else:
            await handle.run("x")

    with pytest.raises(error):
        asyncio.run(main())
    steps = check(service, run_id, RunStatus.FAILED)
    if cause == "guardrail":
        assert agent.model.calls == ()
        assert of(steps, "llm_started") == []
        (rail_end,) = of(steps, "step_completed", "blocking")
        assert rail_end.payload["guardrail"] == {"triggered": True}
    assert of(steps, "step_completed", "Helper") == []
    assert len(of(steps, "step_failed", "Helper")) == 1


@pytest.mark.parametrize("output", ["handled", None])
def test_handled_max_turns_completes_the_run(service, output) -> None:
    handle, run_id = observe(service, calling(ping))
    result = handle.run_sync(
        "x",
        max_turns=1,
        error_handlers={"max_turns": lambda _: {"final_output": output or ""}},
    )
    assert result.final_output == (output or "")
    check(service, run_id, RunStatus.COMPLETED)


HOOKS = [
    "on_agent_start",
    "on_llm_start",
    "on_llm_end",
    "on_tool_start",
    "on_tool_end",
    "on_agent_end",
]


@pytest.mark.parametrize("tracing", [True, False])
@pytest.mark.parametrize("name", HOOKS)
def test_raising_user_hook_fails_the_run_as_without_observation(service, name, tracing) -> None:
    async def fail(*_, **__):
        raise RuntimeError("hook")

    hooks = RunHooks()
    setattr(hooks, name, fail)
    config = RunConfig(tracing_disabled=not tracing)

    @function_tool(failure_error_function=None)
    def work() -> str:
        return "ok"

    def outcome(run, agent):
        try:
            return run(agent).final_output
        except Exception as error:
            return type(error), str(error)

    handle, run_id = observe(service, calling(work))
    observed = outcome(lambda _: handle.run_sync("x", hooks=hooks, run_config=config), None)
    plain = outcome(
        lambda agent: Runner.run_sync(agent, "x", hooks=hooks, run_config=config), calling(work)
    )
    assert observed == plain
    assert observed[1]
    assert handle.failures == ()
    check(service, run_id, RunStatus.FAILED)


# Hostile content


class BadDump:
    def model_dump(self, **_):
        raise RuntimeError("no dump")

    def __repr__(self):
        raise RuntimeError("no repr")

    def __str__(self):
        return "bad dump"


class NoText:
    def __repr__(self):
        raise RuntimeError("no repr")

    __str__ = __repr__


class Forged:
    @property
    def __class__(self):
        raise RuntimeError("no class")


def cycle():
    value = []
    value.append(value)
    return value


HOSTILE = {
    "dump": BadDump,
    "text": NoText,
    "class": Forged,
    "cycle": cycle,
    "surrogate": lambda: "\ud800",
    "numbers": lambda: {"nan": float("nan"), "big": 10**6000},
    "keys": lambda: {NoText(): 1, "\ud800": 2},
}


@pytest.mark.parametrize("tracing", [True, False])
@pytest.mark.parametrize("kind", HOSTILE)
def test_hostile_tool_output_behaves_as_without_observation(service, kind, tracing) -> None:
    @function_tool
    def hostile():
        return HOSTILE[kind]()

    config = RunConfig(tracing_disabled=not tracing)

    def outcome(run):
        try:
            return run().final_output
        except Exception as error:
            return type(error)

    handle, run_id = observe(service, calling(hostile))
    observed = outcome(lambda: handle.run_sync("x", run_config=config))
    assert observed == outcome(lambda: Runner.run_sync(calling(hostile), "x", run_config=config))
    assert handle.failures == ()
    status = RunStatus.COMPLETED if observed == "done" else RunStatus.FAILED
    check(service, run_id, status)


def test_error_without_text_is_recorded_and_raised_unchanged(service) -> None:
    class Mute(Exception):
        def __str__(self):
            raise RuntimeError("no text")

        def add_note(self, note):
            raise RuntimeError("no notes")

    class Raise(RunHooks):
        async def on_agent_start(self, context, agent):
            raise Mute

    def outcome(run):
        with pytest.raises(Exception) as error:
            run(hooks=Raise())
        return error.type

    handle, run_id = observe(service, make_agent())
    observed = outcome(lambda **options: handle.run_sync("x", **options))
    assert observed is outcome(lambda **options: Runner.run_sync(make_agent(), "x", **options))
    check(service, run_id, RunStatus.FAILED)


def test_defect_agent_name_which_cannot_be_encoded_does_not_prevent_the_run(service) -> None:
    """D5: the default ``agent_name`` is user content and must be storable."""
    agent = make_agent(name="bad \ud800 name")
    assert Runner.run_sync(make_agent(name=agent.name), "x").final_output == "done"
    handle, run_id = observe(service, agent)
    assert handle.run_sync("x").final_output == "done"
    check(service, run_id, RunStatus.COMPLETED)


def test_defect_step_whose_end_came_too_late_is_incomplete(service) -> None:
    """D3: a step is closed before its end is accepted, so a lost end goes unreported.

    The conversion of the output closes the observation here, standing in for
    another thread which ends the run during the conversion.
    """

    class Closing:
        def model_dump(self, **_):
            handle.close()
            return {}

    @function_tool
    def work():
        return Closing()

    handle, run_id = observe(service, calling(work))
    assert handle.run_sync("x").final_output == "done"
    check(service, run_id, RunStatus.CANCELLED)
    assert incomplete_kinds(service, run_id) == ["agent", "tool"]


# Storage


class FaultyStorage(SQLiteStorageBackend):
    """Call ``before(number)`` for every write, counted from 1."""

    def __init__(self, before):
        super().__init__()
        self._before = before
        self.writes = 0

    def _write(self):
        self.writes += 1
        self._before(self.writes)

    def save_run(self, run):
        self._write()
        super().save_run(run)

    def save_event(self, event):
        self._write()
        super().save_event(event)


# start_run, run_started, eight step events, the final status, run_completed.
WRITES = 12
STATUS_WRITE, TERMINAL_WRITE = WRITES - 1, WRITES


@pytest.mark.parametrize("failing", range(1, WRITES + 1))
def test_one_lost_write_costs_only_that_write(failing) -> None:
    def fail(number):
        if number == failing:
            raise OSError("disk full")

    agent = calling(ping)
    with FaultyStorage(fail) as storage:
        service = TracingService(storage, TraceRecorder())
        handle, run_id = observe(service, agent)
        if failing <= 2:
            with pytest.raises(OSError):
                handle.run_sync("x")
            assert agent.model.calls == ()
            assert not handle.active
            if failing == 2:
                assert service.get_run(run_id).status is RunStatus.FAILED
            return
        with pytest.raises(OpenAIAgentsObservationError) as error:
            handle.run_sync("x")
        assert error.value.result.final_output == "done"
        assert [type(failure) for failure in handle.failures] == [OSError]
        assert len(agent.model.calls) == 2
        assert storage.writes == WRITES

        run = service.get_run(run_id)
        lost = {STATUS_WRITE: None, TERMINAL_WRITE: 10}.get(failing, failing - 1)
        expected = [number for number in range(1, 11) if number != lost]
        assert [event.sequence for event in service.get_events(run_id)] == expected
        if failing == STATUS_WRITE:
            assert run.status is RunStatus.RUNNING
        else:
            assert run.status is RunStatus.COMPLETED
            counted = 0 if failing == TERMINAL_WRITE else 1
            assert run.metadata["observation"]["failure_count"] == counted


@pytest.mark.parametrize("outcome", ["success", "error", "cancelled"])
def test_storage_lost_after_the_start_does_not_change_the_outcome(outcome) -> None:
    def fail(number):
        if number > 2:
            raise OSError("disk full")

    async def main(handle, started):
        task = asyncio.create_task(handle.run("x"))
        if outcome == "cancelled":
            await started.wait()
            task.cancel()
        return await task

    with FaultyStorage(fail) as storage:
        service = TracingService(storage, TraceRecorder())
        started = asyncio.Event()

        @function_tool(failure_error_function=None)
        async def work() -> str:
            started.set()
            if outcome == "error":
                raise ValueError("broken")
            if outcome == "cancelled":
                await asyncio.Event().wait()
            return "ok"

        handle, run_id = observe(service, calling(work), on_observation_error="warn")
        if outcome == "success":
            assert asyncio.run(main(handle, started)).final_output == "done"
        else:
            expected = asyncio.CancelledError if outcome == "cancelled" else Exception
            with pytest.raises(expected) as error:
                asyncio.run(main(handle, started))
            assert "observation failure" in error.value.__notes__[0]
        assert not handle.active
        assert service.get_run(run_id).status is RunStatus.RUNNING
        assert len(service.get_events(run_id)) == 1


@pytest.mark.parametrize("blocked", [6, STATUS_WRITE, TERMINAL_WRITE])
def test_slow_storage_of_one_run_does_not_hold_up_another(service, blocked) -> None:
    reached, release = threading.Event(), threading.Event()

    def wait(number):
        if number == blocked:
            reached.set()
            assert release.wait(30)

    with FaultyStorage(wait) as storage:
        slow_service = TracingService(storage, TraceRecorder())
        slow, slow_id = observe(slow_service, calling(ping))
        thread = threading.Thread(target=lambda: asyncio.run(slow.run("x")))
        thread.start()
        try:
            assert reached.wait(30)
            fast, fast_id = observe(service, calling(ping))
            asyncio.run(fast.run("x"))
        finally:
            release.set()
            thread.join(30)
        assert len(check(service, fast_id, RunStatus.COMPLETED)) == 8
        assert len(check(slow_service, slow_id, RunStatus.COMPLETED)) == 8


# Processors, tracing, and the caller's objects


@pytest.mark.parametrize("when", ["on_agent_start", "on_llm_start", "on_tool_start"])
def test_processors_replaced_during_the_run(service, when) -> None:
    async def replace(*_, **__):
        set_trace_processors([])

    handle, run_id = observe(service, calling(ping))
    hooks = RunHooks()
    setattr(hooks, when, replace)
    assert handle.run_sync("x", hooks=hooks).final_output == "done"
    check(service, run_id, RunStatus.COMPLETED)
    assert handle.anomaly_count == 1
    assert handle.failures == ()


def test_replacement_during_one_run_does_not_affect_later_runs(service) -> None:
    class Replace(RunHooks):
        async def on_agent_start(self, context, agent):
            set_trace_processors([])

    first, _ = observe(service, make_agent())
    first.run_sync("x", hooks=Replace())
    second, run_id = observe(service, calling(ping))
    second.run_sync("x")
    assert second.anomaly_count == 0
    assert len(check(service, run_id, RunStatus.COMPLETED)) == 8


@pytest.mark.parametrize("way", ["config", "function", "environment"])
def test_disabled_tracing_still_records_the_run(service, way, monkeypatch) -> None:
    target = make_agent(name="Target")
    agent = make_agent([call("ping")], [call("transfer_to_target", call_id="c2")], tools=[ping])
    agent.handoffs = [target]
    options = {}
    if way == "config":
        options["run_config"] = RunConfig(tracing_disabled=True)
    elif way == "function":
        set_tracing_disabled(True)
    else:
        monkeypatch.setenv("OPENAI_AGENTS_DISABLE_TRACING", "1")
        set_trace_provider(DefaultTraceProvider())
    handle, run_id = observe(service, agent)
    assert handle.run_sync("x", **options).final_output == "done"
    steps = check(service, run_id, RunStatus.COMPLETED)
    assert {event.payload["source"]["mechanism"] for event in steps} == {"hook"}
    assert Counter(event.event_type for event in steps) == {
        "step_started": 2,
        "step_completed": 3,
        "llm_started": 3,
        "llm_completed": 3,
        "tool_started": 1,
        "tool_completed": 1,
    }
    assert (handle.failures, handle.anomaly_count) == ((), 0)


@pytest.mark.parametrize("approve", [True, False])
@pytest.mark.parametrize("tracing", [True, False])
def test_resumed_run_is_a_second_observation(service, approve, tracing) -> None:
    calls = []

    @function_tool(needs_approval=True)
    def delete() -> str:
        calls.append(1)
        return "deleted"

    agent = calling(delete)
    config = RunConfig(tracing_disabled=not tracing)
    first, first_id = observe(service, agent)
    paused = first.run_sync("x", run_config=config)
    (item,) = paused.interruptions
    state = paused.to_state()
    state.approve(item) if approve else state.reject(item)
    second, second_id = observe(service, agent)
    assert second.run_sync(state, run_config=config).final_output == "done"

    check(service, first_id, RunStatus.COMPLETED)
    assert service.get_events(first_id)[-1].payload["interrupted"] is True
    steps = check(service, second_id, RunStatus.COMPLETED)
    assert "interrupted" not in service.get_events(second_id)[-1].payload
    assert len(of(steps, "tool_completed")) == len(calls) == int(approve)


def test_arguments_of_the_caller_are_not_modified(service) -> None:
    class Hooks(RunHooks):
        def __init__(self):
            self.seen = []

        async def on_agent_start(self, context, agent):
            self.seen.append(agent)

    agent = calling(ping)
    config = RunConfig(workflow_name="mine", trace_metadata={"key": "value"})
    hooks, items = Hooks(), [{"role": "user", "content": "x"}]
    options = {"hooks": hooks, "run_config": config}

    def values(target):
        return {field.name: getattr(target, field.name) for field in fields(target)}

    before = [values(agent), values(config), copy.deepcopy(items)]
    handle, _ = observe(service, agent)
    handle.run_sync(items, **options)
    assert [values(agent), values(config), items] == before
    assert options == {"hooks": hooks, "run_config": config}
    assert set(vars(hooks)) == {"seen"}
    assert hooks.seen[0] is agent


@pytest.mark.parametrize("outcome", ["success", "error"])
def test_finished_observation_is_collected(service, outcome) -> None:
    def respond(_):
        if outcome == "error":
            raise ValueError("broken")
        return say()

    async def main():
        handle, _ = observe(service, make_agent(ModelStep.respond(respond)))
        try:
            await handle.run("x")
        except ValueError:
            pass
        await settle()
        return weakref.ref(handle)

    reference = asyncio.run(main())
    gc.collect()
    assert reference() is None
