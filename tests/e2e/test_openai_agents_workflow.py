"""From an OpenAI Agents SDK run to the persisted trace shown by the CLI."""

import asyncio
import os
import subprocess
import sys
from uuid import uuid4

import pytest

from agentguard.config import StorageConfig
from agentguard.core import EventType, RunStatus
from agentguard.integrations.openai_agents import OpenAIAgentsAdapter
from agentguard.storage import create_storage_backend
from agentguard.tracing import TraceRecorder, TracingService

pytest.importorskip("agents")

from agents import (
    Agent,
    MaxTurnsExceeded,
    function_tool,
    get_trace_processors,
    set_trace_processors,
)
from agents.testing import ScriptedModel, assistant_message, function_call


@pytest.fixture(autouse=True)
def no_export():
    before = get_trace_processors()
    set_trace_processors([])
    yield
    set_trace_processors(list(before))


def weather_agent(tool):
    forecaster = Agent(
        name="Forecaster",
        model=ScriptedModel([[assistant_message("It is sunny ☀")]], emit_traces=True),
    )
    model = ScriptedModel(
        [
            [function_call("lookup", {"city": "Oslo"}, call_id="c1")],
            [function_call("transfer_to_forecaster", {}, call_id="c2")],
        ],
        emit_traces=True,
    )
    return Agent(name="Triage", model=model, tools=[tool], handoffs=[forecaster])


@function_tool
def lookup(city: str) -> str:
    """Look up the weather of a city."""
    return f"sunny in {city}"


def cli(database, *arguments):
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from agentguard.cli import main; main()",
            "--database-url",
            str(database),
            *arguments,
        ],
        capture_output=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8", "COLUMNS": "200"},
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


async def cancelled_run(adapter, run_id):
    started = asyncio.Event()

    @function_tool(name_override="lookup")
    async def waiting(city: str) -> str:
        started.set()
        await asyncio.Event().wait()

    task = asyncio.create_task(adapter.observe(weather_agent(waiting), run_id=run_id).run("Oslo?"))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def test_agent_runs_are_persisted_and_inspectable(tmp_path) -> None:
    database = tmp_path / "agent.sqlite"
    completed, failed, cancelled, private = (uuid4() for _ in range(4))
    storage = create_storage_backend(StorageConfig(database))
    adapter = OpenAIAgentsAdapter(TracingService(storage, TraceRecorder()))
    result = adapter.observe(weather_agent(lookup), run_id=completed).run_sync("Oslo?")
    assert result.final_output == "It is sunny ☀"
    with pytest.raises(MaxTurnsExceeded):
        adapter.observe(weather_agent(lookup), run_id=failed).run_sync("Oslo?", max_turns=1)
    asyncio.run(cancelled_run(adapter, cancelled))
    adapter.start(config={"capture_io": False, "agent_name": "private-agent"})
    adapter.observe(weather_agent(lookup), run_id=private).run_sync("Oslo?")
    adapter.close()
    storage.close()

    statuses = {
        completed: RunStatus.COMPLETED,
        failed: RunStatus.FAILED,
        cancelled: RunStatus.CANCELLED,
        private: RunStatus.COMPLETED,
    }
    with create_storage_backend(StorageConfig(database)) as reopened:
        assert {run_id: reopened.get_run(run_id).status for run_id in statuses} == statuses
        events = {run_id: reopened.get_events(run_id) for run_id in statuses}
    contents = {run_id: str([e.payload for e in stored]) for run_id, stored in events.items()}
    assert "sunny in Oslo" in contents[completed] and "It is sunny ☀" in contents[completed]
    assert "Oslo" not in contents[private] and "sunny" not in contents[private]
    assert "lookup" in contents[private] and "Forecaster" in contents[private]
    assert "MaxTurnsExceeded" in contents[failed]
    assert events[completed][-1].event_type == EventType.RUN_COMPLETED
    assert events[failed][-1].event_type == EventType.RUN_FAILED
    # The SDK marks the span of a cancelled tool as failed.
    assert EventType.TOOL_FAILED in {event.event_type for event in events[cancelled]}
    assert EventType.RUN_FAILED not in {event.event_type for event in events[cancelled]}

    listed = cli(database, "list-runs")
    for run_id, status in statuses.items():
        assert str(run_id) in listed
        shown = cli(database, "show-run", str(run_id))
        assert status.value in shown
        assert ("private-agent" if run_id == private else "Triage") in shown
        trace = cli(database, "show-trace", str(run_id))
        for event in events[run_id]:
            assert f"Sequence {event.sequence} | Type {event.event_type} |" in trace
