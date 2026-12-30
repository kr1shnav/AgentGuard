"""From a LangChain execution to the persisted trace shown by the CLI."""

import asyncio
import os
import subprocess
import sys
from uuid import uuid4

import pytest

from agentguard.config import StorageConfig
from agentguard.core import EventType, RunStatus
from agentguard.integrations.langchain import LangChainAdapter
from agentguard.storage import create_storage_backend
from agentguard.tracing import TraceRecorder, TracingService

pytest.importorskip("langchain_core")

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool


@tool
def lookup(city: str) -> str:
    """Look up the weather of a city."""
    if city == "Atlantis":
        raise LookupError("unknown city")
    return f"sunny in {city}"


def weather_agent():
    prompt = ChatPromptTemplate.from_template("Summarize: {weather}")
    model = FakeListChatModel(responses=["It is sunny ☀"])
    fetch = RunnableLambda(lambda city: {"weather": lookup.invoke({"city": city})}, name="fetch")
    return fetch | prompt | model | StrOutputParser()


def cli(database, *arguments):
    return subprocess.run(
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


def test_langchain_runs_are_persisted_and_inspectable(tmp_path) -> None:
    database = tmp_path / "agent.sqlite"
    completed, failed = uuid4(), uuid4()
    storage = create_storage_backend(StorageConfig(database))
    adapter = LangChainAdapter(TracingService(storage, TraceRecorder()))
    adapter.start(config={"agent_name": "weather-agent"})
    answer = asyncio.run(adapter.observe(weather_agent(), run_id=completed).ainvoke("Oslo"))
    assert answer == "It is sunny ☀"
    with pytest.raises(LookupError, match="unknown city"):
        adapter.observe(weather_agent(), run_id=failed).invoke("Atlantis")
    adapter.close()
    storage.close()

    with create_storage_backend(StorageConfig(database)) as reopened:
        assert reopened.get_run(completed).status is RunStatus.COMPLETED
        assert reopened.get_run(failed).status is RunStatus.FAILED
        events = reopened.get_trace(completed).events
        kinds = [event.event_type for event in events]
        assert [event.sequence for event in events] == list(range(1, len(events) + 1))
        assert kinds[0] == EventType.RUN_STARTED
        assert kinds[-1] == EventType.RUN_COMPLETED
        assert {EventType.TOOL_COMPLETED, EventType.LLM_COMPLETED} <= set(kinds)
        (tool_event,) = [e for e in events if e.event_type == EventType.TOOL_COMPLETED]
        assert tool_event.payload["output"] == "sunny in Oslo"
        failures = [event.event_type for event in reopened.get_trace(failed).events[-4:]]
        assert failures == [
            EventType.TOOL_FAILED,
            EventType.STEP_FAILED,
            EventType.STEP_FAILED,
            EventType.RUN_FAILED,
        ]

    listed = cli(database, "list-runs")
    shown = cli(database, "show-run", str(failed))
    trace = cli(database, "show-trace", str(completed))
    assert (listed.returncode, shown.returncode, trace.returncode) == (0, 0, 0), trace.stderr
    assert str(completed) in listed.stdout and str(failed) in listed.stdout
    assert "weather-agent" in shown.stdout and "failed" in shown.stdout
    assert [line for line in trace.stdout.splitlines() if "Sequence" in line]
    for event in events:
        assert f"Sequence {event.sequence} | Type {event.event_type} |" in trace.stdout
    assert str(tool_event.step_id) in trace.stdout
