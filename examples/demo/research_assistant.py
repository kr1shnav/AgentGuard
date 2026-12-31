"""A small research assistant that answers questions about an invented observatory.

The agent loop and its tools are real code: they search and read the files in
``documents``. Only the model is scripted. It follows fixed rules, so the demo
needs no API key and gives the same answers every time.

Nothing above the last section knows about AgentGuard.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import UUID

from recording import record_run

from agentguard.storage import StorageBackend, create_storage_backend
from agentguard.testing import AgentTestCase

DOCUMENTS = Path(__file__).parent / "documents"
MAX_TURNS = 6

Message = dict[str, Any]


def _words(text: str) -> set[str]:
    """Return the words that say something; short ones such as "the" do not."""
    return {word for word in re.findall(r"[a-z0-9]+", text.lower()) if len(word) > 3}


# --- Tools ------------------------------------------------------------------


def search_documents(query: str) -> list[dict[str, str]]:
    """Return the indexed documents that share words with the query, best first."""
    index = json.loads((DOCUMENTS / "index.json").read_text(encoding="utf-8"))
    wanted = _words(query)
    scores = {name: len(wanted & _words(summary)) for name, summary in index.items()}
    found = sorted((name for name in index if scores[name]), key=lambda name: -scores[name])
    return [{"document": name, "summary": index[name]} for name in found]


def read_document(name: str) -> str:
    """Return the text of a document. The index can name one that was removed."""
    path = DOCUMENTS / f"{name}.txt"
    if not path.is_file():
        raise FileNotFoundError(f"document {name!r} does not exist")
    return path.read_text(encoding="utf-8").strip()


def read_weather_station(station: str) -> str:
    """Wait for a measurement of a weather station. In this demo, none ever arrives."""
    measurement: Future[str] = Future()
    try:
        return measurement.result(timeout=0.05)
    except TimeoutError:
        raise TimeoutError(f"station {station!r} did not answer within 0.05 s") from None


TOOLS: dict[str, Callable[..., Any]] = {
    "search_documents": search_documents,
    "read_document": read_document,
    "read_weather_station": read_weather_station,
}
# The model is told about these errors and can try something else. Others end the run.
HANDLED_ERRORS = (FileNotFoundError,)


# --- Model ------------------------------------------------------------------


@dataclass(frozen=True)
class Reply:
    """An answer, or the request to call ``tool``, with the usage of this call."""

    text: str
    tool: str | None = None
    arguments: dict[str, str] = field(default_factory=dict)
    usage: dict[str, int] = field(default_factory=dict)


class ScriptedModel:
    """Stands for a language model: it picks the next step by fixed rules.

    Its "tokens" are words separated by whitespace, counted in the messages it
    is given and in its reply.
    """

    provider = "local"
    name = "scripted-research-1"

    def reply(self, messages: list[Message]) -> Reply:
        text, tool, arguments = self._decide(messages)
        usage = {
            "input_tokens": sum(len(message["content"].split()) for message in messages),
            "output_tokens": len(text.split()),
        }
        return Reply(text, tool, arguments, usage)

    def _decide(self, messages: list[Message]) -> tuple[str, str | None, dict[str, str]]:
        instructions, question = messages[0]["content"], messages[1]["content"]
        results = [message for message in messages if message["role"] == "tool"]
        if "right now" in question:
            if results:
                return self._answer(results[-1]["content"], "weather station")
            return self._call("read_weather_station", station="summit")
        if not results:
            return self._call("search_documents", query=question)

        found = json.loads(results[0]["content"])
        if not found:
            return self._answer("The documents say nothing about this.")
        if "read the best match" not in instructions:
            return self._answer(found[0]["summary"], found[0]["document"])
        reads = results[1:]
        if reads and not reads[-1]["content"].startswith("Error:"):
            sentences = re.split(r"(?<=[.!?])\s+", reads[-1]["content"])
            best = max(sentences, key=lambda sentence: len(_words(sentence) & _words(question)))
            return self._answer(best, found[len(reads) - 1]["document"])
        if len(reads) < len(found):
            return self._call("read_document", name=found[len(reads)]["document"])
        return self._answer("None of the matching documents could be read.")

    @staticmethod
    def _call(tool: str, **arguments: str) -> tuple[str, str, dict[str, str]]:
        return f"{tool} {json.dumps(arguments)}", tool, arguments

    @staticmethod
    def _answer(text: str, source: str | None = None) -> tuple[str, None, dict[str, str]]:
        return f"{text} (source: {source})" if source else text, None, {}


# --- Agent ------------------------------------------------------------------

INSTRUCTIONS = {
    "1": "Search the documents, read the best match, and answer with its words.",
    # Shorter and cheaper, but the agent no longer opens the document it found.
    "2": "Search the documents and answer briefly.",
}


def answer(
    question: str,
    instructions: str,
    ask_model: Callable[[list[Message]], Reply],
    call_tool: Callable[[str, dict[str, str]], Any],
) -> str:
    """Let the model call tools until it answers."""
    messages: list[Message] = [
        {"role": "system", "content": instructions},
        {"role": "user", "content": question},
    ]
    for _ in range(MAX_TURNS):
        reply = ask_model(messages)
        messages.append({"role": "assistant", "content": reply.text})
        if reply.tool is None:
            return reply.text
        try:
            result = call_tool(reply.tool, reply.arguments)
        except HANDLED_ERRORS as error:
            result = f"Error: {error}"
        content = result if isinstance(result, str) else json.dumps(result)
        messages.append({"role": "tool", "name": reply.tool, "content": content})
    raise RuntimeError(f"no answer after {MAX_TURNS} turns")


# --- Recording with AgentGuard ----------------------------------------------


def ask(storage: StorageBackend, question: str, run_id: UUID, version: str = "1") -> str:
    """Answer a question and record the execution. This is all that the agent needs."""
    model = ScriptedModel()
    metadata = {"agent_version": version}
    with record_run(storage, "research-assistant", run_id, question, metadata) as recording:
        ask_model = recording.model(model.reply, provider=model.provider, name=model.name)
        call_tool = recording.tools(TOOLS, handled=HANDLED_ERRORS)
        recording.output = answer(question, INSTRUCTIONS[version], ask_model, call_tool)
    return recording.output


def run(case: AgentTestCase, run_id: UUID) -> None:
    """Target for ``agentguard test`` and ``evaluate``: the current version."""
    with create_storage_backend() as storage:  # Uses AGENTGUARD_DATABASE_URL.
        ask(storage, case.input, run_id)


def run_v2(case: AgentTestCase, run_id: UUID) -> None:
    """The same for the next version, which has a regression."""
    with create_storage_backend() as storage:
        ask(storage, case.input, run_id, version="2")
