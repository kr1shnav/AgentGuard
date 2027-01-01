"""A tool-calling agent with Gemini, and its recording with AgentGuard."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from langchain_core.tools import BaseTool
from langchain_google_genai import ChatGoogleGenerativeAI

from agentguard.integrations.langchain import LangChainAdapter
from agentguard.storage import StorageBackend
from agentguard.tracing import TraceRecorder, TracingService
from src.config import API_KEY, MODEL, Settings
from src.knowledge_base import Document, KnowledgeBase
from src.tools import create_tools

AGENT_NAME = "mini-research-agent"
INSTRUCTIONS = """\
You are a research assistant. Answer from the documents of a local knowledge base.

- Search the knowledge base before you answer a question about facts, even if you know the answer.
- Read a document by its ID if a passage is not enough, or if the user names an ID.
- Use the calculator for every calculation.
- Name the ID of the document in square brackets after each fact, such as [space-001].
  Do not add a list of sources; the application does that.
- If the documents do not contain the answer, begin with "I could not find" and do not answer from
  memory. If a tool reports an error, correct the call or tell the user what went wrong.
- Answer in at most three sentences.
"""


class AgentError(Exception):
    """The agent has no answer. The message is for the user."""


class ModelCallError(AgentError):
    """Gemini could not be called."""


class ToolCrashError(AgentError):
    """A tool failed in a way that the model cannot solve."""


class NoAnswerError(AgentError):
    """The model did not finish with an answer."""


@dataclass(frozen=True, slots=True)
class AgentConfig:
    """What can differ between versions of the agent. Without ``tools``, it has all of them."""

    name: str = "baseline"
    instructions: str = INSTRUCTIONS
    tools: tuple[str, ...] | None = None
    max_model_calls: int = 8


def create_model(settings: Settings) -> ChatGoogleGenerativeAI:
    """Return the model of the Gemini Developer API. This does not call it yet."""
    return ChatGoogleGenerativeAI(
        model=settings.model,
        api_key=settings.api_key,
        vertexai=False,  # Otherwise, a variable of the environment could select Vertex AI.
        timeout=60,
        max_retries=4,
    )


class ResearchAgent:
    """Calls the model and the tools it asks for, until it answers."""

    def __init__(
        self, model: BaseChatModel, tools: Sequence[BaseTool], config: AgentConfig | None = None
    ) -> None:
        self.config = config or AgentConfig()
        names = self.config.tools
        self.tools = {tool.name: tool for tool in tools if names is None or tool.name in names}
        unknown = set(names or ()) - set(self.tools)
        if unknown:
            raise ValueError(f"unknown tools: {', '.join(sorted(unknown))}")
        self._model = model.bind_tools(list(self.tools.values())) if self.tools else model

    def as_runnable(self) -> Runnable[str, str]:
        return RunnableLambda(self._answer, name=AGENT_NAME)

    def _answer(self, question: str, config: RunnableConfig) -> str:
        messages: list[AnyMessage] = [
            SystemMessage(self.config.instructions),
            HumanMessage(question),
        ]
        found: dict[str, Document] = {}
        for _ in range(self.config.max_model_calls):
            reply = self._call_model(messages, config)
            messages.append(reply)
            if not reply.tool_calls:
                text = reply.text.strip()
                if not text:
                    raise NoAnswerError("The model returned neither an answer nor a tool call.")
                return text + _sources(text, found)
            for call in reply.tool_calls:
                result = self._call_tool(call, config)
                messages.append(result)
                found |= {document.id: document for document in result.artifact or ()}
        raise NoAnswerError(f"No answer after {self.config.max_model_calls} calls of the model.")

    def _call_model(self, messages: list[AnyMessage], config: RunnableConfig) -> AIMessage:
        try:
            return self._model.invoke(messages, config)
        except Exception as error:
            raise ModelCallError(_explain(error)) from error

    def _call_tool(self, call: dict, config: RunnableConfig) -> ToolMessage:
        tool = self.tools.get(call["name"])
        if tool is None:
            return ToolMessage(
                f"There is no tool {call['name']!r}. Available: {', '.join(self.tools) or 'none'}.",
                tool_call_id=call["id"],
                name=call["name"],
                status="error",
            )
        try:
            return tool.invoke({**call, "type": "tool_call"}, config)
        except Exception as error:
            raise ToolCrashError(
                f"The tool {tool.name} failed: {type(error).__name__}: {error}"
            ) from error


def create_agent(settings: Settings, config: AgentConfig | None = None) -> ResearchAgent:
    """Return the agent with Gemini and the local knowledge base."""
    return ResearchAgent(create_model(settings), create_tools(KnowledgeBase.from_file()), config)


def ask(
    agent: ResearchAgent,
    question: str,
    *,
    storage: StorageBackend,
    run_id: UUID,
    capture_io: bool = True,
) -> str:
    """Answer a question, and record the execution as the run ``run_id``.

    With ``capture_io=False``, no questions, answers, tool data, or error messages
    are stored. If a trace cannot be stored completely, a warning is logged and
    the answer is returned anyway.

    Raises:
        AgentError: If there is no answer. The run is then recorded as failed.
    """
    adapter = LangChainAdapter(TracingService(storage, TraceRecorder()))
    adapter.start(
        config={
            "agent_name": AGENT_NAME,
            "capture_io": capture_io,
            "on_observation_error": "warn",
            "runnable_config": {"metadata": {"agent_config": agent.config.name}},
        }
    )
    return adapter.observe(agent.as_runnable(), run_id=run_id).invoke(question)


def _sources(answer: str, found: dict[str, Document]) -> str:
    """Return a list of the cited documents, if a tool really returned them."""
    cited = [
        document
        for document in found.values()
        if re.search(rf"(?<![\w-]){re.escape(document.id)}(?![\w-])", answer)
    ]
    if not cited:
        return ""
    lines = [
        f"- [{document.id}] {document.title}. {document.source.name}, {document.source.url}"
        for document in cited
    ]
    return "\n\nSources:\n" + "\n".join(lines)


def _explain(error: Exception) -> str:
    """Say what to do about an error of a model call."""
    cause = error if hasattr(error, "code") else error.__cause__
    code = getattr(cause, "code", None)
    if code in (401, 403) or "API_KEY_INVALID" in str(error):
        advice = f"Gemini refused the API key. Check {API_KEY}."
    elif code == 404:
        advice = f"This model is not available. Check {MODEL}."
    elif code == 429:
        advice = "The quota or the rate limit of your Gemini project is exhausted. Try again later."
    elif isinstance(code, int) and code >= 500:
        advice = "Gemini has a temporary problem. Try again later."
    else:
        advice = "The call of Gemini failed."
    return f"{advice} ({type(error).__name__}: {str(error)[:300]})"
