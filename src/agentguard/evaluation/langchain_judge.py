"""A judge model made of a LangChain chat model. LangChain is imported on first use."""

from __future__ import annotations

from typing import Any

from agentguard.evaluation.judge import JudgeRequest, JudgeResponse
from agentguard.integrations.exceptions import MissingOptionalDependencyError
from agentguard.observability import TokenUsage


class LangChainJudgeModel:
    """Calls a chat model that the user configured, including its credentials.

    ``name`` identifies the model in results and is the model name by default.
    Settings such as the temperature are not part of it: give another name if
    they change. Callbacks, tags, and metadata of a surrounding LangChain run
    are not inherited, so the call is not recorded as part of that run. Handlers
    attached to the chat model itself, and tracing that is enabled for the whole
    process, remain active.
    """

    def __init__(
        self, chat_model: Any, *, name: str | None = None, provider: str | None = None
    ) -> None:
        try:
            from langchain_core.runnables import Runnable
        except ImportError as error:
            raise MissingOptionalDependencyError(
                "LangChain is not installed or cannot be imported; install agentguard[langchain]"
            ) from error
        if not isinstance(chat_model, Runnable):
            raise TypeError(f"not a LangChain chat model: {type(chat_model).__name__}")
        name = name or _model_name(chat_model)
        if not name:
            raise ValueError("the chat model does not tell its model name; give a name")
        self._chat_model = chat_model
        self._name = name
        self._provider = provider

    @property
    def name(self) -> str:
        return self._name

    def complete(self, request: JudgeRequest) -> JudgeResponse:
        message = self._chat_model.invoke(_messages(request), config=_isolated())
        return self._response(message)

    async def acomplete(self, request: JudgeRequest) -> JudgeResponse:
        message = await self._chat_model.ainvoke(_messages(request), config=_isolated())
        return self._response(message)

    def _response(self, message: Any) -> JudgeResponse:
        from langchain_core.messages import BaseMessage

        if not isinstance(message, BaseMessage):
            raise TypeError(f"the chat model returned {type(message).__name__}, not a message")
        metadata = message.response_metadata
        return JudgeResponse(
            text=str(message.text),
            model=_first_text(metadata.get("model_name"), metadata.get("model"))
            or _model_name(self._chat_model),
            provider=self._provider or _first_text(metadata.get("model_provider")),
            usage=TokenUsage.from_payload(getattr(message, "usage_metadata", None)),
        )


def _messages(request: JudgeRequest) -> list[tuple[str, str]]:
    return [("system", request.system), ("human", request.prompt)]


def _isolated() -> dict[str, Any]:
    # Without a value, LangChain takes that of the run in whose context it is called.
    return {"callbacks": [], "tags": [], "metadata": {}, "configurable": {}}


def _model_name(chat_model: Any) -> str | None:
    """Return the model name of a chat model, also if settings were bound to it."""
    seen = 0
    while seen < 10 and (bound := getattr(chat_model, "bound", None)) is not None:
        chat_model, seen = bound, seen + 1
    return _first_text(*(getattr(chat_model, key, None) for key in ("model_name", "model")))


def _first_text(*values: Any) -> str | None:
    return next((value for value in values if isinstance(value, str) and value.strip()), None)


__all__ = ["LangChainJudgeModel"]
