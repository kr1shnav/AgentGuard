"""The agent with scripted answers. No test here calls Gemini; see StubGemini."""

from uuid import uuid4

import pytest
from pydantic import SecretStr
from src.agent import (
    AGENT_NAME,
    AgentConfig,
    ModelCallError,
    NoAnswerError,
    ResearchAgent,
    ToolCrashError,
    ask,
    create_agent,
    create_model,
)
from src.config import DEFAULT_MODEL, Settings

from agentguard.config import StorageConfig
from agentguard.core import RunStatus
from agentguard.observability import compute_metrics, diagnose, load_trace
from agentguard.storage import create_storage_backend
from agentguard.testing import load_execution

KEY = "test-key-that-must-stay-secret"
SETTINGS = Settings(SecretStr(KEY))


@pytest.fixture
def storage(tmp_path):
    with create_storage_backend(StorageConfig(tmp_path / "runs.sqlite")) as backend:
        yield backend


def test_construction_needs_no_call(gemini, monkeypatch) -> None:
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    agent = create_agent(SETTINGS)
    assert list(agent.tools) == ["search_knowledge_base", "read_document", "calculator"]
    assert gemini.requests == []
    assert list(create_agent(SETTINGS, AgentConfig(tools=("calculator",))).tools) == ["calculator"]
    with pytest.raises(ValueError, match="unknown tools: web"):
        create_agent(SETTINGS, AgentConfig(tools=("web",)))


def test_answer_with_a_source_is_recorded(gemini, storage) -> None:
    gemini.call("search_knowledge_base", query="Voyager 1 heliopause")
    gemini.say("It crossed the heliopause on 25 August 2012 [space-001]. See also [astro-999].")
    run_id = uuid4()
    answer = ask(create_agent(SETTINGS), "When did it cross?", storage=storage, run_id=run_id)

    assert answer.startswith("It crossed the heliopause on 25 August 2012 [space-001].")
    sources = answer.partition("\n\nSources:\n")[2].splitlines()
    assert len(sources) == 1 and sources[0].startswith("- [space-001] The Voyager probes")
    assert "https://science.nasa.gov/mission/voyager/" in sources[0]

    first, second = gemini.requests
    assert all(f"/models/{DEFAULT_MODEL}:generateContent" in path for path in gemini.paths)
    declared = [item["name"] for item in first["tools"][0]["functionDeclarations"]]
    assert declared == ["search_knowledge_base", "read_document", "calculator"]
    assert "research assistant" in str(first["systemInstruction"])
    assert "temperature" not in first.get("generationConfig", {})
    assert "25 August 2012" in str(second["contents"][-1])

    execution = load_execution(storage, run_id)
    assert execution.run.agent_name == AGENT_NAME
    assert execution.run.status is RunStatus.COMPLETED
    assert execution.output.value == answer
    figures = execution.figures()
    assert (figures.input_tokens, figures.output_tokens, figures.total_tokens) == (200, 20, 220)
    assert figures.model_calls == 2
    assert figures.tool_calls == ("search_knowledge_base",)
    assert figures.estimated_cost is None
    (tool,) = execution.content.tool_calls
    assert tool.arguments.value == {"query": "Voyager 1 heliopause"}
    metrics = compute_metrics(load_trace(storage, run_id))
    assert [model.name for model in metrics.models] == [DEFAULT_MODEL]
    assert metrics.llm.calls_with_measured_duration == 2


def test_several_tool_calls_in_one_reply_and_in_sequence(gemini, storage) -> None:
    gemini.reply(
        {"functionCall": {"name": "read_document", "args": {"document_id": "astro-001"}}},
        {"functionCall": {"name": "read_document", "args": {"document_id": "energy-002"}}},
    )
    gemini.call("calculator", expression="18 * 2")
    gemini.say("36 [astro-001] [energy-002]")
    run_id = uuid4()
    answer = ask(create_agent(SETTINGS), "?", storage=storage, run_id=run_id)
    assert "- [astro-001]" in answer and "- [energy-002]" in answer
    calls = load_execution(storage, run_id).figures().tool_calls
    assert calls == ("read_document", "read_document", "calculator")
    responses = [
        part["functionResponse"]["name"] for part in gemini.requests[1]["contents"][-1]["parts"]
    ]
    assert responses == ["read_document", "read_document"]


@pytest.mark.parametrize(
    ("name", "arguments", "message"),
    [
        ("read_document", {"document_id": "astro-999"}, "no document with the ID"),
        ("calculator", {"expression": "1 / 0"}, "division by zero"),
        ("search_knowledge_base", {}, "Invalid arguments"),
    ],
)
def test_tool_error_is_returned_to_the_model(gemini, storage, name, arguments, message) -> None:
    gemini.call(name, **arguments)
    gemini.say("I could not find it.")
    run_id = uuid4()
    answer = ask(create_agent(SETTINGS), "?", storage=storage, run_id=run_id)
    assert answer == "I could not find it."
    assert message in str(gemini.requests[1]["contents"][-1])
    execution = load_execution(storage, run_id)
    assert execution.run.status is RunStatus.COMPLETED
    assert execution.figures().failed_tool_calls == 1


def test_unknown_tool_is_returned_to_the_model(gemini, storage) -> None:
    gemini.call("web_search", query="x")
    gemini.say("Sorry.")
    assert ask(create_agent(SETTINGS), "?", storage=storage, run_id=uuid4()) == "Sorry."
    assert "There is no tool 'web_search'" in str(gemini.requests[1]["contents"][-1])


def test_crash_of_a_tool_fails_the_run(gemini, storage, monkeypatch) -> None:
    gemini.call("search_knowledge_base", query="x")
    monkeypatch.setattr("src.tools.KnowledgeBase.search", lambda *_: 1 / 0)
    run_id = uuid4()
    with pytest.raises(ToolCrashError, match="search_knowledge_base failed: ZeroDivisionError"):
        ask(create_agent(SETTINGS), "?", storage=storage, run_id=run_id)
    assert storage.get_run(run_id).status is RunStatus.FAILED


def test_number_of_model_calls_is_limited(gemini, storage) -> None:
    for _ in range(3):
        gemini.call("calculator", expression="1 + 1")
    agent = create_agent(SETTINGS, AgentConfig(max_model_calls=2))
    run_id = uuid4()
    with pytest.raises(NoAnswerError, match="No answer after 2 calls"):
        ask(agent, "?", storage=storage, run_id=run_id)
    assert len(gemini.requests) == 2
    assert storage.get_run(run_id).status is RunStatus.FAILED


def test_empty_answer_is_an_error(gemini, storage) -> None:
    gemini.say(" ")
    with pytest.raises(NoAnswerError, match="neither an answer nor a tool call"):
        ask(create_agent(SETTINGS), "?", storage=storage, run_id=uuid4())


@pytest.mark.parametrize(
    ("code", "status", "message", "advice"),
    [
        (400, "INVALID_ARGUMENT", "API key not valid. API_KEY_INVALID", "Check GOOGLE_API_KEY"),
        (403, "PERMISSION_DENIED", "denied", "Check GOOGLE_API_KEY"),
        (404, "NOT_FOUND", "no such model", "Check GEMINI_MODEL"),
        (429, "RESOURCE_EXHAUSTED", "quota", "rate limit"),
        (503, "UNAVAILABLE", "overloaded", "temporary problem"),
    ],
)
def test_api_errors_are_explained_and_recorded(
    gemini, storage, code, status, message, advice
) -> None:
    gemini.fail(code, status, message)
    model = create_model(SETTINGS).model_copy(update={"max_retries": 1})
    run_id = uuid4()
    with pytest.raises(ModelCallError, match=advice):
        ask(ResearchAgent(model, []), "?", storage=storage, run_id=run_id)
    assert len(gemini.requests) == 1
    trace = load_trace(storage, run_id)
    assert trace.run.status is RunStatus.FAILED
    assert diagnose(trace).failures


def test_unreported_usage_is_unknown_not_zero(gemini, storage) -> None:
    gemini.say("Hello.", usage=None)
    run_id = uuid4()
    ask(create_agent(SETTINGS), "?", storage=storage, run_id=run_id)
    tokens = compute_metrics(load_trace(storage, run_id)).tokens
    assert (tokens.input_tokens, tokens.total_tokens, tokens.complete) == (None, None, False)


def test_secrets_and_private_content_are_not_stored(gemini, tmp_path) -> None:
    def stored(**options) -> bytes:
        gemini.call("search_knowledge_base", query="heliopause")
        gemini.say("25 August 2012 [space-001]")
        gemini.fail(403, "PERMISSION_DENIED", "private-message")
        path = tmp_path / f"{uuid4()}.sqlite"
        with create_storage_backend(StorageConfig(path)) as backend:
            ask(
                create_agent(SETTINGS),
                "private-question",
                storage=backend,
                run_id=uuid4(),
                **options,
            )
            with pytest.raises(ModelCallError):
                ask(create_agent(SETTINGS), "x", storage=backend, run_id=uuid4(), **options)
        return path.read_bytes()

    complete, private = stored(), stored(capture_io=False)
    assert KEY in gemini.headers[0].values()
    for data in (complete, private):
        assert KEY.encode() not in data
        assert b"search_knowledge_base" in data
    for content in (b"private-question", b"heliopause", b"25 August 2012", b"private-message"):
        assert content in complete
        assert content not in private
