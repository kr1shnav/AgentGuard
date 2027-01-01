import pytest
from langchain_core.messages import ToolMessage
from src.knowledge_base import KnowledgeBase
from src.tools import calculate, create_tools

TOOLS = {tool.name: tool for tool in create_tools(KnowledgeBase.from_file())}


def call(name: str, **arguments) -> ToolMessage:
    """Call a tool as the agent does."""
    return TOOLS[name].invoke({"type": "tool_call", "id": "c1", "name": name, "args": arguments})


def test_tools_are_described_for_the_model() -> None:
    assert list(TOOLS) == ["search_knowledge_base", "read_document", "calculator"]
    for tool in TOOLS.values():
        assert tool.description
        assert all(field.get("description") for field in tool.args.values())


def test_search_returns_passages_with_ids_and_sources() -> None:
    result = call("search_knowledge_base", query="heliopause Voyager", limit=1)
    assert result.status == "success"
    assert result.content.startswith("[space-001] The Voyager probes")
    assert "source: NASA Science: Voyager" in result.content
    assert "25 August 2012" in result.content
    assert [document.id for document in result.artifact] == ["space-001"]


def test_search_without_a_match_is_not_an_error() -> None:
    result = call("search_knowledge_base", query="sourdough bread")
    assert (result.status, result.content) == ("success", "No document matches this query.")
    assert result.artifact == []


def test_read_returns_the_whole_document() -> None:
    result = call("read_document", document_id="astro-001")
    assert "25 December 2021" in result.content and "18 hexagonal segments" in result.content
    assert [document.id for document in result.artifact] == ["astro-001"]


@pytest.mark.parametrize(
    ("name", "arguments", "message"),
    [
        ("read_document", {"document_id": "astro-999"}, "no document with the ID 'astro-999'"),
        ("read_document", {}, "Invalid arguments: document_id: Field required"),
        ("search_knowledge_base", {"query": "  "}, "The query is empty"),
        ("search_knowledge_base", {"query": "Moon", "limit": 50}, "Invalid arguments: limit"),
        ("calculator", {"expression": "1 / 0"}, "division by zero"),
        ("calculator", {"expression": "two plus two"}, "not an arithmetic expression"),
    ],
)
def test_errors_are_returned_to_the_model(name, arguments, message) -> None:
    result = call(name, **arguments)
    assert result.status == "error"
    assert message in result.content


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 3 * 4", 14),
        ("(2 + 3) * 4", 20),
        ("-7 // 2", -4),
        ("7 % 4 + +1", 4),
        ("2 ** 10", 1024),
        (" 16 / 27 ", 16 / 27),
        ("1.5e3", 1500),
    ],
)
def test_calculate(expression, expected) -> None:
    assert calculate(expression) == expected


@pytest.mark.parametrize(
    "expression",
    [
        "",
        "1 +",
        "__import__('os').getcwd()",
        "abs(-1)",
        "x",
        "True + 1",
        "'a' * 3",
        "1 if 2 else 3",
        "[1][0]",
        "1 << 9",
        "1j",
        "(-8) ** 0.5",
        "9 ** 9 ** 9",
        "2 ** 100 ** 1 * 10 ** 99",
        "1e999",
        "1" * 201,
        "1\0",
    ],
)
def test_calculate_refuses_everything_else(expression) -> None:
    with pytest.raises(ValueError):
        calculate(expression)


@pytest.mark.parametrize("expression", ["1 / 0", "1 // 0", "1 % 0", "0 ** -1"])
def test_division_by_zero(expression) -> None:
    with pytest.raises(ZeroDivisionError):
        calculate(expression)
