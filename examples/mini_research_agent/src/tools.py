"""The three tools of the agent.

A problem that the model can solve, such as an unknown ID, is a ``ToolException``
or a validation error. LangChain returns it to the model as the result of the
call, and AgentGuard records the call as failed and handled.
"""

from __future__ import annotations

import ast
import math
import operator
from typing import Annotated

from langchain_core.tools import BaseTool, ToolException, tool
from pydantic import Field, ValidationError

from src.knowledge_base import Document, KnowledgeBase

MAX_EXPRESSION = 200
MAX_EXPONENT = 100
MAX_MAGNITUDE = 1e100

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def create_tools(knowledge: KnowledgeBase) -> list[BaseTool]:
    """Return the tools. The artifact of a result has the documents that were found."""

    @tool(response_format="content_and_artifact")
    def search_knowledge_base(
        query: Annotated[str, Field(description="Words to look for, such as a name or a subject")],
        limit: Annotated[int, Field(ge=1, le=5, description="Maximum number of passages")] = 3,
    ) -> tuple[str, list[Document]]:
        """Search the research documents. Returns the best passages with document IDs and sources.

        A passage is only a part of its document. Use read_document for the rest.
        """
        if not query.strip():
            raise ToolException("The query is empty. Pass words to look for.")
        passages = knowledge.search(query, limit)
        if not passages:
            return "No document matches this query.", []
        text = "\n\n".join(f"{_heading(item.document)}\n{item.text}" for item in passages)
        return text, [item.document for item in passages]

    @tool(response_format="content_and_artifact")
    def read_document(
        document_id: Annotated[str, Field(description="ID of a document, such as space-001")],
    ) -> tuple[str, list[Document]]:
        """Read a complete research document by its ID."""
        document = knowledge.get(document_id)
        if document is None:
            raise ToolException(
                f"There is no document with the ID {document_id!r}. "
                "Use search_knowledge_base to find valid IDs."
            )
        return "\n\n".join([_heading(document), *document.paragraphs]), [document]

    @tool
    def calculator(
        expression: Annotated[str, Field(description="Arithmetic, such as (3 + 4) * 2 ** 3")],
    ) -> str:
        """Compute an arithmetic expression with numbers, parentheses, and + - * / // % **."""
        try:
            return str(calculate(expression))
        except (ValueError, ArithmeticError) as error:
            raise ToolException(f"Cannot compute {expression!r}: {error}") from error

    tools: list[BaseTool] = [search_knowledge_base, read_document, calculator]
    for item in tools:
        item.handle_tool_error = True
        item.handle_validation_error = _describe_invalid_input
    return tools


def calculate(expression: str) -> int | float:
    """Compute an arithmetic expression without executing it as code.

    Only numbers and the operators above are accepted, and the size of the
    expression, its exponents, and its results is limited.

    Raises:
        ValueError: If the expression is not accepted.
        ArithmeticError: If it has no result, as for a division by zero.
    """
    if len(expression) > MAX_EXPRESSION:
        raise ValueError(f"the expression has more than {MAX_EXPRESSION} characters")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except (SyntaxError, ValueError):
        raise ValueError("this is not an arithmetic expression") from None
    return _evaluate(tree.body)


def _evaluate(node: ast.expr) -> int | float:
    match node:
        case ast.Constant(value=int() | float() as value) if not isinstance(value, bool):
            result = value
        case ast.UnaryOp(op=op, operand=operand) if type(op) in _UNARY:
            result = _UNARY[type(op)](_evaluate(operand))
        case ast.BinOp(left=left, op=op, right=right) if type(op) in _BINARY:
            first, second = _evaluate(left), _evaluate(right)
            if isinstance(op, ast.Pow) and abs(second) > MAX_EXPONENT:
                raise ValueError(f"exponents are limited to {MAX_EXPONENT}")
            result = _BINARY[type(op)](first, second)
        case _:
            raise ValueError("only numbers, parentheses, and + - * / // % ** are allowed")
    if isinstance(result, complex):
        raise ValueError("the result is not a real number")
    if not math.isfinite(result) or abs(result) > MAX_MAGNITUDE:
        raise ValueError("a number is too large")
    return result


def _heading(document: Document) -> str:
    return f"[{document.id}] {document.title} (source: {document.source.name})"


def _describe_invalid_input(error: ValidationError) -> str:
    problems = "; ".join(
        f"{'.'.join(map(str, item['loc']))}: {item['msg']}" for item in error.errors()
    )
    return f"Invalid arguments: {problems}"
