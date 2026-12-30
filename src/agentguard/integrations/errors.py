"""Categories of exceptions raised by frameworks and model providers.

Only exception classes with an unambiguous meaning are listed. Subclasses are
included. Messages are never interpreted.
"""

from __future__ import annotations

from agentguard.core.enums import ErrorCategory

# (top-level package, class name) -> category. The packages are not imported.
_CATEGORIES = {
    ("builtins", "TimeoutError"): ErrorCategory.TIMEOUT,
    ("builtins", "ConnectionError"): ErrorCategory.CONNECTION,
    ("asyncio", "CancelledError"): ErrorCategory.CANCELLED,
    ("httpx", "TimeoutException"): ErrorCategory.TIMEOUT,
    ("httpx", "NetworkError"): ErrorCategory.CONNECTION,
    ("langgraph", "GraphRecursionError"): ErrorCategory.LIMIT_EXCEEDED,
    ("langchain_core", "OutputParserException"): ErrorCategory.INVALID_OUTPUT,
    ("langchain_core", "ModelAuthenticationError"): ErrorCategory.AUTHENTICATION,
    ("langchain_core", "ModelRateLimitError"): ErrorCategory.RATE_LIMIT,
    ("langchain_core", "ModelTimeoutError"): ErrorCategory.TIMEOUT,
    ("langchain_core", "ModelConnectionError"): ErrorCategory.CONNECTION,
    ("langchain_core", "ContextOverflowError"): ErrorCategory.LIMIT_EXCEEDED,
    ("agents", "MaxTurnsExceeded"): ErrorCategory.LIMIT_EXCEEDED,
    ("agents", "ModelBehaviorError"): ErrorCategory.INVALID_OUTPUT,
    ("agents", "ModelTimeoutError"): ErrorCategory.TIMEOUT,
    ("agents", "ToolTimeoutError"): ErrorCategory.TIMEOUT,
    ("agents", "InputGuardrailTripwireTriggered"): ErrorCategory.GUARDRAIL,
    ("agents", "OutputGuardrailTripwireTriggered"): ErrorCategory.GUARDRAIL,
    ("agents", "ToolInputGuardrailTripwireTriggered"): ErrorCategory.GUARDRAIL,
    ("agents", "ToolOutputGuardrailTripwireTriggered"): ErrorCategory.GUARDRAIL,
}
for _provider in ("openai", "anthropic"):
    _CATEGORIES |= {
        (_provider, "AuthenticationError"): ErrorCategory.AUTHENTICATION,
        (_provider, "RateLimitError"): ErrorCategory.RATE_LIMIT,
        (_provider, "APITimeoutError"): ErrorCategory.TIMEOUT,
        (_provider, "APIConnectionError"): ErrorCategory.CONNECTION,
    }


def error_category(error: object) -> ErrorCategory | None:
    """Return the category of an exception, or ``None`` if its class has none."""
    try:
        for base in type(error).__mro__:
            category = _CATEGORIES.get((base.__module__.partition(".")[0], base.__name__))
            if category is not None:
                return category
    except Exception:
        pass  # A hostile metaclass; the error is still described.
    return None
