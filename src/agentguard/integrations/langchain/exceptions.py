"""LangChain integration errors."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from agentguard.integrations.exceptions import AdapterError


class LangChainNormalizationError(AdapterError):
    """Raised when a callback record has no valid identity to normalize."""


class LangChainObservationError(AdapterError):
    """Raised when an execution succeeded but could not be observed completely.

    ``result`` holds the return value of ``invoke``/``ainvoke``, so it is not
    lost. It is ``None`` for streams, whose chunks were already delivered.
    """

    def __init__(self, failures: Sequence[Exception], result: Any = None) -> None:
        kinds = ", ".join(sorted({type(failure).__name__ for failure in failures}))
        super().__init__(f"{len(failures)} LangChain observation failure(s): {kinds}")
        self.failures = tuple(failures)
        self.result = result
