"""Token usage as reported by a model."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, NonNegativeInt

# Detail names used by providers and frameworks; the first one present is used.
_INPUT_DETAILS = ("input_token_details", "input_tokens_details")
_OUTPUT_DETAILS = ("output_token_details", "output_tokens_details")
_CACHED = ("cache_read", "cached_tokens")
_CACHE_WRITE = ("cache_creation", "cache_write_tokens")
_REASONING = ("reasoning", "reasoning_tokens")


class TokenUsage(BaseModel):
    """Token counts of one model call. ``None`` means not reported, never zero.

    Cached input and cache writes are included in ``input_tokens``, and
    reasoning tokens in ``output_tokens``.
    """

    model_config = ConfigDict(frozen=True)

    input_tokens: NonNegativeInt | None = None
    output_tokens: NonNegativeInt | None = None
    total_tokens: NonNegativeInt | None = None
    cached_input_tokens: NonNegativeInt | None = None
    cache_write_tokens: NonNegativeInt | None = None
    reasoning_tokens: NonNegativeInt | None = None

    @classmethod
    def from_payload(cls, usage: Any) -> TokenUsage | None:
        """Read the ``usage`` of an event payload, or return ``None`` without counts.

        A missing total is the sum of input and output if both are known.
        """
        if not isinstance(usage, Mapping):
            return None
        inputs, outputs = _count(usage, "input_tokens"), _count(usage, "output_tokens")
        total = _count(usage, "total_tokens")
        if total is None and inputs is not None and outputs is not None:
            total = inputs + outputs
        if inputs is None and outputs is None and total is None:
            return None
        return cls(
            input_tokens=inputs,
            output_tokens=outputs,
            total_tokens=total,
            cached_input_tokens=_detail(usage, _INPUT_DETAILS, _CACHED),
            cache_write_tokens=_detail(usage, _INPUT_DETAILS, _CACHE_WRITE),
            reasoning_tokens=_detail(usage, _OUTPUT_DETAILS, _REASONING),
        )


def _count(values: Any, key: str) -> int | None:
    value = values.get(key) if isinstance(values, Mapping) else None
    return value if type(value) is int and value >= 0 else None


def _detail(
    usage: Mapping[str, Any], containers: tuple[str, ...], keys: tuple[str, ...]
) -> int | None:
    counts = (_count(usage.get(container), key) for container in containers for key in keys)
    return next((count for count in counts if count is not None), None)
