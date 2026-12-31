"""What checks and evaluators look at: one recorded run with everything derived from it."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterable
from decimal import Decimal
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict
from pydantic_core import to_jsonable_python

from agentguard.core.models import AgentRun, TraceEvent
from agentguard.observability import (
    PricingTable,
    Recorded,
    RunContent,
    RunMetrics,
    RunTrace,
    SpanStatus,
    compute_metrics,
    iter_run_events,
    read_run,
)
from agentguard.observability.pricing import Amount
from agentguard.storage.async_protocol import AsyncQueryableStorage, AsyncStorageBackend
from agentguard.storage.protocol import StorageBackend


class Figures(BaseModel):
    """Figures of one run for limits and comparisons.

    A figure which does not cover the whole run is ``None``, not a partial sum.
    ``estimated_cost`` is in ``currency``.
    """

    model_config = ConfigDict(frozen=True)

    duration_seconds: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    estimated_cost: Amount | None = None
    currency: str | None = None
    model_calls: int | None = None
    tool_calls: tuple[str | None, ...] | None = None
    failed_tool_calls: int | None = None


class Execution(BaseModel):
    """An immutable view of one recorded run."""

    model_config = ConfigDict(frozen=True)

    trace: RunTrace
    metrics: RunMetrics
    content: RunContent

    @property
    def run(self) -> AgentRun:
        return self.trace.run

    @property
    def output(self) -> Recorded | None:
        """Return the output, or ``None`` if it is unknown."""
        return self.content.output

    @property
    def is_whole(self) -> bool:
        """Tell whether the run ended and nothing indicates that an event was missed."""
        return self.content.is_whole

    def with_output(self, value: object) -> Execution:
        """Return the same execution with an output that was not taken from the events.

        Raises:
            ValueError: If the value cannot be represented in JSON.
        """
        content = self.content.model_copy(update={"output": Recorded(value=as_json(value))})
        return self.model_copy(update={"content": content})

    def figures(self) -> Figures:
        """Return the figures which cover the whole run."""
        tokens, estimate = self.metrics.tokens, self.metrics.cost.estimated
        has_tokens = self.is_whole and tokens.complete and tokens.calls > 0
        amount: Decimal | None = estimate.amount if self.is_whole and estimate.complete else None
        calls = self.content.tool_calls if self.content.tool_calls_complete else None
        duration = self.trace.run_duration
        return Figures(
            duration_seconds=duration.seconds if duration else None,
            input_tokens=tokens.input_tokens if has_tokens else None,
            output_tokens=tokens.output_tokens if has_tokens else None,
            total_tokens=tokens.total_tokens if has_tokens else None,
            estimated_cost=amount,
            currency=None if amount is None else estimate.currency,
            # No recorded call does not mean that there was none.
            model_calls=self.metrics.llm.calls or None if self.is_whole else None,
            tool_calls=None if calls is None else tuple(call.name for call in calls),
            failed_tool_calls=(
                None
                if calls is None or any(call.status is SpanStatus.INCOMPLETE for call in calls)
                else sum(call.status is SpanStatus.FAILED for call in calls)
            ),
        )


def as_json(value: object) -> Any:
    """Return a copy of a value as JSON data.

    Raises:
        ValueError: If it cannot be represented, like ``NaN`` or an unknown class.
    """
    data = to_jsonable_python(value)
    try:
        json.dumps(data, allow_nan=False, ensure_ascii=False).encode()
    except (TypeError, ValueError, RecursionError):
        raise ValueError("must be a JSON value without NaN, infinity, or invalid Unicode") from None
    return data


def build_execution(
    run: AgentRun, events: Iterable[TraceEvent], pricing: PricingTable | None = None
) -> Execution:
    """Derive an execution from a run and its events in sequence order."""
    trace, content = read_run(run, events)
    return Execution(trace=trace, metrics=compute_metrics(trace, pricing), content=content)


def load_execution(
    storage: StorageBackend, run_id: UUID, pricing: PricingTable | None = None
) -> Execution:
    """Read the execution of a stored run.

    Raises:
        StorageNotFoundError: If the run is not stored.
    """
    return build_execution(storage.get_run(run_id), iter_run_events(storage, run_id), pricing)


async def aload_execution(
    storage: AsyncStorageBackend, run_id: UUID, pricing: PricingTable | None = None
) -> Execution:
    """Read the execution of a run from an asynchronous storage.

    Raises:
        StorageNotFoundError: If the run is not stored.
    """
    run = await storage.get_run(run_id)
    if isinstance(storage, AsyncQueryableStorage):
        events: Iterable[TraceEvent] = [
            event async for event in storage.iter_events(run_id, batch_size=100)
        ]
    else:
        events = await storage.get_events(run_id)
    return await asyncio.to_thread(build_execution, run, events, pricing)


__all__ = [
    "Execution",
    "Figures",
    "aload_execution",
    "as_json",
    "build_execution",
    "load_execution",
]
