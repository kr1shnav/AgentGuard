"""Repetition of storage operations that failed temporarily."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Bounded attempts with exponential backoff.

    ``max_attempts`` includes the first attempt, so 1 disables repetition.
    Delays are in seconds.
    """

    max_attempts: int = 5
    initial_delay: float = 0.1
    multiplier: float = 2.0
    max_delay: float = 2.0

    def __post_init__(self) -> None:
        if not isinstance(self.max_attempts, int) or self.max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")
        for name in ("initial_delay", "max_delay"):
            if not 0 <= getattr(self, name) < math.inf:
                raise ValueError(f"{name} must be finite and not negative")
        if not 1 <= self.multiplier < math.inf:
            raise ValueError("multiplier must be finite and at least 1")

    def delays(self) -> Iterator[float]:
        """Yield the delay before each repetition."""
        delay = min(self.initial_delay, self.max_delay)
        for _ in range(self.max_attempts - 1):
            yield delay
            delay = min(delay * self.multiplier, self.max_delay)
