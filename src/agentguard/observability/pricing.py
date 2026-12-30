"""Cost estimates from prices supplied by the user. There are no built-in prices."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from datetime import date
from decimal import Context, Decimal, InvalidOperation
from enum import StrEnum
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    ValidationError,
    model_validator,
)

from agentguard.observability.usage import TokenUsage

if TYPE_CHECKING:
    from agentguard.observability.trace import ModelInfo

# Enough digits for exact sums and products of any stored count and accepted price.
_EXACT = Context(prec=10_000)


def _not_bool(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("must be a number")
    return value


def _iso_date(value: Any) -> Any:
    # Numbers, also in strings, would otherwise be read as Unix timestamps.
    if value is None or isinstance(value, date):
        return value
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError):
        raise ValueError("must be a date such as 2026-01-31") from None


def format_amount(value: Decimal) -> str:
    """Write an amount exactly, without an exponent or trailing zeros."""
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


Amount = Annotated[
    Decimal,
    Field(ge=0, allow_inf_nan=False),
    PlainSerializer(format_amount, return_type=str, when_used="json"),
]
"""An exact, non-negative amount of money, written to JSON as a string."""

# The bounds reject absurd values instead of rounding them.
Price = Annotated[Amount, BeforeValidator(_not_bool), Field(max_digits=30, decimal_places=15)]
Currency = Annotated[str, Field(pattern=r"^[A-Z]{3}\z")]
_Text = Annotated[str, Field(pattern=r"\S")]


class CostUnavailable(StrEnum):
    """Why the cost of a call cannot be estimated."""

    NO_PRICING = "no_pricing"
    UNKNOWN_MODEL = "unknown_model"
    NO_PRICE_FOR_MODEL = "no_price_for_model"
    AMBIGUOUS_PRICE = "ambiguous_price"
    MISSING_USAGE = "missing_usage"
    INCONSISTENT_USAGE = "inconsistent_usage"


class CostAssumption(StrEnum):
    """Something an estimate had to assume.

    The ``*_as_input`` assumptions concern tokens without a price of their own,
    the ``*_unknown`` ones a value which was not reported: all input is then
    charged as input, or the price of the only priced provider is used.
    """

    CACHED_INPUT_AS_INPUT = "cached_input_as_input"
    CACHE_WRITE_AS_INPUT = "cache_write_as_input"
    CACHED_INPUT_UNKNOWN = "cached_input_unknown"
    CACHE_WRITE_UNKNOWN = "cache_write_unknown"
    PROVIDER_UNKNOWN = "provider_unknown"


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ModelPrice(_Strict):
    """Prices per million tokens of an exactly named model.

    Without a provider, the price applies to every provider which has none of
    its own.
    """

    model: _Text
    provider: _Text | None = None
    input_per_million: Price
    output_per_million: Price
    cached_input_per_million: Price | None = None
    cache_write_per_million: Price | None = None


class PricingTable(_Strict):
    """Prices in one currency, with their source and the date they were valid."""

    currency: Currency
    source: _Text
    updated: Annotated[date | None, BeforeValidator(_iso_date)] = None
    prices: tuple[ModelPrice, ...]

    @model_validator(mode="after")
    def _reject_duplicates(self) -> PricingTable:
        seen: set[tuple[str | None, str]] = set()
        for price in self.prices:
            key = (price.provider, price.model)
            if key in seen:
                raise ValueError(f"duplicate price: model {key[1]!r}, provider {key[0]!r}")
            seen.add(key)
        return self

    @classmethod
    def from_file(cls, path: str | Path) -> PricingTable:
        """Read a JSON file, or raise ``ValueError`` if its content is invalid."""
        try:
            values = json.loads(
                Path(path).read_text(encoding="utf-8-sig"),
                parse_float=Decimal,
                parse_constant=_reject_constant,
                object_pairs_hook=_unique_keys,
            )
            return cls.model_validate(values)
        except ValidationError as error:
            details = "; ".join(
                f"{'.'.join(map(str, item['loc'])) or 'file'}: {item['msg']}"
                for item in error.errors(include_url=False, include_input=False)
            )
            raise ValueError(f"invalid pricing file {path}: {details}") from error
        except (ValueError, InvalidOperation, RecursionError) as error:
            raise ValueError(f"invalid pricing file {path}: {error}") from error

    @cached_property
    def _by_model(self) -> dict[str, dict[str | None, ModelPrice]]:
        prices: dict[str, dict[str | None, ModelPrice]] = {}
        for price in self.prices:
            prices.setdefault(price.model, {})[price.provider] = price
        return prices


class CostEstimate(BaseModel):
    """The estimated cost of one call, or the reason why there is none."""

    model_config = ConfigDict(frozen=True)

    amount: Amount | None = None
    currency: str | None = None
    assumptions: tuple[CostAssumption, ...] = ()
    unavailable: CostUnavailable | None = None


class ReportedCost(BaseModel):
    """The cost of a call as reported by the provider."""

    model_config = ConfigDict(frozen=True)

    # Wide enough for the inexact digits of a binary float.
    amount: Annotated[Amount, BeforeValidator(_not_bool), Field(max_digits=60, decimal_places=40)]
    currency: Currency

    @classmethod
    def from_payload(cls, cost: Any) -> ReportedCost | None:
        """Read the ``cost`` of an event payload, or return ``None`` if it is unusable."""
        if not isinstance(cost, Mapping):
            return None
        try:
            return cls(amount=cost.get("amount"), currency=cost.get("currency"))
        except ValidationError:
            return None


def estimate_cost(
    usage: TokenUsage | None, model: ModelInfo | None, table: PricingTable | None
) -> CostEstimate:
    """Estimate the cost of one executed model call."""
    if table is None:
        return CostEstimate(unavailable=CostUnavailable.NO_PRICING)
    if model is None or model.name is None:
        return CostEstimate(unavailable=CostUnavailable.UNKNOWN_MODEL)
    prices = table._by_model.get(model.name, {})
    price = prices.get(model.provider) or prices.get(None)
    assumptions = []
    if price is None and model.provider is None and prices:
        if len(prices) > 1:
            return CostEstimate(unavailable=CostUnavailable.AMBIGUOUS_PRICE)
        (price,) = prices.values()
        assumptions.append(CostAssumption.PROVIDER_UNKNOWN)
    if price is None:
        return CostEstimate(unavailable=CostUnavailable.NO_PRICE_FOR_MODEL)
    if usage is None or usage.input_tokens is None or usage.output_tokens is None:
        return CostEstimate(unavailable=CostUnavailable.MISSING_USAGE)

    plain_input = usage.input_tokens
    charges = [(usage.output_tokens, price.output_per_million)]
    for count, own_price, as_input, unknown in (
        (
            usage.cached_input_tokens,
            price.cached_input_per_million,
            CostAssumption.CACHED_INPUT_AS_INPUT,
            CostAssumption.CACHED_INPUT_UNKNOWN,
        ),
        (
            usage.cache_write_tokens,
            price.cache_write_per_million,
            CostAssumption.CACHE_WRITE_AS_INPUT,
            CostAssumption.CACHE_WRITE_UNKNOWN,
        ),
    ):
        if count is None:
            if own_price is not None and own_price != price.input_per_million:
                assumptions.append(unknown)
            continue
        plain_input -= count
        if own_price is None and count:
            assumptions.append(as_input)
        charges.append((count, price.input_per_million if own_price is None else own_price))
    if plain_input < 0:
        return CostEstimate(unavailable=CostUnavailable.INCONSISTENT_USAGE)
    charges.append((plain_input, price.input_per_million))

    total = sum_amounts(_EXACT.multiply(Decimal(count), rate) for count, rate in charges)
    return CostEstimate(
        amount=_EXACT.scaleb(total, -6),
        currency=table.currency,
        assumptions=tuple(sorted(assumptions)),
    )


def sum_amounts(amounts: Iterable[Decimal]) -> Decimal:
    """Add amounts of one currency exactly, whatever the decimal context is."""
    total = Decimal(0)
    for amount in amounts:
        total = _EXACT.add(total, amount)
    return total


def _reject_constant(name: str) -> None:
    raise ValueError(f"{name} is not a valid number")


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("an object contains the same key twice")
    return values


__all__ = [
    "CostAssumption",
    "CostEstimate",
    "CostUnavailable",
    "ModelPrice",
    "PricingTable",
    "ReportedCost",
    "estimate_cost",
    "format_amount",
]
