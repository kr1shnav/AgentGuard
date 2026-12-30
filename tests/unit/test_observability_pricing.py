import json
from datetime import date
from decimal import Decimal, localcontext

import pytest

from agentguard.observability.pricing import (
    CostAssumption,
    CostUnavailable,
    ModelPrice,
    PricingTable,
    ReportedCost,
    estimate_cost,
)
from agentguard.observability.trace import ModelInfo
from agentguard.observability.usage import TokenUsage

MODEL = ModelInfo(name="fictional-1", provider="acme")


def price(**values) -> ModelPrice:
    return ModelPrice(
        **{"model": "fictional-1", "input_per_million": 10, "output_per_million": 100, **values}
    )


def table(*prices: ModelPrice, **values) -> PricingTable:
    return PricingTable(**{"currency": "USD", "source": "invented", "prices": prices, **values})


def usage(inputs=1_000_000, outputs=0, cached=None, written=None) -> TokenUsage:
    return TokenUsage(
        input_tokens=inputs,
        output_tokens=outputs,
        cached_input_tokens=cached,
        cache_write_tokens=written,
    )


def write(path, content) -> str:
    path.write_text(content if isinstance(content, str) else json.dumps(content), "utf-8")
    return str(path)


def test_estimate_is_exact_in_any_decimal_context() -> None:
    prices = table(price(input_per_million="0.1", output_per_million="0.000000000000001"))
    with localcontext() as context:
        context.prec = 3
        cost = estimate_cost(usage(3, 10**40 + 1), MODEL, prices)
    assert cost.amount == Decimal("10000000000000000000.000000300000000000001")
    assert (cost.currency, cost.assumptions, cost.unavailable) == ("USD", (), None)


def test_amounts_are_plain_strings_in_json() -> None:
    cost = estimate_cost(usage(1), MODEL, table(price(input_per_million="0.01")))
    assert json.loads(cost.model_dump_json())["amount"] == "0.00000001"


def test_zero_usage_and_free_models_cost_zero() -> None:
    assert estimate_cost(usage(0, 0), MODEL, table(price())).amount == 0
    free = table(price(input_per_million=0, output_per_million=0))
    assert estimate_cost(usage(5, 5), MODEL, free).amount == 0


def test_parts_of_the_input_have_their_own_price() -> None:
    prices = table(price(cached_input_per_million=1, cache_write_per_million=20))
    cost = estimate_cost(usage(cached=500_000, written=100_000), MODEL, prices)
    assert cost.amount == Decimal("0.5") + 2 + 4
    assert cost.assumptions == ()


def test_parts_without_own_price_are_charged_as_input() -> None:
    cost = estimate_cost(usage(cached=500_000, written=100_000), MODEL, table(price()))
    assert cost.amount == 10
    assert cost.assumptions == (
        CostAssumption.CACHE_WRITE_AS_INPUT,
        CostAssumption.CACHED_INPUT_AS_INPUT,
    )
    assert estimate_cost(usage(cached=0, written=0), MODEL, table(price())).assumptions == ()


def test_unknown_parts_matter_only_with_a_distinct_price() -> None:
    distinct = table(price(cached_input_per_million=1, cache_write_per_million=20))
    cost = estimate_cost(usage(), MODEL, distinct)
    assert cost.amount == 10
    assert cost.assumptions == (
        CostAssumption.CACHE_WRITE_UNKNOWN,
        CostAssumption.CACHED_INPUT_UNKNOWN,
    )
    same = table(price(cached_input_per_million="10.0"))
    assert estimate_cost(usage(), MODEL, same).assumptions == ()
    assert estimate_cost(usage(), MODEL, table(price())).assumptions == ()


@pytest.mark.parametrize(
    ("tokens", "model", "prices", "reason"),
    [
        (usage(), MODEL, None, "no_pricing"),
        (usage(), None, table(price()), "unknown_model"),
        (usage(), ModelInfo(provider="acme"), table(price()), "unknown_model"),
        (usage(), MODEL, table(), "no_price_for_model"),
        (usage(), ModelInfo(name="fictional-1-mini"), table(price()), "no_price_for_model"),
        (usage(), ModelInfo(name="Fictional-1"), table(price()), "no_price_for_model"),
        (usage(), MODEL, table(price(provider="other")), "no_price_for_model"),
        (None, MODEL, table(price()), "missing_usage"),
        (usage(None, 1), MODEL, table(price()), "missing_usage"),
        (usage(1, None), MODEL, table(price()), "missing_usage"),
        (TokenUsage(total_tokens=9), MODEL, table(price()), "missing_usage"),
        (usage(10, 0, cached=6, written=5), MODEL, table(price()), "inconsistent_usage"),
        (usage(10, 0, cached=11), MODEL, table(price()), "inconsistent_usage"),
    ],
)
def test_unavailable_cost_has_a_reason(tokens, model, prices, reason) -> None:
    cost = estimate_cost(tokens, model, prices)
    assert cost.unavailable is CostUnavailable(reason)
    assert cost.amount is None and cost.currency is None and cost.assumptions == ()


def test_price_of_the_provider_is_preferred() -> None:
    generic, own = price(input_per_million=1), price(provider="acme", input_per_million=2)
    prices = table(generic, own)
    assert estimate_cost(usage(), MODEL, prices).amount == 2
    other = ModelInfo(name="fictional-1", provider="other")
    assert estimate_cost(usage(), other, prices).amount == 1
    unknown = estimate_cost(usage(), ModelInfo(name="fictional-1"), prices)
    assert (unknown.amount, unknown.assumptions) == (1, ())


def test_unknown_provider() -> None:
    model = ModelInfo(name="fictional-1")
    single = estimate_cost(usage(), model, table(price(provider="acme")))
    assert single.amount == 10
    assert single.assumptions == (CostAssumption.PROVIDER_UNKNOWN,)
    several = table(price(provider="acme"), price(provider="other"))
    assert estimate_cost(usage(), model, several).unavailable is CostUnavailable.AMBIGUOUS_PRICE


@pytest.mark.parametrize(
    "value", [-1, "NaN", "Infinity", float("inf"), True, "x", "1e999999", "0.1234567890123456"]
)
def test_invalid_prices_are_rejected(value) -> None:
    with pytest.raises(ValueError):
        price(input_per_million=value)


@pytest.mark.parametrize(
    "values",
    [
        {"currency": "usd"},
        {"currency": "USD\n"},
        {"currency": "EURO"},
        {"source": " "},
        {"updated": 0},
        {"updated": "0"},
        {"prices": [price(), price()]},
        {"prices": [price(provider="p"), price(provider="p", input_per_million=1)]},
        {"extra": 1},
    ],
)
def test_invalid_tables_are_rejected(values) -> None:
    with pytest.raises(ValueError):
        table(**values)


def test_file_keeps_decimal_digits(tmp_path) -> None:
    content = """{"currency": "USD", "source": "invented", "updated": "2026-01-31", "prices": [
        {"model": "fictional-1", "provider": "acme", "input_per_million": 12345678901.123456789,
         "output_per_million": "0.30", "cached_input_per_million": null}]}"""
    path = tmp_path / "prices.json"
    path.write_text(content, encoding="utf-8-sig")
    prices = PricingTable.from_file(path)
    assert prices.updated == date(2026, 1, 31)
    assert prices.prices[0].input_per_million == Decimal("12345678901.123456789")
    assert prices.prices[0].output_per_million == Decimal("0.3")
    assert PricingTable.from_file(write(path, prices.model_dump_json())) == prices


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("", "Expecting value"),
        pytest.param("[" * 200_000, "invalid pricing file", id="deep"),
        ("[]", "file"),
        ('{"currency": "USD", "currency": "EUR"}', "same key"),
        ('{"currency": "USD", "source": "s", "prices": NaN}', "NaN"),
        ({"currency": "USD", "source": "s"}, "prices: Field required"),
        (
            {"currency": "USD", "source": "s", "prices": [{"model": "m", "input": 1}]},
            r"prices\.0\.input: Extra inputs",
        ),
    ],
)
def test_invalid_files_are_explained(tmp_path, content, message) -> None:
    with pytest.raises(ValueError, match=message) as error:
        PricingTable.from_file(write(tmp_path / "prices.json", content))
    assert "prices.json" in str(error.value)


def test_missing_file_is_an_os_error(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        PricingTable.from_file(tmp_path / "none.json")


@pytest.mark.parametrize(
    ("amount", "expected"),
    [(0.0021, "0.0021"), ("0.10", "0.1"), (0, "0"), (0.1 + 0.2, "0.30000000000000004")],
)
def test_reported_cost(amount, expected) -> None:
    cost = ReportedCost.from_payload({"amount": amount, "currency": "USD", "other": 1})
    assert cost.amount == Decimal(expected)


@pytest.mark.parametrize(
    "cost",
    [
        None,
        1,
        {},
        {"amount": 1},
        {"amount": 1, "currency": "usd"},
        *({"amount": a, "currency": "USD"} for a in (None, True, -1, "NaN", "1e999999", [1])),
    ],
)
def test_unusable_reported_cost_is_ignored(cost) -> None:
    assert ReportedCost.from_payload(cost) is None
