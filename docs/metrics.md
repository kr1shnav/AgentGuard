# Metrics and Cost

AgentGuard computes timing, token, and cost figures of a run when you ask for them. They are derived from the [trace](tracing.md) and are not stored. Which figures are available depends on the framework; see the [table](tracing.md#what-each-integration-records).

The examples read the [example run](tracing.md#example-run).

```shell
agentguard metrics 5a7c0000-0000-4000-8000-000000000001
```

```text
Run 5a7c0000-0000-4000-8000-000000000001
Status: failed
Duration: 3.200 s (derived)
Trace duration: 3.200 s (derived)
Model tokens: 1200 input, 40 output, 1240 total, 1000 cached input (incomplete: 1 of 2 calls reported usage)
Estimated cost: unavailable (no pricing given)
Reported cost: unavailable

Model calls: 2 calls, duration mean 650.0 ms, max 800.0 ms, time to first token mean 200.0 ms, max 200.0 ms
  example/example-small: 2 calls, duration mean 650.0 ms, max 800.0 ms, time to first token mean 200.0 ms, max 200.0 ms
    Tokens: 1200 input, 40 output, 1240 total, 1000 cached input (incomplete: 1 of 2 calls reported usage)
Tools:
  lookup_order: 1 call, 1 failed, duration mean 1.000 s, max 1.000 s
  refund: 1 call, 1 failed, duration mean 300.0 ms, max 300.0 ms
```

From Python:

```python
from uuid import UUID

from agentguard.config import StorageConfig
from agentguard.observability import compute_metrics, load_trace
from agentguard.storage import create_storage_backend

run_id = UUID("5a7c0000-0000-4000-8000-000000000001")
with create_storage_backend(StorageConfig("agentguard.sqlite")) as storage:
    metrics = compute_metrics(load_trace(storage, run_id))

print(metrics.run_duration.seconds, metrics.run_duration.source)
print(metrics.llm.calls, metrics.llm.cumulative_duration_seconds)
print(metrics.tokens.input_tokens, metrics.tokens.reasoning_tokens, metrics.tokens.complete)
print([(tool.name, tool.calls, tool.failed) for tool in metrics.tools])
```

```text
3.2 derived
2 1.3
1200 None False
[('lookup_order', 1, 1), ('refund', 1, 1)]
```

The metrics cover one run. For several runs, [`agentguard run-stats`](cli.md#run-stats) shows the success rate and durations, but no tokens or cost.

## Fields

`RunMetrics` contains:

| Field | Content |
| --- | --- |
| `run_id`, `status` | From the run |
| `run_duration`, `trace_duration` | `seconds` and `source`, or `None`; see [Durations](tracing.md#durations) |
| `spans` | Number of spans by kind and status |
| `llm` | [Timing](#timing) of all model calls |
| `tokens` | [Tokens](#tokens) of all model calls |
| `models` | The same for each `provider` and `name`, with `tokens` and `estimated_cost`, in the order of the first call |
| `tools` | Timing for each tool `name`, in the order of the first call |
| `cost` | [Cost](#cost): `estimated`, `pricing`, `reported`, `reported_spans` |

`agentguard metrics RUN_ID --json` prints these fields as one JSON document. Unknown values are `null`, and amounts of money are strings, so that no digits are lost. This document has no version of its own; to store or pass on the figures, use the versioned [export](export.md), which contains the same object.

## Timing

`llm` and each entry of `models` and `tools` have:

| Field | Content |
| --- | --- |
| `calls` | All calls, including nested and cached ones |
| `failed`, `interrupted`, `incomplete`, `cached` | Calls with this status or mark |
| `calls_with_duration`, `calls_with_measured_duration` | How many durations are known, and how many of those are measured rather than derived |
| `duration` | `min_seconds`, `mean_seconds`, and `max_seconds` of the known durations |
| `cumulative_duration_seconds` | Sum of the known durations. Calls can overlap or contain each other, so this is not elapsed time |
| `calls_with_time_to_first_token`, `time_to_first_token` | The same for the time to the first token |

## Tokens

Counts are taken from what the model reported; AgentGuard has no tokenizer and does not estimate them. The counts are `input_tokens`, `output_tokens`, `total_tokens`, `cached_input_tokens`, `cache_write_tokens`, and `reasoning_tokens`. Cached input and cache writes are parts of the input, and reasoning tokens are part of the output, so do not add them.

- **Unknown is not zero.** A count is `None` if no call reported it. If only the total is missing, it is the sum of input and output. The OpenAI Agents SDK fills in zero for details which the provider did not report, so there a zero can mean either.
- **No double counting.** A model call inside another model call with usage is not counted again. An outer call without usage is represented by the calls inside it. An answer from a cache is not counted, because nothing was executed.
- **Partial sums are marked.** `calls` is the number of calls that should have usage, and `calls_with_usage` how many do. `complete` is true if all of them reported input and output. Otherwise the sums are lower bounds.

`tokens.calls` can be smaller than `llm.calls` for the reasons above. In the example, the second call reported nothing, so the totals are incomplete.

`complete` refers to the recorded model calls. If no call was recorded, as with the LangGraph adapter, it is true although a model may have been used.

## Cost

There are two separate figures. They are alternatives and are never added.

### Estimated cost

An estimate multiplies the reported tokens by prices which you supply. AgentGuard contains no prices and does not download any. Save your prices as JSON; those here are invented:

```json
{
  "currency": "EUR",
  "source": "invented example prices",
  "updated": "2026-01-31",
  "prices": [
    {
      "provider": "example",
      "model": "example-small",
      "input_per_million": 1.00,
      "cached_input_per_million": 0.10,
      "output_per_million": 10.00
    }
  ]
}
```

| Key | Meaning |
| --- | --- |
| `currency` | Three capital letters. A file has one currency; nothing is converted |
| `source` | Where the prices come from; shown with every estimate |
| `updated` | Optional date of the prices. It is shown but not compared with the date of the run |
| `model` | The exact model name as recorded, including any version suffix. `inspect-run` and `metrics` show it |
| `provider` | Optional. A price without a provider applies to every provider that has no price of its own |
| `input_per_million`, `output_per_million` | Required prices per million tokens |
| `cached_input_per_million`, `cache_write_per_million` | Optional prices for these parts of the input |

Unknown keys, duplicate prices, and negative or non-finite numbers are rejected. Amounts are exact decimals, not binary floating point.

```shell
agentguard metrics 5a7c0000-0000-4000-8000-000000000001 --pricing prices.json
```

```text
Run 5a7c0000-0000-4000-8000-000000000001
Status: failed
Duration: 3.200 s (derived)
Trace duration: 3.200 s (derived)
Model tokens: 1200 input, 40 output, 1240 total, 1000 cached input (incomplete: 1 of 2 calls reported usage)
Estimated cost: 0.0007 EUR (incomplete: 1 of 2 calls; missing_usage x1)
  Prices: invented example prices, 2026-01-31
Reported cost: unavailable

Model calls: 2 calls, duration mean 650.0 ms, max 800.0 ms, time to first token mean 200.0 ms, max 200.0 ms
  example/example-small: 2 calls, duration mean 650.0 ms, max 800.0 ms, time to first token mean 200.0 ms, max 200.0 ms
    Tokens: 1200 input, 40 output, 1240 total, 1000 cached input (incomplete: 1 of 2 calls reported usage)
    Estimated cost: 0.0007 EUR (incomplete: 1 of 2 calls; missing_usage x1)
Tools:
  lookup_order: 1 call, 1 failed, duration mean 1.000 s, max 1.000 s
  refund: 1 call, 1 failed, duration mean 300.0 ms, max 300.0 ms
```

In Python, pass the table to `compute_metrics`:

```python
from uuid import UUID

from agentguard.config import StorageConfig
from agentguard.observability import PricingTable, compute_metrics, load_trace
from agentguard.storage import create_storage_backend

prices = PricingTable.from_file("prices.json")
run_id = UUID("5a7c0000-0000-4000-8000-000000000001")
with create_storage_backend(StorageConfig("agentguard.sqlite")) as storage:
    estimated = compute_metrics(load_trace(storage, run_id), prices).cost.estimated

print(estimated.amount, estimated.currency, estimated.complete)
print({reason.value: count for reason, count in estimated.unavailable.items()})
```

```text
0.00070000 EUR False
{'missing_usage': 1}
```

`amount` covers `estimated_calls` of the `billable_calls`, which are the calls counted under [Tokens](#tokens). It is `None` if no call could be estimated. `complete` means that prices were given and every billable call has an estimate. The other calls are counted in `unavailable` by reason:

| Reason | Meaning |
| --- | --- |
| `no_pricing` | No prices were given |
| `unknown_model` | The model name was not recorded |
| `no_price_for_model` | The file has no price for this model and provider |
| `ambiguous_price` | The provider was not recorded, and the file has prices for several |
| `missing_usage` | Input or output tokens are unknown |
| `inconsistent_usage` | Cached input and cache writes exceed the input |

`assumptions` names what an estimate had to assume:

| Assumption | Meaning |
| --- | --- |
| `cached_input_as_input`, `cache_write_as_input` | These tokens have no price of their own and were charged as input |
| `cached_input_unknown`, `cache_write_unknown` | They have their own price, but their number was not reported; all input was charged as input |
| `provider_unknown` | The provider was not recorded, so the price of the only provider in the file was used. This applies to the OpenAI Agents SDK; omit `provider` in the file to avoid it |

An estimate is not an invoice. It does not include discounts, batch or tiered prices, charges per request or tool, or attempts that a client retried without reporting them.

If no model call was recorded, the estimate is unavailable rather than 0, because the run may still have used a model. This is always so with the LangGraph adapter, which records no model calls. The estimate is 0 if calls were recorded and a cache answered all of them.

### Provider-reported cost

`cost.reported` contains one total per currency, and `cost.reported_spans` the number of spans it comes from. It is read from the reserved payload key `cost` of an end event:

```json
{"cost": {"amount": "0.0007", "currency": "EUR"}}
```

No bundled integration sets this key, so the reported cost is `unavailable` unless your own integration records it. A cost reported inside a span that also reports one is taken as part of it.
