# Datasets

A dataset is a named source of [test cases](testing.md#test-cases) for an evaluation. It can be a JSON suite, a JSONL file, or Python objects.

## JSONL

One case per line, optionally after a first line that describes the dataset:

`questions.jsonl`:

```jsonl
{"dataset": {"name": "support-questions", "version": "2", "assertions": [{"type": "no_failures"}]}}
{"id": "order-status", "input": "Where is order 7?", "expected_output": "Order 7 has shipped.", "expected_tools": ["lookup_order"]}
{"id": "refund", "input": "Refund order 7", "expected_output": "Refunded order 7.", "expected_tools": ["lookup_order", "refund"], "tags": ["money"]}
```

The first line can have a `name` (default: the name of the file), `version`, `description`, `metadata`, and `assertions` and `config` for all cases, as in a suite. Blank lines are ignored.

```shell
agentguard --database-url support.sqlite evaluate questions.jsonl --target support_agent:run_agent --evaluators evaluators.json --name nightly --metadata agent_version=1
```

```text
PASSED order-status (0.700 s)
  exact_match/correctness: 1 (reaches 1)
  tool_selection/tool_selection: 1
  budget/tokens: 0.9091
FAILED refund (0.700 s)
  tool_called failed: 0 calls of lookup_order recorded, expected at least 1
    actual: [{'name': 'refund', 'arguments': {'order': 7}}]
  exact_match/correctness: 1 (reaches 1)
  tool_selection/tool_selection: 0.6667
  budget/tokens: 0.9091
  run: 0b9d1b0e-7f43-4b55-9d0e-3f1f6d1c2a10

Evaluation 3f8e8f3c-58f5-4b3c-a0f1-0f4f3f0d7f55
Name: nightly
Dataset: support-questions version 2, 2 cases
Started: 2026-01-31T12:00:00.000000+00:00
Metadata agent_version: 1
Result: 2 cases: 1 passed, 1 failed
Scores (0 to 1):
  exact_match/correctness: mean 1, lowest 1, 2 scored
  tool_selection/tool_selection: mean 0.8333, lowest 0.6667, 2 scored
  budget/tokens: mean 0.9091, lowest 0.9091, 2 scored
Mean duration: 0.700 s
Agent tokens: 220
Estimated agent cost: unknown
```

The exit code is 0 if the evaluation was completed, whatever its results are. Use `agentguard test` or [`agentguard compare`](regression-testing.md) to fail a build.

## Loading

```python
from agentguard.evaluation import CaseDataset, load_dataset
from agentguard.testing import AgentTestCase

file = load_dataset("questions.jsonl")
print(file.info.name, file.info.version, file.info.cases)

cases = CaseDataset(
    "numbers",
    lambda: (AgentTestCase(id=str(number), input=number) for number in range(1000)),
    version="1",
    metadata={"source": "generated"},
)
print(cases.info.cases, next(iter(cases)).input)
```

```text
support-questions 2 2
1000 0
```

`load_dataset` opens `.jsonl` and `.ndjson` files as `JsonlDataset` and `.json` suites as `SuiteDataset`. `CaseDataset` takes cases, or a function that returns them, so that many need not be in memory. An `AgentTestSuite` can be used as a dataset directly. Any object with `info` and an iterator that can be repeated satisfies the protocol `Dataset`.

## Validation

A file is validated completely before the first case is executed. `DefinitionError` lists up to 20 mistakes with their lines:

```python
from pathlib import Path

from agentguard.evaluation import load_dataset
from agentguard.testing import DefinitionError

Path("wrong.jsonl").write_text('{"id": "a", "inptu": 1}\n{"id": "b"}\n{"id": "b"}\n')
try:
    load_dataset("wrong.jsonl")
except DefinitionError as error:
    print("\n".join(error.problems))
```

```text
line 1: inptu: Extra inputs are not permitted
line 3: duplicate case ID 'b'
```

A JSONL file is then read line by line while the evaluation runs. If it was changed in between, `DatasetChangedError` is raised before a case is executed that was not validated. A line can have up to 16 MiB. A JSON suite is always read as a whole.

## Identity

`info.fingerprint` is a hash over the cases in their order. It covers everything that can change a result, and leaves out names, descriptions, tags, and the format of the file. Evaluations with different fingerprints are not [compared](regression-testing.md#different-setups) silently. `version` is a label for people.

## Large datasets

- Pass `keep_cases=False` to the runner and give it a store. Results are written after each case, which takes about 10 ms, and `store.iter_cases` reads them in batches.
- An interrupted evaluation keeps the results it has and is shown as incomplete.
- Memory still grows a little with the number of cases, because aggregates and comparisons need the figures of each.
