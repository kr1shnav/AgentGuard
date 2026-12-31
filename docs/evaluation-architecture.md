# Evaluation Architecture

Status: design reference for `agentguard.testing` and `agentguard.evaluation`.

## Three questions

| Concept | Question | Package | Result |
| --- | --- | --- | --- |
| Tracing | What happened during the execution? | `agentguard.tracing`, `agentguard.observability` | Events, and the spans, metrics, and content derived from them |
| Testing | Did the execution satisfy the defined expectations? | `agentguard.testing` | One status per check and case |
| Evaluation | How well did it perform by specified criteria? | `agentguard.evaluation` | Scores from 0 to 1, their aggregates, and comparisons |

Dependencies point in one direction:

```mermaid
flowchart LR
 S[(Runs and events)] --> O[observability: trace, metrics, content]
 O --> X[Execution]
 X --> T[testing: cases, assertions, runner]
 X --> E[evaluation: evaluators, datasets]
 T --> E
 E --> P[(Evaluations)]
 P --> C[comparison]
 T --> R[CLI]
 E --> R
 C --> R
```

- Tracing does not know that testing exists. No adapter, event, or storage protocol changes.
- Testing does not import evaluation.
- Neither imports a framework or an adapter. They see stored traces only, so every adapter, including custom ones, can be tested. The only exception is the optional judge model for LangChain, which imports LangChain when it is created.
- Nothing here writes to a run or its events. Results are stored in tables of their own.

## Execution

An `Execution` is what checks and evaluators look at: a `RunTrace`, its `RunMetrics`, and its `RunContent`. It is read from storage after the run and is immutable.

`RunContent` is new in `agentguard.observability`. Spans deliberately contain no inputs and outputs, but expectations concern exactly these. It has the output of the run and its tool calls with arguments and results, derived from the events by structure:

- **Output**: the `output` of `run_completed` if an adapter records one; otherwise the output of the last root step that ended, preferring agents. A LangGraph update counts as the output of its node.
- **Output text**: a text, the last message of a conversation, or the text parts of a message. Any other output has no text.
- **Tool calls**: the `tool` spans. Where a step was only observed when it finished, as LangGraph nodes are, tool messages in its output are used as well.

### Unknown is not zero

A value that was not recorded is absent, never empty or zero. This decides several results:

- Output is absent with `capture_io=False`, and for a run which did not complete.
- `is_whole` is false if the run did not end, or the trace or the adapter indicates a missing event, such as a gap, a completed run without its last event, or an operation in it that never ended. Limits on tokens and cost then cannot pass.
- `tool_calls_complete` is false if tool calls could have happened without being recorded: the run did not finish, events are missing, or a step was observed only when it finished. A recorded call then still proves that a tool was called, but a missing one does not prove that it was not.
- Token, cost, and duration figures are used only if they cover the whole run.

## Checks

An assertion is a small immutable model with a `type`, its parameters, and `check(execution) -> CheckResult`. It is a pure function of the execution. A check has one of four statuses:

| Status | Meaning |
| --- | --- |
| `passed` | The recorded facts satisfy the expectation |
| `failed` | They contradict it |
| `unavailable` | They do not decide it, for example because usage was not reported |
| `error` | The check itself did not work, for example a custom function raised |

`unavailable` is not `passed`: a limit on cost must not succeed because the cost is unknown. Partial evidence is used where it is sufficient: 5,000 known tokens already exceed a limit of 1,000, even if other calls reported nothing.

A case is `failed` if any check failed, otherwise `error`, otherwise `inconclusive` if any was unavailable, otherwise `passed`. A failed check is conclusive whatever the others say.

## Cases and suites

An `AgentTestCase` is data: input, expected output and behaviour, assertions, tags, metadata. It names neither an agent nor a run, so one definition can be used for several agents and versions. Every case expects the status `completed` unless it says otherwise, so no case succeeds without checking anything.

An `AgentTestSuite` is a named, ordered set of cases with common assertions and configuration. It is written in Python or JSON. JSON needs no dependency and is what Pydantic validates natively; YAML was rejected because it would add a dependency for syntax only.

## Execution lifecycle

```mermaid
sequenceDiagram
 participant R as Runner
 participant T as Target
 participant S as Storage
 R->>R: validate all cases
 loop each case
  R->>T: target(case, run_id)
  T->>S: adapter records run_id
  T-->>R: return or raise
  R->>S: load Execution(run_id)
  R->>R: check, evaluate
 end
```

A **target** is a function of the user which runs the agent for a case. The runner chooses the run ID, and the target passes it to its adapter. The runner therefore finds the run even if the agent raised: a case can expect a `failed` run. If no run was stored, the case has the status `error`. The same applies if the target raised but the run is `completed`, because then something failed which the run does not show, unless a check failed.

A target can return `AgentOutput(value)`. Its value is then the output that is checked, which makes output checks possible without storing content.

Recorded runs are checked without a target, by a mapping of case IDs to run IDs.

One failing case never stops the others, even if the agent calls `sys.exit` or cancels itself. Storage failures and cancellation from outside do. The asynchronous runner executes a bounded number of cases concurrently and reports them in the order of the suite. It can limit the time of each call of the target.

## Evaluators and scores

An evaluator has a `name`, a `version`, and `evaluate(case, execution)`, which returns scores. Deterministic evaluators are models with parameters like assertions; everything which influences a score is part of their configuration, and the configuration is part of the result.

Every score is between 0 and 1, and higher is better. One scale makes aggregation and comparison possible without a table of special cases. A score names its evaluator, its criterion, and its origin, `deterministic` or `model`. Its status is `scored`, `unavailable`, or `error`; without `scored` there is no value. It passes or fails only if a threshold was configured.

A deterministic score is reproducible. It is not thereby a measure of quality: word overlap with a reference answer is a proxy, and is documented as one. There is no deterministic evaluator for relevance, because none of the candidates measures it.

## Model judges

A `JudgeModel` has one method, which takes a prompt and returns text with the usage that the provider reported. The judge builds the prompt from criteria, validates the answer strictly, and converts it to a score with `origin: model`. AgentGuard ships an implementation for LangChain chat models, which covers most providers with an extra that already exists. The user constructs the model, so AgentGuard never handles a credential.

Judges are off unless a runner is given `allow_model_calls=True`, and `AGENTGUARD_DISABLE_MODEL_CALLS` overrides that. Both apply to every evaluator with the origin `model`. A malformed answer is an `error`, never a guessed score. A judge returns a score and has no access to the trace storage.

## Datasets

A `Dataset` is an iterable of cases with a name and a version. A suite is a dataset, so a JSON dataset and a JSON suite are the same file. A JSONL dataset is read line by line. It is validated completely before the first execution, because a typo in line 900 should not be discovered after 899 paid executions.

The fingerprint of a dataset is a hash over its cases. It does not depend on the file format, or on names, descriptions, and tags.

## Baselines and comparison

An `Evaluation` records the dataset fingerprint, the evaluator configuration, prices, and environment, with one result per case. A baseline is a name for a stored evaluation.

Comparison pairs cases by ID. A difference is an `improvement` or a `regression` if it exceeds a tolerance, otherwise `no_significant_change`, or `changed` for a value where neither direction is better. "Significant" means larger than the tolerance; it is not a statistical statement. `incomparable` is reported if a value is missing on either side or the evaluations differ in what they measured. Different datasets or evaluator configurations are named, never compared silently.

## Storage

Evaluations are stored in the database of the traces, in three tables of their own that are created on first use. `EvaluationStore` is a separate protocol, and `StorageBackend` is unchanged: other backends stay valid, and earlier versions can still use the database.

Every result is written before the next one, in the order of the dataset, so results need not stay in memory and an interrupted evaluation remains visible as incomplete. With concurrency, an interruption also loses finished cases that waited for an earlier one, at most one less than the limit. One transaction per case costs about 10 ms, which is little compared with an agent. Writes are repeated for a limited time while the database is locked. It cannot be a baseline.

An evaluation refers to its runs by ID without a foreign key. Deleting a run does not change a result which has already been reported.

## Command line

`test` checks and stores nothing. Its exit code tells whether every case passed. `evaluate` scores and stores. Its exit code tells only whether the evaluation was completed, because a score below 1 is a normal result. `compare` tells whether there is a regression, and has a separate exit code if not everything could be compared. `list-evaluations` and `set-baseline` exist because IDs must be found and a baseline must be named.

A target or evaluator is named as `MODULE:NAME` and imported, so it runs with the rights of the user, like a test in any test framework. Definition files alone never import or execute code.

## Privacy

Results can quote inputs and outputs, which is what makes a failure understandable. They do so only in the fields `expected`, `actual`, and `details`; `message` contains none. `include_content=False` leaves those fields out before anything is stored. Case IDs, tags, names of tools and agents, the metadata of the dataset, and the configuration of evaluators remain, including the patterns of `forbidden_content` and the instructions of a judge. Content that was not captured is not available to evaluators either.

No package makes network calls, except a judge through the model that the user supplies.

## Trade-offs

- Checks run after the execution. They cannot stop an agent at a limit.
- One execution per case says little about an agent that is not deterministic. Repetition is left to the dataset.
- The tolerance is simple and predictable, but does not separate noise from change.
