# Demo

One command shows what AgentGuard does. It needs no API key, no network, and no packages besides AgentGuard:

```shell
agentguard demo
```

In a clone of this repository, put `uv run` in front, or activate the virtual environment. The command is also part of an installed package, so a clone is not necessary.

The demo

1. runs a small agent in three scenarios and records each run in a SQLite database;
2. evaluates the agent, and a second version that is worse, with the same test cases;
3. compares the two evaluations and finds the regression;
4. exports a run as JSON;
5. prints the IDs of the runs, and commands to look at them.

```text
...
3. Intentional failure: the weather station never answers
   Question: How strong is the wind on the summit right now?
   Error:    TimeoutError [timeout]: station 'summit' did not answer within 0.05 s
   Tools:    read_weather_station (failed)
   Run:      failed, 108 ms, model calls: 1, tokens: 25, cost: 0.000037 USD
   Run ID:   3109a36c-f4fd-4998-88bb-622f11823f03

4. Evaluation: the agent and a new version of it, with the same test cases
   Current:  3 of 3 cases passed
   New:      1 of 3 cases passed
   Result:   regression
             guided-tours: the status changed from passed to failed
             mirror-width: the status changed from passed to failed
...
```

`...` stands for lines that are left out here. The failed run and the regression are intended, so the command exits with 0. It exits with 1 if anything does not go as intended.

## Scenarios

The agent is a research assistant that answers questions about an invented observatory.

| Scenario | What happens |
| --- | --- |
| Success | The agent searches, reads the best document, and answers |
| Recovered | The index lists a document that was removed. The tool raises an error, and the agent reads the next document |
| Intentional failure | A weather station does not answer, the tool raises a `TimeoutError`, and the run fails |

The second version has shorter instructions. It uses fewer tokens, but no longer reads the documents, so its answers lack the facts.

## What is real and what is scripted

| Real | Scripted or invented |
| --- | --- |
| The agent loop, and the tools that search and read files | The model `scripted-research-1`. It follows fixed rules and calls no language model |
| The errors, as raised by the tools | The weather station. The tool waits 0.05 seconds for a measurement that never comes |
| All times. Each event is stored when it happens | Tokens. They are words separated by whitespace, counted in the messages and replies |
| The stored traces, metrics, scores, and comparison | The prices, and all facts in the documents |

Answers, tool calls, and token counts are the same every time. IDs and times differ. The model and the tools are so fast that most of the time of a run is spent on storing its events.

## Files and options

The demo writes to `agentguard-demo` in the current directory:

| File | Content |
| --- | --- |
| `demo.sqlite` | The runs, evaluations, and baseline |
| `trace.json` | The [export](export.md) of the recovered run |
| `.agentguard-demo` | Marks the directory as one of the demo |

| Option | Meaning |
| --- | --- |
| `--output DIRECTORY` | Write to this directory instead. It must be new, empty, or that of an earlier demo |
| `--reset` | Delete the files of an earlier demo first, and nothing else. Your own results in `demo.sqlite` are lost |
| `--json` | Print one JSON document |

Without `--reset`, a repeated demo adds its runs and evaluations to `demo.sqlite`, and replaces `trace.json`. The name `demo` moves to the new evaluation of the current version.

The demo never uses [your database](cli.md#database), and refuses `--database-url`. It ignores `AGENTGUARD_DATABASE_URL`.

## Look at the results

Tell the other commands to use the database of the demo. In a POSIX shell:

```bash
export AGENTGUARD_DATABASE_URL=agentguard-demo/demo.sqlite
```

In PowerShell:

```powershell
$env:AGENTGUARD_DATABASE_URL = "agentguard-demo/demo.sqlite"
```

The path is relative, so stay in the same directory. `RUN_ID` is an ID that the demo printed, or its first characters.

| To see | Command |
| --- | --- |
| All runs, newest first | `agentguard list-runs --table` |
| The model calls and tools of a run | `agentguard inspect-run RUN_ID` |
| Where a run failed | `agentguard inspect-run RUN_ID --failures` |
| The stored events | `agentguard show-trace RUN_ID` |
| Times and tokens | `agentguard metrics RUN_ID` |
| The evaluations, and the name of the baseline | `agentguard list-evaluations` |
| The cases that the second version fails | `agentguard show-evaluation latest --failures` |
| The regression | `agentguard compare demo latest --tolerance duration_seconds=2`, which exits with 1 |

The tolerance is there because runs of the demo take so little time that a busy computer would change the result for the duration.

The demo records more runs than the three scenarios, because each evaluation runs the agent once for each test case. `latest` is therefore a run of the last evaluation.

To use your own database again, run `unset AGENTGUARD_DATABASE_URL`, or `Remove-Item Env:AGENTGUARD_DATABASE_URL` in PowerShell.

The [quickstart](quickstart.md) does the test, the evaluation, and the comparison by hand.

## Adapt it

The source is in [`examples/demo`](../examples/demo/README.md). Copy that directory from a clone, and change one part at a time:

1. **Your agent.** With LangChain, LangGraph, or the OpenAI Agents SDK, use its [integration](../README.md#framework-integrations). Without a framework, keep `recording.py`, and wrap your model and your tools as `ask` in `research_assistant.py` does.
2. **Your target.** `run` in `research_assistant.py` connects the agent to `test` and `evaluate`. See [targets](testing.md#targets).
3. **Your cases.** Replace the questions in `suite.json`, and the scores in `evaluators.json`. See [testing](testing.md) and [evaluators](evaluators.md).
4. **Your prices.** Replace `pricing.json`. See [estimated cost](metrics.md#estimated-cost).
5. **Your build.** `check_regression.py` compares two versions in one script. See [regression testing](regression-testing.md#in-ci).

A real model does not answer the same way every time. Compare its parts with `contains` or an evaluator rather than the whole text.
