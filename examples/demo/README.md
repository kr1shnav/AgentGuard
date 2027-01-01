# Demo: a recorded research assistant

A small agent answers questions about an invented observatory. AgentGuard records it while it runs. The demo needs no API key, no network, and no packages besides AgentGuard.

```shell
python examples/demo/run_demo.py
```

For a guided tour with the expected output, see the [quickstart](../../docs/quickstart.md). With uv, put `uv run` in front of this and the other commands. The demo runs three scenarios and ends with commands that you can copy:

| Scenario | What happens |
| --- | --- |
| Success | The agent searches, reads the best document, and answers |
| Recovered | The index lists a document that was removed. The tool raises an error, and the agent reads the next document |
| Intentional failure | A weather station does not answer, the tool raises a `TimeoutError`, and the run fails. The demo still exits with 0 |

## What is real and what is not

- The agent loop, the tools, their errors, and all times are real. Each event is stored when it happens. Because the model and the tools are so fast, most of the time of a run is spent on storing its events.
- The model is scripted: `scripted-research-1` follows fixed rules instead of calling a language model. Its answers, tool calls, and token counts are the same in every run.
- Its tokens are words separated by whitespace, counted in its messages and replies.
- The weather station does not exist. The tool waits 0.05 seconds for a measurement that never comes.
- The prices in `pricing.json` and all facts in `documents` are invented.

## Files

| File | Content |
| --- | --- |
| `research_assistant.py` | Tools, scripted model, agent loop, and the targets `run` and `run_v2` |
| `recording.py` | Records an agent loop with AgentGuard. Start here to integrate your own |
| `run_demo.py` | Runs the scenarios and shows the recorded figures |
| `check_regression.py` | Compares two versions of the agent, for example in CI |
| `documents` | The texts that the tools search and read |
| `suite.json` | Test cases, one of which expects a failed run |
| `evaluators.json`, `pricing.json` | Scores and prices for `agentguard evaluate` |

## Output

The demo writes a database, `demo.sqlite`, and an exported trace, `trace.json`, to `agentguard-demo` in the current directory, or to the directory given with `--output`. It never uses your default database. A new run replaces both files, including the results of commands that you ran with this database. A directory with any other file is refused.

## Testing the agent

`run_v2` is a new version with shorter instructions. It uses fewer tokens, but no longer reads the documents, so its answers lack the facts. Run these commands in `examples/demo`:

```shell
agentguard --database-url demo.sqlite test suite.json --target research_assistant:run
agentguard --database-url demo.sqlite test suite.json --target research_assistant:run_v2  # exits with 1
agentguard --database-url demo.sqlite evaluate suite.json --target research_assistant:run --evaluators evaluators.json --pricing pricing.json
```

## Finding a regression

To see what became worse, evaluate both versions and compare them:

```shell
agentguard --database-url demo.sqlite set-baseline main latest
agentguard --database-url demo.sqlite evaluate suite.json --target research_assistant:run_v2 --evaluators evaluators.json --pricing pricing.json
agentguard --database-url demo.sqlite compare main latest  # exits with 1
```

The commands create `demo.sqlite` in this directory. To add the results to those of the demo, use the path that `run_demo.py` prints.

In CI, one script can do the same through the Python interface, without a database that you keep between builds:

```shell
python examples/demo/check_regression.py                  # exits with 1, because run_v2 is worse
python examples/demo/check_regression.py --candidate run  # exits with 0
```

Run it in the directory of the repository. It writes `regression.sqlite` and the report `regression.json`, which has the fields of `compare --json`, to `agentguard-regression` or the directory given with `--output`. Its exit codes are those of [`compare`](../../docs/cli.md#exit-codes). To use it in your project, replace the targets and the three JSON files.
