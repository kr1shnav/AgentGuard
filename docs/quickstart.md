# Quickstart

In about five minutes you record an agent, look at a failure, test the agent, and find a regression. The agent is the [demo](../examples/demo/README.md): its model is scripted, so you need no API key and pay nothing.

You need Python 3.11 or later, a clone of this repository, and [uv](https://docs.astral.sh/uv/) or pip.

## Install

In the directory of the repository:

```shell
uv sync
```

This installs AgentGuard without optional frameworks. The first installation downloads packages. The commands below start with `uv run`, which uses this installation.

With pip, create and activate a virtual environment, and leave out `uv run` everywhere:

| Shell | Commands |
| --- | --- |
| POSIX | `python -m venv .venv`, `source .venv/bin/activate`, `python -m pip install -e .` |
| PowerShell | `python -m venv .venv`, `.venv\Scripts\Activate.ps1`, `python -m pip install -e .` |

## Choose the database

The remaining steps run in the directory of the demo. An environment variable tells all commands which database to use. In a POSIX shell:

```bash
cd examples/demo
export AGENTGUARD_DATABASE_URL=agentguard-demo/demo.sqlite
```

In PowerShell:

```powershell
cd examples/demo
$env:AGENTGUARD_DATABASE_URL = "agentguard-demo/demo.sqlite"
```

Check the installation:

```shell
uv run agentguard doctor
```

```text
...
INFO integration:langchain: not installed (optional)
     Fix: install agentguard[langchain]
...
No problems found.
```

The database does not exist yet, which is fine. The integrations are optional, and the demo does not need them.

## Record runs

```shell
uv run python run_demo.py
```

```text
...
1. Success
   Question: How wide is the main mirror of the telescope?
   Answer:   Its main mirror is 2.4 metres wide and weighs 1.1 tonnes. (source: telescope)
   Tools:    search_documents > read_document
   Run:      completed, 94 ms, model calls: 3, tokens: 165, cost: 0.000273 USD
...
3. Intentional failure: the weather station never answers
   Question: How strong is the wind on the summit right now?
   Error:    TimeoutError [timeout]: station 'summit' did not answer within 0.05 s
   Tools:    read_weather_station (failed)
...
```

`...` stands for lines that are left out here. Your times and IDs will differ.

Starting the demo again replaces its database, and with it the results of the next steps.

## Inspect a failure

List the recorded runs, newest first:

```shell
uv run agentguard list-runs --table
```

```text
| Run      | Started             | Agent              | Framework | Status    | Duration |
| 0149f1cd | 2026-12-31 20:00:18 | research-assistant | -         | failed    | 107.1 ms |
| cf766ba4 | 2026-12-31 20:00:18 | research-assistant | -         | completed | 130.3 ms |
| 95237dc4 | 2026-12-31 20:00:18 | research-assistant | -         | completed | 93.5 ms  |
Runs 1-3 of 3
```

A command accepts the short ID from the table, or `latest`. Here the latest run is the failed one:

```shell
uv run agentguard inspect-run latest --failures
```

```text
...
Spans (3), events (8):
  agent research-assistant [88.5 ms, failed]
    tool read_weather_station [58.5 ms, failed]
  (1 of 3 spans not shown)

Failures:
  Run: TimeoutError [timeout]: station 'summit' did not answer within 0.05 s
  research-assistant: TimeoutError [timeout]: station 'summit' did not answer within 0.05 s
  research-assistant > read_weather_station: TimeoutError [timeout]: station 'summit' did not answer within 0.05 s (origin)
```

`origin` marks where the failure began: in the tool, not in the agent. Without `--failures`, you see every model call and tool.

## Test the agent

`suite.json` has three questions with the expected answers and tools. `research_assistant:run` is the function that runs the agent:

```shell
uv run agentguard test suite.json --target research_assistant:run
```

```text
PASSED mirror-width (0.101 s)
PASSED guided-tours (0.131 s)
PASSED live-wind (0.109 s)
3 cases: 3 passed
```

`live-wind` passes because its case expects the failed run.

## Find a regression

Evaluate the agent and store the result. Then give the result the name `main`:

```shell
uv run agentguard evaluate suite.json --target research_assistant:run --evaluators evaluators.json --pricing pricing.json
uv run agentguard set-baseline main latest
```

`run_v2` is a new version with shorter instructions. Evaluate it in the same way, and compare it with the baseline:

```shell
uv run agentguard evaluate suite.json --target research_assistant:run_v2 --evaluators evaluators.json --pricing pricing.json
uv run agentguard compare main latest  # exits with 1
```

The comparison shows:

```text
...
Metrics:
  pass_rate: 1 -> 0.3333, -66.7%, REGRESSION
...
  total_tokens: 435 -> 173, -60.2%, improvement
  estimated_cost: 0.000659 -> 0.000357, -45.8%, improvement
...
  phrase_coverage/completeness: 1 -> 0, -100.0%, REGRESSION
  tool_selection/tool_selection: 1 -> 0.7778, -22.2%, REGRESSION

Cases:
  guided-tours: REGRESSION: the status changed from passed to failed; tools [search_documents, read_document, read_document] -> [search_documents]
  mirror-width: REGRESSION: the status changed from passed to failed; tools [search_documents, read_document] -> [search_documents]

Result: REGRESSION
```

The new version is cheaper, but it no longer reads the documents, so its answers are wrong. `compare` exits with 1, which fails a build. To see the code, run `echo $?` in a POSIX shell, or `$LASTEXITCODE` in PowerShell.

## Next steps

- Record your own agent with an integration for [LangChain](integrations/langchain.md), [LangGraph](integrations/langgraph.md), or the [OpenAI Agents SDK](integrations/openai-agents.md). For an agent without a framework, start from `recording.py` of the [demo](../examples/demo/README.md#files).
- Write [test cases](testing.md) and choose [evaluators](evaluators.md).
- See all commands in the [CLI reference](cli.md).
- If something does not work, see [troubleshooting](troubleshooting.md).
