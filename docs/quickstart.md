# Quickstart

In about five minutes you run a demo, look at a failure, test the agent, and find a regression. The agent is that of the [demo](demo.md): its model is scripted, so you need no API key and pay nothing.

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

## Run the demo

All remaining steps run in the directory with the source of the demo:

```bash
cd examples/demo
```

```shell
uv run agentguard demo
```

```text
...
3. Intentional failure: the weather station never answers
   Question: How strong is the wind on the summit right now?
   Error:    TimeoutError [timeout]: station 'summit' did not answer within 0.05 s
   Tools:    read_weather_station (failed)
...
4. Evaluation: the agent and a new version of it, with the same test cases
   Current:  3 of 3 cases passed
   New:      1 of 3 cases passed
   Result:   regression
...
```

`...` stands for lines that are left out here. Your times and IDs will differ.

The demo recorded three scenarios, evaluated two versions of the agent, and compared them. You now look at the results, and then do the same by hand. Starting the demo again adds to its database; `--reset` starts with a new one and deletes the results of the next steps.

## Choose the database

An environment variable tells all commands to use the database of the demo. In a POSIX shell:

```bash
export AGENTGUARD_DATABASE_URL=agentguard-demo/demo.sqlite
```

In PowerShell:

```powershell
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

The integrations are optional, and the demo does not need them.

## Inspect a failure

List the last three runs, newest first. There are more than the three scenarios, because each evaluation runs the agent once for each test case:

```shell
uv run agentguard list-runs --table --limit 3
```

```text
| Run      | Started             | Agent              | Framework | Status    | Duration |
| 0149f1cd | 2026-12-31 20:00:18 | research-assistant | -         | failed    | 107.1 ms |
| cf766ba4 | 2026-12-31 20:00:18 | research-assistant | -         | completed | 130.3 ms |
| 95237dc4 | 2026-12-31 20:00:18 | research-assistant | -         | completed | 93.5 ms  |
Runs 1-3 of 9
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

The demo did these steps for you; now do them yourself. Evaluate the agent and store the result. Then give the result the name `main`:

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
