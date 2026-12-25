# agentflow

[![PyPI version](https://badge.fury.io/py/agentflowkit.svg)](https://pypi.org/project/agentflowkit/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/KaramQ6/agentflow/blob/main/LICENSE)

**Run LLM agents in parallel, with a spending limit that holds.**

agentflow is a small, typed Python library. You write agents as functions and say which
depends on which. It runs everything that can run at the same time, stops before a run
passes its budget, and pauses when a person has to approve something. It works with any
OpenAI-compatible API, in the cloud or on your own machine, and needs two packages:
`openai` and `pydantic`.

## Try it in a minute, without an API key

```bash
pip install agentflowkit
agentflowkit new quickstart
cd quickstart
python demo.py
```

```text
Demo mode: scripted replies, no model is called.

Pipeline: 3 agents, 2 levels, max 2 concurrent
Level 0 (2 agents, run in parallel):
  benefits  role=Analyst who finds the strongest benefits
  risks     role=Analyst who finds the most serious risks
Level 1 (1 agent):
  writer  role=Editor who writes short, balanced recommendations  after=[benefits, risks]

Adopt it for one team first. Fewer handoffs outweigh the risk, if on-call stays shared.

3 agents, each 0.5 s, finished in 1.0 s
224 tokens, $0.000058 at gpt-4o-mini prices
```

> The package is **`agentflowkit`**; the import is `agentflow`. The PyPI package named
> `agentflow` is a different project. Installing both in one environment breaks both, and
> `agentflowkit doctor` tells you if that happened.

## The whole idea in one file

```python
import asyncio

from agentflow import LLM, Agent, Pipeline

llm = LLM(model="gpt-6-luna")  # reads OPENAI_API_KEY


@Agent(name="benefits", role="Analyst")
async def benefits(task, context):
    return f"List the three strongest benefits of: {task}"


@Agent(name="risks", role="Analyst")
async def risks(task, context):
    return f"List the three most serious risks of: {task}"


@Agent(name="writer", role="Editor")
async def writer(task, context):
    return f"Recommend for or against {task}.\n{context['benefits']}\n{context['risks']}"


pipe = Pipeline(llm=llm, budget_usd=0.05)
pipe.add(benefits).add(risks)  # these two run at the same time
pipe.add(writer, depends_on=["benefits", "risks"])

result = asyncio.run(pipe.run("a four-day work week"))
print(result.output)
print(f"{result.wall_time:.1f} s, ${result.total_cost:.6f}")
```

## Start from a template

`agentflowkit new NAME` creates a small project with a demo, tests and a README. Every demo
and every test runs offline.

| Template | What you get |
|---|---|
| `quickstart` | Two analysts in parallel, then a writer |
| `tool-agent` | One agent that calls your Python functions |
| `research-brief` | Many sources at once, a gap check, a hard budget |
| `approval-gate` | A refund that waits for a person and never runs twice |
| `doc-extract` | Invoices in any language to validated JSON |
| `iot-monitor` | Sensor stream, typed thresholds, triage agents, MQTT |

## Use any provider

Set `model`, `base_url` and `api_key`. The rest of your code stays the same.

| Provider | `base_url` |
|---|---|
| OpenAI | leave it out |
| Anthropic | `https://api.anthropic.com/v1/` |
| Google Gemini | `https://generativelanguage.googleapis.com/v1beta/openai/` |
| Groq | `https://api.groq.com/openai/v1` |
| OpenRouter | `https://openrouter.ai/api/v1` |
| DeepSeek | `https://api.deepseek.com` |
| Mistral | `https://api.mistral.ai/v1` |
| Ollama (local) | `http://localhost:11434/v1` |
| vLLM (local) | `http://localhost:8000/v1` |

Azure, proxies and custom authentication work by passing your own client:
`LLM(client=AsyncAzureOpenAI(...))`. Provider differences, and what has been tested, are in
the [provider guide](https://github.com/KaramQ6/agentflow/blob/main/docs/providers.md).

## What it does for you

- **Runs independent agents at the same time.** Four 0.3-second calls in two levels finish
  twice as fast as in a chain. With `schedule="eager"`, an agent starts the moment its own
  inputs are ready, which made random 12-agent graphs a further 1.3x faster (median).
- **Keeps to a budget.** Each call reserves the most it could cost before it is sent. If that
  does not fit, the run stops and you keep the results that were already paid for.
- **Does not repeat side effects.** With a ledger, a retried agent does not charge a card
  twice. In 1,000 runs with injected faults: 336 duplicate charges without it, 0 with it.
- **Waits for people.** A tool call that needs approval pauses the run. You can resume it
  later, from another process if the state is in Redis or a file.
- **Returns typed data.** Give an agent a Pydantic model. A reply that does not validate goes
  back to the model with the error.
- **Calls tools.** Any typed function, the [built-in ones](https://github.com/KaramQ6/agentflow/blob/main/docs/guides/toolkit.md),
  or the tools of an [MCP server](https://github.com/KaramQ6/agentflow/blob/main/docs/guides/mcp.md).
- **Can be tested.** `agentflow.testing.FakeLLM` replaces the network and nothing else, so
  your tests are free, fast and give the same result every time.
- **Adds little time of its own.** Under 0.1 ms per agent and per tool call on a laptop;
  the model's answer takes thousands of times longer.

The numbers come from
[`benchmarks/`](https://github.com/KaramQ6/agentflow/tree/main/benchmarks). They use a fake
model, on one Windows laptop with Python 3.13. Run them on your own machine.

Retries with backoff, timeouts, caching, rate limits, conditions, streaming, memory, hooks
and OpenTelemetry are included too. See the
[guides](https://github.com/KaramQ6/agentflow/tree/main/docs/guides).

## Command line

```bash
agentflowkit templates                    # list the templates
agentflowkit explain app:pipe             # show the graph; calls no model
agentflowkit run app:pipe "your task"     # answer on stdout, progress on stderr
agentflowkit doctor                       # check the installation
```

## When not to use it

- You need workflows that survive a crash at any step. Only approval pauses are saved here;
  use a durable workflow engine such as Temporal.
- You want document loaders, vector stores or ready-made personas. Larger frameworks have them.
- Your provider has no OpenAI-compatible endpoint.
- You make one call with one prompt. The provider's SDK is enough.

## Learn more

- [Getting started](https://github.com/KaramQ6/agentflow/blob/main/docs/getting-started.md) and
  [guides](https://github.com/KaramQ6/agentflow/tree/main/docs/guides)
- [Examples](https://github.com/KaramQ6/agentflow/tree/main/examples), including an MQTT drone
  monitor and an agent that writes and compiles C++
- [What is stable](https://github.com/KaramQ6/agentflow/blob/main/PUBLIC_API.md),
  [design decisions](https://github.com/KaramQ6/agentflow/tree/main/docs/adr) and
  [changelog](https://github.com/KaramQ6/agentflow/blob/main/CHANGELOG.md)
- [Contributing](https://github.com/KaramQ6/agentflow/blob/main/CONTRIBUTING.md) and
  [reporting a vulnerability](https://github.com/KaramQ6/agentflow/blob/main/SECURITY.md)

MIT licensed.
