# agentflow

**Run LLM agents in parallel, with a spending limit that holds.**

agentflow is a small, typed Python library. You write agents as functions and say which
depends on which. It runs everything that can run at the same time, stops before a run
passes its budget, and pauses when a person has to approve something.

```bash
pip install agentflowkit
agentflowkit new quickstart
cd quickstart
python demo.py        # offline: no API key, no network
```

| I want to | Read |
|---|---|
| Write my first pipeline | [Getting started](getting-started.md) |
| Connect OpenAI, Claude, Gemini, Groq or a local model | [Providers](providers.md) |
| Start from a working project, or run one from a shell | [Command line and templates](guides/cli.md) |
| Control order, speed, retries and conditions | [Pipelines](guides/pipelines.md) |
| Let agents call functions | [Tools](guides/tools.md), [built-in tools](guides/toolkit.md), [MCP servers](guides/mcp.md) |
| Limit and track cost | [Cost and streaming](guides/cost-streaming.md) |
| Make a person approve an action | [Approvals](guides/approvals.md) |
| Stop a retry from charging twice | [Side effects run once](guides/effects.md) |
| Test without a model | [Testing](guides/testing.md) |
| Serve it over HTTP or MQTT | [Serving](guides/serving.md) |
