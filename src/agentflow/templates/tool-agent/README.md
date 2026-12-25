# {{project_name}}

An agent that answers questions by calling tools: yours, a calculator and a clock.

```
python demo.py
```

The demo runs offline with scripted replies. To use a real model, copy `.env.example` to
`.env`, fill in one block, and run:

```
agentflowkit run app:pipe "What are our lamps worth at 19.50 each?"
```

## Change it

- Add a tool: write a typed function with `@tool` in `tools.py` and list it in `app.py`.
- An exception from a tool goes back to the model as text, so make the message helpful.
- More tools: `agentflow.toolkit` has `http_get` and `file_tools`; `agentflow.contrib.mcp`
  connects MCP servers.

## Test it

```
pip install -e ".[dev]"
pytest
```

The tests use `agentflow.testing.FakeLLM`: no key, no network, the same result every time.
