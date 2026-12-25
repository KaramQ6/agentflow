# {{project_name}}

Reads every file in `data/` at the same time, checks the notes for gaps, looks again only if
something is missing, and writes a brief. The run stops before it can pass its budget.

```
python demo.py
```

The demo runs offline with scripted replies. To use a real model, copy `.env.example` to
`.env`, fill in one block, and run:

```
agentflowkit run app:pipe "Which measure should we fund first?"
```

## Change it

- Use your own sources: put Markdown files in `data/`. Each one gets its own reader.
- Change the limit: `BUDGET_USD` in `app.py`. The model needs a known price; for a local or
  new model set `AGENTFLOW_PRICE` in `.env`.

## Test it

```
pip install -e ".[dev]"
pytest
```

The tests use `agentflow.testing.FakeLLM`: no key, no network, the same result every time.
