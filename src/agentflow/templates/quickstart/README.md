# {{project_name}}

Two analysts work at the same time and a writer combines their findings.

```
python demo.py
```

The demo runs offline with scripted replies. To use a real model, copy `.env.example` to
`.env`, fill in one block, and run:

```
agentflowkit run app:pipe "moving our database to the cloud"
```

## Change it

- Edit a prompt: each agent in `app.py` is a function that returns one.
- Add an agent: write a function with `@Agent`, then `pipe.add(it, depends_on=[...])`.
- See the order: `agentflowkit explain app:pipe`.

## Test it

```
pip install -e ".[dev]"
pytest
```

The tests use `agentflow.testing.FakeLLM`: no key, no network, the same result every time.
