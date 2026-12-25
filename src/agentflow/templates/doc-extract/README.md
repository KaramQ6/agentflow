# {{project_name}}

Turns invoices in any language into validated JSON. If the lines do not add up to the total, the
error goes back to the model, which gets two more tries.

```
python demo.py
```

The demo runs offline with scripted replies. To use a real model, copy `.env.example` to
`.env`, fill in one block, and run:

```
python app.py data invoices.jsonl
```

## Change it

- Extract something else: edit the fields and the rule in `schema.py`.
- Go faster or slower: `MAX_AT_ONCE` in `app.py`.
- PDFs and scans: convert them to text first, then pass the text.

## Test it

```
pip install -e ".[dev]"
pytest
```

The tests use `agentflow.testing.FakeLLM`: no key, no network, the same result every time.
