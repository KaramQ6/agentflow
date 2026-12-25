# {{project_name}}

A support agent that looks up orders on its own but cannot refund money until a person agrees.
The paused run is saved to `.state/`, so the answer can come later and from another process.

```
python demo.py
```

The demo runs offline with scripted replies. To use a real model, copy `.env.example` to
`.env`, fill in one block, and run:

```
agentflowkit run app:pipe "Order A-100 arrived damaged, please refund it"
python approve.py SESSION yes
```

## Change it

- Choose what needs approval: `ApprovalPolicy` in `app.py` takes tool names or a function.
- Call your payment API: the marked line in `tools.py`. Keep `side_effect=True`; it is what
  stops a retry from refunding twice.
- Several servers: replace `FileMemory` with `RedisContext` from `agentflow.memory`.

## Test it

```
pip install -e ".[dev]"
pytest
```

The tests use `agentflow.testing.FakeLLM`: no key, no network, the same result every time.
