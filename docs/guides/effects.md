# Side Effects Run Once

## The problem

An agent calls `charge_card(customer="ali", amount=50)`. The card is charged.
The next LLM call fails, the agent gives up, and `Pipeline(retry_failed_agents=1)`
runs the agent again from the top. The model asks for the same charge, and the
card is charged a second time. Retries are safe for reads and unsafe for writes.

## The fix

Mark the tools that change the outside world, and give the pipeline a ledger:

```python
from agentflow import Agent, Pipeline, tool
from agentflow.effects import InMemoryLedger

@tool(side_effect=True)
async def charge_card(customer: str, amount: int) -> str:
    """Charge a customer's card."""
    return await payments.charge(customer, amount)

@Agent(name="billing", role="Billing", tools=[charge_card])
async def billing(task: str, context: dict) -> str:
    return task

pipe = Pipeline(llm=llm, retry_failed_agents=2, effect_ledger=InMemoryLedger())
pipe.add(billing)
```

Read tools stay as they are: no flag, no ledger traffic. Without
`effect_ledger`, nothing changes.

## How it decides

Each side-effecting call gets a key: a hash of the run id, the agent name, the
tool name and the validated arguments. `{"amount": "50"}` and `{"amount": 50}`
give the same key when the schema coerces them. Before the tool runs, the call
claims its key:

| Ledger has | What happens |
|---|---|
| nothing | the call owns the key (`PENDING`) and the tool runs |
| `DONE` | the stored result is returned; the tool does not run |
| `FAILED` | the tool reported failure last time, so it runs again |
| `PENDING` | an earlier attempt started and never finished: `EffectUncertainError` |

After the tool returns, the record becomes `DONE` with the result string. If
the tool raises, it becomes `FAILED`. If the call is cancelled (agent timeout,
crash), it stays `PENDING`.

If the ledger itself fails (a locked database, a full disk), the tool does not
run, and the agent sees an `Error:` observation like any failed tool.

## Which ledger

- `InMemoryLedger`: one process. Covers retries inside a run. Lost on restart.
- `SqliteLedger("effects.db")`: one SQLite file (stdlib, no extra dependency).
  Survives restarts, so it also covers `resume()` after a HITL pause in a new
  process. Several processes may share the file.

The same call in two separate `run()` calls is two effects: the run id is part
of the key. Two different agents making the same call are two effects too.

## When you get `EffectUncertainError`

The library cannot know whether a half-finished charge reached the bank, so it
does not guess, and the pipeline does not retry it. The error names the tool
and the effect key. Check the outside world (your payment provider's dashboard,
the email outbox), then either settle the key yourself and re-run, or accept
that it happened:

```python
from agentflow.effects import EffectStatus

await ledger.settle(err.key, EffectStatus.DONE, "verified manually")
```

## Limits

- No compensation: an effect that happened is never undone automatically.
  That needs per-tool undo logic.
- `Swarm` and `swarm_routing` call tools directly and are not covered.
- Inside one attempt, the agent's duplicate guard already blocks a repeated
  identical call, so a failed write is retried by the pipeline, not by the model.

## Why this matters

"When Tool Calls Succeed but Workflows Fail" (arXiv 2609.15397) catalogs eight
external-effect anomalies, duplicated effects among them, and finds that MCP
tool annotations cannot express the guarantees needed to rule them out.
RetryBench (arXiv 2610.15884) shows models misuse idempotency keys depending on
how a key is described. The library, not the model, has to own this.

## Measured

`benchmarks/effect_faults.py` injects one fault per trial (none, an LLM failure
after the charge, or a charge that raises once) with `retry_failed_agents=2`:

| Configuration | Duplicated charges | Missing charges | Uncertain |
|---|---|---|---|
| No ledger (0.7.1) | 336 | 0 | 0 |
| InMemoryLedger | 0 | 0 | 0 |

1000 trials, seed 0. The counts are deterministic for a given seed.

Design record: [ADR 0004](../adr/0004-effect-ledger-for-side-effecting-tools.md).
