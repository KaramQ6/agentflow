# Side Effects Run Once

An agent calls `charge_card(customer="ali", amount=50)`. The card is charged. The next LLM call
fails, and `Pipeline(retry_failed_agents=1)` runs the agent again from the top. The model asks for
the same charge, and the card would be charged a second time.

Mark tools that change the outside world, and that does not happen:

```python
from agentflow import tool

@tool(effect="write")
async def charge_card(customer: str, amount: int) -> str:
    """Charge a customer's card."""
    return await payments.charge(customer, amount)
```

[Tools](tools.md#declare-what-a-tool-does) explains `"read"`, `"write"` and unmarked tools. This
page is about what happens to a write.

## How it decides

Each write gets a key from the run, the agent, the tool, the validated arguments, and how many
times this attempt has already made that same call. So asking for "forward 1 m" twice moves twice,
and a retry of the agent moves zero more times.

| The ledger has | What happens |
|---|---|
| nothing | the call is recorded as started and the tool runs |
| a result | the stored result is returned; the tool does not run |
| a failure | the tool said it failed, so it runs again |
| a start and no end | nobody knows whether it happened: `EffectUncertainError` |

A tool that raises an error has failed. A tool that is cancelled, or raises `TimeoutError`, has
no known end: the other side may have acted before the answer was lost.

## Which ledger

Every run has a ledger in memory. To survive a restart, for example when an approval is answered
by another process, use a file:

```python
from agentflow.effects import SqliteLedger

pipe = Pipeline(llm=llm, retry_failed_agents=2, effect_ledger=SqliteLedger("effects.db"))
```

It needs no extra package, and several processes may share it. Two separate `run()` calls are two
effects, because the run is part of the key.

## When you get `EffectUncertainError`

Neither the pipeline nor a supervisor retries it, and no model gets to decide. The error names the
tool and the key. Look at the outside world, such as your payment provider's dashboard. If it did
happen, record that before you run again:

```python
from agentflow.effects import EffectStatus

await ledger.settle(err.key, EffectStatus.DONE, "verified manually")
```

## Limits

- An effect that happened is never undone. That needs undo logic for each tool.
- Workers of a `Swarm` or `SupervisorAgent` that are plain tools are called directly and are not
  covered. Workers that are agents are.

Design records: [ADR 0004](../adr/0004-effect-ledger-for-side-effecting-tools.md) and
[ADR 0006](../adr/0006-tool-effects.md).
