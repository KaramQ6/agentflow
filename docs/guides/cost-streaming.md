# Cost & Streaming

## Cost tracking

Every result carries an estimated USD cost, computed from built-in per-model
pricing and the actual prompt/completion token split.

```python
result = await pipe.run("Summarize the news")

agent = result.get("summarizer")
print(f"Agent cost:    ${agent.cost:.6f}")
print(f"Pipeline cost: ${result.total_cost:.6f}")
```

Cache hits bill nothing, so their `cost` is `0.0` while token counts remain for
reference.

Prices use longest-prefix matching, so `gpt-4o-2024-08-06` resolves to `gpt-4o`.

### Models with no price

A model that is not in the pricing table costs `0.0`. For a local Ollama or
vLLM model that is the truth; for a hosted model it is a placeholder, and
`total_cost` is an undercount. agentflow never lets that pass silently — the
model is logged once per process, and the run reports it:

```python
if result.unpriced_models:
    print(f"no price for: {result.unpriced_models}")
```

### Custom or self-hosted models

`register_price()` is the authoritative override. The bundled table is
indicative and drifts as providers change their prices, so anything you bill
against should be registered explicitly:

```python
from agentflow import register_price

register_price("my-finetuned-model", prompt_per_1m=0.50, completion_per_1m=1.50)
```

## Budgets

`budget_usd` is a hard ceiling on a single run. Before each LLM call agentflow reserves the most
that call could cost: the whole prompt plus `max_tokens` of output. If that does not fit beside
what is spent and what other running calls have reserved, the call is not sent. The error carries
the work that already completed, so you keep what you paid for:

```python
from agentflow import BudgetExceededError

pipe = Pipeline(llm=llm, budget_usd=0.25)
try:
    result = await pipe.run("Analyze the filing")
except BudgetExceededError as exc:
    print(f"stopped at ${exc.spent_usd:.4f} of ${exc.budget_usd:.2f}")
    result = exc.partial_result

for name, agent_result in result.results.items():
    print(name, agent_result.cost)
```

- The run usually stops a little under the ceiling, because it reserves the worst case. A lower
  `max_tokens` lets it get closer.
- The model needs a price, or the run is refused. For a local model,
  `register_price("llama3.2", 0, 0)`.
- The limit is as good as the price. Charges the table does not know, such as higher rates for
  long prompts, are listed under [Prices](../providers.md#prices).
- A reply that reports no usage is charged at the full reserved amount.
- The stop is final for the run: an agent that catches the error cannot keep spending. The
  total includes attempts whose result was discarded, such as a failed attempt.

See [ADR 0005](../adr/0005-hard-budget-by-reservation.md).

## Token streaming

For interactive UIs, stream the model's output token-by-token with
`LLM.astream()`:

```python
messages = [
    {"role": "system", "content": "You are concise."},
    {"role": "user", "content": "Explain async pipelines in one line."},
]
async for token in llm.astream(messages):
    print(token, end="", flush=True)
```

`astream()` honours the rate limiter but does not cache or retry (both are
ambiguous mid-stream); use `generate()` for those.

See the full API in the [reference](../reference.md).
