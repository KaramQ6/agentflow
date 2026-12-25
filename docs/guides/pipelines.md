# Pipelines

A pipeline is a graph of agents. `depends_on` draws the arrows; agentflow works out the rest.

```python
pipe = Pipeline(llm=llm)
pipe.add(research)
pipe.add(facts)                                       # runs at the same time as research
pipe.add(writer, depends_on=["research", "facts"])    # receives both in `context`
print(pipe.explain())                                 # the resolved graph; calls no model
```

An agent sees only what it declared: `context` holds the output of its own dependencies and
nothing else.

## Level or eager

Agents are grouped into levels. By default a level starts when the one before it has finished.
That is easy to reason about, but one slow agent holds back work that does not need it.

```python
pipe = Pipeline(llm=llm, schedule="eager")
```

Eager starts each agent as soon as its own dependencies are done. In
`benchmarks/overhead.py`, on 20 random 12-agent graphs with uneven agents, it was 1.30x
faster at the median, 1.55x at best and 1.00x at worst. A chain, or one level and a final
agent, gains nothing.

The answer, the order of `result.results` and what each agent sees are the same in both modes.
Two things differ:

- A condition sees only the agent's own dependencies. In level mode it sees everything that
  has finished.
- When an agent fails, running agents in other branches are cancelled too, not only those in
  its level.

## Limits, timeouts and retries

```python
pipe = Pipeline(llm=llm, max_concurrency=5, retry_failed_agents=2)
pipe.add(slow_agent, timeout=30)
```

- `max_concurrency` limits the agents running at once. Without it, 40 independent agents open
  40 requests.
- `timeout` raises `AgentTimeoutError` and cancels whatever the agent was waiting for.
- `retry_failed_agents` starts a failed agent again from the top, after 1 s, 2 s and so on. If
  it has tools that change something, use an [effect ledger](effects.md).

Separately, `LLM(max_retries=2)` repeats a request after a connection error or HTTP 408, 409,
429 or 5xx. Other errors, such as a wrong key, fail at once. If one agent fails for good, the
agents beside it are cancelled instead of being paid for.

## Conditions

```python
pipe.add(classifier)
pipe.add(urgent, depends_on=["classifier"], condition=lambda c: "urgent" in c["classifier"])
```

A skipped agent counts as finished: agents that depend on it still run, without its key in
their `context`. Read it with `context.get("urgent")`.

## Typed output

```python
class Report(BaseModel):
    title: str
    confidence: float

@Agent(name="analyst", role="Analyst", output_schema=Report, output_retries=2)
async def analyst(task, context):
    return f"Analyze: {task}"
```

The schema is added to the prompt and the reply is validated. If it fails, the model sees the
errors and tries again, up to `output_retries` times (default 1). Dependents receive a dict, and
the same dict is in `result.results["analyst"].data`.

## Caching and rate limits

```python
from agentflow import InMemoryCache, RateLimiter

llm = LLM(
    model="...",
    cache=InMemoryCache(default_ttl=3600),                         # or RedisCache(url=...)
    rate_limiter=RateLimiter(requests_per_minute=60, max_concurrent=5),
)
```

Identical requests that are in flight together are sent once. Cached replies cost nothing and
set `cached` on the result.

## Agents as classes

Use a class when an agent has to do more than write a prompt:

```python
from agentflow import AgentResult, BaseAgent

class DatabaseAgent(BaseAgent):
    def __init__(self, db):
        super().__init__(name="database", role="Analyst")
        self.db = db

    async def execute(self, task, context, llm):
        rows = await self.db.query(task)
        reply = await llm.generate([{"role": "user", "content": f"Explain: {rows}"}])
        return AgentResult(
            agent=self.name,
            output=reply.content,
            tokens_used=reply.tokens,
            cost=reply.cost,
            metadata={"model": reply.model},   # lets the run report models without a price
        )
```

## Which output is the result?

`result.output` belongs to the last agent added in the last level. If that level has several
agents, read `result.results["name"].output` instead.
