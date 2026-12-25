# Testing

`FakeLLM` stands in for `LLM`. It replaces the network call and nothing else, so budgets,
caching, tools, validation and token accounting run the real code.

```python
from agentflow import Pipeline
from agentflow.testing import FakeLLM, tool_call

async def test_the_agent_looks_up_the_order():
    llm = FakeLLM([tool_call("find_order", order_id="A-100"), "It has shipped."])
    result = await Pipeline(llm=llm).add(support).run("Where is order A-100?")
    assert result.output == "It has shipped."
    assert "A-100" in str(llm.requests[-1]["messages"])
```

A list of replies is used in order. When agents run in parallel, their order is not fixed, so
match on the text of the conversation instead:

```python
llm = FakeLLM(rules={
    r"Editor": "final text",
    r"Analyst": ["first answer", "second answer"],     # used up in order
})
```

The first matching pattern wins. The text includes each agent's `role`, which makes a good key.

A reply can be a string, `tool_call(...)`, `tool_calls((name, args), ...)`, an exception, or a
function of the messages. A request that nothing matches fails the test and shows its text.

| To test | Use |
|---|---|
| what was sent | `llm.requests` |
| that work overlaps | `FakeLLM(..., latency=0.1)` and `result.wall_time` |
| a budget | `Pipeline(budget_usd=...)`; the default model has a price |
| how failure is handled | `FakeLLM([LLMError("down")])` |

`agentflow.testing` is an opt-in module: it may change between minor versions.
