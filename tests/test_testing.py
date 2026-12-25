"""The fake users will build their own tests on has to be right itself."""

from __future__ import annotations

import pytest

from agentflow import Agent, BudgetExceededError, InMemoryCache, LLMError, Pipeline, tool
from agentflow.testing import FakeLLM, tool_call

HI = [{"role": "user", "content": "hi"}]


async def test_replies_come_from_rules_then_the_script():
    llm = FakeLLM(["scripted"], rules={"special": "ruled", "twice": ["one", "two"]})
    ask = lambda text: llm.generate([{"role": "user", "content": text}])  # noqa: E731
    assert (await ask("special")).content == "ruled"
    assert [(await ask("twice")).content for _ in range(2)] == ["one", "two"]
    assert (await ask("other")).content == "scripted"
    with pytest.raises(AssertionError, match="ran out of replies"):
        await ask("twice")
    with pytest.raises(AssertionError, match="no reply for request 5.*other"):
        await ask("other")


async def test_functions_and_exceptions_are_replies_too():
    llm = FakeLLM([lambda messages: messages[-1]["content"].upper(), LLMError("down")])
    assert (await llm.generate(HI)).content == "HI"
    with pytest.raises(LLMError, match="down"):
        await llm.generate(HI)


async def test_usage_cost_cache_and_streaming_follow_the_real_code():
    llm = FakeLLM(["hello big world"], cache=InMemoryCache())
    first, second = await llm.generate(HI), await llm.generate(HI)
    assert first.tokens == first.prompt_tokens + first.completion_tokens > 0
    assert first.cost > 0 and second.cached and second.cost == 0
    assert len(llm.requests) == 1
    assert "".join([w async for w in llm.astream(HI)]) == "hello big world"


async def test_tool_calls_and_budgets_work_in_a_pipeline():
    @tool
    def add(a: int, b: int) -> int:
        return a + b

    @Agent(name="a", role="r", tools=[add])
    async def agent(task, context):
        return task

    result = await Pipeline(llm=FakeLLM([tool_call("add", a=1, b=2), "3"])).add(agent).run("t")
    assert result.results["a"].metadata["tool_calls"][0]["result"] == "3"
    with pytest.raises(BudgetExceededError):
        await Pipeline(llm=FakeLLM(["x"]), budget_usd=1e-9).add(agent).run("t")
