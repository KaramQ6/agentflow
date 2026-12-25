"""What LLM actually puts on the wire, and what it makes of the replies servers send.

These run the real OpenAI SDK over an in-memory transport, so its own retries and
parsing are part of what is tested.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import openai

try:  # openai 3.x switched its HTTP client to httpx2; 1.x and 2.x use httpx
    import httpx2 as httpx
except ImportError:
    import httpx

import pytest

from agentflow import (
    LLM,
    Agent,
    ApprovalPolicy,
    InMemoryCache,
    InMemoryContext,
    LLMError,
    Pipeline,
    RateLimiter,
    register_price,
    tool,
)

USAGE = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
HI = [{"role": "user", "content": "hi"}]


def reply(message=None, **overrides):
    body = {
        "id": "x", "object": "chat.completion", "created": 1, "model": "gpt-4o-mini",
        "choices": [{
            "index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": "ok", **(message or {})},
        }],
        "usage": USAGE,
    }
    return httpx.Response(200, json={**body, **overrides})


def call(arguments='{"n": 1}', call_id="c1", name="echo", **extra):
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": arguments}, **extra}


class Server:
    """Answers with *responses* in turn, repeating the last, and records every request."""

    def __init__(self, *responses, delay=0.0):
        self.responses = list(responses)
        self.delay = delay
        self.bodies = []

    async def __call__(self, request):
        self.bodies.append(json.loads(request.content))
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.responses[min(len(self.bodies), len(self.responses)) - 1]

    def llm(self, base_url="https://llm.example/v1", **kwargs):
        client = openai.AsyncOpenAI(
            api_key="test", base_url=base_url, max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(self)),
        )
        return LLM(client=client, retry_base_delay=0, retry_jitter=False, **kwargs)


# ── Request parameters ────────────────────────────────────────────────────────


@pytest.mark.parametrize(("base_url", "field"), [
    ("https://api.openai.com/v1", "max_completion_tokens"),
    ("https://my-resource.openai.azure.com/openai/v1/", "max_completion_tokens"),
    ("https://api.anthropic.com/v1/", "max_completion_tokens"),
    ("https://api.groq.com/openai/v1", "max_tokens"),
    ("http://localhost:11434/v1", "max_tokens"),
    ("https://api.openai.com.evil.example/v1", "max_tokens"),
])
async def test_the_output_limit_uses_the_name_the_server_accepts(base_url, field):
    server = Server(reply())
    await server.llm(base_url, max_tokens=50).generate(HI)
    sent = {k for k in server.bodies[0] if k.startswith("max_")}
    assert sent == {field}, "exactly one limit may be sent; reasoning models reject the other"
    assert server.bodies[0][field] == 50


async def test_temperature_is_sent_only_when_asked_for():
    server = Server(reply())
    await server.llm().generate(HI)
    await server.llm(temperature=0.0).generate(HI)
    assert "temperature" not in server.bodies[0], "reasoning models reject any temperature"
    assert server.bodies[1]["temperature"] == 0.0, "an explicit zero is not 'unset'"


async def test_a_caller_supplied_output_limit_replaces_the_default():
    server = Server(reply())
    await server.llm().generate(HI, max_completion_tokens=7)
    assert server.bodies[0]["max_completion_tokens"] == 7
    assert "max_tokens" not in server.bodies[0], "both limits together are an error at OpenAI"


async def test_client_excludes_the_arguments_it_replaces():
    with pytest.raises(ValueError, match="either client or"):
        LLM(client=openai.AsyncOpenAI(api_key="test"), base_url="http://x")


def test_the_default_client_leaves_retries_to_agentflow():
    assert LLM(api_key="test")._client.max_retries == 0, "SDK retries would multiply ours"


# ── Retries ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("status", "requests"), [
    (400, 1), (401, 1), (404, 1), (422, 1), (408, 3), (429, 3), (500, 3), (503, 3),
])
async def test_only_errors_that_can_pass_are_retried(status, requests):
    server = Server(httpx.Response(status, json={"error": {"message": "no"}}))
    with pytest.raises(LLMError):
        await server.llm(max_retries=2).generate(HI)
    assert len(server.bodies) == requests, f"HTTP {status} sent {len(server.bodies)} requests"


async def test_a_tool_agent_does_not_repeat_a_permanent_error():
    @tool
    def echo(n: int) -> int:
        return n

    @Agent(name="a", role="r", tools=[echo])
    async def agent(task, context):
        return task

    server = Server(httpx.Response(401, json={"error": {"message": "bad key"}}))
    with pytest.raises(Exception, match="bad key"):
        await Pipeline(llm=server.llm()).add(agent).run("t")
    assert len(server.bodies) == 1, "a bad API key cannot start working on the second try"


async def test_a_long_retry_after_is_capped():
    llm = Server(reply()).llm()
    error = openai.RateLimitError(
        "slow down", body=None,
        response=httpx.Response(429, headers={"retry-after": "3600"},
                                request=httpx.Request("POST", "http://x")),
    )
    assert llm._backoff_delay(0, error) == 60.0, "a server must not be able to park us for an hour"


async def test_a_call_waiting_to_retry_holds_no_rate_limiter_slot():
    limiter = RateLimiter(requests_per_minute=100, max_concurrent=1)
    failing = Server(httpx.Response(500, json={})).llm(max_retries=1, rate_limiter=limiter)
    failing._retry_base_delay = 0.5
    task = asyncio.create_task(failing.generate(HI))
    await asyncio.sleep(0.15)
    await asyncio.wait_for(Server(reply()).llm(rate_limiter=limiter).generate(HI), 0.3)
    task.cancel()


# ── Replies ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("choices", [[], None])
async def test_a_reply_without_choices_is_an_llm_error_carrying_the_detail(choices):
    server = Server(reply(choices=choices, error={"code": 402, "message": "no credit"}))
    with pytest.raises(LLMError, match="no credit"):
        await server.llm().generate(HI)
    assert len(server.bodies) == 1, "402 is permanent"


async def test_null_usage_and_model_do_not_crash():
    usage = dict.fromkeys(USAGE)
    result = await Server(reply(usage=usage, model=None)).llm(model="asked-for").generate(HI)
    assert (result.model, result.tokens, result.content) == ("asked-for", 0, "ok")


async def test_a_reply_under_an_unknown_model_name_is_billed_as_the_requested_model():
    register_price("metered", 0, 10.0)
    llm = Server(reply(model="gateway-internal-7")).llm(model="metered")
    result = await llm.generate(HI)
    assert (result.model, result.cost) == ("metered", 0.00002), "a budget must see this spend"


async def test_missing_usage_is_charged_to_the_budget_at_the_worst_case():
    register_price("metered", 0, 10.0)
    llm = Server(reply(usage=None, model="metered")).llm(model="metered", max_tokens=1000)

    def make(name):
        @Agent(name=name, role="r")
        async def agent(task, context):
            return task
        return agent

    pipe = Pipeline(llm=llm, budget_usd=0.015)
    pipe.add(make("one")).add(make("two"), depends_on=["one"])
    with pytest.raises(Exception, match="budget exceeded"):  # each call reserves 0.01
        await pipe.run("t")


@pytest.mark.parametrize(("arguments", "expected"), [(None, "{}"), ({"n": 1}, '{"n": 1}')])
async def test_tool_arguments_are_always_a_string(arguments, expected):
    result = await Server(reply({"tool_calls": [call(arguments)]})).llm().generate(HI)
    assert result.tool_calls[0]["function"]["arguments"] == expected


async def test_calls_without_ids_each_get_their_own_answer():
    @tool
    def echo(n: int) -> str:
        return f"value {n}"

    @Agent(name="a", role="r", tools=[echo])
    async def agent(task, context):
        return task

    calls = [call('{"n": 1}', call_id=""), call('{"n": 2}', call_id="")]
    server = Server(reply({"tool_calls": calls}), reply())
    await Pipeline(llm=server.llm()).add(agent).run("t")
    answers = [m["content"] for m in server.bodies[1]["messages"] if m["role"] == "tool"]
    assert answers == ["value 1", "value 2"]


async def test_provider_fields_survive_a_tool_turn_and_a_pause():
    """Gemini rejects a turn that lost its thought signature, DeepSeek one without reasoning."""

    @tool
    def echo(n: int) -> int:
        return n

    @Agent(name="a", role="r", tools=[echo])
    async def agent(task, context):
        return task

    signature = {"google": {"thought_signature": "abc"}}
    first = reply({"reasoning_content": "hmm", "tool_calls": [call(extra_content=signature)]})
    server = Server(first, reply())
    pipe = Pipeline(llm=server.llm(), memory=InMemoryContext(),
                    approval_policy=ApprovalPolicy(blocked_tools=["echo"]))
    paused = await pipe.add(agent).run("t")
    await pipe.resume(paused.pause_info["session_id"], "", approved=True)

    turn = next(m for m in server.bodies[1]["messages"] if m["role"] == "assistant")
    assert turn["reasoning_content"] == "hmm"
    assert turn["tool_calls"][0]["extra_content"] == signature


async def test_other_providers_never_see_reasoning_content():
    @tool
    def echo(n: int) -> int:
        return n

    @Agent(name="a", role="r", tools=[echo])
    async def agent(task, context):
        return task

    server = Server(reply({"tool_calls": [call()]}), reply())
    await Pipeline(llm=server.llm()).add(agent).run("t")
    assert all("reasoning_content" not in m for m in server.bodies[1]["messages"])


# ── Coalescing and import cost ────────────────────────────────────────────────


async def test_identical_concurrent_calls_are_sent_once():
    server = Server(reply(), delay=0.02)
    llm = server.llm(cache=InMemoryCache())
    results = await asyncio.gather(*(llm.generate(HI) for _ in range(20)))
    assert len(server.bodies) == 1
    assert sum(r.cached for r in results) == 19


async def test_a_cancelled_caller_does_not_fail_the_ones_behind_it():
    server = Server(reply(), delay=0.05)
    llm = server.llm(cache=InMemoryCache())
    leader = asyncio.create_task(llm.generate(HI))
    await asyncio.sleep(0.01)
    follower = asyncio.create_task(llm.generate(HI))
    await asyncio.sleep(0.01)
    leader.cancel()
    assert (await follower).content == "ok"


async def test_without_a_cache_identical_calls_are_all_sent():
    server = Server(reply())
    llm = server.llm()
    await asyncio.gather(*(llm.generate(HI) for _ in range(3)))
    assert len(server.bodies) == 3, "samples of the same prompt are distinct requests"


def test_importing_agentflow_does_not_load_the_openai_sdk():
    code = "import sys, agentflow; sys.exit('openai' in sys.modules)"
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).parents[1] / "src")}
    assert subprocess.run([sys.executable, "-c", code], env=env).returncode == 0
