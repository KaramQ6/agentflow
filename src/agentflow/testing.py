"""Deterministic, offline stand-in for :class:`agentflow.LLM`. Opt-in: import it directly.

    from agentflow.testing import FakeLLM, tool_call

    llm = FakeLLM(rules={
        r"Research": "three findings",
        r"weather": [tool_call("get_weather", city="Amman"), "It is sunny."],
    })
    result = await Pipeline(llm=llm).add(researcher).run("Research batteries")

Only the network call is replaced. Budgets, caching, cost and token accounting run the
real code, so a test that passes here exercises what production will run.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from typing import Any, TypeAlias, TypeGuard, cast

from ._scope import record_spend
from .cache import ResponseCache
from .llm import LLM
from .pricing import estimate_cost
from .types import LLMResponse

Message: TypeAlias = dict[str, Any]
Reply: TypeAlias = str | LLMResponse | Exception | Callable[[list[Message]], str | LLMResponse]

__all__ = ["FakeLLM", "Reply", "tool_call", "tool_calls"]


def tool_call(name: str, /, **arguments: Any) -> LLMResponse:
    """A reply in which the model asks for one tool."""
    return tool_calls((name, arguments))


def tool_calls(*calls: tuple[str, dict[str, Any]]) -> LLMResponse:
    """A reply in which the model asks for several tools at once."""
    return LLMResponse(
        tool_calls=[
            {"type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
            for name, arguments in calls
        ]
    )


class FakeLLM(LLM):
    """Answers from *rules*, then from *script*.

    Args:
        script: Replies used in order. Only safe when calls happen one at a time: in a
            parallel level, whichever agent asks first would take the next reply.
        rules: Regex to reply, searched in the text of the whole conversation; the
            first matching rule wins. A list of replies is used up in order.
        model: Reported model name. It must have a price if the pipeline has a budget.
        latency: Seconds each call takes, to make parallelism visible.
        cache: Optional response cache, as on ``LLM``.

    A reply is a string, an ``LLMResponse`` (see :func:`tool_call`), an exception to
    raise, or a function of the messages.

    Attributes:
        requests: Every request received, as ``{"messages": [...], "model": ..., ...}``.
    """

    def __init__(
        self,
        script: Sequence[Reply] = (),
        *,
        rules: Mapping[str, Reply | Sequence[Reply]] | None = None,
        model: str = "gpt-4o-mini",
        latency: float = 0.0,
        cache: ResponseCache | None = None,
    ):
        offline: Any = object()  # there is no client: _request never touches one
        super().__init__(model=model, cache=cache, client=offline)
        self._script = list(script)
        self._rules: list[tuple[re.Pattern[str], Reply | list[Reply]]] = [
            (re.compile(pattern), reply if _is_single(reply) else list(cast("Sequence[Reply]", reply)))
            for pattern, reply in (rules or {}).items()
        ]
        self._latency = latency
        self.requests: list[dict[str, Any]] = []

    async def _request(self, messages: list[Message], params: dict[str, Any]) -> LLMResponse:
        number = len(self.requests)
        self.requests.append({"messages": [dict(m) for m in messages], **params})
        reply = self._next_reply(messages, number)
        if self._latency:
            await asyncio.sleep(self._latency)
        if callable(reply):
            reply = reply(messages)
        if isinstance(reply, Exception):
            raise reply
        response = reply if isinstance(reply, LLMResponse) else LLMResponse(content=reply)
        return self._bill(response, messages, params["model"], number)

    def _next_reply(self, messages: list[Message], number: int) -> Reply:
        text = "\n".join(str(m.get("content") or "") for m in messages)
        for pattern, reply in self._rules:
            if not pattern.search(text):
                continue
            if not isinstance(reply, list):
                return reply
            if not reply:
                raise AssertionError(
                    f"FakeLLM rule {pattern.pattern!r} ran out of replies at request {number}"
                )
            return reply.pop(0)
        if self._script:
            return self._script.pop(0)
        raise AssertionError(f"FakeLLM has no reply for request {number}, ending {text[-200:]!r}")

    def _bill(
        self, response: LLMResponse, messages: list[Message], model: str, number: int
    ) -> LLMResponse:
        """Fill in ids, usage and cost. About 4 characters per token, like real English text."""
        calls = response.tool_calls
        prompt = sum(len(str(m.get("content") or "")) for m in messages) // 4 + 1
        completion = (len(response.content) + len(json.dumps(calls or ""))) // 4 + 1
        cost = estimate_cost(model, prompt, completion)
        record_spend(cost, prompt + completion)
        return response.model_copy(
            update={
                "tokens": prompt + completion,
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "cost": cost,
                "duration": self._latency,
                "model": model,
                "finish_reason": "tool_calls" if calls else "stop",
                "tool_calls": [
                    {"id": f"call_{number}_{i}", **call} for i, call in enumerate(calls)
                ]
                if calls
                else None,
            }
        )

    async def astream(
        self,
        messages: list[Message],
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncGenerator[str, None]:
        """Yield the scripted reply a word at a time."""
        response = await self.generate(messages, model, temperature, max_tokens)
        for word in re.findall(r"\s*\S+\s*", response.content):
            yield word


def _is_single(reply: Reply | Sequence[Reply]) -> TypeGuard[Reply]:
    return isinstance(reply, str | LLMResponse | Exception) or callable(reply)
