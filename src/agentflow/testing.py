"""Test helpers: run pipelines against a script instead of a provider, at zero cost.

Opt-in module, outside the semver contract (see ``PUBLIC_API.md``)::

    from agentflow import Agent, Pipeline
    from agentflow.testing import ScriptedLLM, call, reply

    llm = ScriptedLLM([
        reply(calls=[call("1", "get_pose")]),
        reply("The turtle is at (5, 5)."),
    ])
    pipe = Pipeline(llm=llm)

``ScriptedLLM`` replaces only the provider round trip (``LLM._complete``), so
``generate()`` runs unchanged around it: caching, budget reservation, pricing and
the run's cost ledger behave exactly as they do against a real provider.

A script is used up in call order, so it fits one agent at a time. For agents that
run in parallel use ``FakeLLM``, which picks each reply by what the request says::

    llm = FakeLLM(rules={
        r"Research": "three findings",
        r"weather": [tool_call("get_weather", city="Amman"), "It is sunny."],
    })
"""

from __future__ import annotations

import asyncio
import copy
import json
import re
from collections import deque
from collections.abc import AsyncGenerator, Callable, Iterable, Mapping, Sequence
from typing import Any, TypeAlias, TypeGuard, cast

from .cache import ResponseCache
from .exceptions import LLMError
from .llm import LLM
from .types import LLMResponse

__all__ = ["FakeLLM", "ScriptedLLM", "call", "reply", "tool_call", "tool_calls"]

Message: TypeAlias = dict[str, Any]
Reply: TypeAlias = str | LLMResponse | Exception | Callable[[list[Message]], str | LLMResponse]


def call(call_id: str, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    """One tool call, in the shape a provider returns it."""
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments or {})}}


def reply(
    content: str = "",
    calls: list[dict[str, Any]] | None = None,
    *,
    prompt_tokens: int = 6,
    completion_tokens: int = 4,
    finish_reason: str | None = None,
) -> LLMResponse:
    """One model reply. ``finish_reason`` defaults to what a provider would send."""
    return LLMResponse(
        content=content,
        tokens=prompt_tokens + completion_tokens,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        tool_calls=calls,
        finish_reason=finish_reason or ("tool_calls" if calls else "stop"),
    )


class ScriptedLLM(LLM):
    """An :class:`~agentflow.LLM` that plays back a list of replies.

    Each entry is an :class:`~agentflow.LLMResponse` (see :func:`reply`), a string
    (a plain text reply), or an exception to raise. Every request is recorded in
    :attr:`requests` for assertions.
    """

    def __init__(self, replies: Iterable[LLMResponse | str | Exception], *, model: str = "scripted",
                 **kwargs: Any):
        kwargs.setdefault("max_retries", 0)
        super().__init__(model=model, api_key="scripted", **kwargs)
        self._script: deque[LLMResponse | str | Exception] = deque(replies)
        self.requests: list[dict[str, Any]] = []

    async def _complete(self, model: str, messages: list[dict[str, Any]], params: dict[str, Any]) -> LLMResponse:
        self.requests.append({"model": model, "messages": copy.deepcopy(messages), **copy.deepcopy(params)})
        if not self._script:
            raise LLMError(f"ScriptedLLM: the script ran out after {len(self.requests) - 1} replies")
        entry = self._script.popleft()
        if isinstance(entry, Exception):
            raise entry
        if isinstance(entry, str):
            entry = reply(entry)
        return entry.model_copy(update={"model": entry.model or model})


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
        offline: Any = object()  # there is no client: _complete never touches one
        super().__init__(model=model, max_retries=0, cache=cache, client=offline)
        self._script = list(script)
        self._rules: list[tuple[re.Pattern[str], Reply | list[Reply]]] = [
            (re.compile(pattern), reply if _is_single(reply) else list(cast("Sequence[Reply]", reply)))
            for pattern, reply in (rules or {}).items()
        ]
        self._latency = latency
        self.requests: list[dict[str, Any]] = []

    async def _complete(
        self, model: str, messages: list[Message], params: dict[str, Any]
    ) -> LLMResponse:
        number = len(self.requests)
        self.requests.append({"model": model, "messages": copy.deepcopy(messages), **params})
        reply = self._next_reply(messages, number)
        if self._latency:
            await asyncio.sleep(self._latency)
        if callable(reply):
            reply = reply(messages)
        if isinstance(reply, Exception):
            raise reply
        response = reply if isinstance(reply, LLMResponse) else LLMResponse(content=reply)
        return _with_usage(response, messages, model, number)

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


def _with_usage(
    response: LLMResponse, messages: list[Message], model: str, number: int
) -> LLMResponse:
    """Fill in ids and usage. About 4 characters per token, like real English text."""
    calls = response.tool_calls
    prompt = sum(len(str(m.get("content") or "")) for m in messages) // 4 + 1
    completion = (len(response.content) + len(json.dumps(calls or ""))) // 4 + 1
    return response.model_copy(
        update={
            "tokens": prompt + completion,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "model": model,
            "finish_reason": response.finish_reason or ("tool_calls" if calls else "stop"),
            "tool_calls": [{"id": f"call_{number}_{i}", **c} for i, c in enumerate(calls)]
            if calls
            else None,
        }
    )


def _is_single(reply: Reply | Sequence[Reply]) -> TypeGuard[Reply]:
    return isinstance(reply, str | LLMResponse | Exception) or callable(reply)
