"""LLM provider abstraction for agentflow."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import sys
import time
import uuid
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlsplit
from weakref import WeakValueDictionary

from ._scope import Budget, current_scope, record_spend
from .exceptions import LLMError, PipelineError
from .pricing import estimate_cost, get_price, is_priced, warn_if_unpriced
from .types import LLMResponse

if TYPE_CHECKING:
    from openai import AsyncOpenAI
    from openai.types.chat import ChatCompletionMessageParam

    from .cache import ResponseCache
    from .rate_limiter import RateLimiter


_log = logging.getLogger("agentflow.llm")

MAX_RETRY_DELAY = 60.0
_SDK_NAMES = ("AsyncOpenAI", "APIConnectionError", "APIError", "APIStatusError", "RateLimitError")


def __getattr__(name: str) -> Any:
    """Load the OpenAI SDK on first use: it is most of the cost of ``import agentflow``."""
    if name in _SDK_NAMES:
        import openai

        return getattr(openai, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _sdk(name: str) -> Any:
    """An SDK name looked up through this module, so patching ``agentflow.llm.<name>`` works."""
    return getattr(sys.modules[__name__], name)


class LLM:
    """OpenAI-compatible LLM provider.

    Works with any provider that exposes an OpenAI-compatible API:
    OpenAI, Groq, Together, Ollama, vLLM, etc.

    Args:
        model: Model name (e.g. "gpt-4o", "llama-3.3-70b-versatile").
        api_key: API key for the provider.
        base_url: Base URL for the API (default: OpenAI).
        temperature: Sampling temperature (0.0-2.0). ``None`` leaves it out of
            the request, which reasoning models require.
        max_tokens: Maximum tokens in response. ``None`` leaves it out. Sent as
            ``max_completion_tokens`` to OpenAI, Azure and Anthropic, and as
            ``max_tokens`` everywhere else.
        max_retries: Retries on transient failures only (connection errors,
            timeouts, 429 and 5xx). This is the only retry layer: the SDK's own
            retries are off, and agents add none.
        timeout: Seconds to wait for one request (default 120).
        retry_base_delay: Base seconds for exponential backoff (default 1.0).
        retry_jitter: Add random jitter to backoff to avoid thundering herds.
        cache: Optional ResponseCache for deduplicating identical requests.
            Identical requests in flight at the same time are sent once.
        rate_limiter: Optional RateLimiter for throttling API calls.
        client: A ready ``openai.AsyncOpenAI`` (or ``AsyncAzureOpenAI``) for custom
            auth, proxies or headers. Excludes ``api_key`` and ``base_url``, and keeps
            its own timeout. Build it with ``max_retries=0``, or its own retries
            multiply ``max_retries``.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = 4096,
        max_retries: int = 2,
        retry_base_delay: float = 1.0,
        retry_jitter: bool = True,
        cache: ResponseCache | None = None,
        rate_limiter: RateLimiter | None = None,
        context_window: int | None = None,
        timeout: float = 120.0,
        *,
        client: AsyncOpenAI | None = None,
    ):
        if client is not None and (api_key or base_url):
            raise ValueError("pass either client or api_key/base_url, not both")
        self.model = model
        # Tokens the model accepts per request. When set, agents trim whole turns to
        # fit and refuse a request that cannot fit, instead of letting a local server
        # truncate it silently.
        self.context_window = context_window
        if context_window is None and _is_loopback(base_url):
            _log.warning(
                "LLM at %s has no context_window. Local servers such as Ollama cut a request "
                "that exceeds their context without an error. Pass context_window= (e.g. the "
                "model's num_ctx) so agents trim to fit.",
                base_url,
            )
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self._retry_base_delay = retry_base_delay
        self._retry_jitter = retry_jitter
        self._cache = cache
        self._rate_limiter = rate_limiter
        self._flights: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

        kwargs: dict[str, Any] = {}
        if api_key:
            kwargs["api_key"] = api_key
        if base_url:
            kwargs["base_url"] = base_url

        # One retry layer (LLM-1): the SDK's own retries would multiply ours.
        self._client = client if client is not None else _sdk("AsyncOpenAI")(
            max_retries=0, timeout=timeout, **kwargs
        )
        self._token_field = _token_field(str(getattr(self._client, "base_url", "")))

    async def generate(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        **extra: Any,
    ) -> LLMResponse:
        """Generate a completion from the LLM.

        Args:
            messages: OpenAI-format chat messages.
            model: Override the default model for this call.
            temperature: Override the default temperature.
            max_tokens: Override the default max tokens.
            tools: Optional list of tool schemas (OpenAI function format). When
                provided the response may contain ``tool_calls`` and the cache is
                bypassed (tools may have side effects).
            tool_choice: Optional OpenAI ``tool_choice`` ("auto", "none", etc.).
            **extra: Passed straight through to the provider's chat-completions
                call. The escape hatch for anything agentflow does not model —
                ``seed``, ``top_p``, ``stop``, ``response_format``,
                ``extra_body``. agentflow never sets these itself: a
                provider-native ``response_format`` is not portable across every
                OpenAI-compatible endpoint, so opting in is your call. These
                values are part of the cache key.

        Returns:
            An :class:`~agentflow.types.LLMResponse`. Dict-style access
            (``response["content"]``) still works as a deprecated shim.
        """
        effective_model = model or self.model
        params = self._params(temperature, max_tokens, extra)
        if tools:
            params["tools"] = tools
            params["tool_choice"] = tool_choice or "auto"
        if self._cache is None or tools:  # tools may have side effects: never cached
            return await self._within_budget(effective_model, messages, params)

        key = self._cache.make_key(
            messages,
            effective_model,
            temperature=temperature if temperature is not None else self.temperature,
            max_tokens=max_tokens or self.max_tokens,
            extra=extra or None,
        )
        # One lock per request in flight: identical concurrent calls bill once. A lock
        # rather than a shared future, so a cancelled caller just hands over its turn.
        # The local name keeps the weakly referenced lock alive.
        flight = self._flights.setdefault(key, asyncio.Lock())
        async with flight:
            cached = await self._cache.get(key)
            if cached is not None:
                # A cache hit bills nothing — surface zero cost while keeping
                # the (informational) token counts from the original call.
                return LLMResponse(**{**cached, "cached": True, "cost": 0.0})
            result = await self._within_budget(effective_model, messages, params)
            await self._cache.set(key, result.model_dump(exclude={"cached"}))
            return result

    def _params(
        self, temperature: float | None, max_tokens: int | None, extra: dict[str, Any]
    ) -> dict[str, Any]:
        """Request parameters, without the model and messages. *extra* wins over the defaults."""
        params: dict[str, Any] = {}
        effective_temperature = temperature if temperature is not None else self.temperature
        if effective_temperature is not None:
            params["temperature"] = effective_temperature
        effective_max_tokens = max_tokens if max_tokens is not None else self.max_tokens
        if effective_max_tokens is not None and not extra.keys() & {"max_tokens", "max_completion_tokens"}:
            params[self._token_field] = effective_max_tokens
        params.update(extra)
        return params

    async def _within_budget(
        self, model: str, messages: list[dict[str, Any]], params: dict[str, Any]
    ) -> LLMResponse:
        """Send the request, reserving its worst case from the run's budget if there is one."""
        budget = _current_budget(model)
        if budget is None:
            return await self._request(model, messages, params)
        reservation = _reservation(model, messages, params)
        await budget.reserve(reservation)
        billed = 0.0
        try:
            result = await self._request(model, messages, params)
            # No usage in the reply: the bill is unknown, so assume the worst.
            billed = result.cost if result.tokens else max(result.cost, reservation)
            return result
        finally:
            budget.settle(reservation, billed)

    async def _request(
        self,
        effective_model: str,
        messages: list[dict[str, Any]],
        params: dict[str, Any],
    ) -> LLMResponse:
        """Retries on transient errors, then pricing and accounting."""
        start = time.perf_counter()
        for attempt in range(self.max_retries + 1):
            # Rate limiting per attempt; acquire outside the try so a failed
            # acquire is never paired with a release in the finally below.
            if self._rate_limiter is not None:
                await self._rate_limiter.acquire()
            try:
                result = await self._complete(effective_model, messages, params)
                break
            except LLMError:
                raise
            except Exception as e:
                if not _transient(e) or attempt == self.max_retries:
                    raise LLMError(f"LLM call failed after {attempt + 1} attempt(s): {e}") from e
                delay = self._backoff_delay(attempt, e)
            finally:
                if self._rate_limiter is not None:
                    self._rate_limiter.release()
            # Outside the try, so a call waiting to retry holds no rate-limiter slot.
            await asyncio.sleep(delay)

        # The response's model id is the one that was actually billed —
        # providers routinely return a more specific id than requested. Gateways and
        # local servers may answer with a name of their own; billing that at zero
        # would let a budget be overrun, so the requested model's price applies.
        model = result.model or effective_model
        if not is_priced(model) and is_priced(effective_model):
            model = effective_model
        warn_if_unpriced(model)
        cost = result.cost or estimate_cost(model, result.prompt_tokens, result.completion_tokens)
        result = result.model_copy(update={
            "model": model, "cost": cost, "duration": round(time.perf_counter() - start, 3),
        })
        record_spend(result.cost, result.tokens)
        return result

    async def _complete(
        self, model: str, messages: list[dict[str, Any]], params: dict[str, Any]
    ) -> LLMResponse:
        """One provider round trip, nothing else: no retry, no pricing, no cache.

        The replacement seam. Override it to swap the provider, or use
        :class:`agentflow.testing.ScriptedLLM`; ``generate()`` keeps caching,
        budget reservation and accounting around it.
        """
        response = await self._client.chat.completions.create(
            model=model,
            messages=cast("list[ChatCompletionMessageParam]", messages),
            **params,
        )
        if not response.choices:
            detail = _extra_field(response, "error") or "no error detail"
            raise LLMError(f"provider returned no choices for model {model!r}: {detail}")
        choice = response.choices[0]
        usage = response.usage
        # Compatible servers send null where OpenAI sends a number or a name.
        prompt_tokens = (usage.prompt_tokens or 0) if usage else 0
        completion_tokens = (usage.completion_tokens or 0) if usage else 0
        reasoning = _extra_field(choice.message, "reasoning_content")
        return LLMResponse(
            content=choice.message.content or "",
            tokens=(usage.total_tokens or prompt_tokens + completion_tokens) if usage else 0,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=response.model or model,
            cached=False,
            tool_calls=_serialize_tool_calls(choice.message.tool_calls),
            finish_reason=choice.finish_reason,
            reasoning_content=reasoning if isinstance(reasoning, str) else None,
        )

    def _backoff_delay(self, attempt: int, error: Exception) -> float:
        """Seconds to wait before the next retry.

        Honours a server-sent ``Retry-After`` header when present, otherwise
        uses exponential backoff (``base * 2**attempt``) plus optional jitter.
        Never more than ``MAX_RETRY_DELAY``.
        """
        retry_after = _retry_after_seconds(error)
        if retry_after is not None:
            return min(max(retry_after, 0.0), MAX_RETRY_DELAY)
        delay: float = self._retry_base_delay * (2 ** attempt)
        if self._retry_jitter:
            delay += random.uniform(0, self._retry_base_delay)
        return min(delay, MAX_RETRY_DELAY)

    async def astream(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncGenerator[str, None]:
        """Stream a completion token-by-token, yielding content deltas.

        A low-level primitive for interactive UIs. Unlike :meth:`generate` it
        does not cache or retry (streaming makes both ambiguous), but it still
        honours the rate limiter. Inside a run with ``budget_usd`` it reserves its
        worst-case cost, and is charged that in full if the provider reports no usage
        or the consumer stops early.

        Yields:
            Content string fragments as the model produces them.
        """
        effective_model = model or self.model
        params = self._params(temperature, max_tokens, {})
        budget = _current_budget(effective_model)
        reservation = 0.0
        if budget is not None:
            reservation = _reservation(effective_model, messages, params)
            params["stream_options"] = {"include_usage": True}
            await budget.reserve(reservation)
        billed, tokens = 0.0, 0
        try:
            if self._rate_limiter is not None:
                await self._rate_limiter.acquire()
            try:
                stream = await self._client.chat.completions.create(
                    model=effective_model,
                    messages=cast("list[ChatCompletionMessageParam]", messages),
                    stream=True,
                    **params,
                )
                billed = reservation  # accepted by the provider: billable from here on
                async for chunk in stream:
                    if budget is not None and chunk.usage:
                        tokens = chunk.usage.total_tokens or 0
                        billed = estimate_cost(
                            effective_model,
                            chunk.usage.prompt_tokens or 0,
                            chunk.usage.completion_tokens or 0,
                        )
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta.content
                    if delta:
                        yield delta
            except _sdk("APIError") as e:
                raise LLMError(f"LLM stream failed: {e}") from e
            finally:
                if self._rate_limiter is not None:
                    self._rate_limiter.release()
        finally:
            if budget is not None:
                budget.settle(reservation, billed)
                record_spend(billed, tokens)


def _token_field(base_url: str) -> str:
    """The name of the output-token limit at *base_url*.

    OpenAI and Azure reasoning models reject ``max_tokens``; most compatible servers
    know only ``max_tokens``.
    """
    host = urlsplit(base_url).hostname or ""
    modern = host in ("api.openai.com", "api.anthropic.com") or host.endswith(".openai.azure.com")
    return "max_completion_tokens" if modern else "max_tokens"


def _current_budget(model: str) -> Budget | None:
    """The run's budget, refusing a model whose spend it could not measure."""
    scope = current_scope()
    if scope is None or scope.budget is None:
        return None
    if not is_priced(model):
        raise scope.budget.block(unpriced_budget_error(model))
    return scope.budget


def _reservation(model: str, messages: list[dict[str, Any]], params: dict[str, Any]) -> float:
    """Worst-case cost of a request. Without a limit the provider decides; assume a generous reply."""
    limit = params.get("max_completion_tokens") or params.get("max_tokens") or _UNBOUNDED_COMPLETION
    return estimate_cost(model, _estimate_prompt_tokens(messages, params.get("tools")), limit)


def _extra_field(obj: Any, name: str) -> Any:
    """A provider-specific field the SDK's models do not declare."""
    extra = getattr(obj, "model_extra", None)
    return extra.get(name) if isinstance(extra, dict) else None


def _retry_after_seconds(error: Exception) -> float | None:
    """Extract a ``Retry-After`` header (in seconds) from an API error, if any."""
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw = headers.get("retry-after")
    try:
        return float(raw) if raw is not None else None
    except (TypeError, ValueError):
        return None


_UNBOUNDED_COMPLETION = 4096  # tokens reserved when max_tokens is None


def _transient(error: Exception) -> bool:
    """Worth retrying: the same request may succeed. Of the 4xx only 408, 409 and 429 can."""
    if isinstance(error, (_sdk("APIConnectionError"), _sdk("RateLimitError"))):  # includes timeouts
        return True
    status = getattr(error, "status_code", 0) if isinstance(error, _sdk("APIStatusError")) else 0
    return status >= 500 or status in (408, 409)


def _is_loopback(base_url: str | None) -> bool:
    if not base_url:
        return False
    return (urlsplit(base_url).hostname or "") in {"localhost", "127.0.0.1", "::1"}


def unpriced_budget_error(model: str) -> PipelineError:
    # A gateway may charge differently from the vendor, so suggest rather than assume.
    vendor_price = get_price(model.rpartition("/")[2]) if "/" in model else None
    hint = (
        f" The vendor's own price is prompt_per_1m={vendor_price[0]}, "
        f"completion_per_1m={vendor_price[1]}; check what your gateway charges."
        if vendor_price is not None
        else ""
    )
    return PipelineError(
        f"budget_usd is set, but model {model!r} has no registered price, so the budget cannot be "
        f"measured. For a local or free model call agentflow.register_price({model!r}, "
        f"prompt_per_1m=0, completion_per_1m=0); otherwise register its real price.{hint}"
    )


def _estimate_prompt_tokens(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> int:
    """Deliberately pessimistic: 3 characters per token, where real text averages about 4."""
    chars = len(json.dumps(messages, default=str)) + (len(json.dumps(tools)) if tools else 0)
    return chars // 3 + 1


def _serialize_tool_calls(tool_calls: Any) -> list[dict[str, Any]] | None:
    """Convert OpenAI tool-call objects into plain, JSON-serializable dicts.

    Some compatible servers omit the id, or send arguments as an object or null. Two
    calls sharing a blank id would be answered with each other's output.
    """
    if not tool_calls:
        return None
    calls: list[dict[str, Any]] = []
    for tc in tool_calls:
        arguments = tc.function.arguments
        if not isinstance(arguments, str):
            arguments = "{}" if arguments is None else json.dumps(arguments)
        call: dict[str, Any] = {
            "id": tc.id or f"call_{uuid.uuid4().hex}",
            "type": "function",
            "function": {"name": tc.function.name, "arguments": arguments},
        }
        # Gemini keeps its thought signature here and rejects the next turn without it.
        extra_content = _extra_field(tc, "extra_content")
        if extra_content is not None:
            call["extra_content"] = extra_content
        calls.append(call)
    return calls
