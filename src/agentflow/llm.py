"""LLM provider abstraction for agentflow."""

from __future__ import annotations

import asyncio
import json
import random
import sys
import time
import uuid
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlsplit
from weakref import WeakValueDictionary

from ._scope import Budget, Spend, current_scope, record_spend, tracking
from .exceptions import LLMError, PipelineError
from .pricing import estimate_cost, get_price, is_priced, warn_if_unpriced
from .types import LLMResponse

if TYPE_CHECKING:
    from openai import AsyncOpenAI
    from openai.types.chat import ChatCompletionMessageParam

    from .cache import ResponseCache
    from .rate_limiter import RateLimiter

MAX_RETRY_DELAY = 60.0
_RETRYABLE_STATUS = frozenset({408, 409, 429})


def __getattr__(name: str) -> Any:
    """Load the OpenAI SDK on first use: it is most of the cost of ``import agentflow``."""
    if name in ("AsyncOpenAI", "APIError", "RateLimitError"):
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
        temperature: Sampling temperature (0.0-2.0). ``None`` (default) leaves it to
            the provider; several reasoning models reject the parameter outright.
        max_tokens: Maximum tokens in response. Sent as ``max_completion_tokens`` to
            OpenAI, Azure and Anthropic, and as ``max_tokens`` everywhere else.
        max_retries: Number of retries on transient failures (connection errors,
            408, 409, 429 and 5xx). Other 4xx responses fail at once.
        retry_base_delay: Base seconds for exponential backoff (default 1.0).
        retry_jitter: Add random jitter to backoff to avoid thundering herds.
        cache: Optional ResponseCache for deduplicating identical requests.
            Identical requests in flight at the same time are sent once.
        rate_limiter: Optional RateLimiter for throttling API calls.
        client: A ready ``openai.AsyncOpenAI`` (or ``AsyncAzureOpenAI``) for custom
            auth, proxies or headers. Excludes ``api_key`` and ``base_url``. Build it
            with ``max_retries=0``, or its own retries multiply ``max_retries``.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float | None = None,
        max_tokens: int = 4096,
        max_retries: int = 2,
        retry_base_delay: float = 1.0,
        retry_jitter: bool = True,
        cache: ResponseCache | None = None,
        rate_limiter: RateLimiter | None = None,
        *,
        client: AsyncOpenAI | None = None,
    ):
        if client is not None and (api_key or base_url):
            raise ValueError("pass either client or api_key/base_url, not both")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self._retry_base_delay = retry_base_delay
        self._retry_jitter = retry_jitter
        self._cache = cache
        self._rate_limiter = rate_limiter
        self._flights: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

        if client is None:
            kwargs: dict[str, Any] = {}
            if api_key:
                kwargs["api_key"] = api_key
            if base_url:
                kwargs["base_url"] = base_url
            # Retries live in _request, where the rate limiter sees every attempt.
            client = _sdk("AsyncOpenAI")(max_retries=0, **kwargs)
        self._client: AsyncOpenAI = client
        self._token_field = _token_field(str(getattr(client, "base_url", "")))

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
        params = self._params(effective_model, temperature, max_tokens, extra)
        if tools:
            params["tools"] = tools
            params["tool_choice"] = tool_choice or "auto"
        if self._cache is None or tools:  # tools may have side effects: never cached
            return await self._within_budget(messages, params)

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
            result = await self._within_budget(messages, params)
            await self._cache.set(key, result.model_dump(exclude={"cached"}))
            return result

    def _params(
        self,
        model: str,
        temperature: float | None,
        max_tokens: int | None,
        extra: dict[str, Any],
    ) -> dict[str, Any]:
        """Request parameters for ``chat.completions.create``, without the messages."""
        params: dict[str, Any] = {"model": model, **extra}
        if not params.keys() & {"max_tokens", "max_completion_tokens"}:
            params[self._token_field] = max_tokens or self.max_tokens
        effective = temperature if temperature is not None else self.temperature
        if effective is not None:
            params["temperature"] = effective
        return params

    def _reservation(self, messages: list[dict[str, Any]], params: dict[str, Any]) -> float:
        """Worst-case cost of a request."""
        limit = params.get("max_completion_tokens") or params.get("max_tokens") or self.max_tokens
        prompt_tokens = _estimate_prompt_tokens(messages, params.get("tools"))
        return estimate_cost(params["model"], prompt_tokens, limit)

    async def _within_budget(
        self, messages: list[dict[str, Any]], params: dict[str, Any]
    ) -> LLMResponse:
        """Send the request, reserving its worst case from the run's budget if there is one."""
        budget = _current_budget(params["model"])
        if budget is None:
            return await self._request(messages, params)
        reservation = self._reservation(messages, params)
        await budget.reserve(reservation)
        spend = Spend()  # covers every attempt, including billed ones that were unusable
        try:
            with tracking(spend):
                result = await self._request(messages, params)
            if not result.tokens:  # no usage in the reply: the bill is unknown, assume the worst
                spend.cost = max(spend.cost, reservation)
            return result
        finally:
            budget.settle(reservation, spend.cost)

    async def _request(
        self, messages: list[dict[str, Any]], params: dict[str, Any]
    ) -> LLMResponse:
        """The provider round trip, with retries on transient errors."""
        start = time.perf_counter()
        for attempt in range(self.max_retries + 1):
            # Rate limiting per attempt; acquire outside the try so a failed
            # acquire is never paired with a release in the finally below.
            if self._rate_limiter is not None:
                await self._rate_limiter.acquire()
            try:
                response = await self._client.chat.completions.create(
                    messages=cast("list[ChatCompletionMessageParam]", messages), **params
                )
                return _parse_response(response, params["model"], time.perf_counter() - start)
            except (_sdk("APIError"), LLMError) as e:
                error: Exception = e
            finally:
                if self._rate_limiter is not None:
                    self._rate_limiter.release()

            # Outside the try, so a call waiting to retry holds no rate-limiter slot.
            retryable = _is_retryable(error)
            if not retryable or attempt == self.max_retries:
                plural = "" if attempt == 0 else "s"
                raise LLMError(
                    f"LLM call failed after {attempt + 1} attempt{plural}: {error}",
                    retryable=retryable,
                ) from error
            await asyncio.sleep(self._backoff_delay(attempt, error))

        raise LLMError("max_retries must be 0 or more")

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
        honours the rate limiter. Inside a run with ``budget_usd`` it also reserves
        its worst-case cost, and is charged that in full if the provider reports no
        usage or the consumer stops early.

        Yields:
            Content string fragments as the model produces them.
        """
        params = self._params(model or self.model, temperature, max_tokens, {})
        budget = _current_budget(params["model"])
        reservation = 0.0
        if budget is not None:
            reservation = self._reservation(messages, params)
            params["stream_options"] = {"include_usage": True}
            await budget.reserve(reservation)
        billed, tokens = 0.0, 0
        try:
            if self._rate_limiter is not None:
                await self._rate_limiter.acquire()
            try:
                stream = await self._client.chat.completions.create(
                    messages=cast("list[ChatCompletionMessageParam]", messages),
                    stream=True,
                    **params,
                )
                billed = reservation  # accepted by the provider: billable from here on
                async for chunk in stream:
                    if budget is not None and chunk.usage:
                        tokens = chunk.usage.total_tokens or 0
                        billed = estimate_cost(
                            params["model"],
                            chunk.usage.prompt_tokens or 0,
                            chunk.usage.completion_tokens or 0,
                        )
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta.content
                    if delta:
                        yield delta
            except _sdk("APIError") as e:
                raise LLMError(f"LLM stream failed: {e}", retryable=_is_retryable(e)) from e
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


def _parse_response(response: Any, requested_model: str, duration: float) -> LLMResponse:
    """Turn a provider reply into an LLMResponse, tolerating the shapes compatible servers send."""
    # The response's model id is the one that was actually billed — providers
    # routinely return a more specific id than requested.
    model = response.model or requested_model
    if not is_priced(model) and is_priced(requested_model):
        # Gateways and local servers answer with names of their own. Billing those at
        # zero would let a budget be overrun.
        model = requested_model
    warn_if_unpriced(model)
    usage = response.usage
    prompt_tokens = (usage.prompt_tokens or 0) if usage else 0
    completion_tokens = (usage.completion_tokens or 0) if usage else 0
    tokens = (usage.total_tokens or prompt_tokens + completion_tokens) if usage else 0
    cost = estimate_cost(model, prompt_tokens, completion_tokens)
    record_spend(cost, tokens)  # before reading choices: an unusable reply is still billed

    if not response.choices:
        detail = _extra_field(response, "error")
        code = detail.get("code") if isinstance(detail, dict) else None
        raise LLMError(
            f"provider returned no choices: {detail or 'no error detail'}",
            retryable=isinstance(code, int) and _retryable_status(code),
        )
    choice = response.choices[0]
    reasoning = _extra_field(choice.message, "reasoning_content")
    return LLMResponse(
        content=choice.message.content or "",
        tokens=tokens,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost=cost,
        duration=round(duration, 3),
        model=model,
        cached=False,
        tool_calls=_serialize_tool_calls(choice.message.tool_calls),
        finish_reason=choice.finish_reason,
        reasoning_content=reasoning if isinstance(reasoning, str) else None,
    )


def _extra_field(obj: Any, name: str) -> Any:
    """A provider-specific field the SDK's models do not declare."""
    extra = getattr(obj, "model_extra", None)
    return extra.get(name) if isinstance(extra, dict) else None


def _retryable_status(status: int) -> bool:
    return status in _RETRYABLE_STATUS or status >= 500


def _is_retryable(error: Exception) -> bool:
    """Whether the same request could succeed later. Connection errors carry no status."""
    if isinstance(error, LLMError):
        return error.retryable
    status = getattr(error, "status_code", None)
    return not isinstance(status, int) or _retryable_status(status)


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
            arguments = "" if arguments is None else json.dumps(arguments)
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
