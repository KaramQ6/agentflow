# Providers

agentflow talks to any endpoint that speaks the OpenAI chat completions protocol.

```python
from agentflow import LLM

llm = LLM(model="...", base_url="...", api_key="...")
```

| Provider | `base_url` | What agentflow does about its differences |
|---|---|---|
| OpenAI | leave it out | Sends `max_completion_tokens`, which reasoning models require |
| Azure OpenAI | `https://NAME.openai.azure.com/openai/v1/` | The same. `model` is your deployment name |
| Anthropic | `https://api.anthropic.com/v1/` | The same. Recent Claude models refuse a `temperature` below 1, so leave it unset |
| Google Gemini | `https://generativelanguage.googleapis.com/v1beta/openai/` | Returns the thought signature with each tool call, which Gemini 3 and later require |
| Groq | `https://api.groq.com/openai/v1` | |
| OpenRouter | `https://openrouter.ai/api/v1` | Reads an error that arrives inside a successful response |
| DeepSeek | `https://api.deepseek.com` | Returns `reasoning_content` with tool turns, which thinking mode requires |
| Mistral | `https://api.mistral.ai/v1` | Sends `max_tokens` |
| Together | `https://api.together.ai/v1` | |
| Ollama | `http://localhost:11434/v1` | Any `api_key` value works |
| vLLM | `http://localhost:8000/v1` | |
| LM Studio | `http://localhost:1234/v1` | |

!!! note "What has been tested"

    The addresses and differences come from each provider's documentation, read in December
    2026. The test suite checks the requests agentflow sends and the unusual replies it has to
    accept, against a simulated server. It does not call the live services. If one behaves
    differently, please open an issue with the error message.

## Temperature and output length

agentflow sends `temperature` only if you set it, because many recent models reject it.
`max_tokens` defaults to 4096; `None` leaves it out. Reasoning models spend part of it on thinking, so raise it if
replies come back empty or cut off.

Extra keywords go to the provider unchanged:

```python
await llm.generate(messages, reasoning_effort="low", seed=42)
```

## Local models

A local server cuts a request that is longer than its context, without saying so. Tell agentflow
the size the server was started with, and agents drop their oldest turns to fit:

```python
llm = LLM(model="llama3.2", base_url="http://localhost:11434/v1", api_key="local", context_window=8192)
```

For Ollama this is `num_ctx`, which is 4096 by default on GPUs with less than 24 GiB.

## Your own client

For Azure keys, a proxy, extra headers or a private certificate, build the client yourself:

```python
from openai import AsyncAzureOpenAI

client = AsyncAzureOpenAI(azure_endpoint="...", api_key="...", api_version="...", max_retries=0)
llm = LLM(model="my-deployment", client=client)
```

Set `max_retries=0` there. agentflow already retries, and the two would multiply.

## Prices

A budget needs to know what a model costs. The bundled table covers common models, was last
checked on 2026-12-25, and lists one price per model. Two kinds of extra charge are not in it:

- higher prices for very long prompts (Gemini Pro above 200,000 tokens, Claude Haiku 5.5
  above 100,000, some OpenAI models);
- the markup a reseller such as OpenRouter may add.

If you use either, or a model that is not in the table, register the highest price you can be
charged:

```python
from agentflow import register_price

register_price("my-model", prompt_per_1m=0.50, completion_per_1m=1.50)
register_price("llama3.2", 0, 0)  # local, so free
```

A pipeline with `budget_usd` refuses to run a model without a price. A pipeline without a
budget runs it, counts it as zero and lists it in `result.unpriced_models`.
