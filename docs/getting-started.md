# Getting Started

## Install

```bash
pip install agentflowkit
```

The import name is `agentflow`. The PyPI package called `agentflow` is a different project, so do
not install both.

To see a pipeline run before you have an API key:

```bash
agentflowkit new quickstart
cd quickstart
python demo.py
```

## Configure a provider

`LLM` speaks any OpenAI-compatible API. Point `base_url` at your provider:

=== "OpenAI"

    ```python
    from agentflow import LLM
    llm = LLM(model="gpt-6-luna", api_key="sk-...")
    ```

=== "Groq"

    ```python
    llm = LLM(
        model="openai/gpt-oss-120b",
        base_url="https://api.groq.com/openai/v1",
        api_key="gsk_...",
    )
    ```

=== "Anthropic"

    ```python
    llm = LLM(
        model="claude-sonnet-5-6",
        base_url="https://api.anthropic.com/v1/",
        api_key="sk-ant-...",
    )
    ```

=== "Ollama (local)"

    ```python
    llm = LLM(model="llama3.2", base_url="http://localhost:11434/v1", api_key="ollama")
    ```

The [provider page](providers.md) lists more, with their differences.

## Your first pipeline

Independent agents at the same DAG level run **in parallel**. Dependent agents wait
for their prerequisites.

```python
import asyncio
from agentflow import Agent, Pipeline, LLM

llm = LLM(model="gpt-6-luna")  # reads OPENAI_API_KEY

@Agent(name="researcher", role="Research Analyst")
async def researcher(task: str, context: dict) -> str:
    return f"Research this topic thoroughly: {task}"

@Agent(name="fact_checker", role="Fact Checker")
async def fact_checker(task: str, context: dict) -> str:
    return f"Find key facts and statistics about: {task}"

@Agent(name="writer", role="Content Writer")
async def writer(task: str, context: dict) -> str:
    return f"Write an article using:\n{context['researcher']}\n{context['fact_checker']}"

pipe = Pipeline(llm=llm)
pipe.add(researcher)                                       # Level 0
pipe.add(fact_checker)                                     # Level 0 — parallel
pipe.add(writer, depends_on=["researcher", "fact_checker"])  # Level 1

async def main():
    result = await pipe.run("AI in Healthcare")
    print(result.output)
    print(f"Tokens: {result.total_tokens} | Cost: ${result.total_cost:.6f}")

asyncio.run(main())
```

Next: control [order, retries and conditions](guides/pipelines.md), give agents
[tools](guides/tools.md), set a [budget](guides/cost-streaming.md), or [test](guides/testing.md)
without a model.
