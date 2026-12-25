"""Benchmark: what agentflow itself costs, with a model that answers instantly.

Prints the time the framework adds per agent and per tool call, and how much the eager
schedule saves on random graphs whose agents take uneven time.

Run: python benchmarks/overhead.py
"""

import asyncio
import random
import statistics
import time

from agentflow import Agent, AgentResult, BaseAgent, LLMResponse, Pipeline, tool


class InstantLLM:
    """Answers at once, after asking for a tool *tool_turns* times."""

    model = "gpt-4o-mini"

    def __init__(self, tool_turns: int = 0):
        self.tool_turns = tool_turns
        self.calls = 0

    async def generate(self, messages, **kwargs):
        turn = self.calls % (self.tool_turns + 1)
        self.calls += 1
        if turn < self.tool_turns:
            function = {"name": "add", "arguments": f'{{"a": {turn}, "b": 1}}'}
            return LLMResponse(tool_calls=[{"id": str(turn), "type": "function", "function": function}])
        return LLMResponse(content="ok", tokens=1, model=self.model)


@tool
async def add(a: int, b: int) -> int:
    return a + b


def agent(name, **kwargs):
    async def prompt(task, context):
        return task

    return Agent(name=name, role="worker", **kwargs)(prompt)


async def best_of(pipe: Pipeline, rounds: int = 5) -> float:
    """The fastest run: the others also measure whatever else the machine was doing."""
    times = []
    for _ in range(rounds):
        start = time.perf_counter()
        await pipe.run("task")
        times.append(time.perf_counter() - start)
    return min(times)


async def overhead() -> None:
    wide = Pipeline(llm=InstantLLM())
    for i in range(1000):
        wide.add(agent(f"a{i}"))
    chain = Pipeline(llm=InstantLLM())
    for i in range(100):
        chain.add(agent(f"a{i}"), depends_on=[f"a{i - 1}"] if i else None)
    print(f"1000 agents in one level : {await best_of(wide) / 1000 * 1e6:6.0f} us per agent")
    print(f"100 agents in a chain    : {await best_of(chain) / 100 * 1e6:6.0f} us per agent")

    turns = 200
    loop = Pipeline(llm=InstantLLM(tool_turns=turns))
    loop.add(agent("a", tools=[add], max_tool_iterations=turns + 1))
    print(f"tool-calling loop        : {await best_of(loop) / turns * 1e6:6.0f} us per tool call")


class Sleeper(BaseAgent):
    def __init__(self, name: str, seconds: float):
        super().__init__(name=name, role="worker")
        self.seconds = seconds

    async def execute(self, task, context, llm):
        await asyncio.sleep(self.seconds)
        return AgentResult(agent=self.name, output="ok")


def random_graph(schedule: str, seed: int, size: int = 12) -> Pipeline:
    rng = random.Random(seed)
    pipe = Pipeline(llm=InstantLLM(), schedule=schedule)
    for i in range(size):
        after = rng.sample(range(i), rng.randint(0, min(i, 2)))
        pipe.add(Sleeper(f"a{i}", rng.lognormvariate(0, 0.6) * 0.1), depends_on=[f"a{j}" for j in after])
    return pipe


async def eager_against_level(graphs: int = 20) -> None:
    async def ratio(seed: int) -> float:
        level = (await random_graph("level", seed).run("t")).wall_time
        return level / (await random_graph("eager", seed).run("t")).wall_time

    ratios = sorted(await asyncio.gather(*(ratio(seed) for seed in range(graphs))))
    print(f"eager vs level, {graphs} random 12-agent graphs: median {statistics.median(ratios):.2f}x, "
          f"best {ratios[-1]:.2f}x, worst {ratios[0]:.2f}x")


async def main() -> None:
    await overhead()
    await eager_against_level()


if __name__ == "__main__":
    asyncio.run(main())
