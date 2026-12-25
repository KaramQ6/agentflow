"""Scheduling: what may start when, in level and in eager mode."""

from __future__ import annotations

import asyncio
import random

import pytest

from agentflow import AgentResult, Pipeline, PipelineError
from agentflow._frontier import Frontier
from agentflow.agent import BaseAgent
from agentflow.exceptions import AgentError
from agentflow.testing import FakeLLM

both = pytest.mark.parametrize("schedule", ["level", "eager"])


class Step(BaseAgent):
    """Sleeps, then reports what it was given."""

    def __init__(self, name, log=None, delay=0.0, fail=False):
        super().__init__(name=name, role="step")
        self.log = log if log is not None else []
        self.delay, self.fail = delay, fail

    async def execute(self, task, context, llm):
        self.log.append(f"start {self.name}")
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            self.log.append(f"cancel {self.name}")
            raise
        if self.fail:
            raise AgentError(self.name, "boom")
        self.log.append(f"end {self.name}")
        return AgentResult(agent=self.name, output=f"{self.name}({','.join(context)})")


def uneven(schedule, log, **slow):
    """fast -> next, beside an unrelated slow agent."""
    pipe = Pipeline(llm=FakeLLM(), schedule=schedule)
    pipe.add(Step("slow", log, delay=0.1, **slow))
    pipe.add(Step("fast", log))
    pipe.add(Step("next", log), depends_on=["fast"])
    return pipe


async def test_eager_does_not_wait_for_an_unrelated_slow_agent():
    log = []
    await uneven("eager", log).run("t")
    assert log.index("end next") < log.index("end slow")


async def test_level_waits_for_the_whole_level():
    log = []
    await uneven("level", log).run("t")
    assert log.index("end slow") < log.index("start next")


async def test_eager_failure_cancels_agents_in_other_branches():
    log = []
    pipe = Pipeline(llm=FakeLLM(), schedule="eager")
    pipe.add(Step("slow", log, delay=5)).add(Step("fast", log))
    pipe.add(Step("bad", log, fail=True), depends_on=["fast"])
    with pytest.raises(AgentError, match="bad"):
        await asyncio.wait_for(pipe.run("t"), 1)
    assert "cancel slow" in log, "a failed run must stop paying for unrelated branches"


@both
async def test_both_schedules_give_the_same_answer_on_random_graphs(schedule):
    rng = random.Random(7)
    for _ in range(25):
        names = [f"n{i}" for i in range(rng.randint(2, 12))]
        edges = {n: rng.sample(names[:i], rng.randint(0, min(i, 3))) for i, n in enumerate(names)}
        order = rng.sample(names, len(names))

        def build(mode, edges=edges, order=order):
            pipe = Pipeline(llm=FakeLLM(), schedule=mode)
            for name in order:
                pipe.add(Step(name, delay=rng.choice([0, 0.001])), depends_on=edges[name])
            return pipe

        expected = await build("level").run("t")
        actual = await build(schedule).run("t")
        assert list(actual.results) == list(expected.results), "result order must not depend on timing"
        assert actual.output == expected.output
        assert {n: r.output for n, r in actual.results.items()} == {
            n: r.output for n, r in expected.results.items()
        }, "prompt context must not depend on timing"


@both
async def test_the_output_is_the_last_added_agent_of_the_last_level(schedule):
    pipe = Pipeline(llm=FakeLLM(), schedule=schedule)
    pipe.add(Step("a")).add(Step("b"))
    pipe.add(Step("x"), depends_on=["b"]).add(Step("y"), depends_on=["a"])
    assert (await pipe.run("t")).output == "y(a)"


async def test_eager_conditions_see_only_declared_dependencies():
    seen = {}

    def condition(context):
        seen.update(context)
        return True

    pipe = Pipeline(llm=FakeLLM(), schedule="eager")
    pipe.add(Step("other")).add(Step("dep"))
    pipe.add(Step("last"), depends_on=["dep"], condition=condition)
    await pipe.run("t")
    assert set(seen) == {"dep"}, "anything else would be present or absent by chance"


@both
async def test_a_skipped_agent_unblocks_its_dependents(schedule):
    pipe = Pipeline(llm=FakeLLM(), schedule=schedule)
    pipe.add(Step("a"), condition=lambda c: False).add(Step("b"), depends_on=["a"])
    assert list((await pipe.run("t")).results) == ["b"]


@both
async def test_a_finished_agent_is_streamed_before_its_slow_sibling(schedule):
    pipe = Pipeline(llm=FakeLLM(), schedule=schedule)
    pipe.add(Step("slow", delay=0.05)).add(Step("fast"))
    done = [e.agent async for e in pipe.stream("t") if e.type == "agent_complete"]
    assert done == ["fast", "slow"]


async def test_stream_ends_with_the_full_output():
    pipe = Pipeline(llm=FakeLLM()).add(Step("a"))
    events = [e async for e in pipe.stream("t")]
    assert events[-1].data["output"] == "a()"


async def test_an_agent_that_cancels_itself_is_a_failure_not_a_hang():
    class Quitter(BaseAgent):
        async def execute(self, task, context, llm):
            raise asyncio.CancelledError

    with pytest.raises(AgentError, match="was cancelled"):
        await Pipeline(llm=FakeLLM()).add(Quitter("q", "r")).run("t")


def test_an_unknown_schedule_is_rejected():
    with pytest.raises(PipelineError, match="schedule must be"):
        Pipeline(llm=FakeLLM(), schedule="fastest")


@pytest.mark.parametrize("eager", [True, False])
def test_a_resumed_frontier_releases_only_unsettled_work(eager):
    frontier = Frontier([["a", "b"], ["c"]], {"a": [], "b": [], "c": ["a", "b"]},
                        settled={"a"}, eager=eager)
    assert list(frontier.ready) == ["b"]
    frontier.ready.clear()
    frontier.settle("b")
    assert list(frontier.ready) == ["c"]


async def test_serve_does_not_read_ahead_of_its_free_slots():
    pulled = 0

    class Flood:
        async def listen(self):
            nonlocal pulled
            for _ in range(50):
                pulled += 1
                yield "t", {}

    pipe = Pipeline(llm=FakeLLM()).add(Step("a", delay=0.2))
    server = asyncio.create_task(pipe.serve(Flood(), max_concurrent=2, max_pending=1))
    await asyncio.sleep(0.05)
    server.cancel()
    await asyncio.gather(server, return_exceptions=True)
    assert pulled <= 4, f"pulled {pulled} messages with two slots and one place to wait"
