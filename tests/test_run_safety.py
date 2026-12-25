"""Approvals, tool turns and budgets under the awkward cases that used to slip through."""

from __future__ import annotations

import asyncio
import json

import pytest
from pydantic import BaseModel

from agentflow import (
    Agent,
    ApprovalPolicy,
    BudgetExceededError,
    Hooks,
    InMemoryContext,
    LLMResponse,
    Pipeline,
    PipelineError,
    RateLimiter,
    SupervisorAgent,
    tool,
)
from agentflow._scope import Budget
from agentflow.agent import trim_messages
from agentflow.effects import EffectUncertainError, InMemoryLedger
from agentflow.swarm_routing import DynamicSupervisorAgent
from agentflow.testing import FakeLLM, tool_call, tool_calls

GUARDED = ApprovalPolicy(blocked_tools=["wipe"])


class Disk:
    def __init__(self):
        self.wiped = []
        self.tool = tool(self.wipe)

    def wipe(self, n: int) -> str:
        """Wipe a disk."""
        self.wiped.append(n)
        return f"wiped {n}"


def agent(name, tools=(), **kwargs):
    @Agent(name=name, role=name, tools=list(tools), **kwargs)
    async def fn(task, context):
        return f"[{name}] {task} {json.dumps(context)}"
    return fn


def guarded(llm, *agents, **kwargs):
    pipe = Pipeline(llm=llm, approval_policy=GUARDED, memory=InMemoryContext(), **kwargs)
    for a in agents:
        pipe.add(a)
    return pipe


def wipes(*numbers):
    return tool_calls(*(("wipe", {"n": n}) for n in numbers))


async def decide(pipe, paused, approved=True):
    return await pipe.resume(paused.pause_info["session_id"], "no", approved=approved)


# ── Approvals ─────────────────────────────────────────────────────────────────


async def test_each_guarded_call_needs_its_own_approval():
    disk = Disk()
    pipe = guarded(FakeLLM([wipes(1, 2, 3), "done"]), agent("a", [disk.tool]))
    first = await pipe.run("t")
    second = await decide(pipe, first)
    assert disk.wiped == [1], "approving one call must not approve its siblings"
    assert second.status == "paused"
    third = await decide(pipe, second, approved=False)
    assert disk.wiped == [1], "rejecting a call must not run the next one"
    final = await decide(pipe, third)
    assert (final.status, final.output, disk.wiped) == ("completed", "done", [1, 3])


async def test_identical_calls_in_one_batch_run_once_after_approval():
    disk = Disk()
    llm = FakeLLM([wipes(1, 1), "done"])
    pipe = guarded(llm, agent("a", [disk.tool]))
    result = await decide(pipe, await pipe.run("t"))
    assert (result.status, disk.wiped) == ("completed", [1])
    messages = llm.requests[-1]["messages"]
    asked = [c["id"] for m in messages for c in m.get("tool_calls") or []]
    assert asked == [m["tool_call_id"] for m in messages if m["role"] == "tool"]


async def test_two_agents_pausing_together_are_both_decided_and_both_kept():
    disk = Disk()
    llm = FakeLLM(rules={r"\[z\]": "end", r"\[p1\]": [wipes(1), "one"], r"\[p2\]": [wipes(2), "two"]})
    pipe = guarded(llm, agent("p1", [disk.tool]), agent("p2", [disk.tool]))
    pipe.add(agent("z"), depends_on=["p1", "p2"])
    first = await pipe.run("t")
    second = await decide(pipe, first)
    assert (second.status, second.pause_info["agent_name"]) == ("paused", "p2")
    final = await decide(pipe, second)
    assert list(final.results) == ["p1", "p2", "z"]
    assert disk.wiped == [1, 2]
    assert len(llm.requests) == 5, "a queued agent resumes where it paused, without re-asking"
    assert final.total_tokens == sum(r.tokens_used for r in final.results.values())


async def test_concurrent_approvals_run_the_tool_once():
    calls = 0

    @tool
    async def wipe(n: int) -> str:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.02)
        return "ok"

    pipe = guarded(FakeLLM([wipes(1), "done"]), agent("a", [wipe]))
    paused = await pipe.run("t")
    results = await asyncio.gather(decide(pipe, paused), decide(pipe, paused), return_exceptions=True)
    assert calls == 1, "a double-clicked Approve must not repeat the effect"
    assert [type(r) for r in results].count(PipelineError) == 1


async def test_state_saved_by_0_7_still_resumes():
    disk = Disk()
    pipe = guarded(FakeLLM([wipes(1), "done", "tail"]), agent("a", [disk.tool]))
    pipe.add(agent("b"), depends_on=["a"])
    session = (await pipe.run("t")).pause_info["session_id"]
    state = json.loads((await pipe._memory.load_context(session))["__hitl_pipeline"])
    del state["settled"], state["queued_pauses"]
    state["current_level"] = 0
    await pipe._memory.save_context(session, "__hitl_pipeline", json.dumps(state))
    assert (await pipe.resume(session, "", approved=True)).output == "tail"


@pytest.mark.parametrize("supervisor", [SupervisorAgent, DynamicSupervisorAgent])
async def test_a_supervisors_worker_cannot_bypass_the_approval_policy(supervisor):
    disk = Disk()
    llm = FakeLLM([
        tool_call("delegate_task", worker_name="w", sub_task="go"), wipes(9), "gave up", "end",
    ])
    boss = supervisor("boss", "Boss", workers=[agent("w", [disk.tool])])
    result = await guarded(llm, boss).run("t")
    assert (result.status, disk.wiped) == ("completed", [])
    assert "needs human approval" in str(llm.requests[2]["messages"])


async def test_resumed_runs_report_to_hooks():
    events = []

    class Spy(Hooks):
        def on_agent_end(self, result):
            events.append(result.agent)

        def on_pipeline_end(self, result):
            events.append(result.status)

    pipe = guarded(FakeLLM([wipes(1), "done"]), agent("a", [Disk().tool]), hooks=Spy())
    await decide(pipe, await pipe.run("t"))
    assert events == ["a", "completed"]


# ── Tool turns ────────────────────────────────────────────────────────────────


def test_trimming_never_separates_an_answer_from_its_request():
    messages = [{"role": "system"}, {"role": "user"}]
    for _ in range(8):
        messages += [{"role": "assistant"}] + [{"role": "tool"}] * 3
    trim_messages(messages, limit=20)
    assert len(messages) <= 20
    assert [m["role"] for m in messages[:3]] == ["system", "user", "assistant"]


def test_trimming_keeps_the_newest_turn_even_when_it_is_too_long():
    messages = [{"role": "system"}, {"role": "user"}, {"role": "assistant"}, {"role": "tool"},
                {"role": "assistant"}, *[{"role": "tool"}] * 45]
    trim_messages(messages, limit=20)
    assert len(messages) == 48, "dropping part of it would orphan the rest"


async def test_a_timed_out_agent_leaves_no_tool_running():
    finished = []

    @tool
    async def wait(n: int) -> str:
        await asyncio.sleep(0.1)
        finished.append(n)
        return "ok"

    llm = FakeLLM([tool_calls(("wait", {"n": 1}), ("wait", {"n": 2}))])
    pipe = Pipeline(llm=llm).add(agent("a", [wait]), timeout=0.03)
    with pytest.raises(Exception, match="timed out"):
        await pipe.run("t")
    await asyncio.sleep(0.15)
    assert finished == [], "a tool that is still running can still write"


async def test_a_side_effect_that_timed_out_is_not_repeated():
    charges = []

    @tool(side_effect=True)
    async def charge(n: int) -> str:
        charges.append(n)
        raise TimeoutError("no answer from the bank")

    pipe = Pipeline(llm=FakeLLM(rules={".": tool_call("charge", n=1)}),
                    effect_ledger=InMemoryLedger(), retry_failed_agents=2)
    with pytest.raises(EffectUncertainError):
        await pipe.add(agent("a", [charge])).run("t")
    assert charges == [1], "a timeout does not say the charge failed"


async def test_memory_stores_the_validated_reply():
    class Out(BaseModel):
        n: int

    memory = InMemoryContext()
    a = agent("a", output_schema=Out, memory=memory)
    await Pipeline(llm=FakeLLM(["garbage", '{"n": 1}']), session_id="s").add(a).run("t")
    assert (await memory.load_context("s"))["a"] == '{"n": 1}'


# ── Budgets ───────────────────────────────────────────────────────────────────


async def test_a_reservation_that_cannot_fit_fails_after_fractional_ones_settle():
    budget = Budget(1.0)
    for amount in (0.1, 0.2, 0.3):
        await budget.reserve(amount)
    for amount in (0.1, 0.2, 0.3):
        budget.settle(amount, amount)
    with pytest.raises(BudgetExceededError):
        await asyncio.wait_for(budget.reserve(0.9), 1)


async def test_streaming_a_budget_stop_reports_the_partial_result():
    llm = FakeLLM(["x" * 4000, "never"], model="gpt-4o")
    llm.max_tokens = 1000
    pipe = Pipeline(llm=llm, budget_usd=0.0201)
    pipe.add(agent("a")).add(agent("b"), depends_on=["a"])
    last = [e async for e in pipe.stream("t")][-1]
    assert last.type == "pipeline_error"
    assert list(last.data["partial_result"]["results"]) == ["a"]
    assert last.data["spent_usd"] > 0


async def test_a_failed_worker_is_still_billed_to_its_supervisor():
    class Out(BaseModel):
        n: int

    llm = FakeLLM([
        tool_call("delegate_task", worker_name="w", sub_task="go"), "bad", "still bad", "end",
    ])
    boss = SupervisorAgent("boss", "Boss", workers=[agent("w", output_schema=Out)])
    result = await Pipeline(llm=llm).add(boss).run("t")
    alone = await Pipeline(llm=FakeLLM(["end"])).add(agent("x")).run("t")
    assert len(llm.requests) == 4
    assert result.results["boss"].metadata["accumulated_worker_tokens"] > 0
    assert result.total_tokens > alone.total_tokens


async def test_token_streaming_inside_a_run_counts_against_the_budget():
    from agentflow import AgentResult, BaseAgent

    class Streamer(BaseAgent):
        async def execute(self, task, context, llm):
            text = "".join([part async for part in llm.astream([{"role": "user", "content": task}])])
            return AgentResult(agent=self.name, output=text)

    pipe = Pipeline(llm=FakeLLM(["hello there"]), budget_usd=1e-7).add(Streamer("s", "r"))
    with pytest.raises(BudgetExceededError):
        await pipe.run("t")


def test_llm_response_defaults_have_no_reasoning():
    assert LLMResponse().reasoning_content is None


@pytest.mark.parametrize("supervisor_type", [SupervisorAgent, DynamicSupervisorAgent])
async def test_a_supervisor_cannot_retry_a_worker_with_an_uncertain_effect(supervisor_type):
    charges = []

    @tool(side_effect=True)
    async def charge(amount: int) -> str:
        charges.append(amount)
        raise TimeoutError("no answer")

    @Agent(name="cashier", role="r", tools=[charge])
    async def cashier(task, context):
        return "charge it"

    llm = FakeLLM(rules={
        "charge it": tool_call("charge", amount=5),
        "": [tool_call("delegate_task", worker_name="cashier", sub_task="x"), "gave up"],
    })
    boss = supervisor_type(name="boss", role="r", workers=[cashier])
    with pytest.raises(EffectUncertainError):
        await Pipeline(llm=llm, effect_ledger=InMemoryLedger()).add(boss).run("t")
    assert charges == [5], "the charge must be attempted exactly once"


def test_a_rate_limit_that_admits_nothing_is_refused():
    with pytest.raises(ValueError, match="at least 1"):
        RateLimiter(requests_per_minute=0)
