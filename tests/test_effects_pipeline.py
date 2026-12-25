"""End-to-end: the effect ledger stops retries and resume() from repeating writes."""

import json

import pytest

import agentflow.agent as agent_mod
import agentflow.pipeline as pipeline_mod
from agentflow import Agent, ApprovalPolicy, InMemoryContext, LLMResponse, Pipeline, tool
from agentflow.effects import (
    EffectScope,
    EffectStatus,
    EffectUncertainError,
    InMemoryLedger,
    effect_key,
)


def _call(call_id: str = "c1", customer: str = "ali", amount: int = 50) -> dict:
    args = json.dumps({"customer": customer, "amount": amount})
    return {"id": call_id, "type": "function", "function": {"name": "charge_card", "arguments": args}}


def _response(content: str, tool_calls=None) -> LLMResponse:
    return LLMResponse(
        content=content,
        tokens=10,
        prompt_tokens=6,
        completion_tokens=4,
        duration=0.0,
        model="fake-model",
        cached=False,
        tool_calls=tool_calls,
        finish_reason="tool_calls" if tool_calls else "stop",
    )


class ScriptedLLM:
    """Returns queued responses in order; raises queued exceptions."""

    model = "fake-model"

    def __init__(self, script: list):
        self._script = list(script)

    async def generate(self, messages, tools=None, **kwargs):
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _retry_script() -> list:
    """Tool call, then the next LLM call fails until the agent gives up, then the retry."""
    failures = [RuntimeError("provider 503")] * (agent_mod.LLM_RETRIES_PER_ITERATION + 1)
    return [_response("", [_call()]), *failures, _response("", [_call()]), _response("done")]


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    async def instant(*_args, **_kwargs):
        return None

    monkeypatch.setattr(agent_mod.asyncio, "sleep", instant)
    monkeypatch.setattr(pipeline_mod.asyncio, "sleep", instant)


@pytest.fixture
def charges():
    return []


def _billing(charges: list, name: str = "billing"):
    @tool(side_effect=True)
    async def charge_card(customer: str, amount: int) -> str:
        """Charge a customer's card."""
        charges.append((customer, amount))
        return "charged"

    @Agent(name=name, role="Billing", tools=[charge_card])
    async def billing(task: str, context: dict) -> str:
        return task

    return billing


async def test_retried_agent_does_not_repeat_a_charge(charges):
    pipe = Pipeline(
        llm=ScriptedLLM(_retry_script()), retry_failed_agents=1, effect_ledger=InMemoryLedger()
    )
    pipe.add(_billing(charges))
    result = await pipe.run("charge ali 50")
    assert result.output == "done", "pipeline did not finish"
    assert charges == [("ali", 50)], f"card charged {len(charges)} times"


async def test_without_a_ledger_retries_behave_as_in_0_7_1(charges):
    pipe = Pipeline(llm=ScriptedLLM(_retry_script()), retry_failed_agents=1)
    pipe.add(_billing(charges))
    await pipe.run("charge ali 50")
    assert len(charges) == 2, "default behaviour changed without opting in"


async def test_uncertain_effect_is_not_retried_by_the_pipeline(charges, monkeypatch):
    ledger = InMemoryLedger()
    run_id = "f" * 32
    monkeypatch.setattr(pipeline_mod, "new_run_id", lambda: run_id)
    key = effect_key(
        EffectScope(ledger, run_id, "billing"), "charge_card", {"customer": "ali", "amount": 50}
    )
    await ledger.claim(key)  # a previous attempt started this charge and never settled
    script = [_response("", [_call()])] * 3  # enough for every retry, should one happen
    pipe = Pipeline(llm=ScriptedLLM(script), retry_failed_agents=2, effect_ledger=ledger)
    pipe.add(_billing(charges))
    with pytest.raises(EffectUncertainError):
        await pipe.run("charge ali 50")
    assert charges == [], "tool ran despite an unfinished prior effect"


async def test_failing_ledger_blocks_the_write(charges):
    class Broken(InMemoryLedger):
        async def claim(self, key):
            raise OSError("database is locked")

    script = [_response("", [_call()]), _response("could not charge")]
    pipe = Pipeline(llm=ScriptedLLM(script), effect_ledger=Broken())
    pipe.add(_billing(charges))
    result = await pipe.run("charge ali 50")
    assert charges == [], "tool ran without a ledger record"
    observed = result.results["billing"].metadata["tool_calls"][0]["result"]
    assert observed.startswith("Error:"), f"agent was not told the call failed: {observed!r}"


async def test_same_call_in_two_runs_is_two_effects(charges):
    script = [_response("", [_call()]), _response("done")] * 2
    pipe = Pipeline(llm=ScriptedLLM(script), effect_ledger=InMemoryLedger())
    pipe.add(_billing(charges))
    await pipe.run("charge ali 50")
    await pipe.run("charge ali 50")
    assert len(charges) == 2, "separate runs must not share effects"


async def test_two_agents_making_the_same_call_both_execute(charges):
    # Both agents run in one level; each asks for the charge, then answers.
    script = [_response("", [_call("a")]), _response("", [_call("b")])] + [_response("done")] * 2
    pipe = Pipeline(llm=ScriptedLLM(script), effect_ledger=InMemoryLedger())
    pipe.add(_billing(charges, "billing_eu"))
    pipe.add(_billing(charges, "billing_us"))
    await pipe.run("charge ali 50")
    assert len(charges) == 2, "agent name missing from the effect key"


async def test_resume_records_the_approved_write_under_the_original_run(charges):
    ledger = InMemoryLedger()
    script = [_response("", [_call()]), _response("done")]
    pipe = Pipeline(
        llm=ScriptedLLM(script),
        memory=InMemoryContext(),
        approval_policy=ApprovalPolicy(blocked_tools=["charge_card"]),
        effect_ledger=ledger,
    )
    pipe.add(_billing(charges))
    paused = await pipe.run("charge ali 50")
    assert paused.status == "paused", "policy did not pause the write"
    final = await pipe.resume(
        session_id=paused.pause_info["session_id"], human_feedback="", approved=True
    )
    assert final.status == "completed", "resume did not complete"
    assert charges == [("ali", 50)], "approved write did not run exactly once"
    assert any(r.status is EffectStatus.DONE for r in ledger._records.values()), (
        "resume path bypassed the ledger"
    )


def test_benchmark_reports_zero_duplicates_with_a_ledger():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parent.parent / "benchmarks" / "effect_faults.py"
    spec = importlib.util.spec_from_file_location("effect_faults", path)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    with_ledger = bench.run_benchmark(trials=60, seed=1, ledger=True)
    without = bench.run_benchmark(trials=60, seed=1, ledger=False)
    assert with_ledger["duplicates"] == 0, f"ledger let {with_ledger['duplicates']} duplicates through"
    assert with_ledger["missing"] == 0, "ledger dropped a required effect"
    assert without["duplicates"] > 0, "fault model never triggers the bug; benchmark is meaningless"
