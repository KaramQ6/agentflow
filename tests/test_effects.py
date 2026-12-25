"""Tests for the effect ledger and run_tool_once."""

import asyncio

import pytest

from agentflow import tool
from agentflow.effects import (
    EffectRecord,
    EffectScope,
    EffectStatus,
    EffectUncertainError,
    InMemoryLedger,
    SqliteLedger,
    effect_key,
    run_tool_once,
)
from agentflow.exceptions import ToolError


# --------------------------------------------------------------------------- #
# Ledger semantics
# --------------------------------------------------------------------------- #
async def test_first_claim_owns_the_effect():
    ledger = InMemoryLedger()
    assert await ledger.claim("k") is None, "first claim must hand ownership to the caller"


async def test_claim_after_done_returns_the_stored_result():
    ledger = InMemoryLedger()
    await ledger.claim("k")
    await ledger.settle("k", EffectStatus.DONE, "charged")
    rec = await ledger.claim("k")
    assert rec == EffectRecord("k", EffectStatus.DONE, "charged"), "DONE record not replayed"


async def test_claim_after_failed_is_reclaimable():
    ledger = InMemoryLedger()
    await ledger.claim("k")
    await ledger.settle("k", EffectStatus.FAILED, "boom")
    assert await ledger.claim("k") is None, "a FAILED effect must be retryable"


async def test_claim_while_pending_reports_pending():
    ledger = InMemoryLedger()
    await ledger.claim("k")
    rec = await ledger.claim("k")
    assert rec is not None and rec.status is EffectStatus.PENDING, "unfinished effect hidden"


async def test_concurrent_claims_have_exactly_one_owner():
    ledger = InMemoryLedger()
    results = await asyncio.gather(*(ledger.claim("k") for _ in range(20)))
    assert results.count(None) == 1, f"expected one owner, got {results.count(None)}"


def test_effect_key_ignores_argument_order():
    s = EffectScope(InMemoryLedger(), "run", "billing")
    assert effect_key(s, "charge", {"a": 1, "b": 2}) == effect_key(
        s, "charge", {"b": 2, "a": 1}
    ), "key depends on dict order"


def test_effect_key_separates_agents_and_runs():
    led = InMemoryLedger()
    base = effect_key(EffectScope(led, "r1", "a"), "t", {"x": 1})
    assert base != effect_key(EffectScope(led, "r2", "a"), "t", {"x": 1}), "runs collide"
    assert base != effect_key(EffectScope(led, "r1", "b"), "t", {"x": 1}), "agents collide"


# --------------------------------------------------------------------------- #
# run_tool_once
# --------------------------------------------------------------------------- #
def _counting_tool():
    calls = []

    @tool(side_effect=True)
    async def charge(customer: str, amount: int) -> dict:
        calls.append((customer, amount))
        return {"status": "charged", "pad": "x" * 5000}

    return charge, calls


async def test_write_tool_runs_once_and_replays_identical_output():
    charge, calls = _counting_tool()
    scope = EffectScope(InMemoryLedger(), "r", "billing")
    first = await run_tool_once(charge, {"customer": "ali", "amount": 50}, scope)
    second = await run_tool_once(charge, '{"customer": "ali", "amount": "50"}', scope)
    assert calls == [("ali", 50)], f"tool ran {len(calls)} times, expected once"
    assert second == first, "replay must return the exact stored string"


async def test_failed_write_runs_again_on_retry():
    attempts = []

    @tool(side_effect=True)
    async def flaky(x: int) -> str:
        attempts.append(x)
        if len(attempts) == 1:
            raise RuntimeError("503")
        return "ok"

    scope = EffectScope(InMemoryLedger(), "r", "a")
    with pytest.raises(ToolError):
        await run_tool_once(flaky, {"x": 1}, scope)
    assert await run_tool_once(flaky, {"x": 1}, scope) == "ok", "FAILED effect was not retried"
    assert len(attempts) == 2, "expected exactly one retry"


async def test_cancelled_write_is_reported_uncertain_and_never_rerun():
    started = asyncio.Event()
    calls = []

    @tool(side_effect=True)
    async def slow(x: int) -> str:
        calls.append(x)
        started.set()
        await asyncio.sleep(10)
        return "late"

    scope = EffectScope(InMemoryLedger(), "r", "a")
    task = asyncio.create_task(run_tool_once(slow, {"x": 1}, scope))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    with pytest.raises(EffectUncertainError) as exc:
        await run_tool_once(slow, {"x": 1}, scope)
    assert calls == [1], "an uncertain effect must not be executed again"
    assert "slow" in str(exc.value), "error must name the tool so a human can check it"


async def test_read_tools_bypass_the_ledger():
    class Exploding(InMemoryLedger):
        async def claim(self, key):
            raise AssertionError("ledger touched for a read tool")

    @tool
    def read(x: int) -> int:
        return x

    out = await run_tool_once(read, {"x": 3}, EffectScope(Exploding(), "r", "a"))
    assert out == "3", "read tool result changed when routed through run_tool_once"


async def test_invalid_arguments_record_nothing():
    charge, calls = _counting_tool()
    ledger = InMemoryLedger()
    with pytest.raises(ToolError):
        await run_tool_once(charge, {"customer": "ali"}, EffectScope(ledger, "r", "a"))
    assert ledger._records == {}, "validation failure must not create a ledger record"
    assert calls == [], "tool ran with invalid arguments"


# --------------------------------------------------------------------------- #
# SqliteLedger
# --------------------------------------------------------------------------- #
async def test_sqlite_ledger_survives_a_new_instance(tmp_path):
    db = tmp_path / "effects.db"
    first = SqliteLedger(db)
    await first.claim("k")
    await first.settle("k", EffectStatus.DONE, "charged")
    rec = await SqliteLedger(db).claim("k")
    assert rec == EffectRecord("k", EffectStatus.DONE, "charged"), "record lost across instances"


async def test_sqlite_failed_effect_is_reclaimable(tmp_path):
    led = SqliteLedger(tmp_path / "e.db")
    await led.claim("k")
    await led.settle("k", EffectStatus.FAILED, "x")
    assert await led.claim("k") is None, "FAILED not reclaimable in sqlite"


async def test_sqlite_pending_effect_is_reported(tmp_path):
    led = SqliteLedger(tmp_path / "e.db")
    await led.claim("k")
    rec = await led.claim("k")
    assert rec is not None and rec.status is EffectStatus.PENDING, "PENDING hidden in sqlite"


async def test_two_sqlite_instances_never_both_own_a_key(tmp_path):
    db = tmp_path / "e.db"
    a, b = SqliteLedger(db), SqliteLedger(db)
    results = await asyncio.gather(*(x.claim("k") for x in [a, b] * 10))
    assert results.count(None) == 1, f"{results.count(None)} owners for one key"
