"""Benchmark: duplicated side effects under injected faults, with and without a ledger.

Each trial runs one billing agent whose only write is ``charge_card``. One fault
is injected per trial, chosen with a seeded RNG:

- ``none``: tool call, final answer.
- ``llm_fail_after_tool``: the charge succeeds, then the next LLM call fails
  until the agent gives up, so the pipeline retries the agent from the top.
- ``tool_raises_once``: the charge raises before it happens, then the LLM fails
  until the agent gives up; the retried agent charges again and must succeed.

No network, no real LLM, no sleeps. The numbers are counts, not timings, so they
are identical on every machine for the same ``--trials`` and ``--seed``.

Run: python benchmarks/effect_faults.py --trials 1000 --seed 0
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import random
from typing import Any

import agentflow.agent as agent_mod
from agentflow import Agent, LLMResponse, Pipeline, tool
from agentflow.effects import EffectUncertainError, InMemoryLedger

FAULTS = ("none", "llm_fail_after_tool", "tool_raises_once")
_CALL = {
    "id": "c1",
    "type": "function",
    "function": {"name": "charge_card", "arguments": json.dumps({"customer": "ali", "amount": 50})},
}


def _response(tool_calls: list[dict[str, Any]] | None = None) -> LLMResponse:
    return LLMResponse(
        content="" if tool_calls else "done",
        tokens=1,
        prompt_tokens=1,
        completion_tokens=0,
        duration=0.0,
        model="bench-model",
        cached=False,
        tool_calls=tool_calls,
        finish_reason="tool_calls" if tool_calls else "stop",
    )


class _ScriptedLLM:
    model = "bench-model"

    def __init__(self, script: list[Any]):
        self._script = script

    async def generate(self, messages: Any, tools: Any = None, **kwargs: Any) -> LLMResponse:
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item  # type: ignore[no-any-return]


def _script(fault: str) -> list[Any]:
    call, done = _response([_CALL]), _response()
    if fault == "none":
        return [call, done]
    failures = [RuntimeError("provider 503")] * (agent_mod.LLM_RETRIES_PER_ITERATION + 1)
    return [call, *failures, call, done]


async def _trial(fault: str, ledger: InMemoryLedger | None, counts: dict[str, int]) -> None:
    charges: list[tuple[str, int]] = []
    raise_next = [fault == "tool_raises_once"]

    @tool(side_effect=True)
    async def charge_card(customer: str, amount: int) -> str:
        """Charge a customer's card."""
        if raise_next[0]:
            raise_next[0] = False
            raise RuntimeError("card network timeout")
        charges.append((customer, amount))
        return "charged"

    @Agent(name="billing", role="Billing", tools=[charge_card])
    async def billing(task: str, context: dict[str, Any]) -> str:
        return task

    pipe = Pipeline(llm=_ScriptedLLM(_script(fault)), retry_failed_agents=2, effect_ledger=ledger)
    pipe.add(billing)
    try:
        await pipe.run("charge ali 50")
    except EffectUncertainError:
        counts["uncertain"] += 1
        return
    counts["duplicates"] += len(charges) > 1
    counts["missing"] += not charges


async def _run(trials: int, seed: int, ledger: bool) -> dict[str, int]:
    rng = random.Random(seed)
    store = InMemoryLedger() if ledger else None
    counts = {"trials": trials, "duplicates": 0, "missing": 0, "uncertain": 0}
    for _ in range(trials):
        await _trial(rng.choice(FAULTS), store, counts)
    return counts


def run_benchmark(trials: int, seed: int, ledger: bool) -> dict[str, int]:
    """Run *trials* seeded fault trials; return counts of bad outcomes."""

    async def instant(*_args: Any, **_kwargs: Any) -> None:
        return None

    real_sleep = asyncio.sleep
    logger = logging.getLogger("agentflow")
    level = logger.level
    asyncio.sleep = instant  # type: ignore[assignment]
    logger.setLevel(logging.CRITICAL)  # injected faults log errors by design
    try:
        return asyncio.run(_run(trials, seed, ledger))
    finally:
        asyncio.sleep = real_sleep
        logger.setLevel(level)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    print(f"{args.trials} trials, seed {args.seed}, retry_failed_agents=2\n")
    print("| Configuration | Duplicated charges | Missing charges | Uncertain |")
    print("|---|---|---|---|")
    for label, ledger in (("No ledger (0.7.1)", False), ("InMemoryLedger", True)):
        r = run_benchmark(args.trials, args.seed, ledger)
        print(f"| {label} | {r['duplicates']} | {r['missing']} | {r['uncertain']} |")


if __name__ == "__main__":
    main()
